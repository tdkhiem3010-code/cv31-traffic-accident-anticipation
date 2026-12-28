"""Unit tests verifying causality, leak detection, losses, and metrics (no real videos touched)."""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import torch
import torchvision.models as tv_models

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.config import load_protocol
from src.losses import build_loss
from src.metrics import VideoPrediction, calibrate_thresholds_on_val, evaluate_predictions
from src.models import CausalCNNLSTM, CausalPhysicsVisionNet, CausalTSMNet
from src.physics_fusion import (
    PHYS_DIM,
    ConstantAccelKalmanBox,
    EgoMotionAndEnvEstimator,
    detect_brake_light_cue,
    merge_full_and_horizon_detections,
)


def test_causality_cnn_lstm_and_attention() -> None:
    torch.manual_seed(42)
    for use_attn in (False, True):
        model = CausalCNNLSTM(
            feature_dim=64,
            hidden_dim=32,
            num_layers=2,
            dropout=0.0,
            use_temporal_attention=use_attn,
            num_heads=4,
            attn_window_steps=10,
        ).eval()

        x1 = torch.randn(2, 25, 64)
        x2 = x1.clone()
        # Perturb strictly future frames t >= 12
        x2[:, 12:, :] = torch.randn(2, 13, 64) * 10.0

        with torch.no_grad():
            y1 = model(x1)
            y2 = model(x2)

        diff_past = (y1[:, :12] - y2[:, :12]).abs().max().item()
        diff_future = (y1[:, 12:] - y2[:, 12:]).abs().max().item()
        assert diff_past < 1e-6, f"Future leaked into past (use_attn={use_attn}): {diff_past}"
        assert diff_future > 1e-4, f"Future perturbation had no effect (use_attn={use_attn})"
    print("[PASS] CausalCNNLSTM (with & without CausalTemporalAttention) strictly causal.")


def test_causality_tsm() -> None:
    torch.manual_seed(42)
    backbone = tv_models.resnet18(weights=None)
    model = CausalTSMNet(backbone=backbone, feature_dim=512, hidden_dim=64, dropout=0.0).eval()

    x1 = torch.randn(1, 8, 3, 64, 64)
    x2 = x1.clone()
    x2[:, 4:, :, :, :] = torch.randn(1, 4, 3, 64, 64) * 5.0

    with torch.no_grad():
        y1 = model(x1)
        y2 = model(x2)

    diff_past = (y1[:, :4] - y2[:, :4]).abs().max().item()
    assert diff_past < 1e-5, f"TSM leaked future into past: {diff_past}"
    print("[PASS] CausalTSMNet strictly causal.")


def test_losses() -> None:
    torch.manual_seed(42)
    logits = torch.randn(4, 30, requires_grad=True)
    targets = torch.tensor([1, 1, 0, 0], dtype=torch.float32)
    # 10 FPS countdown from 3.0s to 0.1s
    tte = torch.linspace(3.0, 0.1, 30).unsqueeze(0).repeat(4, 1)
    mask = torch.ones(4, 30, dtype=torch.bool)
    mask[0, -5:] = False  # test variable-length padding mask

    for loss_name in ("bce", "exploss", "adalea"):
        loss_fn = build_loss(loss_name)
        if loss_name == "adalea":
            new_shift = loss_fn.update_adalea_shift(1.6)
            assert new_shift > 0.0
        val = loss_fn(logits, targets, tte, mask)
        assert torch.isfinite(val) and val.item() > 0.0
        val.backward()
        assert logits.grad is not None and torch.isfinite(logits.grad).all()
        logits.grad.zero_()
    print("[PASS] BCE, ExpLoss, and AdaLEA losses finite & differentiable.")


def test_metrics_and_leakage_guard() -> None:
    # Synthetic perfect-ish predictions vs noisy negatives
    preds = []
    ts = np.arange(0.0, 10.0, 0.1)  # 0.0 .. 9.9s
    for i in range(20):
        # Positive video with crash at 10.0s, risk rises cleanly starting at 7.5s
        p = np.clip(0.05 + 0.90 * np.exp(-np.maximum(0.0, 10.0 - ts - 0.5) / 1.5), 0.01, 0.99)
        preds.append(VideoPrediction(f"pos_{i}", 1, ts, p, time_of_event=10.0))
    for i in range(20):
        p = np.full_like(ts, 0.08 + 0.02 * (i % 5))
        preds.append(VideoPrediction(f"neg_{i}", 0, ts, p, time_of_event=None))

    calib = calibrate_thresholds_on_val(preds, target_fpr_levels=(0.05, 0.10))
    metrics = evaluate_predictions(preds, calibrated_thresholds=calib, safety_margin_sec=0.05)
    assert metrics["AP@0.5s"] > 0.95
    assert metrics["AP@2.0s"] > 0.95
    assert metrics["mTTA"] > 1.5
    assert metrics["Op_fpr5_FPR"] <= 0.05 + 1e-9

    # Verify leakage guard triggers if any timestamp >= time_of_event
    bad = VideoPrediction("leak_vid", 1, np.array([9.5, 10.1]), np.array([0.4, 0.9]), time_of_event=10.0)
    try:
        bad.validate(safety_margin_sec=0.05)
        raise AssertionError("Leakage guard failed to catch post-event frame!")
    except ValueError as err:
        assert "DATA LEAKAGE DETECTED" in str(err)

    cfg = load_protocol()
    assert cfg["seed"] == 42 and cfg["video"]["sample_fps"] == 10.0
    print("[PASS] Metrics, Val threshold calibration, protocol config, and leakage guard verified.")


def test_causal_physics_vision_net_and_streaming_parity() -> None:
    torch.manual_seed(42)
    for use_vis in (False, True):
        net = CausalPhysicsVisionNet(
            phys_dim=PHYS_DIM, vis_dim=64, hidden_dim=48, num_layers=2,
            dropout=0.0, use_vision=use_vis, use_temporal_attention=True,
            num_heads=4, attn_window_steps=10,
        ).eval()

        p1 = torch.randn(1, 18, PHYS_DIM)
        v1 = torch.randn(1, 18, 64) if use_vis else None
        p2 = p1.clone()
        p2[:, 9:, :] = torch.randn(1, 9, PHYS_DIM) * 8.0
        v2 = v1.clone() if v1 is not None else None
        if v2 is not None:
            v2[:, 9:, :] = torch.randn(1, 9, 64) * 8.0

        with torch.no_grad():
            r1, a1, _ = net(p1, v1)
            r2, a2, _ = net(p2, v2)

        assert (r1[:, :9] - r2[:, :9]).abs().max().item() < 1e-6, "Future leaked into past!"
        assert (a1[:, :9] - a2[:, :9]).abs().max().item() < 1e-6, "Aux head leaked future!"

        # Verify exact 1-step streaming parity against batch forward on every timestep
        state = None
        online_risks = []
        with torch.no_grad():
            for t in range(18):
                pt = p1[:, t : t + 1, :]
                vt = v1[:, t : t + 1, :] if v1 is not None else None
                rt, _, state = net.step_online(pt, vt, state)
                online_risks.append(rt.item())
        online_arr = torch.tensor(online_risks)
        max_parity_err = (r1[0] - online_arr).abs().max().item()
        assert max_parity_err < 1e-5, f"Streaming parity mismatch (use_vis={use_vis}): {max_parity_err}"
    print("[PASS] CausalPhysicsVisionNet strictly causal & exact streaming parity (< 1e-5).")


def test_kalman_2nd_order_horizon_nms_and_env() -> None:
    # 1. Constant-acceleration Kalman tracking + curved future prediction
    kf = ConstantAccelKalmanBox(100.0, 200.0, 60.0, 40.0)
    for k in range(1, 12):
        t = k * 0.1
        kf.predict(0.1, cam_dx=2.0, cam_dy=0.0)
        cx = 100.0 + 2.0 * k + 30.0 * t + 0.5 * 40.0 * t * t
        kf.update(cx, 200.0, 60.0 + 4.0 * k, 40.0 + 3.0 * k, conf=0.85)
    curve = kf.predict_curve(horizon_sec=1.2, steps=4)
    assert len(curve) == 4 and curve[-1][0] > kf.x[0]

    # 2. Horizon NMS removes duplicate overlap while keeping distinct distant box
    merged = merge_full_and_horizon_detections(
        [(100, 100, 200, 180, 2, 0.85, False)],
        [(103, 102, 198, 178, 2, 0.78, True), (500, 250, 520, 266, 2, 0.62, True)],
    )
    assert len(merged) == 2 and any(d[6] for d in merged)

    # 3. Environment & brake-light flare cue
    est = EgoMotionAndEnvEstimator()
    dark = np.full((360, 640, 3), 18, dtype=np.uint8)
    env_dark = est.step(dark, 0.0, [])
    assert env_dark["night_score"] > 0.75

    # Synthetic vehicle whose rear lamps flare bright red on frame 2
    fr1 = np.full((360, 640, 3), 80, dtype=np.uint8)
    _, ema1 = detect_brake_light_cue(fr1, 200, 150, 320, 240, None)
    fr2 = fr1.copy()
    fr2[185:210, 208:234] = (20, 20, 245)  # left red tail lamp
    fr2[185:210, 286:312] = (20, 20, 245)  # right red tail lamp
    cue2, _ = detect_brake_light_cue(fr2, 200, 150, 320, 240, ema1)
    assert cue2 > 0.65, f"Expected brake flare cue > 0.65, got {cue2}"
    print("[PASS] 2nd-order Kalman, Horizon NMS, Environment, and Brake-Light cues verified.")


def test_adas_v2_synthetic_rtx2060_benchmark() -> None:
    from src.adas_object_engine import ADASObjectEngine

    root = Path(__file__).resolve().parent.parent
    ckpts = root / "artifacts" / "checkpoints"
    yolo_s = ckpts / "yolo11s.pt"
    yolo_p = yolo_s if yolo_s.exists() else (ckpts / "yolo11m.pt")
    tsm_p = ckpts / "best_tsm_resnet34_bce.pt"
    if not yolo_p.exists():
        print("[SKIP] yolo11s.pt / yolo11m.pt not found locally.")
        return

    fusion_p = ckpts / "best_causal_physics_vision_v2.pt"
    eng = ADASObjectEngine(
        yolo_weights=str(yolo_p),
        tsm_checkpoint=tsm_p if tsm_p.exists() else None,
        fusion_checkpoint=fusion_p if fusion_p.exists() else None,
        imgsz=960,
        far_imgsz=576,
        conf=0.16,
        enable_far_scan=False,
        enable_depth_3d=True,
        depth_stride=3,
    )
    rng = np.random.default_rng(42)
    lats = []
    for i in range(15):
        fr = rng.integers(30, 180, size=(720, 1280, 3), dtype=np.uint8)
        out = eng.step_frame(fr, t_sec=i * 0.04, enable_deep_fusion=True, show_depth=(i == 14), return_features=True)
        assert out["phys_vec"].shape == (PHYS_DIM,)
        assert out["tsm_feat"].shape == (512,)
        assert np.isfinite(out["phys_vec"]).all() and np.isfinite(out["tsm_feat"]).all()
        if fusion_p.exists():
            assert out["engine_version"] in ("v2_learned_fusion", "v2_depth3d_fusion")
            assert out["risk_ai_v2"] is not None
        if i == 14 and out["depth_3d_active"]:
            assert isinstance(out["depth_b64"], str) and len(out["depth_b64"]) > 200
        if i >= 4:
            lats.append(out["latency_ms"])
    mean_ms = float(np.mean(lats))
    print(f"[PASS] ADASObjectEngine v2+Depth3D (YOLO11s-960 single-pass + Depth3D/3 + TSM | {out['engine_version']}) on {eng.device_str}: {mean_ms:.1f} ms/frame ({1000.0/max(mean_ms,1):.1f} FPS)")


def test_adas_v2_false_alarm_and_cutin_gates() -> None:
    """Verify 12 scenarios + 4 locks: parallel lanes, kinetic gate, T-bone, pop-out, cut-in, wiper guard."""
    from src.adas_object_engine import ADASObjectEngine, ROAD_CLASSES
    from src.physics_fusion import EgoMotionAndEnvEstimator

    eng = object.__new__(ADASObjectEngine)
    eng.device_str = "cpu"
    eng.yolo_device = "cpu"
    eng.imgsz = 896
    eng.far_imgsz = 576
    eng.conf = 0.16
    eng.enable_far_scan = False
    eng.enable_depth_3d = False
    eng.depth_3d = None
    eng.tsm = None
    eng.fusion_net = None
    eng.fusion_mean = None
    eng.fusion_std = None
    eng.fusion_temp = 1.0
    eng.fusion_state = None
    eng.env_est = EgoMotionAndEnvEstimator()
    eng.tracks = {}
    eng._next_track_id = 1
    eng.ema_ego = 0.0
    eng.ema_v2v = 0.0
    eng.ema_deep = 0.0
    eng.ema_ai_v2 = 0.0
    eng.prev_brightness = None
    eng.prev_risk_total = 0.0
    eng.danger_streak = 0
    eng.depth_scale = 0.55
    eng.horizon_y = 0.55
    eng._horizon_updates = 0
    eng._cached_depth_map = None
    eng.depth_stride = 3
    eng.frame_counter = 0
    eng.last_t = -1.0

    img_w, img_h = 1280, 720
    fx, fy = 0.65 * img_w, 1.15 * img_h
    blank = np.full((img_h, img_w, 3), 90, dtype=np.uint8)

    def set_ego_speed(speed_mps: float, bright: float = 0.45):
        def _fake_env(frame_bgr, t_sec, det_boxes):
            return {
                "cam_dx": 0.0, "cam_dy": 0.0, "ego_yaw_rad_s": 0.0,
                "ego_speed_mps": speed_mps, "ego_kmh": speed_mps * 3.6, "ego_accel_mps2": 0.0,
                "brightness": bright, "night_score": 0.0, "glare_score": 0.0, "fog_rain_score": 0.0,
                "time_tag": "Ban ngày", "weather_tag": "Quang đãng",
                "road_tag": "Cao tốc" if speed_mps >= 12 else "Đô thị",
            }
        eng.env_est.step = _fake_env  # type: ignore[method-assign]

    def box_for(cls_id: int, x_m: float, dist_m: float, cf: float = 0.85):
        info = ROAD_CLASSES[cls_id]
        h = (fy * info["height_m"]) / dist_m
        w = (fx * info["width_m"]) / dist_m
        cx = img_w * 0.5 + (x_m / dist_m) * fx
        y2 = img_h * 0.62 + (fy * 0.9) / dist_m
        y1 = y2 - h
        return (cx - w * 0.5, y1, cx + w * 0.5, y2, cls_id, cf, False)

    # 1. Two big trucks in two DIFFERENT parallel lanes at 40 km/h -> ZERO V2V / Ego false alarm!
    eng.reset()
    set_ego_speed(11.0)
    for step in range(6):
        dets = [box_for(7, -3.2, 18.0 - 0.1 * step), box_for(7, +3.2, 16.0 + 0.1 * step)]
        eng._detect_with_far_scan = lambda fr, use_far_scan, d=dets: d  # type: ignore[method-assign]
        out = eng.step_frame(blank, t_sec=step * 0.2, enable_deep_fusion=False)
    assert len(out["v2v_alerts"]) == 0 and out["level"] == 0

    # 2. Lock 2 (Kinetic Energy Gate): Crowded parking lot (ego 5 km/h + slow people/cars nearby) -> SAFE!
    eng.reset()
    set_ego_speed(1.4)
    for step in range(6):
        dets = [box_for(0, 0.3, 4.5 - 0.08 * step), box_for(0, -1.0, 5.0), box_for(2, 0.2, 5.2 - 0.10 * step)]
        eng._detect_with_far_scan = lambda fr, use_far_scan, d=dets: d  # type: ignore[method-assign]
        out = eng.step_frame(blank, t_sec=step * 0.2, enable_deep_fusion=False)
    assert out["kinetic_locked"] is True and out["level"] == 0 and out["risk_total"] <= 0.34, f"Parking lot FP: {out}"

    # 3. Lock 2 Unlock: Stopped ego (0 km/h at red light) + FAST car charging straight at us (36 km/h) -> DANGER!
    eng.reset()
    set_ego_speed(0.2)
    for step in range(6):
        dets = [box_for(2, 0.1, max(3.5, 16.0 - 2.2 * step))]
        eng._detect_with_far_scan = lambda fr, use_far_scan, d=dets: d  # type: ignore[method-assign]
        out = eng.step_frame(blank, t_sec=step * 0.2, enable_deep_fusion=False)
    assert out["kinetic_locked"] is False and out["level"] == 2, f"Fast charger while stopped missed: {out}"

    # 4. Scenario 5: Car suddenly cutting into fast ego lane (45 km/h) -> CẮT LÀN alert!
    eng.reset()
    set_ego_speed(12.5)
    for step in range(6):
        dets = [box_for(2, 3.8 - 0.42 * step, 16.0 - 0.25 * step)]
        eng._detect_with_far_scan = lambda fr, use_far_scan, d=dets: d  # type: ignore[method-assign]
        out = eng.step_frame(blank, t_sec=step * 0.2, enable_deep_fusion=False)
    assert out["risk_ego"] >= 0.55 and any(tr["tag"] == "CẮT LÀN" for tr in out["tracks"])

    # 5. Scenario 4: Cross-Traffic T-Bone at Intersection (car from right colliding at t* ~ 1.1s!) -> CẮT NGANG NGÃ TƯ!
    eng.reset()
    set_ego_speed(11.0)
    for step in range(6):
        # Approaches from x=+10m moving left at -5 m/s while longitudinal gap closes at -10 m/s -> hits ego!
        dets = [box_for(2, 10.0 - 1.0 * step, max(3.0, 18.0 - 2.0 * step))]
        eng._detect_with_far_scan = lambda fr, use_far_scan, d=dets: d  # type: ignore[method-assign]
        out = eng.step_frame(blank, t_sec=step * 0.2, enable_deep_fusion=False)
    assert any(tr["tag"] == "CẮT NGANG NGÃ TƯ" for tr in out["tracks"]) and out["risk_ego"] >= 0.65, (
        f"T-bone cross-traffic missed: {out}"
    )

    # 6. Scenario 9: Occlusion Pop-Out (pedestrian suddenly appears at hit=1 right next to close bus!) -> KHUẤT LAO RA!
    eng.reset()
    set_ego_speed(10.0)
    bus = box_for(5, -2.2, 11.0)
    ped_pop = (bus[2] + 8.0, bus[3] - 140.0, bus[2] + 55.0, bus[3] - 5.0, 0, 0.30, False)
    eng._detect_with_far_scan = lambda fr, use_far_scan: [bus, ped_pop]  # type: ignore[method-assign]
    out = eng.step_frame(blank, t_sec=0.0, enable_deep_fusion=False)
    assert any(tr["tag"] == "KHUẤT LAO RA" for tr in out["tracks"]) and out["level"] >= 1, f"Pop-out missed: {out}"

    # 7. Slow 13 km/h sharp turn following closely behind a steady car (no looming!) -> SAFE!
    eng.reset()
    def _turn_env(frame_bgr, t_sec, det_boxes):
        return {
            "cam_dx": 18.0, "cam_dy": 0.0, "ego_yaw_rad_s": -0.48,
            "ego_speed_mps": 3.6, "ego_kmh": 13.0, "ego_accel_mps2": 0.0,
            "brightness": 0.45, "night_score": 0.0, "glare_score": 0.0, "fog_rain_score": 0.0,
            "time_tag": "Ban ngày", "weather_tag": "Quang đãng", "road_tag": "Đô thị",
        }
    eng.env_est.step = _turn_env  # type: ignore[method-assign]
    for step in range(6):
        dets = [box_for(2, 0.2, 8.0 - 0.05 * step)]
        eng._detect_with_far_scan = lambda fr, use_far_scan, d=dets: d  # type: ignore[method-assign]
        out = eng.step_frame(blank, t_sec=step * 0.2, enable_deep_fusion=False)
    assert out["level"] == 0 and out["kinetic_locked"] is True, f"Slow 13km/h turn follow false alarm: {out}"

    # 8. Pure horizontal camera turn on textured road must NOT inflate EgoMotionAndEnvEstimator speed!
    import cv2
    turn_est = EgoMotionAndEnvEstimator()
    turn_est.ego_speed_mps = 3.5
    rng_t = np.random.default_rng(11)
    tex = rng_t.integers(40, 210, size=(360, 640, 3), dtype=np.uint8)
    tex = cv2.GaussianBlur(tex, (3, 3), 0)
    turn_est.step(tex, 0.0, [])
    for k in range(1, 6):
        shifted = np.roll(tex, shift=12 * k, axis=1)  # Pure horizontal pan (turning steering wheel, 0 forward shift!)
        ev = turn_est.step(shifted, k * 0.2, [])
    assert ev["ego_kmh"] < 15.0, f"Pure horizontal turn falsely inflated ego_kmh to {ev['ego_kmh']}"

    # 9. Auto-Horizon corridor adapts to upward-tilted dashcam (horizon ~0.62) instead of poking into sky!
    eng.reset()
    set_ego_speed(11.0)
    # Place 3 distant cars whose tires sit at y2 = 0.64 * img_h (upward-tilted dashcam!)
    far_cars = [
        (300.0, img_h * 0.60, 350.0, img_h * 0.64, 2, 0.85, False),
        (560.0, img_h * 0.605, 610.0, img_h * 0.645, 2, 0.85, False),
        (820.0, img_h * 0.60, 870.0, img_h * 0.64, 2, 0.85, False),
    ]
    for step in range(8):
        eng._detect_with_far_scan = lambda fr, use_far_scan, d=far_cars: d  # type: ignore[method-assign]
        out = eng.step_frame(blank, t_sec=step * 0.1, enable_deep_fusion=False)
    min_corridor_y = min(pt[1] for pt in out["corridor_poly"])
    assert 0.59 <= min_corridor_y <= 0.66, f"Auto-horizon failed to lock onto road at ~0.63: min_y={min_corridor_y}"

    # 9B. Lead vehicle in ego lane clips corridor right at its rear tires (never paints up over a truck's tailgate!)
    lead_truck = (540.0, img_h * 0.46, 740.0, img_h * 0.72, 7, 0.90, False)
    eng._detect_with_far_scan = lambda fr, use_far_scan, d=far_cars + [lead_truck]: d  # type: ignore[method-assign]
    out_clip = eng.step_frame(blank, t_sec=0.9, enable_deep_fusion=False)
    min_clip_y = min(pt[1] for pt in out_clip["corridor_poly"])
    assert min_clip_y >= 0.71, f"Corridor painted over lead truck tailgate instead of stopping at tires (0.72): {min_clip_y}"

    # 10. Active cross-over cut-in CONTINUITY: SUV starts outside lane (+3.2m), crosses RIGHT into our nose (+0.9m @ 8m)
    #     with nearly matching longitudinal speed -> MUST stay RED DANGER even AFTER crossing in_ego_lane!
    eng.reset()
    set_ego_speed(9.0)
    xs = [3.2, 2.5, 1.8, 1.2, 0.7]
    for step, x_m in enumerate(xs):
        dets = [box_for(2, x_m, 9.0)]
        eng._detect_with_far_scan = lambda fr, use_far_scan, d=dets: d  # type: ignore[method-assign]
        out = eng.step_frame(blank, t_sec=step * 0.12, enable_deep_fusion=False)
    assert out["level"] == 2 and any(tr["tag"] == "CẮT LÀN" for tr in out["tracks"]), (
        f"Active in-lane cross-over cut-in was missed once car entered lane: {out}"
    )

    # 11. Far-range cut-in (38m) & smooth-asphalt low-speed unlock!
    eng.reset()
    set_ego_speed(11.0)
    for step in range(5):
        dets = [box_for(2, 3.8 - 0.35 * step, 38.0 - 0.3 * step)]
        eng._detect_with_far_scan = lambda fr, use_far_scan, d=dets: d  # type: ignore[method-assign]
        out = eng.step_frame(blank, t_sec=step * 0.2, enable_deep_fusion=False)
    assert any(tr["tag"] == "CẮT LÀN" for tr in out["tracks"]) and out["level"] >= 1, f"Far 38m cut-in missed: {out}"

    eng.reset()
    set_ego_speed(2.2)  # Under-estimated ego speed on smooth highway asphalt (~8 km/h)
    for step in range(4):
        dets = [box_for(2, 3.3 - 0.40 * step, 14.0 - 0.15 * step)]
        eng._detect_with_far_scan = lambda fr, use_far_scan, d=dets: d  # type: ignore[method-assign]
        out = eng.step_frame(blank, t_sec=step * 0.2, enable_deep_fusion=False)
    assert out["kinetic_locked"] is False and any(tr["tag"] == "CẮT LÀN" for tr in out["tracks"]), (
        f"Cut-in falsely silenced by Lock 2 at low estimated ego speed: {out}"
    )

    # 12. Lock 5 Regression (48 km/h bridge cruise behind steady car + oncoming opposite-lane traffic -> MUST STAY SAFE!)
    eng.reset()
    def _bridge_env(frame_bgr, t_sec, det_boxes):
        return {
            "cam_dx": -6.0, "cam_dy": 0.0, "ego_yaw_rad_s": 0.08,
            "ego_speed_mps": 13.3, "ego_kmh": 48.0, "ego_accel_mps2": 0.0,
            "brightness": 0.62, "night_score": 0.0, "glare_score": 0.48, "fog_rain_score": 0.0,
            "time_tag": "Ban ngày", "weather_tag": "Chói đèn", "road_tag": "Đô thị",
        }
    eng.env_est.step = _bridge_env  # type: ignore[method-assign]
    for step in range(6):
        # Lead car steady at 20m slightly shifting with bridge yaw + 3 oncoming cars in opposite left lane (-4.2m)!
        lead = box_for(2, 1.3 - 0.16 * step, 20.0)
        onc1 = box_for(2, -4.2, max(8.0, 32.0 - 4.8 * step))
        onc2 = box_for(2, -4.5, max(12.0, 38.0 - 4.8 * step))
        onc3 = box_for(2, -4.0, max(16.0, 44.0 - 4.8 * step))
        dets = [lead, onc1, onc2, onc3]
        eng._detect_with_far_scan = lambda fr, use_far_scan, d=dets: d  # type: ignore[method-assign]
        out = eng.step_frame(blank, t_sec=step * 0.18, enable_deep_fusion=False)
    assert out["level"] == 0, f"Bridge safe cruise with oncoming traffic triggered false alarm: {out}"
    assert "PHANH DÂY CHUYỀN" not in out["hazard_tags"], f"Oncoming cars falsely triggered chain braking: {out}"
    assert not any(tr["tag"] in ("CẮT LÀN", "CẮT NGANG NGÃ TƯ") for tr in out["tracks"]), (
        f"Steady lead or oncoming left-lane car falsely flagged cut-in/T-bone: {out['tracks']}"
    )

    print("[PASS] All 12-scenario & 5-lock gates (3D lane, auto-horizon, cross-over cut-in, Lock 5 bridge/oncoming, kinetic lock, T-bone, pop-out, slow turn) verified.")


if __name__ == "__main__":
    test_causality_cnn_lstm_and_attention()
    test_causality_tsm()
    test_losses()
    test_metrics_and_leakage_guard()
    test_causal_physics_vision_net_and_streaming_parity()
    test_kalman_2nd_order_horizon_nms_and_env()
    test_adas_v2_synthetic_rtx2060_benchmark()
    test_adas_v2_false_alarm_and_cutin_gates()
    print("\nALL CORE TESTS PASSED!")
