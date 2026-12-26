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
    yolo_p = ckpts / "yolo11m.pt"
    tsm_p = ckpts / "best_tsm_resnet34_bce.pt"
    if not yolo_p.exists():
        print("[SKIP] yolo11m.pt not found locally.")
        return

    fusion_p = ckpts / "best_causal_physics_vision_v2.pt"
    eng = ADASObjectEngine(
        yolo_weights=str(yolo_p),
        tsm_checkpoint=tsm_p if tsm_p.exists() else None,
        fusion_checkpoint=fusion_p if fusion_p.exists() else None,
        imgsz=896,
        far_imgsz=576,
        conf=0.18,
        enable_far_scan=True,
    )
    rng = np.random.default_rng(42)
    lats = []
    for i in range(10):
        fr = rng.integers(30, 180, size=(720, 1280, 3), dtype=np.uint8)
        out = eng.step_frame(fr, t_sec=i * 0.1, enable_deep_fusion=True, return_features=True)
        assert out["phys_vec"].shape == (PHYS_DIM,)
        assert out["tsm_feat"].shape == (512,)
        assert np.isfinite(out["phys_vec"]).all() and np.isfinite(out["tsm_feat"]).all()
        if fusion_p.exists():
            assert out["engine_version"] == "v2_learned_fusion"
            assert out["risk_ai_v2"] is not None
        if i >= 3:
            lats.append(out["latency_ms"])
    mean_ms = float(np.mean(lats))
    print(f"[PASS] ADASObjectEngine v2 (YOLO11m-896 + FarScan-576 + TSM FP16 | {out['engine_version']}) on {eng.device_str}: {mean_ms:.1f} ms/frame ({1000.0/max(mean_ms,1):.1f} FPS)")


if __name__ == "__main__":
    test_causality_cnn_lstm_and_attention()
    test_causality_tsm()
    test_losses()
    test_metrics_and_leakage_guard()
    test_causal_physics_vision_net_and_streaming_parity()
    test_kalman_2nd_order_horizon_nms_and_env()
    test_adas_v2_synthetic_rtx2060_benchmark()
    print("\nALL CORE TESTS PASSED!")
