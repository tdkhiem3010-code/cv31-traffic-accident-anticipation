"""CV-31 Level 2 Real-Time ADAS / C08 Object-Centric + Learned Physics-Vision Engine.

Upgrades over v1:
1. Far-Range Sharp Detection: YOLO11m (imgsz=960, FP16) + Smart Horizon Far-Scan crop
   (imgsz=640 on distant road band) merged via class-agnostic NMS -> detects vehicles 50-140m away.
2. Global Motion Compensation (GMC) + Ego-Motion + Environment:
   Sparse Optical Flow estimates camera yaw/turn, ego speed (~km/h), ego deceleration,
   dynamic curved ego-lane corridor, and lighting/weather (night/glare/fog-rain).
3. 2nd-Order Constant-Acceleration Kalman Tracker:
   Camera-compensated position, velocity, AND acceleration per tracked vehicle -> rock-solid
   smooth bounding boxes, smooth curved 1.2s trajectory prediction, and sudden braking detection.
4. Full Physical Risk Factors:
   - Acceleration-aware Ego-TTC (solves d + v*t + 0.5*a*t^2 = 0)
   - Same-speed Tailgating (THW = dist / ego_speed, adjusted for night & rain)
   - Sudden Red Brake-Light Flare Detector (symmetric left/right tail-lamp cue)
   - Camera-compensated Sudden Lateral Cut-In & Oncoming Wrong-Way detection
   - Slow-Urban False-Alarm Suppression (distinguishes <16 km/h tight passing from real danger)
   - 2nd-Order Camera-Compensated V2V Pairwise Collision & Ahead Cluster-Braking / Rollover
5. Trained Causal Physics-Vision Fusion (CausalPhysicsVisionNet trained on 1,500 Nexar videos):
   Ingests the exact 40-D physics vector + 512-D Online Causal TSM embedding to deliver high
   sensitivity with low false alarms, while preserving hard physical safety guardrails.
"""

from __future__ import annotations

import math
import time
from collections import deque
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import torch
from scipy.optimize import linear_sum_assignment
from ultralytics import YOLO

from src.models import CausalPhysicsVisionNet
from src.online_streamer import OnlineTSMStreamer
from src.physics_fusion import (
    PHYS_DIM,
    ConstantAccelKalmanBox,
    EgoMotionAndEnvEstimator,
    build_curved_corridor_polygon,
    detect_brake_light_cue,
    merge_full_and_horizon_detections,
)

# COCO traffic-relevant classes
ROAD_CLASSES: dict[int, dict[str, Any]] = {
    0: {"en": "person", "vi": "Người đi bộ", "height_m": 1.70, "width_m": 0.55, "vulnerable": True},
    1: {"en": "bicycle", "vi": "Xe đạp", "height_m": 1.45, "width_m": 0.65, "vulnerable": True},
    2: {"en": "car", "vi": "Ô tô", "height_m": 1.50, "width_m": 1.85, "vulnerable": False},
    3: {"en": "motorcycle", "vi": "Xe máy", "height_m": 1.35, "width_m": 0.80, "vulnerable": True},
    5: {"en": "bus", "vi": "Xe buýt", "height_m": 3.05, "width_m": 2.55, "vulnerable": False},
    7: {"en": "truck", "vi": "Xe tải", "height_m": 2.95, "width_m": 2.45, "vulnerable": False},
}
ROAD_CLASS_IDS = list(ROAD_CLASSES.keys())


@dataclass
class TrackObs:
    t: float
    cx: float
    cy: float
    w: float
    h: float
    x1: float
    y1: float
    x2: float
    y2: float
    dist_m: float
    x_m: float
    aspect: float


@dataclass
class TrackState:
    track_id: int
    cls_id: int
    kf: ConstantAccelKalmanBox
    history: deque[TrackObs] = field(default_factory=lambda: deque(maxlen=20))
    ema_dist: float | None = None
    ema_vz: float = 0.0
    prev_vz: float = 0.0
    ema_az: float = 0.0
    ema_vx_m: float = 0.0
    ema_risk: float = 0.0
    red_ema: float | None = None
    brake_cue: float = 0.0
    base_aspect: float | None = None
    far_scan: bool = False
    conf: float = 0.5
    last_seen_t: float = 0.0
    hits: int = 1
    missed_frames: int = 0

    def record_observation(
        self,
        t: float,
        dist_m: float,
        x_m: float,
        conf: float,
        far_scan: bool,
    ) -> TrackObs:
        x1, y1, x2, y2 = self.kf.get_box()
        w = max(6.0, x2 - x1)
        h = max(6.0, y2 - y1)
        cx, cy = 0.5 * (x1 + x2), 0.5 * (y1 + y2)
        aspect = w / h

        if self.base_aspect is None:
            self.base_aspect = aspect
        else:
            self.base_aspect = 0.08 * aspect + 0.92 * self.base_aspect

        if self.ema_dist is None:
            self.ema_dist = dist_m
        else:
            dt = max(0.03, t - self.last_seen_t) if self.last_seen_t > 0 else 0.1
            prev_d = self.ema_dist
            self.ema_dist = 0.42 * dist_m + 0.58 * self.ema_dist
            raw_vz = float(np.clip((self.ema_dist - prev_d) / dt, -45.0, 45.0))
            self.prev_vz = self.ema_vz
            self.ema_vz = 0.45 * raw_vz + 0.55 * self.ema_vz
            raw_az = float(np.clip((self.ema_vz - self.prev_vz) / dt, -18.0, 18.0))
            self.ema_az = 0.35 * raw_az + 0.65 * self.ema_az

            if self.history:
                raw_vx_m = float(np.clip((x_m - self.history[-1].x_m) / dt, -20.0, 20.0))
                self.ema_vx_m = 0.45 * raw_vx_m + 0.55 * self.ema_vx_m

        obs = TrackObs(
            t=t, cx=cx, cy=cy, w=w, h=h, x1=x1, y1=y1, x2=x2, y2=y2,
            dist_m=self.ema_dist, x_m=x_m, aspect=aspect,
        )
        self.history.append(obs)
        self.conf = conf
        self.far_scan = far_scan
        self.last_seen_t = t
        self.hits += 1
        self.missed_frames = 0
        return obs

    def kinematics(self) -> dict[str, float] | None:
        if len(self.history) < 2:
            return None
        latest = self.history[-1]
        dt_span = latest.t - self.history[0].t
        if dt_span < 0.06:
            return None
        vx_px = float(self.kf.x[2])
        vy_px = float(self.kf.x[3])
        ax_px = float(self.kf.x[4])
        ay_px = float(self.kf.x[5])
        dw_dt = float(self.kf.x[8])
        dh_dt = float(self.kf.x[9])
        return {
            "dt_span": dt_span,
            "vx_px": vx_px,
            "vy_px": vy_px,
            "ax_px": ax_px,
            "ay_px": ay_px,
            "dh_rel": dh_dt / max(latest.h, 8.0),
            "dw_rel": dw_dt / max(latest.w, 8.0),
            "vx_m": self.ema_vx_m,
            "vz_m": self.ema_vz,
            "az_m": self.ema_az,
            "speed_px": math.hypot(vx_px, vy_px),
        }


def _box_iou(b1: tuple[float, float, float, float], b2: tuple[float, float, float, float], margin: float = 0.0) -> float:
    x1a, y1a, x2a, y2a = b1
    x1b, y1b, x2b, y2b = b2
    if margin > 0:
        wa, ha = x2a - x1a, y2a - y1a
        wb, hb = x2b - x1b, y2b - y1b
        x1a, y1a, x2a, y2a = x1a - wa * margin, y1a - ha * margin, x2a + wa * margin, y2a + ha * margin
        x1b, y1b, x2b, y2b = x1b - wb * margin, y1b - hb * margin, x2b + wb * margin, y2b + hb * margin
    ix1, iy1 = max(x1a, x1b), max(y1a, y1b)
    ix2, iy2 = min(x2a, x2b), min(y2a, y2b)
    iw, ih = max(0.0, ix2 - ix1), max(0.0, iy2 - iy1)
    inter = iw * ih
    if inter <= 0:
        return 0.0
    area_a = max(1e-6, (x2a - x1a) * (y2a - y1a))
    area_b = max(1e-6, (x2b - x1b) * (y2b - y1b))
    return inter / (area_a + area_b - inter)


def _solve_accel_ttc(dist_m: float, vz_m: float, az_m: float) -> float | None:
    """Solve d + vz*t + 0.5*az*t^2 = 0 for smallest positive t (closing = vz < 0 or az < 0)."""
    if dist_m <= 0.5:
        return 0.1
    if vz_m >= -0.4 and az_m >= -1.2:
        return None
    # Quadratic root when decelerating/accelerating toward ego (az < -0.5)
    if az_m < -0.5:
        a = 0.5 * az_m
        b = vz_m
        c = dist_m
        disc = b * b - 4.0 * a * c
        if disc >= 0:
            r1 = (-b - math.sqrt(disc)) / (2.0 * a)
            r2 = (-b + math.sqrt(disc)) / (2.0 * a)
            pos = [r for r in (r1, r2) if r > 0.05]
            if pos:
                return float(np.clip(min(pos), 0.12, 8.0))
    if vz_m < -0.6:
        return float(np.clip(dist_m / (-vz_m), 0.12, 8.0))
    return None


class ADASObjectEngine:
    """CV-31 Level 2 Real-Time ADAS Engine: YOLO11m + Far-Scan + GMC Kalman2D + Trained Fusion."""

    def __init__(
        self,
        yolo_weights: str = "yolo11m.pt",
        tsm_checkpoint: str | Path | None = None,
        fusion_checkpoint: str | Path | None = None,
        device: str | None = None,
        imgsz: int = 896,
        far_imgsz: int = 576,
        conf: float = 0.18,
        enable_far_scan: bool = True,
    ) -> None:
        self.device_str = device or ("cuda" if torch.cuda.is_available() else "cpu")
        if self.device_str.startswith("cuda"):
            dev_idx = int(self.device_str.split(":")[1]) if ":" in self.device_str else 0
            self.yolo_device: int | str = dev_idx
        else:
            self.yolo_device = "cpu"
        self.imgsz = int(imgsz)
        self.far_imgsz = int(far_imgsz)
        self.conf = float(conf)
        self.enable_far_scan = bool(enable_far_scan)

        # Clean zero-warning FP16 inference compatible with Ultralytics 8.3 & 8.4+
        self._fp16_kw: dict[str, Any] = {}
        if self.device_str.startswith("cuda"):
            try:
                from ultralytics.cfg import DEFAULT_CFG_DICT
                self._fp16_kw = {"quantize": "fp16"} if "quantize" in DEFAULT_CFG_DICT else {"half": True}
            except Exception:
                self._fp16_kw = {"half": True}

        self.yolo_weights = yolo_weights
        self.yolo = YOLO(yolo_weights)

        self.tsm: OnlineTSMStreamer | None = None
        if tsm_checkpoint is not None and Path(tsm_checkpoint).exists():
            self.tsm = OnlineTSMStreamer(tsm_checkpoint, device=self.device_str)

        # Optional Level 2 trained CausalPhysicsVisionNet checkpoint
        self.fusion_net: CausalPhysicsVisionNet | None = None
        self.fusion_mean: np.ndarray | None = None
        self.fusion_std: np.ndarray | None = None
        self.fusion_temp: float = 1.0
        self.fusion_thresholds: dict[str, float] = {"best_f1": 0.50, "fpr10": 0.68, "fpr5": 0.78}
        self.fusion_state: dict[str, torch.Tensor] | None = None
        if fusion_checkpoint is not None and Path(fusion_checkpoint).exists():
            self._load_fusion_checkpoint(Path(fusion_checkpoint))

        self.env_est = EgoMotionAndEnvEstimator()
        self.tracks: dict[int, TrackState] = {}
        self._next_track_id: int = 1
        self.ema_ego: float = 0.0
        self.ema_v2v: float = 0.0
        self.ema_deep: float = 0.0
        self.ema_ai_v2: float = 0.0
        self.frame_counter: int = 0
        self.last_t: float = -1.0

    def _load_fusion_checkpoint(self, path: Path) -> None:
        bundle = torch.load(path, map_location="cpu", weights_only=False)
        arch = bundle.get("arch", {})
        net = CausalPhysicsVisionNet(
            phys_dim=int(arch.get("phys_dim", PHYS_DIM)),
            vis_dim=int(arch.get("vis_dim", 512)),
            hidden_dim=int(arch.get("hidden_dim", 192)),
            num_layers=int(arch.get("num_layers", 2)),
            dropout=0.0,
            use_vision=bool(arch.get("use_vision", True)),
            use_temporal_attention=bool(arch.get("use_temporal_attention", True)),
            num_heads=int(arch.get("num_heads", 4)),
            attn_window_steps=int(arch.get("attn_window_steps", 15)),
            num_aux_heads=int(arch.get("num_aux_heads", 5)),
        )
        net.load_state_dict(bundle["model_state_dict"])
        net.to(torch.device(self.device_str)).eval()
        self.fusion_net = net
        if "phys_mean" in bundle and "phys_std" in bundle:
            self.fusion_mean = np.asarray(bundle["phys_mean"], dtype=np.float32)
            self.fusion_std = np.maximum(np.asarray(bundle["phys_std"], dtype=np.float32), 1e-3)
        self.fusion_temp = float(bundle.get("temperature", 1.0))
        if "calibrated_thresholds" in bundle:
            self.fusion_thresholds = {k: float(v) for k, v in bundle["calibrated_thresholds"].items()}

    def reset(self) -> None:
        """Reset all Kalman tracks, ego-motion estimator, TSM buffers, and fusion states."""
        self.tracks.clear()
        self._next_track_id = 1
        self.env_est.reset()
        self.ema_ego = 0.0
        self.ema_v2v = 0.0
        self.ema_deep = 0.0
        self.ema_ai_v2 = 0.0
        self.frame_counter = 0
        self.last_t = -1.0
        self.fusion_state = None
        if self.tsm is not None:
            self.tsm.reset()

    def _estimate_distance_and_lateral(
        self, cls_id: int, cx: float, h_px: float, w_px: float, img_w: int, img_h: int
    ) -> tuple[float, float]:
        info = ROAD_CLASSES.get(cls_id, ROAD_CLASSES[2])
        fx = 0.65 * img_w
        fy = 1.15 * img_h
        dist_h = (fy * info["height_m"]) / max(h_px, 5.0)
        # Blend width-based distance softly when vehicle is seen straight-on (stabilizes SUVs/sedans)
        dist_w = (fx * info["width_m"]) / max(w_px, 6.0)
        aspect = w_px / max(h_px, 1.0)
        dist_m = (0.75 * dist_h + 0.25 * dist_w) if (0.75 <= aspect <= 1.65) else dist_h
        dist_m = float(np.clip(dist_m, 1.5, 145.0))
        x_m = float(((cx - img_w * 0.5) / max(fx, 1.0)) * dist_m)
        return dist_m, x_m

    def _detect_with_far_scan(
        self, frame_bgr: np.ndarray, use_far_scan: bool
    ) -> list[tuple[float, float, float, float, int, float, bool]]:
        """Run full-frame YOLO11m + optional Horizon Far-Scan crop and NMS-merge cleanly."""
        ih, iw = frame_bgr.shape[:2]
        full_dets: list[tuple[float, float, float, float, int, float, bool]] = []
        crop_dets: list[tuple[float, float, float, float, int, float, bool]] = []

        # 1. Full-frame detection pass (FP16)
        res_full = self.yolo.predict(
            frame_bgr,
            imgsz=self.imgsz,
            conf=self.conf,
            iou=0.50,
            classes=ROAD_CLASS_IDS,
            device=self.yolo_device,
            verbose=False,
            **self._fp16_kw,
        )
        if res_full and res_full[0].boxes is not None and len(res_full[0].boxes) > 0:
            b = res_full[0].boxes
            for (x1, y1, x2, y2), cls_id, cf in zip(
                b.xyxy.cpu().numpy(), b.cls.cpu().numpy().astype(int), b.conf.cpu().numpy()
            ):
                w_px, h_px = float(x2 - x1), float(y2 - y1)
                cy = 0.5 * (y1 + y2)
                if h_px < 9 or w_px < 7 or cy < ih * 0.10:
                    continue
                if y1 > ih * 0.84 and w_px > iw * 0.55:
                    continue  # Car hood reflection
                full_dets.append((float(x1), float(y1), float(x2), float(y2), int(cls_id), float(cf), False))

        # 2. Smart Horizon Far-Scan (magnifies distant 50m-140m road band where crash cues begin!)
        if use_far_scan and iw >= 480 and ih >= 270:
            hx1, hx2 = int(iw * 0.18), int(iw * 0.82)
            hy1, hy2 = int(ih * 0.24), int(ih * 0.68)
            roi = frame_bgr[hy1:hy2, hx1:hx2]
            if roi.shape[0] >= 40 and roi.shape[1] >= 80:
                res_far = self.yolo.predict(
                    roi,
                    imgsz=self.far_imgsz,
                    conf=max(0.20, self.conf + 0.02),
                    iou=0.48,
                    classes=ROAD_CLASS_IDS,
                    device=self.yolo_device,
                    verbose=False,
                    **self._fp16_kw,
                )
                if res_far and res_far[0].boxes is not None and len(res_far[0].boxes) > 0:
                    bf = res_far[0].boxes
                    for (x1, y1, x2, y2), cls_id, cf in zip(
                        bf.xyxy.cpu().numpy(), bf.cls.cpu().numpy().astype(int), bf.conf.cpu().numpy()
                    ):
                        fx1, fy1 = float(x1) + hx1, float(y1) + hy1
                        fx2, fy2 = float(x2) + hx1, float(y2) + hy1
                        w_px, h_px = fx2 - fx1, fy2 - fy1
                        # Only keep genuinely small/distant or boundary-clear vehicles from far scan
                        if h_px < 7 or w_px < 6 or h_px > ih * 0.38:
                            continue
                        crop_dets.append((fx1, fy1, fx2, fy2, int(cls_id), float(cf), True))

        return merge_full_and_horizon_detections(full_dets, crop_dets, iou_thr=0.45)

    def _associate_and_update_tracks(
        self,
        dets: list[tuple[float, float, float, float, int, float, bool]],
        t_sec: float,
        dt: float,
        cam_dx: float,
        cam_dy: float,
        img_w: int,
        img_h: int,
    ) -> list[int]:
        """Two-stage ByteTrack-style Hungarian association using GMC-predicted 2nd-order Kalman boxes."""
        # 1. Predict all existing tracks forward with camera motion compensation
        track_ids = list(self.tracks.keys())
        for tid in track_ids:
            self.tracks[tid].kf.predict(dt, cam_dx=cam_dx, cam_dy=cam_dy)

        unmatched_tracks = set(track_ids)
        unmatched_dets = list(range(len(dets)))
        matched_pairs: list[tuple[int, int]] = []

        def run_matching(cand_tids: list[int], cand_didxs: list[int], min_score: float) -> None:
            if not cand_tids or not cand_didxs:
                return
            cost = np.ones((len(cand_tids), len(cand_didxs)), dtype=np.float64)
            for r, tid in enumerate(cand_tids):
                tb = self.tracks[tid].kf.get_box()
                tcx, tcy = 0.5 * (tb[0] + tb[2]), 0.5 * (tb[1] + tb[3])
                tsize = max(14.0, max(tb[2] - tb[0], tb[3] - tb[1]))
                for c, di in enumerate(cand_didxs):
                    dx1, dy1, dx2, dy2, _, _, _ = dets[di]
                    iou = _box_iou(tb, (dx1, dy1, dx2, dy2))
                    dcx, dcy = 0.5 * (dx1 + dx2), 0.5 * (dy1 + dy2)
                    cdist = math.hypot(dcx - tcx, dcy - tcy) / tsize
                    # Combined IoU + normalized center proximity (handles fast-approaching small cars)
                    prox = max(0.0, 1.0 - cdist / 1.45)
                    sim = 0.72 * iou + 0.28 * prox if iou > 0 else 0.35 * prox
                    cost[r, c] = 1.0 - sim

            row_ind, col_ind = linear_sum_assignment(cost)
            for r, c in zip(row_ind, col_ind):
                if (1.0 - cost[r, c]) >= min_score:
                    tid = cand_tids[r]
                    di = cand_didxs[c]
                    matched_pairs.append((tid, di))
                    unmatched_tracks.discard(tid)
                    if di in unmatched_dets:
                        unmatched_dets.remove(di)

        # Stage 1: High-confidence detections (>= 0.28)
        high_dets = [i for i in unmatched_dets if dets[i][5] >= 0.28]
        run_matching(list(unmatched_tracks), high_dets, min_score=0.26)

        # Stage 2: Lower-confidence / occluded detections (>= 0.16) matched only to remaining tracks
        low_dets = [i for i in unmatched_dets if dets[i][5] < 0.28]
        run_matching(list(unmatched_tracks), low_dets, min_score=0.32)

        active_ids: list[int] = []
        # Update matched tracks
        for tid, di in matched_pairs:
            x1, y1, x2, y2, cls_id, cf, is_far = dets[di]
            st = self.tracks[tid]
            st.kf.update(0.5 * (x1 + x2), 0.5 * (y1 + y2), x2 - x1, y2 - y1, conf=cf)
            if cf > 0.42:
                st.cls_id = cls_id
            bx1, by1, bx2, by2 = st.kf.get_box()
            dist_m, x_m = self._estimate_distance_and_lateral(
                st.cls_id, 0.5 * (bx1 + bx2), max(6.0, by2 - by1), max(6.0, bx2 - bx1), img_w, img_h
            )
            st.record_observation(t_sec, dist_m, x_m, conf=cf, far_scan=is_far)
            active_ids.append(tid)

        # Spawn new tracks only for solid detections (>= 0.24)
        for di in unmatched_dets:
            x1, y1, x2, y2, cls_id, cf, is_far = dets[di]
            if cf < 0.24:
                continue
            tid = self._next_track_id
            self._next_track_id += 1
            kf = ConstantAccelKalmanBox(0.5 * (x1 + x2), 0.5 * (y1 + y2), max(6.0, x2 - x1), max(6.0, y2 - y1))
            st = TrackState(track_id=tid, cls_id=cls_id, kf=kf)
            dist_m, x_m = self._estimate_distance_and_lateral(
                cls_id, 0.5 * (x1 + x2), max(6.0, y2 - y1), max(6.0, x2 - x1), img_w, img_h
            )
            st.record_observation(t_sec, dist_m, x_m, conf=cf, far_scan=is_far)
            self.tracks[tid] = st
            active_ids.append(tid)

        # Age unmatched tracks & prune stale (> 0.9s unseen)
        for tid in list(unmatched_tracks):
            self.tracks[tid].missed_frames += 1
            if (t_sec - self.tracks[tid].last_seen_t) > 0.9:
                del self.tracks[tid]

        return active_ids

    def step_frame(
        self,
        frame_bgr: np.ndarray,
        t_sec: float,
        enable_deep_fusion: bool = True,
        enable_far_scan: bool | None = None,
        caution_threshold: float = 0.45,
        danger_threshold: float = 0.72,
        return_features: bool = False,
    ) -> dict[str, Any]:
        """Run 1 real-time causal Level-2 ADAS frame."""
        t0 = time.perf_counter()
        img_h, img_w = frame_bgr.shape[:2]

        if self.last_t >= 0 and t_sec < self.last_t - 0.15:
            self.reset()
        dt = float(np.clip(t_sec - self.last_t, 0.03, 0.40)) if self.last_t >= 0 else 0.10
        self.last_t = t_sec
        self.frame_counter += 1

        use_far = self.enable_far_scan if enable_far_scan is None else bool(enable_far_scan)

        # 1. Detect all vehicles (Full-Frame YOLO11m + Smart Horizon Far-Scan)
        dets = self._detect_with_far_scan(frame_bgr, use_far_scan=use_far)

        # 2. Global Motion Compensation (GMC), Ego Speed/Yaw, & Environment (Night / Rain-Fog / Glare)
        det_boxes = [(d[0], d[1], d[2], d[3]) for d in dets]
        env = self.env_est.step(frame_bgr, t_sec, det_boxes)
        ego_speed = float(env["ego_speed_mps"])
        ego_accel = float(env["ego_accel_mps2"])
        ego_yaw = float(env["ego_yaw_rad_s"])
        night_s = float(env["night_score"])
        fog_rain_s = float(env["fog_rain_score"])
        # Weather safety multiplier (rain/night increases stopping distance!)
        weather_mult = 1.0 + 0.28 * fog_rain_s + 0.18 * night_s

        # 3. Camera-Compensated 2nd-Order Kalman Tracking
        active_ids = self._associate_and_update_tracks(
            dets, t_sec, dt, float(env["cam_dx"]), float(env["cam_dy"]), img_w, img_h
        )

        # 4. Per-Vehicle Physical Risk Evaluation (Ego-TTC + Accel + THW Tailgate + Brake Lights + Cut-In)
        kin_map: dict[int, dict[str, float]] = {}
        ego_reasons: list[tuple[float, int, str]] = []
        per_track_risk: dict[int, float] = {tid: 0.0 for tid in active_ids}
        per_track_ttc: dict[int, float | None] = {tid: None for tid in active_ids}
        per_track_thw: dict[int, float | None] = {tid: None for tid in active_ids}
        per_track_reason: dict[int, str] = {tid: "" for tid in active_ids}
        per_track_tag: dict[int, str] = {tid: "" for tid in active_ids}

        # Aggregates for 40-D learned physics vector
        n_ego_corridor = 0
        n_close_15m = 0
        min_dist_ego = 120.0
        min_ttc_ego = 10.0
        max_exp_rate = 0.0
        max_closing_ego = 0.0
        max_decel_rel = 0.0
        max_thw_hazard = 0.0
        max_cutin_score = 0.0
        max_brake_cue = 0.0
        max_oncoming_score = 0.0
        max_vuln_hazard = 0.0
        max_far_hazard = 0.0
        n_braking_ahead = 0
        max_abn_aspect = 0.0
        max_stall_hazard = 0.0
        rel_speeds: list[float] = []

        # Slow urban factor suppresses false alarms when crawling <16 km/h past buses/parked cars
        slow_urban_damp = 0.55 if ego_speed < 4.2 else (0.78 if ego_speed < 7.0 else 1.0)

        for tid in active_ids:
            st = self.tracks[tid]
            obs = st.history[-1]
            info = ROAD_CLASSES.get(st.cls_id, ROAD_CLASSES[2])
            label_vi = info["vi"]

            if obs.dist_m <= 15.0:
                n_close_15m += 1

            # Dynamic curved ego-lane center at this vehicle's distance!
            # Curves with ego_yaw so turning on a bend doesn't falsely flag adjacent cars
            t_reach = obs.dist_m / max(ego_speed, 6.0)
            lane_center_x = float(np.clip(0.45 * ego_yaw * min(t_reach, 3.0) * obs.dist_m * 0.25, -4.5, 4.5))
            rel_x_lane = obs.x_m - lane_center_x
            in_ego_lane = abs(rel_x_lane) <= 2.10

            if in_ego_lane:
                n_ego_corridor += 1
                min_dist_ego = min(min_dist_ego, obs.dist_m)

            # Detect rear brake-light flare on vehicles ahead within 45m
            if obs.dist_m <= 45.0 and abs(rel_x_lane) <= 5.5 and st.cls_id in (2, 5, 7):
                cue, new_ema = detect_brake_light_cue(
                    frame_bgr, obs.x1, obs.y1, obs.x2, obs.y2, st.red_ema, night_score=night_s
                )
                st.red_ema = new_ema
                st.brake_cue = 0.65 * cue + 0.35 * st.brake_cue
            else:
                st.brake_cue *= 0.7

            if st.brake_cue >= 0.45 and obs.dist_m <= 45.0:
                n_braking_ahead += 1
            if in_ego_lane:
                max_brake_cue = max(max_brake_cue, st.brake_cue)

            # Abnormal rollover / sideways spinout aspect ratio surge
            if st.base_aspect is not None and st.hits >= 4 and st.cls_id in (2, 5, 7):
                asp_chg = abs(obs.aspect - st.base_aspect) / max(st.base_aspect, 0.4)
                if asp_chg > 0.35 and obs.dist_m <= 65.0:
                    max_abn_aspect = max(max_abn_aspect, float(np.clip((asp_chg - 0.30) / 0.55, 0.0, 1.0)))

            kin = st.kinematics()
            if kin is None:
                continue
            kin_map[tid] = kin
            rel_speeds.append(min(40.0, abs(kin["vz_m"]) + abs(kin["vx_m"])))

            pred_rel_x_12 = rel_x_lane + kin["vx_m"] * 1.2
            entering_ego_lane = (
                (not in_ego_lane)
                and (abs(rel_x_lane) <= 7.2)
                and (abs(pred_rel_x_12) <= 2.05)
                and ((rel_x_lane > 0 and kin["vx_m"] < -1.15) or (rel_x_lane < 0 and kin["vx_m"] > 1.15))
            )

            not_clipped = (obs.y2 < img_h * 0.96) and (obs.x1 > img_w * 0.02) and (obs.x2 < img_w * 0.98)
            exp_rate = max(kin["dh_rel"], 0.72 * kin["dw_rel"]) if not_clipped else kin["dw_rel"]

            risk_i = 0.0
            reason_i = ""
            tag_i = ""
            ttc_i: float | None = None

            # 4A. Acceleration-Aware Forward Collision & Hard Braking (Ego-TTC)
            if (in_ego_lane or entering_ego_lane) and obs.dist_m <= 55.0:
                max_exp_rate = max(max_exp_rate, exp_rate)
                closing_v = -kin["vz_m"]
                max_closing_ego = max(max_closing_ego, closing_v)
                if kin["az_m"] < -1.0:
                    max_decel_rel = max(max_decel_rel, -kin["az_m"])

                ttc_kin = _solve_accel_ttc(obs.dist_m, kin["vz_m"], kin["az_m"])
                ttc_opt = (1.0 / exp_rate) if exp_rate > 0.13 else None
                if ttc_opt is not None and ttc_kin is not None:
                    ttc_i = float(np.clip(0.55 * ttc_opt + 0.45 * ttc_kin, 0.12, 7.0))
                elif ttc_opt is not None:
                    ttc_i = float(np.clip(ttc_opt, 0.12, 7.0))
                elif ttc_kin is not None and closing_v > 2.2:
                    ttc_i = float(np.clip(ttc_kin, 0.12, 7.0))

                if ttc_i is not None:
                    per_track_ttc[tid] = ttc_i
                    min_ttc_ego = min(min_ttc_ego, ttc_i)
                    # Brake light or hard deceleration gives earlier alert boost
                    brake_boost = 0.11 * st.brake_cue + (0.08 if kin["az_m"] < -2.5 else 0.0)
                    t_danger = 1.35 * weather_mult
                    t_caution = 2.65 * weather_mult
                    if ttc_i <= t_danger:
                        risk_i = max(risk_i, float(np.clip(0.84 + brake_boost, 0.84, 0.96)))
                        tag_i = "PHANH GẤP" if st.brake_cue >= 0.45 else "TTC NGUY HIỂM"
                        reason_i = f"{label_vi} #{tid} lao sát / phanh gấp (TTC {ttc_i:.1f}s)"
                    elif ttc_i <= t_caution:
                        r_mid = 0.46 + 0.36 * (t_caution - ttc_i) / max(t_caution - t_danger, 0.3) + brake_boost
                        risk_i = max(risk_i, float(np.clip(r_mid, 0.46, 0.88)))
                        tag_i = "PHANH" if st.brake_cue >= 0.45 else "THU HẸP"
                        reason_i = f"{label_vi} #{tid} giảm tốc nhanh (TTC {ttc_i:.1f}s, {obs.dist_m:.0f}m)"

                # Oncoming wrong-way vehicle inside ego corridor (extreme closing speed)
                if in_ego_lane and closing_v > 14.0 and exp_rate > 0.25 and obs.dist_m <= 50.0:
                    onc = float(np.clip((closing_v - 12.0) / 14.0, 0.4, 1.0))
                    max_oncoming_score = max(max_oncoming_score, onc)
                    risk_i = max(risk_i, 0.92)
                    tag_i = "NGƯỢC CHIỀU"
                    reason_i = f"{label_vi} #{tid} đi ngược chiều / lao thẳng ({obs.dist_m:.0f}m)!"

                # Stalled car on fast highway ahead
                if in_ego_lane and ego_speed >= 14.0 and closing_v >= 0.75 * ego_speed and obs.dist_m <= 45.0:
                    max_stall_hazard = max(max_stall_hazard, 0.85)

            # 4B. Same-Speed Tailgating Hazard (Time Headway THW = dist / ego_speed)
            if in_ego_lane and obs.dist_m <= 36.0 and ego_speed >= 7.5:
                thw_s = obs.dist_m / max(ego_speed, 1.0)
                per_track_thw[tid] = thw_s
                safe_thw = 1.35 * weather_mult
                if thw_s < safe_thw:
                    thw_r = float(np.clip(0.44 + 0.42 * (safe_thw - thw_s) / safe_thw + 0.14 * st.brake_cue, 0.44, 0.90))
                    max_thw_hazard = max(max_thw_hazard, thw_r)
                    if thw_r > risk_i:
                        risk_i = thw_r
                        tag_i = "BÁM ĐUÔI"
                        reason_i = f"Bám sát {label_vi} #{tid} ({obs.dist_m:.0f}m @ ~{env['ego_kmh']:.0f}km/h, THW {thw_s:.1f}s)"

            # 4C. Very close bumper proximity (modulated by slow_urban_damp to cut tight-street FP!)
            if in_ego_lane and obs.dist_m < 5.8 and kin["vz_m"] < -0.7:
                prox_r = 0.86 * slow_urban_damp
                if prox_r > risk_i:
                    risk_i = prox_r
                    tag_i = "QUÁ SÁT"
                    reason_i = f"{label_vi} #{tid} quá sát đầu xe ({obs.dist_m:.1f}m)"

            # 4D. Sudden Lateral Cut-In / Vulnerable Road User Crossing
            if entering_ego_lane and obs.dist_m <= 32.0:
                lat_ttc = abs(rel_x_lane) / max(abs(kin["vx_m"]), 0.5)
                if lat_ttc <= 1.9:
                    vuln_bonus = 0.12 if info["vulnerable"] else 0.0
                    cut_r = float(np.clip((0.50 + 0.36 * (1.9 - lat_ttc) / 1.9 + vuln_bonus) * (0.85 if ego_speed < 3.5 else 1.0), 0.45, 0.94))
                    max_cutin_score = max(max_cutin_score, cut_r)
                    if info["vulnerable"]:
                        max_vuln_hazard = max(max_vuln_hazard, cut_r)
                    if cut_r > risk_i:
                        risk_i = cut_r
                        ttc_i = min(ttc_i, lat_ttc) if ttc_i is not None else lat_ttc
                        per_track_ttc[tid] = ttc_i
                        tag_i = "CẮT LÀN"
                        reason_i = f"{label_vi} #{tid} tạt đầu / cắt làn gấp ({obs.dist_m:.0f}m, ~{lat_ttc:.1f}s)"

            if st.far_scan and risk_i > 0:
                max_far_hazard = max(max_far_hazard, risk_i)

            if risk_i > 0:
                per_track_risk[tid] = max(per_track_risk[tid], risk_i)
                per_track_reason[tid] = reason_i
                per_track_tag[tid] = tag_i
                ego_reasons.append((risk_i, tid, reason_i))

        # 5. Camera-Compensated 2nd-Order V2V Pairwise Collision Prediction (incl. Far Horizon!)
        v2v_alerts: list[dict[str, Any]] = []
        max_v2v_risk = 0.0
        min_v2v_tcpa = 10.0
        max_v2v_pred_iou = 0.0
        max_v2v_cur_iou = 0.0
        max_v2v_closing = 0.0

        n_act = len(active_ids)
        for idx_a in range(n_act):
            tid_a = active_ids[idx_a]
            if tid_a not in kin_map:
                continue
            st_a = self.tracks[tid_a]
            obs_a = st_a.history[-1]
            kin_a = kin_map[tid_a]
            if st_a.hits < 3 or kin_a["dt_span"] < 0.18:
                continue

            for idx_b in range(idx_a + 1, n_act):
                tid_b = active_ids[idx_b]
                if tid_b not in kin_map:
                    continue
                st_b = self.tracks[tid_b]
                obs_b = st_b.history[-1]
                kin_b = kin_map[tid_b]
                if st_b.hits < 3 or kin_b["dt_span"] < 0.18:
                    continue

                # Ground-plane depth consistency
                max_h = max(obs_a.h, obs_b.h)
                if abs(obs_a.y2 - obs_b.y2) > 0.68 * max_h:
                    continue
                h_ratio = obs_a.h / max(obs_b.h, 1.0)
                if h_ratio < 0.32 or h_ratio > 3.15:
                    continue

                scale = 0.5 * (max(obs_a.w, obs_a.h) + max(obs_b.w, obs_b.h))
                dp_x = obs_b.cx - obs_a.cx
                dp_y = obs_b.cy - obs_a.cy
                dist_now = math.hypot(dp_x, dp_y)
                if dist_now > scale * 5.8:
                    continue

                dv_x = kin_b["vx_px"] - kin_a["vx_px"]
                dv_y = kin_b["vy_px"] - kin_a["vy_px"]
                dv_sq = dv_x * dv_x + dv_y * dv_y
                dot = dp_x * dv_x + dp_y * dv_y

                cur_iou = _box_iou((obs_a.x1, obs_a.y1, obs_a.x2, obs_a.y2), (obs_b.x1, obs_b.y1, obs_b.x2, obs_b.y2))
                v2v_risk = 0.0
                tcpa = 0.0

                if dot < 0 and dv_sq > 1e-4:
                    closing_norm = (-dot / max(dist_now, 1.0)) / max(scale, 8.0)
                    # Slightly stricter closing threshold during sharp camera turns to prevent turn FP
                    turn_guard = 0.58 + 0.35 * min(1.0, abs(ego_yaw))
                    if closing_norm >= turn_guard:
                        tcpa = float(np.clip(-dot / dv_sq, 0.05, 2.2))
                        # 2nd-order projected positions at tcpa
                        pa_x = obs_a.cx + kin_a["vx_px"] * tcpa + 0.25 * float(np.clip(kin_a["ax_px"], -150, 150)) * tcpa * tcpa
                        pa_y = obs_a.cy + kin_a["vy_px"] * tcpa + 0.25 * float(np.clip(kin_a["ay_px"], -120, 120)) * tcpa * tcpa
                        pb_x = obs_b.cx + kin_b["vx_px"] * tcpa + 0.25 * float(np.clip(kin_b["ax_px"], -150, 150)) * tcpa * tcpa
                        pb_y = obs_b.cy + kin_b["vy_px"] * tcpa + 0.25 * float(np.clip(kin_b["ay_px"], -120, 120)) * tcpa * tcpa
                        d_min_norm = math.hypot(pb_x - pa_x, pb_y - pa_y) / max(scale, 8.0)

                        box_a_p = (pa_x - obs_a.w * 0.5, pa_y - obs_a.h * 0.5, pa_x + obs_a.w * 0.5, pa_y + obs_a.h * 0.5)
                        box_b_p = (pb_x - obs_b.w * 0.5, pb_y - obs_b.h * 0.5, pb_x + obs_b.w * 0.5, pb_y + obs_b.h * 0.5)
                        pred_iou = _box_iou(box_a_p, box_b_p, margin=0.12)

                        if (pred_iou >= 0.09 or d_min_norm <= 0.60) and tcpa <= 2.1:
                            urgency = (2.1 - tcpa) / 2.1
                            closeness = max(pred_iou * 2.2, max(0.0, 1.0 - d_min_norm))
                            speed_boost = min(1.0, (closing_norm - 0.50) / 1.5)
                            v2v_risk = float(np.clip(0.46 + 0.28 * urgency + 0.18 * closeness + 0.12 * speed_boost, 0.46, 0.96))
                            max_v2v_pred_iou = max(max_v2v_pred_iou, pred_iou)
                            max_v2v_closing = max(max_v2v_closing, closing_norm)

                if cur_iou >= 0.24 and abs(obs_a.y2 - obs_b.y2) <= 0.38 * max_h:
                    rel_speed_norm = math.sqrt(dv_sq) / max(scale, 8.0)
                    if rel_speed_norm >= 0.65:
                        v2v_risk = max(v2v_risk, 0.86)
                        tcpa = min(tcpa, 0.2) if tcpa > 0 else 0.1
                        max_v2v_cur_iou = max(max_v2v_cur_iou, cur_iou)

                if v2v_risk >= 0.46:
                    min_v2v_tcpa = min(min_v2v_tcpa, tcpa)
                    if st_a.far_scan or st_b.far_scan:
                        max_far_hazard = max(max_far_hazard, v2v_risk)
                    lbl_a = ROAD_CLASSES.get(st_a.cls_id, ROAD_CLASSES[2])["vi"]
                    lbl_b = ROAD_CLASSES.get(st_b.cls_id, ROAD_CLASSES[2])["vi"]
                    imp_x = 0.5 * ((obs_a.cx + kin_a["vx_px"] * tcpa) + (obs_b.cx + kin_b["vx_px"] * tcpa))
                    imp_y = 0.5 * ((obs_a.cy + kin_a["vy_px"] * tcpa) + (obs_b.cy + kin_b["vy_px"] * tcpa))
                    reason_pair = f"{lbl_a} #{tid_a} & {lbl_b} #{tid_b} hội tụ va chạm phía trước (TTC {tcpa:.1f}s)"
                    v2v_alerts.append(
                        {
                            "id_a": tid_a,
                            "id_b": tid_b,
                            "tcpa": round(tcpa, 2),
                            "risk": round(v2v_risk, 4),
                            "pt_a": [round(obs_a.cx / img_w, 4), round(obs_a.cy / img_h, 4)],
                            "pt_b": [round(obs_b.cx / img_w, 4), round(obs_b.cy / img_h, 4)],
                            "impact_pt": [
                                round(float(np.clip(imp_x / img_w, 0.0, 1.0)), 4),
                                round(float(np.clip(imp_y / img_h, 0.0, 1.0)), 4),
                            ],
                            "reason": reason_pair,
                        }
                    )
                    per_track_risk[tid_a] = max(per_track_risk[tid_a], v2v_risk)
                    per_track_risk[tid_b] = max(per_track_risk[tid_b], v2v_risk)
                    if not per_track_tag[tid_a]:
                        per_track_tag[tid_a] = "V2V"
                    if not per_track_tag[tid_b]:
                        per_track_tag[tid_b] = "V2V"
                    if not per_track_reason[tid_a]:
                        per_track_reason[tid_a] = f"Hội tụ với #{tid_b} ({tcpa:.1f}s)"
                    if not per_track_reason[tid_b]:
                        per_track_reason[tid_b] = f"Hội tụ với #{tid_a} ({tcpa:.1f}s)"
                    max_v2v_risk = max(max_v2v_risk, v2v_risk)

        v2v_alerts.sort(key=lambda a: a["risk"], reverse=True)
        cluster_brake = float(np.clip((n_braking_ahead - 1) / 2.0, 0.0, 1.0))

        # 6. Online Causal TSM Visual Embedding (512-D) + Raw Visual Risk
        raw_deep = 0.0
        tsm_feat = np.zeros((512,), dtype=np.float32)
        if enable_deep_fusion and self.tsm is not None:
            raw_deep, _, tsm_feat = self.tsm.step_frame_with_features(frame_bgr, ema_alpha=0.60)

        raw_ego = max((r for r, _, _ in ego_reasons), default=0.0)

        # 7. Assemble Exact 40-D Normalized Physics + Interaction + Environment Vector
        # Top-2 highest-threat tracked vehicles
        ranked_tids = sorted(
            active_ids,
            key=lambda tid: (per_track_risk[tid], -self.tracks[tid].history[-1].dist_m),
            reverse=True,
        )

        def obj_sig(rank_idx: int) -> tuple[float, float, float, float]:
            if rank_idx >= len(ranked_tids):
                return 0.0, 1.0, 0.0, 0.0
            tid = ranked_tids[rank_idx]
            ob = self.tracks[tid].history[-1]
            kn = kin_map.get(tid)
            d_inv = float(np.clip(5.0 / max(ob.dist_m, 2.0), 0.0, 2.5))
            lat_n = float(np.clip(abs(ob.x_m) / 10.0, 0.0, 1.5))
            cl_n = float(np.clip((-kn["vz_m"]) / 25.0, -0.5, 2.0)) if kn else 0.0
            ac_n = float(np.clip((-kn["az_m"]) / 10.0, -1.0, 2.0)) if kn else 0.0
            return d_inv, lat_n, cl_n, ac_n

        t1_d, t1_x, t1_v, t1_a = obj_sig(0)
        t2_d, t2_x, t2_v, _ = obj_sig(1)

        phys_vec = np.array(
            [
                env["brightness"],
                night_s,
                env["glare_score"],
                fog_rain_s,
                float(np.clip(ego_speed / 35.0, 0.0, 1.5)),
                float(np.clip(ego_accel / 8.0, -1.0, 1.0)),
                float(np.clip(abs(ego_yaw), 0.0, 1.2)),
                float(np.clip(len(active_ids) / 15.0, 0.0, 1.5)),
                float(np.clip(n_ego_corridor / 5.0, 0.0, 1.5)),
                float(np.clip(n_close_15m / 6.0, 0.0, 1.5)),
                float(np.clip(5.0 / max(min_dist_ego, 2.0), 0.0, 2.5)) if n_ego_corridor > 0 else 0.0,
                float(np.clip(0.5 / max(min_ttc_ego, 0.25), 0.0, 2.0)) if min_ttc_ego < 9.5 else 0.0,
                float(np.clip(max_exp_rate, -0.5, 2.0)),
                float(np.clip(max_closing_ego / 25.0, -0.5, 2.0)),
                float(np.clip(max_decel_rel / 10.0, 0.0, 2.0)),
                max_thw_hazard,
                max_cutin_score,
                max_brake_cue,
                max_oncoming_score,
                raw_ego,
                max_vuln_hazard,
                max_far_hazard,
                max_v2v_risk,
                float(np.clip(0.5 / max(min_v2v_tcpa, 0.25), 0.0, 2.0)) if min_v2v_tcpa < 9.5 else 0.0,
                max_v2v_pred_iou,
                max_v2v_cur_iou,
                float(np.clip(len(v2v_alerts) / 4.0, 0.0, 1.5)),
                float(np.clip(max_v2v_closing / 2.0, 0.0, 2.0)),
                cluster_brake,
                max_abn_aspect,
                max_stall_hazard,
                float(np.clip((np.mean(rel_speeds) if rel_speeds else 0.0) / 20.0, 0.0, 2.0)),
                t1_d,
                t1_x,
                t1_v,
                t1_a,
                t2_d,
                t2_x,
                t2_v,
                raw_deep,
            ],
            dtype=np.float32,
        )
        phys_vec = np.nan_to_num(phys_vec, nan=0.0, posinf=2.0, neginf=-1.0)

        # 8. Trained CausalPhysicsVisionNet Inference (when Level 2 checkpoint is loaded!)
        risk_ai_v2: float | None = None
        aux_probs: list[float] | None = None
        if self.fusion_net is not None and enable_deep_fusion:
            p_in = phys_vec.copy()
            if self.fusion_mean is not None and self.fusion_std is not None:
                p_in = np.clip((p_in - self.fusion_mean) / self.fusion_std, -6.0, 6.0)
            dev = torch.device(self.device_str)
            p_t = torch.from_numpy(p_in).to(dev).view(1, 1, -1)
            v_t = torch.from_numpy(tsm_feat).to(dev).view(1, 1, -1) if self.fusion_net.use_vision else None
            r_logit, a_logits, self.fusion_state = self.fusion_net.step_online(p_t, v_t, self.fusion_state)
            raw_ai_v2 = float(torch.sigmoid(r_logit / max(self.fusion_temp, 0.25)).item())
            self.ema_ai_v2 = (
                max(raw_ai_v2, 0.72 * raw_ai_v2 + 0.28 * self.ema_ai_v2)
                if raw_ai_v2 > self.ema_ai_v2
                else (0.45 * raw_ai_v2 + 0.55 * self.ema_ai_v2)
            )
            risk_ai_v2 = float(self.ema_ai_v2)
            aux_probs = [round(float(x), 3) for x in torch.sigmoid(a_logits).squeeze(0).cpu().tolist()]

        # Fast-attack, smooth-decay causal EMA on physical channels
        self.ema_ego = max(raw_ego, 0.72 * raw_ego + 0.28 * self.ema_ego) if raw_ego > self.ema_ego else (0.42 * raw_ego + 0.58 * self.ema_ego)
        self.ema_v2v = max(max_v2v_risk, 0.72 * max_v2v_risk + 0.28 * self.ema_v2v) if max_v2v_risk > self.ema_v2v else (0.42 * max_v2v_risk + 0.58 * self.ema_v2v)
        self.ema_deep = 0.58 * raw_deep + 0.42 * self.ema_deep

        # Calibrated Final Risk Fusion:
        # When Level 2 trained AI is loaded, it acts as the smart false-alarm-aware brain,
        # while extreme physical hazards (TTC < 1.3s, severe V2V >= 0.80, oncoming, tailgate) retain guardrail priority!
        if risk_ai_v2 is not None:
            hard_phys = max(
                self.ema_ego if (min_ttc_ego <= 1.5 or max_oncoming_score >= 0.5 or max_cutin_score >= 0.72) else self.ema_ego * 0.78,
                self.ema_v2v if max_v2v_risk >= 0.76 else self.ema_v2v * 0.80,
                max_thw_hazard * 0.85,
            )
            risk_total = float(np.clip(max(risk_ai_v2, hard_phys), 0.0, 0.99))
            deep_display = risk_ai_v2
        else:
            weighted_deep = 0.82 * self.ema_deep if enable_deep_fusion else 0.0
            risk_total = float(np.clip(max(self.ema_ego, self.ema_v2v, weighted_deep), 0.0, 0.99))
            deep_display = float(self.ema_deep)

        # Primary human-readable warning reason & active hazard tags
        hazard_tags: list[str] = []
        if max_oncoming_score >= 0.5:
            hazard_tags.append("NGƯỢC CHIỀU")
        if max_cutin_score >= 0.52:
            hazard_tags.append("CẮT LÀN")
        if max_thw_hazard >= 0.48:
            hazard_tags.append("BÁM ĐUÔI SÁT")
        if max_brake_cue >= 0.45 or cluster_brake >= 0.5:
            hazard_tags.append("PHANH GẤP")
        if max_v2v_risk >= 0.50:
            hazard_tags.append("VA CHẠM PHÍA TRƯỚC")

        primary_source = "safe"
        primary_reason = f"{env['time_tag']} · {env['road_tag']} (~{env['ego_kmh']:.0f} km/h) — Khoảng cách an toàn"
        if risk_total >= caution_threshold:
            if self.ema_v2v >= self.ema_ego and self.ema_v2v >= deep_display and v2v_alerts:
                primary_source = "v2v"
                primary_reason = f"CẢNH BÁO 2 XE PHÍA TRƯỚC: {v2v_alerts[0]['reason']}"
            elif self.ema_ego >= deep_display and ego_reasons:
                primary_source = "ego"
                best_ego = max(ego_reasons, key=lambda x: x[0])
                primary_reason = f"CẢNH BÁO XE MÌNH: {best_ego[2]}"
            elif risk_ai_v2 is not None and risk_ai_v2 >= caution_threshold:
                primary_source = "ai_fusion_v2"
                extra = f" ({', '.join(hazard_tags[:2])})" if hazard_tags else ""
                primary_reason = f"AI Vật lý + Thị giác cảnh báo sớm{extra}: {risk_ai_v2*100:.0f}%"
            elif enable_deep_fusion and deep_display >= caution_threshold:
                primary_source = "deep_tsm"
                primary_reason = f"Cảnh báo ngữ cảnh toàn cảnh (Causal TSM: {deep_display*100:.0f}%)"

        level = 2 if risk_total >= danger_threshold else (1 if risk_total >= caution_threshold else 0)

        # Serialize tracked objects with Kalman-smoothed boxes & curved 1.2s trajectories
        tracks_out = []
        for tid in active_ids:
            st = self.tracks[tid]
            obs = st.history[-1]
            info = ROAD_CLASSES.get(st.cls_id, ROAD_CLASSES[2])
            r_val = per_track_risk[tid]
            st.ema_risk = max(r_val, 0.62 * r_val + 0.38 * st.ema_risk) if r_val > st.ema_risk else (0.38 * r_val + 0.62 * st.ema_risk)

            status = "danger" if st.ema_risk >= danger_threshold else ("caution" if st.ema_risk >= caution_threshold else "safe")
            trail = [[round(o.cx / img_w, 4), round(o.y2 / img_h, 4)] for o in list(st.history)[-10:]]

            pred_pos = None
            pred_curve: list[list[float]] = []
            kin = kin_map.get(tid)
            if kin is not None and kin["speed_px"] > 10.0:
                curve_px = st.kf.predict_curve(horizon_sec=1.2, steps=4)
                pred_curve = [
                    [round(float(np.clip(px / img_w, 0.0, 1.0)), 4), round(float(np.clip(py / img_h, 0.0, 1.0)), 4)]
                    for px, py in curve_px
                ]
                pred_pos = pred_curve[-1]

            t_reach = obs.dist_m / max(ego_speed, 6.0)
            lane_cx = float(np.clip(0.45 * ego_yaw * min(t_reach, 3.0) * obs.dist_m * 0.25, -4.5, 4.5))
            rel_x = obs.x_m - lane_cx
            lane = "ego" if abs(rel_x) <= 2.10 else ("left" if rel_x < 0 else "right")

            tracks_out.append(
                {
                    "id": tid,
                    "cls": info["en"],
                    "label_vi": info["vi"],
                    "conf": round(st.conf, 2),
                    "bbox": [
                        round(float(np.clip(obs.x1 / img_w, 0.0, 1.0)), 4),
                        round(float(np.clip(obs.y1 / img_h, 0.0, 1.0)), 4),
                        round(float(np.clip(obs.x2 / img_w, 0.0, 1.0)), 4),
                        round(float(np.clip(obs.y2 / img_h, 0.0, 1.0)), 4),
                    ],
                    "dist_m": round(obs.dist_m, 1),
                    "lane": lane,
                    "ttc_ego": round(per_track_ttc[tid], 2) if per_track_ttc[tid] is not None else None,
                    "thw_s": round(per_track_thw[tid], 2) if per_track_thw[tid] is not None else None,
                    "accel_mps2": round(st.ema_az, 1),
                    "brake_on": bool(st.brake_cue >= 0.45),
                    "far_scan": bool(st.far_scan),
                    "tag": per_track_tag[tid],
                    "risk": round(st.ema_risk, 3),
                    "status": status,
                    "reason": per_track_reason[tid],
                    "trail": trail,
                    "pred_pos": pred_pos,
                    "pred_curve": pred_curve,
                }
            )

        latency_ms = (time.perf_counter() - t0) * 1000.0
        payload: dict[str, Any] = {
            "type": "adas_frame",
            "t": round(t_sec, 3),
            "latency_ms": round(latency_ms, 1),
            "device": self.device_str,
            "engine_version": "v2_learned_fusion" if self.fusion_net is not None else "v2_physics_tsm",
            "n_vehicles": len(tracks_out),
            "level": level,
            "risk_total": round(risk_total, 4),
            "risk_ego": round(float(self.ema_ego), 4),
            "risk_v2v": round(float(self.ema_v2v), 4),
            "risk_deep": round(deep_display, 4),
            "risk_ai_v2": round(risk_ai_v2, 4) if risk_ai_v2 is not None else None,
            "aux_probs": aux_probs,
            "primary_source": primary_source,
            "primary_reason": primary_reason,
            "hazard_tags": hazard_tags,
            "env": {
                "time_tag": env["time_tag"],
                "weather_tag": env["weather_tag"],
                "road_tag": env["road_tag"],
                "ego_kmh": env["ego_kmh"],
                "ego_accel_mps2": env["ego_accel_mps2"],
                "ego_yaw_rad_s": env["ego_yaw_rad_s"],
                "night_score": env["night_score"],
                "fog_rain_score": env["fog_rain_score"],
            },
            "corridor_poly": build_curved_corridor_polygon(ego_yaw),
            "caution_threshold": round(caution_threshold, 3),
            "danger_threshold": round(danger_threshold, 3),
            "tracks": tracks_out,
            "v2v_alerts": v2v_alerts[:4],
        }

        if return_features:
            # Weakly supervised 5-channel physical target cues for multi-task auxiliary training
            aux_targets = np.array(
                [
                    1.0 if (min_ttc_ego <= 2.2 or max_oncoming_score >= 0.5) else 0.0,
                    1.0 if max_thw_hazard >= 0.55 else 0.0,
                    1.0 if max_cutin_score >= 0.55 else 0.0,
                    1.0 if max_v2v_risk >= 0.55 else 0.0,
                    1.0 if (max_brake_cue >= 0.45 or cluster_brake >= 0.5 or max_abn_aspect >= 0.45) else 0.0,
                ],
                dtype=np.float32,
            )
            payload["phys_vec"] = phys_vec
            payload["tsm_feat"] = tsm_feat
            payload["aux_targets"] = aux_targets

        return payload
