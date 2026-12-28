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

from src.depth_3d import MetricDepth3DEstimator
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

# COCO traffic-relevant classes (with physical 3D dimensions for road-plane V2V & lane checks)
ROAD_CLASSES: dict[int, dict[str, Any]] = {
    0: {"en": "person", "vi": "Người đi bộ", "height_m": 1.70, "width_m": 0.55, "length_m": 0.60, "vulnerable": True},
    1: {"en": "bicycle", "vi": "Xe đạp", "height_m": 1.45, "width_m": 0.65, "length_m": 1.75, "vulnerable": True},
    2: {"en": "car", "vi": "Ô tô", "height_m": 1.50, "width_m": 1.85, "length_m": 4.50, "vulnerable": False},
    3: {"en": "motorcycle", "vi": "Xe máy", "height_m": 1.35, "width_m": 0.80, "length_m": 2.10, "vulnerable": True},
    5: {"en": "bus", "vi": "Xe buýt", "height_m": 3.05, "width_m": 2.55, "length_m": 10.50, "vulnerable": False},
    7: {"en": "truck", "vi": "Xe tải", "height_m": 2.95, "width_m": 2.45, "length_m": 8.20, "vulnerable": False},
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
    was_outside_lane: bool = False
    cutin_until_t: float = -1.0

    def record_observation(
        self,
        t: float,
        dist_m: float,
        x_m: float,
        conf: float,
        far_scan: bool,
        is_occluded: bool = False,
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
            # Lock 1: Responsive EMA when unoccluded (cuts lag on fast chargers); heavily damped when occluded
            d_alpha = 0.22 if is_occluded else 0.65
            self.ema_dist = d_alpha * dist_m + (1.0 - d_alpha) * self.ema_dist
            raw_vz = float(np.clip((self.ema_dist - prev_d) / dt, -45.0, 45.0))
            if is_occluded and self.history:
                px_shift = abs(cx - self.history[-1].cx) + abs(cy - self.history[-1].cy)
                if px_shift < 5.0:
                    raw_vz *= 0.20
            self.prev_vz = self.ema_vz
            vz_alpha = 0.30 if is_occluded else 0.62
            self.ema_vz = vz_alpha * raw_vz + (1.0 - vz_alpha) * self.ema_vz
            raw_az = float(np.clip((self.ema_vz - self.prev_vz) / dt, -18.0, 18.0))
            self.ema_az = 0.35 * raw_az + 0.65 * self.ema_az

            if self.history:
                raw_vx_m = float(np.clip((x_m - self.history[-1].x_m) / dt, -22.0, 22.0))
                if is_occluded:
                    raw_vx_m *= 0.35
                self.ema_vx_m = 0.68 * raw_vx_m + 0.32 * self.ema_vx_m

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
        imgsz: int = 960,
        far_imgsz: int = 576,
        conf: float = 0.16,
        enable_far_scan: bool = False,
        enable_depth_3d: bool = True,
        depth_stride: int = 3,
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
        self.enable_depth_3d = bool(enable_depth_3d)
        self.depth_stride = max(1, int(depth_stride))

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

        # Metric 3D Depth Estimator (Depth-Anything-V2-Metric-Outdoor-Small FP16)
        self.depth_3d: MetricDepth3DEstimator | None = None
        if self.enable_depth_3d:
            try:
                self.depth_3d = MetricDepth3DEstimator(device=self.device_str)
            except Exception:
                self.depth_3d = None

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
        self.prev_brightness: float | None = None
        self.prev_risk_total: float = 0.0
        self.danger_streak: int = 0
        self.depth_scale: float = 0.55  # Auto-calibrates wide-angle dashcam FOV to Depth-Anything-V2 metric scale
        self.horizon_y: float = 0.55    # Auto-calibrated per-camera road vanishing-point Y (keeps corridor flat on road)
        self._horizon_updates: int = 0
        self._cached_depth_map: np.ndarray | None = None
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
        self.prev_brightness = None
        self.prev_risk_total = 0.0
        self.danger_streak = 0
        self.depth_scale = 0.55
        self.horizon_y = 0.55
        self._horizon_updates = 0
        self._cached_depth_map = None
        self.frame_counter = 0
        self.last_t = -1.0
        self.fusion_state = None
        if self.tsm is not None:
            self.tsm.reset()
        if getattr(self, "depth_3d", None) is not None:
            self.depth_3d.reset()

    def _estimate_distance_and_lateral(
        self,
        cls_id: int,
        x1: float,
        y1: float,
        x2: float,
        y2: float,
        img_w: int,
        img_h: int,
        depth_map: np.ndarray | None = None,
        is_occluded: bool = False,
    ) -> tuple[float, float]:
        info = ROAD_CLASSES.get(cls_id, ROAD_CLASSES[2])
        cx = 0.5 * (x1 + x2)
        w_px = max(6.0, x2 - x1)
        h_px = max(6.0, y2 - y1)
        fx = 0.65 * img_w
        fy = 1.15 * img_h
        dist_h = (fy * info["height_m"]) / max(h_px, 5.0)
        dist_w = (fx * info["width_m"]) / max(w_px, 6.0)
        aspect = w_px / max(h_px, 1.0)
        pinhole_m = float(np.clip((0.75 * dist_h + 0.25 * dist_w) if (0.75 <= aspect <= 1.65) else dist_h, 1.5, 145.0))

        # Fuse auto-calibrated Metric 3D Depth (adapts Depth-Anything-V2 scale to any dashcam FOV!)
        if depth_map is not None and getattr(self, "depth_3d", None) is not None:
            z_raw, z_iqr = self.depth_3d.sample_box_depth(depth_map, x1, y1, x2, y2, img_w, img_h, cls_id=cls_id)
            not_edge = (x1 > img_w * 0.08) and (x2 < img_w * 0.92) and (y2 < img_h * 0.94)
            if (not is_occluded) and not_edge and cls_id in (2, 5, 7) and 4.0 <= pinhole_m <= 38.0 and z_raw > 2.0:
                ratio = float(np.clip(pinhole_m / z_raw, 0.30, 1.35))
                self.depth_scale = 0.08 * ratio + 0.92 * self.depth_scale
            z_3d = float(np.clip(z_raw * getattr(self, "depth_scale", 0.55), 1.5, 130.0))
            if is_occluded:
                dist_m = z_3d
            elif z_iqr < max(6.5, 0.40 * z_raw):
                dist_m = 0.72 * z_3d + 0.28 * pinhole_m
            else:
                dist_m = 0.50 * z_3d + 0.50 * pinhole_m
            dist_m = float(np.clip(dist_m, 1.5, 140.0))
        else:
            dist_m = pinhole_m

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
                is_vuln = int(cls_id) in (0, 1, 3)
                min_h, min_w = (8.0, 5.0) if is_vuln else (9.0, 7.0)
                if h_px < min_h or w_px < min_w or cy < ih * 0.10:
                    continue
                if y1 > ih * 0.84 and w_px > iw * 0.55:
                    continue  # Car hood reflection
                full_dets.append((float(x1), float(y1), float(x2), float(y2), int(cls_id), float(cf), False))

        # 2. Smart Horizon Far-Scan (magnifies distant 50m-140m road band + road shoulders!)
        if use_far_scan and iw >= 480 and ih >= 270:
            hx1, hx2 = int(iw * 0.12), int(iw * 0.88)
            hy1, hy2 = int(ih * 0.24), int(ih * 0.70)
            roi = frame_bgr[hy1:hy2, hx1:hx2]
            if roi.shape[0] >= 40 and roi.shape[1] >= 80:
                res_far = self.yolo.predict(
                    roi,
                    imgsz=self.far_imgsz,
                    conf=max(0.18, self.conf + 0.02),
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
                        is_vuln = int(cls_id) in (0, 1, 3)
                        min_h, min_w = (6.0, 4.0) if is_vuln else (7.0, 6.0)
                        # Reject truncated near-car slices touching crop edge or tall boxes (far-scan is for distant objects only)
                        if h_px < min_h or w_px < min_w or h_px > ih * 0.14 or fy2 >= hy2 - 6:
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
        depth_map: np.ndarray | None = None,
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
                tr_st = self.tracks[tid]
                tb = tr_st.kf.get_box()
                tcx, tcy = 0.5 * (tb[0] + tb[2]), 0.5 * (tb[1] + tb[3])
                tw, th = max(6.0, tb[2] - tb[0]), max(6.0, tb[3] - tb[1])
                tsize = max(16.0, max(tw, th))
                t_area = tw * th
                t_grp = 0 if tr_st.cls_id in (0, 1, 3) else 1
                for c, di in enumerate(cand_didxs):
                    dx1, dy1, dx2, dy2, dcls, _, _ = dets[di]
                    iou = _box_iou(tb, (dx1, dy1, dx2, dy2))
                    dcx, dcy = 0.5 * (dx1 + dx2), 0.5 * (dy1 + dy2)
                    d_area = max(36.0, (dx2 - dx1) * (dy2 - dy1))
                    area_ratio = d_area / max(t_area, 36.0)
                    cdist = math.hypot(dcx - tcx, dcy - tcy) / tsize
                    # Wider proximity gate keeps fast lateral cut-ins & crossing bikes locked without dropping ID!
                    prox = max(0.0, 1.0 - cdist / 2.20)
                    same_grp = (0 if dcls in (0, 1, 3) else 1) == t_grp
                    if iou > 0:
                        sim = max(0.65 * iou + 0.35 * prox, 0.58 * prox)
                    elif same_grp and 0.32 <= area_ratio <= 3.1:
                        sim = 0.52 * prox
                    else:
                        sim = 0.35 * prox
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
        run_matching(list(unmatched_tracks), high_dets, min_score=0.22)

        # Stage 2: Lower-confidence / occluded detections (>= 0.16) matched only to remaining tracks
        low_dets = [i for i in unmatched_dets if dets[i][5] < 0.28]
        run_matching(list(unmatched_tracks), low_dets, min_score=0.24)

        # Precompute occlusion flags: a box is occluded if a LOWER-y2 (closer foreground) box overlaps it >= 0.16 IoU
        def _is_box_occluded(box: tuple[float, float, float, float]) -> bool:
            for ox1, oy1, ox2, oy2, _, _, _ in dets:
                if oy2 > box[3] + 4.0 and _box_iou(box, (ox1, oy1, ox2, oy2)) >= 0.16:
                    return True
            return False

        active_ids: list[int] = []
        # Update matched tracks
        for tid, di in matched_pairs:
            x1, y1, x2, y2, cls_id, cf, is_far = dets[di]
            st = self.tracks[tid]
            st.kf.update(0.5 * (x1 + x2), 0.5 * (y1 + y2), x2 - x1, y2 - y1, conf=cf)
            if cf > 0.42:
                st.cls_id = cls_id
            bx1, by1, bx2, by2 = st.kf.get_box()
            occ = _is_box_occluded((bx1, by1, bx2, by2))
            dist_m, x_m = self._estimate_distance_and_lateral(
                st.cls_id, bx1, by1, bx2, by2, img_w, img_h, depth_map=depth_map, is_occluded=occ
            )
            st.record_observation(t_sec, dist_m, x_m, conf=cf, far_scan=is_far, is_occluded=occ)
            active_ids.append(tid)

        # Spawn new tracks: slightly lower conf bar for pedestrians/cyclists/motorbikes
        for di in unmatched_dets:
            x1, y1, x2, y2, cls_id, cf, is_far = dets[di]
            spawn_thr = 0.19 if int(cls_id) in (0, 1, 3) else 0.24
            if cf < spawn_thr:
                continue
            tid = self._next_track_id
            self._next_track_id += 1
            kf = ConstantAccelKalmanBox(0.5 * (x1 + x2), 0.5 * (y1 + y2), max(6.0, x2 - x1), max(6.0, y2 - y1))
            st = TrackState(track_id=tid, cls_id=cls_id, kf=kf)
            occ = _is_box_occluded((x1, y1, x2, y2))
            dist_m, x_m = self._estimate_distance_and_lateral(
                cls_id, x1, y1, x2, y2, img_w, img_h, depth_map=depth_map, is_occluded=occ
            )
            st.record_observation(t_sec, dist_m, x_m, conf=cf, far_scan=is_far, is_occluded=occ)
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
        show_depth: bool = False,
        caution_threshold: float = 0.45,
        danger_threshold: float = 0.72,
        return_features: bool = False,
    ) -> dict[str, Any]:
        """Run 1 real-time causal Level-2 Pro + Metric 3D ADAS frame (12 scenarios + 4 locks)."""
        t0 = time.perf_counter()
        img_h, img_w = frame_bgr.shape[:2]

        if self.last_t >= 0 and t_sec < self.last_t - 0.15:
            self.reset()
        dt = float(np.clip(t_sec - self.last_t, 0.03, 0.40)) if self.last_t >= 0 else 0.10
        self.last_t = t_sec
        self.frame_counter += 1

        use_far = self.enable_far_scan if enable_far_scan is None else bool(enable_far_scan)

        # 1. Detect all vehicles/pedestrians (Full-Frame YOLO11m-896 + Smart Horizon Far-Scan 576)
        dets = self._detect_with_far_scan(frame_bgr, use_far_scan=use_far)

        # 1B. Metric 3D Depth Map (Depth-Anything-V2 FP16, strided every N frames for ~25+ FPS real-time speed!)
        depth_map: np.ndarray | None = None
        if getattr(self, "depth_3d", None) is not None:
            stride = max(1, int(getattr(self, "depth_stride", 3)))
            if getattr(self, "_cached_depth_map", None) is None or ((self.frame_counter - 1) % stride == 0):
                self._cached_depth_map = self.depth_3d.estimate(frame_bgr)
            depth_map = self._cached_depth_map

        # 1C. Auto-Horizon estimation (adapts corridor & ground flow to any dashcam tilt — never pokes into the sky!)
        far_y2s = [
            d[3] / img_h
            for d in dets
            if (0.012 * img_h <= (d[3] - d[1]) <= 0.095 * img_h)
            and (0.38 * img_h <= d[3] <= 0.76 * img_h)
            and (0.08 * img_w <= 0.5 * (d[0] + d[2]) <= 0.92 * img_w)
        ]
        h_est: float | None = None
        if len(far_y2s) >= 1:
            h_est = float(np.clip(float(np.median(far_y2s)) - 0.012, 0.46, 0.72))
        elif depth_map is not None and getattr(self, "depth_3d", None) is not None:
            h_est = self.depth_3d.estimate_road_horizon_y(depth_map)
        if h_est is not None:
            h_updates = int(getattr(self, "_horizon_updates", 0))
            h_alpha = 0.32 if h_updates < 6 else 0.10
            self.horizon_y = float(h_alpha * h_est + (1.0 - h_alpha) * float(getattr(self, "horizon_y", 0.58)))
            self._horizon_updates = h_updates + 1

        # 2. Global Motion Compensation (GMC), Ego Speed/Yaw, & Environment (Night / Rain-Fog / Glare)
        det_boxes = [(d[0], d[1], d[2], d[3]) for d in dets]
        if hasattr(self.env_est, "horizon_y"):
            self.env_est.horizon_y = float(getattr(self, "horizon_y", 0.55))
        env = self.env_est.step(frame_bgr, t_sec, det_boxes)
        ego_speed = float(env["ego_speed_mps"])
        ego_accel = float(env["ego_accel_mps2"])
        ego_yaw = float(env["ego_yaw_rad_s"])
        night_s = float(env["night_score"])
        fog_rain_s = float(env["fog_rain_score"])
        cur_bright = float(env["brightness"])
        # Lock 4A: Detect sudden 1-frame wiper sweep or headlight glare flash
        frame_glitch = (
            self.prev_brightness is not None and abs(cur_bright - self.prev_brightness) > 0.14
        )
        self.prev_brightness = cur_bright
        weather_mult = 1.0 + 0.28 * fog_rain_s + 0.18 * night_s

        # 3. Camera-Compensated 2nd-Order Kalman Tracking fused with real Metric 3D Depth
        active_ids = self._associate_and_update_tracks(
            dets, t_sec, dt, float(env["cam_dx"]), float(env["cam_dy"]), img_w, img_h, depth_map=depth_map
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
        lead_y_stop: float | None = None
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
        max_cross_risk = 0.0
        max_popout_risk = 0.0
        max_chain_risk = 0.0
        n_braking_ahead = 0
        n_chain_braking = 0
        max_abn_aspect = 0.0
        max_stall_hazard = 0.0
        rel_speeds: list[float] = []

        # Slow urban factor suppresses false alarms when crawling <16 km/h past buses/parked cars
        slow_urban_damp = 0.55 if ego_speed < 4.2 else (0.78 if ego_speed < 7.0 else 1.0)

        # Pre-collect large nearby vehicles for Scenario 9 (Occlusion Pop-Out detection)
        large_nearby: list[TrackObs] = [
            self.tracks[tid].history[-1]
            for tid in active_ids
            if self.tracks[tid].cls_id in (2, 5, 7) and self.tracks[tid].history[-1].dist_m <= 24.0
        ]

        for tid in active_ids:
            st = self.tracks[tid]
            obs = st.history[-1]
            info = ROAD_CLASSES.get(st.cls_id, ROAD_CLASSES[2])
            label_vi = info["vi"]

            if obs.dist_m <= 15.0:
                n_close_15m += 1

            # Dynamic curved ego-lane center at this vehicle's distance!
            # Uses physical vehicle half-width so cars/trucks cleanly in adjacent lanes stay OUTSIDE our lane.
            t_reach = obs.dist_m / max(ego_speed, 6.0)
            lane_center_x = float(np.clip(0.45 * ego_yaw * min(t_reach, 3.0) * obs.dist_m * 0.25, -4.5, 4.5))
            rel_x_lane = obs.x_m - lane_center_x
            veh_half_w = 0.5 * float(info["width_m"])
            inner_edge_x = abs(rel_x_lane) - veh_half_w
            in_ego_lane = (abs(rel_x_lane) <= 1.50) or (inner_edge_x <= 0.72)
            # Lock 5B: Only mark was_outside_lane when clearly in an adjacent lane (>= 2.35m), never bridge curve jitter!
            if (not in_ego_lane) and abs(rel_x_lane) >= 2.35 and inner_edge_x >= 1.35:
                st.was_outside_lane = True

            if in_ego_lane:
                n_ego_corridor += 1
                min_dist_ego = min(min_dist_ego, obs.dist_m)
                if obs.dist_m <= 45.0:
                    y2_norm = float(np.clip(obs.y2 / max(float(img_h), 1.0), 0.48, 0.86))
                    lead_y_stop = y2_norm if lead_y_stop is None else max(lead_y_stop, y2_norm)

            # Detect rear brake-light flare on vehicles ahead within 65m
            if obs.dist_m <= 65.0 and abs(rel_x_lane) <= 5.0 and st.cls_id in (2, 5, 7):
                cue, new_ema = detect_brake_light_cue(
                    frame_bgr, obs.x1, obs.y1, obs.x2, obs.y2, st.red_ema, night_score=night_s
                )
                st.red_ema = new_ema
                st.brake_cue = 0.65 * cue + 0.35 * st.brake_cue
            else:
                st.brake_cue *= 0.7

            if st.brake_cue >= 0.48 and obs.dist_m <= 45.0 and abs(rel_x_lane) <= 3.6:
                n_braking_ahead += 1
            if in_ego_lane:
                max_brake_cue = max(max_brake_cue, st.brake_cue)

            # Abnormal rollover / sideways spinout aspect ratio surge
            if st.base_aspect is not None and st.hits >= 4 and st.cls_id in (2, 5, 7):
                asp_chg = abs(obs.aspect - st.base_aspect) / max(st.base_aspect, 0.4)
                if asp_chg > 0.35 and obs.dist_m <= 65.0:
                    max_abn_aspect = max(max_abn_aspect, float(np.clip((asp_chg - 0.30) / 0.55, 0.0, 1.0)))

            # Scenario 9: Occlusion Pop-Out (newly spawned pedestrian/motorbike appearing right next to a closer large vehicle!)
            if (
                st.hits <= 2
                and info["vulnerable"]
                and ego_speed >= 3.5
                and obs.dist_m <= 16.0
                and abs(rel_x_lane) <= 3.6
            ):
                near_occluder = any(
                    (big is not obs)
                    and (big.dist_m <= obs.dist_m + 4.0)
                    and (min(abs(obs.x1 - big.x2), abs(big.x1 - obs.x2)) <= 85.0 or _box_iou((obs.x1, obs.y1, obs.x2, obs.y2), (big.x1, big.y1, big.x2, big.y2)) > 0.02)
                    for big in large_nearby
                )
                if near_occluder:
                    pop_r = float(np.clip(0.68 + 0.22 * (16.0 - obs.dist_m) / 14.0, 0.68, 0.90))
                    max_popout_risk = max(max_popout_risk, pop_r)
                    max_vuln_hazard = max(max_vuln_hazard, pop_r)
                    per_track_risk[tid] = max(per_track_risk[tid], pop_r)
                    per_track_tag[tid] = "KHUẤT LAO RA"
                    per_track_reason[tid] = f"{label_vi} #{tid} lao ra từ điểm khuất sau xe lớn ({obs.dist_m:.0f}m)!"
                    ego_reasons.append((pop_r, tid, per_track_reason[tid]))

            kin = st.kinematics()
            if kin is None:
                continue
            kin_map[tid] = kin
            rel_speeds.append(min(40.0, abs(kin["vz_m"]) + abs(kin["vx_m"])))

            # World-ground longitudinal velocity: > +1.5 same-dir, ~0 stopped, < -4.5 oncoming opposite lane!
            closing_v = -kin["vz_m"]
            vz_world = kin["vz_m"] + ego_speed
            not_clipped = (obs.y2 < img_h * 0.96) and (obs.x1 > img_w * 0.02) and (obs.x2 < img_w * 0.98)
            exp_rate = max(kin["dh_rel"], 0.72 * kin["dw_rel"]) if not_clipped else kin["dw_rel"]

            # Scenario 11 (Chain-Reaction Braking): strictly SAME-DIRECTION cars ahead (never oncoming opposite lanes!)
            if (
                10.0 <= obs.dist_m <= 60.0
                and abs(rel_x_lane) <= 3.6
                and vz_world >= -1.0
                and st.cls_id in (2, 5, 7)
            ):
                clean_brake_light = (st.brake_cue >= 0.55) and (env["glare_score"] < 0.40)
                real_hard_decel = (st.ema_az < -2.8) and (closing_v >= 1.8) and (exp_rate >= 0.06)
                if clean_brake_light or real_hard_decel:
                    n_chain_braking += 1

            # Lock 5A & 5B: Camera-yaw-compensated lateral velocity + true screen-space inward pixel motion!
            # Cancels fake lateral velocity caused by curved roads/bridges and kills perspective shrink on oncoming left-lane cars.
            yaw_comp_vx = ego_yaw * obs.dist_m
            true_vx_m = kin["vx_m"] + yaw_comp_vx
            hist_vx = 0.0
            hist_inward_v = 0.0
            if len(st.history) >= 2:
                h_old = st.history[-3] if len(st.history) >= 3 else st.history[-2]
                h_dt = max(0.05, obs.t - h_old.t)
                hist_vx = ((obs.x_m - h_old.x_m) / h_dt) + yaw_comp_vx
                hist_inward_v = (-hist_vx if rel_x_lane > 0 else hist_vx)
            inward_vx = (-true_vx_m if rel_x_lane > 0 else true_vx_m)

            px_scale = max(0.5, img_w / 1280.0)
            inward_vx_px = (-kin["vx_px"] if rel_x_lane > 0 else kin["vx_px"])
            outer_edge_clipped = (rel_x_lane < 0 and obs.x1 <= img_w * 0.012) or (rel_x_lane > 0 and obs.x2 >= img_w * 0.988)
            is_opposite_oncoming = (not in_ego_lane) and (vz_world < -4.5)

            min_cutin_v = 0.70 if st.cls_id in (0, 1) else (0.85 if ego_speed >= 4.5 else 1.05)
            pred_rel_x_16 = rel_x_lane + true_vx_m * 1.6
            pred_inner_edge_16 = abs(pred_rel_x_16) - veh_half_w
            min_hits_cutin = 2 if obs.dist_m <= 28.0 else 3

            # Genuine lane violation / sudden cut-in BEFORE crossing the lane line (requires real inward pixel motion!)
            entering_ego_lane = (
                (not in_ego_lane)
                and (not is_opposite_oncoming)
                and (not outer_edge_clipped)
                and (st.hits >= min_hits_cutin)
                and (abs(rel_x_lane) <= 6.5)
                and (pred_inner_edge_16 <= 0.95)
                and (inward_vx >= min_cutin_v)
                and (hist_inward_v >= 0.40 * min_cutin_v)
                and (inward_vx_px >= 14.0 * px_scale)
            )
            # Active cut-in CONTINUITY: ONLY for vehicles that genuinely originated in an adjacent lane (>= 2.35m)
            # or active cut-in window — NEVER fires on a steady lead car driving straight ahead!
            crossing_into_lane = (
                in_ego_lane
                and (st.was_outside_lane or (t_sec <= st.cutin_until_t))
                and (st.hits >= 2)
                and (obs.dist_m <= 26.0)
                and (abs(ego_yaw) < 0.25)
                and (
                    (inward_vx >= 0.85 and inward_vx_px >= 10.0 * px_scale)
                    or (t_sec <= st.cutin_until_t and obs.dist_m <= 16.0 and abs(true_vx_m) >= 0.65)
                )
            )
            # Close-range sudden swerve across our nose (strict lateral speed + pixel check prevents lead-car FP)
            sudden_close_swerve = (
                in_ego_lane
                and (st.hits >= 2)
                and (obs.dist_m <= 14.0)
                and (abs(ego_yaw) < 0.20)
                and (abs(true_vx_m) >= 2.0)
                and (abs(hist_vx) >= 1.2)
                and (abs(kin["vx_px"]) >= 45.0 * px_scale)
            )

            # Stopping-distance physics: check if a collision is actually physically possible at current speed!
            a_emg = 6.5 / weather_mult
            d_stop_rel = (
                (max(0.0, closing_v) ** 2) / (2.0 * a_emg) + max(0.0, closing_v) * 0.45
                if closing_v > 0.0
                else 0.0
            )
            braking_ratio = d_stop_rel / max(obs.dist_m, 1.0)

            risk_i = per_track_risk[tid]
            reason_i = per_track_reason[tid]
            tag_i = per_track_tag[tid]
            ttc_i: float | None = None

            # 4A. Scenarios 1, 3, 7: Rear-End / Hard Brake, Oncoming Head-On, and Stalled Vehicle on Fast Road
            if (in_ego_lane or entering_ego_lane) and st.hits >= 3 and obs.dist_m <= 55.0:
                max_exp_rate = max(max_exp_rate, exp_rate)
                max_closing_ego = max(max_closing_ego, closing_v)
                if kin["az_m"] < -1.0:
                    max_decel_rel = max(max_decel_rel, -kin["az_m"])

                # Require BOTH distance reduction AND visual looming agreement (prevents turn parallax from faking 78 km/h!)
                # During a sharp turn, depth parallax shifts without the car actually looming larger on screen.
                visual_looming = exp_rate >= (0.14 if abs(ego_yaw) >= 0.22 else 0.09)
                real_closing = (
                    (closing_v >= 2.2 and visual_looming)
                    or (exp_rate >= 0.20 and closing_v >= 1.2)
                    or (st.brake_cue >= 0.50 and closing_v >= 1.8 and exp_rate >= 0.06)
                )
                if real_closing:
                    ttc_kin = _solve_accel_ttc(obs.dist_m, kin["vz_m"], kin["az_m"])
                    ttc_opt = (1.0 / exp_rate) if exp_rate > 0.14 else None
                    if ttc_opt is not None and ttc_kin is not None:
                        ttc_i = float(np.clip(0.55 * ttc_opt + 0.45 * ttc_kin, 0.12, 7.0))
                    elif ttc_opt is not None:
                        ttc_i = float(np.clip(ttc_opt, 0.12, 7.0))
                    elif ttc_kin is not None and visual_looming:
                        ttc_i = float(np.clip(ttc_kin, 0.12, 7.0))

                if ttc_i is not None and (braking_ratio >= 0.38 or ttc_i <= 2.3 * weather_mult):
                    per_track_ttc[tid] = ttc_i
                    min_ttc_ego = min(min_ttc_ego, ttc_i)
                    brake_boost = 0.12 * st.brake_cue + (0.09 if kin["az_m"] < -2.5 else 0.0)
                    t_danger = 1.30 * weather_mult
                    t_caution = 2.45 * weather_mult
                    # Slow follow / turning (< 18 km/h) with moderate closing -> cap to Caution unless looming hard!
                    creep_cap = 0.56 if (ego_speed < 4.8 and (closing_v < 3.5 or exp_rate < 0.22)) else 0.96
                    if ttc_i <= t_danger and braking_ratio >= 0.55:
                        r_d = min(creep_cap, float(np.clip(0.84 + brake_boost, 0.84, 0.96)))
                        if r_d > risk_i:
                            risk_i = r_d
                            tag_i = "PHANH GẤP" if st.brake_cue >= 0.45 else "TTC NGUY HIỂM"
                            reason_i = f"{label_vi} #{tid} phanh gấp / thu hẹp nhanh (TTC {ttc_i:.1f}s, {closing_v*3.6:.0f} km/h)"
                    elif ttc_i <= t_caution:
                        r_mid = min(creep_cap, float(np.clip(0.46 + 0.34 * (t_caution - ttc_i) / max(t_caution - t_danger, 0.3) + brake_boost, 0.46, 0.84)))
                        if r_mid > risk_i:
                            risk_i = r_mid
                            tag_i = "PHANH" if st.brake_cue >= 0.45 else "THU HẸP"
                            reason_i = f"{label_vi} #{tid} giảm tốc đột ngột (TTC {ttc_i:.1f}s, {obs.dist_m:.0f}m)"

                # Scenario 3: Oncoming head-on vehicle (MUST loom rapidly on screen exp_rate >= 0.28 + not turning sharply!)
                if (
                    in_ego_lane
                    and vz_world < -3.0
                    and closing_v >= 11.0
                    and exp_rate >= 0.28
                    and abs(ego_yaw) < 0.45
                    and obs.dist_m <= 50.0
                ):
                    onc = float(np.clip((closing_v - 9.0) / 14.0, 0.50, 1.0))
                    max_oncoming_score = max(max_oncoming_score, onc)
                    if 0.92 > risk_i:
                        risk_i = 0.92
                        tag_i = "NGƯỢC CHIỀU"
                        reason_i = f"{label_vi} #{tid} đi ngược chiều lao thẳng ({obs.dist_m:.0f}m, {closing_v*3.6:.0f} km/h)!"

                # Scenario 7: Stalled / Stopped Vehicle on Fast Road (>= 35 km/h)
                if (
                    in_ego_lane
                    and st.hits >= 4
                    and ego_speed >= 9.7
                    and abs(vz_world) <= 2.0
                    and closing_v >= 0.65 * ego_speed
                    and obs.dist_m <= 42.0
                    and (braking_ratio >= 0.65 or obs.dist_m <= 26.0)
                ):
                    stall_r = float(np.clip(0.60 + 0.32 * min(1.0, braking_ratio), 0.60, 0.92))
                    max_stall_hazard = max(max_stall_hazard, stall_r)
                    if stall_r > risk_i:
                        risk_i = stall_r
                        tag_i = "XE DỪNG ĐỘT NGỘT"
                        reason_i = f"{label_vi} #{tid} dừng chết trên đường nhanh ({obs.dist_m:.0f}m @ ~{env['ego_kmh']:.0f}km/h)!"

            # 4B. Scenario 2: Speed- & Braking-Aware Tailgating (THW = dist / ego_speed)
            if in_ego_lane and st.hits >= 4 and obs.dist_m <= 36.0 and ego_speed >= 9.0 and kin["vz_m"] <= 0.8:
                thw_s = obs.dist_m / max(ego_speed, 1.0)
                per_track_thw[tid] = thw_s
                safe_thw = 1.25 * weather_mult
                if thw_s < safe_thw:
                    severe_tailgate = (
                        (thw_s < 0.65 and ego_speed >= 13.0)
                        or (st.brake_cue >= 0.45 and thw_s < 1.1)
                        or (kin["az_m"] < -2.0 and thw_s < 1.1)
                        or (closing_v >= 2.0)
                    )
                    raw_thw = 0.44 + 0.40 * (safe_thw - thw_s) / safe_thw + 0.14 * st.brake_cue
                    thw_r = float(np.clip(raw_thw, 0.44, 0.88 if severe_tailgate else 0.62))
                    max_thw_hazard = max(max_thw_hazard, thw_r)
                    if thw_r > risk_i:
                        risk_i = thw_r
                        tag_i = "BÁM ĐUÔI"
                        reason_i = f"Bám sát {label_vi} #{tid} ({obs.dist_m:.0f}m @ ~{env['ego_kmh']:.0f}km/h, THW {thw_s:.1f}s)"

            # 4C. Speed-Gated Close Proximity (ONLY alert if relative speed can actually cause impact!)
            if (
                in_ego_lane
                and st.hits >= 3
                and obs.dist_m < 5.5
                and closing_v >= 2.4
                and braking_ratio >= 0.65
            ):
                prox_r = float(np.clip((0.76 + 0.16 * min(1.0, braking_ratio - 0.65)) * slow_urban_damp, 0.46, 0.90))
                if prox_r > risk_i:
                    risk_i = prox_r
                    tag_i = "QUÁ SÁT"
                    reason_i = f"{label_vi} #{tid} quá sát & đang lao tới ({obs.dist_m:.1f}m, {closing_v*3.6:.0f} km/h)"

            # 4D. Scenarios 5 & 6: Extended-Range Sudden Cut-In (pre-line + active cross-over!) / Vulnerable Crossing
            can_conflict_long = (
                (closing_v >= -1.8)
                or (obs.dist_m <= 22.0)
                or bool(info["vulnerable"])
                or (ego_speed >= 5.5 and obs.dist_m <= 44.0)
            )
            moving_hazard = (ego_speed >= 1.5) or (closing_v >= 1.0) or bool(info["vulnerable"])
            if entering_ego_lane and obs.dist_m <= 48.0 and can_conflict_long and moving_hazard:
                lat_gap_ego = max(0.2, inner_edge_x - 0.72)
                lat_ttc = lat_gap_ego / max(inward_vx, 0.5)
                if lat_ttc <= 2.4:
                    st.cutin_until_t = max(st.cutin_until_t, t_sec + 1.2)
                    vuln_bonus = 0.14 if info["vulnerable"] else 0.0
                    ego_speed_boost = min(0.18, max(0.0, (ego_speed - 4.5) * 0.016))
                    dist_bonus = 0.10 if obs.dist_m <= 22.0 else 0.0
                    speed_scale = 1.0 if (ego_speed >= 3.0 or closing_v >= 1.0 or info["vulnerable"]) else 0.88
                    cut_r = float(np.clip((0.58 + 0.32 * (2.4 - lat_ttc) / 2.4 + vuln_bonus + ego_speed_boost + dist_bonus) * speed_scale, 0.52, 0.96))
                    max_cutin_score = max(max_cutin_score, cut_r)
                    if info["vulnerable"]:
                        max_vuln_hazard = max(max_vuln_hazard, cut_r)
                    if cut_r > risk_i:
                        risk_i = cut_r
                        ttc_i = min(ttc_i, lat_ttc) if ttc_i is not None else lat_ttc
                        per_track_ttc[tid] = ttc_i
                        tag_i = "NGƯỜI BĂNG QUA" if st.cls_id in (0, 1) else "CẮT LÀN"
                        reason_i = (
                            f"{label_vi} #{tid} băng qua đường đột ngột ({obs.dist_m:.0f}m, ~{lat_ttc:.1f}s)"
                            if st.cls_id in (0, 1)
                            else f"{label_vi} #{tid} sang làn tạt đầu gấp ({obs.dist_m:.0f}m, ~{lat_ttc:.1f}s)"
                        )
            elif (crossing_into_lane or sudden_close_swerve) and can_conflict_long and moving_hazard:
                st.cutin_until_t = max(st.cutin_until_t, t_sec + 1.2)
                vuln_bonus = 0.10 if info["vulnerable"] else 0.0
                cut_r = float(np.clip(0.74 + 0.22 * max(0.0, 26.0 - obs.dist_m) / 26.0 + vuln_bonus, 0.72, 0.96))
                max_cutin_score = max(max_cutin_score, cut_r)
                if info["vulnerable"]:
                    max_vuln_hazard = max(max_vuln_hazard, cut_r)
                if cut_r > risk_i:
                    risk_i = cut_r
                    tag_i = "NGƯỜI BĂNG QUA" if st.cls_id in (0, 1) else "CẮT LÀN"
                    reason_i = (
                        f"{label_vi} #{tid} lao ngay trước đầu xe ({obs.dist_m:.0f}m)!"
                        if st.cls_id in (0, 1)
                        else f"{label_vi} #{tid} tạt ngang mũi xe đột ngột ({obs.dist_m:.0f}m)!"
                    )

            # 4E. Scenario 4: Cross-Traffic / T-Bone Intersection (3D BEV simultaneous intersection!)
            # Lock 5A: Excludes opposite-lane oncoming traffic (vz_world < -4.5) and outward-moving/clipped passing cars,
            # while preserving true Constant-Bearing Decreasing-Range T-bone trajectories!
            if (
                (not in_ego_lane)
                and (not is_opposite_oncoming)
                and (not outer_edge_clipped)
                and (inward_vx_px >= -95.0 * px_scale)
                and st.hits >= 3
                and (1.5 <= abs(rel_x_lane) <= 22.0)
                and (obs.dist_m <= 38.0)
                and (inward_vx >= 2.2)
                and (hist_inward_v >= 1.1)
            ):
                t_cross = max(0.05, (abs(rel_x_lane) - veh_half_w) / max(inward_vx, 0.5))
                if t_cross <= 2.4:
                    # Relative longitudinal gap at exact time t_cross (0 = T-bone hit on ego!)
                    z_at_cross = obs.dist_m + kin["vz_m"] * t_cross
                    half_len_obj = 0.5 * float(info["length_m"])
                    if -3.8 <= z_at_cross <= (half_len_obj + 4.5):
                        cross_r = float(np.clip(0.58 + 0.36 * (2.4 - t_cross) / 2.4, 0.58, 0.95))
                        max_cross_risk = max(max_cross_risk, cross_r)
                        max_cutin_score = max(max_cutin_score, cross_r)
                        risk_i = max(risk_i, cross_r)
                        ttc_i = min(ttc_i, t_cross) if ttc_i is not None else t_cross
                        per_track_ttc[tid] = ttc_i
                        side_vi = "bên phải" if rel_x_lane > 0 else "bên trái"
                        tag_i = "CẮT NGANG NGÃ TƯ"
                        reason_i = f"{label_vi} #{tid} từ {side_vi} lao ngang ngã tư — nguy cơ đâm hông (~{t_cross:.1f}s)!"

            # 4F. Scenario 10: Backing-Out Vehicle from roadside/curb into our lane
            if (
                (not in_ego_lane)
                and (not entering_ego_lane)
                and (not is_opposite_oncoming)
                and (not outer_edge_clipped)
                and (inward_vx_px >= 12.0 * px_scale)
                and st.hits >= 4
                and st.cls_id in (2, 5, 7)
                and (1.5 <= abs(rel_x_lane) <= 5.2)
                and (obs.dist_m <= 18.0)
                and (inward_vx >= 0.85)
                and (hist_inward_v >= 0.55)
                and (closing_v >= 0.4)
                and (ego_speed >= 2.8)
            ):
                back_r = float(np.clip(0.54 + 0.30 * (18.0 - obs.dist_m) / 16.0, 0.54, 0.84))
                max_cutin_score = max(max_cutin_score, back_r)
                if back_r > risk_i:
                    risk_i = back_r
                    tag_i = "XE LÙI RA LÀN"
                    reason_i = f"{label_vi} #{tid} từ lề đường lùi/tiến ra làn ({obs.dist_m:.0f}m)"

            if st.far_scan and risk_i > 0:
                max_far_hazard = max(max_far_hazard, risk_i)

            if risk_i > 0:
                per_track_risk[tid] = max(per_track_risk[tid], risk_i)
                per_track_reason[tid] = reason_i
                per_track_tag[tid] = tag_i
                ego_reasons.append((risk_i, tid, reason_i))

        # Scenario 11: Chain-Reaction Braking Ahead (>= 2 cars braking simultaneously at highway speed)
        if n_chain_braking >= 2 and ego_speed >= 12.0:
            max_chain_risk = float(np.clip(0.56 + 0.08 * min(3, n_chain_braking - 1), 0.56, 0.70))
            ego_reasons.append((max_chain_risk, -1, f"PHANH DÂY CHUYỀN: {n_chain_braking} xe phía trước đồng loạt phanh gấp!"))

        # Scenario 12: Unknown 3D Depth Obstacle (non-YOLO wreck/barrier/debris protruding in ego lane)
        unknown_obs: dict[str, Any] = {"risk": 0.0, "dist_m": None, "closing_mps": 0.0, "bbox": None}
        if depth_map is not None and getattr(self, "depth_3d", None) is not None:
            unknown_obs = self.depth_3d.detect_unknown_3d_obstacle(
                depth_map, det_boxes, img_w, img_h, dt, ego_speed, ego_yaw
            )
            if unknown_obs["risk"] > 0:
                ego_reasons.append(
                    (
                        float(unknown_obs["risk"]),
                        -2,
                        f"VẬT CẢN 3D PHÍA TRƯỚC ({unknown_obs['dist_m']:.1f}m, {unknown_obs['closing_mps']*3.6:.0f} km/h)!",
                    )
                )

        # 5. 3D Road-Plane + 2D Camera-Compensated V2V Pairwise Collision Prediction
        # Strictly gates out big vehicles driving peacefully in two separate parallel lanes!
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
            info_a = ROAD_CLASSES.get(st_a.cls_id, ROAD_CLASSES[2])

            for idx_b in range(idx_a + 1, n_act):
                tid_b = active_ids[idx_b]
                if tid_b not in kin_map:
                    continue
                st_b = self.tracks[tid_b]
                obs_b = st_b.history[-1]
                kin_b = kin_map[tid_b]
                if st_b.hits < 3 or kin_b["dt_span"] < 0.18:
                    continue
                info_b = ROAD_CLASSES.get(st_b.cls_id, ROAD_CLASSES[2])

                # 5A. 3D Road-Plane Depth, World-Speed & Parallel-Lane Separation Gate
                # Kills both big-box 2D false overlaps AND occluded parked/red-light cars!
                spd_world_a = math.hypot(kin_a["vx_m"], kin_a["vz_m"] + ego_speed)
                spd_world_b = math.hypot(kin_b["vx_m"], kin_b["vz_m"] + ego_speed)
                if max(spd_world_a, spd_world_b) < 2.8:
                    continue  # Both vehicles are stationary/creeping (< 10 km/h) -> impossible V2V crash!

                dz_m = obs_b.dist_m - obs_a.dist_m
                dx_m = obs_b.x_m - obs_a.x_m
                min_dist_pair = min(obs_a.dist_m, obs_b.dist_m)
                max_depth_sep = max(6.5, 0.24 * min_dist_pair) if depth_map is not None else max(8.0, 0.26 * min_dist_pair)
                if abs(dz_m) > max_depth_sep:
                    continue

                comb_half_w = 0.5 * (float(info_a["width_m"]) + float(info_b["width_m"]))
                comb_half_l = 0.5 * (float(info_a["length_m"]) + float(info_b["length_m"]))
                lat_gap_now = abs(dx_m) - comb_half_w
                long_gap_now = abs(dz_m) - comb_half_l

                dvx_m = kin_b["vx_m"] - kin_a["vx_m"]
                dvz_m = kin_b["vz_m"] - kin_a["vz_m"]
                dv3_sq = dvx_m * dvx_m + dvz_m * dvz_m
                dot3 = dx_m * dvx_m + dz_m * dvz_m
                dist3_now = math.hypot(dx_m, dz_m)
                closing_3d = (-dot3 / max(dist3_now, 0.5)) if dot3 < 0 else 0.0

                # Predict 3D closest point of approach over [0, 2.0s]
                tcpa_3d = float(np.clip(-dot3 / dv3_sq, 0.0, 2.0)) if (dot3 < 0 and dv3_sq > 0.25) else 0.0
                pred_dx_m = dx_m + dvx_m * tcpa_3d
                pred_dz_m = dz_m + dvz_m * tcpa_3d
                pred_lat_gap = abs(pred_dx_m) - comb_half_w
                pred_long_gap = abs(pred_dz_m) - comb_half_l

                # If vehicles stay in two different parallel lanes (never converge laterally) -> NO V2V collision!
                if lat_gap_now > 0.70 and pred_lat_gap > 0.50:
                    continue

                # Ground-plane pixel consistency
                max_h = max(obs_a.h, obs_b.h)
                if abs(obs_a.y2 - obs_b.y2) > 0.62 * max_h:
                    continue
                h_ratio = obs_a.h / max(obs_b.h, 1.0)
                if h_ratio < 0.35 or h_ratio > 2.85:
                    continue

                scale = 0.5 * (max(obs_a.w, obs_a.h) + max(obs_b.w, obs_b.h))
                dp_x = obs_b.cx - obs_a.cx
                dp_y = obs_b.cy - obs_a.cy
                dist_now = math.hypot(dp_x, dp_y)
                if dist_now > scale * 5.2:
                    continue

                dv_x = kin_b["vx_px"] - kin_a["vx_px"]
                dv_y = kin_b["vy_px"] - kin_a["vy_px"]
                dv_sq = dv_x * dv_x + dv_y * dv_y
                dot = dp_x * dv_x + dp_y * dv_y

                cur_iou = _box_iou((obs_a.x1, obs_a.y1, obs_a.x2, obs_a.y2), (obs_b.x1, obs_b.y1, obs_b.x2, obs_b.y2))
                v2v_risk = 0.0
                tcpa = 0.0

                # Require real 3D closing speed (>= 2.4 m/s ~ 8.6 km/h) AND 3D footprint convergence
                footprint_breach_3d = (pred_lat_gap <= 0.50) and (pred_long_gap <= 1.8)
                if dot < 0 and dv_sq > 1e-4 and closing_3d >= 2.4 and footprint_breach_3d:
                    closing_norm = (-dot / max(dist_now, 1.0)) / max(scale, 8.0)
                    turn_guard = 0.60 + 0.35 * min(1.0, abs(ego_yaw))
                    if closing_norm >= turn_guard:
                        tcpa = float(np.clip(0.5 * (-dot / dv_sq) + 0.5 * tcpa_3d, 0.05, 2.1))
                        pa_x = obs_a.cx + kin_a["vx_px"] * tcpa + 0.25 * float(np.clip(kin_a["ax_px"], -150, 150)) * tcpa * tcpa
                        pa_y = obs_a.cy + kin_a["vy_px"] * tcpa + 0.25 * float(np.clip(kin_a["ay_px"], -120, 120)) * tcpa * tcpa
                        pb_x = obs_b.cx + kin_b["vx_px"] * tcpa + 0.25 * float(np.clip(kin_b["ax_px"], -150, 150)) * tcpa * tcpa
                        pb_y = obs_b.cy + kin_b["vy_px"] * tcpa + 0.25 * float(np.clip(kin_b["ay_px"], -120, 120)) * tcpa * tcpa
                        d_min_norm = math.hypot(pb_x - pa_x, pb_y - pa_y) / max(scale, 8.0)

                        box_a_p = (pa_x - obs_a.w * 0.5, pa_y - obs_a.h * 0.5, pa_x + obs_a.w * 0.5, pa_y + obs_a.h * 0.5)
                        box_b_p = (pb_x - obs_b.w * 0.5, pb_y - obs_b.h * 0.5, pb_x + obs_b.w * 0.5, pb_y + obs_b.h * 0.5)
                        pred_iou = _box_iou(box_a_p, box_b_p, margin=0.08)

                        if (pred_iou >= 0.09 or d_min_norm <= 0.58) and tcpa <= 2.0:
                            urgency = (2.0 - tcpa) / 2.0
                            closeness = max(pred_iou * 2.2, max(0.0, 1.0 - d_min_norm))
                            speed_boost = min(1.0, (closing_3d - 2.2) / 8.0)
                            v2v_risk = float(np.clip(0.48 + 0.26 * urgency + 0.16 * closeness + 0.12 * speed_boost, 0.48, 0.96))
                            max_v2v_pred_iou = max(max_v2v_pred_iou, pred_iou)
                            max_v2v_closing = max(max_v2v_closing, closing_norm)

                # Immediate physical impact: MUST overlap in BOTH 2D pixels AND 3D road plane with closing speed!
                if (
                    cur_iou >= 0.26
                    and lat_gap_now <= 0.40
                    and long_gap_now <= 1.2
                    and closing_3d >= 2.2
                    and abs(obs_a.y2 - obs_b.y2) <= 0.35 * max_h
                ):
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

        # Calibrated Final Risk Fusion + Lock 5C (AI Consensus Damper) + Lock 2 (Kinetic Gate) + Lock 4 (Glare Guard)
        if risk_ai_v2 is not None:
            hard_phys = max(
                self.ema_ego
                if (
                    min_ttc_ego <= 1.45
                    or max_oncoming_score >= 0.5
                    or max_cutin_score >= 0.72
                    or max_cross_risk >= 0.65
                    or max_popout_risk >= 0.68
                    or max_stall_hazard >= 0.72
                    or float(unknown_obs["risk"]) >= 0.65
                )
                else self.ema_ego * 0.72,
                self.ema_v2v if max_v2v_risk >= 0.76 else self.ema_v2v * 0.75,
                max_thw_hazard if max_thw_hazard >= 0.76 else max_thw_hazard * 0.78,
                max_chain_risk,
            )
            # Lock 5C: When trained Fusion v2 AI reads very safe (< 16%), prevent ambiguous far-range (> 16m)
            # physics rules from escalating to red DANGER unless there is a verified imminent close hazard!
            verified_close_emg = (
                (min_ttc_ego <= 1.35 and min_dist_ego <= 22.0)
                or (max_cutin_score >= 0.76 and min_dist_ego <= 16.0)
                or (max_oncoming_score >= 0.50)
                or (max_popout_risk >= 0.68)
                or (max_v2v_risk >= 0.78)
                or (float(unknown_obs["risk"]) >= 0.68)
            )
            if risk_ai_v2 < 0.16 and (not verified_close_emg):
                hard_phys = min(hard_phys, 0.48)
            risk_total = float(np.clip(max(risk_ai_v2, hard_phys), 0.0, 0.99))
            deep_display = risk_ai_v2
        else:
            weighted_deep = 0.82 * self.ema_deep if enable_deep_fusion else 0.0
            risk_total = float(np.clip(max(self.ema_ego, self.ema_v2v, weighted_deep, max_chain_risk), 0.0, 0.99))
            deep_display = float(self.ema_deep)

        # Lock 2: Unified Kinetic Energy Gate (kills parking lot / red-light / slow-turn following FPs across AI & Physics!)
        # Never silences genuine sudden cut-ins (max_cutin_score >= 0.55) or fast-approaching threats!
        is_ego_slow = (ego_speed < 3.0) or (ego_speed < 4.2 and abs(ego_yaw) >= 0.25)
        has_fast_threat = (
            (max_closing_ego >= 4.2 and max_exp_rate >= 0.16)
            or (max_exp_rate >= 0.28 and max_closing_ego >= 2.8)
            or (max_brake_cue >= 0.55 and max_closing_ego >= 2.6 and max_exp_rate >= 0.12)
            or (max_cutin_score >= 0.55 and ego_speed >= 1.6)
            or (max_oncoming_score >= 0.5)
            or (max_cross_risk >= 0.65)
            or (max_v2v_risk >= 0.68)
            or (max_popout_risk >= 0.68)
            or (float(unknown_obs["risk"]) >= 0.70)
        )
        kinetic_locked = False
        if is_ego_slow and (not has_fast_threat):
            kinetic_locked = True
            risk_total = min(risk_total, 0.34)
            deep_display = min(deep_display, 0.34)
            self.ema_ego = min(self.ema_ego, 0.34)
            self.ema_v2v = min(self.ema_v2v, 0.34)

        # Lock 4: Wiper / Glare 1-Frame Glitch Freeze + 2-Frame Consistency before red alarm
        if frame_glitch and (min_dist_ego >= 6.0):
            risk_total = min(risk_total, self.prev_risk_total * 0.92)
        self.prev_risk_total = risk_total

        imminent_emg = (
            (min_ttc_ego <= 0.95 and max_closing_ego >= 4.0)
            or (min_dist_ego < 6.0 and max_closing_ego >= 3.0)
            or (max_cutin_score >= 0.76 and min_dist_ego <= 18.0)
            or (max_popout_risk >= 0.72)
            or (max_oncoming_score >= 0.70)
            or (max_cross_risk >= 0.82)
        )
        if risk_total >= danger_threshold:
            self.danger_streak += 1
        else:
            self.danger_streak = 0

        if risk_total >= danger_threshold and (self.danger_streak >= 2 or imminent_emg):
            level = 2
        elif risk_total >= caution_threshold:
            level = 1
        else:
            level = 0

        # Primary human-readable warning reason & active hazard tags
        hazard_tags: list[str] = []
        if max_oncoming_score >= 0.5:
            hazard_tags.append("NGƯỢC CHIỀU")
        if max_cross_risk >= 0.55:
            hazard_tags.append("NGÃ TƯ")
        if max_popout_risk >= 0.65:
            hazard_tags.append("KHUẤT LAO RA")
        if max_cutin_score >= 0.52 and max_cross_risk < 0.55:
            hazard_tags.append("CẮT LÀN")
        if max_stall_hazard >= 0.58:
            hazard_tags.append("XE DỪNG ĐỘT NGỘT")
        if max_thw_hazard >= 0.48:
            hazard_tags.append("BÁM ĐUÔI SÁT")
        if max_chain_risk >= 0.55:
            hazard_tags.append("PHANH DÂY CHUYỀN")
        elif max_brake_cue >= 0.45 or cluster_brake >= 0.5:
            hazard_tags.append("PHANH GẤP")
        if float(unknown_obs["risk"]) >= 0.55:
            hazard_tags.append("VẬT CẢN 3D")
        if max_v2v_risk >= 0.50:
            hazard_tags.append("VA CHẠM PHÍA TRƯỚC")

        primary_source = "safe"
        if kinetic_locked:
            primary_reason = f"{env['time_tag']} · Di chuyển chậm (~{env['ego_kmh']:.0f} km/h) — An toàn (Khóa động năng)"
        else:
            primary_reason = f"{env['time_tag']} · {env['road_tag']} (~{env['ego_kmh']:.0f} km/h) — Khoảng cách an toàn"
        if level >= 1:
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

        # Serialize tracked objects with Kalman-smoothed boxes & curved 1.2s trajectories
        tracks_out = []
        for tid in active_ids:
            st = self.tracks[tid]
            obs = st.history[-1]
            info = ROAD_CLASSES.get(st.cls_id, ROAD_CLASSES[2])
            r_val = min(per_track_risk[tid], 0.30) if kinetic_locked else per_track_risk[tid]
            st.ema_risk = max(r_val, 0.62 * r_val + 0.38 * st.ema_risk) if r_val > st.ema_risk else (0.38 * r_val + 0.62 * st.ema_risk)
            if kinetic_locked:
                st.ema_risk = min(st.ema_risk, 0.30)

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
            in_ego_cur = (abs(rel_x) <= 1.50) or ((abs(rel_x) - 0.5 * float(info["width_m"])) <= 0.72)
            lane = "ego" if in_ego_cur else ("left" if rel_x < 0 else "right")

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

        depth_b64: str | None = None
        if show_depth and depth_map is not None and getattr(self, "depth_3d", None) is not None:
            depth_b64 = self.depth_3d.encode_depth_overlay_b64(depth_map)

        latency_ms = (time.perf_counter() - t0) * 1000.0
        payload: dict[str, Any] = {
            "type": "adas_frame",
            "t": round(t_sec, 3),
            "latency_ms": round(latency_ms, 1),
            "device": self.device_str,
            "engine_version": "v2_depth3d_fusion" if (self.fusion_net is not None and depth_map is not None) else ("v2_learned_fusion" if self.fusion_net is not None else "v2_physics_tsm"),
            "depth_3d_active": depth_map is not None,
            "kinetic_locked": kinetic_locked,
            "depth_b64": depth_b64,
            "unknown_obstacle": unknown_obs if unknown_obs["risk"] > 0 else None,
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
            "corridor_poly": build_curved_corridor_polygon(
                ego_yaw, horizon_y=float(getattr(self, "horizon_y", 0.58)), lead_y_stop=lead_y_stop
            ),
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
