"""Object-Centric Real-Time ADAS / C08 Traffic Collision Anticipation Engine.

Combines:
1. YOLO11s (imgsz=960, FP16 on RTX 2060) + ByteTrack persistent Multi-Object Tracking
   for all road users (car, motorcycle, bus, truck, bicycle, person) across the full road.
2. Monocular pinhole distance & BEV lateral coordinate estimation (meters).
3. Optical scale-expansion Ego-TTC & sudden lateral cut-in prediction (ego-vehicle risk).
4. Scale-invariant Pairwise Vehicle-to-Vehicle (V2V) trajectory convergence prediction
   with ground-plane depth consistency — catches 2 other vehicles on a collision course
   EVEN FAR AHEAD before impact!
5. Hybrid fusion with our Kaggle-trained Causal TSM (ResNet34) deep contextual model.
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
from ultralytics import YOLO

from src.online_streamer import OnlineTSMStreamer

# COCO traffic-relevant classes
ROAD_CLASSES: dict[int, dict[str, Any]] = {
    0: {"en": "person", "vi": "Người đi bộ", "height_m": 1.70, "width_m": 0.55},
    1: {"en": "bicycle", "vi": "Xe đạp", "height_m": 1.45, "width_m": 0.65},
    2: {"en": "car", "vi": "Ô tô", "height_m": 1.50, "width_m": 1.85},
    3: {"en": "motorcycle", "vi": "Xe máy", "height_m": 1.35, "width_m": 0.80},
    5: {"en": "bus", "vi": "Xe buýt", "height_m": 3.05, "width_m": 2.55},
    7: {"en": "truck", "vi": "Xe tải", "height_m": 2.95, "width_m": 2.45},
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


@dataclass
class TrackState:
    track_id: int
    cls_id: int
    history: deque[TrackObs] = field(default_factory=lambda: deque(maxlen=18))
    ema_dist: float | None = None
    ema_risk: float = 0.0
    last_seen_t: float = 0.0

    def update(self, obs: TrackObs) -> None:
        if self.ema_dist is None:
            self.ema_dist = obs.dist_m
        else:
            self.ema_dist = 0.45 * obs.dist_m + 0.55 * self.ema_dist
        obs.dist_m = self.ema_dist
        self.history.append(obs)
        self.last_seen_t = obs.t

    def estimate_kinematics(self) -> dict[str, float] | None:
        """Causal weighted linear velocity estimate over recent 0.25s..0.75s window."""
        if len(self.history) < 2:
            return None
        latest = self.history[-1]
        # Pick observations within last 0.75s
        pts = [o for o in self.history if (latest.t - o.t) <= 0.75]
        if len(pts) < 2:
            pts = [self.history[-2], latest]
        dt_span = pts[-1].t - pts[0].t
        if dt_span < 0.08:
            return None

        ts = np.array([o.t - pts[0].t for o in pts], dtype=np.float64)
        # Linear least squares slope: cov(t, y) / var(t)
        t_mean = ts.mean()
        denom = float(np.sum((ts - t_mean) ** 2))
        if denom < 1e-6:
            return None

        def slope(vals: list[float]) -> float:
            arr = np.array(vals, dtype=np.float64)
            return float(np.sum((ts - t_mean) * (arr - arr.mean())) / denom)

        vx_px = slope([o.cx for o in pts])
        vy_px = slope([o.cy for o in pts])
        dh_dt = slope([o.h for o in pts])
        dw_dt = slope([o.w for o in pts])
        vx_m = slope([o.x_m for o in pts])
        vz_m = slope([o.dist_m for o in pts])  # negative = approaching ego vehicle

        # Optical scale expansion rate (1/s): invariant to focal length & exact vehicle size!
        dh_rel = dh_dt / max(latest.h, 8.0)
        dw_rel = dw_dt / max(latest.w, 8.0)

        return {
            "dt_span": dt_span,
            "vx_px": vx_px,
            "vy_px": vy_px,
            "dh_rel": dh_rel,
            "dw_rel": dw_rel,
            "vx_m": vx_m,
            "vz_m": vz_m,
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


class ADASObjectEngine:
    """Real-time Object-Centric Collision Anticipation Engine (YOLO11 + ByteTrack + Causal TSM)."""

    def __init__(
        self,
        yolo_weights: str = "yolo11s.pt",
        tsm_checkpoint: str | Path | None = None,
        device: str | None = None,
        imgsz: int = 960,
        conf: float = 0.22,
    ) -> None:
        self.device_str = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.yolo_device = 0 if self.device_str == "cuda" else "cpu"
        self.use_half = self.device_str == "cuda"
        self.imgsz = int(imgsz)
        self.conf = float(conf)

        self.yolo_weights = yolo_weights
        self.yolo = YOLO(yolo_weights)

        self.tsm: OnlineTSMStreamer | None = None
        if tsm_checkpoint is not None and Path(tsm_checkpoint).exists():
            self.tsm = OnlineTSMStreamer(tsm_checkpoint, device=self.device_str)

        self.tracks: dict[int, TrackState] = {}
        self.ema_ego: float = 0.0
        self.ema_v2v: float = 0.0
        self.ema_deep: float = 0.0
        self.frame_counter: int = 0
        self.last_t: float = -1.0

    def reset(self) -> None:
        """Reset all tracking IDs, trajectories, and temporal buffers cleanly for a new video/seek."""
        self.tracks.clear()
        self.ema_ego = 0.0
        self.ema_v2v = 0.0
        self.ema_deep = 0.0
        self.frame_counter = 0
        self.last_t = -1.0
        # Reset Ultralytics ByteTrack predictor state cleanly
        if hasattr(self.yolo, "predictor") and self.yolo.predictor is not None:
            if hasattr(self.yolo.predictor, "trackers"):
                self.yolo.predictor.trackers = []
            self.yolo.predictor = None
        if self.tsm is not None:
            self.tsm.reset()

    def _estimate_distance_and_lateral(
        self, cls_id: int, cx: float, h_px: float, w_px: float, img_w: int, img_h: int
    ) -> tuple[float, float]:
        info = ROAD_CLASSES.get(cls_id, ROAD_CLASSES[2])
        # Typical dashcam (~105 deg HFOV): fx ≈ 0.65 * W, fy ≈ 1.15 * H
        fx = 0.65 * img_w
        fy = 1.15 * img_h
        dist_h = (fy * info["height_m"]) / max(h_px, 6.0)
        dist_m = float(np.clip(dist_h, 1.5, 110.0))
        x_m = float(((cx - img_w * 0.5) / max(fx, 1.0)) * dist_m)
        return dist_m, x_m

    def step_frame(
        self,
        frame_bgr: np.ndarray,
        t_sec: float,
        enable_deep_fusion: bool = True,
        caution_threshold: float = 0.45,
        danger_threshold: float = 0.72,
    ) -> dict[str, Any]:
        """Run 1 real-time causal ADAS frame: Detection + Tracking + Ego-TTC + V2V + Deep TSM."""
        t0 = time.perf_counter()
        img_h, img_w = frame_bgr.shape[:2]

        # Auto-reset if timestamp jumped backwards (user seeked video backwards)
        if self.last_t >= 0 and t_sec < self.last_t - 0.15:
            self.reset()
        self.last_t = t_sec
        self.frame_counter += 1

        # 1. High-resolution YOLO11s + ByteTrack on RTX 2060 GPU
        results = self.yolo.track(
            frame_bgr,
            persist=True,
            tracker="bytetrack.yaml",
            imgsz=self.imgsz,
            conf=self.conf,
            iou=0.55,
            classes=ROAD_CLASS_IDS,
            device=self.yolo_device,
            verbose=False,
        )

        active_ids: list[int] = []
        active_confs: dict[int, float] = {}

        if results and results[0].boxes is not None and len(results[0].boxes) > 0:
            boxes = results[0].boxes
            xyxy = boxes.xyxy.cpu().numpy()
            clss = boxes.cls.cpu().numpy().astype(int)
            confs = boxes.conf.cpu().numpy()
            ids = boxes.id.cpu().numpy().astype(int) if boxes.id is not None else np.arange(1000, 1000 + len(xyxy))

            for (x1, y1, x2, y2), cls_id, conf_v, tid in zip(xyxy, clss, confs, ids):
                w_px = float(x2 - x1)
                h_px = float(y2 - y1)
                cx = float(0.5 * (x1 + x2))
                cy = float(0.5 * (y1 + y2))

                # Filter out dashboard/hood reflections at very bottom or sky noise at very top
                if h_px < 10 or w_px < 8:
                    continue
                if cy < img_h * 0.12:
                    continue
                if y1 > img_h * 0.84 and w_px > img_w * 0.55:
                    continue

                dist_m, x_m = self._estimate_distance_and_lateral(int(cls_id), cx, h_px, w_px, img_w, img_h)
                obs = TrackObs(
                    t=t_sec, cx=cx, cy=cy, w=w_px, h=h_px,
                    x1=float(x1), y1=float(y1), x2=float(x2), y2=float(y2),
                    dist_m=dist_m, x_m=x_m,
                )
                if int(tid) not in self.tracks:
                    self.tracks[int(tid)] = TrackState(track_id=int(tid), cls_id=int(cls_id))
                else:
                    # Keep most recent high-conf class
                    if conf_v > 0.45:
                        self.tracks[int(tid)].cls_id = int(cls_id)
                self.tracks[int(tid)].update(obs)
                active_ids.append(int(tid))
                active_confs[int(tid)] = float(conf_v)

        # Prune stale tracks (> 1.5s unseen)
        stale = [tid for tid, st in self.tracks.items() if (t_sec - st.last_seen_t) > 1.5]
        for tid in stale:
            del self.tracks[tid]

        # 2. Compute kinematics + Ego-Vehicle Risk (Optical Scale-Expansion TTC + Lateral Cut-In)
        kin_map: dict[int, dict[str, float]] = {}
        ego_reasons: list[tuple[float, int, str]] = []
        per_track_risk: dict[int, float] = {tid: 0.0 for tid in active_ids}
        per_track_ttc: dict[int, float | None] = {tid: None for tid in active_ids}
        per_track_reason: dict[int, str] = {tid: "" for tid in active_ids}

        for tid in active_ids:
            st = self.tracks[tid]
            obs = st.history[-1]
            kin = st.estimate_kinematics()
            if kin is None:
                continue
            kin_map[tid] = kin

            info = ROAD_CLASSES.get(st.cls_id, ROAD_CLASSES[2])
            label_vi = info["vi"]

            # Determine lane zone relative to ego vehicle
            in_ego_lane = abs(obs.x_m) <= 2.15
            pred_x_12 = obs.x_m + kin["vx_m"] * 1.2
            entering_ego_lane = (not in_ego_lane) and (abs(obs.x_m) <= 7.0) and (abs(pred_x_12) <= 2.0) and (
                (obs.x_m > 0 and kin["vx_m"] < -1.3) or (obs.x_m < 0 and kin["vx_m"] > 1.3)
            )

            # Avoid distorted expansion rate when clipped at screen edges
            not_clipped = (obs.y2 < img_h * 0.96) and (obs.x1 > img_w * 0.02) and (obs.x2 < img_w * 0.98)
            exp_rate = max(kin["dh_rel"], 0.7 * kin["dw_rel"]) if not_clipped else kin["dw_rel"]

            risk_i = 0.0
            reason_i = ""
            ttc_i: float | None = None

            # 2A. Direct forward collision / rapid closing in ego lane
            if (in_ego_lane or entering_ego_lane) and obs.dist_m <= 38.0:
                if exp_rate > 0.14:
                    ttc_opt = 1.0 / exp_rate
                    ttc_dist = (obs.dist_m / (-kin["vz_m"])) if kin["vz_m"] < -1.5 else ttc_opt
                    ttc_i = float(np.clip(0.6 * ttc_opt + 0.4 * ttc_dist, 0.15, 6.0))
                    per_track_ttc[tid] = ttc_i
                    if ttc_i <= 1.2:
                        risk_i = max(risk_i, 0.92)
                        reason_i = f"{label_vi} #{tid} lao sát / phanh gấp (TTC {ttc_i:.1f}s)"
                    elif ttc_i <= 2.2:
                        risk_i = max(risk_i, 0.55 + 0.35 * (2.2 - ttc_i))
                        reason_i = f"{label_vi} #{tid} thu hẹp khoảng cách nhanh (TTC {ttc_i:.1f}s)"
                    elif ttc_i <= 3.2:
                        risk_i = max(risk_i, 0.38 + 0.17 * (3.2 - ttc_i))
                        reason_i = f"Chú ý {label_vi} #{tid} phía trước ({obs.dist_m:.0f}m)"

                # Very close tailgate hazard (< 6.5m in ego lane and still closing)
                if in_ego_lane and obs.dist_m < 6.5 and kin["vz_m"] < -0.5:
                    risk_i = max(risk_i, 0.84)
                    reason_i = reason_i or f"{label_vi} #{tid} quá sát đầu xe ({obs.dist_m:.1f}m)!"

            # 2B. Sudden lateral cut-in / crossing motorbike or pedestrian
            if entering_ego_lane and obs.dist_m <= 28.0:
                lat_ttc = abs(obs.x_m) / max(abs(kin["vx_m"]), 0.5)
                if lat_ttc <= 1.8:
                    cut_risk = float(np.clip(0.55 + 0.35 * (1.8 - lat_ttc) / 1.8, 0.52, 0.90))
                    if cut_risk > risk_i:
                        risk_i = cut_risk
                        ttc_i = min(ttc_i, lat_ttc) if ttc_i is not None else lat_ttc
                        per_track_ttc[tid] = ttc_i
                        reason_i = f"{label_vi} #{tid} cắt làn đột ngột ({obs.dist_m:.0f}m, ~{lat_ttc:.1f}s)"

            if risk_i > 0:
                per_track_risk[tid] = max(per_track_risk[tid], risk_i)
                per_track_reason[tid] = reason_i
                ego_reasons.append((risk_i, tid, reason_i))

        # 3. Pairwise Vehicle-to-Vehicle (V2V) Collision Prediction (even FAR down the road!)
        v2v_alerts: list[dict[str, Any]] = []
        max_v2v_risk = 0.0

        n_act = len(active_ids)
        for idx_a in range(n_act):
            tid_a = active_ids[idx_a]
            if tid_a not in kin_map:
                continue
            st_a = self.tracks[tid_a]
            obs_a = st_a.history[-1]
            kin_a = kin_map[tid_a]
            if len(st_a.history) < 3 or kin_a["dt_span"] < 0.20:
                continue

            for idx_b in range(idx_a + 1, n_act):
                tid_b = active_ids[idx_b]
                if tid_b not in kin_map:
                    continue
                st_b = self.tracks[tid_b]
                obs_b = st_b.history[-1]
                kin_b = kin_map[tid_b]
                if len(st_b.history) < 3 or kin_b["dt_span"] < 0.20:
                    continue

                # Ground-plane depth consistency filter: two colliding vehicles MUST share similar tire row y2
                max_h = max(obs_a.h, obs_b.h)
                if abs(obs_a.y2 - obs_b.y2) > 0.72 * max_h:
                    continue
                h_ratio = obs_a.h / max(obs_b.h, 1.0)
                if h_ratio < 0.30 or h_ratio > 3.30:
                    continue

                # Scale-invariant relative position & velocity
                scale = 0.5 * (max(obs_a.w, obs_a.h) + max(obs_b.w, obs_b.h))
                dp_x = obs_b.cx - obs_a.cx
                dp_y = obs_b.cy - obs_a.cy
                dist_now = math.hypot(dp_x, dp_y)
                if dist_now > scale * 5.5:
                    continue  # Too far apart to collide in < 2s

                dv_x = kin_b["vx_px"] - kin_a["vx_px"]
                dv_y = kin_b["vy_px"] - kin_a["vy_px"]
                dv_sq = dv_x * dv_x + dv_y * dv_y
                dot = dp_x * dv_x + dp_y * dv_y

                # Current box overlap (for active / imminent collision)
                cur_iou = _box_iou((obs_a.x1, obs_a.y1, obs_a.x2, obs_a.y2), (obs_b.x1, obs_b.y1, obs_b.x2, obs_b.y2))

                # Must be actively converging (dot < 0) with meaningful closing speed
                v2v_risk = 0.0
                tcpa = 0.0
                if dot < 0 and dv_sq > 1e-4:
                    closing_speed_norm = (-dot / max(dist_now, 1.0)) / max(scale, 10.0)  # vehicle-lengths / sec
                    if closing_speed_norm >= 0.55:
                        tcpa = float(np.clip(-dot / dv_sq, 0.05, 2.2))
                        # Predict boxes at t + tcpa
                        pa_x = obs_a.cx + kin_a["vx_px"] * tcpa
                        pa_y = obs_a.cy + kin_a["vy_px"] * tcpa
                        pb_x = obs_b.cx + kin_b["vx_px"] * tcpa
                        pb_y = obs_b.cy + kin_b["vy_px"] * tcpa
                        d_min_norm = math.hypot(pb_x - pa_x, pb_y - pa_y) / max(scale, 10.0)

                        box_a_pred = (pa_x - obs_a.w * 0.5, pa_y - obs_a.h * 0.5, pa_x + obs_a.w * 0.5, pa_y + obs_a.h * 0.5)
                        box_b_pred = (pb_x - obs_b.w * 0.5, pb_y - obs_b.h * 0.5, pb_x + obs_b.w * 0.5, pb_y + obs_b.h * 0.5)
                        pred_iou = _box_iou(box_a_pred, box_b_pred, margin=0.12)

                        if (pred_iou >= 0.08 or d_min_norm <= 0.62) and tcpa <= 2.0:
                            # Score higher when closer in time and higher predicted overlap
                            urgency = (2.0 - tcpa) / 2.0
                            closeness = max(pred_iou * 2.2, max(0.0, 1.0 - d_min_norm))
                            speed_boost = min(1.0, (closing_speed_norm - 0.45) / 1.5)
                            v2v_risk = float(np.clip(0.46 + 0.28 * urgency + 0.18 * closeness + 0.12 * speed_boost, 0.46, 0.96))

                # Also detect sudden active collision (overlapping boxes on exact same ground plane + abrupt motion)
                if cur_iou >= 0.22 and abs(obs_a.y2 - obs_b.y2) <= 0.40 * max_h:
                    rel_speed_norm = math.sqrt(dv_sq) / max(scale, 10.0)
                    if rel_speed_norm >= 0.60:
                        v2v_risk = max(v2v_risk, 0.86)
                        tcpa = min(tcpa, 0.2) if tcpa > 0 else 0.1

                if v2v_risk >= 0.46:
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
                    if not per_track_reason[tid_a]:
                        per_track_reason[tid_a] = f"Hội tụ với #{tid_b} ({tcpa:.1f}s)"
                    if not per_track_reason[tid_b]:
                        per_track_reason[tid_b] = f"Hội tụ với #{tid_a} ({tcpa:.1f}s)"
                    max_v2v_risk = max(max_v2v_risk, v2v_risk)

        v2v_alerts.sort(key=lambda a: a["risk"], reverse=True)

        # 4. Hybrid Deep Contextual Risk (Kaggle-trained Causal TSM on RTX 2060 ~7 ms)
        raw_deep = 0.0
        if enable_deep_fusion and self.tsm is not None:
            tsm_out = self.tsm.step_frame(frame_bgr, enable_horizon_zoom=False, ema_alpha=0.6)
            raw_deep = float(tsm_out["risk_full"])

        raw_ego = max((r for r, _, _ in ego_reasons), default=0.0)

        # Fast-attack, smooth-decay causal EMA (triggers immediately, releases smoothly without flicker)
        self.ema_ego = max(raw_ego, 0.72 * raw_ego + 0.28 * self.ema_ego) if raw_ego > self.ema_ego else (0.45 * raw_ego + 0.55 * self.ema_ego)
        self.ema_v2v = max(max_v2v_risk, 0.72 * max_v2v_risk + 0.28 * self.ema_v2v) if max_v2v_risk > self.ema_v2v else (0.45 * max_v2v_risk + 0.55 * self.ema_v2v)
        self.ema_deep = 0.60 * raw_deep + 0.40 * self.ema_deep

        # Hybrid Fusion score
        weighted_deep = 0.82 * self.ema_deep if enable_deep_fusion else 0.0
        risk_total = float(np.clip(max(self.ema_ego, self.ema_v2v, weighted_deep), 0.0, 0.99))

        # Determine primary human-readable warning explanation
        primary_source = "safe"
        primary_reason = "Giao thông bình thường — Khoảng cách an toàn"
        if risk_total >= caution_threshold:
            if self.ema_v2v >= self.ema_ego and self.ema_v2v >= weighted_deep and v2v_alerts:
                primary_source = "v2v"
                primary_reason = f"CẢNH BÁO 2 XE PHÍA TRƯỚC: {v2v_alerts[0]['reason']}"
            elif self.ema_ego >= weighted_deep and ego_reasons:
                primary_source = "ego"
                best_ego = max(ego_reasons, key=lambda x: x[0])
                primary_reason = f"CẢNH BÁO XE MÌNH: {best_ego[2]}"
            elif enable_deep_fusion and weighted_deep >= caution_threshold:
                primary_source = "deep_tsm"
                primary_reason = f"Cảnh báo ngữ cảnh toàn cảnh (Causal TSM AI: {self.ema_deep*100:.0f}%)"

        if risk_total >= danger_threshold:
            level = 2
        elif risk_total >= caution_threshold:
            level = 1
        else:
            level = 0

        # Serialize tracked objects with normalized coordinates for razor-sharp frontend Canvas HUD
        tracks_out = []
        for tid in active_ids:
            st = self.tracks[tid]
            obs = st.history[-1]
            info = ROAD_CLASSES.get(st.cls_id, ROAD_CLASSES[2])
            r_val = per_track_risk[tid]
            st.ema_risk = max(r_val, 0.6 * r_val + 0.4 * st.ema_risk) if r_val > st.ema_risk else (0.4 * r_val + 0.6 * st.ema_risk)

            status = "danger" if st.ema_risk >= danger_threshold else ("caution" if st.ema_risk >= caution_threshold else "safe")
            trail = [[round(o.cx / img_w, 4), round(o.y2 / img_h, 4)] for o in list(st.history)[-10:]]

            pred_pos = None
            kin = kin_map.get(tid)
            if kin is not None and kin["speed_px"] > 12.0:
                px = float(np.clip((obs.cx + kin["vx_px"] * 1.2) / img_w, 0.0, 1.0))
                py = float(np.clip((obs.cy + kin["vy_px"] * 1.2) / img_h, 0.0, 1.0))
                pred_pos = [round(px, 4), round(py, 4)]

            lane = "ego" if abs(obs.x_m) <= 2.15 else ("left" if obs.x_m < 0 else "right")
            tracks_out.append(
                {
                    "id": tid,
                    "cls": info["en"],
                    "label_vi": info["vi"],
                    "conf": round(active_confs[tid], 2),
                    "bbox": [
                        round(obs.x1 / img_w, 4),
                        round(obs.y1 / img_h, 4),
                        round(obs.x2 / img_w, 4),
                        round(obs.y2 / img_h, 4),
                    ],
                    "dist_m": round(obs.dist_m, 1),
                    "lane": lane,
                    "ttc_ego": round(per_track_ttc[tid], 2) if per_track_ttc[tid] is not None else None,
                    "risk": round(st.ema_risk, 3),
                    "status": status,
                    "reason": per_track_reason[tid],
                    "trail": trail,
                    "pred_pos": pred_pos,
                }
            )

        latency_ms = (time.perf_counter() - t0) * 1000.0
        return {
            "type": "adas_frame",
            "t": round(t_sec, 3),
            "latency_ms": round(latency_ms, 1),
            "device": self.device_str,
            "n_vehicles": len(tracks_out),
            "level": level,
            "risk_total": round(risk_total, 4),
            "risk_ego": round(float(self.ema_ego), 4),
            "risk_v2v": round(float(self.ema_v2v), 4),
            "risk_deep": round(float(self.ema_deep), 4),
            "primary_source": primary_source,
            "primary_reason": primary_reason,
            "caution_threshold": round(caution_threshold, 3),
            "danger_threshold": round(danger_threshold, 3),
            "tracks": tracks_out,
            "v2v_alerts": v2v_alerts[:4],
        }
