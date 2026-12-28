"""CV-31 Level 2 Physics, 2nd-Order Kinematics, Ego-Motion, Environment & Horizon-Scan Modules.

Shared identically between:
  - Kaggle Notebook 05 (1,500 Nexar HD video feature extraction & CausalPhysicsVisionNet training)
  - Local RTX 2060 ADAS Live Engine (real-time WebSocket cockpit)

Zero external dependencies beyond OpenCV + NumPy.
"""

from __future__ import annotations

import math
from typing import Any

import cv2
import numpy as np

# Exact 40-D normalized physics + interaction + environment feature schema
PHYS_FEATURE_NAMES: tuple[str, ...] = (
    # --- Group 1: Global Scene, Ego-Motion & Environment (10) ---
    "env_brightness",        # 0: mean luminance [0..1]
    "env_night_score",       # 1: night likelihood [0..1]
    "env_glare_score",       # 2: headlight/sun glare highlights [0..1]
    "env_fog_rain_score",    # 3: low-contrast fog/rain haze [0..1]
    "ego_speed_norm",        # 4: estimated ego speed / 35 m/s [0..1.5]
    "ego_accel_norm",        # 5: estimated ego longitudinal accel / 8 m/s^2 [-1..1]
    "ego_yaw_abs",           # 6: abs ego steering/turn rate [0..1]
    "traffic_density",       # 7: active road users / 15 [0..1.5]
    "n_ego_corridor",        # 8: count in curved ego corridor / 5 [0..1.5]
    "n_close_15m",           # 9: vehicles within 15m / 6 [0..1.5]
    # --- Group 2: Ego-Hazard Physics & Tailgating & Brakes (12) ---
    "ego_min_dist_inv",      # 10: 1 / max(min_dist_ego, 2.0) * 5 [0..2.5]
    "ego_max_ttc_inv",       # 11: 1 / max(min_ttc_ego, 0.25) / 2 [0..2.0]
    "ego_max_exp_rate",      # 12: max optical scale expansion rate (1/s) [-0.5..2.0]
    "ego_max_closing_norm",  # 13: max closing speed in ego corridor / 25 m/s [-0.5..2.0]
    "ego_max_decel_rel",     # 14: strongest sudden relative deceleration / 10 [0..2.0]
    "ego_max_thw_hazard",    # 15: same-speed tailgating risk (THW < 1.3s at speed) [0..1]
    "ego_max_cutin_score",   # 16: sudden lateral lane invasion risk [0..1]
    "ego_max_brake_cue",     # 17: sudden brake-light activation ahead [0..1]
    "ego_oncoming_score",    # 18: oncoming vehicle inside ego corridor [0..1]
    "ego_rule_risk",         # 19: calibrated geometric ego risk [0..1]
    "ego_vulnerable_near",   # 20: pedestrian/cyclist/motorbike hazard [0..1]
    "ego_far_horizon_risk",  # 21: hazard detected via Far-Range Horizon scan [0..1]
    # --- Group 3: V2V Pairwise & Ahead-Accident Scene (10) ---
    "v2v_max_risk",          # 22: top pairwise V2V convergence risk [0..1]
    "v2v_min_tcpa_inv",      # 23: 1 / max(min_tcpa, 0.25) / 2 [0..2.0]
    "v2v_max_pred_iou",      # 24: max predicted future box overlap [0..1]
    "v2v_max_cur_iou",       # 25: max current same-plane box overlap [0..1]
    "v2v_n_pairs_norm",      # 26: active converging pairs / 4 [0..1.5]
    "v2v_max_closing_norm",  # 27: max normalized closing rate (lengths/s) / 2 [0..2.0]
    "ahead_cluster_brake",   # 28: multiple ahead vehicles braking simultaneously [0..1]
    "ahead_abn_aspect",      # 29: abnormal rollover/sideways aspect ratio surge [0..1]
    "ahead_stall_hazard",    # 30: stalled vehicle on fast road [0..1]
    "mean_rel_speed_norm",   # 31: mean camera-compensated speed of scene vehicles [0..2.0]
    # --- Group 4: Top-2 Threat Object Kinematic Signatures (8) ---
    "top1_dist_inv",         # 32
    "top1_lat_abs",          # 33: |lateral offset| / 10m
    "top1_closing_norm",     # 34
    "top1_accel_norm",       # 35
    "top2_dist_inv",         # 36
    "top2_lat_abs",          # 37
    "top2_closing_norm",     # 38
    "tsm_raw_risk",          # 39: Causal TSM raw probability (visual anchor)
)
PHYS_DIM = len(PHYS_FEATURE_NAMES)
assert PHYS_DIM == 40


class ConstantAccelKalmanBox:
    """Smooth 2nd-order Constant-Acceleration Kalman Filter for a tracked 2D bounding box.

    State vector (10-D): [cx, cy, vx, vy, ax, ay, w, h, vw, vh] in image pixels.
    Applies Global Motion Compensation (GMC) camera shift (cam_dx, cam_dy) during predict()
    so vehicle velocity & acceleration represent true road-relative kinematics even during turns!
    """

    def __init__(self, cx: float, cy: float, w: float, h: float) -> None:
        self.x = np.array([cx, cy, 0.0, 0.0, 0.0, 0.0, w, h, 0.0, 0.0], dtype=np.float64)
        self.P = np.diag([9.0, 9.0, 120.0, 120.0, 200.0, 200.0, 16.0, 16.0, 80.0, 80.0])
        self.H = np.zeros((4, 10), dtype=np.float64)
        self.H[0, 0] = 1.0  # cx
        self.H[1, 1] = 1.0  # cy
        self.H[2, 6] = 1.0  # w
        self.H[3, 7] = 1.0  # h
        self.age = 1

    def predict(self, dt: float, cam_dx: float = 0.0, cam_dy: float = 0.0) -> None:
        dt = float(np.clip(dt, 0.02, 0.45))
        dt2 = 0.5 * dt * dt
        F = np.eye(10, dtype=np.float64)
        # Constant-acceleration motion for (cx, cy) with mild velocity/accel damping
        F[0, 2], F[0, 4] = dt, dt2
        F[1, 3], F[1, 5] = dt, dt2
        F[2, 4] = dt
        F[3, 5] = dt
        F[4, 4] = 0.72  # Damp noisy acceleration spikes naturally
        F[5, 5] = 0.72
        # Constant-velocity motion for (w, h)
        F[6, 8] = dt
        F[7, 9] = dt
        F[8, 8] = 0.85
        F[9, 9] = 0.85

        self.x = F @ self.x
        # Apply global camera shift to position only (NOT to true object velocity!)
        self.x[0] += cam_dx
        self.x[1] += cam_dy

        # Scale-adaptive process noise so close fast-looming cars lock with zero lag while distant cars stay smooth
        sz_ref = max(28.0, float(max(self.x[6], self.x[7])))
        q_pos = max(18.0, (0.06 * sz_ref) ** 2) * dt
        q_vel = max(160.0, (0.55 * sz_ref) ** 2) * dt
        q_acc = max(420.0, (1.10 * sz_ref) ** 2) * dt
        q_sz = max(20.0, (0.09 * sz_ref) ** 2) * dt
        q_sv = max(140.0, (0.65 * sz_ref) ** 2) * dt
        Q = np.diag([q_pos, q_pos, q_vel, q_vel, q_acc, q_acc, q_sz, q_sz, q_sv, q_sv])
        self.P = F @ self.P @ F.T + Q

    def update(self, cx: float, cy: float, w: float, h: float, conf: float = 0.6) -> None:
        z = np.array([cx, cy, w, h], dtype=np.float64)
        # Higher detection confidence -> tighter measurement noise -> crisper box lock
        r_scale = float(np.clip(1.3 - conf, 0.35, 1.25))
        r_pos = max(4.0, (0.04 * max(w, h)) ** 2) * r_scale
        r_sz = max(6.0, (0.06 * max(w, h)) ** 2) * r_scale
        R = np.diag([r_pos, r_pos, r_sz, r_sz])

        y = z - (self.H @ self.x)
        S = self.H @ self.P @ self.H.T + R
        K = self.P @ self.H.T @ np.linalg.inv(S)
        self.x = self.x + K @ y
        I = np.eye(10, dtype=np.float64)
        self.P = (I - K @ self.H) @ self.P
        # Keep dimensions strictly positive
        self.x[6] = max(6.0, self.x[6])
        self.x[7] = max(6.0, self.x[7])
        self.age += 1

    def get_box(self) -> tuple[float, float, float, float]:
        cx, cy, w, h = self.x[0], self.x[1], self.x[6], self.x[7]
        return float(cx - 0.5 * w), float(cy - 0.5 * h), float(cx + 0.5 * w), float(cy + 0.5 * h)

    def predict_curve(self, horizon_sec: float = 1.2, steps: int = 4) -> list[tuple[float, float]]:
        """Project smooth 2nd-order curved future center path (clamping acceleration runaway)."""
        cx, cy = float(self.x[0]), float(self.x[1])
        vx, vy = float(self.x[2]), float(self.x[3])
        # Clamp accel contribution so 1.2s curve bends realistically without wild loops
        ax = float(np.clip(self.x[4], -180.0, 180.0))
        ay = float(np.clip(self.x[5], -140.0, 140.0))
        pts: list[tuple[float, float]] = []
        for s in range(1, steps + 1):
            t = horizon_sec * (s / steps)
            px = cx + vx * t + 0.35 * ax * t * t
            py = cy + vy * t + 0.35 * ay * t * t
            pts.append((px, py))
        return pts


class EgoMotionAndEnvEstimator:
    """Fast (< 2ms) Sparse Optical Flow GMC + Ego Speed/Yaw + Lighting/Weather Estimator."""

    def __init__(self) -> None:
        self.prev_gray: np.ndarray | None = None
        self.prev_t: float = -1.0
        self.ego_speed_mps: float = 8.0
        self.prev_speed_mps: float = 8.0
        self.ego_accel_mps2: float = 0.0
        self.ego_yaw_rad_s: float = 0.0
        self.cam_dx: float = 0.0
        self.cam_dy: float = 0.0
        self.horizon_y: float = 0.55

    def reset(self) -> None:
        self.prev_gray = None
        self.prev_t = -1.0
        self.ego_speed_mps = 8.0
        self.prev_speed_mps = 8.0
        self.ego_accel_mps2 = 0.0
        self.ego_yaw_rad_s = 0.0
        self.cam_dx = 0.0
        self.cam_dy = 0.0
        self.horizon_y = 0.55

    def step(
        self,
        frame_bgr: np.ndarray,
        t_sec: float,
        vehicle_boxes_xyxy: list[tuple[float, float, float, float]],
        horizon_y: float | None = None,
    ) -> dict[str, Any]:
        orig_h, orig_w = frame_bgr.shape[:2]
        # Downsample to 320x180 for < 1.8 ms optical flow + environment analysis
        sw, sh = 320, 180
        sx, sy = sw / max(orig_w, 1), sh / max(orig_h, 1)
        small = cv2.resize(frame_bgr, (sw, sh), interpolation=cv2.INTER_AREA)
        gray = cv2.cvtColor(small, cv2.COLOR_BGR2GRAY)

        # --- 1. Environment Analysis (Night / Glare / Fog-Rain) ---
        road_patch = gray[int(sh * 0.20) : int(sh * 0.85), :]
        brightness = float(np.mean(road_patch) / 255.0)
        contrast = float(np.std(road_patch) / 128.0)
        night_score = float(np.clip((0.36 - brightness) / 0.24, 0.0, 1.0))
        glare_score = float(np.clip(np.mean(road_patch > 235) * 10.0, 0.0, 1.0))
        lap_var = float(cv2.Laplacian(road_patch, cv2.CV_32F).var())
        # Low contrast + muted edges indicates fog / heavy rain haze (not just pitch black night)
        haze_raw = np.clip((0.42 - contrast) / 0.28, 0.0, 1.0) * np.clip((260.0 - lap_var) / 220.0, 0.0, 1.0)
        fog_rain_score = float(np.clip(haze_raw * (1.0 - 0.55 * night_score), 0.0, 1.0))

        # --- 2. Sparse Optical Flow GMC + Ego Speed & Yaw ---
        cam_dx_full, cam_dy_full = 0.0, 0.0
        if self.prev_gray is not None and (t_sec - self.prev_t) > 0.02:
            dt = float(np.clip(t_sec - self.prev_t, 0.03, 0.45))
            # Build background mask excluding sky top, dynamic vehicles & static car hood/dashboard reflection
            mask = np.full((sh, sw), 255, dtype=np.uint8)
            mask[: int(sh * 0.12), :] = 0
            mask[int(sh * 0.80) :, :] = 0
            for x1, y1, x2, y2 in vehicle_boxes_xyxy:
                mx1 = max(0, int(x1 * sx) - 4)
                my1 = max(0, int(y1 * sy) - 4)
                mx2 = min(sw, int(x2 * sx) + 4)
                my2 = min(sh, int(y2 * sy) + 4)
                mask[my1:my2, mx1:mx2] = 0

            pts0 = cv2.goodFeaturesToTrack(
                self.prev_gray, maxCorners=90, qualityLevel=0.04, minDistance=12, mask=mask
            )
            if pts0 is not None and len(pts0) >= 8:
                pts1, st, _ = cv2.calcOpticalFlowPyrLK(
                    self.prev_gray, gray, pts0, None, winSize=(15, 15), maxLevel=2
                )
                good = (st.reshape(-1) == 1)
                p0 = pts0.reshape(-1, 2)[good]
                p1 = pts1.reshape(-1, 2)[good]
                if len(p0) >= 6:
                    # Upper-half points isolate pure camera yaw/pitch rotation (distant background)
                    upper = p0[:, 1] < sh * 0.58
                    if np.sum(upper) >= 5:
                        du = p1[upper] - p0[upper]
                        med_dx = float(np.median(du[:, 0]))
                        med_dy = float(np.median(du[:, 1]))
                    else:
                        d_all = p1 - p0
                        med_dx = float(np.median(d_all[:, 0]))
                        med_dy = float(np.median(d_all[:, 1]))

                    cam_dx_full = med_dx / max(sx, 1e-6)
                    cam_dy_full = med_dy / max(sy, 1e-6)

                    # Yaw rate from horizontal sky/horizon flow (positive = turning right)
                    # HFOV ~ 105 deg -> ~1.83 rad across sw pixels
                    raw_yaw = (-med_dx / max(sw, 1)) * 1.83 / dt
                    self.ego_yaw_rad_s = 0.45 * float(np.clip(raw_yaw, -1.2, 1.2)) + 0.55 * self.ego_yaw_rad_s

                    # Turn-immune forward ego speed from PURE VERTICAL downward road flow below camera horizon!
                    # Exclude static dashboard/hood (y >= 0.80) & sky above horizon_y so reflections don't lock speed to 5 km/h.
                    h_norm = float(np.clip(self.horizon_y if horizon_y is None else horizon_y, 0.46, 0.72))
                    vp_y = sh * (h_norm - 0.04)
                    ground = (p0[:, 1] >= sh * max(0.50, h_norm + 0.02)) & (p0[:, 1] < sh * 0.80)
                    if np.sum(ground) >= 4:
                        gp0 = p0[ground]
                        gp1 = p1[ground]
                        dy_g = (gp1[:, 1] - gp0[:, 1]) - med_dy
                        y_below = np.maximum(gp0[:, 1] - vp_y, 10.0)
                        vert_rates = (dy_g / y_below) / dt
                        # Straight driving: p72 ignores zero-flow windshield glare while reading true moving asphalt;
                        # Sharp turns: median + turn_damp blocks fisheye roll from inflating slow turns.
                        is_turning = abs(self.ego_yaw_rad_s) >= 0.18
                        stat_vert = float(np.median(vert_rates)) if is_turning else float(np.percentile(vert_rates, 72.0))
                        med_vert = float(np.clip(stat_vert, 0.0, 2.8))
                        turn_damp = 1.0 / (1.0 + 1.4 * max(0.0, abs(self.ego_yaw_rad_s) - 0.18))
                        # Calibrated for p72 ground flow (matches real ~48 km/h dashcam speed without 2x over-reading)
                        est_speed = float(np.clip(med_vert * 13.0 * turn_damp, 0.0, 36.0))
                        self.prev_speed_mps = self.ego_speed_mps
                        self.ego_speed_mps = 0.40 * est_speed + 0.60 * self.ego_speed_mps
                        raw_acc = (self.ego_speed_mps - self.prev_speed_mps) / dt
                        self.ego_accel_mps2 = 0.35 * float(np.clip(raw_acc, -9.0, 6.0)) + 0.65 * self.ego_accel_mps2
                    else:
                        self.ego_speed_mps *= 0.94

        self.cam_dx = cam_dx_full
        self.cam_dy = cam_dy_full
        self.prev_gray = gray
        self.prev_t = t_sec

        # Human-readable environment tags
        time_tag = "Ban đêm" if night_score >= 0.55 else "Ban ngày"
        weather_tag = "Mưa / Sương" if fog_rain_score >= 0.42 else ("Chói đèn" if glare_score >= 0.45 else "Quang đãng")
        road_tag = "Cao tốc" if self.ego_speed_mps >= 16.0 else ("Đô thị" if self.ego_speed_mps >= 3.5 else "Đi chậm / Dừng")

        return {
            "brightness": round(brightness, 3),
            "night_score": round(night_score, 3),
            "glare_score": round(glare_score, 3),
            "fog_rain_score": round(fog_rain_score, 3),
            "ego_speed_mps": round(self.ego_speed_mps, 2),
            "ego_kmh": round(self.ego_speed_mps * 3.6, 1),
            "ego_accel_mps2": round(self.ego_accel_mps2, 2),
            "ego_yaw_rad_s": round(self.ego_yaw_rad_s, 3),
            "cam_dx": cam_dx_full,
            "cam_dy": cam_dy_full,
            "time_tag": time_tag,
            "weather_tag": weather_tag,
            "road_tag": road_tag,
        }


def detect_brake_light_cue(
    frame_bgr: np.ndarray,
    x1: float,
    y1: float,
    x2: float,
    y2: float,
    prev_red_ema: float | None,
    night_score: float = 0.0,
) -> tuple[float, float]:
    """Detect sudden bright-red brake-light flare on rear left/right tail-lamp strips.

    Returns (brake_cue_score in [0, 1], updated_red_ema).
    """
    ih, iw = frame_bgr.shape[:2]
    bw, bh = x2 - x1, y2 - y1
    if bw < 22 or bh < 18:
        return 0.0, (prev_red_ema if prev_red_ema is not None else 0.0)

    # Sample left & right tail-lamp strips (middle vertical band 32%..72% of vehicle height)
    ry1 = max(0, int(y1 + 0.32 * bh))
    ry2 = min(ih, int(y1 + 0.72 * bh))
    lx1, lx2 = max(0, int(x1 + 0.04 * bw)), min(iw, int(x1 + 0.30 * bw))
    rx1, rx2 = max(0, int(x1 + 0.70 * bw)), min(iw, int(x1 + 0.96 * bw))
    if ry2 <= ry1 or lx2 <= lx1 or rx2 <= rx1:
        return 0.0, (prev_red_ema if prev_red_ema is not None else 0.0)

    def red_intensity(patch: np.ndarray) -> float:
        b = patch[:, :, 0].astype(np.float32)
        g = patch[:, :, 1].astype(np.float32)
        r = patch[:, :, 2].astype(np.float32)
        # Pure bright red excess: high R, much higher than G and B
        red_ex = np.maximum(0.0, r - 0.60 * g - 0.50 * b)
        bright_mask = (r > (145.0 if night_score < 0.5 else 170.0)) & (red_ex > 45.0)
        return float(np.mean(bright_mask))

    # Symmetry check: real brake lights illuminate BOTH left and right rear lamps!
    left_r = red_intensity(frame_bgr[ry1:ry2, lx1:lx2])
    right_r = red_intensity(frame_bgr[ry1:ry2, rx1:rx2])
    sym_red = min(left_r, right_r) * 0.7 + 0.3 * (0.5 * (left_r + right_r))

    if prev_red_ema is None:
        return 0.0, sym_red

    # Sudden flare above vehicle's own baseline (avoids triggering on red-painted cars!)
    delta = max(0.0, sym_red - prev_red_ema)
    new_ema = 0.20 * sym_red + 0.80 * prev_red_ema
    cue = float(np.clip((delta - 0.018) / 0.065, 0.0, 1.0))
    if sym_red > 0.14 and min(left_r, right_r) > 0.06:
        cue = max(cue, float(np.clip((sym_red - 0.10) / 0.18, 0.0, 0.75)))
    return cue, new_ema


def merge_full_and_horizon_detections(
    full_dets: list[tuple[float, float, float, float, int, float, bool]],
    crop_dets: list[tuple[float, float, float, float, int, float, bool]],
    iou_thr: float = 0.45,
) -> list[tuple[float, float, float, float, int, float, bool]]:
    """Class-agnostic NMS merge prioritizing sharper high-conf detections without double boxes.

    Each det is (x1, y1, x2, y2, cls_id, conf, is_far_scan).
    """
    combined = full_dets + crop_dets
    if not combined:
        return []
    # Sort by confidence descending (slight +0.05 bonus to full-frame for large nearby vehicles)
    combined.sort(key=lambda d: d[5] + (0.04 if not d[6] else 0.0), reverse=True)
    kept: list[tuple[float, float, float, float, int, float, bool]] = []
    for cand in combined:
        cx1, cy1, cx2, cy2 = cand[0], cand[1], cand[2], cand[3]
        c_area = max(1.0, (cx2 - cx1) * (cy2 - cy1))
        dup = False
        for k in kept:
            ix1, iy1 = max(cx1, k[0]), max(cy1, k[1])
            ix2, iy2 = min(cx2, k[2]), min(cy2, k[3])
            iw, ih = max(0.0, ix2 - ix1), max(0.0, iy2 - iy1)
            inter = iw * ih
            if inter <= 0:
                continue
            k_area = max(1.0, (k[2] - k[0]) * (k[3] - k[1]))
            iou = inter / (c_area + k_area - inter)
            contain = inter / min(c_area, k_area)
            if iou >= iou_thr or contain >= 0.78:
                dup = True
                break
        if not dup:
            kept.append(cand)
    return kept


def build_curved_corridor_polygon(
    ego_yaw_rad_s: float, horizon_y: float = 0.58, lead_y_stop: float | None = None
) -> list[list[float]]:
    """Return normalized 8-point curved ego-lane carpet flat on the road, stopping cleanly at horizon or lead vehicle tires."""
    y_bot = 0.93
    y_top = float(np.clip(horizon_y + 0.015, 0.48, 0.74))
    if lead_y_stop is not None:
        # Stop the lane carpet right under the lead vehicle's rear tires instead of painting over its body/sky
        y_top = float(np.clip(max(y_top, lead_y_stop), 0.48, 0.84))
    span = max(0.09, y_bot - y_top)
    # Scale top half-width proportionally to how close y_top is to y_bot (preserves true road perspective!)
    full_span = max(0.18, y_bot - float(np.clip(horizon_y + 0.015, 0.48, 0.74)))
    reach_frac = float(np.clip(span / full_span, 0.25, 1.0))
    bend = float(np.clip(ego_yaw_rad_s * 0.16, -0.14, 0.14))
    left_pts = []
    right_pts = []
    for f in (0.0, 0.35, 0.70, 1.0):
        ff = f * reach_frac
        y = y_bot - f * span
        half_w = 0.23 * (1.0 - ff) + 0.042 * ff
        cx = 0.50 + bend * (ff * ff)
        left_pts.append([round(float(np.clip(cx - half_w, 0.02, 0.98)), 4), round(y, 4)])
        right_pts.append([round(float(np.clip(cx + half_w, 0.02, 0.98)), 4), round(y, 4)])
    return left_pts + list(reversed(right_pts))
