"use client";

import React, { useEffect, useMemo, useState } from "react";
import {
  Activity,
  AlertTriangle,
  Award,
  CheckCircle2,
  Clock,
  Eye,
  Info,
  Pause,
  Play,
  Radar,
  ShieldAlert,
  ShieldCheck,
  SkipBack,
  SkipForward,
  SlidersHorizontal,
  Table2,
} from "lucide-react";
import benchmarksData from "@/data/benchmarks.json";
import researchData from "@/data/research_dashboard.json";
import TrainingCurvesSection, {
  type LatencyBreakdown,
  type TrainingCurveEntry,
} from "./TrainingCurvesSection";

interface ModelEvalEntry {
  id: string;
  label: string;
  short_label: string;
  backbone: string;
  n_videos: number;
  n_pos: number;
  n_neg: number;
  latency_ms: number;
  fps: number;
  calibrated_thresholds: {
    best_f1: number;
    fpr10: number;
    fpr5: number;
  };
  metrics: {
    ap_overall: number;
    roc_auc: number;
    map_horizons: number;
    ap_05: number;
    ap_10: number;
    ap_15: number;
    ap_20: number;
    mtta: number;
    tta_r80: number;
    fpr_r80: number;
    ap_3seed_mean: number | null;
    ap_3seed_std: number | null;
    ap20_3seed_mean: number | null;
    map4h_3seed_mean: number | null;
  };
  max_probs: number[];
  tau_grid: number[];
  tta_grid: number[];
}

interface PipelineFrame {
  t: number;
  ego_kmh: number;
  n_veh: number;
  n_ego: number;
  min_dist_m: number | null;
  min_ttc_s: number | null;
  closing_kmh: number;
  cutin: number;
  brake: number;
  v2v: number;
  raw_ego: number;
  raw_tsm: number;
  vis_energy: number;
  p_v2: number;
  p_tsm: number;
  aux: [number, number, number, number, number];
}

interface PipelineCase {
  video_id: string;
  tag: string;
  title: string;
  description: string;
  target: number;
  time_of_event: number | null;
  time_of_alert: number | null;
  clip_end_sec: number;
  brightness: number;
  night_score: number;
  fog_rain_score: number;
  max_p_v2: number;
  max_p_tsm: number;
  frames: PipelineFrame[];
}

interface BaselineRow {
  method: string;
  backbone: string;
  ap_overall: number;
  map_horizons: number;
  ap_05: number;
  ap_10: number;
  ap_15: number;
  ap_20: number;
  mtta: number;
  tta_r80: number;
  fpr_r80: number;
}

interface Level2RunRow {
  method: string;
  ap_overall_mean: number;
  ap_overall_std: number;
  map_horizons_mean: number;
  map_horizons_std: number;
  ap_05_mean: number;
  ap_10_mean: number;
  ap_20_mean: number;
  mtta_mean: number;
  mtta_std: number;
  tta_r80_mean: number;
  fpr_r80_mean: number;
  fpr10_actual_fpr: number;
}

interface ExternalTestRow {
  model_id: string;
  model_label: string;
  threshold: number;
  n_videos: number;
  n_accident: number;
  n_normal: number;
  AP: number;
  ROC_AUC: number;
  Accuracy: number;
  Precision: number;
  Recall: number;
  F1: number;
  FPR: number;
  TP: number;
  FP: number;
  TN: number;
  FN: number;
  mean_ms_per_frame: number;
  mean_effective_fps: number;
}

const SAFETY_GATES = [
  { id: "Ngưỡng 1", name: "3D Che khuất & Tách làn", desc: "Đóng băng vận tốc ảo khi bị che khuất; tách làn bằng bề rộng vật lý + độ sâu 3D." },
  { id: "Ngưỡng 2", name: "Ngưỡng Động năng (<15 km/h)", desc: "Đi chậm đèn đỏ, bãi đỗ xe, ôm cua chậm không có xe lao nhanh → giữ An toàn." },
  { id: "Ngưỡng 3", name: "Hành lang cong + Chân trời", desc: "Tự bám đường chân trời thực, bẻ cong theo vô-lăng và dừng dưới bánh xe đi trước." },
  { id: "Ngưỡng 4", name: "Lọc chói/gạt mưa 2 khung", desc: "Chặn lóe chói đèn/gạt mưa đột ngột, đòi hỏi 2 khung liên tiếp mới báo Đỏ." },
  { id: "Ngưỡng 5", name: "Hướng Pixel & Đồng thuận AI", desc: "Bù xoay cầu cong, bắt buộc trượt pixel vào làn khi cắt làn, loại xe ngược chiều làn bên." },
];

function interpolateTta(tauGrid: number[], ttaGrid: number[], tau: number): number {
  if (!tauGrid.length) return 0;
  if (tau <= tauGrid[0]) return ttaGrid[0];
  if (tau >= tauGrid[tauGrid.length - 1]) return ttaGrid[tauGrid.length - 1];
  for (let i = 0; i < tauGrid.length - 1; i++) {
    if (tau >= tauGrid[i] && tau <= tauGrid[i + 1]) {
      const f = (tau - tauGrid[i]) / Math.max(1e-6, tauGrid[i + 1] - tauGrid[i]);
      return ttaGrid[i] * (1 - f) + ttaGrid[i + 1] * f;
    }
  }
  return ttaGrid[0];
}

function easeInOut(x: number): number {
  const c = Math.max(0, Math.min(1, x));
  return c * c * (3 - 2 * c);
}

/** Smooth noisy raw distances & speeds (eliminates 1-frame teleporting/jitter during 60 FPS replay) */
function buildSmoothedTracks(frames: PipelineFrame[]): { dists: (number | null)[]; speeds: number[] } {
  const n = frames.length;
  if (!n) return { dists: [], speeds: [] };
  const rawD: (number | null)[] = frames.map((f) => f.min_dist_m);
  // Fill short null dropouts linearly so lead vehicle never flickers in/out
  const filled: (number | null)[] = [...rawD];
  let lastValid = -1;
  for (let i = 0; i < n; i++) {
    if (filled[i] !== null) {
      if (lastValid >= 0 && i - lastValid > 1 && i - lastValid <= 12) {
        const a = filled[lastValid] as number;
        const b = filled[i] as number;
        for (let k = lastValid + 1; k < i; k++) {
          filled[k] = a + ((b - a) * (k - lastValid)) / (i - lastValid);
        }
      }
      lastValid = i;
    }
  }
  const dists: (number | null)[] = new Array(n).fill(null);
  const speeds: number[] = new Array(n).fill(0);
  const wts = [1, 2, 3, 4, 3, 2, 1];
  for (let i = 0; i < n; i++) {
    let ds = 0;
    let dw = 0;
    let ss = 0;
    let sw = 0;
    for (let o = -3; o <= 3; o++) {
      const j = Math.max(0, Math.min(n - 1, i + o));
      const wt = wts[o + 3];
      ss += frames[j].ego_kmh * wt;
      sw += wt;
      if (filled[j] !== null) {
        ds += (filled[j] as number) * wt;
        dw += wt;
      }
    }
    speeds[i] = ss / sw;
    dists[i] = dw > 0 ? ds / dw : null;
  }
  return { dists, speeds };
}

function sampleInterpolatedFrame(
  frames: PipelineFrame[],
  smooth: { dists: (number | null)[]; speeds: number[] },
  pos: number
): PipelineFrame | null {
  if (!frames.length) return null;
  const clamped = Math.max(0, Math.min(frames.length - 1, pos));
  const i0 = Math.floor(clamped);
  const i1 = Math.min(frames.length - 1, i0 + 1);
  const a = clamped - i0;
  const f0 = frames[i0];
  const f1 = frames[i1];
  const lerp = (u: number, v: number) => u + (v - u) * a;
  const d0 = smooth.dists[i0];
  const d1 = smooth.dists[i1];
  const dist = d0 !== null && d1 !== null ? lerp(d0, d1) : d0 ?? d1;
  const ttc =
    f0.min_ttc_s !== null && f1.min_ttc_s !== null
      ? lerp(f0.min_ttc_s, f1.min_ttc_s)
      : f0.min_ttc_s ?? f1.min_ttc_s;
  return {
    t: lerp(f0.t, f1.t),
    ego_kmh: lerp(smooth.speeds[i0] ?? f0.ego_kmh, smooth.speeds[i1] ?? f1.ego_kmh),
    n_veh: Math.round(lerp(f0.n_veh, f1.n_veh)),
    n_ego: Math.round(lerp(f0.n_ego, f1.n_ego)),
    min_dist_m: dist,
    min_ttc_s: ttc,
    closing_kmh: lerp(f0.closing_kmh, f1.closing_kmh),
    cutin: lerp(f0.cutin, f1.cutin),
    brake: lerp(f0.brake, f1.brake),
    v2v: lerp(f0.v2v, f1.v2v),
    raw_ego: lerp(f0.raw_ego, f1.raw_ego),
    raw_tsm: lerp(f0.raw_tsm, f1.raw_tsm),
    vis_energy: lerp(f0.vis_energy, f1.vis_energy),
    p_v2: lerp(f0.p_v2, f1.p_v2),
    p_tsm: lerp(f0.p_tsm, f1.p_tsm),
    aux: [
      lerp(f0.aux[0], f1.aux[0]),
      lerp(f0.aux[1], f1.aux[1]),
      lerp(f0.aux[2], f1.aux[2]),
      lerp(f0.aux[3], f1.aux[3]),
      lerp(f0.aux[4], f1.aux[4]),
    ],
  };
}

/** Smooth 60 FPS 3D Perspective ADAS Radar Replay faithfully depicting each Nexar scenario */
function RoadScenarioReplay({
  activeCase,
  frame,
  playFrac,
  threshold,
  status,
  reducedMotion,
}: {
  activeCase: PipelineCase;
  frame: PipelineFrame;
  playFrac: number;
  threshold: number;
  status: "safe" | "caution" | "danger";
  reducedMotion: boolean;
}) {
  const w = 720;
  const h = 216;
  const cx = w / 2;
  const horizonY = 58;
  const groundY = 192;

  const vid = activeCase.video_id;
  const isNight = activeCase.night_score >= 0.45 || vid === "00588";
  const isSafeCase = activeCase.target === 0;
  const accent = status === "danger" ? "#f43f5e" : status === "caution" ? "#fbbf24" : "#22d3ee";
  const accentFill =
    status === "danger"
      ? "rgba(244, 63, 94, 0.22)"
      : status === "caution"
      ? "rgba(251, 191, 36, 0.18)"
      : "rgba(34, 211, 238, 0.14)";

  // Smooth scenario danger intensity (0 -> 1) driven directly by interpolated AI risk
  const riskProg = easeInOut((frame.p_v2 - 0.18) / Math.max(0.25, activeCase.max_p_v2 - 0.18));
  const hazardActive = !isSafeCase && frame.p_v2 >= Math.max(0.32, threshold * 0.58);

  // Smooth scrolling road markings (60 FPS when playing, static when prefers-reduced-motion)
  const dashShift = reducedMotion ? "0" : ((frame.t * Math.max(12, frame.ego_kmh) * 2.5) % 34).toFixed(1);

  // Case-faithful smooth lead-vehicle distance (uses smoothed real distance, never teleports!)
  const baseDist = frame.min_dist_m !== null ? Math.min(50, Math.max(5, frame.min_dist_m)) : 32;
  const displayDist = isSafeCase
    ? Math.max(18, baseDist)
    : vid === "00588"
    ? 44 - riskProg * 33
    : Math.min(baseDist, 42 - riskProg * 30);
  const nearFrac = Math.pow(Math.max(0.08, Math.min(1, (52 - displayDist) / 47)), 1.3);
  const leadY = horizonY + 14 + nearFrac * (groundY - horizonY - 56);
  const leadScale = 0.42 + nearFrac * 0.88;

  // Scenario-specific smooth visual actors (strictly 1-2 focused moving elements per case!)
  const isCutinCase = vid === "00558";
  const isV2VCase = vid === "00563";
  const isNightCase = vid === "00588";
  const isVsBaselineCase = vid === "00554";
  const isHardNegCase = vid === "01882";

  const showLead = !isNightCase && (frame.n_ego > 0 || frame.min_dist_m !== null || isVsBaselineCase || isV2VCase);
  const brakeActive = hazardActive && (isV2VCase || isVsBaselineCase || frame.brake >= 0.42);
  const showCutin = isCutinCase && riskProg > 0.12;
  const showV2V = isV2VCase && riskProg > 0.22;
  const showNightHazard = isNightCase && riskProg > 0.15;
  const suppressedTsmFp = isSafeCase && status === "safe" && frame.p_tsm >= threshold;

  // Smooth cut-in trajectory (#00558): amber SUV glides smoothly from right lane across dashed line into ego lane
  const cutinEase = easeInOut((riskProg - 0.12) / 0.88);
  const cutinDepth = 0.30 + cutinEase * 0.48;
  const cutinY = horizonY + 18 + cutinDepth * (groundY - horizonY - 54);
  const cutinScale = 0.48 + cutinDepth * 0.78;
  const laneSpanAtCutin = 46 + cutinDepth * 145;
  const cutinX = cx + laneSpanAtCutin * (1.12 - 0.94 * cutinEase);

  // Smooth V2V left-lane converging car (#00563)
  const v2vEase = easeInOut((riskProg - 0.22) / 0.78);
  const v2vLeftX = cx - 96 + v2vEase * 52;
  const v2vY = Math.max(horizonY + 24, leadY - 6);
  const v2vScale = Math.max(0.46, leadScale * 0.82);

  // Smooth ambient traffic drifting gently INSIDE their own adjacent lanes (never cutting in!)
  const leftPassFrac = ((playFrac * 1.4 + 0.25) % 1.0);
  const leftAmbY = horizonY + 18 + leftPassFrac * 96;
  const leftAmbScale = 0.36 + leftPassFrac * 0.56;
  const leftAmbX = cx - (56 + leftPassFrac * 148);

  const rightPassFrac = ((playFrac * 1.15 + 0.6) % 1.0);
  const rightAmbY = horizonY + 18 + rightPassFrac * 96;
  const rightAmbScale = 0.36 + rightPassFrac * 0.56;
  const rightAmbX = cx + (56 + rightPassFrac * 148);

  const ttcRemain =
    activeCase.time_of_event !== null ? Math.max(0, activeCase.time_of_event - frame.t) : null;

  // Bottom full-width Risk Progress Bar
  const barX = 16;
  const barW = w - 32;
  const barY = 200;
  const riskPx = Math.round(Math.min(1, Math.max(0, frame.p_v2)) * barW);
  const thrPx = barX + Math.round(Math.min(1, Math.max(0, threshold)) * barW);

  const renderCar = (
    x: number,
    y: number,
    scale: number,
    bodyFill: string,
    strokeCol: string,
    brakeGlow: boolean,
    label?: string,
    labelBg = "#050811"
  ) => (
    <g transform={`translate(${x.toFixed(1)}, ${y.toFixed(1)}) scale(${scale.toFixed(2)})`}>
      <ellipse cx={0} cy={14} rx={30} ry={6} fill="rgba(0,0,0,0.65)" />
      <rect x={-25} y={6} width={9} height={9} rx={2} fill="#020617" />
      <rect x={16} y={6} width={9} height={9} rx={2} fill="#020617" />
      <rect x={-27} y={-6} width={54} height={17} rx={5} fill={bodyFill} stroke={strokeCol} strokeWidth={1.6} />
      <path d="M -20 -6 L -14 -20 L 14 -20 L 20 -6 Z" fill={bodyFill} stroke={strokeCol} strokeWidth={1.5} />
      <path d="M -15 -7 L -11 -17 L 11 -17 L 15 -7 Z" fill="#091122" />
      {brakeGlow && (
        <>
          <circle cx={-19} cy={0} r={10} fill="rgba(239,68,68,0.45)" />
          <circle cx={19} cy={0} r={10} fill="rgba(239,68,68,0.45)" />
        </>
      )}
      <rect x={-24} y={-2.5} width={10} height={4.5} rx={1.5} fill={brakeGlow ? "#ff2e4c" : "#991b1b"} />
      <rect x={14} y={-2.5} width={10} height={4.5} rx={1.5} fill={brakeGlow ? "#ff2e4c" : "#991b1b"} />
      <rect x={-6} y={2} width={12} height={4.5} rx={1} fill="#cbd5e1" opacity={0.75} />
      {label && (
        <g>
          <rect x={-46} y={-40} width={92} height={16} rx={4.5} fill={labelBg} stroke={strokeCol} strokeWidth={1} />
          <text x={0} y={-29} textAnchor="middle" fontSize={9.2} fill="#f8fafc" className="font-mono font-bold">
            {label}
          </text>
        </g>
      )}
    </g>
  );

  // Stop safety carpet cleanly under the closest in-lane threat
  const carpetTopY = showCutin && cutinEase > 0.45
    ? Math.max(horizonY + 8, Math.min(leadY + 12 * leadScale, cutinY + 12 * cutinScale))
    : showLead
    ? leadY + 12 * leadScale
    : showNightHazard
    ? leadY + 10 * leadScale
    : horizonY + 10;
  const carpetTopHalfW = 24 + Math.max(0, (carpetTopY - horizonY) / (groundY - horizonY)) * 68;

  return (
    <div className="rounded-xl border border-slate-800 bg-[#050914] overflow-hidden">
      <svg
        viewBox={`0 0 ${w} ${h}`}
        className="w-full h-auto block select-none"
        role="img"
        aria-label="Mô phỏng góc nhìn tài xế 3D mượt 60 FPS theo từng tình huống"
      >
        <defs>
          <linearGradient id="skyGrad" x1="0" y1="0" x2="0" y2="1">
            <stop offset="0%" stopColor={isNight ? "#010308" : "#0b1930"} />
            <stop offset="100%" stopColor={isNight ? "#080f1f" : "#172c4d"} />
          </linearGradient>
          <linearGradient id="asphaltGrad" x1="0" y1="0" x2="0" y2="1">
            <stop offset="0%" stopColor={isNight ? "#070b14" : "#0e172a"} />
            <stop offset="100%" stopColor={isNight ? "#111827" : "#1e293b"} />
          </linearGradient>
          <linearGradient id="headlightBeam" x1="0" y1="1" x2="0" y2="0">
            <stop offset="0%" stopColor="#e0f2fe" stopOpacity="0.26" />
            <stop offset="100%" stopColor="#e0f2fe" stopOpacity="0.0" />
          </linearGradient>
          <linearGradient id="riskHorizGrad" x1="0" y1="0" x2="1" y2="0">
            <stop offset="0%" stopColor="#10b981" />
            <stop offset="55%" stopColor="#f59e0b" />
            <stop offset="100%" stopColor="#f43f5e" />
          </linearGradient>
        </defs>

        {/* Sky & Horizon */}
        <rect x={0} y={0} width={w} height={horizonY} fill="url(#skyGrad)" />
        {isNight && (
          <g fill="#94a3b8" opacity={0.45}>
            <circle cx={268} cy={22} r={1.2} />
            <circle cx={322} cy={16} r={1} />
            <circle cx={408} cy={24} r={1.3} />
            <circle cx={456} cy={18} r={1} />
          </g>
        )}
        <line x1={0} y1={horizonY} x2={w} y2={horizonY} stroke="#334155" strokeWidth={1} />

        {/* 3-Lane Perspective Highway */}
        <rect x={0} y={horizonY} width={w} height={h - horizonY} fill="#060a14" />
        <polygon points={`${cx - 88},${horizonY} ${cx + 88},${horizonY} ${w - 30},${groundY} 30,${groundY}`} fill="url(#asphaltGrad)" />
        <line x1={cx - 88} y1={horizonY} x2={30} y2={groundY} stroke="#475569" strokeWidth={2} />
        <line x1={cx + 88} y1={horizonY} x2={w - 30} y2={groundY} stroke="#475569" strokeWidth={2} />

        {/* Night Twin Headlight Cones (#00588) */}
        {isNight && (
          <g>
            <polygon points={`${cx - 54},${groundY} ${cx - 110},${horizonY + 10} ${cx + 10},${horizonY + 10} ${cx - 18},${groundY}`} fill="url(#headlightBeam)" />
            <polygon points={`${cx + 18},${groundY} ${cx - 10},${horizonY + 10} ${cx + 110},${horizonY + 10} ${cx + 54},${groundY}`} fill="url(#headlightBeam)" />
          </g>
        )}

        {/* Smooth 60 FPS Scrolling Lane Dividers */}
        <line
          x1={cx - 30}
          y1={horizonY}
          x2={cx - 122}
          y2={groundY}
          stroke="#94a3b8"
          strokeOpacity={0.62}
          strokeWidth={2}
          strokeDasharray="16 18"
          strokeDashoffset={-Number(dashShift)}
        />
        <line
          x1={cx + 30}
          y1={horizonY}
          x2={cx + 122}
          y2={groundY}
          stroke="#94a3b8"
          strokeOpacity={0.62}
          strokeWidth={2}
          strokeDasharray="16 18"
          strokeDashoffset={-Number(dashShift)}
        />

        {/* Active Safety Carpet */}
        <polygon
          points={`${cx - 96},${groundY} ${cx - carpetTopHalfW},${carpetTopY} ${cx + carpetTopHalfW},${carpetTopY} ${cx + 96},${groundY}`}
          fill={accentFill}
          stroke={accent}
          strokeWidth={1.6}
        />

        {/* Calm Neighboring Lane Traffic (glides smoothly inside adjacent lanes) */}
        {frame.n_veh >= 3 && !showV2V && renderCar(leftAmbX, leftAmbY, leftAmbScale, "#334155", "#64748b", false)}
        {(isSafeCase || frame.n_veh >= 5) && !showCutin &&
          renderCar(
            rightAmbX,
            rightAmbY,
            rightAmbScale,
            "#334155",
            isHardNegCase ? "#38bdf8" : "#64748b",
            false,
            isHardNegCase ? "GIỮ LÀN BÊN" : undefined
          )}

        {/* CASE #00563: Smooth V2V Two-Car Convergence Ahead */}
        {showV2V && (
          <g>
            {renderCar(v2vLeftX, v2vY, v2vScale, "#581c2c", "#f43f5e", true, "VA CHẠM V2V", "#881337")}
            <line x1={v2vLeftX + 18 * v2vScale} y1={v2vY} x2={cx - 18 * leadScale} y2={leadY} stroke="#f43f5e" strokeWidth={2.2} strokeDasharray="5 3" />
            <circle cx={(v2vLeftX + cx) * 0.5} cy={(v2vY + leadY) * 0.5} r={9} fill="rgba(244,63,94,0.32)" stroke="#fda4af" strokeWidth={1.6} />
          </g>
        )}

        {/* Lead Vehicle Ahead in Ego Lane */}
        {showLead &&
          renderCar(
            cx,
            leadY,
            leadScale,
            brakeActive ? "#7f1d1d" : "#475569",
            brakeActive ? "#f43f5e" : isSafeCase ? "#38bdf8" : accent,
            brakeActive,
            `${displayDist.toFixed(0)}m${brakeActive ? " · PHANH" : ""}`,
            brakeActive ? "#881337" : "#050811"
          )}

        {/* CASE #00588: Unlit Dark Hazard Emerging in Night Headlight Beam */}
        {showNightHazard &&
          renderCar(
            cx,
            leadY,
            leadScale,
            "#111827",
            "#f43f5e",
            false,
            `VẬT CẢN TỐI · ${displayDist.toFixed(0)}m`,
            "#881337"
          )}

        {/* CASE #00558: Smooth Amber SUV Cutting Across Right Dashed Line into Ego Lane */}
        {showCutin && (
          <g>
            <path
              d={`M ${(cutinX - 10).toFixed(0)} ${(cutinY + 6).toFixed(0)} Q ${(cx + 38).toFixed(0)} ${(cutinY - 12).toFixed(0)} ${(cx + 4).toFixed(0)} ${(cutinY + 8).toFixed(0)}`}
              fill="none"
              stroke="#fbbf24"
              strokeWidth={2.6}
              strokeDasharray="6 3"
            />
            {renderCar(cutinX, cutinY, cutinScale, "#78350f", "#fbbf24", false, "XE TẠT ĐẦU", "#78350f")}
          </g>
        )}

        {/* Road Distance / Scenario Callout Pill */}
        {suppressedTsmFp ? (
          <g>
            <rect x={cx - 118} y={144} width={236} height={21} rx={6} fill="rgba(6,78,59,0.94)" stroke="#34d399" strokeWidth={1.2} />
            <text x={cx} y={158} textAnchor="middle" fontSize={10} fill="#d1fae5" className="font-sans font-bold">
              Đã khử báo nhầm · AI cũ TSM kêu giả ({(frame.p_tsm * 100).toFixed(0)}%)
            </text>
          </g>
        ) : isVsBaselineCase && hazardActive ? (
          <g>
            <rect x={cx - 110} y={146} width={220} height={20} rx={6} fill="rgba(5,8,17,0.92)" stroke="#22d3ee" strokeWidth={1.1} />
            <text x={cx} y={159.5} textAnchor="middle" fontSize={9.8} fill="#e0f2fe" className="font-mono font-bold">
              AI mới {(frame.p_v2 * 100).toFixed(0)}% (Báo sớm) vs AI cũ {(frame.p_tsm * 100).toFixed(0)}%
            </text>
          </g>
        ) : (
          <g>
            <rect x={cx - 78} y={148} width={156} height={19} rx={6} fill="rgba(5,8,17,0.88)" stroke={accent} strokeWidth={1} />
            <text x={cx} y={161} textAnchor="middle" fontSize={10} fill="#f8fafc" className="font-mono font-bold">
              {!isSafeCase && frame.min_ttc_s !== null
                ? `Cách ${displayDist.toFixed(1)}m · TTC ${frame.min_ttc_s.toFixed(1)}s`
                : `Khoảng cách an toàn ${displayDist.toFixed(0)}m`}
            </text>
          </g>
        )}

        {/* Ego Hood Silhouette */}
        <path d={`M ${cx - 110} ${groundY} Q ${cx} ${groundY - 18} ${cx + 110} ${groundY} Z`} fill="#0f172a" stroke="#38bdf8" strokeWidth={1.6} />
        <text x={cx} y={groundY - 3} textAnchor="middle" fontSize={9} fill="#7dd3fc" className="font-sans font-bold tracking-wider">
          XE CỦA BẠN
        </text>

        {/* Top-Left Compact Telemetry Pill */}
        <rect x={12} y={10} width={228} height={38} rx={9} fill="rgba(5,8,17,0.86)" stroke="#1e293b" />
        <text x={22} y={26} fontSize={12} fill="#67e8f9" className="font-mono font-bold">
          {frame.ego_kmh.toFixed(0)} km/h
        </text>
        <text x={86} y={26} fontSize={10.5} fill="#cbd5e1" className="font-sans">
          · {frame.n_veh} xe · {isNight ? "Ban đêm" : "Ban ngày"}
        </text>
        <text x={22} y={41} fontSize={10} fill={!isSafeCase ? "#fda4af" : "#6ee7b7"} className="font-mono font-semibold">
          {ttcRemain !== null ? `Còn ${ttcRemain.toFixed(2)}s tới va chạm` : "Nhãn thật: Chuyến đi an toàn"}
        </text>

        {/* Top-Right Crisp Live Decision Pill */}
        <rect
          x={w - 224}
          y={10}
          width={212}
          height={38}
          rx={9}
          fill={status === "danger" ? "rgba(190,18,60,0.92)" : status === "caution" ? "rgba(217,119,6,0.92)" : "rgba(5,8,17,0.88)"}
          stroke={accent}
          strokeWidth={1.2}
        />
        <text x={w - 212} y={26} fontSize={11} fill="#ffffff" className="font-sans font-bold">
          {status === "danger" ? "BÁO NGUY HIỂM" : status === "caution" ? "CHÚ Ý SỚM" : "ĐANG AN TOÀN"}
        </text>
        <text x={w - 22} y={28} textAnchor="end" fontSize={15} fill="#ffffff" className="font-mono font-bold">
          {(frame.p_v2 * 100).toFixed(1)}%
        </text>
        <text x={w - 212} y={41} fontSize={9.5} fill="rgba(241,245,249,0.88)" className="font-mono">
          Ngưỡng {(threshold * 100).toFixed(0)}% · AI cũ {(frame.p_tsm * 100).toFixed(0)}%
        </text>

        {/* Bottom Full-Width Risk Progress Bar with Live Threshold Marker */}
        <rect x={barX} y={barY} width={barW} height={8} rx={4} fill="#0f172a" />
        <rect x={barX} y={barY} width={Math.max(4, riskPx)} height={8} rx={4} fill="url(#riskHorizGrad)" />
        <line x1={thrPx} y1={barY - 3} x2={thrPx} y2={barY + 11} stroke="#fbbf24" strokeWidth={2.2} />
      </svg>
    </div>
  );
}

export default function BenchmarkDashboard() {
  const eda = benchmarksData.eda;
  const rq1 = benchmarksData.rq1_baselines as BaselineRow[];
  const l2Runs = (benchmarksData.level2_fusion?.runs_3seed ?? []) as Level2RunRow[];
  const extRows = ((benchmarksData.external_test as ExternalTestRow[] | null) ?? []);

  const targets = researchData.targets as number[];
  const models = researchData.models as ModelEvalEntry[];
  const cases = researchData.pipeline_cases as PipelineCase[];
  const trainingCurves = ((researchData as unknown as { training_curves?: TrainingCurveEntry[] }).training_curves ?? []);
  const latencyBreakdown = (researchData as unknown as { latency_breakdown?: LatencyBreakdown }).latency_breakdown;

  const [selectedModelId, setSelectedModelId] = useState<string>(models[0]?.id ?? "v2_physics_vision");
  const [threshold, setThreshold] = useState<number>(models[0]?.calibrated_thresholds.fpr10 ?? 0.675);
  const [caseIdx, setCaseIdx] = useState<number>(0);
  const [playPos, setPlayPos] = useState<number>(Math.max(0, (cases[0]?.frames.length ?? 1) - 8));
  const [playing, setPlaying] = useState<boolean>(false);
  const [reducedMotion, setReducedMotion] = useState<boolean>(false);
  const [refTab, setRefTab] = useState<"rq1" | "ablation" | "locks">("rq1");

  useEffect(() => {
    const mq = window.matchMedia("(prefers-reduced-motion: reduce)");
    setReducedMotion(mq.matches);
    const onChange = (e: MediaQueryListEvent) => setReducedMotion(e.matches);
    mq.addEventListener("change", onChange);
    return () => mq.removeEventListener("change", onChange);
  }, []);

  const activeModel = useMemo(
    () => models.find((m) => m.id === selectedModelId) ?? models[0],
    [models, selectedModelId]
  );
  const activeCase = cases[caseIdx] ?? cases[0];
  const frames = activeCase?.frames ?? [];
  const smoothedTracks = useMemo(() => buildSmoothedTracks(frames), [frames]);
  const maxPos = Math.max(0, frames.length - 1);
  const safePos = Math.min(playPos, maxPos);
  const safeFrameIdx = Math.round(safePos);
  const curFrame = useMemo(
    () => sampleInterpolatedFrame(frames, smoothedTracks, safePos),
    [frames, smoothedTracks, safePos]
  );

  // Smooth 60 FPS continuous requestAnimationFrame playback (~4.5 frames/sec cinematic pace)
  useEffect(() => {
    if (!playing || maxPos <= 0) return;
    let rafId = 0;
    let lastTs = performance.now();
    const tick = (now: number) => {
      const dtSec = Math.min(0.08, Math.max(0.001, (now - lastTs) / 1000));
      lastTs = now;
      setPlayPos((prev) => {
        const next = prev + dtSec * 4.5;
        if (next >= maxPos) {
          setPlaying(false);
          return maxPos;
        }
        return next;
      });
      rafId = window.requestAnimationFrame(tick);
    };
    rafId = window.requestAnimationFrame(tick);
    return () => window.cancelAnimationFrame(rafId);
  }, [playing, maxPos]);

  const handleSelectModel = (id: string) => {
    setSelectedModelId(id);
    const found = models.find((m) => m.id === id);
    if (found) setThreshold(found.calibrated_thresholds.fpr10);
  };

  const handleSelectCase = (idx: number) => {
    setPlaying(false);
    setCaseIdx(idx);
    const targetFrames = cases[idx]?.frames ?? [];
    if (!targetFrames.length) {
      setPlayPos(0);
      return;
    }
    let peak = 0;
    for (let i = 1; i < targetFrames.length; i++) {
      if (targetFrames[i].p_v2 > targetFrames[peak].p_v2) peak = i;
    }
    setPlayPos(peak);
  };

  // Live 225-video Confusion Matrix & Metrics
  const liveEval = useMemo(() => {
    let tp = 0;
    let fp = 0;
    let tn = 0;
    let fn = 0;
    const probs = activeModel.max_probs;
    for (let i = 0; i < targets.length; i++) {
      const pred = probs[i] >= threshold ? 1 : 0;
      const y = targets[i];
      if (y === 1 && pred === 1) tp++;
      else if (y === 0 && pred === 1) fp++;
      else if (y === 0 && pred === 0) tn++;
      else fn++;
    }
    const total = Math.max(1, tp + fp + tn + fn);
    const pos = Math.max(1, tp + fn);
    const neg = Math.max(1, tn + fp);
    const precision = tp + fp > 0 ? tp / (tp + fp) : 0;
    const recall = tp / pos;
    const f1 = precision + recall > 0 ? (2 * precision * recall) / (precision + recall) : 0;
    const accuracy = (tp + tn) / total;
    const fpr = fp / neg;
    const specificity = tn / neg;
    const ttaAtTau = interpolateTta(activeModel.tau_grid, activeModel.tta_grid, threshold);
    return { tp, fp, tn, fn, total, pos, neg, precision, recall, f1, accuracy, fpr, specificity, ttaAtTau };
  }, [activeModel, targets, threshold]);

  const caseOutcome = useMemo(() => {
    if (!activeCase || !frames.length) {
      return { firstV2: null as number | null, firstTsm: null as number | null, ttaV2: null as number | null, verdict: "TN" };
    }
    const firstV2 = frames.find((f) => f.p_v2 >= threshold)?.t ?? null;
    const firstTsm = frames.find((f) => f.p_tsm >= threshold)?.t ?? null;
    const ttaV2 =
      activeCase.target === 1 && activeCase.time_of_event !== null && firstV2 !== null
        ? Math.max(0, activeCase.time_of_event - firstV2)
        : null;
    const verdict =
      activeCase.target === 1
        ? firstV2 !== null
          ? "TP"
          : "FN"
        : firstV2 !== null
        ? "FP"
        : "TN";
    return { firstV2, firstTsm, ttaV2, verdict };
  }, [activeCase, frames, threshold]);

  // Synchronized Trajectory Chart
  const chartW = 720;
  const chartH = 140;
  const pad = { top: 12, right: 16, bottom: 22, left: 40 };
  const plotW = chartW - pad.left - pad.right;
  const plotH = chartH - pad.top - pad.bottom;

  const chartData = useMemo(() => {
    if (!frames.length) return { minT: 0, maxT: 1, v2Path: "", v2Area: "", tsmPath: "" };
    const t0 = frames[0].t;
    const t1 = Math.max(frames[frames.length - 1].t, activeCase.time_of_event ?? 0, t0 + 1);
    const xOf = (t: number) => pad.left + ((t - t0) / (t1 - t0)) * plotW;
    const yOf = (p: number) => pad.top + (1 - Math.min(1, Math.max(0, p))) * plotH;
    const v2Path = frames.map((f, i) => `${i === 0 ? "M" : "L"}${xOf(f.t).toFixed(1)},${yOf(f.p_v2).toFixed(1)}`).join(" ");
    const tsmPath = frames.map((f, i) => `${i === 0 ? "M" : "L"}${xOf(f.t).toFixed(1)},${yOf(f.p_tsm).toFixed(1)}`).join(" ");
    const baseY = (pad.top + plotH).toFixed(1);
    const v2Area = `${v2Path} L${xOf(frames[frames.length - 1].t).toFixed(1)},${baseY} L${xOf(t0).toFixed(1)},${baseY} Z`;
    return { minT: t0, maxT: t1, v2Path, v2Area, tsmPath };
  }, [frames, activeCase?.time_of_event, plotW, plotH]);

  const xOf = (t: number) => pad.left + ((t - chartData.minT) / Math.max(1e-3, chartData.maxT - chartData.minT)) * plotW;
  const yOf = (p: number) => pad.top + (1 - Math.min(1, Math.max(0, p))) * plotH;

  const curStatus: "safe" | "caution" | "danger" =
    curFrame && curFrame.p_v2 >= threshold
      ? "danger"
      : curFrame && curFrame.p_v2 >= Math.max(0.25, threshold * 0.65)
      ? "caution"
      : "safe";

  const v2BaselineRef = models[0];
  const bestRq1Ap = Math.max(...rq1.map((r) => r.ap_overall), 0);
  const bestRq1Ap20 = Math.max(...rq1.map((r) => r.ap_20), 0);
  const bestRq1Fpr = Math.min(...rq1.map((r) => r.fpr_r80), 1);

  return (
    <div className="space-y-4">
      {/* Top 4 Executive Summary Cards (Plain Vietnamese + Verified Academic Figures) */}
      <section className="grid grid-cols-1 gap-3 sm:grid-cols-2 xl:grid-cols-4">
        <div className="rounded-2xl border border-cyan-500/35 bg-surface-card p-3.5">
          <div className="flex items-center justify-between text-xs text-slate-400">
            <span>Độ chính xác tổng thể (AP)</span>
            <Award className="h-4 w-4 text-cyan-400" aria-hidden="true" />
          </div>
          <div className="mt-1.5 font-mono text-2xl font-bold tracking-tight text-cyan-300 tabular-nums">
            {((v2BaselineRef.metrics.ap_3seed_mean ?? v2BaselineRef.metrics.ap_overall) * 100).toFixed(2)}%
          </div>
          <p className="mt-1 text-[11px] text-slate-400">
            Trung bình 3 lần chạy · ROC-AUC <strong className="font-mono text-emerald-300">{(v2BaselineRef.metrics.roc_auc * 100).toFixed(1)}%</strong>
          </p>
        </div>

        <div className="rounded-2xl border border-slate-800/90 bg-surface-card p-3.5">
          <div className="flex items-center justify-between text-xs text-slate-400">
            <span>Cảnh báo sớm trước 2 giây</span>
            <Clock className="h-4 w-4 text-amber-400" aria-hidden="true" />
          </div>
          <div className="mt-1.5 font-mono text-2xl font-bold tracking-tight text-amber-300 tabular-nums">
            {((v2BaselineRef.metrics.ap20_3seed_mean ?? v2BaselineRef.metrics.ap_20) * 100).toFixed(2)}%
          </div>
          <p className="mt-1 text-[11px] text-slate-400">
            Báo sớm trung bình <strong className="font-mono text-cyan-300">{v2BaselineRef.metrics.mtta.toFixed(2)} giây</strong> trước va chạm
          </p>
        </div>

        <div className="rounded-2xl border border-slate-800/90 bg-surface-card p-3.5">
          <div className="flex items-center justify-between text-xs text-slate-400">
            <span>Tốc độ xử lý trực tiếp</span>
            <Radar className="h-4 w-4 text-emerald-400" aria-hidden="true" />
          </div>
          <div className="mt-1.5 font-mono text-2xl font-bold tracking-tight text-emerald-300 tabular-nums">
            {v2BaselineRef.fps.toFixed(1)} FPS
          </div>
          <p className="mt-1 text-[11px] text-slate-400">
            Chỉ <strong className="font-mono text-emerald-300">{v2BaselineRef.latency_ms.toFixed(1)} ms</strong>/khung trên RTX 2060 (đủ 3D + AI)
          </p>
        </div>

        <div className="rounded-2xl border border-slate-800/90 bg-surface-card p-3.5">
          <div className="flex items-center justify-between text-xs text-slate-400">
            <span>Chống nhìn trước tương lai</span>
            <ShieldCheck className="h-4 w-4 text-cyan-400" aria-hidden="true" />
          </div>
          <div className="mt-1.5 font-mono text-2xl font-bold tracking-tight text-slate-50 tabular-nums">
            {eda.max_clip_end_minus_event_sec.toFixed(2)}s
          </div>
          <p className="mt-1 text-[11px] text-slate-400">
            Cắt sạch trước va chạm · 1,500 video chuẩn (1050/225/225)
          </p>
        </div>
      </section>

      {/* =====================================================================
          MAIN 2-PANEL SPLIT DASHBOARD
          LEFT (7 cols): Visual Road Replay + Plain-Vietnamese 4-Step Flow
          RIGHT (5 cols): Easy-to-Read Confusion Matrix + Live Plain Summary + Metrics
         ===================================================================== */}
      <div className="grid grid-cols-1 gap-4 xl:grid-cols-12 items-start">
        {/* ================= LEFT PANEL: VISUAL DATA FLOW ================= */}
        <section className="xl:col-span-7 rounded-2xl border border-slate-800/90 bg-surface-card p-4 space-y-3">
          {/* Header + Play Controls */}
          <div className="flex flex-wrap items-center justify-between gap-2 border-b border-slate-800/80 pb-2.5">
            <div>
              <h2 className="flex items-center gap-2 text-sm font-bold text-slate-100">
                <Activity className="h-4 w-4 text-cyan-400" aria-hidden="true" />
                Khung 1 · Xem dữ liệu chạy thực tế (Từ Camera → Cảnh báo)
              </h2>
              <p className="mt-0.5 text-[11px] text-slate-400">
                Chọn 1 tình huống thực tế rồi bấm <strong className="text-slate-200">Chạy thử</strong> để xem AI nhìn đường, đo khoảng cách và bật còi sớm như thế nào.
              </p>
            </div>

            <div className="flex items-center gap-1.5">
              <button
                type="button"
                onClick={() => {
                  setPlaying(false);
                  setPlayPos((p) => Math.max(0, Math.floor(p) - 1));
                }}
                aria-label="Lùi 1 bước"
                className="inline-flex h-8 w-8 items-center justify-center rounded-lg border border-slate-800 bg-slate-900 text-slate-300 hover:bg-slate-800 cursor-pointer"
              >
                <SkipBack className="h-3.5 w-3.5" aria-hidden="true" />
              </button>
              <button
                type="button"
                onClick={() => {
                  if (!playing && safePos >= maxPos - 10) {
                    setPlayPos(Math.max(0, maxPos - 34));
                  }
                  setPlaying((p) => !p);
                }}
                className="inline-flex h-8 items-center gap-1.5 rounded-lg bg-cyan-400 px-3.5 text-xs font-bold text-slate-950 hover:bg-cyan-300 transition-colors cursor-pointer"
              >
                {playing ? (
                  <>
                    <Pause className="h-3.5 w-3.5" aria-hidden="true" /> Tạm dừng
                  </>
                ) : (
                  <>
                    <Play className="h-3.5 w-3.5" aria-hidden="true" /> Chạy thử
                  </>
                )}
              </button>
              <button
                type="button"
                onClick={() => {
                  setPlaying(false);
                  setPlayPos((p) => Math.min(maxPos, Math.ceil(p) + 1));
                }}
                aria-label="Tiến 1 bước"
                className="inline-flex h-8 w-8 items-center justify-center rounded-lg border border-slate-800 bg-slate-900 text-slate-300 hover:bg-slate-800 cursor-pointer"
              >
                <SkipForward className="h-3.5 w-3.5" aria-hidden="true" />
              </button>
            </div>
          </div>

          {/* 6 Easy-to-Understand Scenario Buttons */}
          <div className="grid grid-cols-2 gap-2 sm:grid-cols-3">
            {cases.map((c, idx) => {
              const selected = idx === caseIdx;
              const isPos = c.target === 1;
              return (
                <button
                  key={c.video_id}
                  type="button"
                  onClick={() => handleSelectCase(idx)}
                  className={`rounded-xl border px-2.5 py-2 text-left transition-colors cursor-pointer ${
                    selected
                      ? "border-cyan-400/80 bg-cyan-500/12 text-slate-50"
                      : "border-slate-800/90 bg-slate-950/60 text-slate-400 hover:border-slate-700 hover:text-slate-200"
                  }`}
                >
                  <div className="flex items-center justify-between gap-1 text-[10px]">
                    <span className={`inline-flex items-center gap-1 font-semibold ${isPos ? "text-rose-400" : "text-emerald-400"}`}>
                      <span className={`h-1.5 w-1.5 rounded-full ${isPos ? "bg-rose-400" : "bg-emerald-400"}`} aria-hidden="true" />
                      {isPos ? "Có tai nạn" : "Đi an toàn"}
                    </span>
                    <span className="font-mono text-slate-500">#{c.video_id}</span>
                  </div>
                  <div className="mt-0.5 truncate text-[11px] font-semibold text-slate-100">
                    {c.title.replace(/^(Va chạm|Bình thường)\s—\s/, "")}
                  </div>
                </button>
              );
            })}
          </div>

          {/* LIVE 60 FPS 3D PERSPECTIVE ROAD SIMULATION */}
          {activeCase && curFrame && (
            <RoadScenarioReplay
              activeCase={activeCase}
              frame={curFrame}
              playFrac={maxPos > 0 ? safePos / maxPos : 0}
              threshold={threshold}
              status={curStatus}
              reducedMotion={reducedMotion}
            />
          )}

          {/* Compact 4-Step Plain-Vietnamese Transformation Strip */}
          {curFrame && activeCase && (
            <div className="grid grid-cols-2 gap-2 sm:grid-cols-4 text-[11px]">
              <div className="rounded-xl border border-slate-800 bg-[#070c18] p-2.5">
                <div className="text-[10px] font-bold text-cyan-300">1. Camera thu vào</div>
                <div className="mt-1 font-semibold text-slate-100">
                  {curFrame.ego_kmh.toFixed(0)} km/h · {curFrame.n_veh} xe
                </div>
                <div className="mt-0.5 text-[10px] text-slate-400">
                  {activeCase.night_score >= 0.45 ? "Đường tối / ban đêm" : "Ban ngày rõ nét"}
                </div>
              </div>

              <div className="rounded-xl border border-slate-800 bg-[#070c18] p-2.5">
                <div className="text-[10px] font-bold text-amber-300">2. AI đo khoảng cách</div>
                <div className="mt-1 font-semibold text-slate-100">
                  {curFrame.min_dist_m !== null ? `Cách ${curFrame.min_dist_m.toFixed(1)}m` : "Làn trước thoáng"}
                </div>
                <div className="mt-0.5 text-[10px] text-slate-400">
                  {curFrame.min_ttc_s !== null
                    ? `Va chạm sau ~${curFrame.min_ttc_s.toFixed(1)}s`
                    : curFrame.brake >= 0.35
                    ? "Phát hiện đèn phanh"
                    : "Chưa thu hẹp nguy hiểm"}
                </div>
              </div>

              <div className="rounded-xl border border-slate-800 bg-[#070c18] p-2.5">
                <div className="text-[10px] font-bold text-cyan-300">3. AI chấm rủi ro</div>
                <div className="mt-1 font-mono text-sm font-bold text-slate-100 tabular-nums">
                  {(curFrame.p_v2 * 100).toFixed(1)}%
                </div>
                <div className="mt-0.5 text-[10px] text-slate-400">
                  So với bản cũ: {(curFrame.p_tsm * 100).toFixed(0)}%
                </div>
              </div>

              <div
                className={`rounded-xl border p-2.5 ${
                  caseOutcome.verdict === "TP" || caseOutcome.verdict === "TN"
                    ? "border-emerald-500/40 bg-emerald-950/15"
                    : "border-rose-500/40 bg-rose-950/20"
                }`}
              >
                <div className="text-[10px] font-bold text-slate-300">4. Kết quả cả chuyến</div>
                <div
                  className={`mt-1 font-bold ${
                    caseOutcome.verdict === "TP" || caseOutcome.verdict === "TN"
                      ? "text-emerald-300"
                      : "text-rose-300"
                  }`}
                >
                  {activeCase.target === 1
                    ? caseOutcome.ttaV2 !== null
                      ? `Báo sớm +${caseOutcome.ttaV2.toFixed(2)}s`
                      : "Chưa vượt ngưỡng"
                    : caseOutcome.firstV2 === null
                    ? "An toàn, không nhầm"
                    : "Bị báo nhầm (FP)"}
                </div>
                <div className="mt-0.5 font-mono text-[10px] text-slate-400">
                  Kết luận: {caseOutcome.verdict}
                </div>
              </div>
            </div>
          )}

          {/* Timeline Slider + Clickable Risk Chart */}
          <div className="rounded-xl border border-slate-800 bg-[#060a14] p-3 space-y-2">
            <div className="flex flex-wrap items-center justify-between gap-2 text-[11px]">
              <div className="flex flex-wrap items-center gap-3 text-slate-400">
                <span className="flex items-center gap-1.5 text-cyan-300 font-medium">
                  <span className="h-2 w-2 rounded-full bg-cyan-400" aria-hidden="true" /> AI mới (Mức 2)
                </span>
                <span className="flex items-center gap-1.5 text-slate-400">
                  <span className="h-2 w-2 rounded-full bg-slate-500" aria-hidden="true" /> AI cũ (TSM)
                </span>
                <span className="flex items-center gap-1.5 text-amber-300 font-mono">
                  <span className="inline-block w-3 border-t border-dashed border-amber-400" aria-hidden="true" /> Ngưỡng báo {(threshold * 100).toFixed(0)}%
                </span>
              </div>
              {curFrame && (
                <span className="font-mono text-[11px] text-cyan-300 tabular-nums">
                  Giây {curFrame.t.toFixed(1)}s ({safeFrameIdx + 1}/{frames.length})
                </span>
              )}
            </div>

            <input
              type="range"
              aria-label="Kéo để tua thời gian mô phỏng"
              min={0}
              max={maxPos}
              step={0.1}
              value={safePos}
              onChange={(e) => {
                setPlaying(false);
                setPlayPos(parseFloat(e.target.value));
              }}
              className="w-full accent-cyan-400 cursor-pointer"
            />

            <svg
              viewBox={`0 0 ${chartW} ${chartH}`}
              className="w-full h-auto cursor-pointer select-none"
              role="img"
              aria-label="Đồ thị so sánh xác suất rủi ro giữa AI mới và AI cũ"
              onClick={(e) => {
                if (!frames.length) return;
                const rect = e.currentTarget.getBoundingClientRect();
                const relX = ((e.clientX - rect.left) / Math.max(1, rect.width)) * chartW;
                const frac = Math.min(1, Math.max(0, (relX - pad.left) / plotW));
                const targetT = chartData.minT + frac * (chartData.maxT - chartData.minT);
                let best = 0;
                let bestD = Infinity;
                for (let i = 0; i < frames.length; i++) {
                  const d = Math.abs(frames[i].t - targetT);
                  if (d < bestD) {
                    bestD = d;
                    best = i;
                  }
                }
                setPlaying(false);
                setPlayPos(best);
              }}
            >
              <defs>
                <linearGradient id="dashV2Area" x1="0" y1="0" x2="0" y2="1">
                  <stop offset="0%" stopColor="#22d3ee" stopOpacity="0.24" />
                  <stop offset="100%" stopColor="#22d3ee" stopOpacity="0.0" />
                </linearGradient>
              </defs>

              {[0, 0.5, 1].map((v) => (
                <g key={v}>
                  <line x1={pad.left} y1={yOf(v)} x2={pad.left + plotW} y2={yOf(v)} stroke="#1e293b" />
                  <text x={pad.left - 7} y={yOf(v) + 3.5} textAnchor="end" fontSize={9.5} fill="#94a3b8" className="font-mono">
                    {Math.round(v * 100)}%
                  </text>
                </g>
              ))}

              {activeCase?.time_of_event !== null && (
                <line
                  x1={xOf(activeCase.time_of_event)}
                  y1={pad.top}
                  x2={xOf(activeCase.time_of_event)}
                  y2={pad.top + plotH}
                  stroke="#ef4444"
                  strokeWidth={1.8}
                />
              )}

              <line
                x1={pad.left}
                y1={yOf(threshold)}
                x2={pad.left + plotW}
                y2={yOf(threshold)}
                stroke="#f59e0b"
                strokeWidth={1.3}
                strokeDasharray="5 4"
              />

              {chartData.v2Area && <path d={chartData.v2Area} fill="url(#dashV2Area)" />}
              {chartData.tsmPath && <path d={chartData.tsmPath} fill="none" stroke="#64748b" strokeWidth={1.4} strokeOpacity={0.8} />}
              {chartData.v2Path && <path d={chartData.v2Path} fill="none" stroke="#22d3ee" strokeWidth={2.3} />}

              {curFrame && (
                <g>
                  <line
                    x1={xOf(curFrame.t)}
                    y1={pad.top}
                    x2={xOf(curFrame.t)}
                    y2={pad.top + plotH}
                    stroke="#38bdf8"
                    strokeWidth={1.3}
                    strokeDasharray="2 2"
                  />
                  <circle cx={xOf(curFrame.t)} cy={yOf(curFrame.p_v2)} r={4.5} fill="#22d3ee" stroke="#050811" strokeWidth={1.6} />
                </g>
              )}

              {[0, 0.25, 0.5, 0.75, 1].map((frac) => {
                const t = chartData.minT + frac * (chartData.maxT - chartData.minT);
                return (
                  <text key={frac} x={xOf(t)} y={pad.top + plotH + 15} textAnchor="middle" fontSize={9.5} fill="#94a3b8" className="font-mono">
                    {t.toFixed(1)}s
                  </text>
                );
              })}
            </svg>
          </div>
        </section>

        {/* ================= RIGHT PANEL: PLAIN METRICS & CONFUSION MATRIX ================= */}
        <section className="xl:col-span-5 rounded-2xl border border-slate-800/90 bg-surface-card p-4 space-y-3">
          {/* Header + Model Switcher */}
          <div className="space-y-2 border-b border-slate-800/80 pb-2.5">
            <div className="flex items-center justify-between gap-2">
              <h2 className="flex items-center gap-2 text-sm font-bold text-slate-100">
                <SlidersHorizontal className="h-4 w-4 text-cyan-400" aria-hidden="true" />
                Khung 2 · Kết quả kiểm thử (225 video)
              </h2>
              <span className="rounded-md border border-slate-800 bg-slate-950 px-2 py-0.5 font-mono text-[10px] text-cyan-300">
                112 Tai nạn · 113 An toàn
              </span>
            </div>

            <div className="grid grid-cols-2 gap-1.5">
              {models.map((m) => {
                const active = m.id === activeModel.id;
                return (
                  <button
                    key={m.id}
                    type="button"
                    onClick={() => handleSelectModel(m.id)}
                    className={`rounded-lg border px-2.5 py-1.5 text-left text-[11px] font-semibold transition-colors cursor-pointer ${
                      active
                        ? "border-cyan-400/80 bg-cyan-500/15 text-cyan-200"
                        : "border-slate-800 bg-slate-950/60 text-slate-400 hover:border-slate-700 hover:text-slate-200"
                    }`}
                  >
                    <div className="truncate">{m.short_label}</div>
                    <div className="font-mono text-[10px] font-normal text-slate-400 tabular-nums">
                      AP {(m.metrics.ap_overall * 100).toFixed(1)}% · {m.fps.toFixed(0)} FPS
                    </div>
                  </button>
                );
              })}
            </div>
          </div>

          {/* 3 Easy-to-Understand Sensitivity Modes */}
          <div className="rounded-xl border border-slate-800/90 bg-[#070c18] p-3 space-y-2">
            <div className="flex items-center justify-between text-xs">
              <span className="font-medium text-slate-200">Chọn độ nhạy cảnh báo</span>
              <span className="font-mono text-[11px] font-bold text-amber-300 tabular-nums">
                Ngưỡng τ = {(threshold * 100).toFixed(1)}%
              </span>
            </div>

            <div className="grid grid-cols-3 gap-1.5">
              {[
                { key: "best_f1", title: "Nhạy tối đa", tech: "Best-F1", val: activeModel.calibrated_thresholds.best_f1 },
                { key: "fpr10", title: "Cân bằng", tech: "FPR ≤ 10%", val: activeModel.calibrated_thresholds.fpr10 },
                { key: "fpr5", title: "Ít làm phiền", tech: "FPR ≤ 5%", val: activeModel.calibrated_thresholds.fpr5 },
              ].map((op) => {
                const isSel = Math.abs(threshold - op.val) < 0.008;
                return (
                  <button
                    key={op.key}
                    type="button"
                    onClick={() => setThreshold(op.val)}
                    className={`rounded-lg border px-2 py-1.5 text-center transition-colors cursor-pointer ${
                      isSel
                        ? "border-amber-400/80 bg-amber-500/15 text-amber-200"
                        : "border-slate-800 bg-slate-900/70 text-slate-300 hover:bg-slate-800"
                    }`}
                  >
                    <div className="text-[11px] font-bold">{op.title}</div>
                    <div className="font-mono text-[10px] text-slate-400">{op.tech}</div>
                  </button>
                );
              })}
            </div>

            <input
              type="range"
              aria-label="Kéo độ nhạy cảnh báo"
              min={0.1}
              max={0.95}
              step={0.005}
              value={threshold}
              onChange={(e) => setThreshold(parseFloat(e.target.value))}
              className="w-full accent-amber-400 cursor-pointer"
            />
          </div>

          {/* Easy-to-Read 2x2 Confusion Matrix */}
          <div className="space-y-1.5">
            <div className="flex items-center justify-between text-[11px]">
              <span className="font-bold text-slate-200">Ma trận nhầm lẫn (Confusion Matrix)</span>
              <span className="font-mono text-[10px] text-slate-400">Tự tính theo ngưỡng τ</span>
            </div>

            <div className="grid grid-cols-[88px_1fr_1fr] gap-1.5 text-xs">
              <div />
              <div className="text-center text-[10px] font-semibold text-slate-400">AI báo Nguy hiểm</div>
              <div className="text-center text-[10px] font-semibold text-slate-400">AI báo An toàn</div>

              <div className="flex flex-col justify-center pr-1 text-right">
                <span className="text-[11px] font-semibold text-rose-300">Thật: Tai nạn</span>
                <span className="font-mono text-[10px] text-slate-500">{liveEval.pos} video</span>
              </div>
              <div className="rounded-xl border border-emerald-500/45 bg-emerald-500/15 p-2 text-center">
                <div className="text-[10px] font-bold text-emerald-300">Bắt đúng (TP)</div>
                <div className="font-mono text-xl font-bold text-emerald-200 tabular-nums">{liveEval.tp}</div>
                <div className="font-mono text-[10px] text-emerald-300/90 tabular-nums">{(liveEval.recall * 100).toFixed(1)}%</div>
              </div>
              <div className="rounded-xl border border-rose-500/40 bg-rose-500/12 p-2 text-center">
                <div className="text-[10px] font-bold text-rose-300">Bỏ sót (FN)</div>
                <div className="font-mono text-xl font-bold text-rose-200 tabular-nums">{liveEval.fn}</div>
                <div className="font-mono text-[10px] text-rose-300/90 tabular-nums">{((1 - liveEval.recall) * 100).toFixed(1)}%</div>
              </div>

              <div className="flex flex-col justify-center pr-1 text-right">
                <span className="text-[11px] font-semibold text-emerald-300">Thật: An toàn</span>
                <span className="font-mono text-[10px] text-slate-500">{liveEval.neg} video</span>
              </div>
              <div className="rounded-xl border border-amber-500/40 bg-amber-500/12 p-2 text-center">
                <div className="text-[10px] font-bold text-amber-300">Báo nhầm (FP)</div>
                <div className="font-mono text-xl font-bold text-amber-200 tabular-nums">{liveEval.fp}</div>
                <div className="font-mono text-[10px] text-amber-300/90 tabular-nums">{(liveEval.fpr * 100).toFixed(1)}%</div>
              </div>
              <div className="rounded-xl border border-cyan-500/35 bg-cyan-500/10 p-2 text-center">
                <div className="text-[10px] font-bold text-cyan-300">Đúng an toàn (TN)</div>
                <div className="font-mono text-xl font-bold text-cyan-200 tabular-nums">{liveEval.tn}</div>
                <div className="font-mono text-[10px] text-cyan-300/90 tabular-nums">{(liveEval.specificity * 100).toFixed(1)}%</div>
              </div>
            </div>
          </div>

          {/* Plain-Vietnamese Live Summary Sentence (Zero Jargon!) */}
          <div className="rounded-xl border border-cyan-500/25 bg-cyan-500/[0.06] px-3 py-2.5 text-xs leading-relaxed text-slate-200">
            <div className="mb-1 flex items-center gap-1.5 text-[11px] font-bold text-cyan-300">
              <Info className="h-3.5 w-3.5 shrink-0" aria-hidden="true" />
              Đọc nhanh bằng lời tại mức nhạy này:
            </div>
            Cứ <strong className="font-mono text-white">10 lần</strong> còi kêu thì có khoảng{" "}
            <strong className="font-mono text-emerald-300">{(liveEval.precision * 10).toFixed(1)} lần</strong> là tai nạn thật
            (báo sớm trung bình <strong className="font-mono text-amber-300">{liveEval.ttaAtTau.toFixed(2)} giây</strong>). Trên{" "}
            <strong className="font-mono text-white">{liveEval.neg}</strong> chuyến đi bình thường, hệ thống giữ yên tĩnh đúng{" "}
            <strong className="font-mono text-cyan-300">{liveEval.tn} chuyến</strong> ({(liveEval.specificity * 100).toFixed(1)}%).
          </div>

          {/* 4 Core Clear Metrics + 2 Compact Summary Stats */}
          <div className="grid grid-cols-2 gap-2 font-mono tabular-nums">
            {[
              { lbl: "F1-Score", val: `${(liveEval.f1 * 100).toFixed(1)}%`, desc: "Cân bằng bắt đúng & ít nhầm", tone: "text-cyan-300 border-cyan-500/35" },
              { lbl: "Precision", val: `${(liveEval.precision * 100).toFixed(1)}%`, desc: "Còi kêu có đúng thật không?", tone: "text-emerald-300 border-slate-800" },
              { lbl: "Recall", val: `${(liveEval.recall * 100).toFixed(1)}%`, desc: "Bắt được bao nhiêu % tai nạn?", tone: "text-slate-100 border-slate-800" },
              { lbl: "FPR (Báo nhầm)", val: `${(liveEval.fpr * 100).toFixed(1)}%`, desc: `${liveEval.fp}/${liveEval.neg} chuyến an toàn`, tone: liveEval.fpr <= 0.12 ? "text-emerald-300 border-slate-800" : "text-amber-300 border-amber-500/35" },
            ].map((k) => (
              <div key={k.lbl} className={`rounded-xl border bg-[#070c18] px-3 py-2 ${k.tone}`}>
                <div className="flex items-baseline justify-between gap-1">
                  <span className="font-sans text-[11px] font-medium text-slate-300">{k.lbl}</span>
                  <span className="text-base font-bold">{k.val}</span>
                </div>
                <div className="mt-0.5 font-sans text-[10px] text-slate-400 truncate">{k.desc}</div>
              </div>
            ))}
          </div>

          {/* Compact Accuracy + Benchmark Horizon Bar */}
          <div className="rounded-xl border border-slate-800/90 bg-[#070c18] px-3 py-2.5 flex flex-wrap items-center justify-between gap-2 font-mono text-[11px] tabular-nums text-slate-300">
            <span>Accuracy: <strong className="text-white">{(liveEval.accuracy * 100).toFixed(1)}%</strong></span>
            <span>AP Tổng: <strong className="text-cyan-300">{(activeModel.metrics.ap_overall * 100).toFixed(1)}%</strong></span>
            <span>AP@2s: <strong className="text-emerald-300">{(activeModel.metrics.ap_20 * 100).toFixed(1)}%</strong></span>
            <span>mTTA: <strong className="text-amber-300">{activeModel.metrics.mtta.toFixed(2)}s</strong></span>
          </div>
        </section>
      </div>

      {/* =====================================================================
          MULTI-MODEL TRAINING CURVES (LOSS & VAL AP) + RTX 2060 LATENCY
         ===================================================================== */}
      <TrainingCurvesSection curves={trainingCurves} latency={latencyBreakdown} />

      {/* =====================================================================
          ACADEMIC REFERENCE TABLES (For Professor / Thesis Committee)
         ===================================================================== */}
      <section className="rounded-2xl border border-slate-800/90 bg-surface-card p-4 space-y-3">
        <div className="flex flex-wrap items-center justify-between gap-2 border-b border-slate-800/80 pb-2.5">
          <div className="flex items-center gap-2">
            <Table2 className="h-4 w-4 text-cyan-400" aria-hidden="true" />
            <h2 className="text-sm font-bold text-slate-100">Chi tiết học thuật &amp; Bảng so sánh đầy đủ</h2>
          </div>

          <div className="flex flex-wrap gap-1 rounded-xl border border-slate-800 bg-slate-950 p-1 text-xs">
            {[
              { id: "rq1" as const, label: "So sánh mô hình (N=225)" },
              { id: "ablation" as const, label: "Đối chứng 3-Seed" },
              { id: "locks" as const, label: "5 Ngưỡng lọc & Cross-Domain" },
            ].map((t) => (
              <button
                key={t.id}
                type="button"
                onClick={() => setRefTab(t.id)}
                className={`rounded-lg px-3 py-1 text-[11px] font-semibold transition-colors cursor-pointer ${
                  refTab === t.id ? "bg-cyan-400 text-slate-950" : "text-slate-400 hover:text-slate-200"
                }`}
              >
                {t.label}
              </button>
            ))}
          </div>
        </div>

        {refTab === "rq1" && (
          <div className="overflow-x-auto">
            <table className="w-full text-left text-xs">
              <thead className="border-b border-slate-800 text-[11px] uppercase tracking-wider text-slate-400">
                <tr>
                  <th className="py-2 pr-4 font-semibold">Mô hình</th>
                  <th className="py-2 px-2.5 font-semibold">AP Tổng</th>
                  <th className="py-2 px-2.5 font-semibold">mAP 4H</th>
                  <th className="py-2 px-2 font-semibold">AP@0.5s</th>
                  <th className="py-2 px-2 font-semibold">AP@1.0s</th>
                  <th className="py-2 px-2 font-semibold">AP@2.0s</th>
                  <th className="py-2 px-2.5 font-semibold">mTTA</th>
                  <th className="py-2 pl-2.5 font-semibold">FPR@R80</th>
                </tr>
              </thead>
              <tbody className="divide-y divide-slate-800/60 font-mono tabular-nums">
                {rq1.map((r, i) => {
                  const isProposed = r.method.startsWith("Đề xuất Mức 2");
                  return (
                    <tr key={i} className={isProposed ? "bg-cyan-500/[0.05] hover:bg-cyan-500/[0.09]" : "hover:bg-slate-800/35"}>
                      <td className={`py-2 pr-4 font-sans font-medium ${isProposed ? "text-cyan-200" : "text-slate-100"}`}>{r.method}</td>
                      <td className={`py-2 px-2.5 font-semibold ${Math.abs(r.ap_overall - bestRq1Ap) < 1e-4 ? "text-cyan-300" : "text-slate-200"}`}>
                        {(r.ap_overall * 100).toFixed(2)}%
                      </td>
                      <td className="py-2 px-2.5 text-slate-200">{(r.map_horizons * 100).toFixed(2)}%</td>
                      <td className="py-2 px-2 text-slate-300">{(r.ap_05 * 100).toFixed(2)}%</td>
                      <td className="py-2 px-2 text-slate-300">{(r.ap_10 * 100).toFixed(2)}%</td>
                      <td className={`py-2 px-2 ${Math.abs(r.ap_20 - bestRq1Ap20) < 1e-4 ? "font-semibold text-emerald-300" : "text-slate-300"}`}>
                        {(r.ap_20 * 100).toFixed(2)}%
                      </td>
                      <td className="py-2 px-2.5 text-amber-300">{r.mtta.toFixed(2)}s</td>
                      <td className={`py-2 pl-2.5 ${Math.abs(r.fpr_r80 - bestRq1Fpr) < 1e-4 ? "font-semibold text-emerald-300" : "text-slate-300"}`}>
                        {(r.fpr_r80 * 100).toFixed(1)}%
                      </td>
                    </tr>
                  );
                })}
              </tbody>
            </table>
          </div>
        )}

        {refTab === "ablation" && (
          <div className="overflow-x-auto">
            <table className="w-full text-left text-xs">
              <thead className="border-b border-slate-800 text-[11px] uppercase tracking-wider text-slate-400">
                <tr>
                  <th className="py-2 pr-4 font-semibold">Cấu hình Mức 2 (3 Seeds · Mean ± SD)</th>
                  <th className="py-2 px-2.5 font-semibold">AP Tổng</th>
                  <th className="py-2 px-2.5 font-semibold">mAP 4H</th>
                  <th className="py-2 px-2 font-semibold">AP@0.5s</th>
                  <th className="py-2 px-2 font-semibold">AP@2.0s</th>
                  <th className="py-2 px-2.5 font-semibold">mTTA</th>
                  <th className="py-2 px-2.5 font-semibold">FPR@R80</th>
                  <th className="py-2 pl-2.5 font-semibold">FPR (τ₁₀)</th>
                </tr>
              </thead>
              <tbody className="divide-y divide-slate-800/60 font-mono tabular-nums">
                {l2Runs.map((r, i) => (
                  <tr key={i} className="hover:bg-slate-800/35">
                    <td className="py-2 pr-4 font-sans font-medium text-slate-100">{r.method}</td>
                    <td className={`py-2 px-2.5 font-semibold ${i === 2 ? "text-cyan-300" : "text-slate-200"}`}>
                      {(r.ap_overall_mean * 100).toFixed(2)} ± {(r.ap_overall_std * 100).toFixed(2)}%
                    </td>
                    <td className="py-2 px-2.5 text-slate-200">
                      {(r.map_horizons_mean * 100).toFixed(2)} ± {(r.map_horizons_std * 100).toFixed(2)}%
                    </td>
                    <td className="py-2 px-2 text-slate-300">{(r.ap_05_mean * 100).toFixed(2)}%</td>
                    <td className={`py-2 px-2 ${i === 2 ? "font-semibold text-emerald-300" : "text-slate-300"}`}>
                      {(r.ap_20_mean * 100).toFixed(2)}%
                    </td>
                    <td className="py-2 px-2.5 text-amber-300">
                      {r.mtta_mean.toFixed(2)} ± {r.mtta_std.toFixed(2)}s
                    </td>
                    <td className="py-2 px-2.5 text-emerald-300">{(r.fpr_r80_mean * 100).toFixed(1)}%</td>
                    <td className="py-2 pl-2.5 text-slate-300">{(r.fpr10_actual_fpr * 100).toFixed(1)}%</td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        )}

        {refTab === "locks" && (
          <div className="space-y-3">
            <div className="grid grid-cols-1 gap-2 sm:grid-cols-2 lg:grid-cols-5">
              {SAFETY_GATES.map((lk) => (
                <div key={lk.id} className="rounded-xl border border-slate-800 bg-[#070c18] p-2.5">
                  <div className="flex items-center gap-1.5 text-[11px] font-bold text-cyan-300">
                    <Eye className="h-3.5 w-3.5 shrink-0" aria-hidden="true" />
                    {lk.id}
                  </div>
                  <div className="mt-1 text-xs font-semibold text-slate-100">{lk.name}</div>
                  <p className="mt-1 text-[11px] leading-relaxed text-slate-400">{lk.desc}</p>
                </div>
              ))}
            </div>

            {extRows.length > 0 && (
              <div className="overflow-x-auto">
                <table className="w-full text-left text-xs">
                  <thead className="border-b border-slate-800 text-[11px] uppercase tracking-wider text-slate-400">
                    <tr>
                      <th className="py-2 pr-4 font-semibold">Cross-Domain (13 video thực tế)</th>
                      <th className="py-2 px-2 font-semibold">TP/FP/TN/FN</th>
                      <th className="py-2 px-2 font-semibold">AP</th>
                      <th className="py-2 px-2 font-semibold">Precision</th>
                      <th className="py-2 px-2 font-semibold">Recall</th>
                      <th className="py-2 px-2 font-semibold">F1</th>
                      <th className="py-2 pl-2 font-semibold">FPR</th>
                    </tr>
                  </thead>
                  <tbody className="divide-y divide-slate-800/60 font-mono tabular-nums">
                    {extRows.map((r) => (
                      <tr key={r.model_id} className="hover:bg-slate-800/35">
                        <td className="py-2 pr-4 font-sans font-medium text-slate-100">{r.model_label}</td>
                        <td className="py-2 px-2 text-slate-300">{r.TP}/{r.FP}/{r.TN}/{r.FN}</td>
                        <td className="py-2 px-2 text-cyan-300">{(r.AP * 100).toFixed(1)}%</td>
                        <td className="py-2 px-2 text-slate-200">{(r.Precision * 100).toFixed(1)}%</td>
                        <td className="py-2 px-2 text-slate-200">{(r.Recall * 100).toFixed(1)}%</td>
                        <td className="py-2 px-2 font-semibold text-cyan-300">{(r.F1 * 100).toFixed(1)}%</td>
                        <td className={`py-2 pl-2 ${r.FPR === 0 ? "text-emerald-300" : "text-amber-300"}`}>
                          {(r.FPR * 100).toFixed(1)}%
                        </td>
                      </tr>
                    ))}
                  </tbody>
                </table>
              </div>
            )}
          </div>
        )}
      </section>
    </div>
  );
}
