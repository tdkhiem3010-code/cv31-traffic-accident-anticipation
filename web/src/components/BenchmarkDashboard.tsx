"use client";

import React, { useEffect, useMemo, useState } from "react";
import {
  Activity,
  AlertTriangle,
  ArrowRight,
  Award,
  CheckCircle2,
  Clock,
  Cpu,
  Database,
  Eye,
  Gauge,
  Layers,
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

const AUX_LABELS = [
  "Đâm đuôi / TTC",
  "Bám đuôi (THW)",
  "Tạt đầu / Cắt làn",
  "Va chạm V2V",
  "Phanh gấp",
] as const;

const SAFETY_LOCKS = [
  { id: "Khóa 1", name: "3D Che khuất & Làn song song", desc: "Đóng băng vận tốc ảo khi bị che khuất; tách làn bằng bề rộng vật lý + Depth 3D." },
  { id: "Khóa 2", name: "Khóa Động năng", desc: "Đi chậm (< 11–15 km/h) đèn đỏ, bãi đỗ xe, ôm cua chậm không có xe lao nhanh → An toàn." },
  { id: "Khóa 3", name: "Hành lang cong + Auto-Horizon", desc: "Tự bám đường chân trời thực, bẻ cong theo vô-lăng và dừng dưới bánh xe đi trước." },
  { id: "Khóa 4", name: "Chống nhiễu 1 khung hình", desc: "Chặn lóe chói đèn/gạt mưa đột ngột, đòi hỏi 2 khung liên tiếp mới phát báo Đỏ." },
  { id: "Khóa 5", name: "Hướng Pixel Thực & Đồng thuận AI", desc: "Bù xoay cầu cong, bắt buộc trượt pixel vào tâm cho cắt làn, loại xe ngược chiều làn bên và đồng thuận Fusion v2." },
];

function interpolateTta(tauGrid: number[], ttaGrid: number[], tau: number): number {
  if (!tauGrid.length) return 0;
  if (tau <= tauGrid[0]) return ttaGrid[0];
  if (tau >= tauGrid[tauGrid.length - 1]) return ttaGrid[ttaGrid.length - 1];
  for (let i = 0; i < tauGrid.length - 1; i++) {
    if (tau >= tauGrid[i] && tau <= tauGrid[i + 1]) {
      const f = (tau - tauGrid[i]) / Math.max(1e-6, tauGrid[i + 1] - tauGrid[i]);
      return ttaGrid[i] * (1 - f) + ttaGrid[i + 1] * f;
    }
  }
  return ttaGrid[0];
}

export default function BenchmarkDashboard() {
  const eda = benchmarksData.eda;
  const rq1 = benchmarksData.rq1_baselines as BaselineRow[];
  const l2Runs = (benchmarksData.level2_fusion?.runs_3seed ?? []) as Level2RunRow[];
  const extRows = ((benchmarksData.external_test as ExternalTestRow[] | null) ?? []);

  const targets = researchData.targets as number[];
  const models = researchData.models as ModelEvalEntry[];
  const cases = researchData.pipeline_cases as PipelineCase[];

  // Shared synchronized state between Left (Live Data Flow) & Right (Confusion Matrix & Metrics)
  const [selectedModelId, setSelectedModelId] = useState<string>(models[0]?.id ?? "v2_physics_vision");
  const [threshold, setThreshold] = useState<number>(models[0]?.calibrated_thresholds.fpr10 ?? 0.675);
  const [caseIdx, setCaseIdx] = useState<number>(0);
  const [frameIdx, setFrameIdx] = useState<number>(Math.max(0, (cases[0]?.frames.length ?? 1) - 8));
  const [playing, setPlaying] = useState<boolean>(false);
  const [refTab, setRefTab] = useState<"rq1" | "ablation" | "locks">("rq1");

  const activeModel = useMemo(
    () => models.find((m) => m.id === selectedModelId) ?? models[0],
    [models, selectedModelId]
  );
  const activeCase = cases[caseIdx] ?? cases[0];
  const frames = activeCase?.frames ?? [];
  const safeFrameIdx = Math.min(frameIdx, Math.max(0, frames.length - 1));
  const curFrame = frames[safeFrameIdx];

  // Auto-playback at 5 FPS (200ms/step, matching real cached extraction rate)
  useEffect(() => {
    if (!playing || !frames.length) return;
    const id = window.setInterval(() => {
      setFrameIdx((prev) => {
        if (prev >= frames.length - 1) {
          setPlaying(false);
          return prev;
        }
        return prev + 1;
      });
    }, 180);
    return () => window.clearInterval(id);
  }, [playing, frames.length]);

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
      setFrameIdx(0);
      return;
    }
    // Jump cleanly to peak risk frame (for accident) or mid-high activity frame (for normal)
    let peak = 0;
    for (let i = 1; i < targetFrames.length; i++) {
      if (targetFrames[i].p_v2 > targetFrames[peak].p_v2) peak = i;
    }
    setFrameIdx(peak);
  };

  // Live 225-video Confusion Matrix & Classification Metrics at current threshold τ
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

  // First alert time & TTA for the currently selected Left-Panel case at threshold τ
  const caseOutcome = useMemo(() => {
    if (!activeCase || !frames.length) {
      return { firstV2: null as number | null, firstTsm: null as number | null, ttaV2: null as number | null, verdict: "TN" };
    }
    const firstV2Frame = frames.find((f) => f.p_v2 >= threshold) ?? null;
    const firstTsmFrame = frames.find((f) => f.p_tsm >= threshold) ?? null;
    const firstV2 = firstV2Frame ? firstV2Frame.t : null;
    const firstTsm = firstTsmFrame ? firstTsmFrame.t : null;
    const ttaV2 =
      activeCase.target === 1 && activeCase.time_of_event !== null && firstV2 !== null
        ? Math.max(0, activeCase.time_of_event - firstV2)
        : null;
    const predictedPos = firstV2 !== null;
    const verdict =
      activeCase.target === 1
        ? predictedPos
          ? "TP"
          : "FN"
        : predictedPos
        ? "FP"
        : "TN";
    return { firstV2, firstTsm, ttaV2, verdict };
  }, [activeCase, frames, threshold]);

  // Left-Panel synchronized trajectory chart geometry
  const chartW = 720;
  const chartH = 162;
  const pad = { top: 14, right: 16, bottom: 24, left: 40 };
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

  const curStatus =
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
      {/* Executive 4-Card Summary Strip */}
      <section className="grid grid-cols-1 gap-3 sm:grid-cols-2 xl:grid-cols-4">
        <div className="rounded-2xl border border-cyan-500/35 bg-surface-card p-3.5">
          <div className="flex items-center justify-between text-xs text-slate-400">
            <span>AP Tổng (3-Seed Mean · Nexar)</span>
            <Award className="h-4 w-4 text-cyan-400" aria-hidden="true" />
          </div>
          <div className="mt-1.5 font-mono text-2xl font-bold tracking-tight text-cyan-300 tabular-nums">
            {((v2BaselineRef.metrics.ap_3seed_mean ?? v2BaselineRef.metrics.ap_overall) * 100).toFixed(2)}%
          </div>
          <p className="mt-1 text-[11px] text-slate-400">
            Triển khai <strong className="font-mono text-slate-200">{(v2BaselineRef.metrics.ap_overall * 100).toFixed(2)}%</strong> · ROC-AUC{" "}
            <strong className="font-mono text-emerald-300">{(v2BaselineRef.metrics.roc_auc * 100).toFixed(2)}%</strong>
          </p>
        </div>

        <div className="rounded-2xl border border-slate-800/90 bg-surface-card p-3.5">
          <div className="flex items-center justify-between text-xs text-slate-400">
            <span>Dự báo sớm AP@2.0s</span>
            <Clock className="h-4 w-4 text-amber-400" aria-hidden="true" />
          </div>
          <div className="mt-1.5 font-mono text-2xl font-bold tracking-tight text-amber-300 tabular-nums">
            {((v2BaselineRef.metrics.ap20_3seed_mean ?? v2BaselineRef.metrics.ap_20) * 100).toFixed(2)}%
          </div>
          <p className="mt-1 text-[11px] text-slate-400">
            mTTA <strong className="font-mono text-cyan-300">{v2BaselineRef.metrics.mtta.toFixed(2)}s</strong> · TTA@R80{" "}
            <strong className="font-mono text-slate-200">{v2BaselineRef.metrics.tta_r80.toFixed(2)}s</strong>
          </p>
        </div>

        <div className="rounded-2xl border border-slate-800/90 bg-surface-card p-3.5">
          <div className="flex items-center justify-between text-xs text-slate-400">
            <span>Tốc độ thực tế (RTX 2060)</span>
            <Radar className="h-4 w-4 text-emerald-400" aria-hidden="true" />
          </div>
          <div className="mt-1.5 font-mono text-2xl font-bold tracking-tight text-emerald-300 tabular-nums">
            {v2BaselineRef.latency_ms.toFixed(1)} ms
          </div>
          <p className="mt-1 text-[11px] text-slate-400">
            <strong className="font-mono text-emerald-300">{v2BaselineRef.fps.toFixed(1)} FPS</strong> · YOLO11s-960 + 3D Depth + AI v2
          </p>
        </div>

        <div className="rounded-2xl border border-slate-800/90 bg-surface-card p-3.5">
          <div className="flex items-center justify-between text-xs text-slate-400">
            <span>Chống rò rỉ dữ liệu</span>
            <ShieldCheck className="h-4 w-4 text-cyan-400" aria-hidden="true" />
          </div>
          <div className="mt-1.5 font-mono text-2xl font-bold tracking-tight text-slate-50 tabular-nums">
            {eda.max_clip_end_minus_event_sec.toFixed(2)}s
          </div>
          <p className="mt-1 text-[11px] text-slate-400">
            Nexar {eda.total_videos.toLocaleString()} video (1050/225/225) · Length AUC{" "}
            <strong className="font-mono text-slate-200">{eda.splits.test.length_auc.toFixed(3)}</strong>
          </p>
        </div>
      </section>

      {/* =====================================================================
          MAIN 2-PANEL SPLIT RESEARCH DASHBOARD
          LEFT (7 cols): Live Real Data Flow (Raw -> Features -> Fusion -> Result)
          RIGHT (5 cols): Confusion Matrix, F1-Score, Precision, Recall & Benchmarks
         ===================================================================== */}
      <div className="grid grid-cols-1 gap-4 xl:grid-cols-12 items-start">
        {/* ================= LEFT PANEL: LIVE REAL DATA FLOW ================= */}
        <section className="xl:col-span-7 rounded-2xl border border-slate-800/90 bg-surface-card p-4 space-y-3.5">
          {/* Header + Playback Controls */}
          <div className="flex flex-wrap items-center justify-between gap-2 border-b border-slate-800/80 pb-3">
            <div>
              <h2 className="flex items-center gap-2 text-sm font-bold text-slate-100">
                <Activity className="h-4 w-4 text-cyan-400" aria-hidden="true" />
                Khung 1 · Luồng dữ liệu thực tế: Dữ liệu thô → Kết quả
              </h2>
              <p className="mt-0.5 text-[11px] text-slate-400">
                Tái hiện từng khung hình (5 FPS) trên tập Test Nexar đóng băng — không cần GPU, đồng bộ trực tiếp với ngưỡng τ bên phải.
              </p>
            </div>

            <div className="flex items-center gap-1.5">
              <button
                type="button"
                onClick={() => {
                  setPlaying(false);
                  setFrameIdx((i) => Math.max(0, i - 1));
                }}
                aria-label="Lùi 1 khung hình"
                className="inline-flex h-8 w-8 items-center justify-center rounded-lg border border-slate-800 bg-slate-900 text-slate-300 hover:bg-slate-800 cursor-pointer"
              >
                <SkipBack className="h-3.5 w-3.5" aria-hidden="true" />
              </button>
              <button
                type="button"
                onClick={() => {
                  if (!playing && safeFrameIdx >= frames.length - 1) setFrameIdx(0);
                  setPlaying((p) => !p);
                }}
                className="inline-flex h-8 items-center gap-1.5 rounded-lg bg-cyan-400 px-3 text-xs font-bold text-slate-950 hover:bg-cyan-300 transition-colors cursor-pointer"
              >
                {playing ? (
                  <>
                    <Pause className="h-3.5 w-3.5" aria-hidden="true" /> Dừng
                  </>
                ) : (
                  <>
                    <Play className="h-3.5 w-3.5" aria-hidden="true" /> Chạy thực tế
                  </>
                )}
              </button>
              <button
                type="button"
                onClick={() => {
                  setPlaying(false);
                  setFrameIdx((i) => Math.min(frames.length - 1, i + 1));
                }}
                aria-label="Tiến 1 khung hình"
                className="inline-flex h-8 w-8 items-center justify-center rounded-lg border border-slate-800 bg-slate-900 text-slate-300 hover:bg-slate-800 cursor-pointer"
              >
                <SkipForward className="h-3.5 w-3.5" aria-hidden="true" />
              </button>
            </div>
          </div>

          {/* 6 Real Nexar Test Case Selector Chips */}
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
                      ? "border-cyan-400/80 bg-cyan-500/10 text-slate-50"
                      : "border-slate-800/90 bg-slate-950/60 text-slate-400 hover:border-slate-700 hover:text-slate-200"
                  }`}
                >
                  <div className="flex items-center justify-between gap-1 text-[10px] font-mono">
                    <span className={`font-semibold ${isPos ? "text-rose-400" : "text-emerald-400"}`}>
                      {c.tag}
                    </span>
                    <span className="text-slate-500">#{c.video_id}</span>
                  </div>
                  <div className="mt-0.5 truncate text-[11px] font-semibold text-slate-100">
                    {c.title}
                  </div>
                </button>
              );
            })}
          </div>

          {/* Interactive Timeline Scrub Bar */}
          {activeCase && curFrame && (
            <div className="rounded-xl border border-slate-800/80 bg-slate-950/70 px-3 py-2.5 space-y-1.5">
              <div className="flex flex-wrap items-center justify-between gap-2 text-[11px]">
                <span className="text-slate-300">{activeCase.description}</span>
                <span className="font-mono tabular-nums text-cyan-300">
                  Khung {safeFrameIdx + 1}/{frames.length} · t = {curFrame.t.toFixed(2)}s
                  {activeCase.time_of_event !== null && (
                    <span className="ml-2 text-rose-300">
                      (còn {Math.max(0, activeCase.time_of_event - curFrame.t).toFixed(2)}s tới va chạm)
                    </span>
                  )}
                </span>
              </div>
              <input
                type="range"
                aria-label="Tua khung hình dữ liệu thực tế"
                min={0}
                max={Math.max(0, frames.length - 1)}
                value={safeFrameIdx}
                onChange={(e) => {
                  setPlaying(false);
                  setFrameIdx(parseInt(e.target.value, 10));
                }}
                className="w-full accent-cyan-400 cursor-pointer"
              />
            </div>
          )}

          {/* 4-Stage Visual Data Pipeline (Live at current frame t) */}
          {curFrame && (
            <div className="grid grid-cols-1 gap-2.5 md:grid-cols-2">
              {/* Stage 1: Raw Input */}
              <div className="rounded-xl border border-slate-800 bg-[#070c18] p-3 space-y-2">
                <div className="flex items-center justify-between">
                  <span className="inline-flex items-center gap-1.5 text-[11px] font-bold uppercase tracking-wider text-slate-300">
                    <Database className="h-3.5 w-3.5 text-cyan-400" aria-hidden="true" />
                    Bước 1 · Dữ liệu thô
                  </span>
                  <span className="rounded bg-slate-900 px-1.5 py-0.5 font-mono text-[10px] text-slate-400">
                    1280×720 · 5 FPS
                  </span>
                </div>
                <div className="grid grid-cols-2 gap-1.5 font-mono text-[11px] tabular-nums">
                  <div className="rounded-lg bg-slate-900/80 px-2 py-1.5">
                    <div className="text-[10px] font-sans text-slate-400">Tốc độ xe mình</div>
                    <div className="font-bold text-cyan-300">{curFrame.ego_kmh.toFixed(0)} km/h</div>
                  </div>
                  <div className="rounded-lg bg-slate-900/80 px-2 py-1.5">
                    <div className="text-[10px] font-sans text-slate-400">Xe phát hiện / Làn</div>
                    <div className="font-bold text-slate-100">
                      {curFrame.n_veh} xe <span className="text-slate-400">({curFrame.n_ego} làn)</span>
                    </div>
                  </div>
                  <div className="rounded-lg bg-slate-900/80 px-2 py-1.5">
                    <div className="text-[10px] font-sans text-slate-400">Ánh sáng / Ban đêm</div>
                    <div className="font-semibold text-slate-200">
                      {activeCase.night_score >= 0.45 ? "Ban đêm" : "Ban ngày"} ({Math.round(activeCase.brightness * 100)}%)
                    </div>
                  </div>
                  <div className="rounded-lg bg-slate-900/80 px-2 py-1.5">
                    <div className="text-[10px] font-sans text-slate-400">Chống rò rỉ</div>
                    <div className="font-semibold text-emerald-300">
                      {activeCase.time_of_event !== null ? `Cắt ≤ ${(activeCase.time_of_event - 0.05).toFixed(1)}s` : "Video an toàn"}
                    </div>
                  </div>
                </div>
              </div>

              {/* Stage 2: Parallel Dual-Stream Feature Extraction */}
              <div className="rounded-xl border border-slate-800 bg-[#070c18] p-3 space-y-2">
                <div className="flex items-center justify-between">
                  <span className="inline-flex items-center gap-1.5 text-[11px] font-bold uppercase tracking-wider text-slate-300">
                    <Layers className="h-3.5 w-3.5 text-amber-400" aria-hidden="true" />
                    Bước 2 · Trích xuất 40-D + 512-D
                  </span>
                  <span className="rounded bg-slate-900 px-1.5 py-0.5 font-mono text-[10px] text-amber-300">
                    Dual-Stream
                  </span>
                </div>
                <div className="grid grid-cols-3 gap-1.5 font-mono text-[11px] tabular-nums">
                  <div className="rounded-lg bg-slate-900/80 px-2 py-1.5">
                    <div className="text-[10px] font-sans text-slate-400">Gần nhất</div>
                    <div className="font-bold text-slate-100">
                      {curFrame.min_dist_m !== null ? `${curFrame.min_dist_m.toFixed(1)}m` : "--"}
                    </div>
                  </div>
                  <div className="rounded-lg bg-slate-900/80 px-2 py-1.5">
                    <div className="text-[10px] font-sans text-slate-400">TTC min</div>
                    <div className={`font-bold ${curFrame.min_ttc_s !== null && curFrame.min_ttc_s <= 2.2 ? "text-rose-400" : "text-slate-100"}`}>
                      {curFrame.min_ttc_s !== null ? `${curFrame.min_ttc_s.toFixed(1)}s` : "--"}
                    </div>
                  </div>
                  <div className="rounded-lg bg-slate-900/80 px-2 py-1.5">
                    <div className="text-[10px] font-sans text-slate-400">Thu hẹp</div>
                    <div className="font-bold text-slate-100">{curFrame.closing_kmh.toFixed(0)} km/h</div>
                  </div>
                </div>
                <div className="space-y-1 text-[10px] font-mono tabular-nums">
                  {[
                    { lbl: "Vật lý Ego (40-D)", val: curFrame.raw_ego, col: "bg-rose-400" },
                    { lbl: "Hội tụ V2V / Tạt đầu", val: Math.max(curFrame.v2v, curFrame.cutin), col: "bg-amber-400" },
                    { lbl: "Thị giác TSM (512-D)", val: curFrame.raw_tsm, col: "bg-cyan-400" },
                  ].map((b) => (
                    <div key={b.lbl} className="flex items-center gap-2">
                      <span className="w-32 truncate font-sans text-slate-400">{b.lbl}</span>
                      <div className="h-1.5 flex-1 overflow-hidden rounded-full bg-slate-900">
                        <div className={`h-full rounded-full ${b.col} transition-all duration-150`} style={{ width: `${Math.round(b.val * 100)}%` }} />
                      </div>
                      <span className="w-8 text-right text-slate-300">{Math.round(b.val * 100)}%</span>
                    </div>
                  ))}
                </div>
              </div>

              {/* Stage 3: Causal Physics-Vision Fusion Network */}
              <div className="rounded-xl border border-slate-800 bg-[#070c18] p-3 space-y-2">
                <div className="flex items-center justify-between">
                  <span className="inline-flex items-center gap-1.5 text-[11px] font-bold uppercase tracking-wider text-slate-300">
                    <Cpu className="h-3.5 w-3.5 text-cyan-400" aria-hidden="true" />
                    Bước 3 · Hợp nhất Nhân quả (v2)
                  </span>
                  <span className="rounded bg-slate-900 px-1.5 py-0.5 font-mono text-[10px] text-cyan-300">
                    AdaLEA · T=3.03
                  </span>
                </div>
                <div className="space-y-1.5 text-[10px] font-mono tabular-nums">
                  {AUX_LABELS.map((lbl, idx) => {
                    const val = curFrame.aux[idx] ?? 0;
                    return (
                      <div key={lbl} className="flex items-center gap-2">
                        <span className="w-28 truncate font-sans text-slate-400">{lbl}</span>
                        <div className="h-1.5 flex-1 overflow-hidden rounded-full bg-slate-900">
                          <div
                            className={`h-full rounded-full transition-all duration-150 ${
                              val >= 0.65 ? "bg-rose-400" : val >= 0.4 ? "bg-amber-400" : "bg-cyan-400/80"
                            }`}
                            style={{ width: `${Math.round(val * 100)}%` }}
                          />
                        </div>
                        <span className="w-8 text-right text-slate-200">{Math.round(val * 100)}%</span>
                      </div>
                    );
                  })}
                </div>
              </div>

              {/* Stage 4: Final Calibrated Decision + Verdict */}
              <div
                className={`rounded-xl border p-3 flex flex-col justify-between gap-2 transition-colors ${
                  curStatus === "danger"
                    ? "border-rose-500/60 bg-rose-950/20"
                    : curStatus === "caution"
                    ? "border-amber-500/50 bg-amber-950/15"
                    : "border-emerald-500/35 bg-emerald-950/10"
                }`}
              >
                <div className="flex items-center justify-between">
                  <span className="inline-flex items-center gap-1.5 text-[11px] font-bold uppercase tracking-wider text-slate-200">
                    <Gauge className="h-3.5 w-3.5 text-cyan-400" aria-hidden="true" />
                    Bước 4 · Kết quả &amp; Ngưỡng τ
                  </span>
                  <span
                    className={`rounded-md px-2 py-0.5 font-mono text-[10px] font-bold ${
                      caseOutcome.verdict === "TP" || caseOutcome.verdict === "TN"
                        ? "bg-emerald-500/20 text-emerald-300 border border-emerald-500/40"
                        : "bg-rose-500/20 text-rose-300 border border-rose-500/40"
                    }`}
                  >
                    Cả video: {caseOutcome.verdict}
                  </span>
                </div>

                <div className="flex items-baseline justify-between gap-2">
                  <div>
                    <div className="text-[10px] text-slate-400">Xác suất rủi ro P(t)</div>
                    <div
                      className={`font-mono text-2xl font-bold tabular-nums ${
                        curStatus === "danger"
                          ? "text-rose-400"
                          : curStatus === "caution"
                          ? "text-amber-300"
                          : "text-emerald-300"
                      }`}
                    >
                      {(curFrame.p_v2 * 100).toFixed(1)}%
                    </div>
                  </div>
                  <ArrowRight className="h-4 w-4 text-slate-600 shrink-0" aria-hidden="true" />
                  <div className="text-right">
                    <div className="text-[10px] text-slate-400">So với ngưỡng τ = {(threshold * 100).toFixed(0)}%</div>
                    <span
                      className={`mt-0.5 inline-flex items-center gap-1 rounded-lg px-2.5 py-1 text-xs font-bold ${
                        curStatus === "danger"
                          ? "bg-rose-600 text-white"
                          : curStatus === "caution"
                          ? "bg-amber-400 text-slate-950"
                          : "bg-emerald-500/20 text-emerald-300 border border-emerald-500/40"
                      }`}
                    >
                      {curStatus === "danger" ? (
                        <>
                          <ShieldAlert className="h-3.5 w-3.5" aria-hidden="true" /> NGUY HIỂM
                        </>
                      ) : curStatus === "caution" ? (
                        <>
                          <AlertTriangle className="h-3.5 w-3.5" aria-hidden="true" /> CHÚ Ý SỚM
                        </>
                      ) : (
                        <>
                          <CheckCircle2 className="h-3.5 w-3.5" aria-hidden="true" /> AN TOÀN
                        </>
                      )}
                    </span>
                  </div>
                </div>

                <div className="flex flex-wrap items-center justify-between gap-1 border-t border-slate-800/70 pt-2 font-mono text-[11px] tabular-nums text-slate-300">
                  {activeCase.target === 1 ? (
                    <>
                      <span>
                        Báo sớm (TTA):{" "}
                        <strong className={caseOutcome.ttaV2 !== null ? "text-cyan-300" : "text-rose-400"}>
                          {caseOutcome.ttaV2 !== null ? `+${caseOutcome.ttaV2.toFixed(2)}s` : "Bỏ sót (FN)"}
                        </strong>
                      </span>
                      <span className="text-slate-400">TSM đỉnh {(activeCase.max_p_tsm * 100).toFixed(0)}%</span>
                    </>
                  ) : (
                    <>
                      <span>
                        Mức 2:{" "}
                        <strong className={caseOutcome.firstV2 === null ? "text-emerald-300" : "text-amber-300"}>
                          {caseOutcome.firstV2 === null ? "Không báo giả" : "Báo giả (FP)"}
                        </strong>
                      </span>
                      <span className="text-slate-400">
                        TSM:{" "}
                        <strong className={caseOutcome.firstTsm !== null ? "text-rose-400" : "text-emerald-300"}>
                          {caseOutcome.firstTsm !== null ? "Báo giả!" : "An toàn"}
                        </strong>
                      </span>
                    </>
                  )}
                </div>
              </div>
            </div>
          )}

          {/* Synchronized Interactive Trajectory Chart (Click to scrub!) */}
          <div className="rounded-xl border border-slate-800 bg-[#060a14] p-3">
            <div className="mb-1.5 flex flex-wrap items-center justify-between gap-2 text-[11px] text-slate-400">
              <div className="flex flex-wrap items-center gap-3.5">
                <span className="flex items-center gap-1.5 text-cyan-300 font-medium">
                  <span className="h-2 w-2 rounded-full bg-cyan-400" aria-hidden="true" /> Mức 2 Fusion v2
                </span>
                <span className="flex items-center gap-1.5 text-slate-400">
                  <span className="h-2 w-2 rounded-full bg-slate-500" aria-hidden="true" /> Baseline TSM
                </span>
                <span className="flex items-center gap-1.5 text-amber-300 font-mono">
                  <span className="inline-block w-3 border-t border-dashed border-amber-400" aria-hidden="true" /> τ = {(threshold * 100).toFixed(0)}%
                </span>
                {activeCase?.time_of_event !== null && (
                  <span className="flex items-center gap-1 text-rose-400 font-mono">
                    <span className="inline-block h-2.5 w-0.5 bg-rose-500" aria-hidden="true" /> Va chạm {activeCase.time_of_event.toFixed(1)}s
                  </span>
                )}
              </div>
              <span className="text-[10px] text-slate-500">Bấm lên đồ thị để nhảy tới khung bất kỳ</span>
            </div>

            <svg
              viewBox={`0 0 ${chartW} ${chartH}`}
              className="w-full h-auto cursor-pointer select-none"
              role="img"
              aria-label="Đồ thị diễn biến rủi ro theo thời gian từ dữ liệu thô"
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
                setFrameIdx(best);
              }}
            >
              <defs>
                <linearGradient id="dashV2Area" x1="0" y1="0" x2="0" y2="1">
                  <stop offset="0%" stopColor="#22d3ee" stopOpacity="0.25" />
                  <stop offset="100%" stopColor="#22d3ee" stopOpacity="0.0" />
                </linearGradient>
              </defs>

              {[0, 0.25, 0.5, 0.75, 1].map((v) => (
                <g key={v}>
                  <line x1={pad.left} y1={yOf(v)} x2={pad.left + plotW} y2={yOf(v)} stroke="#1e293b" />
                  <text x={pad.left - 7} y={yOf(v) + 3.5} textAnchor="end" fontSize={9.5} fill="#94a3b8" className="font-mono">
                    {Math.round(v * 100)}%
                  </text>
                </g>
              ))}

              {activeCase?.time_of_alert !== null && (
                <line
                  x1={xOf(activeCase.time_of_alert)}
                  y1={pad.top}
                  x2={xOf(activeCase.time_of_alert)}
                  y2={pad.top + plotH}
                  stroke="#eab308"
                  strokeWidth={1.1}
                  strokeDasharray="3 3"
                  opacity={0.7}
                />
              )}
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

              {/* Live Moving Playhead */}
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
                  <text key={frac} x={xOf(t)} y={pad.top + plotH + 16} textAnchor="middle" fontSize={9.5} fill="#94a3b8" className="font-mono">
                    {t.toFixed(1)}s
                  </text>
                );
              })}
            </svg>
          </div>
        </section>

        {/* ================= RIGHT PANEL: CONFUSION MATRIX & METRICS ================= */}
        <section className="xl:col-span-5 rounded-2xl border border-slate-800/90 bg-surface-card p-4 space-y-3.5">
          {/* Header + Model Selector */}
          <div className="space-y-2.5 border-b border-slate-800/80 pb-3">
            <div className="flex items-center justify-between gap-2">
              <h2 className="flex items-center gap-2 text-sm font-bold text-slate-100">
                <SlidersHorizontal className="h-4 w-4 text-cyan-400" aria-hidden="true" />
                Khung 2 · Ma trận nhầm lẫn &amp; Thông số (N = {activeModel.n_videos})
              </h2>
              <span className="rounded-md border border-slate-800 bg-slate-950 px-2 py-0.5 font-mono text-[10px] text-cyan-300">
                Nexar Test
              </span>
            </div>

            <div className="grid grid-cols-2 gap-1.5 sm:grid-cols-4 xl:grid-cols-2">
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

          {/* Interactive Threshold Presets + Live Slider (synced with Left Panel) */}
          <div className="rounded-xl border border-slate-800/90 bg-[#070c18] p-3 space-y-2">
            <div className="flex flex-wrap items-center justify-between gap-2 text-xs">
              <span className="font-medium text-slate-300">Điểm làm việc &amp; Ngưỡng quyết định τ</span>
              <span className="font-mono font-bold text-amber-300 tabular-nums">
                τ = {(threshold * 100).toFixed(1)}%
              </span>
            </div>

            <div className="grid grid-cols-3 gap-1.5">
              {[
                { key: "best_f1" as const, label: "Best-F1", val: activeModel.calibrated_thresholds.best_f1 },
                { key: "fpr10" as const, label: "FPR ≤ 10%", val: activeModel.calibrated_thresholds.fpr10 },
                { key: "fpr5" as const, label: "FPR ≤ 5%", val: activeModel.calibrated_thresholds.fpr5 },
              ].map((op) => {
                const isSel = Math.abs(threshold - op.val) < 0.008;
                return (
                  <button
                    key={op.key}
                    type="button"
                    onClick={() => setThreshold(op.val)}
                    className={`rounded-lg border px-2 py-1.5 text-center font-mono text-[11px] transition-colors cursor-pointer ${
                      isSel
                        ? "border-amber-400/80 bg-amber-500/15 text-amber-200 font-bold"
                        : "border-slate-800 bg-slate-900/70 text-slate-300 hover:bg-slate-800"
                    }`}
                  >
                    <div className="font-sans text-[10px]">{op.label}</div>
                    <div>{(op.val * 100).toFixed(1)}%</div>
                  </button>
                );
              })}
            </div>

            <input
              type="range"
              aria-label="Kéo ngưỡng quyết định để cập nhật ma trận nhầm lẫn"
              min={0.1}
              max={0.95}
              step={0.005}
              value={threshold}
              onChange={(e) => setThreshold(parseFloat(e.target.value))}
              className="w-full accent-amber-400 cursor-pointer"
            />
          </div>

          {/* 2x2 Interactive Confusion Matrix (Accessible numbers + labels + rates) */}
          <div className="space-y-1.5">
            <div className="flex items-center justify-between text-[11px]">
              <span className="font-bold uppercase tracking-wider text-slate-300">
                Ma trận nhầm lẫn (Confusion Matrix)
              </span>
              <span className="font-mono text-slate-400 tabular-nums">
                {liveEval.pos} Tai nạn · {liveEval.neg} Bình thường
              </span>
            </div>

            <div className="grid grid-cols-[92px_1fr_1fr] gap-1.5 text-xs">
              <div />
              <div className="text-center font-mono text-[10px] font-semibold uppercase text-slate-400">
                Dự báo: Cảnh báo
              </div>
              <div className="text-center font-mono text-[10px] font-semibold uppercase text-slate-400">
                Dự báo: An toàn
              </div>

              {/* Row 1: Actual Positive */}
              <div className="flex flex-col justify-center pr-1 text-right">
                <span className="text-[11px] font-semibold text-rose-300">Thực tế: Tai nạn</span>
                <span className="font-mono text-[10px] text-slate-500">N = {liveEval.pos}</span>
              </div>
              <div className="rounded-xl border border-emerald-500/45 bg-emerald-500/15 p-2.5 text-center">
                <div className="font-mono text-[10px] font-bold text-emerald-300">TP · Bắt đúng</div>
                <div className="mt-0.5 font-mono text-xl font-bold text-emerald-200 tabular-nums">{liveEval.tp}</div>
                <div className="font-mono text-[10px] text-emerald-300/90 tabular-nums">
                  {(liveEval.recall * 100).toFixed(1)}% Recall
                </div>
              </div>
              <div className="rounded-xl border border-rose-500/40 bg-rose-500/12 p-2.5 text-center">
                <div className="font-mono text-[10px] font-bold text-rose-300">FN · Bỏ sót</div>
                <div className="mt-0.5 font-mono text-xl font-bold text-rose-200 tabular-nums">{liveEval.fn}</div>
                <div className="font-mono text-[10px] text-rose-300/90 tabular-nums">
                  {((1 - liveEval.recall) * 100).toFixed(1)}% Miss
                </div>
              </div>

              {/* Row 2: Actual Negative */}
              <div className="flex flex-col justify-center pr-1 text-right">
                <span className="text-[11px] font-semibold text-emerald-300">Thực tế: An toàn</span>
                <span className="font-mono text-[10px] text-slate-500">N = {liveEval.neg}</span>
              </div>
              <div className="rounded-xl border border-amber-500/40 bg-amber-500/12 p-2.5 text-center">
                <div className="font-mono text-[10px] font-bold text-amber-300">FP · Báo giả</div>
                <div className="mt-0.5 font-mono text-xl font-bold text-amber-200 tabular-nums">{liveEval.fp}</div>
                <div className="font-mono text-[10px] text-amber-300/90 tabular-nums">
                  {(liveEval.fpr * 100).toFixed(1)}% FPR
                </div>
              </div>
              <div className="rounded-xl border border-cyan-500/35 bg-cyan-500/10 p-2.5 text-center">
                <div className="font-mono text-[10px] font-bold text-cyan-300">TN · Đúng an toàn</div>
                <div className="mt-0.5 font-mono text-xl font-bold text-cyan-200 tabular-nums">{liveEval.tn}</div>
                <div className="font-mono text-[10px] text-cyan-300/90 tabular-nums">
                  {(liveEval.specificity * 100).toFixed(1)}% Spec
                </div>
              </div>
            </div>
          </div>

          {/* 6 Live Classification Metrics (F1, Precision, Recall, Accuracy, FPR, TTA@τ) */}
          <div className="grid grid-cols-3 gap-2 font-mono tabular-nums">
            {[
              { lbl: "F1-Score", val: `${(liveEval.f1 * 100).toFixed(1)}%`, sub: "Cân bằng P & R", tone: "text-cyan-300 border-cyan-500/35" },
              { lbl: "Precision", val: `${(liveEval.precision * 100).toFixed(1)}%`, sub: "Độ tin cậy còi", tone: "text-emerald-300 border-slate-800" },
              { lbl: "Recall", val: `${(liveEval.recall * 100).toFixed(1)}%`, sub: "Độ phủ tai nạn", tone: "text-slate-100 border-slate-800" },
              { lbl: "Accuracy", val: `${(liveEval.accuracy * 100).toFixed(1)}%`, sub: `${liveEval.tp + liveEval.tn}/${liveEval.total} đúng`, tone: "text-slate-100 border-slate-800" },
              { lbl: "FPR (Báo giả)", val: `${(liveEval.fpr * 100).toFixed(1)}%`, sub: `${liveEval.fp}/${liveEval.neg} an toàn`, tone: liveEval.fpr <= 0.12 ? "text-emerald-300 border-slate-800" : "text-amber-300 border-amber-500/30" },
              { lbl: "TTA @ τ", val: `${liveEval.ttaAtTau.toFixed(2)}s`, sub: "Báo sớm TB", tone: "text-amber-300 border-slate-800" },
            ].map((k) => (
              <div key={k.lbl} className={`rounded-xl border bg-[#070c18] px-2.5 py-2 ${k.tone}`}>
                <div className="font-sans text-[10px] text-slate-400">{k.lbl}</div>
                <div className="mt-0.5 text-base font-bold">{k.val}</div>
                <div className="font-sans text-[10px] text-slate-500 truncate">{k.sub}</div>
              </div>
            ))}
          </div>

          {/* Horizon Decay Bar Chart (AP@0.5s -> 1.0s -> 1.5s -> 2.0s) */}
          <div className="rounded-xl border border-slate-800/90 bg-[#070c18] p-3 space-y-2">
            <div className="flex items-center justify-between text-[11px]">
              <span className="font-semibold text-slate-200">
                Độ bền dự báo theo chân trời (AP@0.5s → 2.0s)
              </span>
              <span className="font-mono text-[10px] text-slate-400">
                mAP 4H: <strong className="text-cyan-300">{(activeModel.metrics.map_horizons * 100).toFixed(1)}%</strong>
              </span>
            </div>

            <div className="space-y-1.5 font-mono text-[11px] tabular-nums">
              {[
                { h: "AP@0.5s", val: activeModel.metrics.ap_05, ref: v2BaselineRef.metrics.ap_05 },
                { h: "AP@1.0s", val: activeModel.metrics.ap_10, ref: v2BaselineRef.metrics.ap_10 },
                { h: "AP@1.5s", val: activeModel.metrics.ap_15, ref: v2BaselineRef.metrics.ap_15 },
                { h: "AP@2.0s", val: activeModel.metrics.ap_20, ref: v2BaselineRef.metrics.ap_20 },
              ].map((row) => (
                <div key={row.h} className="flex items-center gap-2">
                  <span className="w-14 text-slate-400">{row.h}</span>
                  <div className="relative h-2.5 flex-1 overflow-hidden rounded-full bg-slate-900">
                    <div
                      className="h-full rounded-full bg-gradient-to-r from-cyan-500 to-cyan-300 transition-all duration-200"
                      style={{ width: `${Math.round(row.val * 100)}%` }}
                    />
                    {activeModel.id !== v2BaselineRef.id && (
                      <span
                        title={`Mức 2 Fusion: ${(row.ref * 100).toFixed(1)}%`}
                        className="absolute top-0 bottom-0 w-0.5 bg-amber-300"
                        style={{ left: `${Math.round(row.ref * 100)}%` }}
                      />
                    )}
                  </div>
                  <span className="w-12 text-right font-semibold text-slate-100">{(row.val * 100).toFixed(1)}%</span>
                </div>
              ))}
            </div>

            <div className="flex flex-wrap items-center justify-between gap-2 border-t border-slate-800/70 pt-2 font-mono text-[10px] text-slate-400 tabular-nums">
              <span>AP Tổng: <strong className="text-cyan-300">{(activeModel.metrics.ap_overall * 100).toFixed(2)}%</strong></span>
              <span>ROC-AUC: <strong className="text-slate-200">{(activeModel.metrics.roc_auc * 100).toFixed(2)}%</strong></span>
              <span>mTTA: <strong className="text-amber-300">{activeModel.metrics.mtta.toFixed(2)}s</strong></span>
              <span>FPR@R80: <strong className="text-emerald-300">{(activeModel.metrics.fpr_r80 * 100).toFixed(1)}%</strong></span>
            </div>
          </div>
        </section>
      </div>

      {/* =====================================================================
          COMPACT TABBED ACADEMIC REFERENCE SECTION (Full Benchmarks & 5 Locks)
         ===================================================================== */}
      <section className="rounded-2xl border border-slate-800/90 bg-surface-card p-4 space-y-3">
        <div className="flex flex-wrap items-center justify-between gap-2 border-b border-slate-800/80 pb-2.5">
          <div className="flex items-center gap-2">
            <Table2 className="h-4 w-4 text-cyan-400" aria-hidden="true" />
            <h2 className="text-sm font-bold text-slate-100">Bảng số liệu học thuật chi tiết</h2>
          </div>

          <div className="flex flex-wrap gap-1 rounded-xl border border-slate-800 bg-slate-950 p-1 text-xs">
            {[
              { id: "rq1" as const, label: "RQ1 & Mức 2 (N=225)" },
              { id: "ablation" as const, label: "Đối chứng 3-Seed" },
              { id: "locks" as const, label: "Cross-Domain & 5 Khóa" },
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
              {SAFETY_LOCKS.map((lk) => (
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
