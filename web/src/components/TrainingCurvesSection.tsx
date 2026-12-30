"use client";

import React, { useMemo, useState } from "react";
import { CheckCircle2, Cpu, Gauge, Info, TrendingUp } from "lucide-react";

export interface TrainingEpochPoint {
  epoch: number;
  train_loss: number;
  train_loss_sd?: number;
  val_loss?: number;
  val_loss_sd?: number;
  val_ap: number;
  val_ap_sd?: number;
  val_map4h: number;
  val_mtta: number;
}

export interface TrainingCurveEntry {
  id: string;
  label: string;
  short_name: string;
  color: string;
  subtitle: string;
  epochs_total: number;
  source: string;
  best_epoch_per_seed: Record<string, number>;
  best_epoch_mean_curve: number;
  mean_curve: TrainingEpochPoint[];
}

export interface LatencyModuleEntry {
  name: string;
  ms: number;
  note: string;
}

export interface LatencyBreakdown {
  gpu: string;
  input_resolution: string;
  n_timed_frames: number;
  total_ms: number;
  fps: number;
  modules: LatencyModuleEntry[];
  videomae_baseline_ms: number;
  speedup_vs_videomae: number;
}

interface Props {
  curves: TrainingCurveEntry[];
  latency?: LatencyBreakdown;
}

const COMPARE_DASH = ["", "6 3", "2 3", "8 3 2 3", "4 2", "1 3", "10 3", "3 2"];

export default function TrainingCurvesSection({ curves, latency }: Props) {
  const [viewMode, setViewMode] = useState<"single" | "compare">("single");
  const [compareMetric, setCompareMetric] = useState<"val_ap" | "val_loss">("val_ap");
  const [selectedId, setSelectedId] = useState<string>(curves[0]?.id ?? "v2_physics_vision");
  const [hoverIdx, setHoverIdx] = useState<number | null>(null);

  const active = useMemo(
    () => curves.find((c) => c.id === selectedId) ?? curves[0],
    [curves, selectedId]
  );

  if (!curves.length || !active) return null;

  const pts = active.mean_curve;
  const bestEp = active.best_epoch_mean_curve;
  const bestPt = pts.find((p) => p.epoch === bestEp) ?? pts[pts.length - 1];
  const inspectedPt = hoverIdx !== null && pts[hoverIdx] ? pts[hoverIdx] : bestPt;

  // Chart geometry
  const W = 520;
  const H = 200;
  const pad = { top: 16, right: 16, bottom: 26, left: 44 };
  const plotW = W - pad.left - pad.right;
  const plotH = H - pad.top - pad.bottom;

  // Single-model Train Loss vs Val Loss scale (shared Y-axis for direct overfitting check)
  const hasValLoss = pts.some((p) => typeof p.val_loss === "number");
  const lossVals = pts.flatMap((p) => {
    const arr = [
      Math.max(0, p.train_loss - (p.train_loss_sd ?? 0)),
      p.train_loss + (p.train_loss_sd ?? 0),
    ];
    if (typeof p.val_loss === "number") {
      arr.push(Math.max(0, p.val_loss - (p.val_loss_sd ?? 0)), p.val_loss + (p.val_loss_sd ?? 0));
    }
    return arr;
  });
  const lossMin = Math.max(0, Math.floor((Math.min(...lossVals) - 0.03) * 10) / 10);
  const lossMax = Math.max(lossMin + 0.2, Math.ceil((Math.max(...lossVals) + 0.04) * 10) / 10);

  // Single-model Val AP / mAP4H scale
  const apVals = pts.flatMap((p) => [
    p.val_ap - (p.val_ap_sd ?? 0),
    p.val_ap + (p.val_ap_sd ?? 0),
    p.val_map4h,
  ]);
  const apMin = Math.max(0.4, Math.floor((Math.min(...apVals) - 0.03) * 20) / 20);
  const apMax = Math.min(0.95, Math.ceil((Math.max(...apVals) + 0.03) * 20) / 20);

  const xOfEp = (ep: number, maxEp: number) =>
    pad.left + ((ep - 1) / Math.max(1, maxEp - 1)) * plotW;
  const yOfLoss = (v: number) =>
    pad.top + (1 - (v - lossMin) / Math.max(1e-4, lossMax - lossMin)) * plotH;
  const yOfAp = (v: number) =>
    pad.top + (1 - (v - apMin) / Math.max(1e-4, apMax - apMin)) * plotH;

  const buildBand = (
    data: TrainingEpochPoint[],
    maxEp: number,
    yFn: (v: number) => number,
    getVal: (p: TrainingEpochPoint) => number,
    getSd: (p: TrainingEpochPoint) => number
  ) => {
    if (!data.some((p) => getSd(p) > 0)) return "";
    const top = data.map((p) => `${xOfEp(p.epoch, maxEp).toFixed(1)},${yFn(getVal(p) + getSd(p)).toFixed(1)}`);
    const bot = [...data]
      .reverse()
      .map((p) => `${xOfEp(p.epoch, maxEp).toFixed(1)},${yFn(Math.max(0, getVal(p) - getSd(p))).toFixed(1)}`);
    return `M${top.join(" L")} L${bot.join(" L")} Z`;
  };

  const lossLine = pts
    .map((p, i) => `${i === 0 ? "M" : "L"}${xOfEp(p.epoch, pts.length).toFixed(1)},${yOfLoss(p.train_loss).toFixed(1)}`)
    .join(" ");
  const lossBand = buildBand(pts, pts.length, yOfLoss, (p) => p.train_loss, (p) => p.train_loss_sd ?? 0);
  const valLossLine = hasValLoss
    ? pts
        .map(
          (p, i) =>
            `${i === 0 ? "M" : "L"}${xOfEp(p.epoch, pts.length).toFixed(1)},${yOfLoss(p.val_loss ?? p.train_loss).toFixed(1)}`
        )
        .join(" ")
    : "";
  const valLossBand = hasValLoss
    ? buildBand(pts, pts.length, yOfLoss, (p) => p.val_loss ?? p.train_loss, (p) => p.val_loss_sd ?? 0)
    : "";

  const apLine = pts
    .map((p, i) => `${i === 0 ? "M" : "L"}${xOfEp(p.epoch, pts.length).toFixed(1)},${yOfAp(p.val_ap).toFixed(1)}`)
    .join(" ");
  const apBand = buildBand(pts, pts.length, yOfAp, (p) => p.val_ap, (p) => p.val_ap_sd ?? 0);
  const map4hLine = pts
    .map((p, i) => `${i === 0 ? "M" : "L"}${xOfEp(p.epoch, pts.length).toFixed(1)},${yOfAp(p.val_map4h).toFixed(1)}`)
    .join(" ");

  const handleSvgPointer = (e: React.MouseEvent<SVGSVGElement>) => {
    const rect = e.currentTarget.getBoundingClientRect();
    const relX = ((e.clientX - rect.left) / Math.max(1, rect.width)) * W;
    const frac = Math.max(0, Math.min(1, (relX - pad.left) / plotW));
    const idx = Math.round(frac * (pts.length - 1));
    setHoverIdx(idx);
  };

  const handleSvgKeyDown = (e: React.KeyboardEvent<SVGSVGElement>) => {
    if (e.key === "ArrowRight") {
      e.preventDefault();
      setHoverIdx((prev) => Math.min(pts.length - 1, (prev ?? Math.max(0, bestEp - 1)) + 1));
    } else if (e.key === "ArrowLeft") {
      e.preventDefault();
      setHoverIdx((prev) => Math.max(0, (prev ?? Math.max(0, bestEp - 1)) - 1));
    } else if (e.key === "Escape") {
      setHoverIdx(null);
    }
  };

  // Multi-model comparison normalized to 0..100% training progress
  const cmpW = 1040;
  const cmpH = 228;
  const cmpPad = { top: 16, right: 24, bottom: 28, left: 48 };
  const cmpPlotW = cmpW - cmpPad.left - cmpPad.right;
  const cmpPlotH = cmpH - cmpPad.top - cmpPad.bottom;
  const cmpApMin = 0.50;
  const cmpApMax = 0.86;
  const allValLosses = curves.flatMap((c) =>
    c.mean_curve.map((p) => p.val_loss).filter((v): v is number => typeof v === "number")
  );
  const cmpLossMin = allValLosses.length ? Math.max(0, Math.floor((Math.min(...allValLosses) - 0.05) * 10) / 10) : 0.0;
  const cmpLossMax = allValLosses.length ? Math.max(cmpLossMin + 0.3, Math.ceil((Math.max(...allValLosses) + 0.05) * 10) / 10) : 1.0;
  const xCmp = (frac: number) => cmpPad.left + frac * cmpPlotW;
  const yCmp = (v: number) => cmpPad.top + (1 - (v - cmpApMin) / (cmpApMax - cmpApMin)) * cmpPlotH;
  const yCmpLoss = (v: number) =>
    cmpPad.top + (1 - (v - cmpLossMin) / Math.max(1e-4, cmpLossMax - cmpLossMin)) * cmpPlotH;

  const moduleColors = ["#22d3ee", "#a78bfa", "#10b981", "#f59e0b", "#64748b"];

  return (
    <section className="rounded-2xl border border-slate-800/90 bg-surface-card p-4 space-y-3.5">
      {/* Header + View Mode Switch */}
      <div className="flex flex-wrap items-center justify-between gap-2 border-b border-slate-800/80 pb-2.5">
        <div>
          <h2 className="flex items-center gap-2 text-sm font-bold text-slate-100">
            <TrendingUp className="h-4 w-4 text-cyan-400" aria-hidden="true" />
            Quá trình huấn luyện (Train Loss &amp; Val AP theo Epoch — Toàn bộ mô hình)
          </h2>
          <p className="mt-0.5 text-[11px] text-slate-400">
            Ghi nhận thực nghiệm theo từng Epoch trên tập Nexar Train/Val (kèm dải độ lệch chuẩn ±SD qua 3 seed và điểm dừng sớm Early Stopping).
          </p>
        </div>

        <div className="flex gap-1 rounded-xl border border-slate-800 bg-slate-950 p-1 text-[11px]">
          <button
            type="button"
            onClick={() => setViewMode("single")}
            className={`rounded-lg px-3 py-1 font-semibold transition-colors cursor-pointer ${
              viewMode === "single" ? "bg-cyan-400 text-slate-950" : "text-slate-400 hover:text-slate-200"
            }`}
          >
            Chi tiết từng mô hình
          </button>
          <button
            type="button"
            onClick={() => setViewMode("compare")}
            className={`rounded-lg px-3 py-1 font-semibold transition-colors cursor-pointer ${
              viewMode === "compare" ? "bg-cyan-400 text-slate-950" : "text-slate-400 hover:text-slate-200"
            }`}
          >
            So sánh toàn bộ ({curves.length} mô hình)
          </button>
        </div>
      </div>

      {/* Model Selector Chips */}
      <div className="flex flex-wrap gap-1.5">
        {curves.map((c) => {
          const isSel = viewMode === "single" && c.id === active.id;
          const pk = c.mean_curve.find((p) => p.epoch === c.best_epoch_mean_curve) ?? c.mean_curve[c.mean_curve.length - 1];
          return (
            <button
              key={c.id}
              type="button"
              onClick={() => {
                setSelectedId(c.id);
                setViewMode("single");
                setHoverIdx(null);
              }}
              className={`rounded-lg border px-2.5 py-1.5 text-left text-[11px] transition-colors cursor-pointer ${
                isSel
                  ? "border-cyan-400/80 bg-cyan-500/15 text-slate-50"
                  : "border-slate-800 bg-slate-950/60 text-slate-300 hover:border-slate-700 hover:text-white"
              }`}
            >
              <div className="flex items-center gap-1.5 font-semibold">
                <span className="h-2 w-2 rounded-full shrink-0" style={{ backgroundColor: c.color }} aria-hidden="true" />
                <span>{c.short_name}</span>
                {c.id === "v2_physics_vision" && (
                  <span className="rounded bg-emerald-500/20 px-1.5 py-0.5 font-mono text-[9px] font-bold text-emerald-300">
                    ỔN ĐỊNH NHẤT
                  </span>
                )}
              </div>
              <div className="mt-0.5 font-mono text-[10px] text-slate-400 tabular-nums">
                Val AP {(pk.val_ap * 100).toFixed(1)}% · Ep {c.best_epoch_mean_curve}/{c.epochs_total}
              </div>
            </button>
          );
        })}
      </div>

      {viewMode === "single" ? (
        <div className="space-y-3">
          {/* Active Model Strip */}
          <div className="flex flex-wrap items-center justify-between gap-2 rounded-xl border border-slate-800/90 bg-[#070c18] px-3 py-2 text-xs">
            <div className="space-y-0.5">
              <div className="font-semibold text-slate-100">{active.label}</div>
              <div className="text-[11px] text-slate-400">
                {active.subtitle} · <span className="font-mono text-slate-300">{active.source}</span>
              </div>
            </div>
            <div className="flex flex-wrap items-center gap-3 font-mono text-[11px] tabular-nums">
              <span className="rounded-md border border-slate-800 bg-slate-900 px-2 py-1 text-slate-200">
                Epoch <strong className="text-cyan-300">{inspectedPt.epoch}/{active.epochs_total}</strong>
                {inspectedPt.epoch === bestEp && <span className="ml-1 text-emerald-300">(Best-Val)</span>}
              </span>
              <span className="text-rose-300">
                Train Loss: <strong>{inspectedPt.train_loss.toFixed(4)}</strong>
              </span>
              {typeof inspectedPt.val_loss === "number" && (
                <span className="text-amber-300">
                  Val Loss: <strong>{inspectedPt.val_loss.toFixed(4)}</strong>
                </span>
              )}
              <span className="text-cyan-300">
                Val AP: <strong>{(inspectedPt.val_ap * 100).toFixed(2)}%</strong>
                {(inspectedPt.val_ap_sd ?? 0) > 0 && ` ±${((inspectedPt.val_ap_sd ?? 0) * 100).toFixed(1)}%`}
              </span>
              <span className="text-emerald-300">
                mAP4H: <strong>{(inspectedPt.val_map4h * 100).toFixed(2)}%</strong>
              </span>
            </div>
          </div>

          {/* Synchronized 2-Chart Grid: Train Loss | Val AP & mAP4H */}
          <div className="grid grid-cols-1 gap-3 lg:grid-cols-2">
            {/* LEFT: Train Loss vs Val Loss */}
            <div className="rounded-xl border border-slate-800 bg-[#060a14] p-3">
              <div className="mb-1.5 flex items-center justify-between text-[11px]">
                <span className="font-bold text-slate-200">1. Hàm mất mát: Train Loss vs Val Loss (↓)</span>
                <span className="flex flex-wrap items-center gap-2 text-[10px] text-slate-400">
                  <span className="inline-flex items-center gap-1 text-rose-300">
                    <span className="h-0.5 w-3 bg-rose-400 inline-block" /> Train Loss
                  </span>
                  {hasValLoss && (
                    <span className="inline-flex items-center gap-1 text-amber-300">
                      <span className="inline-block w-3 border-t-2 border-dashed border-amber-400" /> Val Loss
                    </span>
                  )}
                  <span className="inline-flex items-center gap-1 text-emerald-300">
                    <span className="inline-block w-3 border-t border-dashed border-emerald-400" /> Best Ep {bestEp}
                  </span>
                </span>
              </div>
              <svg
                viewBox={`0 0 ${W} ${H}`}
                tabIndex={0}
                className="w-full h-auto cursor-crosshair select-none focus:outline-none focus:ring-1 focus:ring-cyan-400/70 rounded"
                role="img"
                aria-label={`Biểu đồ Train Loss và Val Loss theo Epoch của ${active.short_name}. Dùng phím mũi tên trái phải để xem từng epoch.`}
                onMouseMove={handleSvgPointer}
                onMouseLeave={() => setHoverIdx(null)}
                onKeyDown={handleSvgKeyDown}
              >
                {[0, 0.25, 0.5, 0.75, 1].map((f) => {
                  const v = lossMin + f * (lossMax - lossMin);
                  return (
                    <g key={f}>
                      <line x1={pad.left} y1={yOfLoss(v)} x2={pad.left + plotW} y2={yOfLoss(v)} stroke="#1e293b" />
                      <text x={pad.left - 6} y={yOfLoss(v) + 3.5} textAnchor="end" fontSize={9.5} fill="#94a3b8" className="font-mono">
                        {v.toFixed(2)}
                      </text>
                    </g>
                  );
                })}
                <line
                  x1={xOfEp(bestEp, pts.length)}
                  y1={pad.top}
                  x2={xOfEp(bestEp, pts.length)}
                  y2={pad.top + plotH}
                  stroke="#10b981"
                  strokeWidth={1.3}
                  strokeDasharray="4 3"
                />
                {valLossBand && <path d={valLossBand} fill="#f59e0b" fillOpacity={0.14} />}
                {lossBand && <path d={lossBand} fill="#f43f5e" fillOpacity={0.16} />}
                {valLossLine && <path d={valLossLine} fill="none" stroke="#f59e0b" strokeWidth={2.0} strokeDasharray="5 3" />}
                <path d={lossLine} fill="none" stroke="#f43f5e" strokeWidth={2.2} />
                {typeof inspectedPt.val_loss === "number" && (
                  <circle
                    cx={xOfEp(inspectedPt.epoch, pts.length)}
                    cy={yOfLoss(inspectedPt.val_loss)}
                    r={4.0}
                    fill="#fbbf24"
                    stroke="#050811"
                    strokeWidth={1.5}
                  />
                )}
                <circle
                  cx={xOfEp(inspectedPt.epoch, pts.length)}
                  cy={yOfLoss(inspectedPt.train_loss)}
                  r={4.2}
                  fill="#fb7185"
                  stroke="#050811"
                  strokeWidth={1.5}
                />
                {[1, Math.round(pts.length * 0.25), Math.round(pts.length * 0.5), Math.round(pts.length * 0.75), pts.length]
                  .filter((v, idx, arr) => v >= 1 && arr.indexOf(v) === idx)
                  .map((ep) => (
                    <text key={ep} x={xOfEp(ep, pts.length)} y={H - 6} textAnchor="middle" fontSize={9.5} fill="#94a3b8" className="font-mono">
                      Ep {ep}
                    </text>
                  ))}
              </svg>
            </div>

            {/* RIGHT: Val AP & mAP4H */}
            <div className="rounded-xl border border-slate-800 bg-[#060a14] p-3">
              <div className="mb-1.5 flex items-center justify-between text-[11px]">
                <span className="font-bold text-slate-200">2. Độ chính xác Validation (Val AP &amp; mAP4H ↑)</span>
                <span className="flex items-center gap-2 text-[10px] text-slate-400">
                  <span className="inline-flex items-center gap-1" style={{ color: active.color }}>
                    <span className="h-0.5 w-3 inline-block" style={{ backgroundColor: active.color }} /> Val AP (±SD)
                  </span>
                  <span className="inline-flex items-center gap-1 text-amber-300">
                    <span className="inline-block w-3 border-t border-dashed border-amber-400" /> mAP4H
                  </span>
                </span>
              </div>
              <svg
                viewBox={`0 0 ${W} ${H}`}
                tabIndex={0}
                className="w-full h-auto cursor-crosshair select-none focus:outline-none focus:ring-1 focus:ring-cyan-400/70 rounded"
                role="img"
                aria-label={`Biểu đồ Validation AP theo Epoch của ${active.short_name}. Dùng phím mũi tên trái phải để xem từng epoch.`}
                onMouseMove={handleSvgPointer}
                onMouseLeave={() => setHoverIdx(null)}
                onKeyDown={handleSvgKeyDown}
              >
                {[0, 0.25, 0.5, 0.75, 1].map((f) => {
                  const v = apMin + f * (apMax - apMin);
                  return (
                    <g key={f}>
                      <line x1={pad.left} y1={yOfAp(v)} x2={pad.left + plotW} y2={yOfAp(v)} stroke="#1e293b" />
                      <text x={pad.left - 6} y={yOfAp(v) + 3.5} textAnchor="end" fontSize={9.5} fill="#94a3b8" className="font-mono">
                        {(v * 100).toFixed(0)}%
                      </text>
                    </g>
                  );
                })}
                <line
                  x1={xOfEp(bestEp, pts.length)}
                  y1={pad.top}
                  x2={xOfEp(bestEp, pts.length)}
                  y2={pad.top + plotH}
                  stroke="#10b981"
                  strokeWidth={1.3}
                  strokeDasharray="4 3"
                />
                {apBand && <path d={apBand} fill={active.color} fillOpacity={0.16} />}
                <path d={map4hLine} fill="none" stroke="#f59e0b" strokeWidth={1.6} strokeDasharray="5 3" />
                <path d={apLine} fill="none" stroke={active.color} strokeWidth={2.3} />
                <circle
                  cx={xOfEp(bestEp, pts.length)}
                  cy={yOfAp(bestPt.val_ap)}
                  r={4.8}
                  fill="#10b981"
                  stroke="#050811"
                  strokeWidth={1.6}
                />
                <circle
                  cx={xOfEp(inspectedPt.epoch, pts.length)}
                  cy={yOfAp(inspectedPt.val_ap)}
                  r={4.0}
                  fill={active.color}
                  stroke="#050811"
                  strokeWidth={1.5}
                />
                {[1, Math.round(pts.length * 0.25), Math.round(pts.length * 0.5), Math.round(pts.length * 0.75), pts.length]
                  .filter((v, idx, arr) => v >= 1 && arr.indexOf(v) === idx)
                  .map((ep) => (
                    <text key={ep} x={xOfEp(ep, pts.length)} y={H - 6} textAnchor="middle" fontSize={9.5} fill="#94a3b8" className="font-mono">
                      Ep {ep}
                    </text>
                  ))}
              </svg>
            </div>
          </div>
        </div>
      ) : (
        /* Multi-Model Normalized Comparison (0..100% of Training Progress) */
        <div className="rounded-xl border border-slate-800 bg-[#060a14] p-3 space-y-2">
          <div className="flex flex-wrap items-center justify-between gap-2 text-[11px]">
            <span className="font-bold text-slate-200">
              So sánh đường cong {compareMetric === "val_ap" ? "Val AP (↑)" : "Val Loss (↓)"} toàn bộ {curves.length} mô hình (0% → 100% Epoch)
            </span>
            <div className="flex items-center gap-1 rounded-lg border border-slate-800 bg-slate-950 p-0.5 text-[10px]">
              <button
                type="button"
                onClick={() => setCompareMetric("val_ap")}
                className={`rounded px-2 py-0.5 font-semibold cursor-pointer ${
                  compareMetric === "val_ap" ? "bg-cyan-400 text-slate-950" : "text-slate-400 hover:text-slate-200"
                }`}
              >
                Val AP ↑
              </button>
              <button
                type="button"
                onClick={() => setCompareMetric("val_loss")}
                className={`rounded px-2 py-0.5 font-semibold cursor-pointer ${
                  compareMetric === "val_loss" ? "bg-amber-400 text-slate-950" : "text-slate-400 hover:text-slate-200"
                }`}
              >
                Val Loss ↓
              </button>
            </div>
          </div>
          <svg viewBox={`0 0 ${cmpW} ${cmpH}`} className="w-full h-auto select-none" role="img" aria-label="So sánh Val AP hoặc Val Loss giữa các mô hình">
            {compareMetric === "val_ap"
              ? [0.55, 0.65, 0.75, 0.85].map((v) => (
                  <g key={v}>
                    <line x1={cmpPad.left} y1={yCmp(v)} x2={cmpPad.left + cmpPlotW} y2={yCmp(v)} stroke="#1e293b" />
                    <text x={cmpPad.left - 8} y={yCmp(v) + 3.5} textAnchor="end" fontSize={10.5} fill="#94a3b8" className="font-mono">
                      {(v * 100).toFixed(0)}%
                    </text>
                  </g>
                ))
              : [0, 0.33, 0.67, 1].map((f) => {
                  const v = cmpLossMin + f * (cmpLossMax - cmpLossMin);
                  return (
                    <g key={f}>
                      <line x1={cmpPad.left} y1={yCmpLoss(v)} x2={cmpPad.left + cmpPlotW} y2={yCmpLoss(v)} stroke="#1e293b" />
                      <text x={cmpPad.left - 8} y={yCmpLoss(v) + 3.5} textAnchor="end" fontSize={10.5} fill="#94a3b8" className="font-mono">
                        {v.toFixed(2)}
                      </text>
                    </g>
                  );
                })}
            {curves.map((c, ci) => {
              const isHero = c.id === "v2_physics_vision";
              const path = c.mean_curve
                .map((p, i) => {
                  const frac = i / Math.max(1, c.mean_curve.length - 1);
                  const yv =
                    compareMetric === "val_ap"
                      ? yCmp(Math.max(cmpApMin, Math.min(cmpApMax, p.val_ap)))
                      : yCmpLoss(Math.max(cmpLossMin, Math.min(cmpLossMax, p.val_loss ?? p.train_loss)));
                  return `${i === 0 ? "M" : "L"}${xCmp(frac).toFixed(1)},${yv.toFixed(1)}`;
                })
                .join(" ");
              const pkIdx = Math.max(0, c.best_epoch_mean_curve - 1);
              const pk = c.mean_curve[pkIdx] ?? c.mean_curve[c.mean_curve.length - 1];
              const pkFrac = pkIdx / Math.max(1, c.mean_curve.length - 1);
              const pkY =
                compareMetric === "val_ap"
                  ? yCmp(pk.val_ap)
                  : yCmpLoss(Math.max(cmpLossMin, Math.min(cmpLossMax, pk.val_loss ?? pk.train_loss)));
              return (
                <g key={c.id}>
                  <path
                    d={path}
                    fill="none"
                    stroke={c.color}
                    strokeWidth={isHero ? 3.0 : 1.7}
                    strokeOpacity={isHero ? 1 : 0.82}
                    strokeDasharray={COMPARE_DASH[ci % COMPARE_DASH.length]}
                  />
                  <circle cx={xCmp(pkFrac)} cy={pkY} r={isHero ? 4.8 : 3.2} fill={c.color} stroke="#050811" strokeWidth={1.3} />
                </g>
              );
            })}
            {[0, 0.25, 0.5, 0.75, 1].map((f) => (
              <text key={f} x={xCmp(f)} y={cmpH - 7} textAnchor="middle" fontSize={10.5} fill="#94a3b8" className="font-mono">
                {Math.round(f * 100)}% Epoch
              </text>
            ))}
          </svg>
        </div>
      )}

      {/* Bottom Row: Latency Breakdown on RTX 2060 + Why Ablation & 3-Seed */}
      <div className="grid grid-cols-1 gap-3 lg:grid-cols-12">
        {latency && (
          <div className="lg:col-span-7 rounded-xl border border-slate-800 bg-[#070c18] p-3 space-y-2">
            <div className="flex flex-wrap items-center justify-between gap-2 text-xs">
              <span className="flex items-center gap-1.5 font-bold text-slate-100">
                <Gauge className="h-3.5 w-3.5 text-emerald-400" aria-hidden="true" />
                Phân rã độ trễ thực đo ({latency.gpu})
              </span>
              <span className="font-mono text-[11px] font-bold text-emerald-300 tabular-nums">
                {latency.total_ms.toFixed(1)} ms ({latency.fps.toFixed(1)} FPS) · Nhanh hơn VideoMAE {latency.speedup_vs_videomae}×
              </span>
            </div>

            {/* Stacked horizontal latency bar */}
            <div className="flex h-3 w-full overflow-hidden rounded-full bg-slate-900">
              {latency.modules.map((m, idx) => {
                const pct = (m.ms / Math.max(1, latency.total_ms)) * 100;
                return (
                  <div
                    key={m.name}
                    style={{ width: `${pct}%`, backgroundColor: moduleColors[idx % moduleColors.length] }}
                    title={`${m.name}: ${m.ms} ms`}
                  />
                );
              })}
            </div>

            <div className="grid grid-cols-2 gap-1.5 sm:grid-cols-3 text-[11px]">
              {latency.modules.map((m, idx) => (
                <div key={m.name} className="rounded-lg border border-slate-800/80 bg-slate-950/70 px-2 py-1.5">
                  <div className="flex items-center justify-between gap-1">
                    <span className="flex items-center gap-1 truncate font-medium text-slate-200">
                      <span className="h-2 w-2 rounded-full shrink-0" style={{ backgroundColor: moduleColors[idx % moduleColors.length] }} />
                      <span className="truncate">{m.name}</span>
                    </span>
                    <span className="font-mono font-bold text-cyan-300 tabular-nums shrink-0">{m.ms.toFixed(1)}ms</span>
                  </div>
                  <div className="mt-0.5 truncate text-[10px] text-slate-400">{m.note}</div>
                </div>
              ))}
              <div className="rounded-lg border border-rose-500/30 bg-rose-950/20 px-2 py-1.5">
                <div className="flex items-center justify-between gap-1">
                  <span className="flex items-center gap-1 truncate font-medium text-rose-200">
                    <Cpu className="h-3 w-3 shrink-0" aria-hidden="true" /> VideoMAE (B3)
                  </span>
                  <span className="font-mono font-bold text-rose-300 tabular-nums shrink-0">{latency.videomae_baseline_ms}ms</span>
                </div>
                <div className="mt-0.5 truncate text-[10px] text-rose-300/80">Chỉ đạt ~4.6 FPS (quá chậm)</div>
              </div>
            </div>
          </div>
        )}

        <div className={`${latency ? "lg:col-span-5" : "lg:col-span-12"} rounded-xl border border-cyan-500/25 bg-cyan-500/[0.05] p-3 text-[11px] leading-relaxed text-slate-200 space-y-1.5`}>
          <div className="flex items-center gap-1.5 font-bold text-cyan-300">
            <Info className="h-3.5 w-3.5 shrink-0" aria-hidden="true" />
            Tại sao phải đối chứng (Ablation) &amp; huấn luyện 3 Seed?
          </div>
          <p>
            <CheckCircle2 className="mr-1 inline h-3 w-3 text-emerald-400" aria-hidden="true" />
            <strong>Đối chứng kiến trúc:</strong> Bỏ TSM còn <em>Chỉ Vật lý 3D</em> (79.9%), bỏ Vật lý còn <em>Chỉ TSM</em> (71.4%) → chứng minh ghép 2 nhánh (<strong>82.8%</strong>) bổ trợ thực sự.
          </p>
          <p>
            <CheckCircle2 className="mr-1 inline h-3 w-3 text-emerald-400" aria-hidden="true" />
            <strong>Đối chứng hàm Loss:</strong> Thay BCE bằng <em>AdaLEA</em> giúp cân bằng độ sớm <strong>2.47s</strong> mà vẫn giữ chính xác đỉnh.
          </p>
          <p>
            <CheckCircle2 className="mr-1 inline h-3 w-3 text-emerald-400" aria-hidden="true" />
            <strong>Chạy 3 Seed (42, 102, 202):</strong> Báo cáo <em>Mean ± SD</em> (<strong>±1.02%</strong>) chứng minh mô hình hội tụ ổn định, không ăn may từ 1 lần chia khởi tạo ngẫu nhiên.
          </p>
        </div>
      </div>
    </section>
  );
}
