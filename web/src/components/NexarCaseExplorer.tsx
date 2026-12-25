"use client";

import React, { useMemo, useState } from "react";
import { Activity, AlertTriangle, CheckCircle2 } from "lucide-react";
import demoCasesRaw from "@/data/demo_cases.json";

interface DemoCase {
  case_id: string;
  title: string;
  video_id: string;
  target: number;
  time_of_event: number | null;
  time_of_alert: number | null;
  timestamps: number[];
  proposed_probs: number[];
  baseline_probs: number[];
}

export default function NexarCaseExplorer() {
  const cases = demoCasesRaw as DemoCase[];
  const [selectedIdx, setSelectedIdx] = useState(0);
  const [threshold, setThreshold] = useState(0.5);

  const active = cases[selectedIdx];

  const width = 860;
  const height = 216;
  const pad = { top: 18, right: 20, bottom: 30, left: 46 };
  const plotW = width - pad.left - pad.right;
  const plotH = height - pad.top - pad.bottom;

  const { minT, maxT, propPath, propArea, basePath } = useMemo(() => {
    if (!active || active.timestamps.length === 0) {
      return { minT: 0, maxT: 1, propPath: "", propArea: "", basePath: "" };
    }
    const t0 = active.timestamps[0];
    const t1 = Math.max(
      active.timestamps[active.timestamps.length - 1],
      active.time_of_event ?? 0,
      t0 + 1
    );
    const xOf = (t: number) => pad.left + ((t - t0) / (t1 - t0)) * plotW;
    const yOf = (p: number) => pad.top + (1 - Math.min(1, Math.max(0, p))) * plotH;

    const pPath = active.timestamps
      .map((t, i) => `${i === 0 ? "M" : "L"}${xOf(t).toFixed(1)},${yOf(active.proposed_probs[i]).toFixed(1)}`)
      .join(" ");
    const bPath = active.timestamps
      .map((t, i) => `${i === 0 ? "M" : "L"}${xOf(t).toFixed(1)},${yOf(active.baseline_probs[i]).toFixed(1)}`)
      .join(" ");
    const baseY = (pad.top + plotH).toFixed(1);
    const area = `${pPath} L${xOf(active.timestamps[active.timestamps.length - 1]).toFixed(1)},${baseY} L${xOf(t0).toFixed(1)},${baseY} Z`;
    return { minT: t0, maxT: t1, propPath: pPath, propArea: area, basePath: bPath };
  }, [active, plotW, plotH]);

  if (!cases.length || !active) return null;

  const xOf = (t: number) => pad.left + ((t - minT) / Math.max(1e-3, maxT - minT)) * plotW;
  const yOf = (p: number) => pad.top + (1 - Math.min(1, Math.max(0, p))) * plotH;

  const firstTrigger = (probs: number[]) => {
    for (let i = 0; i < probs.length; i++) {
      if (probs[i] >= threshold) return active.timestamps[i];
    }
    return null;
  };
  const propAlert = firstTrigger(active.proposed_probs);
  const baseAlert = firstTrigger(active.baseline_probs);

  return (
    <section className="rounded-2xl border border-slate-800/90 bg-surface-card p-5 space-y-4">
      <div className="flex flex-col gap-3 md:flex-row md:items-center md:justify-between">
        <div>
          <h2 className="flex items-center gap-2 text-sm font-bold text-slate-100">
            <Activity className="h-4 w-4 text-cyan-400" aria-hidden="true" />
            Đối chiếu đường cong rủi ro trên tập Test Nexar
          </h2>
          <p className="mt-0.5 text-xs text-slate-400">
            Chạy tương tác ngay trên Vercel — kéo ngưỡng τ để kiểm tra độ sớm (TTA) và báo động giả.
          </p>
        </div>

        <div className="flex items-center gap-3 text-xs">
          <label htmlFor="nexar-thr" className="text-slate-400">Ngưỡng τ</label>
          <input
            id="nexar-thr"
            type="range"
            min={0.1}
            max={0.95}
            step={0.01}
            value={threshold}
            onChange={(e) => setThreshold(parseFloat(e.target.value))}
            className="w-28 accent-amber-400"
          />
          <span className="font-mono font-semibold text-amber-300 tabular-nums w-10">
            {(threshold * 100).toFixed(0)}%
          </span>
        </div>
      </div>

      {/* Case Selector Grid */}
      <div className="grid grid-cols-1 gap-2 sm:grid-cols-2 lg:grid-cols-4">
        {cases.map((c, idx) => (
          <button
            key={c.case_id}
            type="button"
            onClick={() => setSelectedIdx(idx)}
            className={`rounded-xl border p-3 text-left text-xs transition-colors cursor-pointer ${
              idx === selectedIdx
                ? "border-cyan-400/80 bg-cyan-500/10 text-slate-50"
                : "border-slate-800 bg-slate-950/60 text-slate-400 hover:border-slate-700 hover:text-slate-200"
            }`}
          >
            <div className="flex items-center gap-1.5 font-semibold">
              {c.target === 1 ? (
                <AlertTriangle className="h-3.5 w-3.5 text-red-400 shrink-0" aria-hidden="true" />
              ) : (
                <CheckCircle2 className="h-3.5 w-3.5 text-emerald-400 shrink-0" aria-hidden="true" />
              )}
              <span className="truncate">{c.title}</span>
            </div>
            <div className="mt-1 font-mono text-[11px] text-slate-500 tabular-nums">
              ID {c.video_id}
              {c.time_of_event !== null ? ` · Event ${c.time_of_event.toFixed(1)}s` : " · Normal"}
            </div>
          </button>
        ))}
      </div>

      {/* Chart Canvas */}
      <div className="rounded-xl border border-slate-800 bg-[#060a14] p-3.5">
        <div className="mb-2 flex flex-wrap items-center justify-between gap-2 text-xs text-slate-400">
          <div className="flex flex-wrap items-center gap-4">
            <span className="flex items-center gap-1.5 text-cyan-300">
              <span className="h-2 w-2 rounded-full bg-cyan-400" aria-hidden="true" /> Cải tiến (AdaLEA)
            </span>
            <span className="flex items-center gap-1.5 text-slate-300">
              <span className="h-2 w-2 rounded-full bg-slate-400" aria-hidden="true" /> Baseline 1 (BCE)
            </span>
            {active.time_of_event !== null && (
              <span className="flex items-center gap-1.5 text-red-400 font-mono text-[11px]">
                <span className="inline-block h-3 w-0.5 bg-red-500" aria-hidden="true" /> Va chạm ({active.time_of_event.toFixed(1)}s)
              </span>
            )}
          </div>

          <div className="font-mono text-[11px] tabular-nums">
            {active.target === 1 && active.time_of_event !== null ? (
              <span>
                TTA Cải tiến:{" "}
                <strong className="text-cyan-300">
                  {propAlert !== null ? `${Math.max(0, active.time_of_event - propAlert).toFixed(2)}s` : "Miss"}
                </strong>{" "}
                · Baseline:{" "}
                <strong className="text-slate-300">
                  {baseAlert !== null ? `${Math.max(0, active.time_of_event - baseAlert).toFixed(2)}s` : "Miss"}
                </strong>
              </span>
            ) : (
              <span>
                Báo giả — Cải tiến:{" "}
                <strong className={propAlert !== null ? "text-red-400" : "text-emerald-400"}>
                  {propAlert !== null ? "Có (FP)" : "Không"}
                </strong>{" "}
                · Baseline:{" "}
                <strong className={baseAlert !== null ? "text-red-400" : "text-emerald-400"}>
                  {baseAlert !== null ? "Có (FP)" : "Không"}
                </strong>
              </span>
            )}
          </div>
        </div>

        <svg viewBox={`0 0 ${width} ${height}`} className="w-full h-auto" role="img" aria-label="Đồ thị so sánh đường cong rủi ro Nexar">
          <defs>
            <linearGradient id="nexarPropArea" x1="0" y1="0" x2="0" y2="1">
              <stop offset="0%" stopColor="#22d3ee" stopOpacity="0.24" />
              <stop offset="100%" stopColor="#22d3ee" stopOpacity="0.0" />
            </linearGradient>
          </defs>

          {[0, 0.25, 0.5, 0.75, 1].map((v) => (
            <g key={v}>
              <line x1={pad.left} y1={yOf(v)} x2={pad.left + plotW} y2={yOf(v)} stroke="#1e293b" />
              <text x={pad.left - 8} y={yOf(v) + 4} textAnchor="end" fontSize={10} fill="#94a3b8" className="font-mono">
                {Math.round(v * 100)}%
              </text>
            </g>
          ))}

          {active.time_of_alert !== null && (
            <line x1={xOf(active.time_of_alert)} y1={pad.top} x2={xOf(active.time_of_alert)} y2={pad.top + plotH} stroke="#eab308" strokeWidth={1.3} strokeDasharray="4 3" />
          )}
          {active.time_of_event !== null && (
            <line x1={xOf(active.time_of_event)} y1={pad.top} x2={xOf(active.time_of_event)} y2={pad.top + plotH} stroke="#ef4444" strokeWidth={2} />
          )}

          <line x1={pad.left} y1={yOf(threshold)} x2={pad.left + plotW} y2={yOf(threshold)} stroke="#f59e0b" strokeWidth={1.4} strokeDasharray="6 4" />

          {propArea && <path d={propArea} fill="url(#nexarPropArea)" />}
          <path d={basePath} fill="none" stroke="#94a3b8" strokeWidth={1.7} strokeOpacity={0.75} />
          <path d={propPath} fill="none" stroke="#22d3ee" strokeWidth={2.4} />

          {[0, 0.25, 0.5, 0.75, 1].map((frac) => {
            const t = minT + frac * (maxT - minT);
            return (
              <text key={frac} x={xOf(t)} y={pad.top + plotH + 17} textAnchor="middle" fontSize={10} fill="#94a3b8" className="font-mono">
                {t.toFixed(1)}s
              </text>
            );
          })}
        </svg>
      </div>
    </section>
  );
}
