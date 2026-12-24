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

  const width = 820;
  const height = 220;
  const pad = { top: 20, right: 20, bottom: 32, left: 46 };
  const plotW = width - pad.left - pad.right;
  const plotH = height - pad.top - pad.bottom;

  const { minT, maxT, propPath, basePath } = useMemo(() => {
    if (!active || active.timestamps.length === 0) {
      return { minT: 0, maxT: 1, propPath: "", basePath: "" };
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
    return { minT: t0, maxT: t1, propPath: pPath, basePath: bPath };
  }, [active, plotW, plotH]);

  if (!cases.length || !active) {
    return null;
  }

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
    <div className="rounded-2xl border border-slate-800 bg-slate-900/60 p-5 space-y-4">
      <div className="flex flex-col gap-3 md:flex-row md:items-center md:justify-between">
        <div>
          <h2 className="flex items-center gap-2 text-base font-semibold text-slate-100">
            <Activity className="h-4 w-4 text-cyan-400" />
            So sánh trực quan đường cong rủi ro trên tập Test Nexar (chạy sẵn trên Vercel)
          </h2>
          <p className="text-xs text-slate-400">
            Đối chiếu trực tiếp mô hình Baseline 1 (CNN-LSTM + BCE) với mô hình cải tiến RQ2 trên cùng video Test (chỉ dùng khung hình trước va chạm).
          </p>
        </div>

        <div className="flex items-center gap-3 text-xs">
          <span className="text-slate-400">Ngưỡng τ:</span>
          <input
            type="range"
            min={0.1}
            max={0.95}
            step={0.01}
            value={threshold}
            onChange={(e) => setThreshold(parseFloat(e.target.value))}
            className="w-28 accent-amber-400"
          />
          <span className="font-mono text-amber-300 w-10">{(threshold * 100).toFixed(0)}%</span>
        </div>
      </div>

      {/* Case selector buttons */}
      <div className="grid grid-cols-1 gap-2 sm:grid-cols-2 lg:grid-cols-4">
        {cases.map((c, idx) => (
          <button
            key={c.case_id}
            onClick={() => setSelectedIdx(idx)}
            className={`rounded-xl border p-3 text-left text-xs transition ${
              idx === selectedIdx
                ? "border-cyan-500 bg-cyan-500/10 text-slate-100"
                : "border-slate-800 bg-slate-950/60 text-slate-400 hover:border-slate-700"
            }`}
          >
            <div className="flex items-center gap-1.5 font-semibold">
              {c.target === 1 ? (
                <AlertTriangle className="h-3.5 w-3.5 text-red-400 shrink-0" />
              ) : (
                <CheckCircle2 className="h-3.5 w-3.5 text-emerald-400 shrink-0" />
              )}
              <span className="truncate">{c.title}</span>
            </div>
            <div className="mt-1 font-mono text-[11px] text-slate-500">
              Video ID: {c.video_id}
              {c.time_of_event !== null ? ` · Event @ ${c.time_of_event.toFixed(1)}s` : " · Normal"}
            </div>
          </button>
        ))}
      </div>

      {/* Dual Trajectory Chart */}
      <div className="rounded-xl border border-slate-800 bg-slate-950/90 p-3">
        <div className="mb-2 flex flex-wrap items-center justify-between gap-2 text-xs text-slate-400">
          <div className="flex flex-wrap items-center gap-4">
            <span className="flex items-center gap-1.5 text-cyan-300">
              <span className="inline-block h-2 w-4 rounded bg-cyan-400" /> Proposed (RQ2)
            </span>
            <span className="flex items-center gap-1.5 text-slate-300">
              <span className="inline-block h-2 w-4 rounded bg-slate-400" /> Baseline 1 (CNN-LSTM)
            </span>
            {active.time_of_event !== null && (
              <span className="flex items-center gap-1.5 text-red-400">
                <span className="inline-block h-3 w-0.5 bg-red-500" /> time_of_event ({active.time_of_event.toFixed(2)}s)
              </span>
            )}
          </div>
          <div className="font-mono text-[11px]">
            {active.target === 1 && active.time_of_event !== null ? (
              <span>
                TTA Proposed:{" "}
                <strong className="text-cyan-300">
                  {propAlert !== null ? `${Math.max(0, active.time_of_event - propAlert).toFixed(2)}s` : "Miss"}
                </strong>{" "}
                | Baseline:{" "}
                <strong className="text-slate-300">
                  {baseAlert !== null ? `${Math.max(0, active.time_of_event - baseAlert).toFixed(2)}s` : "Miss"}
                </strong>
              </span>
            ) : (
              <span>
                Báo động giả — Proposed:{" "}
                <strong className={propAlert !== null ? "text-red-400" : "text-emerald-400"}>
                  {propAlert !== null ? "Có (FP)" : "Không (TN)"}
                </strong>{" "}
                | Baseline:{" "}
                <strong className={baseAlert !== null ? "text-red-400" : "text-emerald-400"}>
                  {baseAlert !== null ? "Có (FP)" : "Không (TN)"}
                </strong>
              </span>
            )}
          </div>
        </div>

        <svg viewBox={`0 0 ${width} ${height}`} className="w-full h-auto">
          {[0, 0.25, 0.5, 0.75, 1].map((v) => (
            <g key={v}>
              <line x1={pad.left} y1={yOf(v)} x2={pad.left + plotW} y2={yOf(v)} stroke="#1e293b" />
              <text x={pad.left - 8} y={yOf(v) + 4} textAnchor="end" fontSize={10} fill="#94a3b8">
                {Math.round(v * 100)}%
              </text>
            </g>
          ))}

          {active.time_of_alert !== null && (
            <line
              x1={xOf(active.time_of_alert)}
              y1={pad.top}
              x2={xOf(active.time_of_alert)}
              y2={pad.top + plotH}
              stroke="#eab308"
              strokeWidth={1.3}
              strokeDasharray="4 3"
            />
          )}

          {active.time_of_event !== null && (
            <line
              x1={xOf(active.time_of_event)}
              y1={pad.top}
              x2={xOf(active.time_of_event)}
              y2={pad.top + plotH}
              stroke="#ef4444"
              strokeWidth={2}
            />
          )}

          <line
            x1={pad.left}
            y1={yOf(threshold)}
            x2={pad.left + plotW}
            y2={yOf(threshold)}
            stroke="#f59e0b"
            strokeWidth={1.4}
            strokeDasharray="6 4"
          />

          <path d={basePath} fill="none" stroke="#94a3b8" strokeWidth={1.8} strokeOpacity={0.8} />
          <path d={propPath} fill="none" stroke="#22d3ee" strokeWidth={2.4} />

          {[0, 0.25, 0.5, 0.75, 1].map((frac) => {
            const t = minT + frac * (maxT - minT);
            return (
              <text key={frac} x={xOf(t)} y={pad.top + plotH + 17} textAnchor="middle" fontSize={10} fill="#94a3b8">
                {t.toFixed(1)}s
              </text>
            );
          })}
        </svg>
      </div>
    </div>
  );
}
