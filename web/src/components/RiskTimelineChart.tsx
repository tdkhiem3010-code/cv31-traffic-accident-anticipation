"use client";

import React, { useMemo, useRef, useState } from "react";

interface AlertSegment {
  start_sec: number;
  end_sec: number;
  peak_risk: number;
}

interface RiskTimelineChartProps {
  timestamps: number[];
  rawProbs: number[];
  smoothProbs: number[];
  threshold: number;
  currentTime: number;
  duration: number;
  alertSegments: AlertSegment[];
  onSeek: (timeSec: number) => void;
}

export default function RiskTimelineChart({
  timestamps,
  rawProbs,
  smoothProbs,
  threshold,
  currentTime,
  duration,
  alertSegments,
  onSeek,
}: RiskTimelineChartProps) {
  const svgRef = useRef<SVGSVGElement | null>(null);
  const [hoverIdx, setHoverIdx] = useState<number | null>(null);

  const width = 820;
  const height = 220;
  const pad = { top: 18, right: 20, bottom: 32, left: 46 };
  const plotW = width - pad.left - pad.right;
  const plotH = height - pad.top - pad.bottom;

  const maxT = Math.max(duration || 0, timestamps[timestamps.length - 1] || 1, 0.5);

  const xOf = (t: number) => pad.left + Math.min(1, Math.max(0, t / maxT)) * plotW;
  const yOf = (p: number) => pad.top + (1 - Math.min(1, Math.max(0, p))) * plotH;

  const smoothPath = useMemo(() => {
    if (timestamps.length === 0) return "";
    return timestamps
      .map((t, i) => `${i === 0 ? "M" : "L"}${xOf(t).toFixed(1)},${yOf(smoothProbs[i]).toFixed(1)}`)
      .join(" ");
  }, [timestamps, smoothProbs, maxT]);

  const rawPath = useMemo(() => {
    if (timestamps.length === 0) return "";
    return timestamps
      .map((t, i) => `${i === 0 ? "M" : "L"}${xOf(t).toFixed(1)},${yOf(rawProbs[i]).toFixed(1)}`)
      .join(" ");
  }, [timestamps, rawProbs, maxT]);

  const areaPath = useMemo(() => {
    if (timestamps.length === 0) return "";
    const firstX = xOf(timestamps[0]).toFixed(1);
    const lastX = xOf(timestamps[timestamps.length - 1]).toFixed(1);
    const baseY = (pad.top + plotH).toFixed(1);
    return `${smoothPath} L${lastX},${baseY} L${firstX},${baseY} Z`;
  }, [smoothPath, timestamps, maxT]);

  const handlePointer = (clientX: number, commitSeek: boolean) => {
    const svg = svgRef.current;
    if (!svg || timestamps.length === 0) return;
    const rect = svg.getBoundingClientRect();
    const relX = ((clientX - rect.left) / rect.width) * width;
    const frac = Math.min(1, Math.max(0, (relX - pad.left) / plotW));
    const targetT = frac * maxT;

    // Binary/nearest search
    let best = 0;
    let bestDist = Infinity;
    for (let i = 0; i < timestamps.length; i++) {
      const d = Math.abs(timestamps[i] - targetT);
      if (d < bestDist) {
        bestDist = d;
        best = i;
      }
    }
    setHoverIdx(best);
    if (commitSeek) {
      onSeek(targetT);
    }
  };

  const playheadX = xOf(currentTime);
  const thrY = yOf(threshold);

  const ticksX = useMemo(() => {
    const step = maxT <= 10 ? 1 : maxT <= 25 ? 5 : 10;
    const out: number[] = [];
    for (let t = 0; t <= maxT + 0.001; t += step) out.push(t);
    return out;
  }, [maxT]);

  return (
    <div className="relative rounded-xl border border-slate-800 bg-slate-950/90 p-3">
      <div className="mb-2 flex flex-wrap items-center justify-between gap-2 text-xs text-slate-400">
        <span className="font-medium text-slate-200">
          Đồ thị xác suất nguy cơ va chạm theo thời gian (bấm vào biểu đồ để tua video)
        </span>
        <div className="flex items-center gap-4">
          <span className="flex items-center gap-1.5">
            <span className="inline-block h-2 w-4 rounded bg-cyan-400" /> Rủi ro (EMA nhân quả)
          </span>
          <span className="flex items-center gap-1.5">
            <span className="inline-block h-0.5 w-4 border-t-2 border-dashed border-amber-400" /> Ngưỡng cảnh báo ({(threshold * 100).toFixed(1)}%)
          </span>
          <span className="flex items-center gap-1.5">
            <span className="inline-block h-2.5 w-3 rounded-sm bg-red-500/30 border border-red-500/60" /> Vùng báo động
          </span>
        </div>
      </div>

      <svg
        ref={svgRef}
        viewBox={`0 0 ${width} ${height}`}
        className="w-full h-auto cursor-crosshair select-none"
        onMouseMove={(e) => handlePointer(e.clientX, false)}
        onMouseLeave={() => setHoverIdx(null)}
        onClick={(e) => handlePointer(e.clientX, true)}
      >
        <defs>
          <linearGradient id="riskFill" x1="0" y1="0" x2="0" y2="1">
            <stop offset="0%" stopColor="#22d3ee" stopOpacity="0.32" />
            <stop offset="100%" stopColor="#22d3ee" stopOpacity="0.02" />
          </linearGradient>
        </defs>

        {/* Horizontal grid lines */}
        {[0, 0.25, 0.5, 0.75, 1].map((v) => {
          const y = yOf(v);
          return (
            <g key={v}>
              <line x1={pad.left} y1={y} x2={pad.left + plotW} y2={y} stroke="#1e293b" strokeWidth={1} />
              <text x={pad.left - 8} y={y + 4} textAnchor="end" fontSize={10} fill="#94a3b8">
                {Math.round(v * 100)}%
              </text>
            </g>
          );
        })}

        {/* Alert segments shaded red */}
        {alertSegments.map((seg, i) => {
          const x1 = xOf(seg.start_sec);
          const x2 = Math.max(x1 + 3, xOf(seg.end_sec));
          return (
            <rect
              key={i}
              x={x1}
              y={pad.top}
              width={x2 - x1}
              height={plotH}
              fill="#ef4444"
              fillOpacity={0.18}
            />
          );
        })}

        {/* Area & Curves */}
        {areaPath && <path d={areaPath} fill="url(#riskFill)" />}
        {rawPath && <path d={rawPath} fill="none" stroke="#64748b" strokeWidth={1} strokeOpacity={0.45} />}
        {smoothPath && <path d={smoothPath} fill="none" stroke="#22d3ee" strokeWidth={2.2} />}

        {/* Threshold line */}
        <line
          x1={pad.left}
          y1={thrY}
          x2={pad.left + plotW}
          y2={thrY}
          stroke="#f59e0b"
          strokeWidth={1.6}
          strokeDasharray="6 4"
        />

        {/* Video playhead */}
        <line
          x1={playheadX}
          y1={pad.top}
          x2={playheadX}
          y2={pad.top + plotH}
          stroke="#f43f5e"
          strokeWidth={2}
        />

        {/* Hover marker */}
        {hoverIdx !== null && timestamps[hoverIdx] !== undefined && (
          <g>
            <circle
              cx={xOf(timestamps[hoverIdx])}
              cy={yOf(smoothProbs[hoverIdx])}
              r={4.5}
              fill="#22d3ee"
              stroke="#0f172a"
              strokeWidth={1.5}
            />
            <rect
              x={Math.min(width - 155, Math.max(pad.left, xOf(timestamps[hoverIdx]) + 8))}
              y={pad.top + 4}
              width={145}
              height={38}
              rx={6}
              fill="#0f172a"
              fillOpacity={0.94}
              stroke="#334155"
            />
            <text
              x={Math.min(width - 147, Math.max(pad.left + 8, xOf(timestamps[hoverIdx]) + 16))}
              y={pad.top + 20}
              fontSize={10.5}
              fill="#e2e8f0"
              fontWeight="600"
            >
              t = {timestamps[hoverIdx].toFixed(2)}s
            </text>
            <text
              x={Math.min(width - 147, Math.max(pad.left + 8, xOf(timestamps[hoverIdx]) + 16))}
              y={pad.top + 35}
              fontSize={10.5}
              fill={smoothProbs[hoverIdx] >= threshold ? "#f87171" : "#38bdf8"}
            >
              Nguy cơ: {(smoothProbs[hoverIdx] * 100).toFixed(1)}%
            </text>
          </g>
        )}

        {/* X ticks */}
        {ticksX.map((t) => (
          <g key={t}>
            <line x1={xOf(t)} y1={pad.top + plotH} x2={xOf(t)} y2={pad.top + plotH + 4} stroke="#475569" />
            <text x={xOf(t)} y={pad.top + plotH + 17} textAnchor="middle" fontSize={10} fill="#94a3b8">
              {t.toFixed(0)}s
            </text>
          </g>
        ))}
      </svg>
    </div>
  );
}
