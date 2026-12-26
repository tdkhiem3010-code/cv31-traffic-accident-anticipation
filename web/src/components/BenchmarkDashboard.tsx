"use client";

import React from "react";
import { Award, Clock, Radar, ShieldCheck } from "lucide-react";
import benchmarksData from "@/data/benchmarks.json";
import NexarCaseExplorer from "./NexarCaseExplorer";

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

interface AblationRow {
  method: string;
  ap_overall_mean: number;
  ap_overall_std: number;
  map_horizons_mean: number;
  map_horizons_std: number;
  ap_05_mean: number;
  ap_10_mean: number;
  ap_15_mean: number;
  ap_20_mean: number;
  mtta_mean: number;
  mtta_std: number;
  tta_r80_mean: number;
  fpr_r80_mean: number;
}

interface ExternalTestRow {
  model_id: string;
  model_label: string;
  device: string;
  threshold_mode: string;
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

interface Level2Section {
  hardware_latency_ms: number;
  hardware_fps: number;
  selected_checkpoint: string;
  runs_3seed: Level2RunRow[];
}

export default function BenchmarkDashboard() {
  const eda = benchmarksData.eda;
  const rq1 = benchmarksData.rq1_baselines as BaselineRow[];
  const rq2 = benchmarksData.rq2_ablation as AblationRow[];
  const l2 = (benchmarksData as unknown as { level2_fusion?: Level2Section }).level2_fusion;
  const ext = (benchmarksData.external_test as ExternalTestRow[] | null) ?? [];

  const bestRq1Ap = Math.max(...rq1.map((r) => r.ap_overall), 0);
  const bestRq1Map4h = Math.max(...rq1.map((r) => r.map_horizons), 0);
  const bestRq1Ap20 = Math.max(...rq1.map((r) => r.ap_20), 0);
  const bestRq1Fpr = Math.min(...rq1.map((r) => r.fpr_r80), 1);

  const bestRq2Ap = Math.max(...rq2.map((r) => r.ap_overall_mean), 0);
  const bestRq2Mtta = Math.max(...rq2.map((r) => r.mtta_mean), 0);

  const bestExtAp = ext.length ? Math.max(...ext.map((r) => r.AP)) : 0;
  const bestExtF1 = ext.length ? Math.max(...ext.map((r) => r.F1)) : 0;

  return (
    <div className="space-y-5">
      {/* Executive KPI Summary Strip */}
      <section className="grid grid-cols-1 gap-3 sm:grid-cols-2 xl:grid-cols-4">
        <div className="rounded-2xl border border-cyan-500/35 bg-surface-card p-4">
          <div className="flex items-center justify-between text-xs text-slate-400">
            <span>AP cao nhất (Nexar Test)</span>
            <Award className="h-4 w-4 text-cyan-400" aria-hidden="true" />
          </div>
          <div className="mt-2 font-mono text-2xl font-bold tracking-tight text-cyan-300 tabular-nums">
            {(bestRq1Ap * 100).toFixed(2)}%
          </div>
          <p className="mt-1 text-xs text-slate-400">
            Mức 2 Fusion · FPR@R80 chỉ <strong className="font-mono text-emerald-400">{(bestRq1Fpr * 100).toFixed(1)}%</strong>
          </p>
        </div>

        <div className="rounded-2xl border border-slate-800/90 bg-surface-card p-4">
          <div className="flex items-center justify-between text-xs text-slate-400">
            <span>Dự báo sớm AP@2.0s</span>
            <Clock className="h-4 w-4 text-amber-400" aria-hidden="true" />
          </div>
          <div className="mt-2 font-mono text-2xl font-bold tracking-tight text-amber-300 tabular-nums">
            {(bestRq1Ap20 * 100).toFixed(2)}%
          </div>
          <p className="mt-1 text-xs text-slate-400">
            +7.65% so với VideoMAE · mTTA <strong className="font-mono text-cyan-300">2.46s</strong> (gấp 2×)
          </p>
        </div>

        <div className="rounded-2xl border border-slate-800/90 bg-surface-card p-4">
          <div className="flex items-center justify-between text-xs text-slate-400">
            <span>ADAS Mức 2 (RTX 2060)</span>
            <Radar className="h-4 w-4 text-emerald-400" aria-hidden="true" />
          </div>
          <div className="mt-2 font-mono text-2xl font-bold tracking-tight text-emerald-300 tabular-nums">
            {l2 ? `${l2.hardware_latency_ms.toFixed(1)} ms` : "53.8 ms"}
          </div>
          <p className="mt-1 text-xs text-slate-400">
            YOLO11m-896 + Quét xa 140m + AI Fusion v2 ({l2 ? `${l2.hardware_fps.toFixed(1)}` : "18.6"} FPS)
          </p>
        </div>

        <div className="rounded-2xl border border-slate-800/90 bg-surface-card p-4">
          <div className="flex items-center justify-between text-xs text-slate-400">
            <span>Chống rò rỉ dữ liệu</span>
            <ShieldCheck className="h-4 w-4 text-cyan-400" aria-hidden="true" />
          </div>
          <div className="mt-2 font-mono text-2xl font-bold tracking-tight text-slate-50 tabular-nums">
            {eda.max_clip_end_minus_event_sec.toFixed(2)}s
          </div>
          <p className="mt-1 text-xs text-slate-400">
            Nexar {eda.total_videos.toLocaleString()} video · Length AUC{" "}
            <strong className="font-mono text-slate-200">{eda.splits.test.length_auc.toFixed(3)}</strong>
          </p>
        </div>
      </section>

      {/* RQ1 + Level 2 Comparison Table */}
      <section className="rounded-2xl border border-slate-800/90 bg-surface-card p-5">
        <div className="mb-3 flex flex-wrap items-baseline justify-between gap-2">
          <h2 className="text-sm font-bold text-slate-100">
            RQ1 &amp; Đề xuất Mức 2 — So sánh toàn bộ mô hình (Nexar Test, N = 225)
          </h2>
          <span className="font-mono text-[11px] text-slate-400">
            Split cố định theo Video ID (seed=42, t &le; t_event - 0.05s)
          </span>
        </div>

        <div className="overflow-x-auto">
          <table className="w-full text-left text-xs">
            <thead className="border-b border-slate-800 text-[11px] uppercase tracking-wider text-slate-400">
              <tr>
                <th className="py-2.5 pr-4 font-semibold">Mô hình</th>
                <th className="py-2.5 px-2.5 font-semibold">AP Tổng</th>
                <th className="py-2.5 px-2.5 font-semibold">mAP 4H</th>
                <th className="py-2.5 px-2 font-semibold">AP@0.5s</th>
                <th className="py-2.5 px-2 font-semibold">AP@1.0s</th>
                <th className="py-2.5 px-2 font-semibold">AP@1.5s</th>
                <th className="py-2.5 px-2 font-semibold">AP@2.0s</th>
                <th className="py-2.5 px-2.5 font-semibold">mTTA</th>
                <th className="py-2.5 pl-2.5 font-semibold">FPR@R80</th>
              </tr>
            </thead>
            <tbody className="divide-y divide-slate-800/60 font-mono tabular-nums">
              {rq1.map((r, i) => {
                const isProposed = r.method.startsWith("Đề xuất Mức 2");
                return (
                  <tr
                    key={i}
                    className={`transition-colors ${
                      isProposed ? "bg-cyan-500/[0.05] hover:bg-cyan-500/[0.09]" : "hover:bg-slate-800/35"
                    }`}
                  >
                    <td className={`py-2.5 pr-4 font-sans font-medium ${isProposed ? "text-cyan-200" : "text-slate-100"}`}>
                      {r.method}
                    </td>
                    <td className={`py-2.5 px-2.5 font-semibold ${Math.abs(r.ap_overall - bestRq1Ap) < 1e-4 ? "text-cyan-300" : "text-slate-200"}`}>
                      {(r.ap_overall * 100).toFixed(2)}%
                    </td>
                    <td className={`py-2.5 px-2.5 ${Math.abs(r.map_horizons - bestRq1Map4h) < 1e-4 ? "font-semibold text-cyan-300" : "text-slate-200"}`}>
                      {(r.map_horizons * 100).toFixed(2)}%
                    </td>
                    <td className="py-2.5 px-2 text-slate-300">{(r.ap_05 * 100).toFixed(2)}%</td>
                    <td className="py-2.5 px-2 text-slate-300">{(r.ap_10 * 100).toFixed(2)}%</td>
                    <td className="py-2.5 px-2 text-slate-300">{(r.ap_15 * 100).toFixed(2)}%</td>
                    <td className={`py-2.5 px-2 ${Math.abs(r.ap_20 - bestRq1Ap20) < 1e-4 ? "font-semibold text-emerald-300" : "text-slate-300"}`}>
                      {(r.ap_20 * 100).toFixed(2)}%
                    </td>
                    <td className="py-2.5 px-2.5 text-amber-300">{r.mtta.toFixed(2)}s</td>
                    <td className={`py-2.5 pl-2.5 ${Math.abs(r.fpr_r80 - bestRq1Fpr) < 1e-4 ? "font-semibold text-emerald-300" : "text-slate-300"}`}>
                      {(r.fpr_r80 * 100).toFixed(1)}%
                    </td>
                  </tr>
                );
              })}
            </tbody>
          </table>
        </div>
      </section>

      {/* Level 2 Physics + Vision 3-Seed Ablation */}
      {l2 && (
        <section className="rounded-2xl border border-cyan-500/25 bg-surface-card p-5">
          <div className="mb-3 flex flex-wrap items-baseline justify-between gap-2">
            <h2 className="text-sm font-bold text-cyan-200">
              Đề xuất Mức 2 — Đối chứng Vật lý (40-D) &amp; Hợp nhất Thị giác TSM (Mean ± SD, 3 seeds)
            </h2>
            <span className="font-mono text-[11px] text-slate-400">
              Hard-Negative Focal + Ranking + Aux · {l2.selected_checkpoint}
            </span>
          </div>

          <div className="overflow-x-auto">
            <table className="w-full text-left text-xs">
              <thead className="border-b border-slate-800 text-[11px] uppercase tracking-wider text-slate-400">
                <tr>
                  <th className="py-2.5 pr-4 font-semibold">Cấu hình Mức 2</th>
                  <th className="py-2.5 px-2.5 font-semibold">AP Tổng</th>
                  <th className="py-2.5 px-2.5 font-semibold">mAP 4H</th>
                  <th className="py-2.5 px-2 font-semibold">AP@0.5s</th>
                  <th className="py-2.5 px-2 font-semibold">AP@1.0s</th>
                  <th className="py-2.5 px-2 font-semibold">AP@2.0s</th>
                  <th className="py-2.5 px-2.5 font-semibold">mTTA</th>
                  <th className="py-2.5 px-2.5 font-semibold">FPR@R80</th>
                  <th className="py-2.5 pl-2.5 font-semibold">FPR (τ₁₀)</th>
                </tr>
              </thead>
              <tbody className="divide-y divide-slate-800/60 font-mono tabular-nums">
                {l2.runs_3seed.map((r, i) => (
                  <tr key={i} className="hover:bg-slate-800/35 transition-colors">
                    <td className="py-2.5 pr-4 font-sans font-medium text-slate-100">{r.method}</td>
                    <td className={`py-2.5 px-2.5 font-semibold ${i === 2 ? "text-cyan-300" : "text-slate-200"}`}>
                      {(r.ap_overall_mean * 100).toFixed(2)} ± {(r.ap_overall_std * 100).toFixed(2)}%
                    </td>
                    <td className="py-2.5 px-2.5 text-slate-200">
                      {(r.map_horizons_mean * 100).toFixed(2)} ± {(r.map_horizons_std * 100).toFixed(2)}%
                    </td>
                    <td className="py-2.5 px-2 text-slate-300">{(r.ap_05_mean * 100).toFixed(2)}%</td>
                    <td className="py-2.5 px-2 text-slate-300">{(r.ap_10_mean * 100).toFixed(2)}%</td>
                    <td className={`py-2.5 px-2 ${i === 2 ? "font-semibold text-emerald-300" : "text-slate-300"}`}>
                      {(r.ap_20_mean * 100).toFixed(2)}%
                    </td>
                    <td className="py-2.5 px-2.5 text-amber-300">
                      {r.mtta_mean.toFixed(2)} ± {r.mtta_std.toFixed(2)}s
                    </td>
                    <td className="py-2.5 px-2.5 text-emerald-300">{(r.fpr_r80_mean * 100).toFixed(1)}%</td>
                    <td className="py-2.5 pl-2.5 text-slate-300">{(r.fpr10_actual_fpr * 100).toFixed(1)}%</td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        </section>
      )}

      {/* RQ2 Ablation Table */}
      <section className="rounded-2xl border border-slate-800/90 bg-surface-card p-5">
        <div className="mb-3 flex flex-wrap items-baseline justify-between gap-2">
          <h2 className="text-sm font-bold text-slate-100">
            RQ2 — Đối chứng hàm mất mát &amp; Causal Temporal Attention (Mean ± SD, 3 seeds)
          </h2>
          <span className="font-mono text-[11px] text-slate-400">
            Backbone cố định: ConvNeXt-Tiny
          </span>
        </div>

        <div className="overflow-x-auto">
          <table className="w-full text-left text-xs">
            <thead className="border-b border-slate-800 text-[11px] uppercase tracking-wider text-slate-400">
              <tr>
                <th className="py-2.5 pr-4 font-semibold">Cấu hình</th>
                <th className="py-2.5 px-2.5 font-semibold">AP Tổng</th>
                <th className="py-2.5 px-2.5 font-semibold">mAP 4H</th>
                <th className="py-2.5 px-2 font-semibold">AP@0.5s</th>
                <th className="py-2.5 px-2 font-semibold">AP@1.0s</th>
                <th className="py-2.5 px-2 font-semibold">AP@2.0s</th>
                <th className="py-2.5 px-2.5 font-semibold">mTTA</th>
                <th className="py-2.5 pl-2.5 font-semibold">FPR@R80</th>
              </tr>
            </thead>
            <tbody className="divide-y divide-slate-800/60 font-mono tabular-nums">
              {rq2.map((r, i) => (
                <tr key={i} className="hover:bg-slate-800/35 transition-colors">
                  <td className="py-2.5 pr-4 font-sans font-medium text-slate-100">{r.method}</td>
                  <td className={`py-2.5 px-2.5 ${Math.abs(r.ap_overall_mean - bestRq2Ap) < 1e-4 ? "font-semibold text-cyan-300" : "text-slate-200"}`}>
                    {(r.ap_overall_mean * 100).toFixed(2)} ± {(r.ap_overall_std * 100).toFixed(2)}%
                  </td>
                  <td className="py-2.5 px-2.5 text-slate-300">
                    {(r.map_horizons_mean * 100).toFixed(2)} ± {(r.map_horizons_std * 100).toFixed(2)}%
                  </td>
                  <td className="py-2.5 px-2 text-slate-300">{(r.ap_05_mean * 100).toFixed(2)}%</td>
                  <td className="py-2.5 px-2 text-slate-300">{(r.ap_10_mean * 100).toFixed(2)}%</td>
                  <td className="py-2.5 px-2 text-slate-300">{(r.ap_20_mean * 100).toFixed(2)}%</td>
                  <td className={`py-2.5 px-2.5 ${Math.abs(r.mtta_mean - bestRq2Mtta) < 1e-4 ? "font-semibold text-amber-300" : "text-slate-200"}`}>
                    {r.mtta_mean.toFixed(2)} ± {r.mtta_std.toFixed(2)}s
                  </td>
                  <td className="py-2.5 pl-2.5 text-slate-300">{(r.fpr_r80_mean * 100).toFixed(1)}%</td>
                </tr>
              ))}
            </tbody>
          </table>
        </div>
      </section>

      {/* Cross-Domain External Test & RTX 2060 Latency Table */}
      {ext.length > 0 && (
        <section className="rounded-2xl border border-slate-800/90 bg-surface-card p-5">
          <div className="mb-3 flex flex-wrap items-baseline justify-between gap-2">
            <h2 className="text-sm font-bold text-slate-100">
              Kiểm chứng Cross-Domain (13 video thực tế niêm phong) &amp; Độ trễ RTX 2060
            </h2>
            <span className="font-mono text-[11px] text-slate-400">
              {ext[0].n_accident} tai nạn · {ext[0].n_normal} bình thường · đánh giá 1 lần đóng băng
            </span>
          </div>

          <div className="overflow-x-auto">
            <table className="w-full text-left text-xs">
              <thead className="border-b border-slate-800 text-[11px] uppercase tracking-wider text-slate-400">
                <tr>
                  <th className="py-2.5 pr-4 font-semibold">Mô hình / Hệ thống</th>
                  <th className="py-2.5 px-2.5 font-semibold">AP</th>
                  <th className="py-2.5 px-2.5 font-semibold">AUC</th>
                  <th className="py-2.5 px-2.5 font-semibold">Acc</th>
                  <th className="py-2.5 px-2.5 font-semibold">Recall</th>
                  <th className="py-2.5 px-2.5 font-semibold">FPR</th>
                  <th className="py-2.5 px-2.5 font-semibold">F1</th>
                  <th className="py-2.5 pl-2.5 font-semibold">Tốc độ (RTX 2060)</th>
                </tr>
              </thead>
              <tbody className="divide-y divide-slate-800/60 font-mono tabular-nums">
                {ext.map((r) => (
                  <tr key={r.model_id} className="hover:bg-slate-800/35 transition-colors">
                    <td className="py-2.5 pr-4 font-sans font-medium text-slate-100">{r.model_label}</td>
                    <td className={`py-2.5 px-2.5 ${Math.abs(r.AP - bestExtAp) < 1e-4 ? "font-semibold text-cyan-300" : "text-slate-200"}`}>
                      {(r.AP * 100).toFixed(1)}%
                    </td>
                    <td className="py-2.5 px-2.5 text-slate-300">{(r.ROC_AUC * 100).toFixed(1)}%</td>
                    <td className="py-2.5 px-2.5 text-slate-300">{(r.Accuracy * 100).toFixed(1)}%</td>
                    <td className={`py-2.5 px-2.5 ${r.Recall >= 0.99 ? "font-semibold text-emerald-300" : "text-slate-300"}`}>
                      {(r.Recall * 100).toFixed(1)}%
                    </td>
                    <td className={`py-2.5 px-2.5 ${r.FPR === 0 ? "font-semibold text-emerald-300" : "text-amber-300"}`}>
                      {(r.FPR * 100).toFixed(1)}%
                    </td>
                    <td className={`py-2.5 px-2.5 ${Math.abs(r.F1 - bestExtF1) < 1e-4 ? "font-semibold text-cyan-300" : "text-slate-200"}`}>
                      {(r.F1 * 100).toFixed(1)}%
                    </td>
                    <td className="py-2.5 pl-2.5 text-slate-300">
                      {r.mean_ms_per_frame.toFixed(1)} ms ({r.mean_effective_fps.toFixed(0)} FPS)
                    </td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        </section>
      )}

      {/* Interactive Nexar Test Trajectory Explorer */}
      <NexarCaseExplorer />
    </div>
  );
}
