"use client";

import React from "react";
import { BarChart3, CheckCircle2, Clock, ShieldCheck } from "lucide-react";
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

export default function BenchmarkDashboard() {
  const eda = benchmarksData.eda;
  const rq1 = benchmarksData.rq1_baselines as BaselineRow[];
  const rq2 = benchmarksData.rq2_ablation as AblationRow[];
  const ext = (benchmarksData.external_test as ExternalTestRow[] | null) ?? [];

  return (
    <div className="space-y-6">
      {/* Anti-Leakage & Dataset Audit Cards */}
      <div className="grid grid-cols-1 gap-4 md:grid-cols-4">
        <div className="rounded-2xl border border-slate-800 bg-slate-900/70 p-4">
          <div className="flex items-center gap-2 text-xs text-slate-400">
            <BarChart3 className="h-4 w-4 text-cyan-400" />
            Quy mô Nexar Train
          </div>
          <div className="mt-2 text-2xl font-bold text-slate-100">
            {eda.total_videos.toLocaleString()} <span className="text-sm font-normal text-slate-400">video</span>
          </div>
          <div className="mt-1 text-xs text-emerald-400">
            Cân bằng 50/50 ({eda.n_positive} va chạm / {eda.n_negative} bình thường)
          </div>
        </div>

        <div className="rounded-2xl border border-slate-800 bg-slate-900/70 p-4">
          <div className="flex items-center gap-2 text-xs text-slate-400">
            <ShieldCheck className="h-4 w-4 text-emerald-400" />
            Chống lộ frame tương lai
          </div>
          <div className="mt-2 text-2xl font-bold text-emerald-300">
            {eda.max_clip_end_minus_event_sec.toFixed(2)}s
          </div>
          <div className="mt-1 text-xs text-slate-400">
            max(t_clip − t_event) &lt; 0 trên 750/750 video
          </div>
        </div>

        <div className="rounded-2xl border border-slate-800 bg-slate-900/70 p-4">
          <div className="flex items-center gap-2 text-xs text-slate-400">
            <CheckCircle2 className="h-4 w-4 text-cyan-400" />
            Kiểm chứng độ dài clip
          </div>
          <div className="mt-2 text-2xl font-bold text-slate-100">
            AUC {eda.splits.test.length_auc.toFixed(3)}
          </div>
          <div className="mt-1 text-xs text-slate-400">
            Train {eda.splits.train.length_auc.toFixed(3)} · Val {eda.splits.val.length_auc.toFixed(3)} (không rò rỉ độ dài)
          </div>
        </div>

        <div className="rounded-2xl border border-slate-800 bg-slate-900/70 p-4">
          <div className="flex items-center gap-2 text-xs text-slate-400">
            <Clock className="h-4 w-4 text-amber-400" />
            Lead Time (event − alert)
          </div>
          <div className="mt-2 text-2xl font-bold text-amber-300">
            {eda.lead_time_sec.median.toFixed(2)}s
          </div>
          <div className="mt-1 text-xs text-slate-400">
            Trung vị (min {eda.lead_time_sec.min.toFixed(2)}s · max {eda.lead_time_sec.max.toFixed(2)}s)
          </div>
        </div>
      </div>

      {/* RQ1 Table */}
      <div className="rounded-2xl border border-slate-800 bg-slate-900/60 p-5">
        <div className="mb-3 flex flex-wrap items-center justify-between gap-2">
          <div>
            <h2 className="text-base font-semibold text-slate-100">
              RQ1 — So sánh 3 Baseline (CNN-LSTM, Causal TSM, VideoMAE) trên tập Test cố định (225 video)
            </h2>
            <p className="text-xs text-slate-400">
              Cùng file chia split.csv (seed=42), cùng cửa sổ nhân quả không nhìn khung hình sau va chạm.
            </p>
          </div>
        </div>

        {rq1.length === 0 ? (
          <div className="rounded-xl border border-dashed border-slate-700 bg-slate-950/60 p-6 text-center text-xs text-slate-400">
            Đang huấn luyện các mô hình trên Kaggle GPU (Notebook 02, 03, 04). Sau khi hoàn tất, bảng số liệu thật sẽ tự động cập nhật tại đây.
          </div>
        ) : (
          <div className="overflow-x-auto">
            <table className="w-full text-left text-xs">
              <thead className="border-b border-slate-800 text-slate-400">
                <tr>
                  <th className="py-2.5 pr-4">Mô hình</th>
                  <th className="py-2.5 px-2">AP Tổng</th>
                  <th className="py-2.5 px-2">mAP (4H)</th>
                  <th className="py-2.5 px-2">AP@0.5s</th>
                  <th className="py-2.5 px-2">AP@1.0s</th>
                  <th className="py-2.5 px-2">AP@1.5s</th>
                  <th className="py-2.5 px-2">AP@2.0s</th>
                  <th className="py-2.5 px-2">mTTA (s)</th>
                  <th className="py-2.5 px-2">TTA@R80</th>
                  <th className="py-2.5 pl-2">FPR@R80</th>
                </tr>
              </thead>
              <tbody className="divide-y divide-slate-800/70 font-mono">
                {rq1.map((r, i) => (
                  <tr key={i} className="hover:bg-slate-800/40">
                    <td className="py-2.5 pr-4 font-sans font-medium text-slate-100">{r.method}</td>
                    <td className="py-2.5 px-2 text-cyan-300 font-semibold">{(r.ap_overall * 100).toFixed(2)}%</td>
                    <td className="py-2.5 px-2 text-emerald-300">{(r.map_horizons * 100).toFixed(2)}%</td>
                    <td className="py-2.5 px-2">{(r.ap_05 * 100).toFixed(2)}%</td>
                    <td className="py-2.5 px-2">{(r.ap_10 * 100).toFixed(2)}%</td>
                    <td className="py-2.5 px-2">{(r.ap_15 * 100).toFixed(2)}%</td>
                    <td className="py-2.5 px-2">{(r.ap_20 * 100).toFixed(2)}%</td>
                    <td className="py-2.5 px-2 text-amber-300">{r.mtta.toFixed(3)}s</td>
                    <td className="py-2.5 px-2">{r.tta_r80.toFixed(3)}s</td>
                    <td className="py-2.5 pl-2">{(r.fpr_r80 * 100).toFixed(1)}%</td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        )}
      </div>

      {/* RQ2 Ablation Table */}
      <div className="rounded-2xl border border-slate-800 bg-slate-900/60 p-5">
        <div className="mb-3">
          <h2 className="text-base font-semibold text-slate-100">
            RQ2 — Đối chứng hàm mất mát (BCE / ExpLoss / AdaLEA) &amp; Causal Temporal Attention (Mean ± SD qua 3 seed)
          </h2>
          <p className="text-xs text-slate-400">
            Kiểm soát cố định backbone ConvNeXt-Tiny, cùng split.csv và cùng ngân sách huấn luyện.
          </p>
        </div>

        {rq2.length === 0 ? (
          <div className="rounded-xl border border-dashed border-slate-700 bg-slate-950/60 p-6 text-center text-xs text-slate-400">
            Đang chờ kết quả từ Notebook 02 (`cv31-02-cnnlstm-rq2-ablation`) trên Kaggle GPU...
          </div>
        ) : (
          <div className="overflow-x-auto">
            <table className="w-full text-left text-xs">
              <thead className="border-b border-slate-800 text-slate-400">
                <tr>
                  <th className="py-2.5 pr-4">Cấu hình đối chứng</th>
                  <th className="py-2.5 px-2">AP Tổng</th>
                  <th className="py-2.5 px-2">mAP (4H)</th>
                  <th className="py-2.5 px-2">AP@0.5s</th>
                  <th className="py-2.5 px-2">AP@1.0s</th>
                  <th className="py-2.5 px-2">AP@1.5s</th>
                  <th className="py-2.5 px-2">AP@2.0s</th>
                  <th className="py-2.5 px-2">mTTA (s)</th>
                  <th className="py-2.5 px-2">TTA@R80</th>
                  <th className="py-2.5 pl-2">FPR@R80</th>
                </tr>
              </thead>
              <tbody className="divide-y divide-slate-800/70 font-mono">
                {rq2.map((r, i) => (
                  <tr key={i} className="hover:bg-slate-800/40">
                    <td className="py-2.5 pr-4 font-sans font-medium text-slate-100">{r.method}</td>
                    <td className="py-2.5 px-2 text-cyan-300 font-semibold">
                      {(r.ap_overall_mean * 100).toFixed(2)} ± {(r.ap_overall_std * 100).toFixed(2)}%
                    </td>
                    <td className="py-2.5 px-2 text-emerald-300">
                      {(r.map_horizons_mean * 100).toFixed(2)} ± {(r.map_horizons_std * 100).toFixed(2)}%
                    </td>
                    <td className="py-2.5 px-2">{(r.ap_05_mean * 100).toFixed(2)}%</td>
                    <td className="py-2.5 px-2">{(r.ap_10_mean * 100).toFixed(2)}%</td>
                    <td className="py-2.5 px-2">{(r.ap_15_mean * 100).toFixed(2)}%</td>
                    <td className="py-2.5 px-2">{(r.ap_20_mean * 100).toFixed(2)}%</td>
                    <td className="py-2.5 px-2 text-amber-300">
                      {r.mtta_mean.toFixed(3)} ± {r.mtta_std.toFixed(3)}s
                    </td>
                    <td className="py-2.5 px-2">{r.tta_r80_mean.toFixed(3)}s</td>
                    <td className="py-2.5 pl-2">{(r.fpr_r80_mean * 100).toFixed(1)}%</td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        )}
      </div>
      {/* Cross-Domain External Test & RTX 2060 Latency Table */}
      {ext.length > 0 && (
        <div className="rounded-2xl border border-slate-800 bg-slate-900/60 p-5">
          <div className="mb-3">
            <h2 className="text-base font-semibold text-slate-100">
              Kiểm chứng Cross-Domain (13 video ngoài phân phối niêm phong) &amp; Tốc độ thực trên RTX 2060
            </h2>
            <p className="text-xs text-slate-400">
              Đánh giá 1 lần duy nhất sau khi đóng băng mô hình &amp; ngưỡng Validation ({ext[0].n_accident} tai nạn / {ext[0].n_normal} bình thường).
            </p>
          </div>
          <div className="overflow-x-auto">
            <table className="w-full text-left text-xs">
              <thead className="border-b border-slate-800 text-slate-400">
                <tr>
                  <th className="py-2.5 pr-4">Mô hình / Hệ thống</th>
                  <th className="py-2.5 px-2">AP</th>
                  <th className="py-2.5 px-2">AUC</th>
                  <th className="py-2.5 px-2">Acc</th>
                  <th className="py-2.5 px-2">Recall</th>
                  <th className="py-2.5 px-2">FPR</th>
                  <th className="py-2.5 px-2">F1</th>
                  <th className="py-2.5 px-2">Độ trễ</th>
                  <th className="py-2.5 pl-2">Tốc độ</th>
                </tr>
              </thead>
              <tbody className="divide-y divide-slate-800/70 font-mono">
                {ext.map((r) => (
                  <tr key={r.model_id} className="hover:bg-slate-800/40">
                    <td className="py-2.5 pr-4 font-sans font-medium text-slate-100">{r.model_label}</td>
                    <td className="py-2.5 px-2 text-cyan-300 font-semibold">{(r.AP * 100).toFixed(1)}%</td>
                    <td className="py-2.5 px-2">{(r.ROC_AUC * 100).toFixed(1)}%</td>
                    <td className="py-2.5 px-2">{(r.Accuracy * 100).toFixed(1)}%</td>
                    <td className="py-2.5 px-2 text-emerald-300">{(r.Recall * 100).toFixed(1)}%</td>
                    <td className="py-2.5 px-2 text-amber-300">{(r.FPR * 100).toFixed(1)}%</td>
                    <td className="py-2.5 px-2">{(r.F1 * 100).toFixed(1)}%</td>
                    <td className="py-2.5 px-2">{r.mean_ms_per_frame.toFixed(1)} ms</td>
                    <td className="py-2.5 pl-2 text-cyan-300">{r.mean_effective_fps.toFixed(1)} FPS</td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        </div>
      )}

      {/* Interactive Nexar Test Trajectory Explorer (works offline on Vercel) */}
      <NexarCaseExplorer />
    </div>
  );
}
