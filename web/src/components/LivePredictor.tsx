"use client";

import React, { useEffect, useMemo, useRef, useState } from "react";
import {
  AlertTriangle,
  CheckCircle2,
  ChevronDown,
  Download,
  FastForward,
  FileVideo,
  Loader2,
  Play,
  ShieldAlert,
  SlidersHorizontal,
  Upload,
  Volume2,
  VolumeX,
} from "lucide-react";
import RiskTimelineChart from "./RiskTimelineChart";

export interface ModelInfo {
  id: string;
  label: string;
  loss: string;
  calibrated_thresholds: Record<string, number>;
  test_metrics: Record<string, number>;
}

export interface HealthResponse {
  status: string;
  device: string;
  cuda_available: boolean;
  gpu_name: string | null;
  models: ModelInfo[];
}

interface PredictionResponse {
  job_id: string;
  model_id: string;
  model_label: string;
  device: string;
  duration_sec: number;
  source_fps: number;
  sample_fps: number;
  n_sampled_frames: number;
  timestamps: number[];
  raw_probs: number[];
  smooth_probs: number[];
  threshold: number;
  threshold_mode: string;
  alert_triggered: boolean;
  first_alert_time: number | null;
  peak_risk: number;
  peak_risk_time: number;
  alert_segments: { start_sec: number; end_sec: number; peak_risk: number }[];
  inference_time_sec: number;
  ms_per_sampled_frame: number;
  effective_video_fps: number;
  annotated_video_url: string | null;
}

interface LivePredictorProps {
  apiUrl: string;
  health: HealthResponse | null;
}

function playCollisionAlertTone() {
  try {
    const AudioCtx =
      window.AudioContext ||
      (window as unknown as { webkitAudioContext: typeof AudioContext }).webkitAudioContext;
    const ctx = new AudioCtx();
    const now = ctx.currentTime;
    [
      { freq: 880, start: 0, dur: 0.14 },
      { freq: 1175, start: 0.16, dur: 0.18 },
    ].forEach(({ freq, start, dur }) => {
      const osc = ctx.createOscillator();
      const gain = ctx.createGain();
      osc.type = "triangle";
      osc.frequency.setValueAtTime(freq, now + start);
      gain.gain.setValueAtTime(0.001, now + start);
      gain.gain.linearRampToValueAtTime(0.14, now + start + 0.02);
      gain.gain.exponentialRampToValueAtTime(0.001, now + start + dur);
      osc.connect(gain);
      gain.connect(ctx.destination);
      osc.start(now + start);
      osc.stop(now + start + dur + 0.02);
    });
  } catch {
    // Ignore autoplay restriction
  }
}

export default function LivePredictor({ apiUrl, health }: LivePredictorProps) {
  const [selectedFile, setSelectedFile] = useState<File | null>(null);
  const [localPreviewUrl, setLocalPreviewUrl] = useState<string | null>(null);
  const [isDragging, setIsDragging] = useState<boolean>(false);
  const [showAdvanced, setShowAdvanced] = useState<boolean>(false);

  const [modelId, setModelId] = useState<string>("videomae_bce");
  const [thresholdMode, setThresholdMode] = useState<string>("best_f1");
  const [customThreshold, setCustomThreshold] = useState<number>(0.5);
  const [emaAlpha, setEmaAlpha] = useState<number>(0.7);
  const [renderVideo, setRenderVideo] = useState<boolean>(true);
  const [soundEnabled, setSoundEnabled] = useState<boolean>(true);

  const [running, setRunning] = useState<boolean>(false);
  const [elapsedRunSec, setElapsedRunSec] = useState<number>(0);
  const [errorMsg, setErrorMsg] = useState<string | null>(null);
  const [result, setResult] = useState<PredictionResponse | null>(null);

  const videoRef = useRef<HTMLVideoElement | null>(null);
  const [currentTime, setCurrentTime] = useState<number>(0);
  const [isPlaying, setIsPlaying] = useState<boolean>(false);
  const lastBeepRef = useRef<number>(0);

  useEffect(() => {
    if (health?.models.length && !health.models.some((m) => m.id === modelId)) {
      setModelId(health.models[0].id);
    }
  }, [health, modelId]);

  useEffect(() => {
    if (!selectedFile) return;
    const url = URL.createObjectURL(selectedFile);
    setLocalPreviewUrl(url);
    return () => URL.revokeObjectURL(url);
  }, [selectedFile]);

  useEffect(() => {
    if (!running) {
      setElapsedRunSec(0);
      return;
    }
    const t0 = Date.now();
    const timer = setInterval(() => {
      setElapsedRunSec(Math.floor((Date.now() - t0) / 1000));
    }, 500);
    return () => clearInterval(timer);
  }, [running]);

  useEffect(() => {
    if (!isPlaying) return;
    let rafId = 0;
    const tick = () => {
      if (videoRef.current) setCurrentTime(videoRef.current.currentTime);
      rafId = requestAnimationFrame(tick);
    };
    rafId = requestAnimationFrame(tick);
    return () => cancelAnimationFrame(rafId);
  }, [isPlaying]);

  const currentRisk = useMemo(() => {
    if (!result || result.timestamps.length === 0) return 0;
    const ts = result.timestamps;
    let idx = 0;
    for (let i = 0; i < ts.length; i++) {
      if (ts[i] <= currentTime + 0.03) idx = i;
      else break;
    }
    return result.smooth_probs[idx] ?? 0;
  }, [result, currentTime]);

  const activeThreshold = result ? result.threshold : customThreshold;
  const isDangerNow = result !== null && currentRisk >= activeThreshold;
  const isCautionNow = result !== null && !isDangerNow && currentRisk >= activeThreshold * 0.72;

  useEffect(() => {
    if (!soundEnabled || !isDangerNow || !isPlaying) return;
    const now = Date.now();
    if (now - lastBeepRef.current < 900) return;
    lastBeepRef.current = now;
    playCollisionAlertTone();
  }, [isDangerNow, isPlaying, soundEnabled]);

  const loadVideoFile = (f: File | null | undefined) => {
    if (!f) return;
    if (!f.type.startsWith("video/") && !/\.(mp4|mov|avi|mkv|webm)$/i.test(f.name)) {
      setErrorMsg("Chỉ hỗ trợ file video (.mp4, .mov, .avi, .mkv, .webm).");
      return;
    }
    setSelectedFile(f);
    setResult(null);
    setErrorMsg(null);
    setCurrentTime(0);
  };

  const handleAnalyze = async () => {
    if (!selectedFile) return;
    setRunning(true);
    setErrorMsg(null);
    setResult(null);

    try {
      const form = new FormData();
      form.append("file", selectedFile);
      form.append("model_id", modelId);
      form.append("threshold_mode", thresholdMode);
      if (thresholdMode === "custom") {
        form.append("custom_threshold", String(customThreshold));
      }
      form.append("ema_alpha", String(emaAlpha));
      form.append("min_consecutive", "1");
      form.append("render_video", String(renderVideo));

      const res = await fetch(`${apiUrl.replace(/\/$/, "")}/api/predict`, {
        method: "POST",
        body: form,
      });
      if (!res.ok) {
        const errBody = await res.json().catch(() => ({}));
        throw new Error(errBody.detail || `Backend trả về lỗi HTTP ${res.status}`);
      }
      const data: PredictionResponse = await res.json();
      setResult(data);
      setCurrentTime(0);

      if (data.alert_triggered && soundEnabled) playCollisionAlertTone();
      if (videoRef.current) {
        videoRef.current.currentTime = 0;
        videoRef.current.play().catch(() => {});
      }
    } catch (err) {
      setErrorMsg(err instanceof Error ? err.message : "Không kết nối được máy chủ GPU.");
    } finally {
      setRunning(false);
    }
  };

  const handleSeek = (t: number, autoPlay = false) => {
    const safeT = Math.max(0, t);
    setCurrentTime(safeT);
    if (videoRef.current) {
      videoRef.current.currentTime = safeT;
      if (autoPlay) videoRef.current.play().catch(() => {});
    }
  };

  const selectedModelMeta = health?.models.find((m) => m.id === modelId);

  return (
    <div className="grid grid-cols-1 gap-4 lg:grid-cols-12 items-start">
      {/* Left Configuration & Verdict Column */}
      <aside className="space-y-4 lg:col-span-4">
        <div className="rounded-2xl border border-slate-800/90 bg-surface-card p-5 space-y-4">
          <h2 className="text-xs font-bold uppercase tracking-wider text-slate-300">
            Phân tích Sâu &amp; Xuất MP4
          </h2>

          {/* Drag-and-drop Upload */}
          <label
            onDragOver={(e) => {
              e.preventDefault();
              setIsDragging(true);
            }}
            onDragLeave={() => setIsDragging(false)}
            onDrop={(e) => {
              e.preventDefault();
              setIsDragging(false);
              loadVideoFile(e.dataTransfer.files?.[0]);
            }}
            className={`flex cursor-pointer flex-col items-center justify-center rounded-xl border border-dashed p-5 text-center transition-colors ${
              isDragging
                ? "border-cyan-400 bg-cyan-500/10"
                : "border-slate-700 bg-slate-950/60 hover:border-cyan-500/70"
            }`}
          >
            <Upload className="mb-2 h-6 w-6 text-cyan-400" aria-hidden="true" />
            <span className="text-xs font-semibold text-slate-100 break-all">
              {selectedFile ? selectedFile.name : "Kéo thả hoặc bấm chọn video (.mp4)"}
            </span>
            <span className="mt-1 font-mono text-[11px] text-slate-400">
              {selectedFile
                ? `${(selectedFile.size / (1024 * 1024)).toFixed(2)} MB`
                : "Chấm điểm nhân quả theo từng khung hình"}
            </span>
            <input
              type="file"
              accept="video/mp4,video/quicktime,video/webm,video/x-msvideo,.mp4,.mov,.avi,.mkv"
              className="hidden"
              onChange={(e) => loadVideoFile(e.target.files?.[0])}
            />
          </label>

          {/* Model & Operating Point */}
          <div className="space-y-3">
            <div>
              <label htmlFor="deep-model" className="mb-1 block text-xs font-medium text-slate-300">
                Mô hình dự báo
              </label>
              <select
                id="deep-model"
                value={modelId}
                onChange={(e) => setModelId(e.target.value)}
                className="w-full rounded-xl border border-slate-700 bg-slate-950 px-3 py-2.5 text-xs text-slate-100 focus:border-cyan-400 focus:outline-none"
              >
                {health?.models.length ? (
                  health.models.map((m) => (
                    <option key={m.id} value={m.id}>
                      {m.label}
                    </option>
                  ))
                ) : (
                  <>
                    <option value="videomae_bce">VideoMAE-base + BCE (AP 80.5%)</option>
                    <option value="videomae_attn_adalea">VideoMAE + CausalAttn + AdaLEA (Sớm nhất)</option>
                    <option value="baseline_tsm_bce">Causal TSM (ResNet34 — Nhanh)</option>
                    <option value="rq2_best">ConvNeXt + CNN-LSTM + AdaLEA</option>
                    <option value="baseline_cnnlstm">ConvNeXt + CNN-LSTM (BCE)</option>
                  </>
                )}
              </select>
            </div>

            <div>
              <label htmlFor="deep-thr" className="mb-1 block text-xs font-medium text-slate-300">
                Ngưỡng hiệu chuẩn (Validation)
              </label>
              <select
                id="deep-thr"
                value={thresholdMode}
                onChange={(e) => setThresholdMode(e.target.value)}
                className="w-full rounded-xl border border-slate-700 bg-slate-950 px-3 py-2.5 text-xs text-slate-100 focus:border-cyan-400 focus:outline-none"
              >
                <option value="best_f1">
                  Cân bằng — Best-F1
                  {selectedModelMeta?.calibrated_thresholds?.best_f1
                    ? ` (${(selectedModelMeta.calibrated_thresholds.best_f1 * 100).toFixed(1)}%)`
                    : ""}
                </option>
                <option value="fpr10">
                  Ít báo giả — FPR ≤ 10%
                  {selectedModelMeta?.calibrated_thresholds?.fpr10
                    ? ` (${(selectedModelMeta.calibrated_thresholds.fpr10 * 100).toFixed(1)}%)`
                    : ""}
                </option>
                <option value="fpr5">
                  Rất chặt — FPR ≤ 5%
                  {selectedModelMeta?.calibrated_thresholds?.fpr5
                    ? ` (${(selectedModelMeta.calibrated_thresholds.fpr5 * 100).toFixed(1)}%)`
                    : ""}
                </option>
                <option value="custom">Tùy chỉnh thủ công</option>
              </select>
            </div>

            {thresholdMode === "custom" && (
              <div>
                <div className="flex justify-between text-xs text-slate-400">
                  <label htmlFor="custom-thr">Ngưỡng tùy chỉnh</label>
                  <span className="font-mono text-cyan-300">{(customThreshold * 100).toFixed(0)}%</span>
                </div>
                <input
                  id="custom-thr"
                  type="range"
                  min={0.1}
                  max={0.95}
                  step={0.01}
                  value={customThreshold}
                  onChange={(e) => setCustomThreshold(parseFloat(e.target.value))}
                  className="w-full accent-cyan-400"
                />
              </div>
            )}
          </div>

          {/* Progressive Disclosure for EMA & MP4 Toggle */}
          <div className="border-t border-slate-800/80 pt-2.5">
            <button
              type="button"
              onClick={() => setShowAdvanced((v) => !v)}
              aria-expanded={showAdvanced}
              className="flex w-full items-center justify-between py-1 text-xs font-medium text-slate-300 hover:text-white cursor-pointer"
            >
              <span className="inline-flex items-center gap-1.5">
                <SlidersHorizontal className="h-3.5 w-3.5 text-cyan-400" aria-hidden="true" />
                Tùy chọn xuất &amp; làm mượt
              </span>
              <ChevronDown
                className={`h-3.5 w-3.5 text-slate-400 transition-transform duration-150 ${showAdvanced ? "rotate-180" : ""}`}
                aria-hidden="true"
              />
            </button>
            {showAdvanced && (
              <div className="mt-2.5 space-y-2.5 text-xs">
                <div>
                  <div className="flex justify-between text-slate-400">
                    <label htmlFor="ema-alpha">Làm mượt nhân quả (EMA α)</label>
                    <span className="font-mono text-cyan-300">{emaAlpha.toFixed(2)}</span>
                  </div>
                  <input
                    id="ema-alpha"
                    type="range"
                    min={0.3}
                    max={1.0}
                    step={0.05}
                    value={emaAlpha}
                    onChange={(e) => setEmaAlpha(parseFloat(e.target.value))}
                    className="w-full accent-cyan-400"
                  />
                </div>
                <label className="flex items-center gap-2 text-slate-300 cursor-pointer">
                  <input
                    type="checkbox"
                    checked={renderVideo}
                    onChange={(e) => setRenderVideo(e.target.checked)}
                    className="accent-cyan-400"
                  />
                  Xuất kèm video MP4 gắn thanh cảnh báo
                </label>
              </div>
            )}
          </div>

          <button
            type="button"
            onClick={handleAnalyze}
            disabled={!selectedFile || !health || running}
            className="flex h-11 w-full items-center justify-center gap-2 rounded-xl bg-cyan-400 px-4 text-xs font-bold text-slate-950 hover:bg-cyan-300 disabled:cursor-not-allowed disabled:opacity-40 transition-colors cursor-pointer"
          >
            {running ? (
              <>
                <Loader2 className="h-4 w-4 animate-spin" aria-hidden="true" />
                Đang phân tích ({elapsedRunSec}s)...
              </>
            ) : (
              <>
                <Play className="h-4 w-4 fill-current" aria-hidden="true" />
                Phân tích &amp; Phát cảnh báo
              </>
            )}
          </button>

          {errorMsg && (
            <div role="alert" className="rounded-xl border border-red-500/40 bg-red-950/40 p-3 text-xs text-red-200">
              {errorMsg}
            </div>
          )}
        </div>

        {/* Verdict Summary */}
        {result && (
          <div
            className={`rounded-2xl border p-4 space-y-3 ${
              result.alert_triggered
                ? "border-red-500/40 bg-red-950/20"
                : "border-emerald-500/35 bg-emerald-950/15"
            }`}
          >
            <div className="flex items-center justify-between gap-2">
              <span className="text-xs font-bold uppercase tracking-wider text-slate-300">Kết luận</span>
              <span
                className={`inline-flex items-center gap-1.5 rounded-full px-2.5 py-1 text-[11px] font-bold ${
                  result.alert_triggered
                    ? "border border-red-500/40 bg-red-500/20 text-red-200"
                    : "border border-emerald-500/40 bg-emerald-500/15 text-emerald-200"
                }`}
              >
                {result.alert_triggered ? (
                  <>
                    <ShieldAlert className="h-3.5 w-3.5" aria-hidden="true" /> NGUY CƠ VA CHẠM
                  </>
                ) : (
                  <>
                    <CheckCircle2 className="h-3.5 w-3.5" aria-hidden="true" /> AN TOÀN
                  </>
                )}
              </span>
            </div>

            <div className="grid grid-cols-2 gap-2 text-xs">
              <div className="rounded-xl border border-slate-800 bg-slate-950/75 p-3">
                <div className="text-[11px] text-slate-400">Cảnh báo đầu</div>
                <div className="mt-1 font-mono text-base font-bold text-amber-300 tabular-nums">
                  {result.first_alert_time !== null ? `${result.first_alert_time.toFixed(2)}s` : "—"}
                </div>
              </div>
              <div className="rounded-xl border border-slate-800 bg-slate-950/75 p-3">
                <div className="text-[11px] text-slate-400">Đỉnh rủi ro</div>
                <div className="mt-1 font-mono text-base font-bold text-cyan-300 tabular-nums">
                  {(result.peak_risk * 100).toFixed(1)}%
                </div>
              </div>
              <div className="rounded-xl border border-slate-800 bg-slate-950/75 p-3">
                <div className="text-[11px] text-slate-400">Thời gian chạy</div>
                <div className="mt-1 font-mono text-base font-bold text-slate-100 tabular-nums">
                  {result.inference_time_sec.toFixed(1)}s
                </div>
              </div>
              <div className="rounded-xl border border-slate-800 bg-slate-950/75 p-3">
                <div className="text-[11px] text-slate-400">Tốc độ hiệu dụng</div>
                <div className="mt-1 font-mono text-base font-bold text-emerald-300 tabular-nums">
                  {result.effective_video_fps.toFixed(0)} FPS
                </div>
              </div>
            </div>

            {result.first_alert_time !== null && (
              <button
                type="button"
                onClick={() => handleSeek(Math.max(0, result.first_alert_time! - 2.0), true)}
                className="flex h-9 w-full items-center justify-center gap-2 rounded-xl border border-amber-500/40 bg-amber-500/15 px-3 text-xs font-semibold text-amber-200 hover:bg-amber-500/25 transition-colors cursor-pointer"
              >
                <FastForward className="h-3.5 w-3.5" aria-hidden="true" />
                Tua trước mốc cảnh báo 2s ({Math.max(0, result.first_alert_time - 2).toFixed(1)}s)
              </button>
            )}

            {result.annotated_video_url && (
              <a
                href={`${apiUrl.replace(/\/$/, "")}${result.annotated_video_url}`}
                download
                className="flex h-9 w-full items-center justify-center gap-2 rounded-xl border border-cyan-500/40 bg-cyan-500/10 px-3 text-xs font-semibold text-cyan-300 hover:bg-cyan-500/20 transition-colors"
              >
                <Download className="h-3.5 w-3.5" aria-hidden="true" />
                Tải video MP4 đã gắn cảnh báo
              </a>
            )}
          </div>
        )}
      </aside>

      {/* Right Video Player + Risk Timeline */}
      <section className="space-y-4 lg:col-span-8">
        <div className="overflow-hidden rounded-2xl border border-slate-800/90 bg-[#03060d] shadow-2xl shadow-black/50">
          <div className="flex h-12 items-center justify-between gap-2 border-b border-slate-800/80 bg-surface-card px-4">
            <div className="flex items-center gap-3">
              <span
                className={`inline-flex w-32 shrink-0 items-center justify-center gap-1.5 rounded-lg py-1 text-xs font-bold ${
                  isDangerNow
                    ? "bg-red-600 text-white"
                    : isCautionNow
                    ? "bg-amber-400 text-slate-950"
                    : "border border-emerald-500/30 bg-emerald-500/15 text-emerald-300"
                }`}
              >
                {isDangerNow ? (
                  <>
                    <ShieldAlert className="h-3.5 w-3.5" aria-hidden="true" /> NGUY HIỂM
                  </>
                ) : isCautionNow ? (
                  <>
                    <AlertTriangle className="h-3.5 w-3.5" aria-hidden="true" /> CHÚ Ý SỚM
                  </>
                ) : (
                  <>
                    <CheckCircle2 className="h-3.5 w-3.5" aria-hidden="true" /> AN TOÀN
                  </>
                )}
              </span>

              {result && (
                <div className="flex items-center gap-2.5">
                  <div className="h-2 w-28 overflow-hidden rounded-full bg-slate-800">
                    <div
                      className={`h-full rounded-full transition-all duration-100 ${
                        isDangerNow ? "bg-red-500" : isCautionNow ? "bg-amber-400" : "bg-cyan-400"
                      }`}
                      style={{ width: `${Math.min(100, currentRisk * 100)}%` }}
                    />
                  </div>
                  <span className="font-mono text-xs tabular-nums text-slate-200">
                    <strong className={isDangerNow ? "text-red-400" : "text-cyan-300"}>
                      {(currentRisk * 100).toFixed(1)}%
                    </strong>
                    <span className="text-slate-500"> / {(activeThreshold * 100).toFixed(0)}%</span>
                  </span>
                </div>
              )}
            </div>

            <button
              type="button"
              onClick={() => setSoundEnabled((s) => !s)}
              aria-label={soundEnabled ? "Tắt âm thanh cảnh báo" : "Bật âm thanh cảnh báo"}
              className="inline-flex h-7 items-center gap-1.5 rounded-lg border border-slate-800 bg-slate-900 px-2.5 text-xs font-medium text-slate-200 hover:bg-slate-800 transition-colors cursor-pointer"
            >
              {soundEnabled ? (
                <Volume2 className="h-3.5 w-3.5 text-cyan-400" aria-hidden="true" />
              ) : (
                <VolumeX className="h-3.5 w-3.5 text-slate-500" aria-hidden="true" />
              )}
              <span className="hidden sm:inline">{soundEnabled ? "Còi bật" : "Còi tắt"}</span>
            </button>
          </div>

          <div className="relative aspect-video w-full bg-[#03060d] flex items-center justify-center">
            {localPreviewUrl ? (
              <>
                <video
                  ref={videoRef}
                  src={localPreviewUrl}
                  controls
                  onPlay={() => setIsPlaying(true)}
                  onPause={() => setIsPlaying(false)}
                  onEnded={() => setIsPlaying(false)}
                  onTimeUpdate={(e) => setCurrentTime(e.currentTarget.currentTime)}
                  className="h-full w-full object-contain"
                />
                {isDangerNow && (
                  <div className="pointer-events-none absolute top-3 left-3 flex items-center gap-2 rounded-lg border-l-4 border-l-red-500 bg-slate-950/88 px-3.5 py-1.5 text-xs font-semibold text-red-100 backdrop-blur-md shadow-lg">
                    <ShieldAlert className="h-4 w-4 shrink-0 text-red-400" aria-hidden="true" />
                    <span>Nguy cơ va chạm ({(currentRisk * 100).toFixed(0)}%)</span>
                  </div>
                )}
              </>
            ) : (
              <div className="flex flex-col items-center gap-2.5 p-8 text-center text-slate-400 max-w-sm">
                <FileVideo className="h-10 w-10 text-slate-700" aria-hidden="true" />
                <p className="text-sm font-medium text-slate-300">
                  Chọn video ở cột trái rồi bấm &ldquo;Phân tích &amp; Phát cảnh báo&rdquo;
                </p>
                <p className="text-xs text-slate-500">
                  Chế độ này chạy trọn vẹn VideoMAE (80.5% AP) và xuất video MP4 kèm đồ thị rủi ro tương tác.
                </p>
              </div>
            )}
          </div>
        </div>

        {result && (
          <RiskTimelineChart
            timestamps={result.timestamps}
            rawProbs={result.raw_probs}
            smoothProbs={result.smooth_probs}
            threshold={result.threshold}
            currentTime={currentTime}
            duration={result.duration_sec}
            alertSegments={result.alert_segments}
            onSeek={(t) => handleSeek(t, false)}
          />
        )}

        {result && result.alert_segments.length > 0 && (
          <div className="rounded-2xl border border-slate-800/90 bg-surface-card p-4">
            <h3 className="mb-2 text-xs font-semibold uppercase tracking-wider text-slate-400">
              Khoảng vượt ngưỡng (bấm để tua tới)
            </h3>
            <div className="flex flex-wrap gap-2">
              {result.alert_segments.map((seg, idx) => (
                <button
                  key={idx}
                  type="button"
                  onClick={() => handleSeek(Math.max(0, seg.start_sec - 1.5), true)}
                  className="rounded-lg border border-red-500/35 bg-red-500/10 px-3 py-1.5 font-mono text-xs text-red-200 hover:bg-red-500/20 transition-colors cursor-pointer"
                >
                  #{idx + 1} · {seg.start_sec.toFixed(1)}s → {seg.end_sec.toFixed(1)}s ({(seg.peak_risk * 100).toFixed(0)}%)
                </button>
              ))}
            </div>
          </div>
        )}
      </section>
    </div>
  );
}
