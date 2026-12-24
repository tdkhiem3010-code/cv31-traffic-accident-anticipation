"use client";

import React, { useEffect, useMemo, useRef, useState } from "react";
import {
  AlertTriangle,
  CheckCircle2,
  Cpu,
  Download,
  FastForward,
  Loader2,
  Play,
  RefreshCw,
  ShieldAlert,
  Sliders,
  Upload,
  Volume2,
  VolumeX,
} from "lucide-react";
import RiskTimelineChart from "./RiskTimelineChart";
import ADASLiveCockpit from "./ADASLiveCockpit";

interface ModelInfo {
  id: string;
  label: string;
  loss: string;
  calibrated_thresholds: Record<string, number>;
  test_metrics: Record<string, number>;
}

interface HealthResponse {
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

const DEFAULT_API = process.env.NEXT_PUBLIC_API_URL || "http://127.0.0.1:8000";

function playCollisionAlertTone() {
  try {
    const AudioCtx =
      window.AudioContext ||
      (window as unknown as { webkitAudioContext: typeof AudioContext }).webkitAudioContext;
    const ctx = new AudioCtx();
    const now = ctx.currentTime;

    // Dual-tone ADAS collision warning beep (880 Hz -> 1175 Hz)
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
    // Ignore autoplay restriction if user hasn't interacted yet
  }
}

export default function LivePredictor() {
  const [apiUrl, setApiUrl] = useState<string>(DEFAULT_API);
  const [subMode, setSubMode] = useState<"live" | "batch">("live");
  const [health, setHealth] = useState<HealthResponse | null>(null);
  const [checkingHealth, setCheckingHealth] = useState<boolean>(false);

  const [selectedFile, setSelectedFile] = useState<File | null>(null);
  const [localPreviewUrl, setLocalPreviewUrl] = useState<string | null>(null);
  const [isDragging, setIsDragging] = useState<boolean>(false);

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

  const checkBackend = async (urlToCheck: string) => {
    setCheckingHealth(true);
    try {
      const res = await fetch(`${urlToCheck.replace(/\/$/, "")}/api/health`, {
        signal: AbortSignal.timeout(4000),
      });
      if (!res.ok) throw new Error(`HTTP ${res.status}`);
      const data: HealthResponse = await res.json();
      setHealth(data);
      if (data.models.length > 0 && !data.models.some((m) => m.id === modelId)) {
        setModelId(data.models[0].id);
      }
    } catch {
      setHealth(null);
    } finally {
      setCheckingHealth(false);
    }
  };

  useEffect(() => {
    const paramApi = new URLSearchParams(window.location.search).get("api")?.trim();
    if (paramApi && /^https?:\/\//i.test(paramApi)) {
      setApiUrl(paramApi);
      checkBackend(paramApi);
    } else {
      checkBackend(apiUrl);
    }
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, []);

  useEffect(() => {
    if (!selectedFile) return;
    const url = URL.createObjectURL(selectedFile);
    setLocalPreviewUrl(url);
    return () => URL.revokeObjectURL(url);
  }, [selectedFile]);

  // Live timer while analyzing video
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

  // 60-FPS playhead & HUD sync while video is playing
  useEffect(() => {
    if (!isPlaying) return;
    let rafId = 0;
    const tick = () => {
      if (videoRef.current) {
        setCurrentTime(videoRef.current.currentTime);
      }
      rafId = requestAnimationFrame(tick);
    };
    rafId = requestAnimationFrame(tick);
    return () => cancelAnimationFrame(rafId);
  }, [isPlaying]);

  // Strictly causal lookup: latest risk probability at timestamp <= currentTime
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

  // Emit ADAS collision warning tone when playback enters danger zone
  useEffect(() => {
    if (!soundEnabled || !isDangerNow || !isPlaying) return;
    const now = Date.now();
    if (now - lastBeepRef.current < 900) return;
    lastBeepRef.current = now;
    playCollisionAlertTone();
  }, [isDangerNow, isPlaying, soundEnabled]);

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

      // Immediately chime once if collision hazard was detected & start playback
      if (data.alert_triggered && soundEnabled) {
        playCollisionAlertTone();
      }
      if (videoRef.current) {
        videoRef.current.currentTime = 0;
        videoRef.current.play().catch(() => {});
      }
    } catch (err) {
      setErrorMsg(err instanceof Error ? err.message : "Lỗi kết nối máy chủ dự đoán local.");
    } finally {
      setRunning(false);
    }
  };

  const handleSeek = (t: number, autoPlay = false) => {
    const safeT = Math.max(0, t);
    setCurrentTime(safeT);
    if (videoRef.current) {
      videoRef.current.currentTime = safeT;
      if (autoPlay) {
        videoRef.current.play().catch(() => {});
      }
    }
  };

  const selectedModelMeta = health?.models.find((m) => m.id === modelId);

  return (
    <div className="space-y-4">
      {/* Unified Compact Toolbar: Mode Switcher + Local GPU Engine Connection */}
      <div className="flex flex-col gap-2.5 rounded-2xl border border-slate-800 bg-slate-900/75 px-3.5 py-2.5 lg:flex-row lg:items-center lg:justify-between">
        <div className="flex flex-wrap items-center gap-1.5">
          <button
            onClick={() => setSubMode("live")}
            className={`rounded-xl px-3.5 py-1.5 text-xs font-bold transition ${
              subMode === "live"
                ? "bg-cyan-500 text-slate-950 shadow"
                : "text-slate-300 hover:bg-slate-800 hover:text-white"
            }`}
          >
            🎯 ADAS / C08 Trực tiếp (YOLO11 + ByteTrack + V2V)
          </button>
          <button
            onClick={() => setSubMode("batch")}
            className={`rounded-xl px-3.5 py-1.5 text-xs font-bold transition ${
              subMode === "batch"
                ? "bg-cyan-500 text-slate-950 shadow"
                : "text-slate-300 hover:bg-slate-800 hover:text-white"
            }`}
          >
            🔬 Phân tích Sâu &amp; Xuất MP4 (VideoMAE 80.5%)
          </button>
        </div>

        <div className="flex flex-wrap items-center gap-2">
          <div className="flex items-center gap-2 text-xs">
            <span
              className={`h-2 w-2 rounded-full ${health ? "bg-emerald-400" : "bg-amber-400"}`}
            />
            <span className="font-medium text-slate-200">
              {health ? (health.gpu_name || health.device.toUpperCase()) : "Chưa kết nối Local Engine"}
            </span>
          </div>
          <input
            type="text"
            value={apiUrl}
            onChange={(e) => setApiUrl(e.target.value)}
            placeholder="http://127.0.0.1:8000"
            className="w-40 rounded-lg border border-slate-700 bg-slate-950 px-2.5 py-1 text-[11px] font-mono text-slate-200 focus:border-cyan-500 focus:outline-none"
          />
          <button
            onClick={() => checkBackend(apiUrl)}
            disabled={checkingHealth}
            className="inline-flex items-center gap-1 rounded-lg border border-slate-700 bg-slate-800 px-2.5 py-1 text-[11px] font-medium text-slate-200 hover:bg-slate-700 transition"
          >
            <RefreshCw className={`h-3 w-3 ${checkingHealth ? "animate-spin" : ""}`} />
            Kiểm tra
          </button>
        </div>
      </div>

      {subMode === "live" ? (
        <ADASLiveCockpit apiUrl={apiUrl} backendConnected={Boolean(health)} />
      ) : (
      /* Main 2-Column Workspace (Batch Deep Analysis) */
      <div className="grid grid-cols-1 gap-6 lg:grid-cols-12">
        {/* Left Control Panel */}
        <div className="space-y-4 lg:col-span-4">
          <div className="rounded-2xl border border-slate-800 bg-slate-900/60 p-5 space-y-4">
            <h2 className="flex items-center gap-2 text-sm font-semibold text-slate-100">
              <Upload className="h-4 w-4 text-cyan-400" />
              1. Chọn video camera hành trình
            </h2>

            <label
              onDragOver={(e) => {
                e.preventDefault();
                setIsDragging(true);
              }}
              onDragLeave={() => setIsDragging(false)}
              onDrop={(e) => {
                e.preventDefault();
                setIsDragging(false);
                const f = e.dataTransfer.files?.[0];
                if (!f) return;
                if (!f.type.startsWith("video/") && !/\.(mp4|mov|avi|mkv|webm)$/i.test(f.name)) {
                  setErrorMsg("Chỉ hỗ trợ file video (.mp4, .mov, .avi, .mkv, .webm).");
                  return;
                }
                setSelectedFile(f);
                setResult(null);
                setErrorMsg(null);
                setCurrentTime(0);
              }}
              className={`flex cursor-pointer flex-col items-center justify-center rounded-xl border-2 border-dashed p-5 text-center transition ${
                isDragging
                  ? "border-cyan-400 bg-cyan-500/10"
                  : "border-slate-700 bg-slate-950/60 hover:border-cyan-500/70"
              }`}
            >
              <Upload className="mb-2 h-7 w-7 text-cyan-400/80" />
              <span className="text-sm font-medium text-slate-200 break-all">
                {selectedFile ? selectedFile.name : "Kéo thả hoặc bấm chọn video (.mp4, .mov, .avi)"}
              </span>
              <span className="mt-1 text-xs text-slate-500">
                {selectedFile
                  ? `${(selectedFile.size / (1024 * 1024)).toFixed(2)} MB — sẵn sàng phân tích`
                  : "Dự báo nhân quả theo khung hình — phát cảnh báo trước va chạm"}
              </span>
              <input
                type="file"
                accept="video/mp4,video/quicktime,video/webm,video/x-msvideo,.mp4,.mov,.avi,.mkv"
                className="hidden"
                onChange={(e) => {
                  const f = e.target.files?.[0] || null;
                  setSelectedFile(f);
                  setResult(null);
                  setErrorMsg(null);
                  setCurrentTime(0);
                }}
              />
            </label>

            <div className="space-y-3 pt-1">
              <h3 className="flex items-center gap-2 text-sm font-semibold text-slate-100">
                <Sliders className="h-4 w-4 text-cyan-400" />
                2. Chọn mô hình & độ nhạy cảnh báo
              </h3>

              <div>
                <label className="mb-1 block text-xs text-slate-400">Mô hình dự báo (đã train trên Kaggle)</label>
                <select
                  value={modelId}
                  onChange={(e) => setModelId(e.target.value)}
                  className="w-full rounded-lg border border-slate-700 bg-slate-950 px-3 py-2 text-xs text-slate-100 focus:border-cyan-500 focus:outline-none"
                >
                  {health?.models.length ? (
                    health.models.map((m) => (
                      <option key={m.id} value={m.id}>
                        {m.label}
                      </option>
                    ))
                  ) : (
                    <>
                      <option value="videomae_bce">Baseline 3: VideoMAE-base + BCE (AP 80.5%)</option>
                      <option value="videomae_attn_adalea">VideoMAE + CausalAttn + AdaLEA (Cảnh báo sớm)</option>
                      <option value="baseline_tsm_bce">Baseline 2: Causal TSM (ResNet34 — Nhanh)</option>
                      <option value="rq2_best">RQ2 Val-Best: ConvNeXt + CNN-LSTM + AdaLEA</option>
                      <option value="baseline_cnnlstm">Baseline 1: ConvNeXt + CNN-LSTM (BCE)</option>
                    </>
                  )}
                </select>
                <p className="mt-1 text-[11px] text-slate-500">
                  Mẹo: <strong>VideoMAE-base</strong> chính xác nhất (80.5% AP, ít báo giả nhất); <strong>Causal TSM</strong> chạy nhanh nhất trên CPU.
                </p>
              </div>

              <div>
                <label className="mb-1 block text-xs text-slate-400">
                  Ngưỡng cảnh báo (hiệu chuẩn trên tập Validation)
                </label>
                <select
                  value={thresholdMode}
                  onChange={(e) => setThresholdMode(e.target.value)}
                  className="w-full rounded-lg border border-slate-700 bg-slate-950 px-3 py-2 text-xs text-slate-100 focus:border-cyan-500 focus:outline-none"
                >
                  <option value="best_f1">
                    Cân bằng khuyến nghị — Best-F1{" "}
                    {selectedModelMeta?.calibrated_thresholds?.best_f1
                      ? `(τ = ${(selectedModelMeta.calibrated_thresholds.best_f1 * 100).toFixed(1)}%)`
                      : ""}
                  </option>
                  <option value="fpr10">
                    Hạn chế báo giả — FPR ≤ 10%{" "}
                    {selectedModelMeta?.calibrated_thresholds?.fpr10
                      ? `(τ = ${(selectedModelMeta.calibrated_thresholds.fpr10 * 100).toFixed(1)}%)`
                      : ""}
                  </option>
                  <option value="fpr5">
                    Rất chặt — FPR ≤ 5%{" "}
                    {selectedModelMeta?.calibrated_thresholds?.fpr5
                      ? `(τ = ${(selectedModelMeta.calibrated_thresholds.fpr5 * 100).toFixed(1)}%)`
                      : ""}
                  </option>
                  <option value="custom">Tùy chỉnh thủ công</option>
                </select>
              </div>

              {thresholdMode === "custom" && (
                <div>
                  <div className="flex justify-between text-xs text-slate-400">
                    <span>Ngưỡng tùy chỉnh</span>
                    <span className="font-mono text-cyan-300">{(customThreshold * 100).toFixed(0)}%</span>
                  </div>
                  <input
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

              <div>
                <div className="flex justify-between text-xs text-slate-400">
                  <span>Làm mượt nhân quả (EMA α)</span>
                  <span className="font-mono text-cyan-300">{emaAlpha.toFixed(2)}</span>
                </div>
                <input
                  type="range"
                  min={0.3}
                  max={1.0}
                  step={0.05}
                  value={emaAlpha}
                  onChange={(e) => setEmaAlpha(parseFloat(e.target.value))}
                  className="w-full accent-cyan-400"
                />
              </div>

              <label className="flex items-center gap-2 text-xs text-slate-300 cursor-pointer">
                <input
                  type="checkbox"
                  checked={renderVideo}
                  onChange={(e) => setRenderVideo(e.target.checked)}
                  className="rounded border-slate-600 bg-slate-900 accent-cyan-500"
                />
                Xuất kèm file video MP4 đã gắn HUD cảnh báo ADAS
              </label>
            </div>

            <button
              onClick={handleAnalyze}
              disabled={!selectedFile || !health || running}
              className="flex w-full items-center justify-center gap-2 rounded-xl bg-cyan-500 px-4 py-3 text-sm font-bold text-slate-950 hover:bg-cyan-400 disabled:cursor-not-allowed disabled:opacity-40 transition shadow-lg shadow-cyan-500/20"
            >
              {running ? (
                <>
                  <Loader2 className="h-4 w-4 animate-spin" />
                  Đang phân tích ({elapsedRunSec}s)...
                </>
              ) : (
                <>
                  <Play className="h-4 w-4" />
                  Phân tích &amp; Phát cảnh báo
                </>
              )}
            </button>

            {errorMsg && (
              <div className="rounded-xl border border-red-500/40 bg-red-500/10 p-3 text-xs text-red-200">
                {errorMsg}
              </div>
            )}
          </div>

          {/* Summary Verdict & KPI Cards */}
          {result && (
            <div
              className={`rounded-2xl border p-5 space-y-3 ${
                result.alert_triggered
                  ? "border-red-500/50 bg-red-950/25"
                  : "border-emerald-500/40 bg-emerald-950/20"
              }`}
            >
              <div className="flex items-center justify-between gap-2">
                <h3 className="text-sm font-bold text-slate-100">Kết luận hệ thống</h3>
                <span
                  className={`rounded-full px-3 py-1 text-xs font-bold ${
                    result.alert_triggered
                      ? "bg-red-500/25 text-red-200 border border-red-500/50"
                      : "bg-emerald-500/20 text-emerald-200 border border-emerald-500/40"
                  }`}
                >
                  {result.alert_triggered ? "⚠ PHÁT HIỆN NGUY CƠ VA CHẠM" : "✓ AN TOÀN"}
                </span>
              </div>

              <div className="grid grid-cols-2 gap-2.5 text-xs">
                <div className="rounded-xl border border-slate-800 bg-slate-950/80 p-3">
                  <div className="text-slate-400">Mốc cảnh báo đầu tiên</div>
                  <div className="mt-1 text-base font-bold text-amber-300">
                    {result.first_alert_time !== null ? `${result.first_alert_time.toFixed(2)}s` : "Không có"}
                  </div>
                </div>
                <div className="rounded-xl border border-slate-800 bg-slate-950/80 p-3">
                  <div className="text-slate-400">Đỉnh rủi ro</div>
                  <div className="mt-1 text-base font-bold text-cyan-300">
                    {(result.peak_risk * 100).toFixed(1)}%{" "}
                    <span className="text-[11px] font-normal text-slate-400">@ {result.peak_risk_time.toFixed(1)}s</span>
                  </div>
                </div>
                <div className="rounded-xl border border-slate-800 bg-slate-950/80 p-3">
                  <div className="text-slate-400">Thời gian phân tích</div>
                  <div className="mt-1 text-base font-bold text-slate-100">
                    {result.inference_time_sec.toFixed(1)}s
                  </div>
                </div>
                <div className="rounded-xl border border-slate-800 bg-slate-950/80 p-3">
                  <div className="text-slate-400">Tốc độ hiệu dụng</div>
                  <div className="mt-1 text-base font-bold text-emerald-300">
                    {result.effective_video_fps.toFixed(1)} FPS
                  </div>
                </div>
              </div>

              {result.first_alert_time !== null && (
                <button
                  onClick={() => handleSeek(Math.max(0, result.first_alert_time! - 2.0), true)}
                  className="flex w-full items-center justify-center gap-2 rounded-xl bg-amber-500/20 border border-amber-500/50 px-3 py-2 text-xs font-semibold text-amber-200 hover:bg-amber-500/30 transition"
                >
                  <FastForward className="h-4 w-4" />
                  Phát ngay trước mốc cảnh báo 2 giây ({Math.max(0, result.first_alert_time - 2).toFixed(1)}s)
                </button>
              )}

              {result.annotated_video_url && (
                <a
                  href={`${apiUrl.replace(/\/$/, "")}${result.annotated_video_url}`}
                  download
                  className="flex w-full items-center justify-center gap-2 rounded-xl border border-cyan-500/40 bg-cyan-500/10 px-3 py-2.5 text-xs font-semibold text-cyan-300 hover:bg-cyan-500/20 transition"
                >
                  <Download className="h-4 w-4" />
                  Tải video đã gắn cảnh báo ADAS (.mp4)
                </a>
              )}
            </div>
          )}
        </div>

        {/* Right Video + Live ADAS HUD + Telemetry Timeline */}
        <div className="space-y-4 lg:col-span-8">
          <div className="relative overflow-hidden rounded-2xl border border-slate-800 bg-slate-950">
            {/* Top Live ADAS Status Bar (Fixed height, zero layout shift) */}
            <div className="flex h-12 items-center justify-between gap-2 border-b border-slate-800 bg-slate-900/95 px-4">
              <div className="flex items-center gap-3">
                <span
                  className={`inline-flex w-32 shrink-0 items-center justify-center gap-1.5 rounded-lg py-1 text-xs font-bold ${
                    isDangerNow
                      ? "bg-red-600/90 text-white"
                      : isCautionNow
                      ? "bg-amber-500/90 text-slate-950"
                      : "bg-emerald-500/15 border border-emerald-500/40 text-emerald-300"
                  }`}
                >
                  {isDangerNow ? (
                    <>
                      <ShieldAlert className="h-3.5 w-3.5" /> NGUY HIỂM
                    </>
                  ) : isCautionNow ? (
                    <>
                      <AlertTriangle className="h-3.5 w-3.5" /> CHÚ Ý SỚM
                    </>
                  ) : (
                    <>
                      <CheckCircle2 className="h-3.5 w-3.5" /> AN TOÀN
                    </>
                  )}
                </span>

                {result && (
                  <div className="flex items-center gap-2">
                    <div className="h-2.5 w-28 overflow-hidden rounded-full bg-slate-800">
                      <div
                        className={`h-full transition-all duration-100 ${
                          isDangerNow ? "bg-red-500" : isCautionNow ? "bg-amber-400" : "bg-cyan-400"
                        }`}
                        style={{ width: `${Math.min(100, currentRisk * 100)}%` }}
                      />
                    </div>
                    <span className="font-mono text-xs text-slate-200">
                      <strong className={isDangerNow ? "text-red-400" : "text-cyan-300"}>
                        {(currentRisk * 100).toFixed(1)}%
                      </strong>
                      <span className="text-slate-500"> / {(activeThreshold * 100).toFixed(0)}%</span>
                    </span>
                  </div>
                )}
              </div>

              <button
                onClick={() => setSoundEnabled((s) => !s)}
                className="inline-flex items-center gap-1.5 rounded-lg border border-slate-700 bg-slate-800 px-2.5 py-1 text-xs text-slate-200 hover:bg-slate-700"
                title="Bật/tắt tiếng bíp cảnh báo ADAS khi phát video"
              >
                {soundEnabled ? <Volume2 className="h-3.5 w-3.5 text-cyan-400" /> : <VolumeX className="h-3.5 w-3.5 text-slate-400" />}
                {soundEnabled ? "Còi cảnh báo: BẬT" : "Còi cảnh báo: TẮT"}
              </button>
            </div>

            {/* Video Player + Floating ADAS Danger Banner */}
            <div className="relative aspect-video w-full bg-black flex items-center justify-center">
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
                  {/* Clean non-flashing glass alert pill inside Video Frame */}
                  {isDangerNow && (
                    <div className="pointer-events-none absolute top-3 left-3 flex items-center gap-2 rounded-lg border-l-4 border-l-red-500 bg-slate-950/85 px-3.5 py-1.5 text-xs font-semibold text-red-100 backdrop-blur-md shadow-lg">
                      <ShieldAlert className="h-4 w-4 shrink-0 text-red-400" />
                      <span>Cảnh báo nguy cơ va chạm ({(currentRisk * 100).toFixed(0)}%)</span>
                    </div>
                  )}
                </>
              ) : (
                <div className="flex flex-col items-center gap-2 text-slate-500 p-6 text-center">
                  <Cpu className="h-11 w-11 opacity-50" />
                  <p className="text-sm font-medium text-slate-400">
                    Chọn một video camera hành trình ở cột trái rồi bấm &ldquo;Phân tích &amp; Phát cảnh báo&rdquo;
                  </p>
                  <p className="text-xs text-slate-500">
                    Hệ thống sẽ chấm điểm nguy cơ từng khung hình theo chiều nhân quả và bật còi + khung đỏ tại thời điểm sắp va chạm.
                  </p>
                </div>
              )}
            </div>
          </div>

          {/* Interactive Risk Timeline Chart */}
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

          {/* Alert Events Log */}
          {result && result.alert_segments.length > 0 && (
            <div className="rounded-xl border border-slate-800 bg-slate-900/60 p-4">
              <h4 className="mb-2 text-xs font-semibold uppercase tracking-wider text-slate-400">
                Các khoảng thời gian vượt ngưỡng cảnh báo (bấm để tua tới sự kiện)
              </h4>
              <div className="flex flex-wrap gap-2">
                {result.alert_segments.map((seg, idx) => (
                  <button
                    key={idx}
                    onClick={() => handleSeek(Math.max(0, seg.start_sec - 1.5), true)}
                    className="rounded-lg border border-red-500/40 bg-red-500/10 px-3 py-1.5 text-xs text-red-200 hover:bg-red-500/20 transition"
                  >
                    #{idx + 1}: <strong>{seg.start_sec.toFixed(2)}s → {seg.end_sec.toFixed(2)}s</strong> (Đỉnh {(seg.peak_risk * 100).toFixed(1)}%)
                  </button>
                ))}
              </div>
            </div>
          )}
        </div>
      </div>
      )}
    </div>
  );
}
