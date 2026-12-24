"use client";

import React, { useEffect, useMemo, useRef, useState } from "react";
import {
  AlertTriangle,
  Camera,
  Car,
  CheckCircle2,
  Circle,
  Cpu,
  Gauge,
  Layers,
  Play,
  Radar,
  RotateCcw,
  ShieldAlert,
  Square,
  Upload,
  Volume2,
  VolumeX,
} from "lucide-react";

interface TrackedObject {
  id: number;
  cls: string;
  label_vi: string;
  conf: number;
  bbox: [number, number, number, number];
  dist_m: number;
  lane: "ego" | "left" | "right";
  ttc_ego: number | null;
  risk: number;
  status: "safe" | "caution" | "danger";
  reason: string;
  trail: [number, number][];
  pred_pos: [number, number] | null;
}

interface V2VAlert {
  id_a: number;
  id_b: number;
  tcpa: number;
  risk: number;
  pt_a: [number, number];
  pt_b: [number, number];
  impact_pt: [number, number];
  reason: string;
}

interface ADASFramePayload {
  type: "adas_frame";
  t: number;
  latency_ms: number;
  device: string;
  n_vehicles: number;
  level: 0 | 1 | 2;
  risk_total: number;
  risk_ego: number;
  risk_v2v: number;
  risk_deep: number;
  primary_source: string;
  primary_reason: string;
  caution_threshold: number;
  danger_threshold: number;
  tracks: TrackedObject[];
  v2v_alerts: V2VAlert[];
}

interface ADASLiveCockpitProps {
  apiUrl: string;
  backendConnected: boolean;
}

function playADASTone(level: 1 | 2) {
  try {
    const AudioCtx =
      window.AudioContext ||
      (window as unknown as { webkitAudioContext: typeof AudioContext }).webkitAudioContext;
    const ctx = new AudioCtx();
    const now = ctx.currentTime;
    const notes =
      level === 2
        ? [
            { freq: 940, start: 0, dur: 0.11, vol: 0.15 },
            { freq: 1320, start: 0.13, dur: 0.15, vol: 0.17 },
          ]
        : [{ freq: 660, start: 0, dur: 0.13, vol: 0.08 }];

    notes.forEach(({ freq, start, dur, vol }) => {
      const osc = ctx.createOscillator();
      const gain = ctx.createGain();
      osc.type = level === 2 ? "sawtooth" : "sine";
      osc.frequency.setValueAtTime(freq, now + start);
      gain.gain.setValueAtTime(0.001, now + start);
      gain.gain.linearRampToValueAtTime(vol, now + start + 0.015);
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

function getContainedVideoRect(video: HTMLVideoElement, containerW: number, containerH: number) {
  const vw = video.videoWidth || 1280;
  const vh = video.videoHeight || 720;
  const scale = Math.min(containerW / vw, containerH / vh);
  const drawW = vw * scale;
  const drawH = vh * scale;
  const offX = (containerW - drawW) * 0.5;
  const offY = (containerH - drawH) * 0.5;
  return { offX, offY, drawW, drawH };
}

/** Keep ALL vehicle bounding boxes, IDs, distances, trails, predicted arrows & V2V crosshairs intact. */
function drawADASHud(
  canvas: HTMLCanvasElement,
  video: HTMLVideoElement,
  frame: ADASFramePayload | null,
  showCorridor: boolean,
  showTrails: boolean
) {
  const rect = canvas.getBoundingClientRect();
  const dpr = Math.min(window.devicePixelRatio || 1, 2);
  const cw = Math.max(1, Math.round(rect.width * dpr));
  const ch = Math.max(1, Math.round(rect.height * dpr));
  if (canvas.width !== cw || canvas.height !== ch) {
    canvas.width = cw;
    canvas.height = ch;
  }

  const ctx = canvas.getContext("2d");
  if (!ctx) return;
  ctx.clearRect(0, 0, cw, ch);
  if (!frame) return;

  const { offX, offY, drawW, drawH } = getContainedVideoRect(video, cw, ch);
  const px = (nx: number) => offX + nx * drawW;
  const py = (ny: number) => offY + ny * drawH;

  // 1. Perspective Ego-Lane Corridor
  if (showCorridor) {
    const egoColor =
      frame.risk_ego >= frame.danger_threshold
        ? "rgba(239, 68, 68, 0.22)"
        : frame.risk_ego >= frame.caution_threshold
        ? "rgba(245, 158, 11, 0.18)"
        : "rgba(34, 211, 238, 0.10)";
    const egoBorder =
      frame.risk_ego >= frame.danger_threshold
        ? "rgba(248, 113, 113, 0.80)"
        : frame.risk_ego >= frame.caution_threshold
        ? "rgba(251, 191, 36, 0.72)"
        : "rgba(34, 211, 238, 0.38)";

    ctx.save();
    ctx.beginPath();
    ctx.moveTo(px(0.28), py(0.98));
    ctx.lineTo(px(0.43), py(0.56));
    ctx.lineTo(px(0.57), py(0.56));
    ctx.lineTo(px(0.72), py(0.98));
    ctx.closePath();
    ctx.fillStyle = egoColor;
    ctx.fill();
    ctx.strokeStyle = egoBorder;
    ctx.lineWidth = 1.8 * dpr;
    ctx.stroke();

    ctx.setLineDash([8 * dpr, 8 * dpr]);
    ctx.beginPath();
    ctx.moveTo(px(0.5), py(0.98));
    ctx.lineTo(px(0.5), py(0.56));
    ctx.strokeStyle = "rgba(34, 211, 238, 0.30)";
    ctx.lineWidth = 1.4 * dpr;
    ctx.stroke();
    ctx.restore();
  }

  // 2. Motion Trails & Predicted Future Trajectory Vectors
  if (showTrails) {
    for (const tr of frame.tracks) {
      const color =
        tr.status === "danger" ? "#ef4444" : tr.status === "caution" ? "#f59e0b" : "#38bdf8";

      if (tr.trail.length >= 2) {
        ctx.save();
        ctx.beginPath();
        tr.trail.forEach(([tx, ty], i) => {
          if (i === 0) ctx.moveTo(px(tx), py(ty));
          else ctx.lineTo(px(tx), py(ty));
        });
        ctx.strokeStyle = color;
        ctx.globalAlpha = 0.65;
        ctx.lineWidth = 2 * dpr;
        ctx.stroke();
        ctx.restore();
      }

      if (tr.pred_pos) {
        const cx = 0.5 * (tr.bbox[0] + tr.bbox[2]);
        const cy = 0.5 * (tr.bbox[1] + tr.bbox[3]);
        const x0 = px(cx);
        const y0 = py(cy);
        const x1 = px(tr.pred_pos[0]);
        const y1 = py(tr.pred_pos[1]);
        const dx = x1 - x0;
        const dy = y1 - y0;
        const len = Math.hypot(dx, dy);
        if (len > 8 * dpr) {
          ctx.save();
          ctx.strokeStyle = tr.status === "danger" ? "#f87171" : "#fbbf24";
          ctx.fillStyle = tr.status === "danger" ? "#f87171" : "#fbbf24";
          ctx.lineWidth = 2 * dpr;
          ctx.setLineDash([4 * dpr, 3 * dpr]);
          ctx.beginPath();
          ctx.moveTo(x0, y0);
          ctx.lineTo(x1, y1);
          ctx.stroke();
          ctx.setLineDash([]);
          const angle = Math.atan2(dy, dx);
          const head = 7 * dpr;
          ctx.beginPath();
          ctx.moveTo(x1, y1);
          ctx.lineTo(x1 - head * Math.cos(angle - Math.PI / 6), y1 - head * Math.sin(angle - Math.PI / 6));
          ctx.lineTo(x1 - head * Math.cos(angle + Math.PI / 6), y1 - head * Math.sin(angle + Math.PI / 6));
          ctx.closePath();
          ctx.fill();
          ctx.restore();
        }
      }
    }
  }

  // 3. Pairwise V2V Collision Course Beams & Crosshairs
  for (const alert of frame.v2v_alerts) {
    const ax = px(alert.pt_a[0]);
    const ay = py(alert.pt_a[1]);
    const bx = px(alert.pt_b[0]);
    const by = py(alert.pt_b[1]);
    const ix = px(alert.impact_pt[0]);
    const iy = py(alert.impact_pt[1]);

    ctx.save();
    ctx.strokeStyle = alert.risk >= frame.danger_threshold ? "#ef4444" : "#f59e0b";
    ctx.lineWidth = 2.6 * dpr;
    ctx.setLineDash([6 * dpr, 4 * dpr]);
    ctx.beginPath();
    ctx.moveTo(ax, ay);
    ctx.lineTo(ix, iy);
    ctx.lineTo(bx, by);
    ctx.stroke();
    ctx.setLineDash([]);

    const r = 12 * dpr;
    ctx.beginPath();
    ctx.arc(ix, iy, r, 0, Math.PI * 2);
    ctx.fillStyle = "rgba(239, 68, 68, 0.28)";
    ctx.fill();
    ctx.strokeStyle = "#fca5a5";
    ctx.lineWidth = 1.8 * dpr;
    ctx.stroke();

    ctx.beginPath();
    ctx.moveTo(ix - r * 0.55, iy - r * 0.55);
    ctx.lineTo(ix + r * 0.55, iy + r * 0.55);
    ctx.moveTo(ix + r * 0.55, iy - r * 0.55);
    ctx.lineTo(ix - r * 0.55, iy + r * 0.55);
    ctx.stroke();

    const badge = `VA CHẠM #${alert.id_a}↔#${alert.id_b} (${alert.tcpa.toFixed(1)}s)`;
    ctx.font = `700 ${11 * dpr}px Inter, system-ui, sans-serif`;
    const tw = ctx.measureText(badge).width + 12 * dpr;
    const bh = 18 * dpr;
    ctx.fillStyle = "rgba(220, 38, 38, 0.92)";
    ctx.fillRect(ix - tw / 2, iy - r - bh - 4 * dpr, tw, bh);
    ctx.fillStyle = "#ffffff";
    ctx.fillText(badge, ix - tw / 2 + 6 * dpr, iy - r - 8 * dpr);
    ctx.restore();
  }

  // 4. Tactical Bounding Boxes on Every Vehicle & Road User (preserved intact!)
  for (const tr of frame.tracks) {
    const x1 = px(tr.bbox[0]);
    const y1 = py(tr.bbox[1]);
    const x2 = px(tr.bbox[2]);
    const y2 = py(tr.bbox[3]);
    const bw = Math.max(4, x2 - x1);
    const bh = Math.max(4, y2 - y1);

    const strokeColor =
      tr.status === "danger" ? "#ef4444" : tr.status === "caution" ? "#f59e0b" : "#10b981";
    const fillBg =
      tr.status === "danger"
        ? "rgba(239, 68, 68, 0.16)"
        : tr.status === "caution"
        ? "rgba(245, 158, 11, 0.12)"
        : "rgba(16, 185, 129, 0.04)";

    ctx.save();
    ctx.fillStyle = fillBg;
    ctx.fillRect(x1, y1, bw, bh);

    ctx.strokeStyle = strokeColor;
    ctx.globalAlpha = 0.45;
    ctx.lineWidth = 1.2 * dpr;
    ctx.strokeRect(x1, y1, bw, bh);

    ctx.globalAlpha = 1.0;
    ctx.lineWidth = (tr.status === "safe" ? 2.0 : 3.0) * dpr;
    const cl = Math.min(14 * dpr, bw * 0.28, bh * 0.28);
    ctx.beginPath();
    ctx.moveTo(x1, y1 + cl); ctx.lineTo(x1, y1); ctx.lineTo(x1 + cl, y1);
    ctx.moveTo(x2 - cl, y1); ctx.lineTo(x2, y1); ctx.lineTo(x2, y1 + cl);
    ctx.moveTo(x1, y2 - cl); ctx.lineTo(x1, y2); ctx.lineTo(x1 + cl, y2);
    ctx.moveTo(x2 - cl, y2); ctx.lineTo(x2, y2); ctx.lineTo(x2, y2 - cl);
    ctx.stroke();

    const ttcTag = tr.ttc_ego !== null ? ` · TTC ${tr.ttc_ego.toFixed(1)}s` : "";
    const text = `#${tr.id} ${tr.label_vi} · ${tr.dist_m.toFixed(0)}m${ttcTag}`;
    ctx.font = `600 ${10.5 * dpr}px Inter, system-ui, sans-serif`;
    const tw = ctx.measureText(text).width + 10 * dpr;
    const th = 17 * dpr;
    const ly = Math.max(offY + 2 * dpr, y1 - th - 2 * dpr);

    ctx.fillStyle =
      tr.status === "danger"
        ? "rgba(220, 38, 38, 0.92)"
        : tr.status === "caution"
        ? "rgba(217, 119, 6, 0.92)"
        : "rgba(15, 23, 42, 0.84)";
    ctx.fillRect(x1, ly, tw, th);
    ctx.fillStyle = "#f8fafc";
    ctx.fillText(text, x1 + 5 * dpr, ly + 12.5 * dpr);
    ctx.restore();
  }
}

export default function ADASLiveCockpit({ apiUrl, backendConnected }: ADASLiveCockpitProps) {
  const [sourceMode, setSourceMode] = useState<"video" | "webcam">("video");
  const [selectedFile, setSelectedFile] = useState<File | null>(null);
  const [videoUrl, setVideoUrl] = useState<string | null>(null);
  const [isDragging, setIsDragging] = useState<boolean>(false);

  const [deepFusion, setDeepFusion] = useState<boolean>(true);
  const [showCorridor, setShowCorridor] = useState<boolean>(true);
  const [showTrails, setShowTrails] = useState<boolean>(true);
  const [cautionThr, setCautionThr] = useState<number>(0.45);
  const [dangerThr, setDangerThr] = useState<number>(0.72);
  const [soundEnabled, setSoundEnabled] = useState<boolean>(true);

  const [streaming, setStreaming] = useState<boolean>(false);
  const [recording, setRecording] = useState<boolean>(false);
  const [latest, setLatest] = useState<ADASFramePayload | null>(null);
  // Smooth debounced display level (prevents rapid yellow/red flicker on top HUD)
  const [displayLevel, setDisplayLevel] = useState<0 | 1 | 2>(0);
  const [displayReason, setDisplayReason] = useState<string>("Sẵn sàng giám sát toàn bộ phương tiện trên đường");
  const [history, setHistory] = useState<{ t: number; total: number; ego: number; v2v: number; deep: number }[]>([]);
  const [alertsLog, setAlertsLog] = useState<{ t: number; level: 1 | 2; reason: string; risk: number }[]>([]);
  const [statusError, setStatusError] = useState<string | null>(null);

  const videoRef = useRef<HTMLVideoElement | null>(null);
  const captureCanvasRef = useRef<HTMLCanvasElement | null>(null);
  const overlayCanvasRef = useRef<HTMLCanvasElement | null>(null);
  const recorderRef = useRef<MediaRecorder | null>(null);
  const recRafRef = useRef<number | null>(null);
  const recChunksRef = useRef<Blob[]>([]);
  const wsRef = useRef<WebSocket | null>(null);
  const inFlightRef = useRef<boolean>(false);
  const timerRef = useRef<number | null>(null);
  const webcamRef = useRef<MediaStream | null>(null);
  const webcamStartRef = useRef<number>(0);
  const lastSoundRef = useRef<number>(0);
  const lastAlertLevelRef = useRef<number>(0);
  const levelHoldUntilRef = useRef<number>(0);
  const heldLevelRef = useRef<0 | 1 | 2>(0);

  useEffect(() => {
    if (!selectedFile) return;
    const url = URL.createObjectURL(selectedFile);
    setVideoUrl(url);
    return () => URL.revokeObjectURL(url);
  }, [selectedFile]);

  useEffect(() => {
    return () => stopLive();
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, []);

  useEffect(() => {
    if (overlayCanvasRef.current && videoRef.current) {
      drawADASHud(overlayCanvasRef.current, videoRef.current, latest, showCorridor, showTrails);
    }
  }, [latest, showCorridor, showTrails]);

  useEffect(() => {
    const ws = wsRef.current;
    if (ws && ws.readyState === WebSocket.OPEN) {
      ws.send(
        JSON.stringify({
          type: "config",
          deep_fusion: deepFusion,
          caution_threshold: cautionThr,
          danger_threshold: dangerThr,
        })
      );
    }
  }, [deepFusion, cautionThr, dangerThr]);

  const stopRecording = () => {
    if (recRafRef.current !== null) {
      cancelAnimationFrame(recRafRef.current);
      recRafRef.current = null;
    }
    if (recorderRef.current && recorderRef.current.state !== "inactive") {
      recorderRef.current.stop();
    }
    setRecording(false);
  };

  const toggleRecording = () => {
    if (recording) {
      stopRecording();
      return;
    }
    const video = videoRef.current;
    const hud = overlayCanvasRef.current;
    if (!video || !hud || typeof MediaRecorder === "undefined") return;
    const recCanvas = document.createElement("canvas");
    recCanvas.width = video.videoWidth || 1280;
    recCanvas.height = video.videoHeight || 720;
    const rctx = recCanvas.getContext("2d");
    if (!rctx) return;

    const drawLoop = () => {
      rctx.fillStyle = "#000";
      rctx.fillRect(0, 0, recCanvas.width, recCanvas.height);
      if (video.readyState >= 2) rctx.drawImage(video, 0, 0, recCanvas.width, recCanvas.height);
      const { offX, offY, drawW, drawH } = getContainedVideoRect(video, hud.width, hud.height);
      if (drawW > 0 && drawH > 0) {
        rctx.drawImage(hud, offX, offY, drawW, drawH, 0, 0, recCanvas.width, recCanvas.height);
      }
      recRafRef.current = requestAnimationFrame(drawLoop);
    };
    drawLoop();

    const mime = MediaRecorder.isTypeSupported("video/webm;codecs=vp9")
      ? "video/webm;codecs=vp9"
      : "video/webm";
    const mr = new MediaRecorder(recCanvas.captureStream(24), { mimeType: mime });
    recChunksRef.current = [];
    mr.ondataavailable = (e) => {
      if (e.data.size > 0) recChunksRef.current.push(e.data);
    };
    mr.onstop = () => {
      const blob = new Blob(recChunksRef.current, { type: "video/webm" });
      const a = document.createElement("a");
      a.href = URL.createObjectURL(blob);
      a.download = `cv31_adas_demo_${Date.now()}.webm`;
      a.click();
      setTimeout(() => URL.revokeObjectURL(a.href), 5000);
    };
    mr.start();
    recorderRef.current = mr;
    setRecording(true);
  };

  const stopLive = () => {
    stopRecording();
    if (timerRef.current !== null) {
      window.clearInterval(timerRef.current);
      timerRef.current = null;
    }
    if (wsRef.current) {
      wsRef.current.close();
      wsRef.current = null;
    }
    if (webcamRef.current) {
      webcamRef.current.getTracks().forEach((tr) => tr.stop());
      webcamRef.current = null;
    }
    if (videoRef.current) {
      videoRef.current.pause();
      if (sourceMode === "webcam") videoRef.current.srcObject = null;
    }
    inFlightRef.current = false;
    setStreaming(false);
  };

  const resetSession = () => {
    setLatest(null);
    setDisplayLevel(0);
    setDisplayReason("Sẵn sàng giám sát toàn bộ phương tiện trên đường");
    heldLevelRef.current = 0;
    levelHoldUntilRef.current = 0;
    setHistory([]);
    setAlertsLog([]);
    lastAlertLevelRef.current = 0;
    if (overlayCanvasRef.current && videoRef.current) {
      drawADASHud(overlayCanvasRef.current, videoRef.current, null, showCorridor, showTrails);
    }
    if (wsRef.current && wsRef.current.readyState === WebSocket.OPEN) {
      wsRef.current.send(JSON.stringify({ type: "reset" }));
    }
  };

  const loadDroppedFile = (file: File | null | undefined) => {
    if (!file) return;
    if (!file.type.startsWith("video/") && !/\.(mp4|mov|avi|mkv|webm)$/i.test(file.name)) {
      setStatusError("Chỉ hỗ trợ file video (.mp4, .mov, .avi, .mkv, .webm).");
      return;
    }
    setStatusError(null);
    stopLive();
    resetSession();
    setSourceMode("video");
    setSelectedFile(file);
  };

  const handleDragOver = (e: React.DragEvent) => {
    e.preventDefault();
    e.dataTransfer.dropEffect = "copy";
    if (!isDragging) setIsDragging(true);
  };

  const handleDragLeave = (e: React.DragEvent) => {
    if (!e.currentTarget.contains(e.relatedTarget as Node | null)) setIsDragging(false);
  };

  const handleDrop = (e: React.DragEvent) => {
    e.preventDefault();
    setIsDragging(false);
    loadDroppedFile(e.dataTransfer.files?.[0]);
  };

  const captureAndSend = () => {
    const ws = wsRef.current;
    const video = videoRef.current;
    const canvas = captureCanvasRef.current;
    if (!ws || ws.readyState !== WebSocket.OPEN || !video || !canvas) return;
    if (inFlightRef.current || video.readyState < 2) return;
    if (sourceMode === "video" && (video.paused || video.ended)) return;

    const targetW = Math.min(960, video.videoWidth || 960);
    const targetH = Math.max(240, Math.round((video.videoHeight / Math.max(1, video.videoWidth)) * targetW));
    if (canvas.width !== targetW || canvas.height !== targetH) {
      canvas.width = targetW;
      canvas.height = targetH;
    }
    const ctx = canvas.getContext("2d");
    if (!ctx) return;
    ctx.drawImage(video, 0, 0, targetW, targetH);

    const tSec =
      sourceMode === "webcam"
        ? (performance.now() - webcamStartRef.current) / 1000.0
        : video.currentTime;

    inFlightRef.current = true;
    canvas.toBlob(
      async (blob) => {
        if (!blob || !wsRef.current || wsRef.current.readyState !== WebSocket.OPEN) {
          inFlightRef.current = false;
          return;
        }
        const jpgBuf = await blob.arrayBuffer();
        const pkt = new ArrayBuffer(8 + jpgBuf.byteLength);
        new DataView(pkt).setFloat64(0, tSec, true);
        new Uint8Array(pkt, 8).set(new Uint8Array(jpgBuf));
        wsRef.current.send(pkt);
      },
      "image/jpeg",
      0.82
    );
  };

  const startLive = async () => {
    setStatusError(null);
    stopLive();
    resetSession();

    const wsUrl = apiUrl.replace(/\/$/, "").replace(/^http/, "ws") + "/ws/adas";

    try {
      if (sourceMode === "webcam") {
        const stream = await navigator.mediaDevices.getUserMedia({
          video: { width: { ideal: 1280 }, height: { ideal: 720 } },
          audio: false,
        });
        webcamRef.current = stream;
        webcamStartRef.current = performance.now();
        if (videoRef.current) {
          videoRef.current.srcObject = stream;
          await videoRef.current.play();
        }
      } else {
        if (!videoUrl || !videoRef.current) {
          setStatusError("Hãy chọn 1 video camera hành trình trước.");
          return;
        }
        videoRef.current.currentTime = 0;
      }

      const ws = new WebSocket(wsUrl);
      ws.binaryType = "arraybuffer";
      wsRef.current = ws;

      ws.onopen = () => {
        setStreaming(true);
        ws.send(
          JSON.stringify({
            type: "config",
            deep_fusion: deepFusion,
            caution_threshold: cautionThr,
            danger_threshold: dangerThr,
          })
        );
        if (sourceMode === "video" && videoRef.current) {
          videoRef.current.play().catch(() => {});
        }
        timerRef.current = window.setInterval(captureAndSend, 80);
      };

      ws.onmessage = (ev) => {
        inFlightRef.current = false;
        try {
          const msg = JSON.parse(ev.data);
          if (msg.type === "error") {
            setStatusError(msg.detail || "Lỗi WebSocket ADAS.");
            return;
          }
          if (msg.type !== "adas_frame") return;
          const payload = msg as ADASFramePayload;
          setLatest(payload);

          // Hold higher alert level smoothly for 650ms so top badge/banner NEVER flickers
          const nowMs = Date.now();
          if (payload.level >= heldLevelRef.current) {
            heldLevelRef.current = payload.level;
            levelHoldUntilRef.current = nowMs + (payload.level > 0 ? 650 : 0);
            setDisplayLevel(payload.level);
            setDisplayReason(payload.primary_reason);
          } else if (nowMs >= levelHoldUntilRef.current) {
            heldLevelRef.current = payload.level;
            setDisplayLevel(payload.level);
            setDisplayReason(payload.primary_reason);
          }

          setHistory((prev) => [
            ...prev.slice(-260),
            {
              t: payload.t,
              total: payload.risk_total,
              ego: payload.risk_ego,
              v2v: payload.risk_v2v,
              deep: payload.risk_deep,
            },
          ]);

          if (payload.level >= 1) {
            const minGap = payload.level === 2 ? 850 : 1800;
            if (soundEnabled && nowMs - lastSoundRef.current >= minGap) {
              lastSoundRef.current = nowMs;
              playADASTone(payload.level as 1 | 2);
            }
            if (payload.level > lastAlertLevelRef.current) {
              setAlertsLog((prev) => [
                {
                  t: payload.t,
                  level: payload.level as 1 | 2,
                  reason: payload.primary_reason,
                  risk: payload.risk_total,
                },
                ...prev.slice(0, 14),
              ]);
            }
          }
          lastAlertLevelRef.current = payload.level;
        } catch {
          // Ignore malformed packet
        }
      };

      ws.onerror = () => {
        setStatusError("Không kết nối được WebSocket /ws/adas — kiểm tra Backend FastAPI trên cổng 8000.");
        stopLive();
      };

      ws.onclose = () => {
        setStreaming(false);
      };
    } catch (err) {
      setStatusError(err instanceof Error ? err.message : "Không thể khởi chạy chế độ ADAS Live.");
      stopLive();
    }
  };

  // Scrolling live 3-channel chart
  const chartW = 820;
  const chartH = 148;
  const pad = { top: 12, right: 14, bottom: 22, left: 38 };
  const plotW = chartW - pad.left - pad.right;
  const plotH = chartH - pad.top - pad.bottom;

  const { minT, maxT, pathEgo, pathV2V, pathDeep } = useMemo(() => {
    if (history.length === 0) return { minT: 0, maxT: 10, pathEgo: "", pathV2V: "", pathDeep: "" };
    const tEnd = Math.max(10, history[history.length - 1].t);
    const tStart = Math.max(0, tEnd - 18);
    const vis = history.filter((p) => p.t >= tStart);
    const xOf = (t: number) => pad.left + ((t - tStart) / Math.max(1, tEnd - tStart)) * plotW;
    const yOf = (v: number) => pad.top + (1 - Math.min(1, Math.max(0, v))) * plotH;
    const mk = (key: "ego" | "v2v" | "deep") =>
      vis.map((p, i) => `${i === 0 ? "M" : "L"}${xOf(p.t).toFixed(1)},${yOf(p[key]).toFixed(1)}`).join(" ");
    return { minT: tStart, maxT: tEnd, pathEgo: mk("ego"), pathV2V: mk("v2v"), pathDeep: mk("deep") };
  }, [history, plotW, plotH]);

  const yOf = (v: number) => pad.top + (1 - Math.min(1, Math.max(0, v))) * plotH;
  const isDanger = displayLevel === 2;
  const isCaution = displayLevel === 1;

  return (
    <div className="grid grid-cols-1 gap-4 xl:grid-cols-12 items-start">
      <canvas ref={captureCanvasRef} className="hidden" />

      {/* Main Cinema Viewport + Live Telemetry Chart (Center Stage — 9 cols on XL) */}
      <div className="space-y-3 xl:col-span-9 order-1">
        {/* Steady, Zero-Flicker, Zero-Layout-Shift Camera Container */}
        <div className="overflow-hidden rounded-2xl border border-slate-800 bg-black shadow-2xl">
          {/* Fixed-Height Non-Wrapping Status Header (never shifts video up/down or left/right!) */}
          <div className="flex h-12 items-center justify-between gap-3 border-b border-slate-800/90 bg-slate-900/95 px-3.5">
            <div className="flex min-w-0 flex-1 items-center gap-3">
              {/* Fixed-width calm status pill — ZERO pulse, ZERO width shift */}
              <span
                className={`inline-flex w-32 shrink-0 items-center justify-center gap-1.5 rounded-lg py-1 text-xs font-bold transition-colors duration-200 ${
                  isDanger
                    ? "bg-red-600/90 text-white"
                    : isCaution
                    ? "bg-amber-500/90 text-slate-950"
                    : "bg-emerald-500/15 text-emerald-300 border border-emerald-500/30"
                }`}
              >
                {isDanger ? (
                  <>
                    <ShieldAlert className="h-3.5 w-3.5 shrink-0" /> NGUY HIỂM
                  </>
                ) : isCaution ? (
                  <>
                    <AlertTriangle className="h-3.5 w-3.5 shrink-0" /> CHÚ Ý SỚM
                  </>
                ) : (
                  <>
                    <CheckCircle2 className="h-3.5 w-3.5 shrink-0" /> AN TOÀN
                  </>
                )}
              </span>

              <span className="truncate text-xs font-medium text-slate-200" title={displayReason}>
                {displayReason}
              </span>
            </div>

            <div className="flex shrink-0 items-center gap-2">
              <span className="hidden sm:inline-flex w-28 justify-center items-center gap-1.5 rounded-lg bg-slate-800/90 py-1 font-mono text-[11px] tabular-nums text-cyan-300">
                <Car className="h-3.5 w-3.5 shrink-0" />
                {latest ? `${latest.n_vehicles} xe · ${latest.latency_ms.toFixed(0)}ms` : "0 xe · --ms"}
              </span>
              <button
                onClick={() => setSoundEnabled((s) => !s)}
                className="inline-flex w-24 justify-center items-center gap-1.5 rounded-lg border border-slate-700 bg-slate-800 py-1 text-xs text-slate-200 hover:bg-slate-700 transition"
              >
                {soundEnabled ? <Volume2 className="h-3.5 w-3.5 text-cyan-400" /> : <VolumeX className="h-3.5 w-3.5 text-slate-400" />}
                {soundEnabled ? "Còi: BẬT" : "Còi: TẮT"}
              </button>
            </div>
          </div>

          {/* Video + Pixel-Perfect Canvas HUD (Vehicle Boxes Kept 100% Intact!) */}
          <div
            onDragOver={handleDragOver}
            onDragLeave={handleDragLeave}
            onDrop={handleDrop}
            className={`relative aspect-video w-full bg-black flex items-center justify-center transition ${
              isDragging ? "ring-2 ring-inset ring-cyan-400" : ""
            }`}
          >
            <video
              ref={videoRef}
              src={sourceMode === "video" ? videoUrl ?? undefined : undefined}
              controls={sourceMode === "video"}
              playsInline
              onSeeked={() => {
                if (wsRef.current && wsRef.current.readyState === WebSocket.OPEN) {
                  wsRef.current.send(JSON.stringify({ type: "reset" }));
                }
              }}
              className={`h-full w-full object-contain ${!videoUrl && sourceMode === "video" ? "hidden" : ""}`}
            />

            <canvas ref={overlayCanvasRef} className="pointer-events-none absolute inset-0 h-full w-full" />

            {!videoUrl && sourceMode === "video" && (
              <div className="flex flex-col items-center gap-2 text-slate-500 p-6 text-center">
                <Cpu className="h-10 w-10 text-cyan-500/50" />
                <p className="text-sm font-medium text-slate-300">
                  {isDragging
                    ? "Thả file video vào đây để nạp ngay"
                    : "Kéo thả video thẳng vào màn hình này (hoặc chọn ở bảng bên phải) rồi bấm \"Chạy ADAS\""}
                </p>
                <p className="text-xs text-slate-500 max-w-md">
                  Nhận diện toàn bộ phương tiện, khoảng cách (m), quỹ đạo 1.2s tới và dự báo va chạm xe mình / 2 xe bất kỳ trên RTX 2060.
                </p>
              </div>
            )}

            {isDragging && (videoUrl || sourceMode === "webcam") && (
              <div className="pointer-events-none absolute inset-0 flex items-center justify-center bg-slate-950/70 backdrop-blur-sm">
                <div className="rounded-xl border border-dashed border-cyan-400 bg-slate-900/90 px-5 py-3 text-sm font-semibold text-cyan-200">
                  Thả video vào đây để đổi tệp
                </div>
              </div>
            )}

            {/* Clean, Non-Flashing Dark-Glass Alert Pill (only shown during Caution/Danger, steady opacity) */}
            {latest && (isDanger || isCaution) && (
              <div
                className={`pointer-events-none absolute top-3 left-3 flex max-w-[78%] items-center gap-2 rounded-lg border-l-4 bg-slate-950/85 px-3 py-1.5 backdrop-blur-md shadow-lg transition-colors duration-200 ${
                  isDanger ? "border-l-red-500 text-red-100" : "border-l-amber-400 text-amber-100"
                }`}
              >
                {isDanger ? (
                  <ShieldAlert className="h-4 w-4 shrink-0 text-red-400" />
                ) : (
                  <AlertTriangle className="h-4 w-4 shrink-0 text-amber-400" />
                )}
                <span className="truncate text-xs font-semibold">{displayReason}</span>
              </div>
            )}
          </div>
        </div>

        {/* Live 3-Channel Scrolling Risk Telemetry Chart */}
        <div className="rounded-xl border border-slate-800 bg-slate-950/90 px-3.5 py-2.5">
          <div className="mb-1 flex flex-wrap items-center justify-between gap-2 text-xs text-slate-400">
            <span className="font-semibold text-slate-200">
              Biểu đồ rủi ro 3 kênh trực tiếp (18 giây gần nhất)
            </span>
            <div className="flex flex-wrap items-center gap-3.5 text-[11px] font-mono tabular-nums">
              <span className="flex items-center gap-1.5 text-rose-400">
                <span className="inline-block h-2 w-3 rounded bg-rose-500" />
                Ego-TTC: {((latest?.risk_ego ?? 0) * 100).toFixed(0)}%
              </span>
              <span className="flex items-center gap-1.5 text-amber-300">
                <span className="inline-block h-2 w-3 rounded bg-amber-400" />
                2-Xe (V2V): {((latest?.risk_v2v ?? 0) * 100).toFixed(0)}%
              </span>
              <span className="flex items-center gap-1.5 text-cyan-300">
                <span className="inline-block h-2 w-3 rounded bg-cyan-400" />
                AI TSM: {((latest?.risk_deep ?? 0) * 100).toFixed(0)}%
              </span>
            </div>
          </div>

          <svg viewBox={`0 0 ${chartW} ${chartH}`} className="w-full h-auto">
            {[0, 0.25, 0.5, 0.75, 1].map((v) => (
              <g key={v}>
                <line x1={pad.left} y1={yOf(v)} x2={pad.left + plotW} y2={yOf(v)} stroke="#1e293b" />
                <text x={pad.left - 6} y={yOf(v) + 3.5} textAnchor="end" fontSize={9.5} fill="#94a3b8">
                  {Math.round(v * 100)}%
                </text>
              </g>
            ))}

            <line x1={pad.left} y1={yOf(cautionThr)} x2={pad.left + plotW} y2={yOf(cautionThr)} stroke="#f59e0b" strokeWidth={1.1} strokeDasharray="5 4" opacity={0.75} />
            <line x1={pad.left} y1={yOf(dangerThr)} x2={pad.left + plotW} y2={yOf(dangerThr)} stroke="#ef4444" strokeWidth={1.3} strokeDasharray="5 4" opacity={0.85} />

            {pathDeep && <path d={pathDeep} fill="none" stroke="#22d3ee" strokeWidth={1.6} strokeOpacity={0.8} />}
            {pathV2V && <path d={pathV2V} fill="none" stroke="#fbbf24" strokeWidth={2.1} />}
            {pathEgo && <path d={pathEgo} fill="none" stroke="#f43f5e" strokeWidth={2.1} />}

            {[0, 0.25, 0.5, 0.75, 1].map((f) => {
              const t = minT + f * (maxT - minT);
              return (
                <text key={f} x={pad.left + f * plotW} y={pad.top + plotH + 14} textAnchor="middle" fontSize={9.5} fill="#94a3b8">
                  {t.toFixed(1)}s
                </text>
              );
            })}
          </svg>
        </div>
      </div>

      {/* Right Compact Control & Telemetry Sidebar (3 cols on XL) */}
      <div className="space-y-3 xl:col-span-3 order-2">
        <div className="rounded-2xl border border-slate-800 bg-slate-900/75 p-4 space-y-3">
          <div className="flex items-center justify-between">
            <h2 className="flex items-center gap-1.5 text-xs font-bold uppercase tracking-wider text-slate-200">
              <Radar className="h-4 w-4 text-cyan-400" />
              Điều khiển ADAS
            </h2>
            <span
              className={`inline-flex items-center gap-1.5 rounded-full px-2 py-0.5 text-[10px] font-bold ${
                streaming ? "bg-emerald-500/20 text-emerald-300" : "bg-slate-800 text-slate-400"
              }`}
            >
              <span className={`h-1.5 w-1.5 rounded-full ${streaming ? "bg-emerald-400" : "bg-slate-500"}`} />
              {streaming ? "ĐANG QUÉT" : "CHỜ"}
            </span>
          </div>

          {/* Source Switcher */}
          <div className="grid grid-cols-2 gap-1 rounded-xl bg-slate-950 p-1 border border-slate-800">
            <button
              onClick={() => {
                stopLive();
                setSourceMode("video");
              }}
              className={`inline-flex items-center justify-center gap-1 rounded-lg py-1.5 text-xs font-semibold transition ${
                sourceMode === "video" ? "bg-cyan-500 text-slate-950" : "text-slate-400 hover:text-white"
              }`}
            >
              <Upload className="h-3.5 w-3.5" /> Video
            </button>
            <button
              onClick={() => {
                stopLive();
                setSourceMode("webcam");
              }}
              className={`inline-flex items-center justify-center gap-1 rounded-lg py-1.5 text-xs font-semibold transition ${
                sourceMode === "webcam" ? "bg-cyan-500 text-slate-950" : "text-slate-400 hover:text-white"
              }`}
            >
              <Camera className="h-3.5 w-3.5" /> Webcam
            </button>
          </div>

          {sourceMode === "video" && (
            <label
              onDragOver={handleDragOver}
              onDragLeave={handleDragLeave}
              onDrop={handleDrop}
              className={`flex cursor-pointer flex-col items-center justify-center rounded-xl border border-dashed p-3 text-center transition ${
                isDragging
                  ? "border-cyan-400 bg-cyan-500/10"
                  : "border-slate-700 bg-slate-950/70 hover:border-cyan-500/70"
              }`}
            >
              <Upload className="mb-1 h-5 w-5 text-cyan-400" />
              <span className="text-xs font-medium text-slate-200 line-clamp-1 break-all">
                {selectedFile ? selectedFile.name : "Kéo thả hoặc bấm chọn (.mp4)"}
              </span>
              <input
                type="file"
                accept="video/mp4,video/quicktime,video/webm,.mp4,.mov,.avi,.mkv"
                className="hidden"
                onChange={(e) => loadDroppedFile(e.target.files?.[0])}
              />
            </label>
          )}

          {/* Start / Stop Buttons */}
          <div className="flex gap-2">
            {!streaming ? (
              <button
                onClick={startLive}
                disabled={!backendConnected || (sourceMode === "video" && !selectedFile)}
                className="flex flex-1 items-center justify-center gap-1.5 rounded-xl bg-cyan-500 px-3 py-2.5 text-xs font-bold text-slate-950 hover:bg-cyan-400 disabled:opacity-40 transition"
              >
                <Play className="h-3.5 w-3.5" /> Chạy ADAS
              </button>
            ) : (
              <button
                onClick={stopLive}
                className="flex flex-1 items-center justify-center gap-1.5 rounded-xl bg-red-600 px-3 py-2.5 text-xs font-bold text-white hover:bg-red-500 transition"
              >
                <Square className="h-3.5 w-3.5" /> Dừng quét
              </button>
            )}
            <button
              onClick={toggleRecording}
              disabled={!streaming}
              className={`inline-flex items-center gap-1 rounded-xl border px-2.5 text-xs font-semibold transition disabled:opacity-40 ${
                recording
                  ? "border-red-500/70 bg-red-600/20 text-red-300"
                  : "border-slate-700 bg-slate-800 text-slate-300 hover:bg-slate-700"
              }`}
              title="Ghi lại video kèm khung ADAS (.webm)"
            >
              <Circle className={`h-3 w-3 ${recording ? "fill-red-500 text-red-500" : "text-rose-400"}`} />
              {recording ? "Lưu" : "Ghi"}
            </button>
            <button
              onClick={() => {
                resetSession();
                if (videoRef.current && sourceMode === "video") videoRef.current.currentTime = 0;
              }}
              className="rounded-xl border border-slate-700 bg-slate-800 px-2.5 text-slate-300 hover:bg-slate-700"
              title="Reset từ đầu"
            >
              <RotateCcw className="h-3.5 w-3.5" />
            </button>
          </div>

          {statusError && (
            <div className="rounded-lg border border-red-500/40 bg-red-500/10 p-2.5 text-[11px] text-red-200">
              {statusError}
            </div>
          )}

          {/* Compact Layer Toggles */}
          <div className="space-y-1.5 border-t border-slate-800 pt-2.5 text-[11px]">
            <div className="flex items-center gap-1 font-semibold text-slate-300 mb-1">
              <Layers className="h-3 w-3 text-cyan-400" /> Lớp hiển thị
            </div>
            <label className="flex items-center gap-2 text-slate-300 cursor-pointer">
              <input type="checkbox" checked={deepFusion} onChange={(e) => setDeepFusion(e.target.checked)} className="accent-cyan-500" />
              AI Ngữ cảnh (Causal TSM)
            </label>
            <label className="flex items-center gap-2 text-slate-300 cursor-pointer">
              <input type="checkbox" checked={showCorridor} onChange={(e) => setShowCorridor(e.target.checked)} className="accent-cyan-500" />
              Hành lang làn đường
            </label>
            <label className="flex items-center gap-2 text-slate-300 cursor-pointer">
              <input type="checkbox" checked={showTrails} onChange={(e) => setShowTrails(e.target.checked)} className="accent-cyan-500" />
              Đuôi quỹ đạo &amp; mũi tên 1.2s
            </label>
          </div>

          {/* Threshold Sliders */}
          <div className="space-y-2 border-t border-slate-800 pt-2.5 text-[11px]">
            <div>
              <div className="flex justify-between font-mono tabular-nums">
                <span className="font-sans text-amber-300">Ngưỡng Chú ý</span>
                <span className="text-amber-300">{(cautionThr * 100).toFixed(0)}%</span>
              </div>
              <input
                type="range"
                min={0.2}
                max={0.7}
                step={0.01}
                value={cautionThr}
                onChange={(e) => {
                  const v = parseFloat(e.target.value);
                  setCautionThr(v);
                  if (v >= dangerThr) setDangerThr(Math.min(0.95, v + 0.1));
                }}
                className="w-full accent-amber-400"
              />
            </div>
            <div>
              <div className="flex justify-between font-mono tabular-nums">
                <span className="font-sans text-red-400">Ngưỡng Nguy hiểm</span>
                <span className="text-red-400">{(dangerThr * 100).toFixed(0)}%</span>
              </div>
              <input
                type="range"
                min={0.4}
                max={0.95}
                step={0.01}
                value={dangerThr}
                onChange={(e) => {
                  const v = parseFloat(e.target.value);
                  setDangerThr(v);
                  if (v <= cautionThr) setCautionThr(Math.max(0.2, v - 0.1));
                }}
                className="w-full accent-red-500"
              />
            </div>
          </div>
        </div>

        {/* Compact 3-Channel Bars + Alert History */}
        <div className="rounded-2xl border border-slate-800 bg-slate-900/75 p-4 space-y-2.5">
          <div className="flex items-center justify-between text-xs">
            <span className="font-semibold text-slate-200 flex items-center gap-1.5">
              <Gauge className="h-3.5 w-3.5 text-cyan-400" /> Mức rủi ro 3 kênh
            </span>
          </div>

          <div className="space-y-2 text-[11px]">
            {[
              { label: "Xe mình (Ego-TTC)", val: latest?.risk_ego ?? 0, bar: "bg-rose-500", txt: "text-rose-400" },
              { label: "2 xe hội tụ (V2V)", val: latest?.risk_v2v ?? 0, bar: "bg-amber-400", txt: "text-amber-300" },
              { label: "AI Kaggle (TSM)", val: latest?.risk_deep ?? 0, bar: "bg-cyan-400", txt: "text-cyan-300" },
            ].map((ch) => (
              <div key={ch.label}>
                <div className="mb-0.5 flex justify-between font-mono tabular-nums">
                  <span className="font-sans text-slate-400">{ch.label}</span>
                  <span className={ch.txt}>{(ch.val * 100).toFixed(0)}%</span>
                </div>
                <div className="h-1.5 w-full overflow-hidden rounded-full bg-slate-800">
                  <div className={`h-full ${ch.bar} transition-all duration-150`} style={{ width: `${Math.min(100, ch.val * 100)}%` }} />
                </div>
              </div>
            ))}
          </div>

          <div className="border-t border-slate-800 pt-2">
            <div className="mb-1.5 text-[10px] font-semibold uppercase tracking-wider text-slate-400">
              Nhật ký cảnh báo ({alertsLog.length})
            </div>
            {alertsLog.length === 0 ? (
              <p className="text-[11px] text-slate-500">Chưa có sự kiện vượt ngưỡng.</p>
            ) : (
              <div className="max-h-44 space-y-1.5 overflow-y-auto pr-1">
                {alertsLog.map((a, idx) => (
                  <div
                    key={idx}
                    className={`rounded-lg border-l-2 px-2 py-1.5 text-[11px] leading-snug bg-slate-950/70 ${
                      a.level === 2 ? "border-l-red-500 text-red-200" : "border-l-amber-400 text-amber-200"
                    }`}
                  >
                    <div className="flex justify-between font-mono text-[10px] opacity-80">
                      <span>t = {a.t.toFixed(1)}s</span>
                      <span>{(a.risk * 100).toFixed(0)}%</span>
                    </div>
                    <div className="mt-0.5 text-slate-200">{a.reason}</div>
                  </div>
                ))}
              </div>
            )}
          </div>
        </div>
      </div>
    </div>
  );
}
