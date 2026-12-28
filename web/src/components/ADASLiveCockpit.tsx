"use client";

import React, { useEffect, useMemo, useRef, useState } from "react";
import {
  AlertTriangle,
  Camera,
  Car,
  CheckCircle2,
  ChevronDown,
  Circle,
  CloudRain,
  Compass,
  Cpu,
  Eye,
  EyeOff,
  FileVideo,
  Gauge,
  Layers,
  Moon,
  Play,
  RotateCcw,
  ShieldAlert,
  SlidersHorizontal,
  Square,
  Sun,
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
  thw_s?: number | null;
  accel_mps2?: number;
  brake_on?: boolean;
  far_scan?: boolean;
  tag?: string;
  risk: number;
  status: "safe" | "caution" | "danger";
  reason: string;
  trail: [number, number][];
  pred_pos: [number, number] | null;
  pred_curve?: [number, number][];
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

interface EnvTelemetry {
  time_tag: string;
  weather_tag: string;
  road_tag: string;
  ego_kmh: number;
  ego_accel_mps2: number;
  ego_yaw_rad_s: number;
  night_score: number;
  fog_rain_score: number;
}

interface UnknownObstacle {
  risk: number;
  dist_m: number | null;
  closing_mps: number;
  bbox: [number, number, number, number] | null;
}

interface ADASFramePayload {
  type: "adas_frame";
  t: number;
  latency_ms: number;
  device: string;
  engine_version?: string;
  depth_3d_active?: boolean;
  kinetic_locked?: boolean;
  depth_b64?: string | null;
  unknown_obstacle?: UnknownObstacle | null;
  n_vehicles: number;
  level: 0 | 1 | 2;
  risk_total: number;
  risk_ego: number;
  risk_v2v: number;
  risk_deep: number;
  risk_ai_v2?: number | null;
  aux_probs?: number[] | null;
  primary_source: string;
  primary_reason: string;
  hazard_tags?: string[];
  env?: EnvTelemetry;
  corridor_poly?: [number, number][];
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

/** Preserves all vehicle bounding boxes, IDs, distances, trails, predicted arrows & V2V crosshairs. */
function drawADASHud(
  canvas: HTMLCanvasElement,
  video: HTMLVideoElement,
  frame: ADASFramePayload | null,
  showOverlays: boolean,
  showCorridor: boolean,
  showTrails: boolean,
  depthImg: HTMLImageElement | null = null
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

  // 0. Optional Metric 3D Depth Heatmap Overlay (works independently whenever 3D Depth button is enabled)
  if (depthImg && depthImg.complete && depthImg.naturalWidth > 0) {
    ctx.save();
    ctx.globalAlpha = 0.50;
    ctx.drawImage(depthImg, offX, offY, drawW, drawH);
    ctx.globalAlpha = 1.0;

    // Compact Depth Legend Bar in bottom-left corner
    const lx = offX + 12 * dpr;
    const ly = offY + drawH - 32 * dpr;
    const lw = 152 * dpr;
    const lh = 22 * dpr;
    ctx.fillStyle = "rgba(3, 6, 13, 0.84)";
    ctx.fillRect(lx, ly, lw, lh);
    const grad = ctx.createLinearGradient(lx + 38 * dpr, 0, lx + lw - 34 * dpr, 0);
    grad.addColorStop(0.0, "#ef4444");
    grad.addColorStop(0.35, "#facc15");
    grad.addColorStop(0.65, "#22d3ee");
    grad.addColorStop(1.0, "#312e81");
    ctx.fillStyle = grad;
    ctx.fillRect(lx + 38 * dpr, ly + 8 * dpr, lw - 72 * dpr, 6 * dpr);
    ctx.font = `600 ${9.5 * dpr}px JetBrains Mono, monospace`;
    ctx.fillStyle = "#fca5a5";
    ctx.fillText("2m", lx + 8 * dpr, ly + 14.5 * dpr);
    ctx.fillStyle = "#93c5fd";
    ctx.fillText("50m", lx + lw - 28 * dpr, ly + 14.5 * dpr);
    ctx.restore();
  }

  // Clean Alert-Only Mode: hide all vehicle boxes, corridor, arrows, V2V lines & obstacle boxes (keep warning banner & siren!)
  if (!showOverlays) return;

  // 0B. Scenario 12: Unknown 3D Depth Obstacle Box (non-YOLO obstacle protruding in ego corridor)
  if (frame.unknown_obstacle?.bbox) {
    const [ux1, uy1, ux2, uy2] = frame.unknown_obstacle.bbox;
    const x1 = px(ux1);
    const y1 = py(uy1);
    const bw = Math.max(12 * dpr, px(ux2) - x1);
    const bh = Math.max(12 * dpr, py(uy2) - y1);
    ctx.save();
    ctx.fillStyle = "rgba(249, 115, 22, 0.22)";
    ctx.fillRect(x1, y1, bw, bh);
    ctx.strokeStyle = "#f97316";
    ctx.lineWidth = 2.4 * dpr;
    ctx.setLineDash([6 * dpr, 4 * dpr]);
    ctx.strokeRect(x1, y1, bw, bh);
    ctx.setLineDash([]);
    const lbl = `VẬT CẢN 3D · ${(frame.unknown_obstacle.dist_m ?? 0).toFixed(1)}m`;
    ctx.font = `700 ${10.5 * dpr}px Inter, system-ui, sans-serif`;
    const tw = ctx.measureText(lbl).width + 10 * dpr;
    ctx.fillStyle = "rgba(234, 88, 12, 0.94)";
    ctx.fillRect(x1, Math.max(offY + 2 * dpr, y1 - 19 * dpr), tw, 17 * dpr);
    ctx.fillStyle = "#ffffff";
    ctx.fillText(lbl, x1 + 5 * dpr, Math.max(offY + 14 * dpr, y1 - 6.5 * dpr));
    ctx.restore();
  }

  // 1. Dynamic Curved Ego-Lane Corridor (follows steering / turn curvature)
  if (showCorridor) {
    const egoColor =
      frame.risk_ego >= frame.danger_threshold
        ? "rgba(239, 68, 68, 0.20)"
        : frame.risk_ego >= frame.caution_threshold
        ? "rgba(245, 158, 11, 0.16)"
        : "rgba(34, 211, 238, 0.09)";
    const egoBorder =
      frame.risk_ego >= frame.danger_threshold
        ? "rgba(248, 113, 113, 0.82)"
        : frame.risk_ego >= frame.caution_threshold
        ? "rgba(251, 191, 36, 0.72)"
        : "rgba(34, 211, 238, 0.42)";

    const poly =
      frame.corridor_poly && frame.corridor_poly.length >= 4
        ? frame.corridor_poly
        : ([
            [0.26, 0.98],
            [0.452, 0.44],
            [0.548, 0.44],
            [0.74, 0.98],
          ] as [number, number][]);

    ctx.save();
    ctx.beginPath();
    poly.forEach(([nx, ny], idx) => {
      if (idx === 0) ctx.moveTo(px(nx), py(ny));
      else ctx.lineTo(px(nx), py(ny));
    });
    ctx.closePath();
    ctx.fillStyle = egoColor;
    ctx.fill();
    ctx.strokeStyle = egoBorder;
    ctx.lineWidth = 1.8 * dpr;
    ctx.stroke();

    // Dynamic curved centerline computed from paired left/right corridor edges
    const half = Math.floor(poly.length / 2);
    if (half >= 2) {
      ctx.setLineDash([8 * dpr, 8 * dpr]);
      ctx.beginPath();
      for (let i = 0; i < half; i++) {
        const lPt = poly[i];
        const rPt = poly[poly.length - 1 - i];
        const mx = px(0.5 * (lPt[0] + rPt[0]));
        const my = py(0.5 * (lPt[1] + rPt[1]));
        if (i === 0) ctx.moveTo(mx, my);
        else ctx.lineTo(mx, my);
      }
      ctx.strokeStyle = "rgba(34, 211, 238, 0.34)";
      ctx.lineWidth = 1.4 * dpr;
      ctx.stroke();
    }
    ctx.restore();
  }

  // 2. Clean Predicted Future Trajectory Vectors (removed cluttered past screen-pan spaghetti trails!)
  if (showTrails) {
    for (const tr of frame.tracks) {
      // Only show clean forward direction arrow on caution/danger vehicles or clearly moving nearby objects
      if (tr.status === "safe" && tr.dist_m > 35) continue;

      const curvePts =
        tr.pred_curve && tr.pred_curve.length >= 2
          ? tr.pred_curve
          : tr.pred_pos
          ? [tr.pred_pos]
          : [];

      if (curvePts.length > 0) {
        const cx = 0.5 * (tr.bbox[0] + tr.bbox[2]);
        const cy = 0.5 * (tr.bbox[1] + tr.bbox[3]);
        const x0 = px(cx);
        const y0 = py(cy);
        const lastPt = curvePts[curvePts.length - 1];
        const xEnd = px(lastPt[0]);
        const yEnd = py(lastPt[1]);
        const len = Math.hypot(xEnd - x0, yEnd - y0);
        // Clamp visual arrow length so camera panning never draws ugly screen-wide lines
        if (len > 10 * dpr && len < 140 * dpr) {
          const strokeCol =
            tr.status === "danger" ? "#f87171" : tr.status === "caution" ? "#fbbf24" : "#38bdf8";
          ctx.save();
          ctx.strokeStyle = strokeCol;
          ctx.fillStyle = strokeCol;
          ctx.globalAlpha = tr.status === "safe" ? 0.55 : 0.92;
          ctx.lineWidth = (tr.status === "safe" ? 1.5 : 2.2) * dpr;
          ctx.setLineDash([4 * dpr, 3 * dpr]);
          ctx.beginPath();
          ctx.moveTo(x0, y0);
          curvePts.forEach(([nx, ny]) => ctx.lineTo(px(nx), py(ny)));
          ctx.stroke();
          ctx.setLineDash([]);

          const prevPt = curvePts.length >= 2 ? curvePts[curvePts.length - 2] : ([cx, cy] as [number, number]);
          const angle = Math.atan2(yEnd - py(prevPt[1]), xEnd - px(prevPt[0]));
          const head = 6.5 * dpr;
          ctx.beginPath();
          ctx.moveTo(xEnd, yEnd);
          ctx.lineTo(xEnd - head * Math.cos(angle - Math.PI / 6), yEnd - head * Math.sin(angle - Math.PI / 6));
          ctx.lineTo(xEnd - head * Math.cos(angle + Math.PI / 6), yEnd - head * Math.sin(angle + Math.PI / 6));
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

  // 4. Tactical Bounding Boxes on Every Vehicle & Road User
  for (const tr of frame.tracks) {
    const x1 = px(tr.bbox[0]);
    const y1 = py(tr.bbox[1]);
    const x2 = px(tr.bbox[2]);
    const y2 = py(tr.bbox[3]);
    const bw = Math.max(4, x2 - x1);
    const bh = Math.max(4, y2 - y1);

    const strokeColor =
      tr.status === "danger"
        ? "#ef4444"
        : tr.status === "caution"
        ? "#f59e0b"
        : tr.far_scan
        ? "#38bdf8"
        : "#10b981";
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
    ctx.globalAlpha = 0.48;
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

    const kinTag =
      tr.ttc_ego !== null
        ? ` · TTC ${tr.ttc_ego.toFixed(1)}s`
        : tr.thw_s != null && tr.thw_s < 1.5
        ? ` · THW ${tr.thw_s.toFixed(1)}s`
        : "";
    const cueTag = tr.tag
      ? ` · ${tr.tag}`
      : tr.brake_on
      ? " · PHANH"
      : tr.far_scan
      ? " · XA"
      : "";
    const text = `#${tr.id} ${tr.label_vi} · ${tr.dist_m.toFixed(0)}m${kinTag}${cueTag}`;
    ctx.font = `600 ${10.5 * dpr}px Inter, system-ui, sans-serif`;
    const tw = ctx.measureText(text).width + 10 * dpr;
    const th = 17 * dpr;
    const ly = Math.max(offY + 2 * dpr, y1 - th - 2 * dpr);

    ctx.fillStyle =
      tr.status === "danger"
        ? "rgba(220, 38, 38, 0.92)"
        : tr.status === "caution"
        ? "rgba(217, 119, 6, 0.92)"
        : tr.brake_on
        ? "rgba(190, 18, 60, 0.88)"
        : "rgba(15, 23, 42, 0.86)";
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
  const [showAdvanced, setShowAdvanced] = useState<boolean>(false);

  const [deepFusion, setDeepFusion] = useState<boolean>(true);
  const [farScan, setFarScan] = useState<boolean>(false);
  const [showOverlays, setShowOverlays] = useState<boolean>(false);
  const [showDepth, setShowDepth] = useState<boolean>(false);
  const [showCorridor, setShowCorridor] = useState<boolean>(true);
  const [showTrails, setShowTrails] = useState<boolean>(true);
  const [cautionThr, setCautionThr] = useState<number>(0.45);
  const [dangerThr, setDangerThr] = useState<number>(0.72);
  const [soundEnabled, setSoundEnabled] = useState<boolean>(true);

  const [streaming, setStreaming] = useState<boolean>(false);
  const [recording, setRecording] = useState<boolean>(false);
  const [latest, setLatest] = useState<ADASFramePayload | null>(null);
  const [displayLevel, setDisplayLevel] = useState<0 | 1 | 2>(0);
  const [displayReason, setDisplayReason] = useState<string>("Sẵn sàng giám sát phương tiện & dự báo va chạm");
  const [history, setHistory] = useState<{ t: number; total: number; ego: number; v2v: number; deep: number }[]>([]);
  const [alertsLog, setAlertsLog] = useState<{ t: number; level: 1 | 2; reason: string; risk: number }[]>([]);
  const [statusError, setStatusError] = useState<string | null>(null);

  const fileInputRef = useRef<HTMLInputElement | null>(null);
  const videoRef = useRef<HTMLVideoElement | null>(null);
  const captureCanvasRef = useRef<HTMLCanvasElement | null>(null);
  const overlayCanvasRef = useRef<HTMLCanvasElement | null>(null);
  const depthImgRef = useRef<HTMLImageElement | null>(null);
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
    const canvas = overlayCanvasRef.current;
    const video = videoRef.current;
    if (!canvas || !video) return;

    if (showDepth && latest?.depth_b64) {
      let img = depthImgRef.current;
      if (!img) {
        img = new Image();
        depthImgRef.current = img;
      }
      img.onload = () => {
        if (overlayCanvasRef.current && videoRef.current) {
          drawADASHud(overlayCanvasRef.current, videoRef.current, latest, showOverlays, showCorridor, showTrails, img);
        }
      };
      img.src = `data:image/jpeg;base64,${latest.depth_b64}`;
      drawADASHud(canvas, video, latest, showOverlays, showCorridor, showTrails, img.complete ? img : null);
    } else {
      drawADASHud(canvas, video, latest, showOverlays, showCorridor, showTrails, null);
    }
  }, [latest, showOverlays, showCorridor, showTrails, showDepth]);

  useEffect(() => {
    const ws = wsRef.current;
    if (ws && ws.readyState === WebSocket.OPEN) {
      ws.send(
        JSON.stringify({
          type: "config",
          deep_fusion: deepFusion,
          far_scan: farScan,
          show_depth: showDepth,
          caution_threshold: cautionThr,
          danger_threshold: dangerThr,
        })
      );
    }
  }, [deepFusion, farScan, showDepth, cautionThr, dangerThr]);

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
    setDisplayReason("Sẵn sàng giám sát phương tiện & dự báo va chạm");
    heldLevelRef.current = 0;
    levelHoldUntilRef.current = 0;
    setHistory([]);
    setAlertsLog([]);
    lastAlertLevelRef.current = 0;
    if (overlayCanvasRef.current && videoRef.current) {
      drawADASHud(overlayCanvasRef.current, videoRef.current, null, showOverlays, showCorridor, showTrails);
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
      0.80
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
          setStatusError("Hãy kéo thả hoặc chọn 1 video camera hành trình trước.");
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
            far_scan: farScan,
            show_depth: showDepth,
            caution_threshold: cautionThr,
            danger_threshold: dangerThr,
          })
        );
        if (sourceMode === "video" && videoRef.current) {
          videoRef.current.play().catch(() => {});
        }
        // Kick off immediately + keep lightweight watchdog to auto-resume after user pause/seek
        window.requestAnimationFrame(captureAndSend);
        timerRef.current = window.setInterval(captureAndSend, 180);
      };

      ws.onmessage = (ev) => {
        inFlightRef.current = false;
        // Zero-idle chaining: capture next frame right away instead of sleeping for an interval tick
        window.requestAnimationFrame(captureAndSend);
        try {
          const msg = JSON.parse(ev.data);
          if (msg.type === "error") {
            setStatusError(msg.detail || "Lỗi WebSocket ADAS.");
            return;
          }
          if (msg.type !== "adas_frame") return;
          const payload = msg as ADASFramePayload;
          setLatest(payload);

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
        setStatusError("Không kết nối được máy chủ GPU (/ws/adas). Mở cv31.bat hoặc kiểm tra nút góc phải trên.");
        stopLive();
      };

      ws.onclose = () => {
        setStreaming(false);
      };
    } catch (err) {
      setStatusError(err instanceof Error ? err.message : "Không thể khởi chạy chế độ ADAS.");
      stopLive();
    }
  };

  // Scrolling live 3-channel chart
  const chartW = 860;
  const chartH = 136;
  const pad = { top: 12, right: 14, bottom: 22, left: 38 };
  const plotW = chartW - pad.left - pad.right;
  const plotH = chartH - pad.top - pad.bottom;

  const { minT, maxT, pathEgo, pathV2V, pathDeep, areaTotal } = useMemo(() => {
    if (history.length === 0) {
      return { minT: 0, maxT: 10, pathEgo: "", pathV2V: "", pathDeep: "", areaTotal: "" };
    }
    const tEnd = Math.max(10, history[history.length - 1].t);
    const tStart = Math.max(0, tEnd - 18);
    const vis = history.filter((p) => p.t >= tStart);
    const xOf = (t: number) => pad.left + ((t - tStart) / Math.max(1, tEnd - tStart)) * plotW;
    const yOf = (v: number) => pad.top + (1 - Math.min(1, Math.max(0, v))) * plotH;
    const mk = (key: "ego" | "v2v" | "deep" | "total") =>
      vis.map((p, i) => `${i === 0 ? "M" : "L"}${xOf(p.t).toFixed(1)},${yOf(p[key]).toFixed(1)}`).join(" ");
    const tot = mk("total");
    const baseY = (pad.top + plotH).toFixed(1);
    const area =
      vis.length > 1
        ? `${tot} L${xOf(vis[vis.length - 1].t).toFixed(1)},${baseY} L${xOf(vis[0].t).toFixed(1)},${baseY} Z`
        : "";
    return {
      minT: tStart,
      maxT: tEnd,
      pathEgo: mk("ego"),
      pathV2V: mk("v2v"),
      pathDeep: mk("deep"),
      areaTotal: area,
    };
  }, [history, plotW, plotH]);

  const yOf = (v: number) => pad.top + (1 - Math.min(1, Math.max(0, v))) * plotH;
  const isDanger = displayLevel === 2;
  const isCaution = displayLevel === 1;

  return (
    <div className="grid grid-cols-1 gap-4 xl:grid-cols-12 items-start">
      <canvas ref={captureCanvasRef} className="hidden" />
      <input
        ref={fileInputRef}
        type="file"
        accept="video/mp4,video/quicktime,video/webm,video/x-msvideo,.mp4,.mov,.avi,.mkv"
        className="hidden"
        onChange={(e) => loadDroppedFile(e.target.files?.[0])}
      />

      {/* Primary Cinema Viewport + Live Telemetry Waveform */}
      <section className="min-w-0 space-y-3 xl:col-span-9">
        <div className="overflow-hidden rounded-2xl border border-slate-800/90 bg-[#03060d] shadow-2xl shadow-black/50">
          {/* Fixed-Height Telemetry Header (Zero Flicker, Zero Layout Shift) */}
          <div className="flex h-12 items-center justify-between gap-3 border-b border-slate-800/80 bg-surface-card px-3.5">
            <div className="flex min-w-0 flex-1 items-center gap-3">
              <span
                role="status"
                aria-live="polite"
                className={`inline-flex w-32 shrink-0 items-center justify-center gap-1.5 rounded-lg py-1 text-xs font-bold transition-colors duration-200 ${
                  isDanger
                    ? "bg-red-600 text-white"
                    : isCaution
                    ? "bg-amber-400 text-slate-950"
                    : "border border-emerald-500/30 bg-emerald-500/15 text-emerald-300"
                }`}
              >
                {isDanger ? (
                  <>
                    <ShieldAlert className="h-3.5 w-3.5 shrink-0" aria-hidden="true" /> NGUY HIỂM
                  </>
                ) : isCaution ? (
                  <>
                    <AlertTriangle className="h-3.5 w-3.5 shrink-0" aria-hidden="true" /> CHÚ Ý SỚM
                  </>
                ) : (
                  <>
                    <CheckCircle2 className="h-3.5 w-3.5 shrink-0" aria-hidden="true" /> AN TOÀN
                  </>
                )}
              </span>

              <span className="truncate text-xs font-medium text-slate-200" title={displayReason}>
                {displayReason}
              </span>
            </div>

            <div className="flex shrink-0 items-center gap-2">
              <span className="hidden sm:inline-flex w-32 justify-center items-center gap-1.5 rounded-lg border border-slate-800 bg-slate-950/80 py-1 font-mono text-[11px] tabular-nums text-cyan-300">
                <Car className="h-3.5 w-3.5 shrink-0 text-slate-400" aria-hidden="true" />
                {latest ? `${latest.n_vehicles} xe · ${latest.latency_ms.toFixed(0)} ms` : "0 xe · -- ms"}
              </span>
              <button
                type="button"
                onClick={() => setShowOverlays((v) => !v)}
                aria-pressed={showOverlays}
                title={
                  showOverlays
                    ? "Đang bật khung xe, làn đường & hướng đi AI (bấm để ẩn toàn bộ)"
                    : "Đang ẩn khung xe & hướng đi — chỉ hiện cảnh báo nguy hiểm (bấm để bật lại)"
                }
                aria-label={showOverlays ? "Ẩn toàn bộ khung và mũi tên AI" : "Bật toàn bộ khung xe và hướng đi AI"}
                className={`inline-flex h-7 items-center gap-1.5 rounded-lg border px-2.5 text-xs font-medium transition-colors cursor-pointer ${
                  showOverlays
                    ? "border-cyan-400/70 bg-cyan-500/20 text-cyan-200"
                    : "border-slate-800 bg-slate-900 text-slate-300 hover:bg-slate-800"
                }`}
              >
                {showOverlays ? (
                  <Eye className="h-3.5 w-3.5 text-cyan-300" aria-hidden="true" />
                ) : (
                  <EyeOff className="h-3.5 w-3.5 text-slate-400" aria-hidden="true" />
                )}
                <span className="hidden md:inline">{showOverlays ? "HUD bật" : "HUD tắt"}</span>
              </button>
              <button
                type="button"
                onClick={() => setShowDepth((d) => !d)}
                aria-pressed={showDepth}
                aria-label={showDepth ? "Tắt lớp độ sâu 3D" : "Bật lớp độ sâu 3D"}
                className={`inline-flex h-7 items-center gap-1.5 rounded-lg border px-2.5 text-xs font-medium transition-colors cursor-pointer ${
                  showDepth
                    ? "border-cyan-400/70 bg-cyan-500/20 text-cyan-200"
                    : "border-slate-800 bg-slate-900 text-slate-300 hover:bg-slate-800"
                }`}
              >
                <Layers className={`h-3.5 w-3.5 ${showDepth ? "text-cyan-300" : "text-slate-400"}`} aria-hidden="true" />
                <span className="hidden md:inline">3D Depth</span>
              </button>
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
                <span className="hidden md:inline">{soundEnabled ? "Còi bật" : "Còi tắt"}</span>
              </button>
            </div>
          </div>

          {/* Fixed-Height Environment & Ego-Kinematics Strip (Zero Layout Shift) */}
          <div className="flex h-9 items-center justify-between gap-3 border-b border-slate-800/70 bg-slate-950/90 px-3.5 text-[11px]">
            <div className="flex min-w-0 items-center gap-3 font-mono tabular-nums text-slate-300">
              <span className="inline-flex items-center gap-1.5 shrink-0">
                {(latest?.env?.night_score ?? 0) > 0.45 ? (
                  <Moon className="h-3.5 w-3.5 text-indigo-300" aria-hidden="true" />
                ) : (
                  <Sun className="h-3.5 w-3.5 text-amber-300" aria-hidden="true" />
                )}
                {latest?.env?.time_tag ?? "Ban ngày"}
              </span>
              <span className="text-slate-700" aria-hidden="true">·</span>
              <span className="hidden sm:inline-flex items-center gap-1.5 shrink-0">
                <CloudRain
                  className={`h-3.5 w-3.5 ${(latest?.env?.fog_rain_score ?? 0) > 0.45 ? "text-sky-400" : "text-slate-500"}`}
                  aria-hidden="true"
                />
                {latest?.env?.weather_tag ?? "Quang đãng"}
              </span>
              <span className="hidden sm:inline text-slate-700" aria-hidden="true">·</span>
              <span className="inline-flex items-center gap-1.5 shrink-0 text-cyan-300">
                <Compass className="h-3.5 w-3.5 text-cyan-400" aria-hidden="true" />
                {latest?.env ? `${latest.env.road_tag} · ~${Math.round(latest.env.ego_kmh)} km/h` : "Chờ luồng camera"}
              </span>
            </div>

            <div className="flex shrink-0 items-center gap-1.5 overflow-hidden">
              {(latest?.hazard_tags ?? []).slice(0, 2).map((tag) => (
                <span
                  key={tag}
                  className="inline-flex items-center rounded-md border border-rose-500/40 bg-rose-500/15 px-2 py-0.5 font-mono text-[10px] font-bold text-rose-200 whitespace-nowrap"
                >
                  {tag}
                </span>
              ))}
              <span className="hidden md:inline-flex items-center gap-1 rounded-md border border-slate-800 bg-slate-900 px-2 py-0.5 font-mono text-[10px] font-medium text-cyan-300 whitespace-nowrap">
                <Cpu className="h-3 w-3 text-cyan-400" aria-hidden="true" />
                {latest?.engine_version === "v2_depth3d_fusion"
                  ? "3D Depth + AI v2"
                  : latest?.engine_version === "v2_learned_fusion"
                  ? "AI Fusion v2"
                  : "Level-2 3D"}
              </span>
            </div>
          </div>

          {/* 16:9 Video + Pixel-Perfect Vehicle/V2V Canvas HUD */}
          <div
            onDragOver={handleDragOver}
            onDragLeave={handleDragLeave}
            onDrop={handleDrop}
            className={`relative aspect-video w-full bg-[#03060d] flex items-center justify-center transition-shadow ${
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

            {/* Clean Single Empty-State Dropzone */}
            {!videoUrl && sourceMode === "video" && (
              <div className="flex flex-col items-center gap-4 p-8 text-center max-w-md">
                <div
                  className={`flex h-14 w-14 items-center justify-center rounded-2xl border transition-colors ${
                    isDragging
                      ? "border-cyan-400 bg-cyan-500/15 text-cyan-300"
                      : "border-slate-800 bg-surface-card text-cyan-400"
                  }`}
                >
                  <Upload className="h-6 w-6" aria-hidden="true" />
                </div>
                <div className="space-y-1.5">
                  <p className="text-sm font-semibold text-slate-100">
                    {isDragging ? "Thả video vào đây để nạp ngay" : "Kéo thả video camera hành trình vào đây"}
                  </p>
                  <p className="text-xs leading-relaxed text-slate-400">
                    Theo dõi từng phương tiện, khoảng cách (m), quỹ đạo 1.2s tới và cảnh báo sớm va chạm 2 xe (V2V).
                  </p>
                </div>
                <button
                  type="button"
                  onClick={() => fileInputRef.current?.click()}
                  className="inline-flex h-10 items-center gap-2 rounded-xl bg-cyan-400 px-5 text-xs font-bold text-slate-950 hover:bg-cyan-300 transition-colors cursor-pointer shadow-lg shadow-cyan-500/15"
                >
                  <FileVideo className="h-4 w-4" aria-hidden="true" />
                  Chọn tệp video (.mp4)
                </button>
              </div>
            )}

            {isDragging && (videoUrl || sourceMode === "webcam") && (
              <div className="pointer-events-none absolute inset-0 flex items-center justify-center bg-slate-950/75 backdrop-blur-sm">
                <div className="rounded-xl border border-dashed border-cyan-400 bg-surface-card px-5 py-3 text-sm font-semibold text-cyan-200">
                  Thả tệp vào đây để đổi video
                </div>
              </div>
            )}

            {/* Steady Non-Flashing Alert Glass Pill */}
            {latest && (isDanger || isCaution) && (
              <div
                className={`pointer-events-none absolute top-3 left-3 flex max-w-[78%] items-center gap-2 rounded-lg border-l-4 bg-slate-950/90 px-3 py-1.5 backdrop-blur-md shadow-lg ${
                  isDanger ? "border-l-red-500 text-red-100" : "border-l-amber-400 text-amber-100"
                }`}
              >
                {isDanger ? (
                  <ShieldAlert className="h-4 w-4 shrink-0 text-red-400" aria-hidden="true" />
                ) : (
                  <AlertTriangle className="h-4 w-4 shrink-0 text-amber-400" aria-hidden="true" />
                )}
                <span className="truncate text-xs font-semibold">{displayReason}</span>
              </div>
            )}
          </div>
        </div>

        {/* Sleek Live 3-Channel Risk Waveform */}
        <div className="rounded-2xl border border-slate-800/90 bg-surface-card px-4 py-3">
          <div className="mb-1.5 flex flex-wrap items-center justify-between gap-2 text-xs">
            <span className="font-semibold text-slate-200">Biểu đồ rủi ro 3 kênh (18s gần nhất)</span>
            <div className="flex flex-wrap items-center gap-4 font-mono text-[11px] tabular-nums">
              <span className="flex items-center gap-1.5 text-rose-400">
                <span className="h-2 w-2 rounded-full bg-rose-500" aria-hidden="true" />
                Ego-TTC {((latest?.risk_ego ?? 0) * 100).toFixed(0)}%
              </span>
              <span className="flex items-center gap-1.5 text-amber-300">
                <span className="h-2 w-2 rounded-full bg-amber-400" aria-hidden="true" />
                V2V {((latest?.risk_v2v ?? 0) * 100).toFixed(0)}%
              </span>
              <span className="flex items-center gap-1.5 text-cyan-300">
                <span className="h-2 w-2 rounded-full bg-cyan-400" aria-hidden="true" />
                {latest?.risk_ai_v2 != null ? "AI Fusion v2" : "TSM"} {((latest?.risk_deep ?? 0) * 100).toFixed(0)}%
              </span>
            </div>
          </div>

          <svg viewBox={`0 0 ${chartW} ${chartH}`} className="w-full h-auto" role="img" aria-label="Biểu đồ rủi ro 3 kênh trực tiếp">
            <defs>
              <linearGradient id="liveRiskArea" x1="0" y1="0" x2="0" y2="1">
                <stop offset="0%" stopColor="#22d3ee" stopOpacity="0.16" />
                <stop offset="100%" stopColor="#22d3ee" stopOpacity="0.0" />
              </linearGradient>
            </defs>
            {[0, 0.25, 0.5, 0.75, 1].map((v) => (
              <g key={v}>
                <line x1={pad.left} y1={yOf(v)} x2={pad.left + plotW} y2={yOf(v)} stroke="#1e293b" strokeWidth={1} />
                <text x={pad.left - 8} y={yOf(v) + 3.5} textAnchor="end" fontSize={9.5} fill="#94a3b8" className="font-mono">
                  {Math.round(v * 100)}%
                </text>
              </g>
            ))}

            <line x1={pad.left} y1={yOf(cautionThr)} x2={pad.left + plotW} y2={yOf(cautionThr)} stroke="#f59e0b" strokeWidth={1.1} strokeDasharray="5 4" opacity={0.7} />
            <line x1={pad.left} y1={yOf(dangerThr)} x2={pad.left + plotW} y2={yOf(dangerThr)} stroke="#ef4444" strokeWidth={1.2} strokeDasharray="5 4" opacity={0.85} />

            {areaTotal && <path d={areaTotal} fill="url(#liveRiskArea)" />}
            {pathDeep && <path d={pathDeep} fill="none" stroke="#22d3ee" strokeWidth={1.7} strokeOpacity={0.85} />}
            {pathV2V && <path d={pathV2V} fill="none" stroke="#fbbf24" strokeWidth={2.2} />}
            {pathEgo && <path d={pathEgo} fill="none" stroke="#f43f5e" strokeWidth={2.2} />}

            {[0, 0.25, 0.5, 0.75, 1].map((f) => {
              const t = minT + f * (maxT - minT);
              return (
                <text key={f} x={pad.left + f * plotW} y={pad.top + plotH + 15} textAnchor="middle" fontSize={9.5} fill="#94a3b8" className="font-mono">
                  {t.toFixed(1)}s
                </text>
              );
            })}
          </svg>
        </div>
      </section>

      {/* Streamlined Tactical Sidebar */}
      <aside className="min-w-0 space-y-3 xl:col-span-3">
        {/* Controls Card */}
        <div className="rounded-2xl border border-slate-800/90 bg-surface-card p-4 space-y-3.5">
          <div className="flex items-center justify-between">
            <h2 className="text-xs font-bold uppercase tracking-wider text-slate-300">
              Điều khiển
            </h2>
            <span
              className={`inline-flex items-center gap-1.5 rounded-full px-2.5 py-0.5 font-mono text-[10px] font-bold ${
                streaming
                  ? "bg-emerald-500/15 text-emerald-300 border border-emerald-500/30"
                  : "bg-slate-800/80 text-slate-400"
              }`}
            >
              <span className={`h-1.5 w-1.5 rounded-full ${streaming ? "bg-emerald-400" : "bg-slate-500"}`} />
              {streaming ? "LIVE" : "CHỜ"}
            </span>
          </div>

          {/* Source Mode Switch */}
          <div className="grid grid-cols-2 gap-1 rounded-xl border border-slate-800 bg-slate-950 p-1">
            <button
              type="button"
              onClick={() => {
                stopLive();
                setSourceMode("video");
              }}
              className={`inline-flex h-8 items-center justify-center gap-1.5 rounded-lg text-xs font-semibold transition-colors cursor-pointer ${
                sourceMode === "video" ? "bg-slate-800 text-white" : "text-slate-400 hover:text-slate-200"
              }`}
            >
              <FileVideo className="h-3.5 w-3.5" aria-hidden="true" /> Video
            </button>
            <button
              type="button"
              onClick={() => {
                stopLive();
                setSourceMode("webcam");
              }}
              className={`inline-flex h-8 items-center justify-center gap-1.5 rounded-lg text-xs font-semibold transition-colors cursor-pointer ${
                sourceMode === "webcam" ? "bg-slate-800 text-white" : "text-slate-400 hover:text-slate-200"
              }`}
            >
              <Camera className="h-3.5 w-3.5" aria-hidden="true" /> Webcam
            </button>
          </div>

          {/* Compact Selected File Pill (replaces bulky duplicate dropbox) */}
          {sourceMode === "video" && (
            <button
              type="button"
              onClick={() => fileInputRef.current?.click()}
              className="flex w-full items-center justify-between gap-2 rounded-xl border border-slate-800 bg-slate-950/70 px-3 py-2.5 text-left hover:border-cyan-500/60 transition-colors cursor-pointer"
            >
              <div className="flex min-w-0 items-center gap-2">
                <Upload className="h-4 w-4 shrink-0 text-cyan-400" aria-hidden="true" />
                <span className="truncate text-xs font-medium text-slate-200">
                  {selectedFile ? selectedFile.name : "Chọn hoặc kéo thả tệp video..."}
                </span>
              </div>
              {selectedFile && (
                <span className="shrink-0 font-mono text-[10px] text-slate-400">
                  {(selectedFile.size / (1024 * 1024)).toFixed(1)} MB
                </span>
              )}
            </button>
          )}

          {/* Primary Action Row */}
          <div className="flex gap-2">
            {!streaming ? (
              <button
                type="button"
                onClick={startLive}
                disabled={!backendConnected || (sourceMode === "video" && !selectedFile)}
                className="flex h-10 flex-1 items-center justify-center gap-1.5 rounded-xl bg-cyan-400 px-3 text-xs font-bold text-slate-950 hover:bg-cyan-300 disabled:opacity-40 disabled:cursor-not-allowed transition-colors cursor-pointer"
              >
                <Play className="h-4 w-4 fill-current" aria-hidden="true" /> Chạy ADAS
              </button>
            ) : (
              <button
                type="button"
                onClick={stopLive}
                className="flex h-10 flex-1 items-center justify-center gap-1.5 rounded-xl bg-red-600 px-3 text-xs font-bold text-white hover:bg-red-500 transition-colors cursor-pointer"
              >
                <Square className="h-3.5 w-3.5 fill-current" aria-hidden="true" /> Dừng quét
              </button>
            )}
            <button
              type="button"
              onClick={toggleRecording}
              disabled={!streaming}
              aria-label={recording ? "Dừng và lưu clip demo" : "Ghi clip demo kèm khung ADAS"}
              className={`inline-flex h-10 items-center gap-1.5 rounded-xl border px-3 text-xs font-semibold transition-colors disabled:opacity-40 disabled:cursor-not-allowed cursor-pointer ${
                recording
                  ? "border-red-500/70 bg-red-600/20 text-red-200"
                  : "border-slate-800 bg-slate-900 text-slate-200 hover:bg-slate-800"
              }`}
              title="Ghi video kèm HUD (.webm)"
            >
              <Circle className={`h-3 w-3 ${recording ? "fill-red-500 text-red-500" : "text-rose-400"}`} aria-hidden="true" />
              {recording ? "Lưu" : "Ghi"}
            </button>
            <button
              type="button"
              onClick={() => {
                resetSession();
                if (videoRef.current && sourceMode === "video") videoRef.current.currentTime = 0;
              }}
              aria-label="Đặt lại phiên giám sát về đầu"
              className="flex h-10 w-10 shrink-0 items-center justify-center rounded-xl border border-slate-800 bg-slate-900 text-slate-300 hover:bg-slate-800 transition-colors cursor-pointer"
              title="Đặt lại từ đầu"
            >
              <RotateCcw className="h-4 w-4" aria-hidden="true" />
            </button>
          </div>

          {statusError && (
            <div role="alert" className="rounded-xl border border-red-500/40 bg-red-950/40 p-2.5 text-[11px] leading-relaxed text-red-200">
              {statusError}
            </div>
          )}

          {/* Progressive Disclosure: Advanced Layers & Thresholds */}
          <div className="border-t border-slate-800/80 pt-2.5">
            <button
              type="button"
              onClick={() => setShowAdvanced((v) => !v)}
              aria-expanded={showAdvanced}
              className="flex w-full items-center justify-between py-1 text-xs font-medium text-slate-300 hover:text-white transition-colors cursor-pointer"
            >
              <span className="inline-flex items-center gap-1.5">
                <SlidersHorizontal className="h-3.5 w-3.5 text-cyan-400" aria-hidden="true" />
                Lớp hiển thị &amp; Ngưỡng
              </span>
              <ChevronDown
                className={`h-3.5 w-3.5 text-slate-400 transition-transform duration-150 ${
                  showAdvanced ? "rotate-180" : ""
                }`}
                aria-hidden="true"
              />
            </button>

            {showAdvanced && (
              <div className="mt-2.5 space-y-3 text-xs">
                <div className="space-y-1.5">
                  <label className="flex items-center gap-2 font-medium text-cyan-200 cursor-pointer">
                    <input type="checkbox" checked={showOverlays} onChange={(e) => setShowOverlays(e.target.checked)} className="accent-cyan-400" />
                    Hiển thị khung xe &amp; lớp AI (HUD)
                  </label>
                  <label className="flex items-center gap-2 text-slate-300 cursor-pointer">
                    <input type="checkbox" checked={deepFusion} onChange={(e) => setDeepFusion(e.target.checked)} className="accent-cyan-400" />
                    AI Hợp nhất Vật lý + Thị giác (v2)
                  </label>
                  <label className="flex items-center gap-2 text-slate-300 cursor-pointer">
                    <input type="checkbox" checked={farScan} onChange={(e) => setFarScan(e.target.checked)} className="accent-cyan-400" />
                    Quét tầm xa Horizon (50–140m)
                  </label>
                  <label className="flex items-center gap-2 text-slate-300 cursor-pointer">
                    <input type="checkbox" checked={showDepth} onChange={(e) => setShowDepth(e.target.checked)} className="accent-cyan-400" />
                    Hiển thị bản đồ độ sâu 3D
                  </label>
                  <label className="flex items-center gap-2 text-slate-300 cursor-pointer">
                    <input type="checkbox" checked={showCorridor} onChange={(e) => setShowCorridor(e.target.checked)} className="accent-cyan-400" />
                    Hành lang làn đường động
                  </label>
                  <label className="flex items-center gap-2 text-slate-300 cursor-pointer">
                    <input type="checkbox" checked={showTrails} onChange={(e) => setShowTrails(e.target.checked)} className="accent-cyan-400" />
                    Mũi tên hướng đi dự báo (1.2s)
                  </label>
                </div>

                <div className="space-y-2 border-t border-slate-800/80 pt-2.5">
                  <div>
                    <div className="flex justify-between text-[11px]">
                      <label htmlFor="thr-caution" className="text-amber-300">Ngưỡng Chú ý</label>
                      <span className="font-mono tabular-nums text-amber-300">{(cautionThr * 100).toFixed(0)}%</span>
                    </div>
                    <input
                      id="thr-caution"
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
                    <div className="flex justify-between text-[11px]">
                      <label htmlFor="thr-danger" className="text-red-400">Ngưỡng Nguy hiểm</label>
                      <span className="font-mono tabular-nums text-red-400">{(dangerThr * 100).toFixed(0)}%</span>
                    </div>
                    <input
                      id="thr-danger"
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
            )}
          </div>
        </div>

        {/* 3-Channel Meters & Event Log */}
        <div className="rounded-2xl border border-slate-800/90 bg-surface-card p-4 space-y-3">
          <h2 className="flex items-center gap-1.5 text-xs font-bold uppercase tracking-wider text-slate-300">
            <Gauge className="h-3.5 w-3.5 text-cyan-400" aria-hidden="true" />
            Rủi ro 3 kênh
          </h2>

          <div className="space-y-2.5 text-xs">
            {[
              { label: "Xe mình (Ego-TTC)", val: latest?.risk_ego ?? 0, bar: "bg-rose-500", txt: "text-rose-400" },
              { label: "2 xe hội tụ (V2V)", val: latest?.risk_v2v ?? 0, bar: "bg-amber-400", txt: "text-amber-300" },
              {
                label: latest?.risk_ai_v2 != null ? "AI Vật lý+Thị giác (v2)" : "AI Ngữ cảnh (TSM)",
                val: latest?.risk_deep ?? 0,
                bar: "bg-cyan-400",
                txt: "text-cyan-300",
              },
            ].map((ch) => (
              <div key={ch.label}>
                <div className="mb-1 flex justify-between">
                  <span className="text-slate-300">{ch.label}</span>
                  <span className={`font-mono tabular-nums font-semibold ${ch.txt}`}>
                    {(ch.val * 100).toFixed(0)}%
                  </span>
                </div>
                <div className="h-1.5 w-full overflow-hidden rounded-full bg-slate-800">
                  <div
                    className={`h-full rounded-full ${ch.bar} transition-all duration-150`}
                    style={{ width: `${Math.min(100, ch.val * 100)}%` }}
                  />
                </div>
              </div>
            ))}
          </div>

          <div className="border-t border-slate-800/80 pt-3">
            <div className="mb-2 flex items-center justify-between text-[11px]">
              <span className="font-semibold uppercase tracking-wider text-slate-400">Nhật ký sự kiện</span>
              <span className="font-mono text-slate-400">{alertsLog.length}</span>
            </div>
            {alertsLog.length === 0 ? (
              <p className="text-xs text-slate-500">Chưa có cảnh báo vượt ngưỡng.</p>
            ) : (
              <div className="max-h-52 space-y-1.5 overflow-y-auto pr-1">
                {alertsLog.map((a, idx) => (
                  <div
                    key={idx}
                    className={`rounded-lg border-l-2 bg-slate-950/75 px-2.5 py-2 text-[11px] leading-snug ${
                      a.level === 2 ? "border-l-red-500" : "border-l-amber-400"
                    }`}
                  >
                    <div className="flex justify-between font-mono text-[10px] text-slate-400 tabular-nums">
                      <span>t = {a.t.toFixed(1)}s</span>
                      <span className={a.level === 2 ? "text-red-400 font-semibold" : "text-amber-300 font-semibold"}>
                        {(a.risk * 100).toFixed(0)}%
                      </span>
                    </div>
                    <div className="mt-0.5 text-slate-200">{a.reason}</div>
                  </div>
                ))}
              </div>
            )}
          </div>
        </div>
      </aside>
    </div>
  );
}
