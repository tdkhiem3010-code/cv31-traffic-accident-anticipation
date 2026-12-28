"""FastAPI local inference backend for CV-31 (runs on RTX 2060 GPU or CPU).

Start locally with:
    uvicorn backend.server:app --host 127.0.0.1 --port 8000 --reload
"""

from __future__ import annotations

import json
import shutil
import struct
import sys
import uuid
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
import torch
from fastapi import FastAPI, File, Form, HTTPException, UploadFile, WebSocket, WebSocketDisconnect
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.adas_object_engine import ADASObjectEngine
from src.inference import CV31InferenceEngine
from src.online_streamer import OnlineConvNeXtStreamer, OnlineTSMStreamer

ARTIFACTS_DIR = PROJECT_ROOT / "artifacts"
METRICS_DIR = ARTIFACTS_DIR / "metrics"
TMP_UPLOADS = ARTIFACTS_DIR / "cache" / "uploads"
TMP_OUTPUTS = ARTIFACTS_DIR / "cache" / "outputs"
TMP_UPLOADS.mkdir(parents=True, exist_ok=True)
TMP_OUTPUTS.mkdir(parents=True, exist_ok=True)

app = FastAPI(title="CV-31 Traffic Accident Anticipation API", version="1.0.0")

# Allow localhost Next.js dev server and deployed Vercel preview/production URLs
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=False,
    allow_methods=["*"],
    allow_headers=["*"],
)

engine = CV31InferenceEngine(artifacts_dir=ARTIFACTS_DIR)

# Lazy singletons for real-time online streaming (< 25 ms/frame on RTX 2060)
_live_streamers: dict[str, OnlineTSMStreamer | OnlineConvNeXtStreamer] = {}
_adas_engine: ADASObjectEngine | None = None


def _get_adas_engine() -> ADASObjectEngine:
    global _adas_engine
    if _adas_engine is None:
        ckpts = ARTIFACTS_DIR / "checkpoints"
        yolo_s = ckpts / "yolo11s.pt"
        yolo_m = ckpts / "yolo11m.pt"
        # Single-pass high-res YOLO11s (960px) runs ~3x faster on RTX 2060 (~25 FPS) with zero truncated far-scan splits
        yolo_path = str(yolo_s) if yolo_s.exists() else (str(yolo_m) if yolo_m.exists() else "yolo11s.pt")
        tsm_path = ckpts / "best_tsm_resnet34_bce.pt"
        fusion_path = ckpts / "best_causal_physics_vision_v2.pt"
        _adas_engine = ADASObjectEngine(
            yolo_weights=yolo_path,
            tsm_checkpoint=tsm_path if tsm_path.exists() else None,
            fusion_checkpoint=fusion_path if fusion_path.exists() else None,
            device="cuda" if torch.cuda.is_available() else "cpu",
            imgsz=960,
            far_imgsz=576,
            conf=0.16,
            enable_far_scan=False,
            enable_depth_3d=True,
            depth_stride=3,
        )
    return _adas_engine


@app.websocket("/ws/adas")
async def adas_object_ws(ws: WebSocket):
    """Real-time C08/ADAS Level-2 Physics + Vision Collision Anticipation WebSocket."""
    await ws.accept()
    adas = _get_adas_engine()
    adas.reset()
    cfg = {
        "deep_fusion": True,
        "far_scan": False,
        "show_depth": False,
        "caution_threshold": 0.45,
        "danger_threshold": 0.72,
    }

    try:
        while True:
            msg = await ws.receive()
            if msg["type"] == "websocket.disconnect":
                break

            if "text" in msg and msg["text"] is not None:
                data = json.loads(msg["text"])
                mtype = data.get("type")
                if mtype == "reset":
                    adas.reset()
                    await ws.send_json({"type": "ack", "event": "reset"})
                elif mtype == "config":
                    for k in ("deep_fusion", "far_scan", "show_depth", "caution_threshold", "danger_threshold"):
                        if k in data:
                            cfg[k] = data[k]
                    await ws.send_json({"type": "ack", "event": "config", "config": cfg})

            elif "bytes" in msg and msg["bytes"] is not None:
                raw = msg["bytes"]
                if len(raw) <= 8:
                    continue
                t_sec = float(struct.unpack("<d", raw[:8])[0])
                jpg_arr = np.frombuffer(raw[8:], dtype=np.uint8)
                frame_bgr = cv2.imdecode(jpg_arr, cv2.IMREAD_COLOR)
                if frame_bgr is None:
                    continue

                out = adas.step_frame(
                    frame_bgr,
                    t_sec=t_sec,
                    enable_deep_fusion=bool(cfg["deep_fusion"]),
                    enable_far_scan=bool(cfg["far_scan"]),
                    show_depth=bool(cfg["show_depth"]),
                    caution_threshold=float(cfg["caution_threshold"]),
                    danger_threshold=float(cfg["danger_threshold"]),
                )
                await ws.send_json(out)
    except WebSocketDisconnect:
        pass
    except Exception as exc:
        try:
            await ws.send_json({"type": "error", "detail": str(exc)})
        except Exception:
            pass


def _get_live_streamer(kind: str):
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    if kind not in _live_streamers:
        ckpts = ARTIFACTS_DIR / "checkpoints"
        if kind == "convnext_adalea" and (ckpts / "best_rq2_model.pt").exists():
            _live_streamers[kind] = OnlineConvNeXtStreamer(
                ckpts / "best_rq2_model.pt",
                onnx_encoder_path=None if dev == "cuda" else (ARTIFACTS_DIR / "exports" / "onnx" / "convnext_tiny_encoder.onnx"),
                device=dev,
            )
        elif (ckpts / "best_tsm_resnet34_bce.pt").exists():
            _live_streamers["tsm"] = OnlineTSMStreamer(ckpts / "best_tsm_resnet34_bce.pt", device=dev)
            return _live_streamers["tsm"]
        else:
            raise RuntimeError("No real-time checkpoint available (best_tsm_resnet34_bce.pt / best_rq2_model.pt).")
    return _live_streamers[kind]


@app.websocket("/ws/live")
async def live_dashcam_ws(ws: WebSocket):
    """Real-time frame-by-frame dashcam streaming endpoint (~80ms/frame with 2x Horizon Zoom)."""
    await ws.accept()
    cfg = {
        "model": "tsm",
        "horizon_zoom": True,
        "caution_threshold": 0.42,
        "danger_threshold": 0.72,
        "ema_alpha": 0.65,
        "horizon_weight": 0.95,
    }
    streamer = _get_live_streamer(cfg["model"])
    streamer.reset()

    try:
        while True:
            msg = await ws.receive()
            if msg["type"] == "websocket.disconnect":
                break

            if "text" in msg and msg["text"] is not None:
                data = json.loads(msg["text"])
                mtype = data.get("type")
                if mtype == "reset":
                    streamer.reset()
                    await ws.send_json({"type": "ack", "event": "reset"})
                elif mtype == "config":
                    new_model = data.get("model", cfg["model"])
                    if new_model != cfg["model"]:
                        cfg["model"] = new_model
                        streamer = _get_live_streamer(new_model)
                        streamer.reset()
                    for k in ("horizon_zoom", "caution_threshold", "danger_threshold", "ema_alpha", "horizon_weight"):
                        if k in data:
                            cfg[k] = data[k]
                    await ws.send_json({"type": "ack", "event": "config", "config": cfg})

            elif "bytes" in msg and msg["bytes"] is not None:
                raw = msg["bytes"]
                if len(raw) <= 8:
                    continue
                t_sec = float(struct.unpack("<d", raw[:8])[0])
                jpg_arr = np.frombuffer(raw[8:], dtype=np.uint8)
                frame_bgr = cv2.imdecode(jpg_arr, cv2.IMREAD_COLOR)
                if frame_bgr is None:
                    continue

                res = streamer.step_frame(
                    frame_bgr,
                    enable_horizon_zoom=bool(cfg["horizon_zoom"]),
                    ema_alpha=float(cfg["ema_alpha"]),
                    horizon_weight=float(cfg["horizon_weight"]),
                )
                risk = float(res["risk_fused"])
                if risk >= float(cfg["danger_threshold"]):
                    level = 2  # DANGER
                elif risk >= float(cfg["caution_threshold"]):
                    level = 1  # CAUTION (early / distant hazard warning)
                else:
                    level = 0  # SAFE

                res["type"] = "pred"
                res["t"] = round(t_sec, 3)
                res["level"] = level
                res["caution_threshold"] = float(cfg["caution_threshold"])
                res["danger_threshold"] = float(cfg["danger_threshold"])
                await ws.send_json(res)
    except WebSocketDisconnect:
        pass
    except Exception as exc:
        try:
            await ws.send_json({"type": "error", "detail": str(exc)})
        except Exception:
            pass


@app.get("/api/health")
def health():
    models = engine.discover_models()
    gpu_name = torch.cuda.get_device_name(0) if torch.cuda.is_available() else None
    return {
        "status": "ok",
        "device": str(engine.device),
        "cuda_available": torch.cuda.is_available(),
        "gpu_name": gpu_name,
        "models": models,
    }


@app.get("/api/benchmarks")
def get_benchmarks():
    """Return real Kaggle experiment metrics saved in artifacts/metrics/."""
    payload: dict = {"eda": None, "rq2_ablation": [], "tsm": [], "videomae": []}

    eda_path = METRICS_DIR / "eda_summary.json"
    if eda_path.exists():
        payload["eda"] = json.loads(eda_path.read_text(encoding="utf-8"))

    rq2_path = METRICS_DIR / "rq2_ablation_summary.csv"
    if rq2_path.exists():
        payload["rq2_ablation"] = pd.read_csv(rq2_path).to_dict(orient="records")

    for p in sorted(METRICS_DIR.glob("metrics_tsm_*.json")):
        payload["tsm"].append(json.loads(p.read_text(encoding="utf-8")))

    vmae_path = METRICS_DIR / "videomae_results_all_runs.csv"
    if vmae_path.exists():
        vdf = pd.read_csv(vmae_path)
        payload["videomae"] = vdf.groupby("exp_name").mean(numeric_only=True).reset_index().to_dict(orient="records")

    return payload


@app.post("/api/predict")
async def predict_video(
    file: UploadFile = File(...),
    model_id: str = Form("videomae_bce"),
    threshold_mode: str = Form("fpr10"),
    custom_threshold: float | None = Form(None),
    ema_alpha: float = Form(0.65),
    min_consecutive: int = Form(2),
    render_video: bool = Form(True),
):
    available = {m["id"] for m in engine.discover_models()}
    if not available:
        raise HTTPException(
            status_code=503,
            detail="Chưa có file checkpoint (.pt) trong artifacts/checkpoints/. Hãy tải kết quả từ Kaggle về trước.",
        )
    if model_id not in available:
        model_id = next(iter(available))

    ext = Path(file.filename or "input.mp4").suffix.lower()
    if ext not in {".mp4", ".mov", ".avi", ".mkv", ".webm"}:
        raise HTTPException(status_code=400, detail=f"Định dạng không hỗ trợ: {ext}")

    job_id = uuid.uuid4().hex[:12]
    in_path = TMP_UPLOADS / f"{job_id}{ext}"
    out_path = TMP_OUTPUTS / f"{job_id}_annotated.mp4" if render_video else None

    try:
        with in_path.open("wb") as f:
            shutil.copyfileobj(file.file, f)

        result = engine.predict_video(
            video_path=in_path,
            model_id=model_id,
            threshold_mode=threshold_mode,
            custom_threshold=custom_threshold,
            ema_alpha=ema_alpha,
            min_consecutive=min_consecutive,
            render_output_path=out_path,
        )
        data = result.to_dict()
        if out_path is not None and out_path.exists():
            data["annotated_video_url"] = f"/api/outputs/{out_path.name}"
        else:
            data["annotated_video_url"] = None
        data["job_id"] = job_id
        return data
    except Exception as exc:
        raise HTTPException(status_code=500, detail=str(exc)) from exc
    finally:
        if in_path.exists():
            in_path.unlink(missing_ok=True)


@app.get("/api/outputs/{filename}")
def get_output_video(filename: str):
    safe_name = Path(filename).name
    target = TMP_OUTPUTS / safe_name
    if not target.exists():
        raise HTTPException(status_code=404, detail="Output video not found.")
    return FileResponse(path=str(target), media_type="video/mp4", filename=safe_name)
