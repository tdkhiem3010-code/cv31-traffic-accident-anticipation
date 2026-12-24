"""Strictly causal video inference engine shared across Local App & Final Evaluation.

Matches Kaggle Notebook 01/02/03 preprocessing 100% (frame-accurate grab/retrieve,
256x256 INTER_AREA resize -> 224x224 center crop, RGB ImageNet normalization) with
streaming chunked processing so it runs smoothly on 8 GB RAM / RTX 2060 6 GB or CPU.
"""

from __future__ import annotations

import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import torch
import torch.nn as nn
from torchvision import models
from torchvision.models import ConvNeXt_Tiny_Weights, ResNet34_Weights

from src.models import CausalCNNLSTM, CausalTSMNet

IMAGENET_MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32)
IMAGENET_STD = np.array([0.229, 0.224, 0.225], dtype=np.float32)


@dataclass
class InferenceResult:
    model_id: str
    model_label: str
    device: str
    duration_sec: float
    source_fps: float
    sample_fps: float
    n_sampled_frames: int
    timestamps: list[float]
    raw_probs: list[float]
    smooth_probs: list[float]
    threshold: float
    threshold_mode: str
    alert_triggered: bool
    first_alert_time: float | None
    peak_risk: float
    peak_risk_time: float
    alert_segments: list[dict[str, float]]
    inference_time_sec: float
    ms_per_sampled_frame: float
    effective_video_fps: float
    annotated_video_path: str | None = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "model_id": self.model_id,
            "model_label": self.model_label,
            "device": self.device,
            "duration_sec": round(self.duration_sec, 3),
            "source_fps": round(self.source_fps, 2),
            "sample_fps": round(self.sample_fps, 2),
            "n_sampled_frames": self.n_sampled_frames,
            "timestamps": [round(t, 3) for t in self.timestamps],
            "raw_probs": [round(p, 4) for p in self.raw_probs],
            "smooth_probs": [round(p, 4) for p in self.smooth_probs],
            "threshold": round(self.threshold, 4),
            "threshold_mode": self.threshold_mode,
            "alert_triggered": self.alert_triggered,
            "first_alert_time": round(self.first_alert_time, 3) if self.first_alert_time is not None else None,
            "peak_risk": round(self.peak_risk, 4),
            "peak_risk_time": round(self.peak_risk_time, 3),
            "alert_segments": self.alert_segments,
            "inference_time_sec": round(self.inference_time_sec, 3),
            "ms_per_sampled_frame": round(self.ms_per_sampled_frame, 2),
            "effective_video_fps": round(self.effective_video_fps, 2),
            "annotated_video_path": self.annotated_video_path,
        }


def causal_ema(probs: np.ndarray, alpha: float = 0.65) -> np.ndarray:
    """Strictly causal exponential moving average (depends ONLY on s_{t-1} and p_t)."""
    if len(probs) == 0 or alpha >= 0.999:
        return probs.copy()
    out = np.empty_like(probs, dtype=np.float32)
    out[0] = probs[0]
    for i in range(1, len(probs)):
        out[i] = alpha * probs[i] + (1.0 - alpha) * out[i - 1]
    return out


def extract_alert_segments(
    timestamps: np.ndarray,
    probs: np.ndarray,
    threshold: float,
    min_consecutive: int = 2,
) -> tuple[float | None, list[dict[str, float]]]:
    """Find contiguous alert segments where risk >= threshold for >= min_consecutive steps."""
    above = probs >= threshold
    segments: list[dict[str, float]] = []
    start_idx: int | None = None

    for i, flag in enumerate(above):
        if flag and start_idx is None:
            start_idx = i
        elif not flag and start_idx is not None:
            if (i - start_idx) >= min_consecutive:
                seg_probs = probs[start_idx:i]
                segments.append(
                    {
                        "start_sec": round(float(timestamps[start_idx]), 3),
                        "end_sec": round(float(timestamps[i - 1]), 3),
                        "peak_risk": round(float(np.max(seg_probs)), 4),
                    }
                )
            start_idx = None

    if start_idx is not None and (len(above) - start_idx) >= min_consecutive:
        seg_probs = probs[start_idx:]
        segments.append(
            {
                "start_sec": round(float(timestamps[start_idx]), 3),
                "end_sec": round(float(timestamps[-1]), 3),
                "peak_risk": round(float(np.max(seg_probs)), 4),
            }
        )

    first_alert = segments[0]["start_sec"] if segments else None
    return first_alert, segments


def _iter_sampled_chunks(
    video_path: str | Path,
    sample_fps: float = 10.0,
    chunk_size: int = 48,
    max_time_sec: float | None = None,
):
    """Stream exact sampled RGB 224x224 chunks from a video without loading full video to RAM."""
    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        raise FileNotFoundError(f"Cannot open video: {video_path}")

    src_fps = float(cap.get(cv2.CAP_PROP_FPS) or 30.0)
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
    duration = (total_frames / src_fps) if (src_fps > 0 and total_frames > 0) else 0.0

    end_time = min(duration, max_time_sec) if (max_time_sec is not None and duration > 0) else duration
    step = 1.0 / sample_fps

    # Build monotonic frame indices matching Notebook 01 exactly
    if end_time > 0:
        desired_ts = np.arange(0.0, end_time + 1e-6, step, dtype=np.float64)
        desired_fidx = np.clip(np.floor(desired_ts * src_fps).astype(int), 0, max(0, total_frames - 1))
    else:
        desired_fidx = None

    buf_frames: list[np.ndarray] = []
    buf_ts: list[float] = []
    curr_idx = 0
    ptr = 0
    last_idx = int(desired_fidx[-1]) if desired_fidx is not None and len(desired_fidx) > 0 else 10**9

    try:
        while curr_idx <= last_idx:
            if not cap.grab():
                break
            take = False
            if desired_fidx is not None:
                if ptr >= len(desired_fidx):
                    break
                if desired_fidx[ptr] == curr_idx:
                    take = True
            else:
                stride = max(1, int(round(src_fps / sample_fps)))
                take = (curr_idx % stride == 0)

            if take:
                ok, frame = cap.retrieve()
                if not ok or frame is None:
                    break
                # Exact parity with Notebook 01: 256x256 INTER_AREA -> 224x224 center crop -> RGB
                rz = cv2.resize(frame, (256, 256), interpolation=cv2.INTER_AREA)
                crop = rz[16:240, 16:240]
                rgb = cv2.cvtColor(crop, cv2.COLOR_BGR2RGB)
                t_sec = curr_idx / src_fps

                if desired_fidx is not None:
                    while ptr < len(desired_fidx) and desired_fidx[ptr] == curr_idx:
                        buf_frames.append(rgb)
                        buf_ts.append(t_sec)
                        ptr += 1
                        if len(buf_frames) >= chunk_size:
                            yield np.stack(buf_frames, axis=0), np.array(buf_ts, dtype=np.float32), src_fps, duration
                            buf_frames.clear()
                            buf_ts.clear()
                else:
                    buf_frames.append(rgb)
                    buf_ts.append(t_sec)
                    if len(buf_frames) >= chunk_size:
                        yield np.stack(buf_frames, axis=0), np.array(buf_ts, dtype=np.float32), src_fps, duration
                        buf_frames.clear()
                        buf_ts.clear()
            curr_idx += 1

        if buf_frames:
            yield np.stack(buf_frames, axis=0), np.array(buf_ts, dtype=np.float32), src_fps, duration
    finally:
        cap.release()


class CV31InferenceEngine:
    """Manages loaded CV-31 checkpoints (ConvNeXt-Tiny + CausalCNNLSTM/Attn and CausalTSM)."""

    def __init__(self, artifacts_dir: str | Path, device: str | None = None) -> None:
        self.artifacts_dir = Path(artifacts_dir)
        self.device = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))
        self._mean_t = torch.tensor(IMAGENET_MEAN, device=self.device).view(1, 3, 1, 1)
        self._std_t = torch.tensor(IMAGENET_STD, device=self.device).view(1, 3, 1, 1)

        self._convnext_encoder: nn.Module | None = None
        self._videomae_encoder: nn.Module | None = None
        self._videomae_mean: torch.Tensor | None = None
        self._videomae_std: torch.Tensor | None = None
        self._loaded_models: dict[str, dict[str, Any]] = {}
        self.discover_models()

    def _get_convnext_encoder(self) -> nn.Module:
        if self._convnext_encoder is None:
            enc = models.convnext_tiny(weights=ConvNeXt_Tiny_Weights.IMAGENET1K_V1)
            enc.classifier = nn.Sequential(enc.classifier[0], enc.classifier[1])
            self._convnext_encoder = enc.to(self.device).eval()
        return self._convnext_encoder

    def _get_videomae_encoder(self, model_id: str = "MCG-NJU/videomae-base-finetuned-kinetics"):
        if self._videomae_encoder is None:
            from transformers import VideoMAEImageProcessor, VideoMAEModel
            proc = VideoMAEImageProcessor.from_pretrained(model_id)
            self._videomae_mean = torch.tensor(proc.image_mean, dtype=torch.float32, device=self.device).view(1, 1, 3, 1, 1)
            self._videomae_std = torch.tensor(proc.image_std, dtype=torch.float32, device=self.device).view(1, 1, 3, 1, 1)
            self._videomae_encoder = VideoMAEModel.from_pretrained(model_id).to(self.device).eval()
        return self._videomae_encoder, self._videomae_mean, self._videomae_std

    def discover_models(self) -> list[dict[str, Any]]:
        """Scan artifacts/checkpoints for available trained .pt checkpoints."""
        ckpt_dir = self.artifacts_dir / "checkpoints"
        candidates = [
            ("videomae_bce", "Baseline 3: VideoMAE-base + BCE (Best AP 80.5%)", ckpt_dir / "best_baseline_videomae_bce.pt"),
            ("videomae_attn_adalea", "VideoMAE-base + CausalAttn + AdaLEA (Best AP@2.0s & Early)", ckpt_dir / "best_videomae_attn_adalea.pt"),
            ("rq2_best", "RQ2 Val-Best: ConvNeXt + CNN-LSTM", ckpt_dir / "best_rq2_model.pt"),
            ("baseline_cnnlstm", "Baseline 1: ConvNeXt + CNN-LSTM (BCE)", ckpt_dir / "best_baseline_cnnlstm.pt"),
            ("baseline_tsm_bce", "Baseline 2: Causal TSM (ResNet34 + BCE)", ckpt_dir / "best_tsm_resnet34_bce.pt"),
            ("tsm_adalea", "Causal TSM (ResNet34 + AdaLEA)", ckpt_dir / "best_tsm_resnet34_adalea.pt"),
        ]
        found = []
        for model_id, default_label, path in candidates:
            if path.exists():
                if model_id not in self._loaded_models:
                    bundle = torch.load(path, map_location="cpu", weights_only=False)
                    arch = bundle.get("arch", {})
                    loss_str = str(bundle.get("loss", "")).upper()
                    if model_id == "rq2_best":
                        attn_tag = " + CausalAttn" if arch.get("use_temporal_attention") else ""
                        dyn_label = f"RQ2 Val-Best: ConvNeXt + CNN-LSTM{attn_tag} + {loss_str}"
                    else:
                        dyn_label = default_label
                    self._loaded_models[model_id] = {
                        "id": model_id,
                        "label": dyn_label,
                        "path": path,
                        "bundle": bundle,
                        "module": None,
                    }
                b = self._loaded_models[model_id]["bundle"]
                found.append(
                    {
                        "id": model_id,
                        "label": self._loaded_models[model_id]["label"],
                        "arch": b.get("arch", {}),
                        "loss": b.get("loss", "unknown"),
                        "calibrated_thresholds": b.get("calibrated_thresholds", {"fpr10": 0.5, "fpr5": 0.65, "best_f1": 0.5}),
                        "test_metrics": b.get("test_metrics", {}),
                    }
                )
        return found

    def _load_model_module(self, model_id: str) -> tuple[nn.Module, dict[str, Any]]:
        if model_id not in self._loaded_models:
            self.discover_models()
        if model_id not in self._loaded_models:
            raise KeyError(f"Model '{model_id}' not found in {self.artifacts_dir / 'checkpoints'}")

        entry = self._loaded_models[model_id]
        bundle = entry["bundle"]
        if entry["module"] is None:
            arch = bundle.get("arch", {})
            arch_name = arch.get("name", "VideoMAECausalHead" if "model_id" in bundle else "CausalCNNLSTM")
            if arch_name == "VideoMAECausalHead":
                mod = CausalCNNLSTM(
                    feature_dim=768,
                    hidden_dim=256,
                    num_layers=1,
                    dropout=0.0,
                    use_temporal_attention=bool(bundle.get("use_temporal_attention", False)),
                    num_heads=4,
                    attn_window_steps=12,
                )
                # Notebook 04 wrapped CausalCNNLSTM under `self.net`
                sd = {k[4:] if k.startswith("net.") else k: v for k, v in bundle["model_state_dict"].items()}
                mod.load_state_dict(sd)
            elif arch_name == "CausalCNNLSTM":
                mod = CausalCNNLSTM(
                    feature_dim=int(arch.get("feature_dim", 768)),
                    hidden_dim=int(arch.get("hidden_dim", 256)),
                    num_layers=int(arch.get("num_layers", 2)),
                    dropout=0.0,
                    use_temporal_attention=bool(arch.get("use_temporal_attention", False)),
                    num_heads=int(arch.get("num_heads", 4)),
                    attn_window_steps=int(arch.get("attn_window_steps", 30)),
                )
                mod.load_state_dict(bundle["model_state_dict"])
            elif arch_name == "CausalTSMResNet34":
                backbone = models.resnet34(weights=None)
                mod = CausalTSMNet(backbone=backbone, feature_dim=512, hidden_dim=256, dropout=0.0, fold_div=int(arch.get("fold_div", 8)))
                # Map state dict keys cleanly (`head.` in NB03 -> `temporal_head.` in src/models.py)
                sd = {k.replace("head.", "temporal_head.") if k.startswith("head.") else k: v for k, v in bundle["model_state_dict"].items()}
                mod.load_state_dict(sd)
            else:
                raise ValueError(f"Unsupported architecture: {arch_name}")
            entry["module"] = mod.to(self.device).eval()

        return entry["module"], entry

    @torch.no_grad()
    def predict_video(
        self,
        video_path: str | Path,
        model_id: str = "videomae_bce",
        threshold_mode: str = "fpr10",
        custom_threshold: float | None = None,
        ema_alpha: float = 0.65,
        min_consecutive: int = 2,
        max_time_sec: float | None = None,
        render_output_path: str | Path | None = None,
    ) -> InferenceResult:
        t0 = time.perf_counter()
        module, entry = self._load_model_module(model_id)
        bundle = entry["bundle"]
        arch = bundle.get("arch", {})
        arch_name = arch.get("name", "VideoMAECausalHead" if "model_id" in bundle else "CausalCNNLSTM")
        sample_fps = float(arch.get("sample_fps", 5.0 if arch_name == "CausalTSMResNet34" else 10.0))

        calib = bundle.get("calibrated_thresholds", {"fpr10": 0.5, "fpr5": 0.65, "best_f1": 0.5})
        if custom_threshold is not None:
            threshold = float(custom_threshold)
            threshold_mode = "custom"
        else:
            threshold = float(calib.get(threshold_mode, calib.get("fpr10", 0.5)))

        all_ts: list[np.ndarray] = []
        src_fps = 30.0
        duration = 0.0

        if arch_name == "VideoMAECausalHead":
            # Exact parity with Notebook 04: 10 FPS frame buffer -> causal 16-frame 5-FPS windows every 0.5s
            vmae_enc, v_mean, v_std = self._get_videomae_encoder(bundle.get("model_id", "MCG-NJU/videomae-base-finetuned-kinetics"))
            rgb_chunks: list[np.ndarray] = []
            ts_chunks: list[np.ndarray] = []
            for frames_rgb, ts_chunk, s_fps, dur in _iter_sampled_chunks(video_path, sample_fps=10.0, chunk_size=64, max_time_sec=max_time_sec):
                src_fps, duration = s_fps, dur
                rgb_chunks.append(frames_rgb)
                ts_chunks.append(ts_chunk)
            if not rgb_chunks:
                raise RuntimeError(f"No frames decoded from {video_path}")
            frames_arr = np.concatenate(rgb_chunks, axis=0)
            ts_10 = np.concatenate(ts_chunks, axis=0)
            n = len(frames_arr)
            anchors = list(range(n - 1, -1, -5))[::-1]
            if anchors and anchors[0] != 0:
                anchors = [0] + anchors
            offsets = np.arange(-30, 1, 2)  # 16 strictly past frames (3.0s @ 5 FPS)
            windows = [frames_arr[np.clip(a + offsets, 0, a)] for a in anchors]
            anchor_ts = np.array([ts_10[a] for a in anchors], dtype=np.float32)

            win_arr = np.stack(windows, axis=0)  # (M, 16, 224, 224, 3)
            emb_chunks: list[torch.Tensor] = []
            v_bs = 4 if self.device.type == "cpu" else 16
            for i in range(0, len(win_arr), v_bs):
                b = torch.from_numpy(win_arr[i : i + v_bs]).to(self.device, non_blocking=True)
                b = b.permute(0, 1, 4, 2, 3).float() / 255.0
                b = (b - v_mean) / v_std
                with torch.amp.autocast(device_type=self.device.type, dtype=torch.float16, enabled=(self.device.type == "cuda")):
                    out = vmae_enc(pixel_values=b).last_hidden_state.mean(dim=1)
                emb_chunks.append(out.float())
            seq = torch.cat(emb_chunks, dim=0).unsqueeze(0)  # (1, M, 768)
            logits = module(seq).squeeze(0)
            raw_probs = torch.sigmoid(logits).cpu().numpy().astype(np.float32)
            all_ts = [anchor_ts]
            sample_fps = 2.0  # 0.5s causal stride
        elif arch_name == "CausalCNNLSTM":
            encoder = self._get_convnext_encoder()
            feat_chunks: list[torch.Tensor] = []
            for frames_rgb, ts_chunk, s_fps, dur in _iter_sampled_chunks(video_path, sample_fps=sample_fps, chunk_size=48, max_time_sec=max_time_sec):
                src_fps, duration = s_fps, dur
                all_ts.append(ts_chunk)
                x = torch.from_numpy(frames_rgb).to(self.device, non_blocking=True)
                x = x.permute(0, 3, 1, 2).float() / 255.0
                x = (x - self._mean_t) / self._std_t
                with torch.amp.autocast(device_type=self.device.type, dtype=torch.float16, enabled=(self.device.type == "cuda")):
                    feats = encoder(x)  # (B, 768)
                feat_chunks.append(feats.float())

            if not feat_chunks:
                raise RuntimeError(f"No frames decoded from {video_path}")
            seq = torch.cat(feat_chunks, dim=0).unsqueeze(0)  # (1, T, 768)
            logits = module(seq).squeeze(0)  # (T,)
            raw_probs = torch.sigmoid(logits).cpu().numpy().astype(np.float32)
        else:
            # CausalTSMResNet34 end-to-end streaming inference (overlap 1 past frame per chunk or full clip)
            frame_tensors: list[torch.Tensor] = []
            for frames_rgb, ts_chunk, s_fps, dur in _iter_sampled_chunks(video_path, sample_fps=sample_fps, chunk_size=32, max_time_sec=max_time_sec):
                src_fps, duration = s_fps, dur
                all_ts.append(ts_chunk)
                x = torch.from_numpy(frames_rgb).permute(0, 3, 1, 2).float() / 255.0
                x = (x - self._mean_t.cpu()) / self._std_t.cpu()
                frame_tensors.append(x)

            if not frame_tensors:
                raise RuntimeError(f"No frames decoded from {video_path}")
            all_frames = torch.cat(frame_tensors, dim=0)  # (T, 3, 224, 224)
            # Process in causal chunks of 60 frames with 4-frame causal overlap to stay safely under 6 GB VRAM
            prob_chunks: list[np.ndarray] = []
            chunk_t = 60
            overlap = 4
            n_total = len(all_frames)
            start = 0
            while start < n_total:
                ctx_start = max(0, start - overlap)
                end = min(n_total, start + chunk_t)
                sub = all_frames[ctx_start:end].unsqueeze(0).to(self.device)
                with torch.amp.autocast(device_type=self.device.type, dtype=torch.float16, enabled=(self.device.type == "cuda")):
                    logits = module(sub).squeeze(0)
                probs_sub = torch.sigmoid(logits.float()).cpu().numpy()
                keep_from = start - ctx_start
                prob_chunks.append(probs_sub[keep_from:])
                start = end
            raw_probs = np.concatenate(prob_chunks, axis=0).astype(np.float32)

        timestamps = np.concatenate(all_ts, axis=0).astype(np.float32)
        smooth_probs = causal_ema(raw_probs, alpha=ema_alpha)
        first_alert, segments = extract_alert_segments(timestamps, smooth_probs, threshold=threshold, min_consecutive=min_consecutive)

        peak_idx = int(np.argmax(smooth_probs))
        peak_risk = float(smooth_probs[peak_idx])
        peak_time = float(timestamps[peak_idx])

        elapsed = time.perf_counter() - t0
        n_sampled = len(timestamps)
        ms_per_frame = (elapsed * 1000.0) / max(1, n_sampled)
        eff_video_fps = (duration * src_fps) / max(elapsed, 1e-6) if duration > 0 else n_sampled / max(elapsed, 1e-6)

        annotated_path_str: str | None = None
        if render_output_path is not None:
            render_annotated_video(
                src_video=video_path,
                out_video=render_output_path,
                timestamps=timestamps,
                probs=smooth_probs,
                threshold=threshold,
                model_label=entry["label"],
                first_alert_time=first_alert,
            )
            annotated_path_str = str(render_output_path)

        return InferenceResult(
            model_id=model_id,
            model_label=entry["label"],
            device=str(self.device),
            duration_sec=duration if duration > 0 else float(timestamps[-1]),
            source_fps=src_fps,
            sample_fps=sample_fps,
            n_sampled_frames=n_sampled,
            timestamps=timestamps.tolist(),
            raw_probs=raw_probs.tolist(),
            smooth_probs=smooth_probs.tolist(),
            threshold=threshold,
            threshold_mode=threshold_mode,
            alert_triggered=(first_alert is not None),
            first_alert_time=first_alert,
            peak_risk=peak_risk,
            peak_risk_time=peak_time,
            alert_segments=segments,
            inference_time_sec=elapsed,
            ms_per_sampled_frame=ms_per_frame,
            effective_video_fps=eff_video_fps,
            annotated_video_path=annotated_path_str,
        )


def render_annotated_video(
    src_video: str | Path,
    out_video: str | Path,
    timestamps: np.ndarray,
    probs: np.ndarray,
    threshold: float,
    model_label: str,
    first_alert_time: float | None,
) -> Path:
    """Render dashcam video with live ADAS early-warning HUD & scrolling risk curve."""
    out_path = Path(out_video)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    cap = cv2.VideoCapture(str(src_video))
    fps = float(cap.get(cv2.CAP_PROP_FPS) or 30.0)
    w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH) or 1280)
    h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT) or 720)

    # Cap render width at 960px for fast writing & smooth browser playback
    scale = min(1.0, 960.0 / max(1, w))
    out_w, out_h = int(round(w * scale)), int(round(h * scale))
    out_w -= out_w % 2
    out_h -= out_h % 2

    # Use universal mp4v codec cleanly without missing-OpenH264 warnings on Windows
    writer = None
    for codec in ("mp4v", "avc1", "H264"):
        wr = cv2.VideoWriter(str(out_path), cv2.VideoWriter_fourcc(*codec), fps, (out_w, out_h))
        if wr.isOpened():
            writer = wr
            break
    if writer is None:
        cap.release()
        raise RuntimeError("Could not initialize OpenCV VideoWriter.")

    ts_max = float(timestamps[-1]) if len(timestamps) > 0 else 1.0
    frame_idx = 0

    try:
        while True:
            ret, frame = cap.read()
            if not ret:
                break
            if scale < 0.999:
                frame = cv2.resize(frame, (out_w, out_h), interpolation=cv2.INTER_AREA)

            t_now = frame_idx / fps
            # Strictly causal lookup: latest prediction at timestamp <= t_now
            pos = int(np.searchsorted(timestamps, t_now, side="right")) - 1
            pos = max(0, min(len(probs) - 1, pos))
            risk = float(probs[pos])

            if risk >= threshold:
                status_text = "COLLISION WARNING!"
                color = (38, 38, 220)  # Red (BGR)
            elif risk >= threshold * 0.72:
                status_text = "CAUTION - ELEVATED RISK"
                color = (11, 158, 245)  # Amber (BGR)
            else:
                status_text = "SAFE DRIVING"
                color = (110, 180, 30)  # Green (BGR)

            # Semi-transparent top HUD bar
            overlay = frame.copy()
            cv2.rectangle(overlay, (0, 0), (out_w, 54), (15, 20, 30), -1)
            # Semi-transparent bottom sparkline panel
            panel_h = 84
            cv2.rectangle(overlay, (0, out_h - panel_h), (out_w, out_h), (15, 20, 30), -1)
            cv2.addWeighted(overlay, 0.72, frame, 0.28, 0, frame)

            # Border flash on active warning
            if risk >= threshold:
                cv2.rectangle(frame, (3, 3), (out_w - 4, out_h - 4), color, 6)

            # Status pill + metrics text
            cv2.rectangle(frame, (14, 10), (265, 44), color, -1)
            cv2.putText(frame, status_text, (24, 33), cv2.FONT_HERSHEY_SIMPLEX, 0.62, (255, 255, 255), 2, cv2.LINE_AA)
            cv2.putText(
                frame,
                f"Risk: {risk * 100:5.1f}%  |  Thr: {threshold * 100:4.1f}%  |  t = {t_now:5.2f}s",
                (285, 33),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.60,
                (235, 240, 248),
                1,
                cv2.LINE_AA,
            )

            # Bottom risk curve up to current frame (strictly causal visualization!)
            gx0, gx1 = 20, out_w - 20
            gy0, gy1 = out_h - panel_h + 14, out_h - 14
            # Threshold line
            ty = int(gy1 - threshold * (gy1 - gy0))
            cv2.line(frame, (gx0, ty), (gx1, ty), (0, 165, 255), 1, cv2.LINE_AA)

            if pos >= 1:
                pts = []
                for k in range(pos + 1):
                    px = int(gx0 + (float(timestamps[k]) / max(ts_max, 1e-3)) * (gx1 - gx0))
                    py = int(gy1 - float(probs[k]) * (gy1 - gy0))
                    pts.append((px, py))
                cv2.polylines(frame, [np.array(pts, dtype=np.int32)], False, (96, 225, 255), 2, cv2.LINE_AA)
                cv2.circle(frame, pts[-1], 4, color, -1)

            cv2.putText(
                frame,
                f"CV-31 | {model_label}" + (f" | First Alert: {first_alert_time:.2f}s" if first_alert_time is not None and t_now >= first_alert_time else ""),
                (gx0, out_h - panel_h + 12),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.42,
                (180, 195, 215),
                1,
                cv2.LINE_AA,
            )

            writer.write(frame)
            frame_idx += 1
    finally:
        cap.release()
        writer.release()

    return out_path
