"""ONE-SHOT FROZEN EXTERNAL TEST EVALUATION (Step 6 ONLY — DO NOT RUN DURING TRAINING/TUNING).

Evaluates frozen Kaggle checkpoints & frozen Validation-calibrated thresholds
strictly ONCE on the untouched held-out `test_videos/` directory:
  - test_videos/binh_thuong/*.mp4 (label = 0)
  - test_videos/tai_nan/*.mp4     (label = 1)

Outputs:
  - artifacts/metrics/external_test_results.json
  - artifacts/metrics/external_test_per_video.csv
  - artifacts/exports/demo_videos/*.mp4 (annotated ADAS demo videos)
  - updates web/src/data/benchmarks.json -> external_test
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, confusion_matrix, f1_score, precision_score, recall_score, roc_auc_score

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.adas_object_engine import ADASObjectEngine
from src.inference import CV31InferenceEngine


def collect_external_videos(test_root: Path) -> list[tuple[Path, int, str]]:
    items: list[tuple[Path, int, str]] = []
    for folder, label, cat in [("binh_thuong", 0, "Normal"), ("tai_nan", 1, "Accident")]:
        d = test_root / folder
        if not d.exists():
            continue
        for vp in sorted(d.glob("*.mp4")):
            items.append((vp, label, cat))
    return items


def main() -> None:
    parser = argparse.ArgumentParser(description="Frozen one-shot evaluation on external test_videos/.")
    parser.add_argument("--confirm-frozen", action="store_true", required=True, help="Confirm all models & thresholds are frozen before running.")
    parser.add_argument("--threshold-mode", default="fpr10", choices=["fpr5", "fpr10", "best_f1"])
    parser.add_argument("--ema-alpha", type=float, default=0.65)
    parser.add_argument("--min-consecutive", type=int, default=2)
    parser.add_argument("--render-demos", action="store_true", help="Render annotated ADAS demo videos for the best model.")
    args = parser.parse_args()

    test_root = PROJECT_ROOT / "test_videos"
    videos = collect_external_videos(test_root)
    if not videos:
        raise FileNotFoundError(f"No videos found under {test_root}")

    engine = CV31InferenceEngine(artifacts_dir=PROJECT_ROOT / "artifacts")
    available_models = engine.discover_models()
    if not available_models:
        raise RuntimeError("No trained checkpoints found in artifacts/checkpoints/.")

    demo_dir = PROJECT_ROOT / "artifacts" / "exports" / "demo_videos"
    demo_dir.mkdir(parents=True, exist_ok=True)

    summary_models = []
    per_video_rows = []

    # 1. Evaluate all frozen Kaggle baselines / models
    for m_idx, m_info in enumerate(available_models):
        mid = m_info["id"]
        print(f"\n=== Frozen External Evaluation: {m_info['label']} ({mid}) ===")
        y_true = []
        y_score = []
        y_pred = []
        latencies = []
        eff_fps_list = []

        for vp, label, cat in videos:
            out_demo = (demo_dir / f"{vp.stem}_demo.mp4") if (args.render_demos and m_idx == 0) else None
            res = engine.predict_video(
                video_path=vp,
                model_id=mid,
                threshold_mode=args.threshold_mode,
                ema_alpha=args.ema_alpha,
                min_consecutive=args.min_consecutive,
                render_output_path=out_demo,
            )
            pred_label = 1 if res.alert_triggered else 0
            y_true.append(label)
            y_score.append(res.peak_risk)
            y_pred.append(pred_label)
            latencies.append(res.ms_per_sampled_frame)
            eff_fps_list.append(res.effective_video_fps)

            per_video_rows.append(
                {
                    "model_id": mid,
                    "model_label": m_info["label"],
                    "video_name": vp.name,
                    "category": cat,
                    "true_label": label,
                    "pred_label": pred_label,
                    "correct": int(pred_label == label),
                    "peak_risk": round(res.peak_risk, 4),
                    "peak_risk_time": round(res.peak_risk_time, 3),
                    "first_alert_time": res.first_alert_time,
                    "threshold": round(res.threshold, 4),
                    "duration_sec": round(res.duration_sec, 2),
                    "ms_per_frame": round(res.ms_per_sampled_frame, 2),
                    "effective_fps": round(res.effective_video_fps, 2),
                }
            )
            status = "OK" if pred_label == label else "MISS"
            print(
                f"  [{status:4s}] {vp.name:36s} | true={label} pred={pred_label} | "
                f"peak={res.peak_risk:.3f}@{res.peak_risk_time:.1f}s | alert={res.first_alert_time} | {res.effective_video_fps:.1f} FPS"
            )

        tn, fp, fn, tp = confusion_matrix(y_true, y_pred, labels=[0, 1]).ravel()
        fpr = float(fp / max(1, fp + tn))
        m_summary = {
            "model_id": mid,
            "model_label": m_info["label"],
            "device": str(engine.device),
            "threshold_mode": args.threshold_mode,
            "threshold": float(m_info["calibrated_thresholds"].get(args.threshold_mode, 0.5)),
            "n_videos": len(videos),
            "n_accident": int(sum(y_true)),
            "n_normal": int(len(y_true) - sum(y_true)),
            "AP": float(average_precision_score(y_true, y_score)),
            "ROC_AUC": float(roc_auc_score(y_true, y_score)),
            "Accuracy": float((tp + tn) / len(y_true)),
            "Precision": float(precision_score(y_true, y_pred, zero_division=0)),
            "Recall": float(recall_score(y_true, y_pred, zero_division=0)),
            "F1": float(f1_score(y_true, y_pred, zero_division=0)),
            "FPR": fpr,
            "TP": int(tp),
            "FP": int(fp),
            "TN": int(tn),
            "FN": int(fn),
            "mean_ms_per_frame": float(np.mean(latencies)),
            "mean_effective_fps": float(np.mean(eff_fps_list)),
        }
        summary_models.append(m_summary)
        print("Summary:", json.dumps(m_summary, indent=2))

    # 2. Evaluate Frozen Hybrid ADAS Object-Centric Engine (YOLO11s-960 + ByteTrack + Ego-TTC + V2V + Causal TSM)
    import cv2
    ckpts = PROJECT_ROOT / "artifacts" / "checkpoints"
    adas = ADASObjectEngine(
        yolo_weights=str(ckpts / "yolo11s.pt") if (ckpts / "yolo11s.pt").exists() else "yolo11s.pt",
        tsm_checkpoint=ckpts / "best_tsm_resnet34_bce.pt" if (ckpts / "best_tsm_resnet34_bce.pt").exists() else None,
        imgsz=960,
        conf=0.22,
    )
    print(f"\n=== Frozen External Evaluation: Hybrid ADAS (YOLO11s + ByteTrack + V2V + TSM) on {adas.device_str} ===")
    y_true, y_score, y_pred, lats = [], [], [], []
    danger_thr = 0.72
    for vp, label, cat in videos:
        adas.reset()
        cap = cv2.VideoCapture(str(vp))
        src_fps = float(cap.get(cv2.CAP_PROP_FPS) or 30.0)
        stride = max(1, int(round(src_fps / 10.0)))  # 10 FPS causal evaluation
        idx = 0
        peak_r, peak_t, first_alert, first_reason = 0.0, 0.0, None, ""
        vid_lats = []
        while True:
            if not cap.grab():
                break
            if idx % stride == 0:
                ok, frame = cap.retrieve()
                if not ok or frame is None:
                    break
                t_sec = idx / src_fps
                out = adas.step_frame(frame, t_sec=t_sec, enable_deep_fusion=True, caution_threshold=0.45, danger_threshold=danger_thr)
                vid_lats.append(out["latency_ms"])
                if out["risk_total"] > peak_r:
                    peak_r = out["risk_total"]
                    peak_t = t_sec
                if first_alert is None and out["level"] >= 2:
                    first_alert = t_sec
                    first_reason = out["primary_reason"]
            idx += 1
        cap.release()
        pred_label = 1 if first_alert is not None else 0
        mean_lat = float(np.mean(vid_lats)) if vid_lats else 0.0
        eff_fps = 1000.0 / max(mean_lat, 1e-3)
        y_true.append(label)
        y_score.append(peak_r)
        y_pred.append(pred_label)
        lats.append(mean_lat)
        per_video_rows.append(
            {
                "model_id": "hybrid_adas_yolo_v2v_tsm",
                "model_label": "Hybrid ADAS (YOLO11s + ByteTrack + V2V + TSM)",
                "video_name": vp.name,
                "category": cat,
                "true_label": label,
                "pred_label": pred_label,
                "correct": int(pred_label == label),
                "peak_risk": round(peak_r, 4),
                "peak_risk_time": round(peak_t, 3),
                "first_alert_time": round(first_alert, 3) if first_alert is not None else None,
                "threshold": danger_thr,
                "duration_sec": round(idx / src_fps, 2),
                "ms_per_frame": round(mean_lat, 2),
                "effective_fps": round(eff_fps, 2),
            }
        )
        status = "OK" if pred_label == label else "MISS"
        print(f"  [{status:4s}] {vp.name:36s} | true={label} pred={pred_label} | peak={peak_r:.3f}@{peak_t:.1f}s | {mean_lat:.1f}ms ({eff_fps:.1f} FPS) | {first_reason}")

    tn, fp, fn, tp = confusion_matrix(y_true, y_pred, labels=[0, 1]).ravel()
    mean_ms = float(np.mean(lats))
    adas_summary = {
        "model_id": "hybrid_adas_yolo_v2v_tsm",
        "model_label": "Hybrid ADAS (YOLO11s + ByteTrack + V2V + TSM)",
        "device": adas.device_str,
        "threshold_mode": "danger_0.72",
        "threshold": danger_thr,
        "n_videos": len(videos),
        "n_accident": int(sum(y_true)),
        "n_normal": int(len(y_true) - sum(y_true)),
        "AP": float(average_precision_score(y_true, y_score)),
        "ROC_AUC": float(roc_auc_score(y_true, y_score)),
        "Accuracy": float((tp + tn) / len(y_true)),
        "Precision": float(precision_score(y_true, y_pred, zero_division=0)),
        "Recall": float(recall_score(y_true, y_pred, zero_division=0)),
        "F1": float(f1_score(y_true, y_pred, zero_division=0)),
        "FPR": float(fp / max(1, fp + tn)),
        "TP": int(tp),
        "FP": int(fp),
        "TN": int(tn),
        "FN": int(fn),
        "mean_ms_per_frame": mean_ms,
        "mean_effective_fps": float(1000.0 / max(mean_ms, 1e-3)),
    }
    summary_models.append(adas_summary)
    print("Summary:", json.dumps(adas_summary, indent=2))

    metrics_dir = PROJECT_ROOT / "artifacts" / "metrics"
    metrics_dir.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(per_video_rows).to_csv(metrics_dir / "external_test_per_video.csv", index=False)
    payload = {"models": summary_models, "per_video": per_video_rows}
    (metrics_dir / "external_test_results.json").write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")

    web_bench = PROJECT_ROOT / "web" / "src" / "data" / "benchmarks.json"
    if web_bench.exists():
        b = json.loads(web_bench.read_text(encoding="utf-8"))
        b["external_test"] = summary_models
        web_bench.write_text(json.dumps(b, indent=2, ensure_ascii=False), encoding="utf-8")
    print("\nSaved frozen external test evaluation results cleanly.")


if __name__ == "__main__":
    main()
