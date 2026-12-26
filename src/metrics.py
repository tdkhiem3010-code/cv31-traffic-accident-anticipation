"""Evaluation metrics for Vision-based Traffic Accident Anticipation (CV-31).

Implements leak-free multi-horizon AP, standard Vision-TAA mTTA / TTA@R80,
video-level FPR, and Validation-set threshold calibration.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Iterable, Sequence

import numpy as np
from sklearn.metrics import average_precision_score, roc_auc_score


@dataclass
class VideoPrediction:
    """Causal per-frame risk predictions for a single video."""

    video_id: str
    target: int  # 1 = collision/near-miss, 0 = normal driving
    timestamps: np.ndarray  # shape (T,), strictly increasing seconds
    probs: np.ndarray  # shape (T,), causal risk probabilities in [0, 1]
    time_of_event: float | None = None  # seconds (required when target == 1)
    time_of_alert: float | None = None  # optional ground-truth alert timestamp

    def validate(self, safety_margin_sec: float = 0.0) -> None:
        if self.timestamps.ndim != 1 or self.probs.ndim != 1:
            raise ValueError(f"Video {self.video_id}: timestamps and probs must be 1D.")
        if len(self.timestamps) != len(self.probs) or len(self.timestamps) == 0:
            raise ValueError(f"Video {self.video_id}: mismatched or empty sequence.")
        if np.any(np.diff(self.timestamps) < -1e-6):
            raise ValueError(f"Video {self.video_id}: timestamps must be non-decreasing.")
        if self.target == 1:
            if self.time_of_event is None or np.isnan(self.time_of_event):
                raise ValueError(f"Positive video {self.video_id} missing time_of_event.")
            max_t = float(self.timestamps[-1])
            if max_t > float(self.time_of_event) - safety_margin_sec + 1e-4:
                raise ValueError(
                    f"DATA LEAKAGE DETECTED in {self.video_id}: "
                    f"max_t={max_t:.3f}s exceeds time_of_event={self.time_of_event:.3f}s"
                )


def _video_score_at_horizon(pred: VideoPrediction, horizon_sec: float) -> float:
    """Max causal risk probability strictly at or before (event_end - horizon_sec)."""
    if pred.target == 1:
        assert pred.time_of_event is not None
        cutoff = float(pred.time_of_event) - float(horizon_sec)
    else:
        # Matched end truncation for negative videos to avoid length bias
        cutoff = float(pred.timestamps[-1]) - float(horizon_sec)

    mask = pred.timestamps <= cutoff + 1e-6
    if not np.any(mask):
        # Fallback to earliest available frame if clip is shorter than horizon
        return float(pred.probs[0])
    return float(np.max(pred.probs[mask]))


def compute_horizon_ap(
    predictions: Sequence[VideoPrediction],
    horizons_sec: Iterable[float] = (0.5, 1.0, 1.5, 2.0),
) -> dict[str, float]:
    """Compute Average Precision (and ROC-AUC) at each pre-event horizon H."""
    y_true = np.array([p.target for p in predictions], dtype=np.int32)
    results: dict[str, float] = {}
    ap_values: list[float] = []

    for h in horizons_sec:
        scores = np.array([_video_score_at_horizon(p, h) for p in predictions], dtype=np.float64)
        ap = float(average_precision_score(y_true, scores))
        auc = float(roc_auc_score(y_true, scores))
        key = f"{h:.1f}s"
        results[f"AP@{key}"] = ap
        results[f"AUC@{key}"] = auc
        ap_values.append(ap)

    results["mAP_horizons"] = float(np.mean(ap_values)) if ap_values else 0.0
    return results


def _evaluate_at_threshold(
    predictions: Sequence[VideoPrediction],
    threshold: float,
    tta_window_sec: float = 5.0,
) -> dict[str, float]:
    """Compute TP, FP, Recall, Precision, FPR, and mean TTA at a fixed threshold."""
    tp = 0
    fn = 0
    fp = 0
    tn = 0
    ttas: list[float] = []

    for pred in predictions:
        if pred.target == 1:
            assert pred.time_of_event is not None
            t_ev = float(pred.time_of_event)
            # Standard anticipation evaluation window [t_event - W, t_event)
            win_mask = (pred.timestamps >= t_ev - tta_window_sec - 1e-6) & (pred.timestamps < t_ev)
            if not np.any(win_mask):
                win_mask = pred.timestamps < t_ev
            win_t = pred.timestamps[win_mask]
            win_p = pred.probs[win_mask]

            hits = np.where(win_p >= threshold)[0]
            if len(hits) > 0:
                tp += 1
                first_t = float(win_t[hits[0]])
                ttas.append(max(0.0, min(tta_window_sec, t_ev - first_t)))
            else:
                fn += 1
        else:
            # Video-level false positive: any frame in the normal clip crosses threshold
            if np.any(pred.probs >= threshold):
                fp += 1
            else:
                tn += 1

    n_pos = tp + fn
    n_neg = fp + tn
    recall = tp / n_pos if n_pos > 0 else 0.0
    precision = tp / (tp + fp) if (tp + fp) > 0 else 1.0
    fpr = fp / n_neg if n_neg > 0 else 0.0
    f1 = (2 * precision * recall / (precision + recall)) if (precision + recall) > 0 else 0.0
    mean_tta = float(np.mean(ttas)) if ttas else 0.0

    return {
        "threshold": float(threshold),
        "recall": float(recall),
        "precision": float(precision),
        "fpr": float(fpr),
        "f1": float(f1),
        "mean_tta": mean_tta,
        "tp": tp,
        "fp": fp,
        "tn": tn,
        "fn": fn,
    }


def evaluate_predictions(
    predictions: Sequence[VideoPrediction],
    horizons_sec: Sequence[float] = (0.5, 1.0, 1.5, 2.0),
    tta_window_sec: float = 5.0,
    target_fpr_levels: Sequence[float] = (0.05, 0.10),
    target_recall_for_tta: float = 0.80,
    calibrated_thresholds: dict[str, float] | None = None,
    safety_margin_sec: float = 0.0,
) -> dict[str, float]:
    """Run full Vision-TAA evaluation suite with leakage assertion.

    If `calibrated_thresholds` is provided (tuned strictly on Val), evaluates
    operating-point Recall, Precision, FPR, F1, and TTA at those frozen thresholds.
    """
    for pred in predictions:
        pred.validate(safety_margin_sec=safety_margin_sec)

    y_true = np.array([p.target for p in predictions], dtype=np.int32)

    # 1. Overall pre-event AP (max risk within the anticipation window for pos, full clip for neg)
    overall_scores = []
    for pred in predictions:
        if pred.target == 1:
            assert pred.time_of_event is not None
            t_ev = float(pred.time_of_event)
            mask = (pred.timestamps >= t_ev - tta_window_sec - 1e-6) & (pred.timestamps < t_ev)
            if not np.any(mask):
                mask = pred.timestamps < t_ev
            overall_scores.append(float(np.max(pred.probs[mask])))
        else:
            overall_scores.append(float(np.max(pred.probs)))

    overall_scores_arr = np.array(overall_scores, dtype=np.float64)
    metrics: dict[str, float] = {
        "AP_overall": float(average_precision_score(y_true, overall_scores_arr)),
        "AUC_overall": float(roc_auc_score(y_true, overall_scores_arr)),
    }

    # 2. Multi-horizon AP@0.5s / 1.0s / 1.5s / 2.0s
    metrics.update(compute_horizon_ap(predictions, horizons_sec=horizons_sec))

    # 3. Sweep thresholds over unique score quantiles for mTTA & TTA@R80
    thresholds = np.unique(
        np.concatenate([np.linspace(0.0, 1.0, 201), overall_scores_arr])
    )
    thresholds = np.sort(thresholds)[::-1]  # high -> low threshold (increasing recall)

    recalls: list[float] = []
    precisions: list[float] = []
    fprs: list[float] = []
    ttas: list[float] = []

    for tau in thresholds:
        st = _evaluate_at_threshold(predictions, float(tau), tta_window_sec=tta_window_sec)
        recalls.append(st["recall"])
        precisions.append(st["precision"])
        fprs.append(st["fpr"])
        ttas.append(st["mean_tta"])

    recalls_arr = np.array(recalls)
    fprs_arr = np.array(fprs)
    ttas_arr = np.array(ttas)

    # mTTA: area under TTA-Recall curve (Chan 2016 / Bao 2020 protocol)
    # Sort by recall ascending and integrate via trapezoidal rule
    order = np.argsort(recalls_arr)
    r_sorted = recalls_arr[order]
    t_sorted = ttas_arr[order]
    # Take unique recall points (keep max TTA at each recall)
    unique_r, inv = np.unique(r_sorted, return_inverse=True)
    max_t_per_r = np.zeros_like(unique_r)
    for idx_u in range(len(unique_r)):
        max_t_per_r[idx_u] = np.max(t_sorted[inv == idx_u])
    if len(unique_r) > 1 and unique_r[-1] > 0:
        _trapz = getattr(np, "trapezoid", None) or np.trapz
        mtta = float(_trapz(max_t_per_r, unique_r) / unique_r[-1])
    else:
        mtta = 0.0
    metrics["mTTA"] = mtta

    # TTA@R80 & FPR@R80: threshold achieving >= target_recall_for_tta with lowest FPR (highest threshold)
    r_idx = np.where(recalls_arr >= target_recall_for_tta - 1e-9)[0]
    if len(r_idx) > 0:
        best_r80 = r_idx[0]  # highest threshold since thresholds sorted descending
        metrics[f"TTA@R{int(target_recall_for_tta * 100)}"] = float(ttas_arr[best_r80])
        metrics[f"FPR@R{int(target_recall_for_tta * 100)}"] = float(fprs_arr[best_r80])
        metrics[f"Tau@R{int(target_recall_for_tta * 100)}"] = float(thresholds[best_r80])
    else:
        metrics[f"TTA@R{int(target_recall_for_tta * 100)}"] = 0.0
        metrics[f"FPR@R{int(target_recall_for_tta * 100)}"] = 1.0

    # Oracle/split-level Recall & TTA at target FPR budgets (e.g. FPR <= 5%, 10%)
    for fpr_budget in target_fpr_levels:
        tag = f"FPR{int(round(fpr_budget * 100))}"
        valid_idx = np.where(fprs_arr <= fpr_budget + 1e-9)[0]
        if len(valid_idx) > 0:
            # Lowest threshold (last index) that still keeps FPR <= budget maximizes recall
            chosen = valid_idx[-1]
            metrics[f"Recall@{tag}"] = float(recalls_arr[chosen])
            metrics[f"TTA@{tag}"] = float(ttas_arr[chosen])
            metrics[f"CalibTau@{tag}"] = float(thresholds[chosen])
        else:
            metrics[f"Recall@{tag}"] = 0.0
            metrics[f"TTA@{tag}"] = 0.0
            metrics[f"CalibTau@{tag}"] = 1.0

    # 4. Frozen Val-calibrated operating points (for strictly unbiased Test reporting)
    if calibrated_thresholds:
        for name, tau in calibrated_thresholds.items():
            st = _evaluate_at_threshold(predictions, float(tau), tta_window_sec=tta_window_sec)
            metrics[f"Op_{name}_Recall"] = st["recall"]
            metrics[f"Op_{name}_Precision"] = st["precision"]
            metrics[f"Op_{name}_FPR"] = st["fpr"]
            metrics[f"Op_{name}_F1"] = st["f1"]
            metrics[f"Op_{name}_TTA"] = st["mean_tta"]

    return metrics


def calibrate_thresholds_on_val(
    val_predictions: Sequence[VideoPrediction],
    target_fpr_levels: Sequence[float] = (0.05, 0.10),
    tta_window_sec: float = 5.0,
) -> dict[str, float]:
    """Select operating thresholds strictly on Validation set (FPR-bounded and max-F1)."""
    all_probs = np.concatenate([p.probs for p in val_predictions])
    thresholds = np.unique(np.concatenate([np.linspace(0.05, 0.95, 181), np.quantile(all_probs, np.linspace(0.05, 0.99, 95))]))
    thresholds = np.sort(thresholds)[::-1]

    stats = [_evaluate_at_threshold(val_predictions, float(tau), tta_window_sec=tta_window_sec) for tau in thresholds]
    calib: dict[str, float] = {}

    # Best F1 threshold
    best_f1_st = max(stats, key=lambda s: (s["f1"], -s["fpr"]))
    calib["best_f1"] = float(best_f1_st["threshold"])

    # Highest-recall threshold keeping FPR <= budget on Val
    for fpr_budget in target_fpr_levels:
        tag = f"fpr{int(round(fpr_budget * 100))}"
        feasible = [s for s in stats if s["fpr"] <= fpr_budget + 1e-9]
        if feasible:
            best_st = max(feasible, key=lambda s: (s["recall"], s["mean_tta"], -s["fpr"]))
            calib[tag] = float(best_st["threshold"])
        else:
            calib[tag] = 0.95

    return calib
