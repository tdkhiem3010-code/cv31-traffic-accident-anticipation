"""Unit tests verifying causality, leak detection, losses, and metrics (no real videos touched)."""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import torch
import torchvision.models as tv_models

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.config import load_protocol
from src.losses import build_loss
from src.metrics import VideoPrediction, calibrate_thresholds_on_val, evaluate_predictions
from src.models import CausalCNNLSTM, CausalTSMNet


def test_causality_cnn_lstm_and_attention() -> None:
    torch.manual_seed(42)
    for use_attn in (False, True):
        model = CausalCNNLSTM(
            feature_dim=64,
            hidden_dim=32,
            num_layers=2,
            dropout=0.0,
            use_temporal_attention=use_attn,
            num_heads=4,
            attn_window_steps=10,
        ).eval()

        x1 = torch.randn(2, 25, 64)
        x2 = x1.clone()
        # Perturb strictly future frames t >= 12
        x2[:, 12:, :] = torch.randn(2, 13, 64) * 10.0

        with torch.no_grad():
            y1 = model(x1)
            y2 = model(x2)

        diff_past = (y1[:, :12] - y2[:, :12]).abs().max().item()
        diff_future = (y1[:, 12:] - y2[:, 12:]).abs().max().item()
        assert diff_past < 1e-6, f"Future leaked into past (use_attn={use_attn}): {diff_past}"
        assert diff_future > 1e-4, f"Future perturbation had no effect (use_attn={use_attn})"
    print("[PASS] CausalCNNLSTM (with & without CausalTemporalAttention) strictly causal.")


def test_causality_tsm() -> None:
    torch.manual_seed(42)
    backbone = tv_models.resnet18(weights=None)
    model = CausalTSMNet(backbone=backbone, feature_dim=512, hidden_dim=64, dropout=0.0).eval()

    x1 = torch.randn(1, 8, 3, 64, 64)
    x2 = x1.clone()
    x2[:, 4:, :, :, :] = torch.randn(1, 4, 3, 64, 64) * 5.0

    with torch.no_grad():
        y1 = model(x1)
        y2 = model(x2)

    diff_past = (y1[:, :4] - y2[:, :4]).abs().max().item()
    assert diff_past < 1e-5, f"TSM leaked future into past: {diff_past}"
    print("[PASS] CausalTSMNet strictly causal.")


def test_losses() -> None:
    torch.manual_seed(42)
    logits = torch.randn(4, 30, requires_grad=True)
    targets = torch.tensor([1, 1, 0, 0], dtype=torch.float32)
    # 10 FPS countdown from 3.0s to 0.1s
    tte = torch.linspace(3.0, 0.1, 30).unsqueeze(0).repeat(4, 1)
    mask = torch.ones(4, 30, dtype=torch.bool)
    mask[0, -5:] = False  # test variable-length padding mask

    for loss_name in ("bce", "exploss", "adalea"):
        loss_fn = build_loss(loss_name)
        if loss_name == "adalea":
            new_shift = loss_fn.update_adalea_shift(1.6)
            assert new_shift > 0.0
        val = loss_fn(logits, targets, tte, mask)
        assert torch.isfinite(val) and val.item() > 0.0
        val.backward()
        assert logits.grad is not None and torch.isfinite(logits.grad).all()
        logits.grad.zero_()
    print("[PASS] BCE, ExpLoss, and AdaLEA losses finite & differentiable.")


def test_metrics_and_leakage_guard() -> None:
    # Synthetic perfect-ish predictions vs noisy negatives
    preds = []
    ts = np.arange(0.0, 10.0, 0.1)  # 0.0 .. 9.9s
    for i in range(20):
        # Positive video with crash at 10.0s, risk rises cleanly starting at 7.5s
        p = np.clip(0.05 + 0.90 * np.exp(-np.maximum(0.0, 10.0 - ts - 0.5) / 1.5), 0.01, 0.99)
        preds.append(VideoPrediction(f"pos_{i}", 1, ts, p, time_of_event=10.0))
    for i in range(20):
        p = np.full_like(ts, 0.08 + 0.02 * (i % 5))
        preds.append(VideoPrediction(f"neg_{i}", 0, ts, p, time_of_event=None))

    calib = calibrate_thresholds_on_val(preds, target_fpr_levels=(0.05, 0.10))
    metrics = evaluate_predictions(preds, calibrated_thresholds=calib, safety_margin_sec=0.05)
    assert metrics["AP@0.5s"] > 0.95
    assert metrics["AP@2.0s"] > 0.95
    assert metrics["mTTA"] > 1.5
    assert metrics["Op_fpr5_FPR"] <= 0.05 + 1e-9

    # Verify leakage guard triggers if any timestamp >= time_of_event
    bad = VideoPrediction("leak_vid", 1, np.array([9.5, 10.1]), np.array([0.4, 0.9]), time_of_event=10.0)
    try:
        bad.validate(safety_margin_sec=0.05)
        raise AssertionError("Leakage guard failed to catch post-event frame!")
    except ValueError as err:
        assert "DATA LEAKAGE DETECTED" in str(err)

    cfg = load_protocol()
    assert cfg["seed"] == 42 and cfg["video"]["sample_fps"] == 10.0
    print("[PASS] Metrics, Val threshold calibration, protocol config, and leakage guard verified.")


if __name__ == "__main__":
    test_causality_cnn_lstm_and_attention()
    test_causality_tsm()
    test_losses()
    test_metrics_and_leakage_guard()
    print("\nALL CORE TESTS PASSED!")
