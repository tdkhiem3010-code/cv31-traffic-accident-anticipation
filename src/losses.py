"""Loss functions for CV-31 controlled ablation (RQ2): BCE, ExpLoss, and AdaLEA.

All losses operate on per-frame logits of shape (B, T) with boolean frame mask (B, T)
and exact time-to-event in seconds `time_to_event` of shape (B, T) (for positive clips).
"""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F


class FrameBCELoss(nn.Module):
    """Standard binary cross-entropy baseline.

    For positive videos, frames within `pos_window_sec` before `time_of_event`
    (or after `time_of_alert`) are labeled 1, while earlier normal driving frames
    can optionally be treated as 0 (hard negatives) or weighted uniformly.
    """

    def __init__(self, pos_window_sec: float = 3.0, pos_weight: float = 1.0) -> None:
        super().__init__()
        self.pos_window_sec = float(pos_window_sec)
        self.pos_weight = float(pos_weight)

    def forward(
        self,
        logits: torch.Tensor,
        targets: torch.Tensor,
        time_to_event: torch.Tensor,
        valid_mask: torch.Tensor,
    ) -> torch.Tensor:
        """Compute masked per-frame BCE loss.

        Args:
            logits: (B, T) raw logits before sigmoid.
            targets: (B,) binary video labels in {0, 1}.
            time_to_event: (B, T) seconds remaining until `time_of_event` (>= 0).
            valid_mask: (B, T) boolean mask indicating valid (non-padded) frames.
        """
        video_pos = targets.unsqueeze(1).bool()  # (B, 1)
        frame_targets = (video_pos & (time_to_event <= self.pos_window_sec)).float()

        bce = F.binary_cross_entropy_with_logits(logits, frame_targets, reduction="none")
        weights = torch.where(frame_targets > 0.5, self.pos_weight, 1.0)
        masked_loss = bce * weights * valid_mask.float()
        return masked_loss.sum() / valid_mask.float().sum().clamp_min(1.0)


class ExponentialAnticipationLoss(nn.Module):
    """Exponential Loss (Chan et al., ACCV 2016) & AdaLEA (Suzuki et al., CVPR 2018).

    For positive videos, penalizes late predictions exponentially closer to the event:
        w_pos(t) = exp(-max(0, (time_to_event(t) - lead_shift) / tau_decay))
    For AdaLEA, update `lead_shift` after each validation epoch using the validation mTTA
    (clamped to `max_lead_shift`) so the model progressively learns earlier cues without
    exploding false positives.
    """

    def __init__(
        self,
        tau_decay: float = 2.0,
        lead_shift: float = 0.0,
        max_lead_shift: float = 2.5,
        pos_scale: float = 1.5,
        neg_early_weight: float = 0.25,
        early_safe_margin_sec: float = 6.0,
        mode: str = "exploss",
    ) -> None:
        super().__init__()
        if mode not in {"exploss", "adalea"}:
            raise ValueError(f"Unsupported mode: {mode}. Use 'exploss' or 'adalea'.")
        self.mode = mode
        self.tau_decay = float(tau_decay)
        self.lead_shift = float(lead_shift)
        self.max_lead_shift = float(max_lead_shift)
        self.pos_scale = float(pos_scale)
        self.neg_early_weight = float(neg_early_weight)
        self.early_safe_margin_sec = float(early_safe_margin_sec)

    def update_adalea_shift(self, val_mtta: float, alpha: float = 0.5) -> float:
        """Update AdaLEA adaptive shift from Validation mTTA (called once per epoch)."""
        if self.mode != "adalea":
            return self.lead_shift
        target_shift = max(0.0, min(self.max_lead_shift, float(val_mtta)))
        self.lead_shift = (1.0 - alpha) * self.lead_shift + alpha * target_shift
        return self.lead_shift

    def forward(
        self,
        logits: torch.Tensor,
        targets: torch.Tensor,
        time_to_event: torch.Tensor,
        valid_mask: torch.Tensor,
    ) -> torch.Tensor:
        valid = valid_mask.float()
        video_pos = targets.unsqueeze(1).bool()  # (B, 1)

        # Positive loss: -log(sigmoid(z)) = softplus(-z)
        pos_nll = F.softplus(-logits)
        # Negative loss: -log(1 - sigmoid(z)) = softplus(z)
        neg_nll = F.softplus(logits)

        shift = self.lead_shift if self.mode == "adalea" else 0.0
        effective_dt = torch.clamp(time_to_event - shift, min=0.0)
        exp_weight = torch.exp(-effective_dt / max(self.tau_decay, 1e-4))

        # On positive videos: frames far before crash (> early_safe_margin_sec) act as soft negatives
        # to suppress false alarms during normal driving prior to the hazard.
        is_far_pre_event = video_pos & (time_to_event > self.early_safe_margin_sec)
        is_hazard_zone = video_pos & (~is_far_pre_event)

        loss_pos_zone = self.pos_scale * exp_weight * pos_nll * is_hazard_zone.float()
        loss_far_pre = self.neg_early_weight * neg_nll * is_far_pre_event.float()
        loss_neg_video = neg_nll * (~video_pos).float()

        total_loss = (loss_pos_zone + loss_far_pre + loss_neg_video) * valid
        return total_loss.sum() / valid.sum().clamp_min(1.0)


def build_loss(name: str, **kwargs) -> nn.Module:
    """Factory for controlled RQ2 loss comparison."""
    key = name.lower().strip()
    if key == "bce":
        return FrameBCELoss(**kwargs)
    if key == "exploss":
        return ExponentialAnticipationLoss(mode="exploss", **kwargs)
    if key == "adalea":
        return ExponentialAnticipationLoss(mode="adalea", **kwargs)
    raise ValueError(f"Unknown loss '{name}'. Choose from: bce, exploss, adalea.")
