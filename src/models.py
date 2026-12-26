"""Strictly causal temporal models for CV-31 Traffic Accident Anticipation.

Every model enforces causality: prediction at time step t depends ONLY on
frames [0 .. t] (or sliding causal window [t-W+1 .. t]) so that training,
validation, test, and real-time software inference match 100%.
"""

from __future__ import annotations

import math
import torch
import torch.nn as nn
import torch.nn.functional as F


class CausalTemporalAttention(nn.Module):
    """Strictly causal multi-head self-attention with local/past receptive field.

    At step t, attends ONLY to steps <= t (upper-triangular mask = -inf),
    optionally restricted to the most recent `window_steps` frames.
    Returns both context features and attention weights for interpretability.
    """

    def __init__(
        self,
        embed_dim: int,
        num_heads: int = 4,
        dropout: float = 0.2,
        window_steps: int = 30,
    ) -> None:
        super().__init__()
        if embed_dim % num_heads != 0:
            raise ValueError("embed_dim must be divisible by num_heads.")
        self.embed_dim = embed_dim
        self.num_heads = num_heads
        self.head_dim = embed_dim // num_heads
        self.window_steps = int(window_steps)

        self.qkv = nn.Linear(embed_dim, embed_dim * 3)
        self.out_proj = nn.Linear(embed_dim, embed_dim)
        self.norm1 = nn.LayerNorm(embed_dim)
        self.norm2 = nn.LayerNorm(embed_dim)
        self.dropout = nn.Dropout(dropout)
        self.ffn = nn.Sequential(
            nn.Linear(embed_dim, embed_dim * 2),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(embed_dim * 2, embed_dim),
            nn.Dropout(dropout),
        )

    def _causal_mask(self, seq_len: int, device: torch.device) -> torch.Tensor:
        idx = torch.arange(seq_len, device=device)
        # Allow key j <= query i, and within local causal window (i - j < window_steps)
        diff = idx.unsqueeze(1) - idx.unsqueeze(0)  # (T, T): i - j
        allowed = (diff >= 0) & (diff < self.window_steps)
        return allowed

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Args: x of shape (B, T, D). Returns (out (B, T, D), attn_weights (B, T, T))."""
        bsz, seq_len, dim = x.shape
        h = self.norm1(x)
        qkv = self.qkv(h).reshape(bsz, seq_len, 3, self.num_heads, self.head_dim)
        qkv = qkv.permute(2, 0, 3, 1, 4)  # (3, B, H, T, Dh)
        q, k, v = qkv[0], qkv[1], qkv[2]

        scores = torch.matmul(q, k.transpose(-2, -1)) / math.sqrt(self.head_dim)
        allowed = self._causal_mask(seq_len, x.device)
        scores = scores.masked_fill(~allowed.unsqueeze(0).unsqueeze(0), float("-inf"))

        attn = F.softmax(scores, dim=-1)
        attn_drop = self.dropout(attn)
        ctx = torch.matmul(attn_drop, v)  # (B, H, T, Dh)
        ctx = ctx.transpose(1, 2).contiguous().reshape(bsz, seq_len, dim)
        x = x + self.dropout(self.out_proj(ctx))
        x = x + self.ffn(self.norm2(x))
        # Mean attention across heads for visualization/interpretability
        return x, attn.mean(dim=1)


class CausalCNNLSTM(nn.Module):
    """Feature-sequence anticipation head for Baseline 1 (CNN-LSTM) & RQ2 ablation.

    Takes cached per-frame spatial features (B, T, feature_dim) and outputs
    strictly causal per-frame collision risk logits (B, T).
    Set `use_temporal_attention=False` for pure CNN-LSTM baseline,
    and `use_temporal_attention=True` for Causal Temporal Attention ablation.
    """

    def __init__(
        self,
        feature_dim: int = 768,
        hidden_dim: int = 256,
        num_layers: int = 2,
        dropout: float = 0.3,
        use_temporal_attention: bool = False,
        num_heads: int = 4,
        attn_window_steps: int = 30,
    ) -> None:
        super().__init__()
        self.use_temporal_attention = bool(use_temporal_attention)

        self.input_proj = nn.Sequential(
            nn.LayerNorm(feature_dim),
            nn.Linear(feature_dim, hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
        )
        # Strictly unidirectional (causal) LSTM
        self.lstm = nn.LSTM(
            input_size=hidden_dim,
            hidden_size=hidden_dim,
            num_layers=num_layers,
            batch_first=True,
            dropout=dropout if num_layers > 1 else 0.0,
            bidirectional=False,
        )
        self.temporal_attn = (
            CausalTemporalAttention(
                embed_dim=hidden_dim,
                num_heads=num_heads,
                dropout=dropout,
                window_steps=attn_window_steps,
            )
            if self.use_temporal_attention
            else None
        )
        self.head = nn.Sequential(
            nn.LayerNorm(hidden_dim),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, 1),
        )

    def forward(
        self,
        features: torch.Tensor,
        return_attention: bool = False,
    ) -> torch.Tensor | tuple[torch.Tensor, torch.Tensor | None]:
        """Args: features (B, T, D). Returns logits (B, T) (and optional attn)."""
        x = self.input_proj(features)
        h, _ = self.lstm(x)
        attn_weights = None
        if self.temporal_attn is not None:
            h, attn_weights = self.temporal_attn(h)
        logits = self.head(h).squeeze(-1)  # (B, T)
        if return_attention:
            return logits, attn_weights
        return logits


def causal_temporal_shift(x: torch.Tensor, fold_div: int = 8) -> torch.Tensor:
    """Strictly CAUSAL Temporal Shift Module (Online TSM, Lin et al., ICCV 2019).

    Unlike offline bidirectional TSM (which shifts channels from future frames t+1
    and would leak future accident cues!), online/causal TSM shifts a fraction
    (1/fold_div) of channels ONLY from past frame (t-1) to current frame (t).
    Args:
        x: Tensor of shape (B, T, C, H, W).
    """
    bsz, t_steps, channels, height, width = x.shape
    fold = channels // fold_div
    if fold == 0 or t_steps <= 1:
        return x
    out = x.clone()
    # Shift channels [0:fold] forward in time: out[:, t] receives x[:, t-1]
    out[:, 1:, :fold] = x[:, :-1, :fold]
    out[:, 0, :fold] = 0.0
    return out


class CausalTSMNet(nn.Module):
    """Baseline 2: Online/Causal TSM over a 2D CNN backbone (ResNet18/ResNet50).

    Injects causal temporal shift before each residual block stage so the model
    learns spatio-temporal motion cues with zero future leakage and real-time speed.
    """

    def __init__(
        self,
        backbone: nn.Module,
        feature_dim: int,
        hidden_dim: int = 256,
        dropout: float = 0.3,
        fold_div: int = 8,
    ) -> None:
        super().__init__()
        self.backbone = backbone
        self.fold_div = fold_div
        self.temporal_head = nn.Sequential(
            nn.LayerNorm(feature_dim),
            nn.Dropout(dropout),
            nn.Linear(feature_dim, hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, 1),
        )

    def _run_stage(self, stage: nn.Module, x: torch.Tensor) -> torch.Tensor:
        # x: (B, T, C, H, W)
        x = causal_temporal_shift(x, fold_div=self.fold_div)
        bsz, t_steps, c, h, w = x.shape
        y = stage(x.reshape(bsz * t_steps, c, h, w))
        _, c2, h2, w2 = y.shape
        return y.reshape(bsz, t_steps, c2, h2, w2)

    def forward(self, frames: torch.Tensor) -> torch.Tensor:
        """Args: frames (B, T, 3, H, W) normalized RGB. Returns logits (B, T)."""
        bsz, t_steps, c, h, w = frames.shape
        x = frames.reshape(bsz * t_steps, c, h, w)
        x = self.backbone.conv1(x)
        x = self.backbone.bn1(x)
        x = self.backbone.relu(x)
        x = self.backbone.maxpool(x)
        _, c1, h1, w1 = x.shape
        x = x.reshape(bsz, t_steps, c1, h1, w1)

        x = self._run_stage(self.backbone.layer1, x)
        x = self._run_stage(self.backbone.layer2, x)
        x = self._run_stage(self.backbone.layer3, x)
        x = self._run_stage(self.backbone.layer4, x)

        # Global average pooling per frame -> (B, T, feature_dim)
        feats = x.mean(dim=(-2, -1))
        return self.temporal_head(feats).squeeze(-1)


class CausalPhysicsVisionNet(nn.Module):
    """CV-31 Level 2 Proposed Model: Strictly Causal Physics + Visual Context Risk Fusion.

    Fuses:
      - 40-D per-frame physics, 2nd-order kinematics, THW tailgating, brake cues,
        V2V collision course, far-range horizon hazards & environment features (+ causal delta).
      - 512-D Online Causal TSM visual embeddings (optional: set use_vision=False for Physics-Only ablation).

    Outputs:
      - risk_logits (B, T): Calibrated pre-collision anticipation logits.
      - aux_logits  (B, T, 5): [ego_ttc, tailgate_thw, cut_in, v2v_ahead, env_braking] weak-supervised heads.
      - attn_weights (B, T, T): Local causal attention weights.
    """

    def __init__(
        self,
        phys_dim: int = 40,
        vis_dim: int = 512,
        hidden_dim: int = 192,
        num_layers: int = 2,
        dropout: float = 0.25,
        use_vision: bool = True,
        use_temporal_attention: bool = True,
        num_heads: int = 4,
        attn_window_steps: int = 15,
        num_aux_heads: int = 5,
    ) -> None:
        super().__init__()
        self.phys_dim = int(phys_dim)
        self.vis_dim = int(vis_dim)
        self.hidden_dim = int(hidden_dim)
        self.use_vision = bool(use_vision)
        self.use_temporal_attention = bool(use_temporal_attention)
        self.attn_window_steps = int(attn_window_steps)

        self.phys_encoder = nn.Sequential(
            nn.LayerNorm(phys_dim * 2),
            nn.Linear(phys_dim * 2, hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.GELU(),
        )

        if self.use_vision:
            self.vis_encoder = nn.Sequential(
                nn.LayerNorm(vis_dim),
                nn.Linear(vis_dim, hidden_dim),
                nn.GELU(),
                nn.Dropout(dropout),
                nn.LayerNorm(hidden_dim),
            )
            self.fusion_gate = nn.Sequential(
                nn.Linear(hidden_dim * 2, hidden_dim),
                nn.Sigmoid(),
            )
            self.fusion_proj = nn.Sequential(
                nn.Linear(hidden_dim * 2, hidden_dim),
                nn.LayerNorm(hidden_dim),
                nn.GELU(),
                nn.Dropout(dropout),
            )
        else:
            self.vis_encoder = None
            self.fusion_gate = None
            self.fusion_proj = None

        self.gru = nn.GRU(
            input_size=hidden_dim,
            hidden_size=hidden_dim,
            num_layers=num_layers,
            batch_first=True,
            dropout=dropout if num_layers > 1 else 0.0,
            bidirectional=False,
        )
        self.temporal_attn = (
            CausalTemporalAttention(
                embed_dim=hidden_dim,
                num_heads=num_heads,
                dropout=dropout,
                window_steps=attn_window_steps,
            )
            if use_temporal_attention
            else None
        )
        self.risk_head = nn.Sequential(
            nn.LayerNorm(hidden_dim),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, hidden_dim // 2),
            nn.GELU(),
            nn.Linear(hidden_dim // 2, 1),
        )
        self.aux_head = nn.Sequential(
            nn.LayerNorm(hidden_dim),
            nn.Linear(hidden_dim, num_aux_heads),
        )

    def _encode_step_features(
        self, phys: torch.Tensor, vis: torch.Tensor | None, prev_phys: torch.Tensor | None = None
    ) -> torch.Tensor:
        if prev_phys is None:
            delta = torch.zeros_like(phys)
            if phys.size(1) > 1:
                delta[:, 1:] = phys[:, 1:] - phys[:, :-1]
        else:
            delta = phys - prev_phys
        p_feat = self.phys_encoder(torch.cat([phys, delta], dim=-1))
        if self.use_vision and self.vis_encoder is not None and self.fusion_gate is not None and self.fusion_proj is not None:
            v_feat = torch.zeros_like(p_feat) if vis is None else self.vis_encoder(vis)
            cat = torch.cat([p_feat, v_feat], dim=-1)
            gate = self.fusion_gate(cat)
            blended = gate * p_feat + (1.0 - gate) * v_feat
            return blended + self.fusion_proj(cat)
        return p_feat

    def forward(
        self, phys: torch.Tensor, vis: torch.Tensor | None = None
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor | None]:
        """Batch causal forward: phys (B, T, P), vis (B, T, V) -> (risk_logits, aux_logits, attn)."""
        x = self._encode_step_features(phys, vis)
        h, _ = self.gru(x)
        attn = None
        if self.temporal_attn is not None:
            h, attn = self.temporal_attn(h)
        risk_logits = self.risk_head(h).squeeze(-1)
        aux_logits = self.aux_head(h)
        return risk_logits, aux_logits, attn

    @torch.no_grad()
    def step_online(
        self,
        phys_t: torch.Tensor,
        vis_t: torch.Tensor | None,
        state: dict[str, torch.Tensor] | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor, dict[str, torch.Tensor]]:
        """Exact 1-step incremental causal inference matching batch forward() on every step."""
        prev_phys = state["prev_phys"] if state is not None else phys_t
        gru_h = state["gru_h"] if state is not None else None
        h_buf = state["h_buf"] if state is not None else None

        x_t = self._encode_step_features(phys_t, vis_t, prev_phys=prev_phys)
        h_t, new_gru_h = self.gru(x_t, gru_h)

        if self.temporal_attn is not None:
            new_buf = h_t if h_buf is None else torch.cat([h_buf, h_t], dim=1)
            if new_buf.size(1) > self.attn_window_steps:
                new_buf = new_buf[:, -self.attn_window_steps :, :]
            h_attn, _ = self.temporal_attn(new_buf)
            h_out = h_attn[:, -1:, :]
        else:
            new_buf = h_t
            h_out = h_t

        risk_logit = self.risk_head(h_out).squeeze(-1).squeeze(-1)
        aux_logits = self.aux_head(h_out).squeeze(1)
        new_state = {
            "prev_phys": phys_t.detach(),
            "gru_h": new_gru_h.detach(),
            "h_buf": new_buf.detach(),
        }
        return risk_logit, aux_logits, new_state
