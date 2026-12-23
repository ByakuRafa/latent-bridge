"""Hierarchical cross-attention latent bridge (VLM sender -> VLA/VLM receiver)."""

from __future__ import annotations

from dataclasses import dataclass

import torch
import torch.nn as nn
import torch.nn.functional as F

EXPECTED_BRIDGE_PARAM_COUNT: int = 13_624_259

EXPECTED_BRIDGE_STATE_DICT_KEYS: tuple[str, ...] = (
    "layer_logits",
    "queries",
    "gamma",
    "in_norm.weight",
    "in_norm.bias",
    "in_proj.weight",
    "in_proj.bias",
    "norm_q.weight",
    "norm_q.bias",
    "norm_kv.weight",
    "norm_kv.bias",
    "cross_attn.in_proj_weight",
    "cross_attn.in_proj_bias",
    "cross_attn.out_proj.weight",
    "cross_attn.out_proj.bias",
    "ffn_norm.weight",
    "ffn_norm.bias",
    "ffn.0.weight",
    "ffn.0.bias",
    "ffn.3.weight",
    "ffn.3.bias",
    "out_norm.weight",
    "out_norm.bias",
    "out_proj.weight",
    "out_proj.bias",
)


VALID_BRIDGE_TYPES: tuple[str, ...] = ("cross_attention", "mlp_pool")
VALID_LAYER_MODES: tuple[str, ...] = ("dual", "layer0_only", "layer1_only")


@dataclass(frozen=True)
class LatentBridgeConfig:
    """Configuration for the float32 cross-attention or MLP-pool latent bottleneck."""

    d_in: int = 4096
    d_bottleneck: int = 1024
    d_out: int = 960
    num_latents: int = 32
    num_heads: int = 8
    ffn_dim: int = 2048
    dropout: float = 0.1
    num_sender_layers: int = 2
    target_emb_norm: float = 1.0
    bridge_type: str = "cross_attention"
    layer_mode: str = "dual"

    def __post_init__(self) -> None:
        if self.d_in <= 0 or self.d_bottleneck <= 0 or self.d_out <= 0:
            raise ValueError("Bridge dimensions d_in, d_bottleneck, and d_out must be positive.")
        if self.num_latents <= 0 or self.num_heads <= 0 or self.num_sender_layers <= 0:
            raise ValueError("num_latents, num_heads, and num_sender_layers must be positive.")
        if self.d_bottleneck % self.num_heads != 0:
            raise ValueError(
                f"d_bottleneck ({self.d_bottleneck}) must be divisible by "
                f"num_heads ({self.num_heads})."
            )
        if self.ffn_dim <= 0:
            raise ValueError("ffn_dim must be positive.")
        if not 0.0 <= self.dropout < 1.0:
            raise ValueError(f"dropout must be in [0.0, 1.0), got {self.dropout}.")
        if self.bridge_type not in VALID_BRIDGE_TYPES:
            raise ValueError(
                f"Unsupported bridge_type={self.bridge_type!r}; "
                f"expected one of {VALID_BRIDGE_TYPES}."
            )
        if self.layer_mode not in VALID_LAYER_MODES:
            raise ValueError(
                f"Unsupported layer_mode={self.layer_mode!r}; "
                f"expected one of {VALID_LAYER_MODES}."
            )
        if self.layer_mode == "layer1_only" and self.num_sender_layers < 2:
            raise ValueError("layer_mode='layer1_only' requires num_sender_layers >= 2.")


class LatentBridge(nn.Module):
    """Float32 cross-attention bottleneck (13,624,259 params, 25 state_dict keys by default)."""

    def __init__(
        self,
        config: LatentBridgeConfig | None = None,
        *,
        d_in: int = 4096,
        d_bottleneck: int = 1024,
        d_out: int = 960,
        num_latents: int = 32,
        num_heads: int = 8,
        ffn_dim: int = 2048,
        dropout: float = 0.1,
        num_sender_layers: int = 2,
        target_emb_norm: float = 1.0,
        bridge_type: str = "cross_attention",
        layer_mode: str = "dual",
    ) -> None:
        super().__init__()
        cfg = (
            config
            if config is not None
            else LatentBridgeConfig(
                d_in=d_in,
                d_bottleneck=d_bottleneck,
                d_out=d_out,
                num_latents=num_latents,
                num_heads=num_heads,
                ffn_dim=ffn_dim,
                dropout=dropout,
                num_sender_layers=num_sender_layers,
                target_emb_norm=target_emb_norm,
                bridge_type=bridge_type,
                layer_mode=layer_mode,
            )
        )
        self.config = cfg
        self.d_in = int(cfg.d_in)
        self.d_bottleneck = int(cfg.d_bottleneck)
        self.d_out = int(cfg.d_out)
        self.num_latents = int(cfg.num_latents)
        self.num_sender_layers = int(cfg.num_sender_layers)
        self.bridge_type = str(cfg.bridge_type)
        self.layer_mode = str(cfg.layer_mode)

        self.layer_logits = nn.Parameter(torch.zeros(self.num_sender_layers, dtype=torch.float32))
        self.in_norm = nn.LayerNorm(self.d_in)
        self.in_proj = nn.Linear(self.d_in, self.d_bottleneck)

        if self.bridge_type == "cross_attention":
            self.queries = nn.Parameter(
                torch.randn(1, self.num_latents, self.d_bottleneck, dtype=torch.float32) * 0.02
            )
            self.norm_q = nn.LayerNorm(self.d_bottleneck)
            self.norm_kv = nn.LayerNorm(self.d_bottleneck)
            self.cross_attn = nn.MultiheadAttention(
                embed_dim=self.d_bottleneck,
                num_heads=cfg.num_heads,
                dropout=cfg.dropout,
                batch_first=True,
            )

            self.ffn_norm = nn.LayerNorm(self.d_bottleneck)
            self.ffn = nn.Sequential(
                nn.Linear(self.d_bottleneck, cfg.ffn_dim),
                nn.GELU(),
                nn.Dropout(cfg.dropout),
                nn.Linear(cfg.ffn_dim, self.d_bottleneck),
            )
            self.out_norm = nn.LayerNorm(self.d_bottleneck)
            self.out_proj = nn.Linear(self.d_bottleneck, self.d_out)
        else:
            # Attention-free mean+max sequence pooling -> 2-layer LayerNorm+GELU MLP
            self.pool_mlp = nn.Sequential(
                nn.LayerNorm(2 * self.d_bottleneck),
                nn.Linear(2 * self.d_bottleneck, cfg.ffn_dim),
                nn.GELU(),
                nn.Dropout(cfg.dropout),
                nn.Linear(cfg.ffn_dim, self.num_latents * self.d_out),
            )

        self.gamma = nn.Parameter(torch.tensor(float(cfg.target_emb_norm), dtype=torch.float32))

    def get_layer_weights(self) -> torch.Tensor:
        """Return layer mixing weights over sender layers honoring `layer_mode`."""
        if self.layer_mode == "layer0_only":
            weights = torch.zeros(
                self.num_sender_layers,
                dtype=torch.float32,
                device=self.layer_logits.device,
            )
            weights[0] = 1.0
            return weights
        if self.layer_mode == "layer1_only":
            weights = torch.zeros(
                self.num_sender_layers,
                dtype=torch.float32,
                device=self.layer_logits.device,
            )
            weights[1] = 1.0
            return weights
        return torch.softmax(self.layer_logits, dim=0)

    def forward(self, sender_states: torch.Tensor, sender_valid_mask: torch.Tensor) -> torch.Tensor:
        """Project sender hidden states [B, L_layers, S, d_in] into [B, K, d_out] in float32."""
        if sender_states.ndim != 4:
            raise ValueError(
                f"Expected 4D sender_states [B, L, S, d_in], got shape {tuple(sender_states.shape)}"
            )
        bsz, num_layers, seq_len, d_in = sender_states.shape
        if d_in != self.d_in:
            raise ValueError(f"Expected sender hidden dim d_in={self.d_in}, got {d_in}")
        if sender_valid_mask.shape != (bsz, seq_len):
            raise ValueError(
                f"Expected sender_valid_mask shape {(bsz, seq_len)}, "
                f"got {tuple(sender_valid_mask.shape)}"
            )

        hs = sender_states.to(dtype=torch.float32)
        if num_layers == 1 and self.layer_mode == "layer0_only":
            x = hs[:, 0, :, :]
        elif num_layers != self.num_sender_layers:
            raise ValueError(f"Expected {self.num_sender_layers} sender layers, got {num_layers}")
        else:
            layer_w = self.get_layer_weights()
            x = (hs * layer_w.view(1, self.num_sender_layers, 1, 1)).sum(dim=1)
        kv = self.in_proj(self.in_norm(x))

        key_padding_mask = ~sender_valid_mask.bool()
        if not (~key_padding_mask).any(dim=-1).all():
            raise ValueError("At least one batch row in sender_valid_mask is 100% masked!")

        if self.bridge_type == "cross_attention":
            q = self.queries.expand(bsz, -1, -1)
            attn_out, _ = self.cross_attn(
                query=self.norm_q(q),
                key=self.norm_kv(kv),
                value=self.norm_kv(kv),
                key_padding_mask=key_padding_mask,
                need_weights=False,
            )
            q = q + attn_out
            q = q + self.ffn(self.ffn_norm(q))
            z_raw = self.out_proj(self.out_norm(q))
        else:
            valid_f = (~key_padding_mask).to(dtype=kv.dtype).unsqueeze(-1)
            mean_pool = (kv * valid_f).sum(dim=1) / valid_f.sum(dim=1).clamp(min=1.0)
            masked_kv = kv.masked_fill(key_padding_mask.unsqueeze(-1), float("-inf"))
            max_pool = masked_kv.max(dim=1).values
            pooled = torch.cat([mean_pool, max_pool], dim=-1)
            z_raw = self.pool_mlp(pooled).view(bsz, self.num_latents, self.d_out)

        z_unit = F.normalize(z_raw, p=2, dim=-1, eps=1e-6)
        return z_unit * self.gamma
