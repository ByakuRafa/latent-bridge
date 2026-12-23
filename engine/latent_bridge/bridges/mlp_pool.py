"""Attention-free masked mean+max pooling MLP bridge convenience wrapper."""

from __future__ import annotations

from latent_bridge.bridges.hierarchical import LatentBridge, LatentBridgeConfig

EXPECTED_MLP_POOL_STATE_DICT_KEYS: tuple[str, ...] = (
    "layer_logits",
    "gamma",
    "in_norm.weight",
    "in_norm.bias",
    "in_proj.weight",
    "in_proj.bias",
    "pool_mlp.0.weight",
    "pool_mlp.0.bias",
    "pool_mlp.1.weight",
    "pool_mlp.1.bias",
    "pool_mlp.4.weight",
    "pool_mlp.4.bias",
)


class MLPPoolBridge(LatentBridge):
    """Convenience subclass of `LatentBridge` pinned to `bridge_type='mlp_pool'`.

    Preserves 100% `strict=True` state_dict parity (12 keys) with RTX 5090
    `mlp_pool` checkpoints across both `dual` and `layer0_only` (Early-Exit L18) modes.
    """

    def __init__(
        self,
        config: LatentBridgeConfig | None = None,
        *,
        d_in: int = 4096,
        d_bottleneck: int = 1024,
        d_out: int = 960,
        num_latents: int = 4,
        num_heads: int = 8,
        ffn_dim: int = 2048,
        dropout: float = 0.1,
        num_sender_layers: int = 2,
        target_emb_norm: float = 1.0,
        layer_mode: str = "dual",
    ) -> None:
        if config is not None:
            if config.bridge_type != "mlp_pool":
                raise ValueError(
                    f"MLPPoolBridge requires config.bridge_type='mlp_pool', "
                    f"got {config.bridge_type!r}."
                )
            super().__init__(config=config)
        else:
            super().__init__(
                d_in=d_in,
                d_bottleneck=d_bottleneck,
                d_out=d_out,
                num_latents=num_latents,
                num_heads=num_heads,
                ffn_dim=ffn_dim,
                dropout=dropout,
                num_sender_layers=num_sender_layers,
                target_emb_norm=target_emb_norm,
                bridge_type="mlp_pool",
                layer_mode=layer_mode,
            )
