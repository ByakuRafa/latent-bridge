"""Factory helpers to build and strictly load Cross-Attention or MLP-Pool bridges."""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Mapping

import torch

from latent_bridge.bridges.hierarchical import LatentBridge, LatentBridgeConfig
from latent_bridge.bridges.mlp_pool import MLPPoolBridge
from latent_bridge.core.manifests import CheckpointManifest


@dataclass(frozen=True)
class LoadedBridgeArtifact:
    """Loaded bridge module along with its checkpoint metadata and companion manifest."""

    bridge: LatentBridge
    config: LatentBridgeConfig
    manifest: CheckpointManifest | None
    checkpoint_path: Path
    alpha: float | None
    alpha_logit: float | None
    global_step: int
    epoch: int
    best_metric: float | None


def build_bridge(config: LatentBridgeConfig | Mapping[str, Any] | None = None) -> LatentBridge:
    """Instantiate a `LatentBridge` (Cross-Attention) or `MLPPoolBridge` from config/dict."""
    if config is None:
        cfg = LatentBridgeConfig()
    elif isinstance(config, LatentBridgeConfig):
        cfg = config
    else:
        known = set(LatentBridgeConfig.__dataclass_fields__.keys())
        filtered = {k: v for k, v in config.items() if k in known}
        cfg = LatentBridgeConfig(**filtered)

    if cfg.bridge_type == "mlp_pool":
        return MLPPoolBridge(config=cfg)
    return LatentBridge(config=cfg)


def infer_bridge_config_from_state_dict(
    state_dict: Mapping[str, torch.Tensor],
    manifest_bridge_config: Mapping[str, Any] | None = None,
) -> LatentBridgeConfig:
    """Infer exact `LatentBridgeConfig` from state_dict tensor shapes and optional manifest dict."""
    bc = dict(manifest_bridge_config or {})
    is_mlp = any(k.startswith("pool_mlp.") for k in state_dict) or (
        bc.get("bridge_type") == "mlp_pool"
    )
    d_in = int(bc.get("d_in", state_dict["in_norm.weight"].shape[0]))
    d_bottleneck = int(bc.get("d_bottleneck", state_dict["in_proj.weight"].shape[0]))
    num_sender_layers = int(bc.get("num_sender_layers", state_dict["layer_logits"].shape[0]))
    dropout = float(bc.get("dropout", 0.1))
    target_emb_norm = float(bc.get("target_emb_norm", 1.0))
    layer_mode = str(bc.get("layer_mode", "dual"))
    num_heads = int(bc.get("num_heads", 8))

    if is_mlp:
        ffn_dim = int(bc.get("ffn_dim", state_dict["pool_mlp.1.weight"].shape[0]))
        d_out = int(bc.get("d_out", 960))
        out_total = int(state_dict["pool_mlp.4.weight"].shape[0])
        num_latents = int(bc.get("num_latents", out_total // d_out))
        return LatentBridgeConfig(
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

    d_out = int(bc.get("d_out", state_dict["out_proj.weight"].shape[0]))
    num_latents = int(bc.get("num_latents", state_dict["queries"].shape[1]))
    ffn_dim = int(bc.get("ffn_dim", state_dict["ffn.0.weight"].shape[0]))
    return LatentBridgeConfig(
        d_in=d_in,
        d_bottleneck=d_bottleneck,
        d_out=d_out,
        num_latents=num_latents,
        num_heads=num_heads,
        ffn_dim=ffn_dim,
        dropout=dropout,
        num_sender_layers=num_sender_layers,
        target_emb_norm=target_emb_norm,
        bridge_type="cross_attention",
        layer_mode=layer_mode,
    )


def load_bridge_from_checkpoint(
    checkpoint_path: Path | str,
    *,
    map_location: str | torch.device = "cpu",
    require_manifest: bool = False,
) -> LoadedBridgeArtifact:
    """Load any Cross-Attention or MLP-Pool `.pt` checkpoint with `strict=True`."""
    ckpt_path = Path(checkpoint_path)
    if ckpt_path.is_dir():
        candidates = sorted(ckpt_path.glob("*.pt"))
        if not candidates:
            raise FileNotFoundError(f"No .pt checkpoint found inside directory: {ckpt_path}")
        ckpt_path = candidates[0]
    if not ckpt_path.is_file():
        raise FileNotFoundError(f"Checkpoint not found: {ckpt_path}")

    manifest_path = ckpt_path.with_suffix(ckpt_path.suffix + ".manifest.json")
    manifest: CheckpointManifest | None = None
    manifest_bridge_cfg: dict[str, Any] = {}
    if manifest_path.is_file():
        raw_manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        manifest = CheckpointManifest.from_dict(raw_manifest)
        manifest_bridge_cfg = dict(manifest.bridge_config)
    elif require_manifest:
        raise FileNotFoundError(f"Companion CheckpointManifest missing: {manifest_path}")

    payload = torch.load(ckpt_path, map_location=map_location, weights_only=False)
    if isinstance(payload, dict) and "bridge_state_dict" in payload:
        state_dict = payload["bridge_state_dict"]
        alpha = payload.get("alpha")
        alpha_logit = payload.get("alpha_logit")
        global_step = int(payload.get("global_step", 0))
        epoch = int(payload.get("epoch", 0))
        best_metric = payload.get("best_metric")
    elif isinstance(payload, dict):
        state_dict = payload
        alpha = None
        alpha_logit = None
        global_step = 0
        epoch = 0
        best_metric = None
    else:
        raise ValueError(f"Unsupported checkpoint payload type in {ckpt_path}: {type(payload)}")

    cfg = infer_bridge_config_from_state_dict(state_dict, manifest_bridge_cfg)
    bridge = build_bridge(cfg)
    bridge.load_state_dict(state_dict, strict=True)
    bridge.eval()

    return LoadedBridgeArtifact(
        bridge=bridge,
        config=cfg,
        manifest=manifest,
        checkpoint_path=ckpt_path,
        alpha=float(alpha) if alpha is not None else None,
        alpha_logit=float(alpha_logit) if alpha_logit is not None else None,
        global_step=global_step,
        epoch=epoch,
        best_metric=float(best_metric) if best_metric is not None else None,
    )
