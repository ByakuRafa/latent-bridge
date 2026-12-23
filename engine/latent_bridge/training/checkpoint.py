"""Atomic checkpoint save/resume with fail-closed CheckpointManifest validation."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import torch
import torch.nn as nn

from latent_bridge.core.manifests import CheckpointManifest


@dataclass(frozen=True)
class CheckpointLoadResult:
    """Result of loading and validating a training checkpoint."""

    checkpoint_path: Path
    manifest: CheckpointManifest
    global_step: int
    epoch: int
    best_metric: float | None
    alpha: float | None
    alpha_logit: float | None
    extra: dict[str, Any] | None = None


def _manifest_path_for(ckpt_path: Path) -> Path:
    return ckpt_path.with_suffix(ckpt_path.suffix + ".manifest.json")


def save_checkpoint_atomic(
    checkpoint_path: Path | str,
    *,
    bridge: nn.Module,
    manifest: CheckpointManifest,
    optimizer: torch.optim.Optimizer | None = None,
    scheduler: torch.optim.lr_scheduler.LRScheduler | None = None,
    global_step: int = 0,
    epoch: int = 0,
    best_metric: float | None = None,
    alpha: float | None = None,
    alpha_logit: float | None = None,
    extra: dict[str, Any] | None = None,
) -> tuple[Path, Path]:
    """Atomically save training checkpoint and companion CheckpointManifest."""
    target = Path(checkpoint_path)
    target.parent.mkdir(parents=True, exist_ok=True)

    payload: dict[str, Any] = {
        "bridge_state_dict": bridge.state_dict(),
        "global_step": int(global_step),
        "epoch": int(epoch),
        "best_metric": float(best_metric) if best_metric is not None else None,
        "alpha": float(alpha) if alpha is not None else None,
        "alpha_logit": float(alpha_logit) if alpha_logit is not None else None,
        "extra": dict(extra or {}),
    }
    if optimizer is not None:
        payload["optimizer_state_dict"] = optimizer.state_dict()
    if scheduler is not None:
        payload["scheduler_state_dict"] = scheduler.state_dict()

    tmp_ckpt = target.with_suffix(target.suffix + ".tmp")
    torch.save(payload, tmp_ckpt)
    tmp_ckpt.replace(target)

    updated_manifest = CheckpointManifest(
        schema_version=manifest.schema_version,
        gpu_arch=manifest.gpu_arch,
        torch_version=manifest.torch_version,
        sender_model_id=manifest.sender_model_id,
        sender_revision=manifest.sender_revision,
        receiver_model_id=manifest.receiver_model_id,
        receiver_revision=manifest.receiver_revision,
        sender_dtype=manifest.sender_dtype,
        receiver_dtype=manifest.receiver_dtype,
        bridge_dtype=manifest.bridge_dtype,
        attn_implementation=manifest.attn_implementation,
        extracted_layers=list(manifest.extracted_layers),
        drop_token0=manifest.drop_token0,
        token0_policy=manifest.token0_policy,
        bridge_config=dict(manifest.bridge_config),
        git_commit=manifest.git_commit,
        seed=manifest.seed,
        split_fingerprint=manifest.split_fingerprint,
        extra=dict(manifest.extra),
        step=int(global_step),
        best_metric=float(best_metric) if best_metric is not None else None,
    )
    manifest_path = _manifest_path_for(target)
    updated_manifest.save(manifest_path)
    return target, manifest_path


def load_checkpoint_validated(
    checkpoint_path: Path | str,
    *,
    bridge: nn.Module,
    expected_manifest: CheckpointManifest,
    optimizer: torch.optim.Optimizer | None = None,
    scheduler: torch.optim.lr_scheduler.LRScheduler | None = None,
    map_location: str | torch.device = "cpu",
    allow_override: bool = False,
) -> CheckpointLoadResult:
    """Validate CheckpointManifest fail-closed and restore bridge/optimizer/scheduler state."""
    target = Path(checkpoint_path)
    if not target.is_file():
        raise FileNotFoundError(f"Checkpoint not found: {target}")

    manifest_path = _manifest_path_for(target)
    if not manifest_path.is_file():
        raise FileNotFoundError(
            f"CheckpointManifest not found for {target}: expected {manifest_path}"
        )

    actual_manifest = CheckpointManifest.load(manifest_path)
    actual_manifest.validate_compatible(
        expected_manifest,
        allow_override=allow_override,
    )

    payload = torch.load(target, map_location=map_location, weights_only=False)
    if not isinstance(payload, dict) or "bridge_state_dict" not in payload:
        raise ValueError(f"Invalid checkpoint payload in {target}: missing 'bridge_state_dict'.")

    bridge.load_state_dict(payload["bridge_state_dict"], strict=True)

    if optimizer is not None:
        if "optimizer_state_dict" not in payload:
            raise ValueError(f"Checkpoint {target} missing 'optimizer_state_dict' for resume.")
        optimizer.load_state_dict(payload["optimizer_state_dict"])

    if scheduler is not None:
        if "scheduler_state_dict" not in payload:
            raise ValueError(f"Checkpoint {target} missing 'scheduler_state_dict' for resume.")
        scheduler.load_state_dict(payload["scheduler_state_dict"])

    return CheckpointLoadResult(
        checkpoint_path=target,
        manifest=actual_manifest,
        global_step=int(payload.get("global_step", 0)),
        epoch=int(payload.get("epoch", 0)),
        best_metric=payload.get("best_metric"),
        alpha=payload.get("alpha"),
        alpha_logit=payload.get("alpha_logit"),
        extra=payload.get("extra"),
    )


def load_bridge_warmstart(
    checkpoint_path: Path | str,
    bridge: nn.Module,
    *,
    map_location: str | torch.device = "cpu",
) -> None:
    """Load a warm-start bridge checkpoint (e.g. ./checkpoints/best_bridge.pt) with strict=True."""
    target = Path(checkpoint_path)
    if not target.is_file():
        raise FileNotFoundError(f"Warm-start bridge checkpoint not found: {target}")
    raw = torch.load(target, map_location=map_location, weights_only=False)
    if isinstance(raw, dict):
        for key in ("bridge_state_dict", "model_state_dict", "state_dict"):
            if key in raw and isinstance(raw[key], dict):
                bridge.load_state_dict(raw[key], strict=True)
                return
    bridge.load_state_dict(raw, strict=True)
