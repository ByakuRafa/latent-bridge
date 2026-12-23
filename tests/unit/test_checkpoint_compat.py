"""CPU checkpoint strict=True load & bit-exact parity tests (synthetic + real RTX 5090 .pt)."""

from __future__ import annotations

import importlib.util
import os
import sys
from pathlib import Path

import pytest
import torch

from latent_bridge.bridges import (
    LatentBridgeConfig,
    build_bridge,
    load_bridge_from_checkpoint,
)
from latent_bridge.core import CheckpointManifest, LatentMessage
from latent_bridge.training.checkpoint import save_checkpoint_atomic

REAL_CKPT_CASES: tuple[tuple[str, str, int, int, str], ...] = (
    ("libero_goal_gen_v1", "cross_attention", 4096, 32, "dual"),
    ("libero_goal_gen_v1_k4", "cross_attention", 4096, 4, "dual"),
    ("libero_goal_gen_v1_qwen4b", "cross_attention", 2560, 32, "dual"),
    ("libero_goal_pareto_8b_mlp_k4", "mlp_pool", 4096, 4, "dual"),
    ("libero_goal_pareto_4b_mlp_k4_earlyexit", "mlp_pool", 2560, 4, "layer0_only"),
)


def _load_snapshot_latent_bridge_cls() -> type[torch.nn.Module] | None:
    snap_path = Path(
        os.environ.get(
            "LATENT_BRIDGE_SNAPSHOT_HIERARCHICAL",
            "/var/home/Byuki/Documentos/GitHub/_rtx5090_snapshot/src/latent_a2a/bridges/hierarchical.py",
        )
    )
    if not snap_path.is_file():
        return None
    spec = importlib.util.spec_from_file_location("_snapshot_hierarchical_ref", snap_path)
    if spec is None or spec.loader is None:
        return None
    mod = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = mod
    spec.loader.exec_module(mod)
    return mod.LatentBridge


@pytest.mark.parametrize("bridge_type", ["cross_attention", "mlp_pool"])
def test_synthetic_checkpoint_roundtrip_strict(tmp_path: Path, bridge_type: str) -> None:
    cfg = LatentBridgeConfig(
        d_in=64,
        d_bottleneck=32,
        d_out=16,
        num_latents=4,
        num_heads=4,
        ffn_dim=48,
        dropout=0.0,
        bridge_type=bridge_type,
        layer_mode="dual",
    )
    bridge = build_bridge(cfg).eval()
    manifest = CheckpointManifest(
        gpu_arch="cpu",
        torch_version=torch.__version__,
        bridge_config={
            "d_in": 64,
            "d_bottleneck": 32,
            "d_out": 16,
            "num_latents": 4,
            "num_heads": 4,
            "ffn_dim": 48,
            "dropout": 0.0,
            "bridge_type": bridge_type,
            "layer_mode": "dual",
        },
    )
    ckpt_path = tmp_path / f"bridge_{bridge_type}.pt"
    save_checkpoint_atomic(
        ckpt_path,
        bridge=bridge,
        manifest=manifest,
        global_step=100,
        epoch=5,
        best_metric=0.15,
        alpha=0.62,
        alpha_logit=0.71,
    )

    loaded = load_bridge_from_checkpoint(ckpt_path, map_location="cpu", require_manifest=True)
    assert loaded.config.bridge_type == bridge_type
    assert loaded.alpha == pytest.approx(0.62)
    assert loaded.global_step == 100
    assert loaded.manifest is not None
    assert loaded.manifest.schema_version == "1.0.0"

    torch.manual_seed(7)
    states = torch.randn(2, 2, 9, 64)
    mask = torch.ones(2, 9, dtype=torch.bool)
    with torch.no_grad():
        ref = bridge(states, mask)
        got = loaded.bridge(states, mask)
    assert torch.equal(ref, got)


@pytest.mark.parametrize("ckpt_dir_name,bridge_type,d_in,k,layer_mode", REAL_CKPT_CASES)
def test_real_rtx5090_checkpoint_strict_load_and_exact_parity(
    ckpt_dir_name: str,
    bridge_type: str,
    d_in: int,
    k: int,
    layer_mode: str,
) -> None:
    ckpt_root_env = os.environ.get("LATENT_BRIDGE_SOURCE_CKPTS", "").strip()
    if not ckpt_root_env:
        pytest.skip("Set LATENT_BRIDGE_SOURCE_CKPTS to run real .pt checkpoint parity checks.")

    ckpt_path = Path(ckpt_root_env) / ckpt_dir_name / "best_bridge_libero_goal.pt"
    assert ckpt_path.is_file(), f"Expected real checkpoint at {ckpt_path}"

    artifact = load_bridge_from_checkpoint(ckpt_path, map_location="cpu", require_manifest=True)
    assert artifact.config.bridge_type == bridge_type
    assert artifact.config.d_in == d_in
    assert artifact.config.num_latents == k
    assert artifact.config.layer_mode == layer_mode
    assert artifact.manifest is not None
    assert artifact.manifest.schema_version == "1.0.0"
    assert artifact.alpha is not None and 0.15 <= artifact.alpha <= 0.85

    torch.manual_seed(2026)
    sender_states = torch.randn(2, 2, 16, d_in, dtype=torch.float32)
    valid_mask = torch.ones(2, 16, dtype=torch.bool)
    valid_mask[1, 12:] = False

    with torch.no_grad():
        z_new = artifact.bridge(sender_states, valid_mask)

    msg = LatentMessage(
        tensor=z_new,
        layer_indices=(18,) if layer_mode == "layer0_only" else (18, 36),
        sender_model_id=artifact.manifest.sender_model_id,
    )
    msg.validate(expected_batch_size=2, expected_k=k, expected_dim=960, min_token_l2_norm=0.5)

    snap_cls = _load_snapshot_latent_bridge_cls()
    if snap_cls is not None:
        raw_payload = torch.load(ckpt_path, map_location="cpu", weights_only=False)
        ref_bridge = snap_cls(
            d_in=artifact.config.d_in,
            d_bottleneck=artifact.config.d_bottleneck,
            d_out=artifact.config.d_out,
            num_latents=artifact.config.num_latents,
            num_heads=artifact.config.num_heads,
            ffn_dim=artifact.config.ffn_dim,
            dropout=artifact.config.dropout,
            num_sender_layers=artifact.config.num_sender_layers,
            target_emb_norm=artifact.config.target_emb_norm,
            bridge_type=artifact.config.bridge_type,
            layer_mode=artifact.config.layer_mode,
        ).eval()
        ref_bridge.load_state_dict(raw_payload["bridge_state_dict"], strict=True)
        with torch.no_grad():
            z_ref = ref_bridge(sender_states, valid_mask)
        max_abs_diff = float((z_new - z_ref).abs().max().item())
        assert max_abs_diff == 0.0, f"Parity drift {max_abs_diff} on {ckpt_dir_name}"
