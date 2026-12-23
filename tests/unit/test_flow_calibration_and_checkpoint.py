"""Offline CPU unit tests for frozen-VLA LatentBridge calibration and atomic checkpointing."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import pytest
import torch
import torch.nn as nn

from latent_bridge.bridges.hierarchical import LatentBridge, LatentBridgeConfig
from latent_bridge.core.manifests import CheckpointManifest
from latent_bridge.training.checkpoint import (
    load_checkpoint_validated,
    save_checkpoint_atomic,
)
from latent_bridge.training.flow_calibration import (
    AlphaGate,
    FlowCalibrationConfig,
    build_cosine_warmup_scheduler,
    run_flow_calibration,
)


class _FrozenSyntheticReceiver:
    """Minimal frozen VLA receiver mock exposing forward_flow_matching_from_cached_vl."""

    def __init__(self, d_out: int = 32, chunk_size: int = 6, action_dim: int = 7) -> None:
        self.chunk_size = chunk_size
        self.max_action_dim = action_dim
        self.policy = nn.Linear(d_out, action_dim, bias=False)
        self.policy.eval()
        self.policy.requires_grad_(False)

    def forward_flow_matching_from_cached_vl(
        self,
        cached_vl_list: list[dict[str, Any]],
        actions_norm_padded: torch.Tensor,
        action_is_pad: torch.Tensor,
        z_latent: torch.Tensor,
        alpha: float | torch.Tensor,
        noise: torch.Tensor,
        time_t: torch.Tensor,
        x_probe: torch.Tensor | None = None,
        t_probe: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor | None]:
        vl_bias = torch.stack([c["bias"] for c in cached_vl_list], dim=0)
        z_pool = z_latent.mean(dim=1)
        pred_v = self.policy(z_pool) * alpha + vl_bias
        target_v = actions_norm_padded.mean(dim=1) - noise.mean(dim=1)
        per_sample_loss = ((pred_v - target_v) ** 2).mean(dim=-1)
        l16_probe = z_pool[:, :8] if x_probe is not None else None
        return per_sample_loss, l16_probe


def _synthetic_records(n_per_task: int, d_in: int = 16) -> list[dict[str, Any]]:
    records: list[dict[str, Any]] = []
    for tid in (0, 5, 7):
        for i in range(n_per_task):
            records.append(
                {
                    "uid": f"t{tid}_{i}",
                    "task_id": tid,
                    "sender_states": torch.randn((2, 4, d_in), dtype=torch.float32) + tid * 0.2,
                    "action_chunk_norm": torch.randn((6, 7), dtype=torch.float32),
                    "action_is_pad": torch.zeros((6,), dtype=torch.bool),
                    "vl_cache": {"bias": torch.full((7,), float(tid) * 0.1)},
                }
            )
    return records


def test_flow_calibration_updates_bridge_and_keeps_receiver_frozen(tmp_path: Path) -> None:
    torch.manual_seed(13)
    bridge_cfg = LatentBridgeConfig(
        d_in=16, d_bottleneck=16, d_out=32, num_latents=4, num_heads=4, ffn_dim=32
    )
    bridge = LatentBridge(bridge_cfg)
    receiver = _FrozenSyntheticReceiver(d_out=32, chunk_size=6, action_dim=7)

    bridge_before = {k: v.detach().clone() for k, v in bridge.state_dict().items()}
    receiver_before = {k: v.detach().clone() for k, v in receiver.policy.state_dict().items()}

    train_recs = _synthetic_records(2, d_in=16)
    val_recs = _synthetic_records(1, d_in=16)
    manifest = CheckpointManifest(
        gpu_arch="cpu",
        sender_dtype="float32",
        receiver_dtype="float32",
        bridge_dtype="float32",
        split_fingerprint="fp_synth_01",
    )
    ckpt_path = tmp_path / "calibrated_bridge.pt"

    res = run_flow_calibration(
        bridge=bridge,
        receiver_wrapper=receiver,
        train_records=train_recs,
        val_records=val_recs,
        config=FlowCalibrationConfig(epochs=2, eval_every_epochs=1, seed=42),
        manifest=manifest,
        checkpoint_path=ckpt_path,
        pairs_per_mb=1,
        sample_noise_fn=lambda shape, dev: torch.zeros(shape, device=dev),
        sample_time_fn=lambda bsz, dev: torch.full((bsz,), 0.5, device=dev),
        device="cpu",
    )

    assert res.global_step == 4
    assert ckpt_path.is_file()
    assert any(not torch.equal(bridge_before[k], v) for k, v in bridge.state_dict().items()), (
        "LatentBridge weights should update during calibration"
    )

    for k, v in receiver.policy.state_dict().items():
        assert torch.equal(receiver_before[k], v), f"Frozen receiver param {k} changed!"


def test_atomic_checkpoint_save_resume_and_manifest_rejection(tmp_path: Path) -> None:
    torch.manual_seed(5)
    cfg = LatentBridgeConfig(
        d_in=16, d_bottleneck=16, d_out=32, num_latents=4, num_heads=4, ffn_dim=32
    )
    bridge = LatentBridge(cfg)
    gate = AlphaGate()
    opt = torch.optim.AdamW(
        [
            {"params": list(bridge.parameters()), "lr": 1e-4},
            {"params": [gate.alpha_logit], "lr": 1e-3},
        ]
    )
    sched = build_cosine_warmup_scheduler(opt, num_warmup_steps=2, num_training_steps=10)

    # Step optimizer/scheduler once
    x = torch.randn((2, 2, 4, 16))
    m = torch.ones((2, 4), dtype=torch.bool)
    loss = bridge(x, m).pow(2).mean() + gate()
    loss.backward()
    opt.step()
    sched.step()
    opt.zero_grad()

    manifest = CheckpointManifest(
        gpu_arch="cpu",
        sender_dtype="bfloat16",
        receiver_dtype="bfloat16",
        bridge_dtype="float32",
        split_fingerprint="fp_ckpt_01",
    )
    ckpt_path = tmp_path / "ckpt.pt"
    save_checkpoint_atomic(
        ckpt_path,
        bridge=bridge,
        manifest=manifest,
        optimizer=opt,
        scheduler=sched,
        global_step=7,
        epoch=3,
        best_metric=0.123,
        alpha=float(gate().item()),
        alpha_logit=float(gate.alpha_logit.item()),
    )

    bridge2 = LatentBridge(cfg)
    gate2 = AlphaGate()
    opt2 = torch.optim.AdamW(
        [
            {"params": list(bridge2.parameters()), "lr": 1e-4},
            {"params": [gate2.alpha_logit], "lr": 1e-3},
        ]
    )
    sched2 = build_cosine_warmup_scheduler(opt2, num_warmup_steps=2, num_training_steps=10)

    loaded = load_checkpoint_validated(
        ckpt_path,
        bridge=bridge2,
        expected_manifest=manifest,
        optimizer=opt2,
        scheduler=sched2,
    )
    assert loaded.global_step == 7
    assert loaded.epoch == 3
    assert loaded.best_metric == pytest.approx(0.123)
    assert sched2.state_dict()["last_epoch"] == sched.state_dict()["last_epoch"]
    for k, v in bridge.state_dict().items():
        assert torch.equal(v, bridge2.state_dict()[k])

    # Incompatible manifest must fail closed
    bad_manifest = CheckpointManifest(
        gpu_arch="cpu",
        sender_dtype="float16",
        receiver_dtype="bfloat16",
        bridge_dtype="float32",
        split_fingerprint="fp_ckpt_01",
    )
    with pytest.raises(ValueError, match="Incompatible artifact manifest"):
        load_checkpoint_validated(ckpt_path, bridge=bridge2, expected_manifest=bad_manifest)
