"""Unit tests for LatentBridge architecture, state_dict parity, and checkpoint loading."""

from __future__ import annotations

import pytest
import torch

from latent_bridge.bridges.hierarchical import (
    EXPECTED_BRIDGE_PARAM_COUNT,
    EXPECTED_BRIDGE_STATE_DICT_KEYS,
    LatentBridge,
    LatentBridgeConfig,
)
from latent_bridge.core.config import find_repo_root


def test_default_bridge_param_count_and_state_dict_keys() -> None:
    bridge = LatentBridge()
    param_count = sum(p.numel() for p in bridge.parameters())
    assert param_count == EXPECTED_BRIDGE_PARAM_COUNT
    assert tuple(bridge.state_dict().keys()) == EXPECTED_BRIDGE_STATE_DICT_KEYS
    assert len(bridge.state_dict()) == 25


def test_bridge_forward_output_shape_dtype_l2_norm_and_grad_flow() -> None:
    torch.manual_seed(0)
    bridge = LatentBridge()
    bridge.train()

    bsz, seq_len = 2, 17
    sender_states = torch.randn(bsz, 2, seq_len, 4096, dtype=torch.bfloat16)
    valid_mask = torch.ones(bsz, seq_len, dtype=torch.bool)
    valid_mask[1, -4:] = False

    z = bridge(sender_states, valid_mask)
    assert z.shape == (bsz, 32, 960)
    assert z.dtype == torch.float32
    assert torch.all(torch.isfinite(z))

    norms = torch.linalg.vector_norm(z, ord=2, dim=-1)
    assert torch.allclose(norms, torch.full_like(norms, bridge.gamma.item()), atol=1e-5)

    loss = z.pow(2).mean()
    loss.backward()
    for name, param in bridge.named_parameters():
        assert param.grad is not None, f"Missing gradient on {name}"
        assert torch.all(torch.isfinite(param.grad)), f"Non-finite gradient on {name}"


def test_bridge_rejects_all_masked_batch_row() -> None:
    bridge = LatentBridge()
    sender_states = torch.randn(2, 2, 8, 4096, dtype=torch.float32)
    valid_mask = torch.ones(2, 8, dtype=torch.bool)
    valid_mask[1, :] = False

    with pytest.raises(ValueError, match="100% masked"):
        bridge(sender_states, valid_mask)


def test_bridge_configurable_smaller_sender_and_larger_receiver() -> None:
    cfg = LatentBridgeConfig(
        d_in=2560,
        d_bottleneck=512,
        d_out=2048,
        num_latents=16,
        num_heads=8,
        ffn_dim=1024,
        num_sender_layers=3,
        target_emb_norm=1.5,
    )
    bridge = LatentBridge(cfg)
    sender_states = torch.randn(2, 3, 12, 2560, dtype=torch.float16)
    valid_mask = torch.ones(2, 12, dtype=torch.bool)

    z = bridge(sender_states, valid_mask)
    assert z.shape == (2, 16, 2048)
    assert z.dtype == torch.float32
    norms = torch.linalg.vector_norm(z, ord=2, dim=-1)
    assert torch.allclose(norms, torch.full_like(norms, 1.5), atol=1e-5)


def test_bridge_strict_checkpoint_load_from_checkpoints_dir() -> None:
    ckpt_root = find_repo_root() / "checkpoints"
    pt_files = sorted(ckpt_root.rglob("*.pt")) if ckpt_root.is_dir() else []

    bridge = LatentBridge()
    expected_keys = set(bridge.state_dict().keys())

    loaded_any = False
    for pt_path in pt_files:
        payload = torch.load(pt_path, map_location="cpu", weights_only=False)
        state = payload.get("bridge_state_dict", payload) if isinstance(payload, dict) else None
        if isinstance(state, dict) and set(state.keys()) == expected_keys:
            bridge.load_state_dict(state, strict=True)
            loaded_any = True
            break

    if not loaded_any:
        pytest.skip(f"No compatible LatentBridge .pt checkpoint found under {ckpt_root}")
