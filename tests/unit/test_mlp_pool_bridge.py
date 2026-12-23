"""Offline CPU unit tests for MLPPoolBridge, layer_mode, and bridge factory helpers."""

from __future__ import annotations

import pytest
import torch

from latent_bridge.bridges import (
    EXPECTED_MLP_POOL_STATE_DICT_KEYS,
    LatentBridge,
    LatentBridgeConfig,
    MLPPoolBridge,
    build_bridge,
    infer_bridge_config_from_state_dict,
)


def test_mlp_pool_bridge_exact_keys_and_param_counts() -> None:
    bridge_8b_k4 = MLPPoolBridge(d_in=4096, num_latents=4, layer_mode="dual")
    assert tuple(bridge_8b_k4.state_dict().keys()) == EXPECTED_MLP_POOL_STATE_DICT_KEYS
    assert sum(p.numel() for p in bridge_8b_k4.parameters()) == 16_272_131

    bridge_4b_k4_ee = MLPPoolBridge(d_in=2560, num_latents=4, layer_mode="layer0_only")
    assert sum(p.numel() for p in bridge_4b_k4_ee.parameters()) == 14_696_195

    bridge_8b_k32 = MLPPoolBridge(d_in=4096, num_latents=32, layer_mode="dual")
    assert sum(p.numel() for p in bridge_8b_k32.parameters()) == 71_349_251


def test_mlp_pool_forward_parity_with_latent_bridge_class() -> None:
    torch.manual_seed(123)
    cfg = LatentBridgeConfig(
        d_in=64,
        d_bottleneck=32,
        d_out=16,
        num_latents=4,
        ffn_dim=48,
        dropout=0.0,
        bridge_type="mlp_pool",
        layer_mode="layer0_only",
    )
    b1 = MLPPoolBridge(config=cfg).eval()
    b2 = LatentBridge(config=cfg).eval()
    b2.load_state_dict(b1.state_dict(), strict=True)

    states_dual = torch.randn(2, 2, 11, 64)
    states_single = states_dual[:, :1, :, :]
    mask = torch.ones(2, 11, dtype=torch.bool)
    mask[1, 8:] = False

    with torch.no_grad():
        out1 = b1(states_dual, mask)
        out2 = b2(states_dual, mask)
        out_single = b1(states_single, mask)

    assert out1.shape == (2, 4, 16)
    assert torch.equal(out1, out2)
    assert torch.equal(out1, out_single)
    norms = torch.linalg.vector_norm(out1, ord=2, dim=-1)
    assert torch.allclose(norms, torch.ones_like(norms), atol=1e-5)


def test_build_bridge_and_infer_config_roundtrip() -> None:
    for bridge_type, expected_cls in (
        ("cross_attention", LatentBridge),
        ("mlp_pool", MLPPoolBridge),
    ):
        bridge = build_bridge(
            {
                "d_in": 64,
                "d_bottleneck": 32,
                "d_out": 16,
                "num_latents": 4,
                "num_heads": 4,
                "ffn_dim": 64,
                "bridge_type": bridge_type,
                "layer_mode": "dual",
            }
        )
        assert isinstance(bridge, expected_cls)
        inferred = infer_bridge_config_from_state_dict(
            bridge.state_dict(),
            manifest_bridge_config={"d_out": 16, "num_heads": 4},
        )
        assert inferred.bridge_type == bridge_type
        assert inferred.d_in == 64
        assert inferred.d_bottleneck == 32
        assert inferred.d_out == 16
        assert inferred.num_latents == 4


def test_mlp_pool_rejects_mismatched_config_type() -> None:
    with pytest.raises(ValueError, match="bridge_type='mlp_pool'"):
        MLPPoolBridge(config=LatentBridgeConfig(bridge_type="cross_attention"))
