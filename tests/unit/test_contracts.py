"""Unit tests for LatentMessage tensor contracts, finiteness, and norm checks."""

from __future__ import annotations

import pytest
import torch

from latent_bridge.core.contracts import (
    LatentMessage,
    check_token_l2_norms,
    compute_token_l2_norms,
    transfer_latent_message,
    validate_latent_tensor,
)


def test_latent_message_valid_shape_and_dtype() -> None:
    tensor = torch.randn((2, 32, 960), dtype=torch.bfloat16)
    msg = LatentMessage(
        tensor=tensor,
        layer_indices=(18, 36),
        sender_model_id="Qwen/Qwen3-VL-8B-Instruct",
    )
    assert msg.shape == (2, 32, 960)
    assert msg.dtype == torch.bfloat16
    assert msg.nbytes == 2 * 32 * 960 * 2
    msg.validate(expected_batch_size=2, expected_k=32, expected_dim=960, expected_dtype="bf16")


def test_rejects_invalid_rank_and_dimensions() -> None:
    bad_rank = torch.randn((32, 960))
    with pytest.raises(ValueError, match="Expected 3D tensor"):
        validate_latent_tensor(bad_rank)

    wrong_k = torch.randn((1, 16, 960))
    with pytest.raises(ValueError, match="Expected K=32"):
        validate_latent_tensor(wrong_k, expected_k=32)


def test_isfinite_guard_rejects_nan_and_inf() -> None:
    nan_tensor = torch.ones((1, 32, 960), dtype=torch.float16)
    nan_tensor[0, 0, 0] = float("nan")
    with pytest.raises(ValueError, match="torch.isfinite"):
        LatentMessage(tensor=nan_tensor)

    inf_tensor = torch.ones((1, 32, 960), dtype=torch.float32)
    inf_tensor[0, 3, 5] = float("inf")
    with pytest.raises(ValueError, match="torch.isfinite"):
        validate_latent_tensor(inf_tensor)


def test_token_l2_norm_checks_and_transfer() -> None:
    tensor = torch.ones((1, 4, 9), dtype=torch.float32)  # L2 norm per token = 3.0
    norms = compute_token_l2_norms(tensor)
    assert norms.shape == (1, 4)
    assert torch.allclose(norms, torch.full((1, 4), 3.0))

    check_token_l2_norms(tensor, min_norm=2.5, max_norm=3.5)
    with pytest.raises(ValueError, match="exceeds max_norm"):
        check_token_l2_norms(tensor, max_norm=2.0)

    msg = LatentMessage(tensor=tensor)
    moved = transfer_latent_message(msg, target_device="cpu", target_dtype="bfloat16")
    assert moved.dtype == torch.bfloat16
    assert moved.metadata["transferred_to"] == "cpu"
