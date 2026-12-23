"""Offline CPU unit tests for Qwen3VLSender (hooks vs hidden_states, Token-0, NaN guard)."""

from __future__ import annotations

from types import SimpleNamespace
from typing import Any

import pytest
import torch
import torch.nn as nn

from latent_bridge.agents.qwen3_sender import Qwen3SenderConfig, Qwen3VLSender


class _TinyDecoderBlock(nn.Module):
    def __init__(self, hidden_dim: int) -> None:
        super().__init__()
        self.linear = nn.Linear(hidden_dim, hidden_dim, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x + 0.1 * torch.tanh(self.linear(x))


class _TinyQwen3Model(nn.Module):
    """Minimal mocked Qwen3-VL text backbone supporting both output_hidden_states and hooks."""

    def __init__(self, num_layers: int = 6, hidden_dim: int = 16, vocab_size: int = 32) -> None:
        super().__init__()
        self.embed_tokens = nn.Embedding(vocab_size, hidden_dim)
        self.layers = nn.ModuleList([_TinyDecoderBlock(hidden_dim) for _ in range(num_layers)])
        self.norm = nn.LayerNorm(hidden_dim)
        self.inject_nan_at_layer: int | None = None

    def forward(
        self,
        input_ids: torch.Tensor,
        attention_mask: torch.Tensor | None = None,
        output_hidden_states: bool = False,
        **_: Any,
    ) -> SimpleNamespace:
        h = self.embed_tokens(input_ids)
        all_hidden: list[torch.Tensor] = [h] if output_hidden_states else []
        for idx, layer in enumerate(self.layers):
            h = layer(h)
            if self.inject_nan_at_layer is not None and (idx + 1) == self.inject_nan_at_layer:
                h = h.clone()
                h[0, 0, 0] = float("nan")
            if output_hidden_states:
                if idx < len(self.layers) - 1:
                    all_hidden.append(h)
        h = self.norm(h)
        if output_hidden_states:
            all_hidden.append(h)
        return SimpleNamespace(
            last_hidden_state=h,
            hidden_states=tuple(all_hidden) if output_hidden_states else None,
        )


def test_hidden_states_vs_forward_hooks_exact_match() -> None:
    torch.manual_seed(7)
    model = _TinyQwen3Model(num_layers=6, hidden_dim=16)
    input_ids = torch.tensor([[1, 2, 3, 4, 5], [6, 7, 8, 0, 0]], dtype=torch.long)
    attention_mask = torch.tensor([[1, 1, 1, 1, 1], [1, 1, 1, 0, 0]], dtype=torch.bool)
    inputs = {"input_ids": input_ids, "attention_mask": attention_mask}

    cfg_hs = Qwen3SenderConfig(
        selected_layers=(3, 6),
        sender_dtype="float32",
        sender_extraction_mode="hidden_states",
        token0_policy="drop_first_valid_token",
    )
    cfg_hk = Qwen3SenderConfig(
        selected_layers=(3, 6),
        sender_dtype="float32",
        sender_extraction_mode="forward_hooks",
        token0_policy="drop_first_valid_token",
    )

    res_hs = Qwen3VLSender(cfg_hs, model=model).extract_from_inputs(inputs)
    res_hk = Qwen3VLSender(cfg_hk, model=model).extract_from_inputs(inputs)

    assert torch.equal(res_hs.sender_valid_mask, res_hk.sender_valid_mask)
    max_diff = (res_hs.sender_states - res_hk.sender_states).abs().max().item()
    assert max_diff == 0.0


def test_token0_policies_slice_index_0_vs_drop_first_valid_token() -> None:
    torch.manual_seed(11)
    model = _TinyQwen3Model(num_layers=6, hidden_dim=16)
    # Row 0: 5 valid tokens; Row 1: left-padded with 2 zeros, 3 valid tokens
    input_ids = torch.tensor([[1, 2, 3, 4, 5], [0, 0, 7, 8, 9]], dtype=torch.long)
    attention_mask = torch.tensor([[1, 1, 1, 1, 1], [0, 0, 1, 1, 1]], dtype=torch.bool)
    inputs = {"input_ids": input_ids, "attention_mask": attention_mask}

    cfg_slice = Qwen3SenderConfig(
        selected_layers=(3, 6),
        sender_dtype="float32",
        token0_policy="slice_index_0",
    )
    res_slice = Qwen3VLSender(cfg_slice, model=model).extract_from_inputs(inputs)
    assert res_slice.sender_states.shape == (2, 2, 4, 16)
    assert res_slice.sender_valid_mask[0].tolist() == [True, True, True, True]
    assert res_slice.sender_valid_mask[1].tolist() == [False, True, True, True]

    cfg_drop = Qwen3SenderConfig(
        selected_layers=(3, 6),
        sender_dtype="float32",
        token0_policy="drop_first_valid_token",
    )
    res_drop = Qwen3VLSender(cfg_drop, model=model).extract_from_inputs(inputs)
    assert res_drop.sender_states.shape == (2, 2, 4, 16)
    assert res_drop.per_sample_states[0].shape == (2, 4, 16)
    # Row 1 had 3 valid tokens -> after dropping first valid token, 2 remain
    assert res_drop.per_sample_states[1].shape == (2, 2, 16)
    assert res_drop.sender_valid_mask[1].tolist() == [True, True, False, False]


def test_fp16_isfinite_guard_rejects_nan_at_layer_18() -> None:
    torch.manual_seed(3)
    model = _TinyQwen3Model(num_layers=20, hidden_dim=16).to(torch.float16)
    model.inject_nan_at_layer = 18

    cfg = Qwen3SenderConfig(
        selected_layers=(18, 20),
        sender_dtype="float16",
        fp16_isfinite_guard=True,
    )
    sender = Qwen3VLSender(cfg, model=model)
    inputs = {
        "input_ids": torch.tensor([[1, 2, 3, 4]], dtype=torch.long),
        "attention_mask": torch.tensor([[1, 1, 1, 1]], dtype=torch.bool),
    }

    with pytest.raises(FloatingPointError, match="layer 18"):
        sender.extract_from_inputs(inputs)


class _NestedQwen3VLModel(nn.Module):
    """Mock matching real Qwen3VLForConditionalGeneration (`model.language_model.layers`)."""

    def __init__(self, num_layers: int = 6, hidden_dim: int = 16, vocab_size: int = 32) -> None:
        super().__init__()
        self.model = SimpleNamespace(
            language_model=_TinyQwen3Model(num_layers, hidden_dim, vocab_size)
        )

    def forward(
        self,
        input_ids: torch.Tensor,
        attention_mask: torch.Tensor | None = None,
        output_hidden_states: bool = False,
        **kwargs: Any,
    ) -> SimpleNamespace:
        return self.model.language_model(
            input_ids=input_ids,
            attention_mask=attention_mask,
            output_hidden_states=output_hidden_states,
            **kwargs,
        )


def test_forward_hooks_nested_language_model_hierarchy() -> None:
    torch.manual_seed(19)
    nested = _NestedQwen3VLModel(num_layers=6, hidden_dim=16)
    inputs = {
        "input_ids": torch.tensor([[1, 2, 3, 4, 5], [6, 7, 8, 9, 0]], dtype=torch.long),
        "attention_mask": torch.tensor([[1, 1, 1, 1, 1], [1, 1, 1, 1, 0]], dtype=torch.bool),
    }

    cfg_hs = Qwen3SenderConfig(
        selected_layers=(2, 6),
        sender_dtype="float32",
        sender_extraction_mode="hidden_states",
        token0_policy="drop_first_valid_token",
    )
    cfg_hk = Qwen3SenderConfig(
        selected_layers=(2, 6),
        sender_dtype="float32",
        sender_extraction_mode="forward_hooks",
        token0_policy="drop_first_valid_token",
    )

    res_hs = Qwen3VLSender(cfg_hs, model=nested).extract_from_inputs(inputs)
    res_hk = Qwen3VLSender(cfg_hk, model=nested).extract_from_inputs(inputs)

    assert torch.equal(res_hs.sender_valid_mask, res_hk.sender_valid_mask)
    assert (res_hs.sender_states - res_hk.sender_states).abs().max().item() == 0.0
