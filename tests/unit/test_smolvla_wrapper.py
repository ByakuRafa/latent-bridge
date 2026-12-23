"""Offline CPU unit tests for ProtectedSmolVLALatentWrapper and 6/6 mathematical integrity."""

from __future__ import annotations

from types import SimpleNamespace
from typing import Any

import pytest
import torch
import torch.nn as nn
import torch.nn.functional as F

from latent_bridge.agents.smolvla_wrapper import (
    ProtectedSmolVLALatentWrapper,
    SmolVLAHelpers,
    SmolVLAWrapperConfig,
    run_wrapper_integrity_suite,
    verify_cross_attn_signature,
    verify_flip_images_behavior,
)


class _TinyDynamicCacheLayer:
    def __init__(self, keys: torch.Tensor, values: torch.Tensor) -> None:
        self.keys = keys
        self.values = values


class _TinyDynamicCache:
    def __init__(self) -> None:
        self.layers: list[_TinyDynamicCacheLayer] = []

    def update(self, key_states: torch.Tensor, value_states: torch.Tensor, layer_idx: int) -> None:
        while len(self.layers) <= layer_idx:
            self.layers.append(_TinyDynamicCacheLayer(key_states, value_states))
        self.layers[layer_idx] = _TinyDynamicCacheLayer(key_states, value_states)


def _tiny_make_att_2d_masks(pad_masks: torch.Tensor, att_masks: torch.Tensor) -> torch.Tensor:
    cumsum = torch.cumsum(att_masks.to(torch.int64), dim=1)
    att_2d = cumsum[:, None, :] <= cumsum[:, :, None]
    pad_2d = pad_masks[:, None, :] & pad_masks[:, :, None]
    return att_2d & pad_2d


def _tiny_apply_rope(x: torch.Tensor, positions: torch.Tensor) -> torch.Tensor:
    # Deterministic position-dependent rotation for testing
    pos = positions.to(dtype=x.dtype).unsqueeze(-1).unsqueeze(-1)
    return x + 0.01 * torch.sin(pos)


def _tiny_euler_integrate(
    denoise_fn: Any, x0: torch.Tensor, num_steps: int, **_: Any
) -> torch.Tensor:
    x = x0.clone()
    dt = -1.0 / max(num_steps, 1)
    bsz = x.shape[0]
    for step_idx in range(num_steps):
        t = torch.full((bsz,), 1.0 - step_idx / max(num_steps, 1), device=x.device, dtype=x.dtype)
        v = denoise_fn(x, t)
        x = x + dt * v
    return x


def _tiny_attn_interface(
    attention_mask: torch.Tensor,
    batch_size: int,
    head_dim: int,
    query_states: torch.Tensor,
    key_states: torch.Tensor,
    value_states: torch.Tensor,
) -> torch.Tensor:
    # query: [B, Q, H_q, D], key/value: [B, K, H_kv, D]
    q = query_states.transpose(1, 2)  # [B, H, Q, D]
    k = key_states.transpose(1, 2)
    v = value_states.transpose(1, 2)
    if k.shape[1] != q.shape[1]:
        repeat_factor = q.shape[1] // k.shape[1]
        k = k.repeat_interleave(repeat_factor, dim=1)
        v = v.repeat_interleave(repeat_factor, dim=1)
    scores = torch.matmul(q, k.transpose(-2, -1)) / (head_dim**0.5)
    mask_4d = attention_mask[:, None, :, :].to(dtype=torch.bool)
    scores = scores.masked_fill(~mask_4d, -1e9)
    probs = torch.softmax(scores.float(), dim=-1).to(dtype=q.dtype)
    out = torch.matmul(probs, v)  # [B, H, Q, D]
    return out.transpose(1, 2).reshape(batch_size, query_states.shape[1], -1)


class _TinySelfAttn(nn.Module):
    def __init__(
        self, hidden_dim: int, num_heads: int, head_dim: int, kv_in_dim: int | None = None
    ) -> None:
        super().__init__()
        self.head_dim = head_dim
        kv_in = kv_in_dim if kv_in_dim is not None else hidden_dim
        self.q_proj = nn.Linear(hidden_dim, num_heads * head_dim, bias=False)
        self.k_proj = nn.Linear(kv_in, num_heads * head_dim, bias=False)
        self.v_proj = nn.Linear(kv_in, num_heads * head_dim, bias=False)
        self.o_proj = nn.Linear(num_heads * head_dim, hidden_dim, bias=False)


class _TinyMLP(nn.Module):
    def __init__(self, hidden_dim: int) -> None:
        super().__init__()
        self.gate_proj = nn.Linear(hidden_dim, hidden_dim * 2, bias=False)
        self.up_proj = nn.Linear(hidden_dim, hidden_dim * 2, bias=False)
        self.down_proj = nn.Linear(hidden_dim * 2, hidden_dim, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.down_proj(F.silu(self.gate_proj(x)) * self.up_proj(x))


class _TinyTransformerLayer(nn.Module):
    def __init__(
        self, hidden_dim: int, num_heads: int, head_dim: int, kv_in_dim: int | None = None
    ) -> None:
        super().__init__()
        self.input_layernorm = nn.LayerNorm(hidden_dim)
        self.post_attention_layernorm = nn.LayerNorm(hidden_dim)
        self.self_attn = _TinySelfAttn(hidden_dim, num_heads, head_dim, kv_in_dim=kv_in_dim)
        self.mlp = _TinyMLP(hidden_dim)


class _TinyVLMWithExpert(nn.Module):
    def __init__(
        self, d_vlm: int = 32, d_expert: int = 24, num_layers: int = 3, num_heads: int = 2
    ) -> None:
        super().__init__()
        head_dim = d_vlm // num_heads
        self.head_dim = head_dim
        self.expert_hidden_size = d_expert
        self.vlm_layers = nn.ModuleList(
            [_TinyTransformerLayer(d_vlm, num_heads, head_dim) for _ in range(num_layers)]
        )
        self.expert_layers = nn.ModuleList(
            [
                _TinyTransformerLayer(d_expert, num_heads, head_dim, kv_in_dim=d_vlm)
                for _ in range(num_layers)
            ]
        )
        self.vlm = SimpleNamespace(
            config=SimpleNamespace(
                text_config=SimpleNamespace(hidden_size=d_vlm, head_dim=head_dim)
            ),
            text_model=SimpleNamespace(layers=self.vlm_layers),
        )
        self.config = self.vlm.config
        self.processor = SimpleNamespace(tokenizer=_TinyTokenizer())

    def get_vlm_model(self) -> Any:
        return self.vlm

    def get_attention_interface(self) -> Any:
        return _tiny_attn_interface

    def forward_cross_attn_layer(
        self,
        model_layers: Any,
        inputs_embeds: list[torch.Tensor | None],
        layer_idx: int,
        position_ids: torch.Tensor,
        attention_mask: torch.Tensor,
        batch_size: int,
        head_dim: int,
        use_cache: bool = True,
        past_key_values: _TinyDynamicCache | None = None,
    ) -> tuple[list[torch.Tensor], _TinyDynamicCache | None]:
        expert_layer = model_layers[1][layer_idx]
        assert past_key_values is not None
        key_nat = past_key_values.layers[layer_idx].keys.transpose(1, 2)
        val_nat = past_key_values.layers[layer_idx].values.transpose(1, 2)
        exp_h = expert_layer.input_layernorm(inputs_embeds[1])
        exp_q = _tiny_apply_rope(
            expert_layer.self_attn.q_proj(exp_h).view(*exp_h.shape[:-1], -1, head_dim),
            position_ids - position_ids.min(dim=1, keepdim=True).values,
        )
        k_flat = key_nat.reshape(*key_nat.shape[:2], -1)
        v_flat = val_nat.reshape(*val_nat.shape[:2], -1)
        exp_k = expert_layer.self_attn.k_proj(k_flat).view(*k_flat.shape[:-1], -1, head_dim)
        exp_v = expert_layer.self_attn.v_proj(v_flat).view(*v_flat.shape[:-1], -1, head_dim)
        exp_mask = attention_mask[:, -inputs_embeds[1].shape[1] :, : key_nat.shape[1]]
        att_out = _tiny_attn_interface(exp_mask, batch_size, head_dim, exp_q, exp_k, exp_v)
        return [att_out], past_key_values

    def forward(
        self,
        attention_mask: torch.Tensor,
        position_ids: torch.Tensor,
        past_key_values: _TinyDynamicCache,
        inputs_embeds: list[torch.Tensor | None],
        use_cache: bool = True,
    ) -> tuple[list[torch.Tensor | None], _TinyDynamicCache]:
        x_exp = inputs_embeds[1]
        assert x_exp is not None
        bsz = x_exp.shape[0]
        model_layers = [self.vlm_layers, self.expert_layers]
        for layer_idx, exp_layer in enumerate(self.expert_layers):
            att_outs, past_key_values = self.forward_cross_attn_layer(
                model_layers,
                [None, x_exp],
                layer_idx,
                position_ids,
                attention_mask,
                bsz,
                self.head_dim,
                use_cache=use_cache,
                past_key_values=past_key_values,
            )
            o = exp_layer.self_attn.o_proj(att_outs[-1]) + x_exp
            x_exp = exp_layer.mlp(exp_layer.post_attention_layernorm(o)) + o
        return [None, x_exp], past_key_values


class _TinyTokenizer:
    def __call__(self, texts: list[str], max_length: int = 8, **_: Any) -> dict[str, torch.Tensor]:
        bsz = len(texts)
        ids = torch.ones((bsz, max_length), dtype=torch.long)
        mask = torch.ones((bsz, max_length), dtype=torch.bool)
        return {"input_ids": ids, "attention_mask": mask}


class _TinyVLMFlow(nn.Module):
    def __init__(
        self, d_vlm: int = 32, d_expert: int = 24, chunk_size: int = 4, max_action_dim: int = 8
    ) -> None:
        super().__init__()
        self.vlm_with_expert = _TinyVLMWithExpert(d_vlm=d_vlm, d_expert=d_expert)
        self.img_proj = nn.Linear(3, d_vlm)
        self.lang_emb = nn.Embedding(16, d_vlm)
        self.state_proj = nn.Linear(8, d_vlm)
        self.action_in_proj = nn.Linear(max_action_dim, d_expert)
        self.action_out_proj = nn.Linear(d_expert, max_action_dim)
        self.config = SimpleNamespace(num_steps=2)
        self.rtc_processor = None
        self.chunk_size = chunk_size

    def _rtc_enabled(self) -> bool:
        return False

    def sample_noise(self, shape: tuple[int, ...], device: torch.device) -> torch.Tensor:
        return torch.zeros(shape, device=device, dtype=torch.float32)

    def embed_prefix(
        self,
        images: list[torch.Tensor],
        img_masks: list[torch.Tensor],
        lang_tokens: torch.Tensor,
        lang_masks: torch.Tensor,
        state: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        bsz = state.shape[0]
        img_feat = self.img_proj(images[0].mean(dim=(-2, -1))).unsqueeze(1).expand(bsz, 2, -1)
        lang_feat = self.lang_emb(lang_tokens[:, :3])
        state_feat = self.state_proj(state).unsqueeze(1)
        nat_embs = torch.cat([img_feat, lang_feat, state_feat], dim=1)
        pad_masks = torch.ones((bsz, nat_embs.shape[1]), dtype=torch.bool, device=state.device)
        att_masks = torch.zeros((bsz, nat_embs.shape[1]), dtype=torch.bool, device=state.device)
        att_masks[:, -1] = True  # state token is after VL tokens (vl_len = 5)
        return nat_embs, pad_masks, att_masks

    def embed_suffix(
        self, x_t: torch.Tensor, t_in: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        bsz, chunk_len, _ = x_t.shape
        embs = self.action_in_proj(x_t) + t_in.view(bsz, 1, 1) * 0.1
        pad_masks = torch.ones((bsz, chunk_len), dtype=torch.bool, device=x_t.device)
        att_masks = torch.ones((bsz, chunk_len), dtype=torch.bool, device=x_t.device)
        return embs, pad_masks, att_masks

    def denoise_step(
        self,
        x_t: torch.Tensor,
        prefix_pad_masks: torch.Tensor,
        past_key_values: _TinyDynamicCache,
        timestep: torch.Tensor,
    ) -> torch.Tensor:
        bsz = x_t.shape[0]
        suffix_embs, suffix_pad_masks, suffix_att_masks = self.embed_suffix(x_t, timestep)
        prefix_pad_2d = prefix_pad_masks[:, None, :].expand(
            bsz, suffix_pad_masks.shape[1], prefix_pad_masks.shape[1]
        )
        suffix_att_2d = _tiny_make_att_2d_masks(suffix_pad_masks, suffix_att_masks)
        full_att_2d = torch.cat([prefix_pad_2d, suffix_att_2d], dim=2)
        pos_ids = (
            prefix_pad_masks.sum(dim=-1, keepdim=True) + torch.cumsum(suffix_pad_masks, dim=1) - 1
        )
        outputs, _ = self.vlm_with_expert.forward(
            attention_mask=full_att_2d,
            position_ids=pos_ids,
            past_key_values=past_key_values,
            inputs_embeds=[None, suffix_embs],
            use_cache=True,
        )
        return self.action_out_proj(outputs[1][:, -self.chunk_size :])


class _TinySmolVLAPolicy(nn.Module):
    def __init__(self, d_vlm: int = 32, d_expert: int = 24) -> None:
        super().__init__()
        self.model = _TinyVLMFlow(d_vlm=d_vlm, d_expert=d_expert)
        self.config = SimpleNamespace(
            chunk_size=4,
            max_action_dim=8,
            action_feature=SimpleNamespace(shape=(7,)),
            input_features={"observation.state": SimpleNamespace(shape=(8,))},
            image_features={"observation.images.camera1": SimpleNamespace(shape=(3, 16, 16))},
            tokenizer_max_length=8,
        )

    def prepare_images(
        self, batch: dict[str, torch.Tensor]
    ) -> tuple[list[torch.Tensor], list[torch.Tensor]]:
        img = batch["observation.images.camera1"]
        mask = torch.ones((img.shape[0],), dtype=torch.bool, device=img.device)
        return [img], [mask]

    def prepare_state(self, batch: dict[str, torch.Tensor]) -> torch.Tensor:
        return batch["observation.state"]


def _build_tiny_wrapper(
    policy_dtype: torch.dtype = torch.float32,
) -> ProtectedSmolVLALatentWrapper:
    torch.manual_seed(42)
    policy = _TinySmolVLAPolicy(d_vlm=32, d_expert=24).to(dtype=policy_dtype)
    helpers = SmolVLAHelpers(
        make_att_2d_masks=_tiny_make_att_2d_masks,
        apply_rope=_tiny_apply_rope,
        euler_integrate=_tiny_euler_integrate,
        dynamic_cache_cls=_TinyDynamicCache,
    )
    dtype_name = str(policy_dtype).replace("torch.", "")
    cfg = SmolVLAWrapperConfig(
        expected_d_vlm=32,
        scale_latents_by_sqrt_d=True,
        receiver_dtype=dtype_name,
    )
    return ProtectedSmolVLALatentWrapper(policy, config=cfg, helpers=helpers)


def test_wrapper_6_of_6_integrity_suite_both_presets() -> None:
    wrapper = _build_tiny_wrapper()
    cameras = {"observation.images.camera1": torch.rand(1, 3, 16, 16)}
    state = torch.randn(8)
    z_a = torch.randn(1, 6, 32)
    z_b = torch.randn(1, 6, 32)

    for preset in ("v2_phase1", "v3b_phase2"):
        report = run_wrapper_integrity_suite(
            wrapper,
            cameras=cameras,
            raw_state=state,
            task_text="pick up the bowl",
            z_correct=z_a,
            z_swapped=z_b,
            preset=preset,
            alpha_test=0.30,
        )
        assert report.passed, f"Preset {preset} failed: {report.checks} | {report.metrics}"
        assert all(report.checks.values())


def test_cross_attn_signature_guard_fails_loudly_on_api_drift() -> None:
    wrapper = _build_tiny_wrapper()

    def _drifted_fn(model_layers: Any, inputs_embeds: Any, renamed_arg: Any) -> None:
        return None

    with pytest.raises(RuntimeError, match="LeRobot API drift detected"):
        verify_cross_attn_signature(_drifted_fn)

    wrapper.vlm_with_expert.forward_cross_attn_layer = _drifted_fn
    with pytest.raises(RuntimeError, match="LeRobot API drift detected"):
        with wrapper._scoped_gated_expert_cross_attn(
            z_kv_per_layer={0: (torch.zeros(1, 1, 1, 16), torch.zeros(1, 1, 1, 16))},
            alpha=0.5,
        ):
            pass


def test_cross_device_and_dtype_latent_payload_transfer() -> None:
    wrapper = _build_tiny_wrapper()
    z_bf16 = torch.randn(1, 6, 32, dtype=torch.bfloat16)
    transferred = wrapper.prepare_latent_payload(z_bf16)
    assert transferred.device == wrapper.device
    assert transferred.dtype == wrapper.dtype
    assert torch.all(torch.isfinite(transferred))

    z_nan = z_bf16.clone()
    z_nan[0, 0, 0] = float("nan")
    with pytest.raises(ValueError, match="non-finite"):
        wrapper.prepare_latent_payload(z_nan)


def test_functional_verify_flip_images_behavior() -> None:
    res_flip = verify_flip_images_behavior(
        lambda img: torch.flip(img, dims=[-2, -1]), expect_flip=True
    )
    assert res_flip.passed is True
    assert res_flip.observed_flipped is True

    with pytest.raises(AssertionError, match="flip_images verification failed"):
        verify_flip_images_behavior(lambda img: img, expect_flip=True, raise_on_fail=True)


def test_bfloat16_wrapper_accepts_float32_inputs_and_returns_float32_actions() -> None:
    wrapper = _build_tiny_wrapper(policy_dtype=torch.bfloat16)
    assert wrapper.dtype == torch.bfloat16

    cameras = {"observation.images.camera1": torch.rand(1, 3, 16, 16, dtype=torch.float32)}
    raw_state = torch.randn(8, dtype=torch.float32)
    z_a = torch.randn(1, 6, 32, dtype=torch.float32)
    z_b = torch.randn(1, 6, 32, dtype=torch.float32)

    out = wrapper.predict_action_chunk(
        cameras=cameras,
        raw_state=raw_state,
        task_text="pick up the bowl",
        z_latent=z_a,
        alpha=0.35,
    )
    assert out["action_chunk_norm"].dtype == torch.float32
    assert out["action_chunk_unnorm"].dtype == torch.float32
    assert out["action_chunk_norm"].shape == (1, wrapper.chunk_size, wrapper.action_dim)
    assert torch.all(torch.isfinite(out["action_chunk_norm"]))

    report = run_wrapper_integrity_suite(
        wrapper,
        cameras=cameras,
        raw_state=raw_state,
        task_text="pick up the bowl",
        z_correct=z_a,
        z_swapped=z_b,
        preset="v2_phase1",
        alpha_test=0.30,
    )
    assert report.passed, f"bfloat16 6/6 suite failed: {report.checks} | {report.metrics}"

    cached = wrapper.precompute_frozen_vl_prefix(
        cameras=cameras,
        raw_state=raw_state,
        task_text="pick up the bowl",
    )
    actions_norm = torch.randn(1, wrapper.chunk_size, wrapper.max_action_dim, dtype=torch.float32)
    action_is_pad = torch.zeros(1, wrapper.chunk_size, dtype=torch.bool)
    noise = torch.randn_like(actions_norm)
    time_t = torch.tensor([0.5], dtype=torch.float32)

    loss_cached, l16_probe = wrapper.forward_flow_matching_from_cached_vl(
        cached_vl_list=[cached],
        actions_norm_padded=actions_norm,
        action_is_pad=action_is_pad,
        z_latent=z_a,
        alpha=0.35,
        noise=noise,
        time_t=time_t,
        x_probe=torch.zeros_like(actions_norm),
        t_probe=torch.tensor([0.5], dtype=torch.float32),
    )
    assert loss_cached.dtype == torch.float32
    assert torch.all(torch.isfinite(loss_cached))
    assert l16_probe is not None and l16_probe.dtype == torch.float32

    loss_full = wrapper.forward_flow_matching_full(
        cameras=cameras,
        raw_state=raw_state,
        task_text="pick up the bowl",
        actions_norm_padded=actions_norm,
        action_is_pad=action_is_pad,
        z_latent=z_a,
        alpha=0.35,
        noise=noise,
        time_t=time_t,
    )
    assert loss_full.dtype == torch.float32
    assert torch.all(torch.isfinite(loss_full))

    feats = wrapper.extract_layer16_expert_features(
        cameras=cameras,
        raw_state=raw_state,
        task_text="pick up the bowl",
        z_latent=z_a,
        alpha=0.35,
    )
    assert feats.dtype == torch.float32
    assert torch.all(torch.isfinite(feats))

    out_fused = wrapper.predict_action_chunk(
        cameras=cameras,
        raw_state=raw_state,
        task_text="pick up the bowl",
        z_latent=z_a,
        alpha=0.35,
        gating_mode="fused_single_pass",
    )
    assert out_fused["action_chunk_norm"].dtype == torch.float32
    assert out_fused["action_chunk_unnorm"].dtype == torch.float32
    assert torch.all(torch.isfinite(out_fused["action_chunk_norm"]))

    out_fused_zero = wrapper.predict_action_chunk(
        cameras=cameras,
        raw_state=raw_state,
        task_text="pick up the bowl",
        z_latent=z_a,
        alpha=0.0,
        gating_mode="fused_single_pass",
    )
    assert out_fused_zero["action_chunk_norm"].dtype == torch.float32
    assert torch.all(torch.isfinite(out_fused_zero["action_chunk_norm"]))
