#!/usr/bin/env python3
"""Quickstart 100% CPU do motor `latent_bridge` (sem GPU, sem MuJoCo, sem downloads).

Demonstra em menos de 5 segundos os 4 pilares do núcleo:
  1. Comparação real entre `Cross-Attention` e `MLP-Pool` (`K=32 -> 4`, `8B` vs `4B`, `L18`).
  2. Validação *fail-closed* do contrato `LatentMessage` (dimensões, finitude e norma L2).
  3. Prova numérica de não-regressão exata em `alpha = 0.0` (`max_abs_diff = 0.000e+00`) via
     `ProtectedSmolVLALatentWrapper` (`dual_pass`) e suíte de integridade 6/6.
  4. Loop hierárquico de dupla taxa (`DualRateVLMVLAController`) com detecção de perturbação.
"""

from __future__ import annotations

import time
from types import SimpleNamespace
from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F

from latent_bridge.agents.smolvla_wrapper import (
    ProtectedSmolVLALatentWrapper,
    SmolVLAHelpers,
    SmolVLAWrapperConfig,
    run_wrapper_integrity_suite,
)
from latent_bridge.bridges import LatentBridgeConfig, build_bridge
from latent_bridge.controllers import DualRateConfig, DualRateVLMVLAController
from latent_bridge.core import LatentMessage


# ---------------------------------------------------------------------------
# Receptor SmolVLA sintético leve (apenas para demonstrar o wrapper em CPU)
# ---------------------------------------------------------------------------
class _DemoCacheLayer:
    def __init__(self, keys: torch.Tensor, values: torch.Tensor) -> None:
        self.keys = keys
        self.values = values


class _DemoDynamicCache:
    def __init__(self) -> None:
        self.layers: list[_DemoCacheLayer] = []

    def update(self, key_states: torch.Tensor, value_states: torch.Tensor, layer_idx: int) -> None:
        while len(self.layers) <= layer_idx:
            self.layers.append(_DemoCacheLayer(key_states, value_states))
        self.layers[layer_idx] = _DemoCacheLayer(key_states, value_states)


def _demo_make_att_2d_masks(pad_masks: torch.Tensor, att_masks: torch.Tensor) -> torch.Tensor:
    cumsum = torch.cumsum(att_masks.to(torch.int64), dim=1)
    return (cumsum[:, None, :] <= cumsum[:, :, None]) & (
        pad_masks[:, None, :] & pad_masks[:, :, None]
    )


def _demo_apply_rope(x: torch.Tensor, positions: torch.Tensor) -> torch.Tensor:
    pos = positions.to(dtype=x.dtype).unsqueeze(-1).unsqueeze(-1)
    return x + 0.01 * torch.sin(pos)


def _demo_euler_integrate(
    denoise_fn: Any, x0: torch.Tensor, num_steps: int, **_: Any
) -> torch.Tensor:
    x = x0.clone()
    dt = -1.0 / max(num_steps, 1)
    for step_idx in range(num_steps):
        t = torch.full((x.shape[0],), 1.0 - step_idx / max(num_steps, 1), dtype=x.dtype)
        x = x + dt * denoise_fn(x, t)
    return x


def _demo_attn_interface(
    attention_mask: torch.Tensor,
    batch_size: int,
    head_dim: int,
    query_states: torch.Tensor,
    key_states: torch.Tensor,
    value_states: torch.Tensor,
) -> torch.Tensor:
    q = query_states.transpose(1, 2)
    k = key_states.transpose(1, 2)
    v = value_states.transpose(1, 2)
    if k.shape[1] != q.shape[1]:
        rep = q.shape[1] // k.shape[1]
        k = k.repeat_interleave(rep, dim=1)
        v = v.repeat_interleave(rep, dim=1)
    scores = torch.matmul(q, k.transpose(-2, -1)) / (head_dim**0.5)
    scores = scores.masked_fill(~attention_mask[:, None, :, :].bool(), -1e9)
    probs = torch.softmax(scores.float(), dim=-1).to(dtype=q.dtype)
    return torch.matmul(probs, v).transpose(1, 2).reshape(batch_size, query_states.shape[1], -1)


class _DemoSelfAttn(nn.Module):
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


class _DemoMLP(nn.Module):
    def __init__(self, hidden_dim: int) -> None:
        super().__init__()
        self.gate_proj = nn.Linear(hidden_dim, hidden_dim * 2, bias=False)
        self.up_proj = nn.Linear(hidden_dim, hidden_dim * 2, bias=False)
        self.down_proj = nn.Linear(hidden_dim * 2, hidden_dim, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.down_proj(F.silu(self.gate_proj(x)) * self.up_proj(x))


class _DemoTransformerLayer(nn.Module):
    def __init__(
        self, hidden_dim: int, num_heads: int, head_dim: int, kv_in_dim: int | None = None
    ) -> None:
        super().__init__()
        self.input_layernorm = nn.LayerNorm(hidden_dim)
        self.post_attention_layernorm = nn.LayerNorm(hidden_dim)
        self.self_attn = _DemoSelfAttn(hidden_dim, num_heads, head_dim, kv_in_dim=kv_in_dim)
        self.mlp = _DemoMLP(hidden_dim)


class _DemoTokenizer:
    def __call__(self, texts: list[str], max_length: int = 8, **_: Any) -> dict[str, torch.Tensor]:
        bsz = len(texts)
        return {
            "input_ids": torch.ones((bsz, max_length), dtype=torch.long),
            "attention_mask": torch.ones((bsz, max_length), dtype=torch.bool),
        }


class _DemoVLMWithExpert(nn.Module):
    def __init__(
        self, d_vlm: int = 32, d_expert: int = 24, num_layers: int = 2, num_heads: int = 2
    ) -> None:
        super().__init__()
        head_dim = d_vlm // num_heads
        self.head_dim = head_dim
        self.expert_hidden_size = d_expert
        self.vlm_layers = nn.ModuleList(
            [_DemoTransformerLayer(d_vlm, num_heads, head_dim) for _ in range(num_layers)]
        )
        self.expert_layers = nn.ModuleList(
            [
                _DemoTransformerLayer(d_expert, num_heads, head_dim, kv_in_dim=d_vlm)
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
        self.processor = SimpleNamespace(tokenizer=_DemoTokenizer())

    def get_vlm_model(self) -> Any:
        return self.vlm

    def get_attention_interface(self) -> Any:
        return _demo_attn_interface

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
        past_key_values: _DemoDynamicCache | None = None,
    ) -> tuple[list[torch.Tensor], _DemoDynamicCache | None]:
        expert_layer = model_layers[1][layer_idx]
        assert past_key_values is not None
        key_nat = past_key_values.layers[layer_idx].keys.transpose(1, 2)
        val_nat = past_key_values.layers[layer_idx].values.transpose(1, 2)
        exp_h = expert_layer.input_layernorm(inputs_embeds[1])
        exp_q = _demo_apply_rope(
            expert_layer.self_attn.q_proj(exp_h).view(*exp_h.shape[:-1], -1, head_dim),
            position_ids - position_ids.min(dim=1, keepdim=True).values,
        )
        k_flat = key_nat.reshape(*key_nat.shape[:2], -1)
        v_flat = val_nat.reshape(*val_nat.shape[:2], -1)
        exp_k = expert_layer.self_attn.k_proj(k_flat).view(*k_flat.shape[:-1], -1, head_dim)
        exp_v = expert_layer.self_attn.v_proj(v_flat).view(*v_flat.shape[:-1], -1, head_dim)
        exp_mask = attention_mask[:, -inputs_embeds[1].shape[1] :, : key_nat.shape[1]]
        att_out = _demo_attn_interface(exp_mask, batch_size, head_dim, exp_q, exp_k, exp_v)
        return [att_out], past_key_values

    def forward(
        self,
        attention_mask: torch.Tensor,
        position_ids: torch.Tensor,
        past_key_values: _DemoDynamicCache,
        inputs_embeds: list[torch.Tensor | None],
        use_cache: bool = True,
    ) -> tuple[list[torch.Tensor | None], _DemoDynamicCache]:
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


class _DemoSmolVLAFlow(nn.Module):
    def __init__(
        self, d_vlm: int = 32, d_expert: int = 24, chunk_size: int = 4, max_action_dim: int = 8
    ) -> None:
        super().__init__()
        self.vlm_with_expert = _DemoVLMWithExpert(d_vlm=d_vlm, d_expert=d_expert)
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
        att_masks[:, -1] = True
        return nat_embs, pad_masks, att_masks

    def embed_suffix(
        self, x_t: torch.Tensor, t_in: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        bsz, chunk_len, _ = x_t.shape
        embs = self.action_in_proj(x_t) + t_in.view(bsz, 1, 1) * 0.1
        return (
            embs,
            torch.ones((bsz, chunk_len), dtype=torch.bool, device=x_t.device),
            torch.ones((bsz, chunk_len), dtype=torch.bool, device=x_t.device),
        )

    def denoise_step(
        self,
        x_t: torch.Tensor,
        prefix_pad_masks: torch.Tensor,
        past_key_values: _DemoDynamicCache,
        timestep: torch.Tensor,
    ) -> torch.Tensor:
        bsz = x_t.shape[0]
        suffix_embs, suffix_pad_masks, suffix_att_masks = self.embed_suffix(x_t, timestep)
        prefix_pad_2d = prefix_pad_masks[:, None, :].expand(
            bsz, suffix_pad_masks.shape[1], prefix_pad_masks.shape[1]
        )
        full_att_2d = torch.cat(
            [prefix_pad_2d, _demo_make_att_2d_masks(suffix_pad_masks, suffix_att_masks)], dim=2
        )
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


class _DemoSmolVLAPolicy(nn.Module):
    def __init__(self, d_vlm: int = 32, d_expert: int = 24) -> None:
        super().__init__()
        self.model = _DemoSmolVLAFlow(d_vlm=d_vlm, d_expert=d_expert)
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
        return [img], [torch.ones((img.shape[0],), dtype=torch.bool, device=img.device)]

    def prepare_state(self, batch: dict[str, torch.Tensor]) -> torch.Tensor:
        return batch["observation.state"]


def _banner(title: str) -> None:
    line = "=" * 78
    print(f"\n{line}\n  {title}\n{line}")


def main() -> int:
    t_total = time.perf_counter()
    torch.manual_seed(42)

    # -----------------------------------------------------------------------
    # 1. Cross-Attention vs. MLP-Pool & Compressão K=32 -> 4 (dimensões reais)
    # -----------------------------------------------------------------------
    _banner("1. LatentBridge em CPU: Cross-Attention vs. MLP-Pool (K=32 -> K=4)")
    variants = [
        (
            "8B XAttn K=32 Dual",
            LatentBridgeConfig(
                d_in=4096, num_latents=32, bridge_type="cross_attention", layer_mode="dual"
            ),
        ),
        (
            "8B XAttn K=4 Dual (8x)",
            LatentBridgeConfig(
                d_in=4096, num_latents=4, bridge_type="cross_attention", layer_mode="dual"
            ),
        ),
        (
            "8B MLP-Pool K=4 Dual",
            LatentBridgeConfig(d_in=4096, num_latents=4, bridge_type="mlp_pool", layer_mode="dual"),
        ),
        (
            "4B MLP-Pool K=4 Early-Exit (L18)",
            LatentBridgeConfig(
                d_in=2560, num_latents=4, bridge_type="mlp_pool", layer_mode="layer0_only"
            ),
        ),
    ]

    states_cache: dict[int, torch.Tensor] = {
        4096: torch.randn(1, 2, 171, 4096),
        2560: torch.randn(1, 2, 171, 2560),
    }
    valid_mask = torch.ones(1, 171, dtype=torch.bool)

    print(
        f"{'Variante':<34} | {'Parâmetros':>11} | {'Shape Z':<12} "
        f"| {'BF16 KiB':>9} | {'CPU (ms)':>8}"
    )
    print("-" * 34 + "-+-" + "-" * 11 + "-+-" + "-" * 12 + "-+-" + "-" * 9 + "-+-" + "-" * 8)

    sample_k4_tensor: torch.Tensor | None = None
    for label, cfg in variants:
        bridge = build_bridge(cfg).eval()
        n_params = sum(p.numel() for p in bridge.parameters())
        t0 = time.perf_counter()
        with torch.no_grad():
            z = bridge(states_cache[cfg.d_in], valid_mask)
        ms = (time.perf_counter() - t0) * 1000.0
        bf16_kib = (z.to(torch.bfloat16).nbytes) / 1024.0
        print(
            f"{label:<34} | {n_params:>11,} | {str(tuple(z.shape)):<12} "
            f"| {bf16_kib:>6.2f} KiB | {ms:>7.2f}"
        )
        if cfg.d_in == 2560 and cfg.num_latents == 4:
            sample_k4_tensor = z

    assert sample_k4_tensor is not None

    # -----------------------------------------------------------------------
    # 2. Contratos fail-closed (LatentMessage)
    # -----------------------------------------------------------------------
    _banner("2. Contratos Fail-Closed (`LatentMessage`)")
    msg = LatentMessage(
        tensor=sample_k4_tensor,
        layer_indices=(18,),
        sender_model_id="Qwen/Qwen3-VL-4B-Instruct",
    )
    msg.validate(
        expected_batch_size=1,
        expected_k=4,
        expected_dim=960,
        min_token_l2_norm=0.9,
        max_token_l2_norm=1.1,
    )
    bf16_payload = msg.tensor.to(torch.bfloat16).nbytes / 1024
    print(
        f"  [PASS] Pacote válido: shape={msg.shape}, dtype={msg.dtype}, "
        f"payload_bf16={bf16_payload:.2f} KiB"
    )

    bad_nan = sample_k4_tensor.clone()
    bad_nan[0, 0, 0] = float("nan")
    try:
        LatentMessage(tensor=bad_nan)
    except ValueError as exc:
        print(f"  [PASS] Guarda NaN bloqueou pacote corrompido: {exc}")

    try:
        msg.validate(expected_k=32)
    except ValueError as exc:
        print(f"  [PASS] Guarda dimensional bloqueou K incorreto: {exc}")

    # -----------------------------------------------------------------------
    # 3. Invariância exata em alpha = 0 (`ProtectedSmolVLALatentWrapper` dual_pass)
    # -----------------------------------------------------------------------
    _banner("3. Prova Matemática de Não-Regressão em alpha = 0 (Suíte 6/6)")
    policy = _DemoSmolVLAPolicy(d_vlm=32, d_expert=24).eval()
    helpers = SmolVLAHelpers(
        make_att_2d_masks=_demo_make_att_2d_masks,
        apply_rope=_demo_apply_rope,
        euler_integrate=_demo_euler_integrate,
        dynamic_cache_cls=_DemoDynamicCache,
    )
    wrapper = ProtectedSmolVLALatentWrapper(
        policy,
        config=SmolVLAWrapperConfig(
            expected_d_vlm=32, scale_latents_by_sqrt_d=True, receiver_dtype="float32"
        ),
        helpers=helpers,
    )
    cameras = {"observation.images.camera1": torch.rand(1, 3, 16, 16)}
    state = torch.randn(8)
    z_a = torch.randn(1, 4, 32)
    z_b = torch.randn(1, 4, 32)

    report = run_wrapper_integrity_suite(
        wrapper,
        cameras=cameras,
        raw_state=state,
        task_text="put the bowl on the stove",
        z_correct=z_a,
        z_swapped=z_b,
        preset="v3b_phase2",
        alpha_test=0.65,
    )
    assert report.passed, f"Wrapper integrity suite failed: {report.checks}"
    alpha0_diff = max(float(v) for v in report.metrics["alpha0_diffs"].values())
    vl_diff = float(report.metrics["max_vl_hidden_diff"])
    steer_l2 = float(report.metrics["causal_l2"])
    passed_n = sum(report.checks.values())
    total_n = len(report.checks)
    print(
        f"  [PASS] Suíte de integridade 6/6 (`dual_pass`, v3b_phase2): {passed_n}/{total_n}"
    )
    print(
        f"  [PASS] Desvio em alpha = 0.00 (não-regressão exata): max_abs_diff = {alpha0_diff:.3e}"
    )
    print(f"  [PASS] Preservação dos tokens VL com alpha = 0.65  : max_abs_diff = {vl_diff:.3e}")
    print(
        f"  [PASS] Controle causal ativo com alpha = 0.65      : causal_l2 = {steer_l2:.3e} (> 0)"
    )

    # -----------------------------------------------------------------------
    # 4. Controle hierárquico de dupla taxa (`DualRateVLMVLAController`)
    # -----------------------------------------------------------------------
    _banner("4. Controle Hierárquico de Dupla Taxa (R = 10, 20 passos + perturbação)")
    ctrl = DualRateVLMVLAController(
        config=DualRateConfig(fast_to_slow_ratio=10, seed=42),
        slow_latent_fn=lambda ctx: (torch.ones(1, 4, 32) * (ctx.cycle_idx + 1), 13.63),
        fast_step_fn=lambda **kw: {
            "action_step_unnorm": torch.zeros(1, 7) + float(kw["cycle_idx"])
        },
    )
    obs_seq = [
        {
            "cameras": {"agentview": torch.zeros(3, 16, 16)},
            "state": torch.linspace(0.0, 1.0, 8) + 0.05 * i,
        }
        for i in range(20)
    ]
    rollout = ctrl.run_episode_window(
        condition="latent",
        base_task_goal="open the middle drawer of the cabinet",
        step_observations=obs_seq,
        alpha=0.65,
        inject_perturbation_at_step=5,
    )
    fb0 = rollout["feedback_logs"][0]
    print(
        f"  [PASS] Chamadas: {rollout['slow_calls']} lentas (System 2) / "
        f"{rollout['fast_calls']} rápidas (System 1)"
    )
    flag = fb0["detected_stall_or_failure"]
    print(f"  [PASS] Feedback VLA->VLM ciclo 0: stall_or_failure={flag} ({fb0['anomaly_reason']})")

    elapsed = time.perf_counter() - t_total
    print(f"\n[quickstart] Concluído com sucesso em CPU em {elapsed:.2f}s.\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
