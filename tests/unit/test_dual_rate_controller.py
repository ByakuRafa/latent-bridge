"""Offline CPU unit tests for DualRateVLMVLAController (10:1 schedule, sawtooth, feedback)."""

from __future__ import annotations

from typing import Any

import torch

from latent_bridge.controllers.dual_rate import (
    DualRateConfig,
    DualRateVLMVLAController,
    SlowContext,
)


def _make_synthetic_episode(num_steps: int = 20) -> list[dict[str, Any]]:
    return [
        {
            "cameras": {"cam1": torch.full((1, 3, 8, 8), float(i) / max(num_steps, 1))},
            "state": torch.full((6,), float(i) * 0.1),
            "total_episode_steps": num_steps,
        }
        for i in range(num_steps)
    ]


def test_dual_rate_10_to_1_schedule_and_context_age_sawtooth() -> None:
    seen_z_ids: list[int] = []

    def _slow_latent(ctx: SlowContext) -> tuple[torch.Tensor, float]:
        z = torch.full((1, 4, 8), float(ctx.cycle_idx + 1))
        return z, 12.5

    def _fast_step(
        *,
        cameras: dict[str, Any],
        raw_state: torch.Tensor,
        task_text: str,
        z_latent: torch.Tensor | None,
        alpha: float,
        fast_step_idx: int,
        cycle_idx: int,
        context_age: int,
    ) -> dict[str, Any]:
        assert z_latent is not None
        seen_z_ids.append(id(z_latent))
        act = raw_state.unsqueeze(0) + alpha * z_latent[:, 0, :6]
        return {"action_step_unnorm": act}

    ctrl = DualRateVLMVLAController(
        fast_step_fn=_fast_step,
        slow_latent_fn=_slow_latent,
        config=DualRateConfig(fast_to_slow_ratio=10),
    )
    res = ctrl.run_episode_window(
        condition="latent",
        base_task_goal="pick up the bowl",
        step_observations=_make_synthetic_episode(20),
        alpha=0.3,
    )

    assert res["slow_calls"] == 2
    assert res["fast_calls"] == 20
    ages = [entry["context_age"] for entry in res["step_logs"]]
    assert ages == list(range(10)) + list(range(10))
    cycles = [entry["cycle_idx"] for entry in res["step_logs"]]
    assert cycles == [0] * 10 + [1] * 10
    # Cached z_latent is reused across each 10-step cycle
    assert len(set(seen_z_ids[:10])) == 1
    assert len(set(seen_z_ids[10:])) == 1
    assert seen_z_ids[0] != seen_z_ids[10]


def test_mid_episode_perturbation_reactivity_and_vla_to_vlm_feedback() -> None:
    captured_contexts: list[SlowContext] = []

    def _slow_latent(ctx: SlowContext) -> torch.Tensor:
        captured_contexts.append(ctx)
        # Feedback at cycle 1 changes z_latent when anomaly/feedback is present
        if ctx.feedback is not None and ctx.feedback.detected_stall_or_failure:
            return torch.full((1, 4, 8), 99.0)
        return torch.full((1, 4, 8), 1.0)

    def _fast_step(
        *,
        cameras: dict[str, Any],
        raw_state: torch.Tensor,
        task_text: str,
        z_latent: torch.Tensor | None,
        alpha: float,
        fast_step_idx: int,
        cycle_idx: int,
        context_age: int,
    ) -> dict[str, Any]:
        assert z_latent is not None
        # Fast policy reacts immediately to raw_state + cached z_latent
        return {"action_step_unnorm": (raw_state[:6] + z_latent[0, 0, :6]).unsqueeze(0)}

    ctrl = DualRateVLMVLAController(
        fast_step_fn=_fast_step,
        slow_latent_fn=_slow_latent,
        config=DualRateConfig(fast_to_slow_ratio=10),
    )
    ep = _make_synthetic_episode(20)
    res_nom = ctrl.run_episode_window(
        condition="latent",
        base_task_goal="pick up the bowl",
        step_observations=ep,
        alpha=1.0,
        inject_perturbation_at_step=None,
    )
    captured_contexts.clear()
    res_pert = ctrl.run_episode_window(
        condition="latent",
        base_task_goal="pick up the bowl",
        step_observations=ep,
        alpha=1.0,
        inject_perturbation_at_step=5,
    )

    # Immediate fast-step reactivity at k=5 with the same cached z_latent
    assert res_pert["step_logs"][5]["perturbed"] is True
    diff_k5 = (
        (res_pert["step_logs"][5]["pred_action"] - res_nom["step_logs"][5]["pred_action"])
        .norm()
        .item()
    )
    assert diff_k5 > 0.0

    # Structured VLA -> VLM feedback propagated at cycle 1 refresh
    assert len(captured_contexts) == 2
    assert captured_contexts[0].feedback is None
    assert captured_contexts[1].feedback is not None
    assert captured_contexts[1].feedback.detected_stall_or_failure is True
    assert not torch.equal(res_pert["slow_latents_history"][0], res_pert["slow_latents_history"][1])
    assert torch.all(res_pert["slow_latents_history"][1] == 99.0)


def test_controller_condition_dispatch_vla_alone_and_text_comm() -> None:
    def _fast_step(**kwargs: Any) -> dict[str, Any]:
        return {"action_step_norm": torch.ones((1, 6))}

    ctrl = DualRateVLMVLAController(
        fast_step_fn=_fast_step,
        slow_text_fn=lambda ctx: (f"grasp step {ctx.cycle_idx}", 5.0),
        config=DualRateConfig(fast_to_slow_ratio=10),
    )
    ep = _make_synthetic_episode(12)

    res_alone = ctrl.run_episode_window(
        condition="vla_alone",
        base_task_goal="open drawer",
        step_observations=ep,
    )
    assert res_alone["slow_calls"] == 0
    assert res_alone["fast_calls"] == 12
    assert res_alone["step_logs"][0]["task_prompt"] == "open drawer"

    res_text = ctrl.run_episode_window(
        condition="text_comm",
        base_task_goal="open drawer",
        step_observations=ep,
    )
    assert res_text["slow_calls"] == 2
    assert res_text["step_logs"][0]["task_prompt"] == "open drawer. Current step: grasp step 0"
    assert res_text["step_logs"][10]["task_prompt"] == "open drawer. Current step: grasp step 1"
