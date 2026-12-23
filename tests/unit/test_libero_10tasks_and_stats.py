"""Offline CPU unit tests for 10-task LIBERO-Goal scaling, splits, paraphrases, and Wilson CI."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import pytest
import torch
import torch.nn as nn

from latent_bridge.bridges.hierarchical import LatentBridge, LatentBridgeConfig
from latent_bridge.training.flow_calibration import calibrate_learned_null_latent
from latent_bridge_bench.data.libero_dataset import (
    LiberoSplitConfig,
    build_disjoint_episode_splits,
    format_libero_paraphrase_prompt,
    resolve_paraphrase_goal,
)
from latent_bridge_bench.evaluation.causal_suite import (
    CausalConditionSpec,
    CausalSuiteRunner,
    format_causal_results_markdown,
)
from latent_bridge_bench.evaluation.libero import (
    summarize_libero_rollouts,
    wilson_confidence_interval,
)
from latent_bridge_bench.pipelines.libero_closed_loop import load_experiment_yaml

REPO_ROOT = Path(__file__).resolve().parents[2]


class _TinyFrozenReceiver(nn.Module):
    def __init__(self, chunk_size: int = 4, max_action_dim: int = 7, d_vlm: int = 16) -> None:
        super().__init__()
        self.chunk_size = chunk_size
        self.max_action_dim = max_action_dim
        self.d_vlm = d_vlm
        self.proj = nn.Linear(d_vlm, max_action_dim, bias=False)
        self.eval()
        self.requires_grad_(False)

    def forward_flow_matching_from_cached_vl(
        self,
        vc: list[Any],
        actions_norm_padded: torch.Tensor,
        action_is_pad: torch.Tensor,
        z_latent: torch.Tensor,
        alpha: float | torch.Tensor,
        noise: torch.Tensor,
        time_t: torch.Tensor,
    ) -> tuple[torch.Tensor, None]:
        del vc, action_is_pad, time_t
        pred = self.proj(z_latent.mean(dim=1)).unsqueeze(1).expand_as(actions_norm_padded)
        loss = ((pred * float(alpha) - (actions_norm_padded - noise)) ** 2).mean(dim=(1, 2))
        return loss, None


def test_libero_10tasks_yaml_and_eight_conditions() -> None:
    exp = load_experiment_yaml(
        REPO_ROOT
        / "benchmarks"
        / "configs"
        / "experiments"
        / "01_protocols"
        / "goal_text_zeroshot_8b.yaml"
    )
    assert exp["target_task_ids"] == list(range(10))
    assert set(exp["train_task_ids"]).isdisjoint(set(exp["held_out_task_ids"]))
    assert int(exp["calibration"]["epochs"]) == 40
    cond_names = [c["name"] for c in exp["causal_conditions"]]
    for required in (
        "vla_alone_ambiguous",
        "learned_null",
        "norm_matched_noise",
        "latent_bridge_correct",
        "latent_bridge_paraphrase",
        "latent_bridge_swapped",
        "text_comm",
        "vla_oracle_text",
    ):
        assert required in cond_names
    para_spec = next(c for c in exp["causal_conditions"] if c["name"] == "latent_bridge_paraphrase")
    assert para_spec["use_bridge"] is True
    assert para_spec["prompt_mode"] == "paraphrase"
    assert para_spec["alpha_mode"] == "calibrated"


def test_held_out_task_split_isolation_and_overlap_rejection() -> None:
    episodes_by_task = {tid: list(range(tid * 100, tid * 100 + 30)) for tid in range(10)}
    cfg = LiberoSplitConfig(
        target_task_ids=tuple(range(10)),
        train_task_ids=tuple(range(8)),
        held_out_task_ids=(8, 9),
        train_eps_per_task=18,
        val_eps_per_task=4,
        eval_eps_per_task=4,
    )
    split = build_disjoint_episode_splits(episodes_by_task, cfg)
    assert set(split.train_task_ids).isdisjoint(set(split.held_out_task_ids))
    assert split.train_ep_ids.isdisjoint(split.eval_ep_ids)
    for ep in split.train_ep_ids:
        assert split.ep_to_task_id[ep] in split.train_task_ids
    for tid in split.held_out_task_ids:
        assert any(split.ep_to_task_id[ep] == tid for ep in split.eval_ep_ids)

    with pytest.raises(ValueError, match="disjoint"):
        LiberoSplitConfig(
            target_task_ids=(0, 1, 2),
            train_task_ids=(0, 1),
            held_out_task_ids=(1, 2),
        )


def test_paraphrase_prompt_formatting() -> None:
    paraphrase_map = {8: "push the plate toward the front of the stove"}
    resolved = resolve_paraphrase_goal(
        8, "push the plate to the front of the stove", paraphrase_map
    )
    assert resolved == "push the plate toward the front of the stove"
    prompt = format_libero_paraphrase_prompt("fallback", resolved)
    assert "Global Manipulation Task: push the plate toward the front of the stove" in prompt


def test_wilson_ci_edge_cases_and_rollout_summary() -> None:
    lo0, hi0 = wilson_confidence_interval(0, 9)
    assert lo0 == 0.0 and 0.25 < hi0 < 0.35

    lo7, hi7 = wilson_confidence_interval(7, 9)
    assert 0.40 < lo7 < 0.50 and 0.90 < hi7 < 0.97

    lo9, hi9 = wilson_confidence_interval(9, 9)
    assert 0.65 < lo9 < 0.75 and hi9 == 1.0

    assert wilson_confidence_interval(0, 0) == (0.0, 0.0)

    episodes = [
        {
            "task_id": 0,
            "split_group": "seen_tasks",
            "condition": "latent_bridge_correct",
            "seed": s,
            "success": s < 2,
            "causal_probe": {"probe_coverage": 1.0, "interacted_with_swapped_target": None},
        }
        for s in range(3)
    ] + [
        {
            "task_id": 8,
            "split_group": "held_out_tasks",
            "condition": "latent_bridge_correct",
            "seed": s,
            "success": True,
            "causal_probe": {"probe_coverage": 1.0, "interacted_with_swapped_target": None},
        }
        for s in range(3)
    ]
    summary = summarize_libero_rollouts(episodes)
    cond = summary["by_condition"]["latent_bridge_correct"]
    assert cond["success_ci95_low"] <= cond["success_rate"] <= cond["success_ci95_high"]
    assert cond["by_task"]["8"]["success_rate"] == 1.0
    assert cond["by_split_group"]["held_out_tasks"]["success_rate"] == 1.0
    md = format_causal_results_markdown(summary)
    assert "95% Wilson CI" in md
    assert "Per-Task Breakdown" in md


def test_learned_null_calibration_and_seven_condition_dispatch() -> None:
    bridge = LatentBridge(
        LatentBridgeConfig(d_in=16, d_bottleneck=8, d_out=16, num_latents=4, num_heads=2)
    )
    receiver = _TinyFrozenReceiver(chunk_size=4, max_action_dim=7, d_vlm=16)
    records = [
        {
            "vl_cache": {},
            "action_chunk_norm": torch.ones((4, 7), dtype=torch.float32),
            "action_is_pad": torch.zeros((4,), dtype=torch.bool),
        }
    ]
    z_null = calibrate_learned_null_latent(
        bridge=bridge,
        receiver_wrapper=receiver,
        records=records,
        alpha=0.35,
        num_steps=5,
        sample_noise_fn=lambda shape, dev: torch.zeros(shape, device=dev),
        sample_time_fn=lambda bsz, dev: torch.full((bsz,), 0.5, device=dev),
    )
    assert z_null.shape == (1, 4, 16)
    expected_norm = float(bridge.gamma.detach().abs().item())
    token_norms = z_null.norm(dim=-1)
    assert torch.allclose(token_norms, torch.full_like(token_norms, expected_norm), atol=1e-4)

    exp = load_experiment_yaml(
        REPO_ROOT
        / "benchmarks"
        / "configs"
        / "experiments"
        / "01_protocols"
        / "goal_text_zeroshot_8b.yaml"
    )
    specs = [CausalConditionSpec.from_dict(c) for c in exp["causal_conditions"]]
    runner = CausalSuiteRunner(specs)
    res = runner.run(
        lambda c: [
            {
                "task_id": 0,
                "condition": c.name,
                "seed": 0,
                "success": c.name in {"latent_bridge_correct", "vla_oracle_text"},
                "causal_probe": {"probe_coverage": 0.0, "interacted_with_swapped_target": None},
            }
        ],
        summarize_fn=summarize_libero_rollouts,
    )
    assert len(res["by_condition"]) == len(specs)
