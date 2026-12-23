"""Offline CPU unit tests for causal suite, latency summary, and fixed robosuite probe."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest

from latent_bridge_bench.evaluation.causal_suite import (
    CausalConditionSpec,
    CausalSuiteRunner,
    save_causal_results_json,
    save_causal_results_markdown,
)
from latent_bridge_bench.evaluation.latency import (
    CudaSynchronizedTimer,
    assert_comparable_latency,
    build_latency_summary,
)
from latent_bridge_bench.evaluation.libero import (
    compute_causal_switch_summary,
    read_scene_probes,
    summarize_libero_rollouts,
)


def test_probe_never_emits_9_9_sentinel_when_unavailable() -> None:
    probe = read_scene_probes(None, np.array([0.1, 0.2, 0.3], dtype=np.float32))
    assert probe["probe_status"] == "unavailable"
    assert probe["dist_cabinet"] is None
    assert probe["dist_plate"] is None
    assert probe["dist_stove"] is None

    summary = compute_causal_switch_summary(
        init_probe=probe,
        probes_seq=[probe, probe],
        swapped_task_id=5,
        swapped_bddl_ok=None,
    )
    assert summary["probe_status"] == "unavailable"
    assert summary["probe_coverage"] == 0.0
    assert summary["min_dist_cabinet_m"] is None
    assert summary["min_dist_plate_m"] is None
    assert summary["min_dist_stove_m"] is None
    assert 9.9 not in summary.values()


def test_probe_partial_coverage_calculation() -> None:
    unavailable_probe = read_scene_probes(None, [0.0, 0.0, 0.0])
    valid_probe = {
        "probe_status": "ok",
        "eef_pos": [0.0, 0.0, 0.0],
        "dist_cabinet": 0.21,
        "dist_plate": 0.45,
        "dist_stove": 0.60,
        "plate_pos": [0.1, 0.2, 0.3],
        "task_joints": {"drawer_joint": 0.05},
    }
    summary = compute_causal_switch_summary(
        init_probe=valid_probe,
        probes_seq=[valid_probe, unavailable_probe],
        swapped_task_id=0,
        swapped_bddl_ok=False,
    )
    assert summary["probe_status"] == "ok"
    assert summary["probe_coverage"] == 0.5
    assert summary["min_dist_cabinet_m"] == 0.21
    assert summary["interacted_with_swapped_target"] is True


def test_causal_suite_runner_and_serialization(tmp_path: Path) -> None:
    conditions = [
        CausalConditionSpec(name="vla_alone_ambiguous", use_bridge=False, prompt_mode="ambiguous"),
        CausalConditionSpec(
            name="latent_bridge_correct",
            use_bridge=True,
            prompt_mode="oracle",
            alpha_mode="calibrated",
        ),
    ]
    runner = CausalSuiteRunner(conditions)

    def _exec(cond: CausalConditionSpec) -> list[dict[str, object]]:
        return [
            {
                "task_id": 0,
                "condition": cond.name,
                "seed": 0,
                "success": cond.use_bridge,
                "causal_probe": {"probe_coverage": 0.0, "interacted_with_swapped_target": None},
            }
        ]

    res = runner.run(_exec, summarize_fn=summarize_libero_rollouts)
    assert res["total_episodes"] == 2
    assert res["overall_probe_coverage"] == 0.0
    assert res["by_condition"]["latent_bridge_correct"]["success_rate"] == 1.0

    json_p = save_causal_results_json(res, tmp_path / "results.json")
    md_p = save_causal_results_markdown(res, tmp_path / "results.md")
    assert json.loads(json_p.read_text(encoding="utf-8"))["total_episodes"] == 2
    assert "latent_bridge_correct" in md_p.read_text(encoding="utf-8")


def test_latency_summary_schema_and_cross_arch_guard() -> None:
    with CudaSynchronizedTimer(use_cuda=False) as timer:
        _ = sum(range(100))
    assert timer.elapsed_ms >= 0.0

    s_5090 = build_latency_summary(
        gpu_arch="sm_120",
        dtype="bfloat16",
        mode="coresident_bf16",
        slow_prefill_ms_list=[40.0],
        bridge_proj_ms_list=[1.0],
        fast_chunk_ms_list=[15.0],
    )
    assert s_5090.end_to_end_hz is not None and s_5090.end_to_end_hz > 0.0

    s_v100 = build_latency_summary(
        gpu_arch="sm_70",
        dtype="float16",
        mode="cached_sender",
        fast_chunk_ms_list=[25.0],
    )
    with pytest.raises(ValueError, match="Cross-architecture latency comparison invalid"):
        assert_comparable_latency(s_5090, s_v100)
