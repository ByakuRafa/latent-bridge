"""Protocol-configured causal evaluation, synchronized latency profiling, and LIBERO metrics."""

from __future__ import annotations

from latent_bridge_bench.evaluation.causal_suite import (
    CausalConditionSpec,
    CausalSuiteRunner,
    format_causal_results_markdown,
    save_causal_results_json,
    save_causal_results_markdown,
)
from latent_bridge_bench.evaluation.latency import (
    CudaSynchronizedTimer,
    LatencySummary,
    assert_comparable_latency,
    build_latency_summary,
)
from latent_bridge_bench.evaluation.libero import (
    check_swapped_bddl_goal,
    compute_causal_switch_summary,
    extract_env_success,
    get_inner_robosuite_env,
    read_scene_probes,
    save_rollout_mp4,
    save_summary_figure,
    summarize_libero_rollouts,
)

__all__ = [
    "CausalConditionSpec",
    "CausalSuiteRunner",
    "CudaSynchronizedTimer",
    "LatencySummary",
    "assert_comparable_latency",
    "build_latency_summary",
    "check_swapped_bddl_goal",
    "compute_causal_switch_summary",
    "extract_env_success",
    "format_causal_results_markdown",
    "get_inner_robosuite_env",
    "read_scene_probes",
    "save_causal_results_json",
    "save_causal_results_markdown",
    "save_rollout_mp4",
    "save_summary_figure",
    "summarize_libero_rollouts",
]
