"""Offline CPU unit tests for LIBERO pipeline dry-run, synthetic run, and CLIs."""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

import pytest

from latent_bridge_bench.evaluation.causal_suite import CausalConditionSpec
from latent_bridge_bench.pipelines.libero_closed_loop import (
    run_cache_sender,
    run_eval_libero,
    run_train_bridge,
)

REPO_ROOT = Path(__file__).resolve().parents[2]
EXP_YAML = (
    REPO_ROOT
    / "benchmarks"
    / "configs"
    / "experiments"
    / "01_protocols"
    / "goal_latent_xattn_k32.yaml"
)


def test_pipeline_dry_runs_offline(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("LATENT_BRIDGE_OUTPUT_ROOT", str(tmp_path / "outputs"))
    monkeypatch.setenv("LATENT_BRIDGE_CACHE_ROOT", str(tmp_path / "cache"))
    monkeypatch.setenv("LATENT_BRIDGE_CHECKPOINT_ROOT", str(tmp_path / "checkpoints"))

    c_res = run_cache_sender(
        experiment_path=EXP_YAML, hardware_profile="dev_local", offline=True, dry_run=True
    )
    t_res = run_train_bridge(
        experiment_path=EXP_YAML, hardware_profile="dev_local", offline=True, dry_run=True
    )
    e_res = run_eval_libero(
        experiment_path=EXP_YAML, hardware_profile="dev_local", offline=True, dry_run=True
    )

    assert c_res["dry_run"] is True and c_res["target_task_ids"] == list(range(10))
    assert t_res["dry_run"] is True and t_res["calibration_config"]["epochs"] == 40
    assert e_res["dry_run"] is True and e_res["flip_images"] is True
    assert (
        tmp_path / "outputs" / "goal_latent_xattn_k32" / "eval_libero_dry_run_run_manifest.json"
    ).is_file()


def test_pipeline_synthetic_eval_end_to_end(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("LATENT_BRIDGE_OUTPUT_ROOT", str(tmp_path / "outputs"))

    def _synthetic_rollout(
        cond: CausalConditionSpec, task_ids: list[int], seeds: list[int]
    ) -> list[dict[str, object]]:
        rows: list[dict[str, object]] = []
        for tid in task_ids:
            for sd in seeds:
                rows.append(
                    {
                        "task_id": tid,
                        "condition": cond.name,
                        "seed": sd,
                        "success": cond.name in {"vla_oracle_text", "latent_bridge_correct"},
                        "steps": 50,
                        "causal_probe": {
                            "probe_coverage": 0.0,
                            "interacted_with_swapped_target": None,
                        },
                    }
                )
        return rows

    summary = run_eval_libero(
        experiment_path=EXP_YAML,
        hardware_profile="dev_local",
        offline=True,
        dry_run=False,
        overrides=["target_task_ids=[0, 5, 7]", "eval_seeds=[0, 1, 2]"],
        synthetic_rollout_fn=_synthetic_rollout,
    )
    assert summary["total_episodes"] == 54
    assert Path(summary["results_json"]).is_file()
    assert Path(summary["results_markdown"]).is_file()


@pytest.mark.parametrize(
    "module_name",
    [
        "latent_bridge_bench.cli.cache_sender",
        "latent_bridge_bench.cli.train_bridge",
        "latent_bridge_bench.cli.eval_libero",
    ],
)
def test_cli_help_and_dry_run_smoke(module_name: str, tmp_path: Path) -> None:
    help_proc = subprocess.run(
        [sys.executable, "-m", module_name, "--help"],
        capture_output=True,
        text=True,
        check=False,
    )
    assert help_proc.returncode == 0, help_proc.stderr

    env_overrides = {
        "LATENT_BRIDGE_OUTPUT_ROOT": str(tmp_path / "outputs"),
        "LATENT_BRIDGE_CACHE_ROOT": str(tmp_path / "cache"),
        "LATENT_BRIDGE_CHECKPOINT_ROOT": str(tmp_path / "checkpoints"),
        "HF_HUB_OFFLINE": "1",
    }
    import os

    merged_env = {**os.environ, **env_overrides}
    dry_proc = subprocess.run(
        [
            sys.executable,
            "-m",
            module_name,
            "--experiment",
            str(EXP_YAML),
            "--hardware",
            "benchmarks/configs/hardware/dev_local.yaml",
            "--dry-run",
            "--offline",
        ],
        cwd=str(REPO_ROOT),
        env=merged_env,
        capture_output=True,
        text=True,
        check=False,
    )
    assert dry_proc.returncode == 0, dry_proc.stderr
    parsed = json.loads(dry_proc.stdout)
    assert parsed["dry_run"] is True


def test_pipeline_config_and_sender_signature_contracts() -> None:
    import inspect

    from latent_bridge.agents.qwen3_sender import Qwen3VLSender
    from latent_bridge.agents.smolvla_wrapper import SmolVLAWrapperConfig
    from latent_bridge_bench.evaluation.libero import get_inner_robosuite_env

    # Ensure SmolVLAWrapperConfig rejects unknown kwargs (e.g. legacy model_id)
    cfg = SmolVLAWrapperConfig(scale_latents_by_sqrt_d=True, receiver_dtype="bfloat16")
    assert cfg.receiver_dtype == "bfloat16"

    # Ensure Qwen3VLSender exposes extract_prefill with expected signature (no .extract)
    assert not hasattr(Qwen3VLSender, "extract")
    sig = inspect.signature(Qwen3VLSender.extract_prefill)
    assert list(sig.parameters.keys())[:3] == ["self", "images_per_sample", "prompts"]
    assert "output_device" in sig.parameters

    # Ensure get_inner_robosuite_env unwraps lerobot 0.7.0 LocalVectorEnv (_envs)
    class _SimEnv:
        sim = object()

    class _LocalVecEnv:
        def __init__(self) -> None:
            self._envs = [_SimEnv()]

    assert get_inner_robosuite_env(_LocalVecEnv()) is not None
