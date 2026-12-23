"""Offline CPU unit tests for isolated SO-100 v3b pipeline and CLI."""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

import pytest
import torch

from latent_bridge_bench.pipelines.so100_offline import (
    compute_so100_causal_report,
    compute_step_metrics,
    load_so100_experiment_yaml,
    run_eval_so100,
    safe_recovery_pct,
)

REPO_ROOT = Path(__file__).resolve().parents[2]


def test_so100_offline_has_zero_libero_imports() -> None:
    so100_src = (
        REPO_ROOT / "benchmarks" / "latent_bridge_bench" / "pipelines" / "so100_offline.py"
    ).read_text(encoding="utf-8")
    assert "libero_closed_loop" not in so100_src
    assert "libero_dataset" not in so100_src

    proc = subprocess.run(
        [
            sys.executable,
            "-c",
            (
                "import sys, latent_bridge_bench.pipelines.so100_offline; "
                "assert 'latent_bridge_bench.pipelines.libero_closed_loop' not in sys.modules"
            ),
        ],
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, proc.stderr


def test_so100_yaml_and_v3b_metrics_computation(tmp_path: Path) -> None:
    so100_yaml = (
        REPO_ROOT
        / "benchmarks"
        / "configs"
        / "experiments"
        / "05_ablations"
        / "so100_offline_eval.yaml"
    )
    exp = load_so100_experiment_yaml(so100_yaml)
    assert exp["experiment_name"] == "so100_offline_eval"
    assert "lerobot/svla_so100_pickplace" in exp["eval_datasets"]
    assert "lerobot/svla_so100_stacking" in exp["eval_datasets"]

    assert safe_recovery_pct(0.5, 1.0, 0.0) == pytest.approx(50.0)
    assert safe_recovery_pct(0.5, 0.5, 0.5) == 0.0

    def _mk_run(ds_id: str, pred_val: float, gt_val: float = 0.0) -> dict[str, object]:
        p = torch.full((6,), pred_val, dtype=torch.float32)
        g = torch.full((6,), gt_val, dtype=torch.float32)
        return {
            "dataset_id": ds_id,
            "step_logs": [compute_step_metrics(p, g, p * 10.0, g * 10.0, fast_latency_ms=4.0)],
        }

    def _synth(conditions, exp_cfg):
        del conditions, exp_cfg
        return {
            "vla_alone_ambiguous": [
                _mk_run("lerobot/svla_so100_pickplace", 1.0),
                _mk_run("lerobot/svla_so100_stacking", 1.0),
            ],
            "vla_oracle_text": [
                _mk_run("lerobot/svla_so100_pickplace", 0.0),
                _mk_run("lerobot/svla_so100_stacking", 0.0),
            ],
            "latent_bridge_correct": [
                _mk_run("lerobot/svla_so100_pickplace", 0.2),
                _mk_run("lerobot/svla_so100_stacking", 0.2),
            ],
            "latent_bridge_swapped": [
                _mk_run("lerobot/svla_so100_pickplace", 0.8),
                _mk_run("lerobot/svla_so100_stacking", 0.8),
            ],
        }

    res = run_eval_so100(
        experiment_path=so100_yaml,
        hardware_profile="dev_local",
        overrides=[f"outputs_root={tmp_path}"],
        synthetic_eval_fn=_synth,
    )
    assert res["stage"] == "eval_so100"
    assert res["by_condition"]["latent_bridge_correct"]["pickplace_mse_norm"] == pytest.approx(
        0.04, abs=1e-6
    )
    assert res["by_condition"]["latent_bridge_correct"]["stacking_deg_l1"] == pytest.approx(
        2.0, abs=1e-6
    )
    assert res["by_condition"]["latent_bridge_correct"]["recovery_mse_pct"] == pytest.approx(
        96.0, abs=1e-2
    )
    assert res["causal_margins"]["sem_l2"] > 0.0
    assert res["causal_margins"]["shock_l2"] > 0.0
    assert res["causal_margins"]["sem_shock"] > 0.0

    # Also verify direct report helper
    direct = compute_so100_causal_report(_synth(None, None))
    assert "causal_margins" in direct


def test_eval_so100_cli_dry_run() -> None:
    proc = subprocess.run(
        [
            sys.executable,
            "-m",
            "latent_bridge_bench.cli.eval_so100",
            "--experiment",
            "benchmarks/configs/experiments/05_ablations/so100_offline_eval.yaml",
            "--hardware",
            "benchmarks/configs/hardware/dev_local.yaml",
            "--dry-run",
        ],
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, proc.stderr
    payload = json.loads(proc.stdout)
    assert payload["stage"] == "eval_so100"
    assert payload["dry_run"] is True
    assert payload["experiment_name"] == "so100_offline_eval"
