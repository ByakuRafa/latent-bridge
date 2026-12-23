"""Offline CPU unit tests for dual_pass vs. fused_single_pass gating benchmark."""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import numpy as np
import pytest
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
from test_smolvla_wrapper import _build_tiny_wrapper

from latent_bridge.agents.smolvla_wrapper import (
    ProtectedSmolVLALatentWrapper,
    SmolVLAWrapperConfig,
)
from latent_bridge_bench.evaluation.gating_benchmark import (
    GatingBenchmarkConfig,
    run_gating_benchmark,
)


def _make_mock_wrapper() -> ProtectedSmolVLALatentWrapper:
    return _build_tiny_wrapper()


def test_default_gating_mode_is_strictly_dual_pass() -> None:
    cfg = SmolVLAWrapperConfig(expected_d_vlm=32)
    assert cfg.gating_mode == "dual_pass"
    wrapper = _make_mock_wrapper()
    assert wrapper.config.gating_mode == "dual_pass"


def test_gating_benchmark_report_and_alpha0_equivalence() -> None:
    wrapper = _make_mock_wrapper()
    cameras = {
        "observation.images.camera1": np.zeros((16, 16, 3), dtype=np.uint8),
        "observation.images.camera2": np.zeros((16, 16, 3), dtype=np.uint8),
    }
    raw_state = torch.zeros((8,), dtype=torch.float32)
    z_latent = torch.randn((1, 4, 32), dtype=torch.float32) * 0.25

    report = run_gating_benchmark(
        wrapper,
        cameras=cameras,
        raw_state=raw_state,
        task_text="open drawer",
        z_latent=z_latent,
        config=GatingBenchmarkConfig(
            alphas=(0.0, 0.35),
            warmup_iters=1,
            bench_iters=2,
            atol=1.0,
            alpha0_atol=0.0,
        ),
    )
    assert report.default_gating_mode == "dual_pass"
    assert report.overall_passed is True

    r0 = report.results_by_alpha["0.0000"]
    assert r0["max_abs_diff"] == 0.0
    assert r0["mean_abs_diff"] == 0.0
    assert r0["alpha0_exact_vs_vla_alone"] is True
    assert r0["parity_passed"] is True

    r35 = report.results_by_alpha["0.3500"]
    for key in (
        "max_abs_diff",
        "mean_abs_diff",
        "parity_passed",
        "dual_pass_mean_ms",
        "dual_pass_std_ms",
        "fused_single_pass_mean_ms",
        "fused_single_pass_std_ms",
        "speedup_ratio",
        "peak_vram_delta_mb",
    ):
        assert key in r35


def test_gating_benchmark_fails_cleanly_when_fused_path_drifts() -> None:
    class _DriftingWrapper:
        device = torch.device("cpu")
        chunk_size = 4
        max_action_dim = 7
        config = SimpleNamespace(gating_mode="dual_pass")

        def predict_action_chunk(
            self,
            *,
            gating_mode: str = "dual_pass",
            z_latent: torch.Tensor | None = None,
            alpha: float = 0.0,
            **_: Any,
        ) -> dict[str, torch.Tensor]:
            base = torch.ones((1, 4, 7), dtype=torch.float32)
            if gating_mode == "fused_single_pass" and z_latent is not None and alpha > 0.0:
                base = base + 0.25
            return {"action_chunk_norm": base}

    report = run_gating_benchmark(
        _DriftingWrapper(),
        cameras={},
        raw_state=torch.zeros((8,), dtype=torch.float32),
        task_text="open drawer",
        z_latent=torch.ones((1, 4, 32), dtype=torch.float32),
        config=GatingBenchmarkConfig(
            alphas=(0.0, 0.35),
            warmup_iters=0,
            bench_iters=1,
            atol=1e-4,
            alpha0_atol=0.0,
        ),
    )
    assert report.overall_passed is False
    assert report.results_by_alpha["0.0000"]["parity_passed"] is True
    assert report.results_by_alpha["0.3500"]["parity_passed"] is False
    assert report.results_by_alpha["0.3500"]["max_abs_diff"] == pytest.approx(0.25, abs=1e-6)


def test_benchmark_gating_cli_dry_run_smoke() -> None:
    proc = subprocess.run(
        [
            sys.executable,
            "-m",
            "latent_bridge_bench.cli.benchmark_gating",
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
    assert payload["stage"] == "benchmark_gating"
    assert payload["dry_run"] is True
    assert payload["default_gating_mode"] == "dual_pass"
