"""Smoke tests verifying that CPU-only examples run fast and exit 0."""

from __future__ import annotations

import os
import subprocess
import sys
import time
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]


def _run_example(
    script_rel: str, *extra_args: str
) -> tuple[subprocess.CompletedProcess[str], float]:
    env = dict(os.environ)
    env["PYTHONPATH"] = f"{REPO_ROOT / 'engine'}:{REPO_ROOT / 'benchmarks'}"
    t0 = time.perf_counter()
    proc = subprocess.run(
        [sys.executable, str(REPO_ROOT / script_rel), *extra_args],
        cwd=str(REPO_ROOT),
        env=env,
        capture_output=True,
        text=True,
        check=False,
    )
    elapsed = time.perf_counter() - t0
    return proc, elapsed


def test_01_bridge_quickstart_runs_on_cpu_fast() -> None:
    proc, elapsed = _run_example("examples/01_bridge_quickstart.py")
    assert proc.returncode == 0, proc.stderr or proc.stdout
    assert "0.000e+00" in proc.stdout
    assert "7.50 KiB" in proc.stdout
    assert elapsed < 10.0, f"Quickstart took too long on CPU: {elapsed:.2f}s"


def test_02_explore_metrics_runs_on_cpu_fast() -> None:
    proc, elapsed = _run_example("examples/02_explore_metrics.py", "--section", "all")
    assert proc.returncode == 0, proc.stderr or proc.stdout
    assert "LatentBridge 4B MLP-Pool K=4 L18" in proc.stdout
    assert "14,836" in proc.stdout
    assert elapsed < 5.0, f"Metrics explorer took too long on CPU: {elapsed:.2f}s"
