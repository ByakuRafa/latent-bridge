"""CUDA-synchronized wall-clock latency profiler with hardware metadata."""

from __future__ import annotations

import time
from dataclasses import asdict, dataclass
from pathlib import Path
from types import TracebackType
from typing import Any, Sequence

import numpy as np
import torch


class CudaSynchronizedTimer:
    """Context manager measuring CUDA-synchronized wall-clock duration in milliseconds."""

    def __init__(self, *, use_cuda: bool | None = None) -> None:
        self.use_cuda = torch.cuda.is_available() if use_cuda is None else bool(use_cuda)
        self._start_s: float = 0.0
        self.elapsed_ms: float = 0.0

    def __enter__(self) -> CudaSynchronizedTimer:
        if self.use_cuda and torch.cuda.is_available():
            torch.cuda.synchronize()
        self._start_s = time.perf_counter()
        return self

    def __exit__(
        self,
        exc_type: type[BaseException] | None,
        exc_val: BaseException | None,
        exc_tb: TracebackType | None,
    ) -> None:
        if self.use_cuda and torch.cuda.is_available():
            torch.cuda.synchronize()
        self.elapsed_ms = (time.perf_counter() - self._start_s) * 1000.0


@dataclass(frozen=True)
class LatencySummary:
    """Structured latency breakdown with explicit hardware/precision boundaries."""

    gpu_arch: str
    dtype: str
    mode: str
    slow_prefill_ms: float | None = None
    bridge_proj_ms: float | None = None
    fast_chunk_ms: float | None = None
    text_comm_ms: float | None = None
    speedup_slow_cycle: float | None = None
    end_to_end_hz: float | None = None
    n_action_steps: int = 10
    slow_refresh_steps: int = 50
    num_samples: int = 0
    slow_prefill_stats: dict[str, float | int] | None = None
    bridge_proj_stats: dict[str, float | int] | None = None
    fast_chunk_stats: dict[str, float | int] | None = None
    text_comm_stats: dict[str, float | int] | None = None
    peak_host_ram_mb: float | None = None
    peak_gpu_vram_mb: float | None = None

    def to_dict(self) -> dict[str, Any]:
        """Serialize latency summary to a JSON-safe dictionary."""
        return asdict(self)


def _mean_or_none(values: list[float]) -> float | None:
    if not values:
        return None
    return round(float(sum(values) / len(values)), 3)


def compute_latency_stats(values: Sequence[float]) -> dict[str, float | int] | None:
    """Compute mean, median, std, p95, p99 (in ms) and sample count."""
    if not values:
        return None
    arr = np.asarray(values, dtype=np.float64)
    return {
        "mean": round(float(np.mean(arr)), 3),
        "median": round(float(np.percentile(arr, 50)), 3),
        "std": round(float(np.std(arr)), 3),
        "p95": round(float(np.percentile(arr, 95)), 3),
        "p99": round(float(np.percentile(arr, 99)), 3),
        "count": int(arr.size),
    }


def read_peak_memory_stats() -> dict[str, float | None]:
    """Read peak host RAM (Linux VmHWM) and peak GPU reserved VRAM in MiB."""
    peak_ram_mb: float | None = None
    status_path = Path("/proc/self/status")
    if status_path.is_file():
        try:
            for line in status_path.read_text(encoding="utf-8").splitlines():
                if line.startswith("VmHWM:"):
                    parts = line.split()
                    if len(parts) >= 2:
                        peak_ram_mb = round(float(parts[1]) / 1024.0, 2)
                    break
        except OSError:
            peak_ram_mb = None

    peak_vram_mb: float | None = None
    if torch.cuda.is_available():
        try:
            peak_vram_mb = round(float(torch.cuda.max_memory_reserved()) / (1024.0 * 1024.0), 2)
        except Exception:
            peak_vram_mb = None

    return {
        "peak_host_ram_mb": peak_ram_mb,
        "peak_gpu_vram_mb": peak_vram_mb,
    }


def build_latency_summary(
    *,
    gpu_arch: str,
    dtype: str,
    mode: str,
    slow_prefill_ms_list: list[float] | None = None,
    bridge_proj_ms_list: list[float] | None = None,
    fast_chunk_ms_list: list[float] | None = None,
    text_comm_ms_list: list[float] | None = None,
    n_action_steps: int = 10,
    slow_refresh_steps: int = 50,
    include_memory_stats: bool = True,
) -> LatencySummary:
    """Aggregate synchronized timings and compute effective end-to-end control Hz."""
    slow_list = slow_prefill_ms_list or []
    bridge_list = bridge_proj_ms_list or []
    fast_list = fast_chunk_ms_list or []
    text_list = text_comm_ms_list or []

    slow_mean = _mean_or_none(slow_list)
    bridge_mean = _mean_or_none(bridge_list)
    fast_mean = _mean_or_none(fast_list)
    text_mean = _mean_or_none(text_list)

    speedup_slow_cycle: float | None = None
    if text_mean is not None and slow_mean is not None:
        latent_cycle_ms = slow_mean + (bridge_mean or 0.0)
        if latent_cycle_ms > 0.0:
            speedup_slow_cycle = round(float(text_mean / latent_cycle_ms), 2)

    e2e_hz: float | None = None
    if fast_mean is not None and fast_mean > 0.0:
        # Amortized per-step cost: fast/n_action_steps + (slow + bridge)/slow_refresh_steps
        per_step_ms = fast_mean / float(max(1, n_action_steps))
        slow_total = (slow_mean or 0.0) + (bridge_mean or 0.0)
        if slow_total > 0.0 and slow_refresh_steps > 0:
            per_step_ms += slow_total / float(slow_refresh_steps)
        if per_step_ms > 0.0:
            e2e_hz = round(1000.0 / per_step_ms, 2)

    n_samples = max(
        len(slow_list),
        len(bridge_list),
        len(fast_list),
        len(text_list),
    )
    mem_stats = (
        read_peak_memory_stats()
        if include_memory_stats
        else {"peak_host_ram_mb": None, "peak_gpu_vram_mb": None}
    )
    return LatencySummary(
        gpu_arch=gpu_arch,
        dtype=dtype,
        mode=mode,
        slow_prefill_ms=slow_mean,
        bridge_proj_ms=bridge_mean,
        fast_chunk_ms=fast_mean,
        text_comm_ms=text_mean,
        speedup_slow_cycle=speedup_slow_cycle,
        end_to_end_hz=e2e_hz,
        n_action_steps=n_action_steps,
        slow_refresh_steps=slow_refresh_steps,
        num_samples=n_samples,
        slow_prefill_stats=compute_latency_stats(slow_list),
        bridge_proj_stats=compute_latency_stats(bridge_list),
        fast_chunk_stats=compute_latency_stats(fast_list),
        text_comm_stats=compute_latency_stats(text_list),
        peak_host_ram_mb=mem_stats["peak_host_ram_mb"],
        peak_gpu_vram_mb=mem_stats["peak_gpu_vram_mb"],
    )


def assert_comparable_latency(baseline: LatencySummary, candidate: LatencySummary) -> None:
    """Prevent misleading cross-architecture or cross-precision latency comparisons."""
    if baseline.gpu_arch != candidate.gpu_arch:
        raise ValueError(
            f"Cross-architecture latency comparison invalid: "
            f"{baseline.gpu_arch!r} vs {candidate.gpu_arch!r}"
        )
    if baseline.dtype != candidate.dtype:
        raise ValueError(
            f"Cross-precision latency comparison invalid: {baseline.dtype!r} vs {candidate.dtype!r}"
        )
