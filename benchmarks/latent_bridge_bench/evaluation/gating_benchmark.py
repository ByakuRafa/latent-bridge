"""Fast-cycle dual_pass vs. fused_single_pass alpha-gate benchmark utility."""

from __future__ import annotations

import math
from dataclasses import asdict, dataclass
from typing import Any, Sequence

import numpy as np
import torch

from latent_bridge_bench.evaluation.latency import CudaSynchronizedTimer


@dataclass(frozen=True)
class GatingBenchmarkConfig:
    """Configuration for comparing dual_pass vs. fused_single_pass alpha gating."""

    alphas: tuple[float, ...] = (0.0, 0.35)
    warmup_iters: int = 3
    bench_iters: int = 10
    atol: float = 1e-4
    alpha0_atol: float = 0.0
    seed: int = 42

    def __post_init__(self) -> None:
        if len(self.alphas) == 0:
            raise ValueError("alphas cannot be empty.")
        if self.warmup_iters < 0 or self.bench_iters < 1:
            raise ValueError("warmup_iters must be >= 0 and bench_iters must be >= 1.")
        if self.atol < 0.0 or self.alpha0_atol < 0.0:
            raise ValueError("Tolerances must be non-negative.")


@dataclass(frozen=True)
class GatingAlphaResult:
    """Benchmark and numerical parity metrics for a single alpha value."""

    alpha: float
    max_abs_diff: float
    mean_abs_diff: float
    parity_passed: bool
    alpha0_exact_vs_vla_alone: bool | None
    dual_pass_mean_ms: float
    dual_pass_std_ms: float
    fused_single_pass_mean_ms: float
    fused_single_pass_std_ms: float
    speedup_ratio: float
    dual_pass_peak_vram_mb: float
    fused_single_pass_peak_vram_mb: float
    peak_vram_delta_mb: float


@dataclass(frozen=True)
class GatingBenchmarkReport:
    """Full report comparing dual_pass (default) vs. fused_single_pass (experimental)."""

    default_gating_mode: str
    atol: float
    alpha0_atol: float
    overall_passed: bool
    results_by_alpha: dict[str, dict[str, Any]]

    def to_dict(self) -> dict[str, Any]:
        """Serialize report to a JSON-safe dictionary."""
        return asdict(self)


def _measure_mode_latencies(
    wrapper: Any,
    *,
    cameras: Any,
    raw_state: torch.Tensor | np.ndarray,
    task_text: str | Sequence[str],
    z_latent: torch.Tensor | None,
    alpha: float,
    noise: torch.Tensor,
    gating_mode: str,
    warmup_iters: int,
    bench_iters: int,
) -> tuple[torch.Tensor, float, float, float]:
    use_cuda = wrapper.device.type == "cuda" and torch.cuda.is_available()
    for _ in range(warmup_iters):
        _ = wrapper.predict_action_chunk(
            cameras=cameras,
            raw_state=raw_state,
            task_text=task_text,
            z_latent=z_latent,
            alpha=alpha,
            noise=noise,
            gating_mode=gating_mode,
        )

    if use_cuda:
        torch.cuda.reset_peak_memory_stats(wrapper.device)

    timings_ms: list[float] = []
    last_out: torch.Tensor | None = None
    for _ in range(bench_iters):
        with CudaSynchronizedTimer(use_cuda=use_cuda) as timer:
            pred = wrapper.predict_action_chunk(
                cameras=cameras,
                raw_state=raw_state,
                task_text=task_text,
                z_latent=z_latent,
                alpha=alpha,
                noise=noise,
                gating_mode=gating_mode,
            )
        timings_ms.append(timer.elapsed_ms)
        last_out = pred["action_chunk_norm"].detach().float().cpu()

    peak_mb = (
        float(torch.cuda.max_memory_allocated(wrapper.device)) / (1024.0 * 1024.0)
        if use_cuda
        else 0.0
    )
    arr = np.asarray(timings_ms, dtype=np.float64)
    assert last_out is not None
    return last_out, float(arr.mean()), float(arr.std()), peak_mb


def run_gating_benchmark(
    wrapper: Any,
    *,
    cameras: Any,
    raw_state: torch.Tensor | np.ndarray,
    task_text: str | Sequence[str],
    z_latent: torch.Tensor,
    noise: torch.Tensor | None = None,
    config: GatingBenchmarkConfig | None = None,
) -> GatingBenchmarkReport:
    """Benchmark dual_pass vs. fused_single_pass under identical inputs and fixed noise."""
    cfg = config if config is not None else GatingBenchmarkConfig()
    if noise is None:
        gen = torch.Generator(device="cpu").manual_seed(cfg.seed)
        noise_fixed = torch.randn(
            (1, wrapper.chunk_size, wrapper.max_action_dim),
            generator=gen,
            dtype=torch.float32,
        ).to(wrapper.device)
    else:
        noise_fixed = noise.to(device=wrapper.device, dtype=torch.float32)

    vla_alone_chunk: torch.Tensor | None = None
    if any(math.isclose(float(a), 0.0, abs_tol=1e-12) for a in cfg.alphas):
        pred_alone = wrapper.predict_action_chunk(
            cameras=cameras,
            raw_state=raw_state,
            task_text=task_text,
            z_latent=None,
            alpha=0.0,
            noise=noise_fixed,
            gating_mode="dual_pass",
        )
        vla_alone_chunk = pred_alone["action_chunk_norm"].detach().float().cpu()

    results_by_alpha: dict[str, dict[str, Any]] = {}
    all_passed = True

    for alpha_val in cfg.alphas:
        a_f = float(alpha_val)
        dual_out, dual_mean, dual_std, dual_vram = _measure_mode_latencies(
            wrapper,
            cameras=cameras,
            raw_state=raw_state,
            task_text=task_text,
            z_latent=z_latent,
            alpha=a_f,
            noise=noise_fixed,
            gating_mode="dual_pass",
            warmup_iters=cfg.warmup_iters,
            bench_iters=cfg.bench_iters,
        )
        fused_out, fused_mean, fused_std, fused_vram = _measure_mode_latencies(
            wrapper,
            cameras=cameras,
            raw_state=raw_state,
            task_text=task_text,
            z_latent=z_latent,
            alpha=a_f,
            noise=noise_fixed,
            gating_mode="fused_single_pass",
            warmup_iters=cfg.warmup_iters,
            bench_iters=cfg.bench_iters,
        )

        diff = (dual_out - fused_out).abs()
        max_abs = float(diff.max().item())
        mean_abs = float(diff.mean().item())
        tol = cfg.alpha0_atol if math.isclose(a_f, 0.0, abs_tol=1e-12) else cfg.atol
        parity_ok = max_abs <= tol

        alpha0_ok: bool | None = None
        if vla_alone_chunk is not None and math.isclose(a_f, 0.0, abs_tol=1e-12):
            dual_vs_alone = float((dual_out - vla_alone_chunk).abs().max().item())
            fused_vs_alone = float((fused_out - vla_alone_chunk).abs().max().item())
            alpha0_ok = (dual_vs_alone <= cfg.alpha0_atol) and (fused_vs_alone <= cfg.alpha0_atol)
            parity_ok = parity_ok and alpha0_ok

        if not parity_ok:
            all_passed = False

        res = GatingAlphaResult(
            alpha=a_f,
            max_abs_diff=max_abs,
            mean_abs_diff=mean_abs,
            parity_passed=parity_ok,
            alpha0_exact_vs_vla_alone=alpha0_ok,
            dual_pass_mean_ms=round(dual_mean, 4),
            dual_pass_std_ms=round(dual_std, 4),
            fused_single_pass_mean_ms=round(fused_mean, 4),
            fused_single_pass_std_ms=round(fused_std, 4),
            speedup_ratio=round(dual_mean / max(fused_mean, 1e-9), 4),
            dual_pass_peak_vram_mb=round(dual_vram, 4),
            fused_single_pass_peak_vram_mb=round(fused_vram, 4),
            peak_vram_delta_mb=round(fused_vram - dual_vram, 4),
        )
        results_by_alpha[f"{a_f:.4f}"] = asdict(res)

    return GatingBenchmarkReport(
        default_gating_mode=str(wrapper.config.gating_mode),
        atol=cfg.atol,
        alpha0_atol=cfg.alpha0_atol,
        overall_passed=all_passed,
        results_by_alpha=results_by_alpha,
    )
