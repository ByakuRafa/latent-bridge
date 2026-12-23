"""CLI entry point for dual_pass vs. fused_single_pass alpha-gate benchmarking."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any, Sequence

import numpy as np
import torch

from latent_bridge.agents.smolvla_wrapper import (
    ProtectedSmolVLALatentWrapper,
    SmolVLAWrapperConfig,
)
from latent_bridge.core.config import load_config
from latent_bridge.core.contracts import parse_torch_dtype
from latent_bridge.runtime.device import detect_device_capabilities
from latent_bridge_bench.evaluation.gating_benchmark import (
    GatingBenchmarkConfig,
    run_gating_benchmark,
)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="latent-bridge-benchmark-gating",
        description="Benchmark dual_pass (default) vs. fused_single_pass alpha gating.",
    )
    parser.add_argument("--hardware", default="dev_local", help="Hardware profile name or path.")
    parser.add_argument("--paths", default=None, help="Optional path to paths.yaml.")
    parser.add_argument(
        "--alphas",
        nargs="+",
        type=float,
        default=[0.0, 0.35],
        help="Alpha values to benchmark (default: 0.0 0.35).",
    )
    parser.add_argument("--warmup", type=int, default=3, help="Warmup iterations per mode.")
    parser.add_argument("--iters", type=int, default=10, help="Timed iterations per mode.")
    parser.add_argument(
        "--atol", type=float, default=1e-4, help="Max abs diff tolerance for alpha > 0."
    )
    parser.add_argument(
        "--alpha0-atol", type=float, default=0.0, help="Max abs diff tolerance for alpha = 0."
    )
    parser.add_argument("--seed", type=int, default=42, help="Random seed for noise/inputs.")
    parser.add_argument("--output", default=None, help="Optional JSON output file path.")
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Validate configuration without loading SmolVLA weights.",
    )
    parser.add_argument("--offline", action="store_true", help="Enforce local_files_only=True.")
    return parser


def run_benchmark_cli(args: argparse.Namespace) -> dict[str, Any]:
    cfg = load_config(
        profile=args.hardware,
        paths_file=args.paths,
        overrides=[f"offline_mode={str(args.offline).lower()}"] if args.offline else (),
    )
    bench_cfg = GatingBenchmarkConfig(
        alphas=tuple(float(a) for a in args.alphas),
        warmup_iters=int(args.warmup),
        bench_iters=int(args.iters),
        atol=float(args.atol),
        alpha0_atol=float(args.alpha0_atol),
        seed=int(args.seed),
    )
    if args.dry_run:
        caps = detect_device_capabilities()
        return {
            "stage": "benchmark_gating",
            "dry_run": True,
            "hardware_profile": cfg.hardware.name,
            "gpu_arch": caps.compute_capability,
            "receiver_model_id": cfg.hardware.receiver_model_id,
            "default_gating_mode": "dual_pass",
            "candidate_gating_mode": "fused_single_pass",
            "alphas": list(bench_cfg.alphas),
            "warmup_iters": bench_cfg.warmup_iters,
            "bench_iters": bench_cfg.bench_iters,
            "atol": bench_cfg.atol,
            "alpha0_atol": bench_cfg.alpha0_atol,
            "offline": bool(args.offline or cfg.paths.local_files_only),
        }

    from lerobot.policies.smolvla.modeling_smolvla import SmolVLAPolicy

    local_only = bool(args.offline or cfg.paths.local_files_only)
    policy = SmolVLAPolicy.from_pretrained(
        cfg.hardware.receiver_model_id, local_files_only=local_only
    )
    dev = torch.device(cfg.hardware.receiver_device)
    policy.to(device=dev, dtype=parse_torch_dtype(cfg.hardware.receiver_dtype)).eval()
    policy.requires_grad_(False)

    wrapper = ProtectedSmolVLALatentWrapper(
        policy,
        SmolVLAWrapperConfig(
            receiver_dtype=cfg.hardware.receiver_dtype,
            gating_mode="dual_pass",
        ),
    )

    gen = torch.Generator(device="cpu").manual_seed(bench_cfg.seed)
    cameras = {
        k: np.zeros((256, 256, 3), dtype=np.uint8) for k in wrapper.camera_keys
    }
    raw_state = torch.zeros((wrapper.state_dim,), dtype=torch.float32)
    z_latent = torch.randn((1, 32, wrapper.d_vlm), generator=gen, dtype=torch.float32) * 0.1

    report = run_gating_benchmark(
        wrapper,
        cameras=cameras,
        raw_state=raw_state,
        task_text="open the middle drawer of the cabinet",
        z_latent=z_latent,
        config=bench_cfg,
    )
    payload = report.to_dict()
    if args.output:
        out_path = Path(args.output)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    return payload


def main(argv: Sequence[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    payload = run_benchmark_cli(args)
    print(json.dumps(payload, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    sys.exit(main())
