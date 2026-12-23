"""CLI entry point for frozen-VLA LatentBridge flow-matching calibration."""

from __future__ import annotations

import argparse
import json
import sys
from typing import Sequence

from latent_bridge_bench.pipelines.libero_closed_loop import run_train_bridge


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="latent-bridge-train-bridge",
        description="Calibrate LatentBridge against frozen SmolVLA using sharded sender cache.",
    )
    parser.add_argument(
        "--experiment",
        default="benchmarks/configs/experiments/01_protocols/goal_latent_xattn_k32.yaml",
        help="Path to experiment YAML configuration.",
    )
    parser.add_argument(
        "--hardware",
        default="dev_local",
        help="Hardware profile name or path to hardware YAML.",
    )
    parser.add_argument(
        "--paths",
        default=None,
        help="Optional path to paths.yaml override.",
    )
    parser.add_argument(
        "--cache-dir",
        default=None,
        help="Optional override directory for sharded sender cache.",
    )
    parser.add_argument(
        "--checkpoint",
        default=None,
        help="Optional output checkpoint path.",
    )
    parser.add_argument(
        "--override",
        action="append",
        default=[],
        help="Override experiment config key=value (repeatable).",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Validate configuration and manifests without loading heavy models.",
    )
    parser.add_argument(
        "--offline",
        action="store_true",
        help="Enforce offline mode (local_files_only=True).",
    )
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    summary = run_train_bridge(
        experiment_path=args.experiment,
        hardware_profile=args.hardware,
        paths_file=args.paths,
        overrides=args.override,
        offline=args.offline,
        dry_run=args.dry_run,
        cache_dir=args.cache_dir,
        checkpoint_path=args.checkpoint,
    )
    print(json.dumps(summary, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    sys.exit(main())
