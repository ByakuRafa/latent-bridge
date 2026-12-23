"""CLI entry point for isolated SO-100 offline evaluation (v3b parity)."""

from __future__ import annotations

import argparse
import json
import sys
from typing import Sequence

from latent_bridge_bench.pipelines.so100_offline import run_eval_so100


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="latent-bridge-eval-so100",
        description="Run isolated SO-100 offline causal evaluation (v3b parity).",
    )
    parser.add_argument(
        "--experiment",
        default="benchmarks/configs/experiments/05_ablations/so100_offline_eval.yaml",
        help="Path to SO-100 experiment YAML configuration.",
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
        "--checkpoint",
        default=None,
        help="Path to LatentBridge checkpoint.",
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
        help="Validate configuration and manifests without loading datasets or models.",
    )
    parser.add_argument(
        "--offline",
        action="store_true",
        help="Enforce offline mode (local_files_only=True).",
    )
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    summary = run_eval_so100(
        experiment_path=args.experiment,
        hardware_profile=args.hardware,
        paths_file=args.paths,
        checkpoint_path=args.checkpoint,
        overrides=args.override,
        offline=args.offline,
        dry_run=args.dry_run,
    )
    print(json.dumps(summary, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    sys.exit(main())
