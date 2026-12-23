#!/usr/bin/env python3
"""Pre-download Hugging Face models and datasets on a login node for offline Slurm runs."""

from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path
from typing import Sequence

from latent_bridge.core.config import load_config

DEFAULT_MODELS: tuple[str, ...] = (
    "Qwen/Qwen3-VL-8B-Instruct",
    "lerobot/smolvla_base",
)
DEFAULT_DATASETS: tuple[str, ...] = ()


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=(
            "Pre-download configured Hugging Face model weights and datasets into the "
            "configured cache root for air-gapped compute runs (HF_HUB_OFFLINE=1)."
        )
    )
    parser.add_argument(
        "--profile",
        default="v100_cluster",
        help="Hardware profile name (default: v100_cluster).",
    )
    parser.add_argument(
        "--models",
        nargs="*",
        default=None,
        help="Explicit Hugging Face model repo IDs to stage.",
    )
    parser.add_argument(
        "--datasets",
        nargs="*",
        default=None,
        help="Explicit Hugging Face dataset repo IDs to stage.",
    )
    parser.add_argument(
        "--revision",
        default=None,
        help="Optional git revision/commit hash to pin during download.",
    )
    parser.add_argument(
        "--cache-dir",
        type=Path,
        default=None,
        help="Override target HF hub cache directory.",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Print what would be downloaded and where without contacting Hugging Face.",
    )
    return parser


def resolve_stage_targets(
    profile_name: str,
    models: Sequence[str] | None,
    datasets: Sequence[str] | None,
    cache_dir: Path | None,
) -> tuple[Path, list[str], list[str]]:
    cfg = load_config(profile=profile_name)
    target_cache = (
        cache_dir.expanduser().resolve()
        if cache_dir is not None
        else (cfg.paths.hf_cache_root or (cfg.paths.cache_root / "hf_hub"))
    )

    resolved_models: list[str]
    if models is not None:
        resolved_models = list(models)
    else:
        resolved_models = [
            m
            for m in (
                cfg.hardware.sender_model_id,
                cfg.hardware.receiver_model_id,
            )
            if m
        ]
        if not resolved_models:
            resolved_models = list(DEFAULT_MODELS)

    resolved_datasets = list(datasets) if datasets is not None else list(DEFAULT_DATASETS)
    return target_cache, resolved_models, resolved_datasets


def main(argv: Sequence[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)

    target_cache, models, datasets = resolve_stage_targets(
        profile_name=args.profile,
        models=args.models,
        datasets=args.datasets,
        cache_dir=args.cache_dir,
    )

    if args.dry_run:
        print(f"[stage_hf_offline] Dry run. Target cache: {target_cache}")
        print(f"[stage_hf_offline] Models ({len(models)}): {models}")
        print(f"[stage_hf_offline] Datasets ({len(datasets)}): {datasets}")
        return 0

    if os.environ.get("HF_HUB_OFFLINE", "").strip() in {"1", "true", "TRUE", "yes"}:
        print(
            "[stage_hf_offline] Error: HF_HUB_OFFLINE is enabled; unset it on the login node "
            "before staging artifacts.",
            file=sys.stderr,
        )
        return 2

    try:
        from huggingface_hub import snapshot_download
    except ImportError as exc:
        print(
            f"[stage_hf_offline] huggingface_hub is required to stage models: {exc}",
            file=sys.stderr,
        )
        return 1

    target_cache.mkdir(parents=True, exist_ok=True)
    os.environ["HF_HOME"] = str(target_cache)
    os.environ["HF_HUB_CACHE"] = str(target_cache)

    for repo_id in models:
        print(f"[stage_hf_offline] Staging model: {repo_id} -> {target_cache}")
        snapshot_download(
            repo_id=repo_id,
            repo_type="model",
            revision=args.revision,
            cache_dir=str(target_cache),
        )

    for repo_id in datasets:
        print(f"[stage_hf_offline] Staging dataset: {repo_id} -> {target_cache}")
        snapshot_download(
            repo_id=repo_id,
            repo_type="dataset",
            revision=args.revision,
            cache_dir=str(target_cache),
        )

    print("[stage_hf_offline] Done. Set HF_HUB_OFFLINE=1 and HF_HUB_CACHE="
          f"{target_cache} in compute jobs.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
