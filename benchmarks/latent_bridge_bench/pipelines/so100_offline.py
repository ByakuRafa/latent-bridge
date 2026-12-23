"""Isolated SO-100 offline evaluation pipeline (v3b parity, strictly decoupled from LIBERO)."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Callable, Mapping, Sequence

import numpy as np
import torch
import torch.nn.functional as F
import yaml

from latent_bridge.core.config import load_config
from latent_bridge.runtime.device import detect_device_capabilities
from latent_bridge_bench.evaluation.causal_suite import CausalConditionSpec


def load_so100_experiment_yaml(
    experiment_path: Path | str,
    *,
    overrides: Sequence[str] = (),
) -> dict[str, Any]:
    """Load SO-100 experiment YAML with optional key=value dot-overrides."""
    path = Path(experiment_path)
    if not path.is_file():
        raise FileNotFoundError(f"SO-100 experiment config not found: {path}")
    raw = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
    if not isinstance(raw, dict):
        raise ValueError(f"Expected YAML mapping in {path}, got {type(raw).__name__}")
    updated = dict(raw)
    for item in overrides:
        if "=" not in item:
            raise ValueError(f"Override must be in 'key=value' format, got: {item!r}")
        dotted_key, val_str = item.split("=", 1)
        parsed_val = yaml.safe_load(val_str.strip())
        parts = [p.strip() for p in dotted_key.split(".") if p.strip()]
        cursor: dict[str, Any] = updated
        for part in parts[:-1]:
            nxt = cursor.get(part)
            nxt = dict(nxt) if isinstance(nxt, dict) else {}
            cursor[part] = nxt
            cursor = nxt
        cursor[parts[-1]] = parsed_val
    return updated


def compute_step_metrics(
    pred_norm: torch.Tensor,
    gt_norm: torch.Tensor,
    pred_unnorm: torch.Tensor,
    gt_unnorm: torch.Tensor,
    *,
    fast_latency_ms: float = 0.0,
) -> dict[str, Any]:
    """Compute exact v3b per-step metrics (Norm MSE, Norm L1, Deg MSE, Deg L1)."""
    p_n = pred_norm.detach().float().cpu()
    g_n = gt_norm.detach().float().cpu()
    p_u = pred_unnorm.detach().float().cpu()
    g_u = gt_unnorm.detach().float().cpu()
    return {
        "pred_action_norm": p_n,
        "mse_norm": float(F.mse_loss(p_n, g_n).item()),
        "l1_norm": float(F.l1_loss(p_n, g_n).item()),
        "mse_deg": float(F.mse_loss(p_u, g_u).item()),
        "l1_deg": float(F.l1_loss(p_u, g_u).item()),
        "fast_latency_ms": float(fast_latency_ms),
    }


def summarize_so100_runs(ep_runs: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    """Aggregate v3b offline SO-100 metrics including pickplace/stacking breakdown."""
    by_task: dict[str, dict[str, list[float]]] = {
        "pickplace": {"mse": [], "l1": [], "deg": []},
        "stacking": {"mse": [], "l1": [], "deg": []},
    }
    all_mse: list[float] = []
    all_l1: list[float] = []
    all_deg: list[float] = []
    all_fast_ms: list[float] = []

    for r in ep_runs:
        logs = r["step_logs"]
        ep_mse = float(np.mean([x["mse_norm"] for x in logs]))
        ep_l1 = float(np.mean([x["l1_norm"] for x in logs]))
        ep_deg = float(np.mean([x["l1_deg"] for x in logs]))
        all_mse.append(ep_mse)
        all_l1.append(ep_l1)
        all_deg.append(ep_deg)
        all_fast_ms.extend([float(x.get("fast_latency_ms", 0.0)) for x in logs])

        ds_id = str(r.get("dataset_id", ""))
        tk = str(r.get("task_short") or ("pickplace" if "pickplace" in ds_id else "stacking"))
        if tk not in by_task:
            by_task[tk] = {"mse": [], "l1": [], "deg": []}
        by_task[tk]["mse"].append(ep_mse)
        by_task[tk]["l1"].append(ep_l1)
        by_task[tk]["deg"].append(ep_deg)

    def _safe_mean(vals: Sequence[float]) -> float | None:
        return float(np.mean(vals)) if vals else None

    return {
        "mse_norm_mean": float(np.mean(all_mse)) if all_mse else 0.0,
        "l1_norm_mean": float(np.mean(all_l1)) if all_l1 else 0.0,
        "deg_l1_mean": float(np.mean(all_deg)) if all_deg else 0.0,
        "pickplace_mse_norm": _safe_mean(by_task["pickplace"]["mse"]),
        "pickplace_deg_l1": _safe_mean(by_task["pickplace"]["deg"]),
        "stacking_mse_norm": _safe_mean(by_task["stacking"]["mse"]),
        "stacking_deg_l1": _safe_mean(by_task["stacking"]["deg"]),
        "fast_reactive_ms_mean": float(np.mean(all_fast_ms)) if all_fast_ms else 0.0,
    }


def mean_action_l2_diff(
    runs_a: Sequence[Mapping[str, Any]],
    runs_b: Sequence[Mapping[str, Any]],
) -> float:
    """Compute mean L2 distance between predicted normalized actions of two conditions."""
    diffs: list[float] = []
    for ra, rb in zip(runs_a, runs_b):
        for sa, sb in zip(ra["step_logs"], rb["step_logs"]):
            pa = torch.as_tensor(sa["pred_action_norm"], dtype=torch.float32)
            pb = torch.as_tensor(sb["pred_action_norm"], dtype=torch.float32)
            diffs.append(float((pa - pb).norm().item()))
    return float(np.mean(diffs)) if diffs else 0.0


def safe_recovery_pct(err_method: float, err_ambig: float, err_oracle: float) -> float:
    """Compute recovery percentage between ambiguous floor and oracle ceiling."""
    denom = err_ambig - err_oracle
    if abs(denom) < 1e-8:
        return 0.0
    return 100.0 * (err_ambig - err_method) / denom


def compute_so100_causal_report(
    runs_by_condition: Mapping[str, Sequence[Mapping[str, Any]]],
    *,
    ambig_key: str = "vla_alone_ambiguous",
    oracle_key: str = "vla_oracle_text",
    correct_key: str = "latent_bridge_correct",
    swapped_key: str = "latent_bridge_swapped",
) -> dict[str, Any]:
    """Build complete v3b causal report (Norm MSE, Deg L1, Sem, Shock, Sem/Shock, recovery %)."""
    by_condition = {
        cond: summarize_so100_runs(runs) for cond, runs in runs_by_condition.items()
    }
    ambig_stats = by_condition.get(ambig_key, {})
    oracle_stats = by_condition.get(oracle_key, {})

    for cond, stats in by_condition.items():
        if ambig_stats and oracle_stats:
            stats["recovery_mse_pct"] = round(
                safe_recovery_pct(
                    float(stats["mse_norm_mean"]),
                    float(ambig_stats["mse_norm_mean"]),
                    float(oracle_stats["mse_norm_mean"]),
                ),
                2,
            )
            stats["recovery_deg_pct"] = round(
                safe_recovery_pct(
                    float(stats["deg_l1_mean"]),
                    float(ambig_stats["deg_l1_mean"]),
                    float(oracle_stats["deg_l1_mean"]),
                ),
                2,
            )

    causal_margins: dict[str, Any] = {}
    if correct_key in runs_by_condition and swapped_key in runs_by_condition:
        r_corr = runs_by_condition[correct_key]
        r_swap = runs_by_condition[swapped_key]
        sem_l2 = mean_action_l2_diff(r_corr, r_swap)
        shock_l2 = (
            mean_action_l2_diff(r_corr, runs_by_condition[ambig_key])
            if ambig_key in runs_by_condition
            else 0.0
        )
        sem_shock = sem_l2 / (shock_l2 + 1e-6)
        causal_margins = {
            "sem_l2": round(sem_l2, 6),
            "shock_l2": round(shock_l2, 6),
            "sem_shock": round(sem_shock, 4),
            "causal_margin_mse": round(
                float(by_condition[swapped_key]["mse_norm_mean"])
                - float(by_condition[correct_key]["mse_norm_mean"]),
                6,
            ),
            "causal_margin_deg": round(
                float(by_condition[swapped_key]["deg_l1_mean"])
                - float(by_condition[correct_key]["deg_l1_mean"]),
                4,
            ),
        }

    return {
        "by_condition": by_condition,
        "causal_margins": causal_margins,
    }


def _write_so100_json(path: Path, payload: Mapping[str, Any]) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    tmp.replace(path)
    return path


def run_eval_so100(
    *,
    experiment_path: Path | str,
    hardware_profile: str = "dev_local",
    paths_file: Path | str | None = None,
    checkpoint_path: Path | str | None = None,
    overrides: Sequence[str] = (),
    offline: bool = False,
    dry_run: bool = False,
    synthetic_eval_fn: Callable[
        [Sequence[CausalConditionSpec], dict[str, Any]],
        Mapping[str, Sequence[Mapping[str, Any]]],
    ]
    | None = None,
) -> dict[str, Any]:
    """Run isolated SO-100 offline evaluation (v3b parity, zero LIBERO coupling)."""
    exp = load_so100_experiment_yaml(experiment_path, overrides=overrides)
    cfg = load_config(
        profile=hardware_profile,
        paths_file=paths_file,
        overrides=[f"offline_mode={str(offline).lower()}"] if offline else (),
    )
    exp_name = str(exp.get("experiment_name", "so100_v3b_offline"))
    output_dir = cfg.paths.outputs_root / exp_name
    target_ckpt = (
        Path(checkpoint_path)
        if checkpoint_path is not None
        else (cfg.paths.checkpoints_root / exp_name / "best_bridge.pt")
    )
    conditions = [CausalConditionSpec.from_dict(c) for c in exp.get("causal_conditions", [])]
    eval_datasets = [str(d) for d in exp.get("eval_datasets", [])]

    if dry_run:
        caps = detect_device_capabilities()
        summary = {
            "stage": "eval_so100",
            "dry_run": True,
            "experiment_name": exp_name,
            "hardware_profile": cfg.hardware.name,
            "gpu_arch": caps.compute_capability,
            "checkpoint_path": str(target_ckpt),
            "eval_datasets": eval_datasets,
            "eval_episodes_per_dataset": int(exp.get("eval_episodes_per_dataset", 3)),
            "conditions": [c.name for c in conditions],
            "offline": bool(offline or cfg.paths.local_files_only),
        }
        _write_so100_json(output_dir / "eval_so100_dry_run_manifest.json", summary)
        return summary

    if synthetic_eval_fn is not None:
        runs_by_cond = synthetic_eval_fn(conditions, exp)
        report = compute_so100_causal_report(runs_by_cond)
        out_json = _write_so100_json(output_dir / "results" / "so100_v3b_results.json", report)
        return {
            "stage": "eval_so100",
            "dry_run": False,
            "experiment_name": exp_name,
            "results_json": str(out_json),
            **report,
        }

    raise RuntimeError(
        "Live SO-100 dataset evaluation requires HuggingFace LeRobot datasets "
        "(`lerobot/svla_so100_pickplace`, `lerobot/svla_so100_stacking`) and a GPU host; "
        "pass `--dry-run` for offline config validation or provide `synthetic_eval_fn` in tests."
    )
