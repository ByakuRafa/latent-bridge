#!/usr/bin/env python3
"""Track S5: P0 Closure Sprint Statistical Consolidator.

Generates `outputs/p0_closure_sprint_report.md` and `outputs/p0_closure_sprint_report.json`:
  - Section 1: Corrected Legacy Paraphrase & Track E Ablation
  - Section 2: 3-Bit Discrete 8-Class Linear Router vs. LatentBridge vs. Oracle
  - Section 3: Fair domain_fewshot Text vs. Zero-Shot goal_aligned Text vs. LatentBridge
  - Section 4: Pre-Truncated 18-Layer Early-Exit Peak Reserved vs. Allocated VRAM

Gracefully renders PENDING / COMPLETED / FAILED so running after every track never crashes.
All paired bootstrap 95% CIs use B=10000, seed=20261216.
Exact two-sided McNemar p-values use scientific notation when < 1e-4 and NEVER emit p=0.
"""

from __future__ import annotations

import argparse
import json
import math
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np

from latent_bridge_bench.evaluation.libero import wilson_confidence_interval

BOOTSTRAP_SAMPLES = 10000
BOOTSTRAP_SEED = 20261216
TANGO_NON_INFERIORITY_MARGIN = 0.10  # 10 percentage points


def format_p_value(p: float | None) -> str:
    """Format p-values cleanly without ever emitting `p=0`."""
    if p is None:
        return "—"
    p_val = float(p)
    if math.isnan(p_val):
        return "—"
    if p_val <= 0.0:
        return "p<1e-300"
    if p_val < 1e-4:
        return f"p={p_val:.2e}"
    return f"p={p_val:.4f}"


def holm_bonferroni_adjust(p_values: Sequence[float | None]) -> list[float | None]:
    """Compute Holm-Bonferroni step-down family-wise adjusted p-values."""
    valid = [
        (idx, float(p))
        for idx, p in enumerate(p_values)
        if p is not None and not math.isnan(float(p))
    ]
    adjusted: list[float | None] = [None] * len(p_values)
    if not valid:
        return adjusted
    valid.sort(key=lambda item: item[1])
    m = len(valid)
    running_max = 0.0
    for rank, (orig_idx, p_val) in enumerate(valid):
        scaled = min(1.0, float(m - rank) * p_val)
        running_max = max(running_max, scaled)
        adjusted[orig_idx] = min(1.0, running_max)
    return adjusted


def _exact_two_sided_binomial_p(k_min: int, n: int) -> float:
    """Exact two-sided binomial p-value for symmetric p=0.5 without underflowing to 0.0."""
    if n <= 0:
        return 1.0
    log_half_n = -float(n) * math.log(2.0)
    log_terms = [
        math.lgamma(n + 1) - math.lgamma(k + 1) - math.lgamma(n - k + 1) + log_half_n
        for k in range(k_min + 1)
    ]
    max_lt = max(log_terms)
    tail = math.exp(max_lt) * sum(math.exp(lt - max_lt) for lt in log_terms)
    return min(1.0, max(1e-300, 2.0 * tail))


def _norm_cdf(z: float) -> float:
    return 0.5 * (1.0 + math.erf(z / math.sqrt(2.0)))


def _tango_score_z(n10: int, n01: int, n_total: int, delta0: float) -> float:
    """Tango (1998) score statistic Z(delta0) for paired binary difference (cand - ref)."""
    if n_total <= 0:
        return 0.0
    d_hat = float(n01 - n10) / float(n_total)
    if abs(delta0) >= 1.0:
        return 0.0 if abs(d_hat - delta0) < 1e-12 else math.copysign(1e6, d_hat - delta0)
    a = 2.0 * float(n_total)
    b = -float(n01 + n10) + float(2 * n_total - n01 + n10) * delta0
    c = -float(n10) * delta0 * (1.0 - delta0)
    disc = max(0.0, b * b - 4.0 * a * c)
    p10_tilde = (-b + math.sqrt(disc)) / (2.0 * a)
    var_num = max(1e-15, 2.0 * p10_tilde + delta0 - delta0 * delta0)
    se = math.sqrt(var_num / float(n_total))
    return (d_hat - delta0) / se


def tango_paired_non_inferiority(
    n10: int,
    n01: int,
    n_total: int,
    *,
    margin: float = TANGO_NON_INFERIORITY_MARGIN,
    z_alpha: float = 1.959963984540054,
) -> dict[str, Any]:
    """Compute Tango (1998) paired score 95% CI and one-sided non-inferiority p-value.

    Tests H0: (p_cand - p_ref) <= -margin vs H1: (p_cand - p_ref) > -margin.
    """
    if n_total <= 0:
        return {
            "margin": margin,
            "tango_ci95_low": None,
            "tango_ci95_high": None,
            "ni_z_stat": None,
            "ni_p_value": None,
            "non_inferior_at_005": None,
        }
    z_ni = _tango_score_z(n10, n01, n_total, -float(margin))
    p_ni = max(1e-300, 1.0 - _norm_cdf(z_ni))

    # Bisection for lower CI bound: Z(delta_L) = +z_alpha
    d_hat = float(n01 - n10) / float(n_total)
    lo_l, hi_l = -1.0 + 1e-9, d_hat
    for _ in range(60):
        mid = 0.5 * (lo_l + hi_l)
        if _tango_score_z(n10, n01, n_total, mid) > z_alpha:
            lo_l = mid
        else:
            hi_l = mid
    ci_low = 0.5 * (lo_l + hi_l)

    # Bisection for upper CI bound: Z(delta_U) = -z_alpha
    lo_u, hi_u = d_hat, 1.0 - 1e-9
    for _ in range(60):
        mid = 0.5 * (lo_u + hi_u)
        if _tango_score_z(n10, n01, n_total, mid) < -z_alpha:
            hi_u = mid
        else:
            lo_u = mid
    ci_high = 0.5 * (lo_u + hi_u)

    return {
        "margin": float(margin),
        "tango_ci95_low": round(float(ci_low), 4),
        "tango_ci95_high": round(float(ci_high), 4),
        "ni_z_stat": round(float(z_ni), 4),
        "ni_p_value": float(p_ni),
        "non_inferior_at_005": bool(p_ni < 0.05),
    }


def paired_stats(
    ref_episodes: Sequence[Mapping[str, Any]],
    cand_episodes: Sequence[Mapping[str, Any]],
    *,
    ref_condition: str,
    cand_condition: str | None = None,
    task_ids: set[int] | None = None,
    n_bootstrap: int = BOOTSTRAP_SAMPLES,
    seed: int = BOOTSTRAP_SEED,
    include_tango: bool = False,
    tango_margin: float = TANGO_NON_INFERIORITY_MARGIN,
) -> dict[str, Any]:
    """Paired exact two-sided McNemar, paired bootstrap 95% CI, and optional Tango NI test."""
    c_cond = cand_condition if cand_condition is not None else ref_condition

    ref_map: dict[tuple[int, int], bool] = {}
    for ep in ref_episodes:
        if ep.get("condition") != ref_condition:
            continue
        tid = int(ep["task_id"])
        if task_ids is not None and tid not in task_ids:
            continue
        ref_map[(tid, int(ep["seed"]))] = bool(ep.get("success", False))

    cand_map: dict[tuple[int, int], bool] = {}
    for ep in cand_episodes:
        if ep.get("condition") != c_cond:
            continue
        tid = int(ep["task_id"])
        if task_ids is not None and tid not in task_ids:
            continue
        cand_map[(tid, int(ep["seed"]))] = bool(ep.get("success", False))

    shared = sorted(set(ref_map.keys()) & set(cand_map.keys()))
    n_pairs = len(shared)
    if n_pairs == 0:
        out: dict[str, Any] = {
            "n_pairs": 0,
            "n01": 0,
            "n10": 0,
            "diff": None,
            "boot_ci95_low": None,
            "boot_ci95_high": None,
            "mcnemar_p_value": None,
            "holm_p_value": None,
        }
        if include_tango:
            out["tango_ni"] = tango_paired_non_inferiority(0, 0, 0, margin=tango_margin)
        return out

    ref_arr = np.array([1.0 if ref_map[k] else 0.0 for k in shared], dtype=np.float64)
    cand_arr = np.array([1.0 if cand_map[k] else 0.0 for k in shared], dtype=np.float64)
    diffs = cand_arr - ref_arr
    n01 = int(np.sum((ref_arr == 0.0) & (cand_arr == 1.0)))
    n10 = int(np.sum((ref_arr == 1.0) & (cand_arr == 0.0)))
    n_disc = n01 + n10
    p_val = 1.0 if n_disc == 0 else _exact_two_sided_binomial_p(min(n01, n10), n_disc)

    rng = np.random.default_rng(seed)
    idx = rng.integers(0, n_pairs, size=(n_bootstrap, n_pairs))
    boot_means = diffs[idx].mean(axis=1)
    ci_lo, ci_hi = np.percentile(boot_means, [2.5, 97.5])
    out = {
        "n_pairs": n_pairs,
        "n01": n01,
        "n10": n10,
        "diff": round(float(diffs.mean()), 4),
        "boot_ci95_low": round(float(ci_lo), 4),
        "boot_ci95_high": round(float(ci_hi), 4),
        "mcnemar_p_value": float(p_val),
        "holm_p_value": None,
    }
    if include_tango:
        out["tango_ni"] = tango_paired_non_inferiority(n10, n01, n_pairs, margin=tango_margin)
    return out


def _apply_holm(stats_list: Sequence[dict[str, Any] | None]) -> None:
    raw = [st.get("mcnemar_p_value") if isinstance(st, dict) else None for st in stats_list]
    adj = holm_bonferroni_adjust(raw)
    for st, ap in zip(stats_list, adj, strict=True):
        if isinstance(st, dict):
            st["holm_p_value"] = ap


def _rate_entry(episodes: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    n = len(episodes)
    s = sum(1 for e in episodes if bool(e.get("success", False)))
    lo, hi = wilson_confidence_interval(s, n)
    return {
        "num_episodes": n,
        "num_success": s,
        "success_rate": round(s / max(1, n), 4) if n > 0 else None,
        "ci95_low": lo if n > 0 else None,
        "ci95_high": hi if n > 0 else None,
    }


def _subset(
    episodes: Sequence[Mapping[str, Any]],
    cond: str,
    tids: set[int] | None = None,
) -> list[Mapping[str, Any]]:
    return [
        e
        for e in episodes
        if e.get("condition") == cond and (tids is None or int(e["task_id"]) in tids)
    ]


def _load_json(path: Path) -> dict[str, Any] | None:
    if path.is_file():
        return json.loads(path.read_text(encoding="utf-8"))
    return None


def _load_exp(outputs_root: Path, key: str) -> dict[str, Any] | None:
    return _load_json(outputs_root / key / "results" / "closed_loop_results.json")


def _exp_status(outputs_root: Path, logs_root: Path | None, key: str) -> str:
    if (outputs_root / key / "results" / "closed_loop_results.json").is_file():
        return "COMPLETED"
    if logs_root is not None and (logs_root / f"{key}.FAILED").is_file():
        return "FAILED"
    if (outputs_root / key / "FAILED").is_file():
        return "FAILED"
    return "PENDING"


def _fmt_rate(entry: Mapping[str, Any] | None, *, show_ci: bool = True) -> str:
    if not entry or entry.get("num_episodes", 0) == 0 or entry.get("success_rate") is None:
        return "—"
    pct = float(entry["success_rate"]) * 100.0
    s = int(entry["num_success"])
    n = int(entry["num_episodes"])
    if not show_ci:
        return f"{pct:.1f}% ({s}/{n})"
    lo = float(entry["ci95_low"]) * 100.0
    hi = float(entry["ci95_high"]) * 100.0
    return f"{pct:.1f}% ({s}/{n}) [{lo:.1f}, {hi:.1f}]"


def _fmt_paired(st: Mapping[str, Any] | None) -> str:
    if not st or st.get("mcnemar_p_value") is None:
        return "—"
    diff_pp = float(st["diff"]) * 100.0
    lo_pp = float(st["boot_ci95_low"]) * 100.0
    hi_pp = float(st["boot_ci95_high"]) * 100.0
    raw_p = format_p_value(st.get("mcnemar_p_value"))
    holm_p = format_p_value(st.get("holm_p_value"))
    return (
        f"{diff_pp:+.1f}pp (Boot 95% [{lo_pp:+.1f},{hi_pp:+.1f}]), "
        f"McNemar {raw_p}, Holm {holm_p}"
    )


def _fmt_tango(st: Mapping[str, Any] | None) -> str:
    if not st or not isinstance(st.get("tango_ni"), Mapping):
        return "—"
    tn = st["tango_ni"]
    if tn.get("ni_p_value") is None:
        return "—"
    lo = float(tn["tango_ci95_low"]) * 100.0
    hi = float(tn["tango_ci95_high"]) * 100.0
    p_str = format_p_value(tn["ni_p_value"])
    margin_pp = float(tn["margin"]) * 100.0
    verdict = "NI" if tn.get("non_inferior_at_005") else "not-NI"
    return f"Tango 95% [{lo:+.1f},{hi:+.1f}]pp; NI(-{margin_pp:.0f}pp) {p_str} ({verdict})"


def _collapse_diagnostics(episodes: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    texts = [
        str(e.get("generated_text_t0", e.get("generated_text", ""))).strip()
        for e in episodes
        if str(e.get("generated_text_t0", e.get("generated_text", ""))).strip()
    ]
    if not texts:
        return {
            "num_nonempty": 0,
            "unique_strings": 0,
            "top_string": None,
            "top_fraction": None,
        }
    counts = Counter(texts)
    top_str, top_cnt = counts.most_common(1)[0]
    return {
        "num_nonempty": len(texts),
        "unique_strings": len(counts),
        "top_string": top_str,
        "top_count": int(top_cnt),
        "top_fraction": round(float(top_cnt) / float(len(texts)), 4),
    }


def _fmt_lat_stats(st: Mapping[str, Any] | None) -> str:
    if not isinstance(st, Mapping) or st.get("mean") is None:
        return "—"
    return (
        f"{float(st['mean']):.1f} / {float(st['median']):.1f} / "
        f"{float(st['p95']):.1f} / {float(st['p99']):.1f}"
    )


def build_p0_sprint_report(
    outputs_root: Path,
    *,
    logs_root: Path | None = None,
) -> dict[str, Any]:
    """Assemble the 4-section P0 Closure Sprint statistical report."""
    seen_ids = set(range(8))
    held_ids = {8, 9}

    # Existing reference runs
    base10_data = _load_exp(outputs_root, "libero_goal_10tasks_10seeds")
    scratch_data = _load_exp(outputs_root, "libero_goal_10tasks_k32_scratch")
    para_only_data = _load_exp(outputs_root, "libero_goal_ablation_para_only_ortho")
    para_geom_data = _load_exp(outputs_root, "libero_goal_ablation_para_geom_no_oracle")
    genv1_data = _load_exp(outputs_root, "libero_goal_gen_v1")
    qwen4b_data = _load_exp(outputs_root, "libero_goal_gen_v1_qwen4b")
    spatial_data = _load_exp(outputs_root, "libero_spatial_gen_v1_xattn")

    base10_eps = list(base10_data.get("episodes", [])) if base10_data else []
    scratch_eps = list(scratch_data.get("episodes", [])) if scratch_data else []
    genv1_eps = list(genv1_data.get("episodes", [])) if genv1_data else []
    qwen4b_eps = list(qwen4b_data.get("episodes", [])) if qwen4b_data else []
    spatial_eps = list(spatial_data.get("episodes", [])) if spatial_data else []

    # --- Section 1: Track S1 Corrected Legacy Paraphrase & Track E Ablation ---
    s1_base_key = "p0_sprint_baseline_10seeds_para_fixed"
    s1_scratch_key = "p0_sprint_k32_scratch_para_fixed"
    s1_base_data = _load_exp(outputs_root, s1_base_key)
    s1_scratch_data = _load_exp(outputs_root, s1_scratch_key)
    s1_base_eps = list(s1_base_data.get("episodes", [])) if s1_base_data else []
    s1_scratch_eps = list(s1_scratch_data.get("episodes", [])) if s1_scratch_data else []

    s1_specs = [
        (
            "baseline_10seeds_fixed_para",
            "Baseline 10seeds (fixed para)",
            _exp_status(outputs_root, logs_root, s1_base_key),
            base10_eps,
            s1_base_eps,
        ),
        (
            "k32_scratch_fixed_para",
            "Baseline Scratch (fixed para)",
            _exp_status(outputs_root, logs_root, s1_scratch_key),
            scratch_eps,
            s1_scratch_eps,
        ),
        (
            "libero_goal_ablation_para_only_ortho",
            "Para-only (ortho)",
            "COMPLETED" if para_only_data else "PENDING",
            list(para_only_data.get("episodes", [])) if para_only_data else [],
            list(para_only_data.get("episodes", [])) if para_only_data else [],
        ),
        (
            "libero_goal_ablation_para_geom_no_oracle",
            "Para+Geom (no Oracle)",
            "COMPLETED" if para_geom_data else "PENDING",
            list(para_geom_data.get("episodes", [])) if para_geom_data else [],
            list(para_geom_data.get("episodes", [])) if para_geom_data else [],
        ),
        (
            "libero_goal_gen_v1",
            "Full gen_v1",
            "COMPLETED" if genv1_data else "PENDING",
            genv1_eps,
            genv1_eps,
        ),
    ]
    s1_rows: list[dict[str, Any]] = []
    for key, label, status, seen_src_eps, para_src_eps in s1_specs:
        vs_base_para = (
            paired_stats(
                s1_base_eps,
                para_src_eps,
                ref_condition="latent_bridge_paraphrase",
                task_ids=seen_ids,
            )
            if (key != "baseline_10seeds_fixed_para" and s1_base_eps and para_src_eps)
            else None
        )
        vs_full_para = (
            paired_stats(
                genv1_eps,
                para_src_eps,
                ref_condition="latent_bridge_paraphrase",
                task_ids=seen_ids,
            )
            if (key != "libero_goal_gen_v1" and genv1_eps and para_src_eps)
            else None
        )
        s1_rows.append(
            {
                "key": key,
                "label": label,
                "status": status,
                "seen_correct": _rate_entry(
                    _subset(seen_src_eps, "latent_bridge_correct", seen_ids)
                ),
                "paraphrase_seen": _rate_entry(
                    _subset(para_src_eps, "latent_bridge_paraphrase", seen_ids)
                ),
                "paraphrase_held_out": _rate_entry(
                    _subset(para_src_eps, "latent_bridge_paraphrase", held_ids)
                ),
                "vs_baseline_fixed_para": vs_base_para,
                "vs_genv1_para": vs_full_para,
            }
        )
    _apply_holm([r["vs_baseline_fixed_para"] for r in s1_rows])
    _apply_holm([r["vs_genv1_para"] for r in s1_rows])

    # --- Section 2: Track S2 3-Bit Discrete 8-Class Linear Router vs LatentBridge vs Oracle ---
    s2_suite_specs = [
        (
            "libero_goal",
            "LIBERO-Goal (Qwen3-VL-8B)",
            "p0_sprint_discrete_router_goal_8b",
            genv1_eps,
            base10_eps,  # oracle text on Goal
        ),
        (
            "libero_spatial",
            "LIBERO-Spatial (Qwen3-VL-8B)",
            "p0_sprint_discrete_router_spatial_8b",
            spatial_eps,
            spatial_eps,  # oracle text on Spatial
        ),
    ]
    s2_suites: list[dict[str, Any]] = []
    s2_holm_vs_bridge: list[dict[str, Any] | None] = []
    s2_holm_vs_oracle: list[dict[str, Any] | None] = []
    for suite_key, label, exp_key, bridge_eps, oracle_eps in s2_suite_specs:
        status = _exp_status(outputs_root, logs_root, exp_key)
        data = _load_exp(outputs_root, exp_key)
        eps = list(data.get("episodes", [])) if data else []
        meta = (data.get("metadata") or {}) if data else {}
        dr_meta = meta.get("discrete_task_router") or {}
        lat_meta = meta.get("latency") or {}

        router_vs_bridge_seen = (
            paired_stats(
                bridge_eps,
                eps,
                ref_condition="latent_bridge_correct",
                cand_condition="discrete_router_canonical",
                task_ids=seen_ids,
                include_tango=True,
            )
            if (eps and bridge_eps)
            else None
        )
        router_vs_bridge_para = (
            paired_stats(
                bridge_eps,
                eps,
                ref_condition="latent_bridge_paraphrase",
                cand_condition="discrete_router_paraphrase",
                task_ids=seen_ids,
                include_tango=True,
            )
            if (eps and bridge_eps)
            else None
        )
        router_vs_oracle_seen = (
            paired_stats(
                oracle_eps,
                eps,
                ref_condition="vla_oracle_text",
                cand_condition="discrete_router_canonical",
                task_ids=seen_ids,
                include_tango=True,
            )
            if (eps and oracle_eps)
            else None
        )
        s2_holm_vs_bridge.extend([router_vs_bridge_seen, router_vs_bridge_para])
        s2_holm_vs_oracle.append(router_vs_oracle_seen)

        slow_ms = lat_meta.get("slow_prefill_ms")
        r_stats = dr_meta.get("router_infer_stats_ms") or {}
        r_ms = r_stats.get("mean")
        total_slow_ms = (
            round(float(slow_ms) + float(r_ms), 3)
            if (slow_ms is not None and r_ms is not None)
            else slow_ms
        )

        s2_suites.append(
            {
                "suite": suite_key,
                "label": label,
                "exp_key": exp_key,
                "status": status,
                "discrete_router": {
                    "calibrated_0_7": _rate_entry(
                        _subset(eps, "discrete_router_canonical", seen_ids)
                    ),
                    "paraphrase_0_7": _rate_entry(
                        _subset(eps, "discrete_router_paraphrase", seen_ids)
                    ),
                    "uncalibrated_8_9": _rate_entry(
                        _subset(eps, "discrete_router_canonical", held_ids)
                    ),
                    "canonical_router_acc_0_7": dr_meta.get("canonical_seen_router_accuracy"),
                    "paraphrase_router_acc_0_7": dr_meta.get("paraphrase_seen_router_accuracy"),
                    "offline_val_acc_0_7": (dr_meta.get("offline_val_diagnostic") or {}).get(
                        "accuracy"
                    ),
                    "slow_prefill_ms": slow_ms,
                    "router_infer_ms": r_ms,
                    "slow_plus_router_ms": total_slow_ms,
                },
                "latent_bridge": {
                    "calibrated_0_7": _rate_entry(
                        _subset(bridge_eps, "latent_bridge_correct", seen_ids)
                    ),
                    "paraphrase_0_7": _rate_entry(
                        _subset(bridge_eps, "latent_bridge_paraphrase", seen_ids)
                    ),
                    "uncalibrated_8_9": _rate_entry(
                        _subset(bridge_eps, "latent_bridge_correct", held_ids)
                    ),
                },
                "oracle_text": {
                    "calibrated_0_7": _rate_entry(_subset(oracle_eps, "vla_oracle_text", seen_ids)),
                    "uncalibrated_8_9": _rate_entry(
                        _subset(oracle_eps, "vla_oracle_text", held_ids)
                    ),
                },
                "vs_bridge_seen": router_vs_bridge_seen,
                "vs_bridge_para": router_vs_bridge_para,
                "vs_oracle_seen": router_vs_oracle_seen,
            }
        )
    _apply_holm(s2_holm_vs_bridge)
    _apply_holm(s2_holm_vs_oracle)

    # --- Section 3: Track S3 Fair domain_fewshot Text vs Zero-Shot goal_aligned vs LatentBridge ---
    s3_specs = [
        (
            "goal_8b",
            "LIBERO-Goal (Qwen3-VL-8B)",
            "p0_sprint_text_fewshot_goal_8b",
            base10_eps,  # zero-shot text_comm 8B
            genv1_eps,  # LatentBridge 8B
        ),
        (
            "goal_4b",
            "LIBERO-Goal (Qwen3-VL-4B)",
            "p0_sprint_text_fewshot_goal_4b",
            qwen4b_eps,  # zero-shot text_comm 4B
            qwen4b_eps,  # LatentBridge 4B
        ),
        (
            "spatial_8b",
            "LIBERO-Spatial (Qwen3-VL-8B)",
            "p0_sprint_text_fewshot_spatial_8b",
            spatial_eps,  # zero-shot text_comm Spatial 8B
            spatial_eps,  # LatentBridge Spatial 8B
        ),
    ]
    s3_rows: list[dict[str, Any]] = []
    s3_holm_vs_zs: list[dict[str, Any] | None] = []
    s3_holm_vs_br: list[dict[str, Any] | None] = []
    for row_id, label, exp_key, zs_eps, br_eps in s3_specs:
        status = _exp_status(outputs_root, logs_root, exp_key)
        data = _load_exp(outputs_root, exp_key)
        eps = list(data.get("episodes", [])) if data else []
        lat_meta = ((data.get("metadata") or {}).get("latency") or {}) if data else {}

        fs_canon_all = _subset(eps, "text_comm_fewshot")
        fs_canon_seen = _subset(eps, "text_comm_fewshot", seen_ids)
        fs_para_seen = _subset(eps, "text_comm_fewshot_paraphrase", seen_ids)
        fs_canon_held = _subset(eps, "text_comm_fewshot", held_ids)
        zs_all = _subset(zs_eps, "text_comm")

        vs_zs_seen = (
            paired_stats(
                zs_eps,
                eps,
                ref_condition="text_comm",
                cand_condition="text_comm_fewshot",
                task_ids=seen_ids,
            )
            if (eps and zs_eps)
            else None
        )
        vs_br_seen = (
            paired_stats(
                br_eps,
                eps,
                ref_condition="latent_bridge_correct",
                cand_condition="text_comm_fewshot",
                task_ids=seen_ids,
            )
            if (eps and br_eps)
            else None
        )
        vs_br_para = (
            paired_stats(
                br_eps,
                eps,
                ref_condition="latent_bridge_paraphrase",
                cand_condition="text_comm_fewshot_paraphrase",
                task_ids=seen_ids,
            )
            if (eps and br_eps)
            else None
        )
        s3_holm_vs_zs.append(vs_zs_seen)
        s3_holm_vs_br.extend([vs_br_seen, vs_br_para])

        s3_rows.append(
            {
                "id": row_id,
                "label": label,
                "exp_key": exp_key,
                "status": status,
                "fewshot": {
                    "calibrated_0_7": _rate_entry(fs_canon_seen),
                    "paraphrase_0_7": _rate_entry(fs_para_seen),
                    "uncalibrated_8_9": _rate_entry(fs_canon_held),
                    "collapse_canonical": _collapse_diagnostics(fs_canon_all),
                    "collapse_paraphrase": _collapse_diagnostics(fs_para_seen),
                    "text_comm_stats_ms": lat_meta.get("text_comm_stats"),
                },
                "zeroshot_text": {
                    "calibrated_0_7": _rate_entry(_subset(zs_eps, "text_comm", seen_ids)),
                    "uncalibrated_8_9": _rate_entry(_subset(zs_eps, "text_comm", held_ids)),
                    "collapse_canonical": _collapse_diagnostics(zs_all),
                },
                "latent_bridge": {
                    "calibrated_0_7": _rate_entry(
                        _subset(br_eps, "latent_bridge_correct", seen_ids)
                    ),
                    "paraphrase_0_7": _rate_entry(
                        _subset(br_eps, "latent_bridge_paraphrase", seen_ids)
                    ),
                    "uncalibrated_8_9": _rate_entry(
                        _subset(br_eps, "latent_bridge_correct", held_ids)
                    ),
                },
                "vs_zeroshot_seen": vs_zs_seen,
                "vs_bridge_seen": vs_br_seen,
                "vs_bridge_para": vs_br_para,
            }
        )
    _apply_holm(s3_holm_vs_zs)
    _apply_holm(s3_holm_vs_br)

    # --- Section 4: Track S4 Pre-Truncated Early-Exit VRAM Audit ---
    vram_path = outputs_root / "p0_sprint_pretruncated_vram" / "vram_audit.json"
    vram_data = _load_json(vram_path)
    cuda_base_data = _load_json(outputs_root / "icml_day2" / "cuda_profiling_summary.json")
    s4_status = (
        "COMPLETED"
        if vram_data is not None
        else (
            "FAILED"
            if (
                logs_root is not None
                and (logs_root / "p0_sprint_pretruncated_vram.FAILED").is_file()
            )
            else "PENDING"
        )
    )
    s4_section = {
        "status": s4_status,
        "audit_path": str(vram_path),
        "models": (vram_data or {}).get("models", {}),
        "post_load_baseline": (cuda_base_data or {}).get("coresident", {}),
    }

    return {
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "outputs_root": str(outputs_root),
        "statistical_protocol": {
            "rate_ci": "95% Wilson score CI",
            "paired_bootstrap_samples": BOOTSTRAP_SAMPLES,
            "paired_bootstrap_seed": BOOTSTRAP_SEED,
            "paired_hypothesis_test": "Exact two-sided McNemar",
            "multiple_testing": "Holm-Bonferroni step-down",
            "non_inferiority": (
                f"Tango (1998) paired score test (margin={TANGO_NON_INFERIORITY_MARGIN:.2f})"
            ),
        },
        "section1_corrected_paraphrase_ablation": s1_rows,
        "section2_discrete_router": s2_suites,
        "section3_domain_fewshot_text": s3_rows,
        "section4_pretruncated_vram": s4_section,
    }


def format_p0_sprint_markdown(report: Mapping[str, Any]) -> str:
    """Render the 4-section P0 Closure Sprint report in GitHub-Flavored Markdown."""
    lines: list[str] = [
        "# P0 Closure Sprint Consolidated Statistical Report",
        "",
        f"Generated (UTC): `{report['generated_at_utc']}`",
        "",
        "> Statistical protocol: **95% Wilson CIs**, **Paired Bootstrap 95% CIs** "
        f"(`B={BOOTSTRAP_SAMPLES}`, `seed={BOOTSTRAP_SEED}`), **Exact Two-Sided McNemar** "
        "(scientific notation when `< 1e-4`, never `p=0`), **Holm–Bonferroni** family adjustment, "
        "and **Tango (1998)** paired non-inferiority (`margin = -10pp`).",
        "",
    ]

    # ================= SECTION 1 =================
    lines.extend(
        [
            "## Section 1: Corrected Legacy Paraphrase & Track E Ablation (LIBERO-Goal)",
            "",
            (
                "| Variant | Status | Calibrated `[0..7]` | Fixed Paraphrase `[0..7]` | "
                "vs. Baseline (fixed para) | vs. Full `gen_v1` (para) |"
            ),
            "| :--- | :--- | ---: | ---: | :--- | :--- |",
        ]
    )
    for row in report["section1_corrected_paraphrase_ablation"]:
        lines.append(
            f"| {row['label']} | `{row['status']}` | "
            f"{_fmt_rate(row['seen_correct'])} | "
            f"{_fmt_rate(row['paraphrase_seen'])} | "
            f"{_fmt_paired(row['vs_baseline_fixed_para'])} | "
            f"{_fmt_paired(row['vs_genv1_para'])} |"
        )
    lines.append("")

    # ================= SECTION 2 =================
    lines.extend(
        [
            "## Section 2: 3-Bit Discrete 8-Class Linear Router vs. `LatentBridge` vs. Oracle",
            "",
            (
                "| Suite | Status | Method | Calibrated `[0..7]` | Paraphrase `[0..7]` | "
                "Uncalibrated `[8, 9]` | Router Acc (Canon / Para / Offline Val) | "
                "Slow + Router (ms) |"
            ),
            "| :--- | :--- | :--- | ---: | ---: | ---: | ---: | ---: |",
        ]
    )
    for s in report["section2_discrete_router"]:
        dr = s["discrete_router"]
        lb = s["latent_bridge"]
        ora = s["oracle_text"]

        def _fmt_acc(v: float | None) -> str:
            return f"{float(v) * 100.0:.1f}%" if v is not None else "—"

        acc_str = (
            f"{_fmt_acc(dr['canonical_router_acc_0_7'])} / "
            f"{_fmt_acc(dr['paraphrase_router_acc_0_7'])} / "
            f"{_fmt_acc(dr['offline_val_acc_0_7'])}"
        )
        lat_str = (
            f"{dr['slow_prefill_ms']} + {dr['router_infer_ms']} = {dr['slow_plus_router_ms']}"
            if dr.get("slow_prefill_ms") is not None and dr.get("router_infer_ms") is not None
            else "—"
        )
        lines.append(
            f"| {s['label']} | `{s['status']}` | **Discrete Router (3-bit)** | "
            f"{_fmt_rate(dr['calibrated_0_7'])} | {_fmt_rate(dr['paraphrase_0_7'])} | "
            f"{_fmt_rate(dr['uncalibrated_8_9'])} | {acc_str} | {lat_str} |"
        )
        lines.append(
            f"| {s['label']} | `REF` | `LatentBridge` (`gen_v1`) | "
            f"{_fmt_rate(lb['calibrated_0_7'])} | {_fmt_rate(lb['paraphrase_0_7'])} | "
            f"{_fmt_rate(lb['uncalibrated_8_9'])} | — | — |"
        )
        lines.append(
            f"| {s['label']} | `REF` | `SmolVLA` Oracle Text | "
            f"{_fmt_rate(ora['calibrated_0_7'])} | — | "
            f"{_fmt_rate(ora['uncalibrated_8_9'])} | — | — |"
        )
    lines.extend(
        [
            "",
            "### Section 2 Paired Tests & Tango Non-Inferiority (Discrete Router − Reference)",
            "",
        ]
    )
    lines.extend(
        [
            (
                "| Suite | Comparison | Paired McNemar & Bootstrap 95% CI | "
                "Tango Paired Non-Inferiority |"
            ),
            "| :--- | :--- | :--- | :--- |",
        ]
    )
    for s in report["section2_discrete_router"]:
        for cname, st in (
            ("Router vs. LatentBridge (Calibrated `[0..7]`)", s["vs_bridge_seen"]),
            ("Router vs. LatentBridge (Paraphrase `[0..7]`)", s["vs_bridge_para"]),
            ("Router vs. Oracle Text (Calibrated `[0..7]`)", s["vs_oracle_seen"]),
        ):
            lines.append(f"| {s['label']} | {cname} | {_fmt_paired(st)} | {_fmt_tango(st)} |")
    lines.append("")

    # ================= SECTION 3 =================
    lines.extend(
        [
            (
                "## Section 3: Fair `domain_fewshot` Text vs. Zero-Shot `goal_aligned` "
                "Text vs. `LatentBridge`"
            ),
            "",
            (
                "| Setting | Status | Method | Calibrated `[0..7]` | Paraphrase `[0..7]` | "
                "Uncalibrated `[8, 9]` | Unique Strings (Top %) | Latency ms (Mean/P50/P95/P99) |"
            ),
            "| :--- | :--- | :--- | ---: | ---: | ---: | ---: | ---: |",
        ]
    )
    for r in report["section3_domain_fewshot_text"]:
        fs = r["fewshot"]
        zs = r["zeroshot_text"]
        lb = r["latent_bridge"]

        def _fmt_col(c: Mapping[str, Any]) -> str:
            if not c or c.get("num_nonempty", 0) == 0:
                return "—"
            return f"{c['unique_strings']} ({float(c['top_fraction']) * 100.0:.0f}%)"

        lines.append(
            f"| {r['label']} | `{r['status']}` | **`domain_fewshot` Text** | "
            f"{_fmt_rate(fs['calibrated_0_7'])} | {_fmt_rate(fs['paraphrase_0_7'])} | "
            f"{_fmt_rate(fs['uncalibrated_8_9'])} | {_fmt_col(fs['collapse_canonical'])} | "
            f"{_fmt_lat_stats(fs['text_comm_stats_ms'])} |"
        )
        lines.append(
            f"| {r['label']} | `REF` | Zero-shot `goal_aligned` Text | "
            f"{_fmt_rate(zs['calibrated_0_7'])} | — | {_fmt_rate(zs['uncalibrated_8_9'])} | "
            f"{_fmt_col(zs['collapse_canonical'])} | — |"
        )
        lines.append(
            f"| {r['label']} | `REF` | `LatentBridge` (`gen_v1`) | "
            f"{_fmt_rate(lb['calibrated_0_7'])} | {_fmt_rate(lb['paraphrase_0_7'])} | "
            f"{_fmt_rate(lb['uncalibrated_8_9'])} | — | — |"
        )
    lines.extend(["", "### Section 3 Paired Tests (`domain_fewshot` − Reference)", ""])
    lines.extend(
        [
            "| Setting | Comparison | Paired McNemar, Bootstrap 95% CI & Holm |",
            "| :--- | :--- | :--- |",
        ]
    )
    for r in report["section3_domain_fewshot_text"]:
        for cname, st in (
            ("`domain_fewshot` vs. Zero-Shot Text (`[0..7]`)", r["vs_zeroshot_seen"]),
            ("`domain_fewshot` vs. `LatentBridge` (`[0..7]`)", r["vs_bridge_seen"]),
            ("`domain_fewshot` vs. `LatentBridge` (Paraphrase `[0..7]`)", r["vs_bridge_para"]),
        ):
            lines.append(f"| {r['label']} | {cname} | {_fmt_paired(st)} |")
    lines.append("")

    # ================= SECTION 4 =================
    s4 = report["section4_pretruncated_vram"]
    lines.extend(
        [
            f"## Section 4: Pre-Truncated 18-Layer Early-Exit VRAM Audit (`{s4['status']}`)",
            "",
            (
                "| Model | Mode | Peak Allocated (GiB) | Peak Reserved (GiB) | "
                "Host VmHWM (MiB) | Slow Prefill Mean / P95 (ms) | Parity `max_abs_diff` |"
            ),
            "| :--- | :--- | ---: | ---: | ---: | ---: | ---: |",
        ]
    )
    base_co = s4.get("post_load_baseline") or {}
    models = s4.get("models") or {}
    for m_key, b_key, disp in (
        ("qwen4b_pretruncated", "qwen4b_early_exit", "Qwen3-VL-4B + SmolVLA"),
        ("qwen8b_pretruncated", "qwen8b_early_exit", "Qwen3-VL-8B + SmolVLA"),
    ):
        b_mem = (base_co.get(b_key) or {}).get("memory") or {}
        b_slow = ((base_co.get(b_key) or {}).get("stats") or {}).get("slow_prefill_ms") or {}
        if b_mem:
            b_slow_str = (
                f"{b_slow['mean']:.2f} / {b_slow['p95']:.2f}"
                if b_slow.get("mean") is not None
                else "—"
            )
            lines.append(
                f"| {disp} | Post-load pruned L18 (baseline) | "
                f"{b_mem.get('peak_allocated_gb', '—')} | "
                f"{b_mem.get('peak_reserved_gb', '—')} | "
                f"{b_mem.get('peak_host_ram_mb', '—')} | {b_slow_str} | ref |"
            )
        m_info = models.get(m_key)
        if m_info:
            mslow = m_info.get("slow_prefill_ms") or {}
            mslow_str = (
                f"{mslow['mean']:.2f} / {mslow['p95']:.2f}"
                if mslow.get("mean") is not None
                else "—"
            )
            par = m_info.get("numerical_parity") or {}
            par_str = (
                f"{par['max_abs_diff']:.2e} ({'PASS' if par.get('parity_passed') else 'FAIL'})"
                if par.get("max_abs_diff") is not None
                else "—"
            )
            lines.append(
                f"| {disp} | **Pre-truncated L18** | "
                f"**{m_info['peak_allocated_gib']:.3f}** | "
                f"**{m_info['peak_reserved_gib']:.3f}** | "
                f"{m_info.get('host_vmhwm_mib', '—')} | {mslow_str} | {par_str} |"
            )
        else:
            lines.append(f"| {disp} | **Pre-truncated L18** | `PENDING` | `PENDING` | — | — | — |")
    lines.append("")
    return "\n".join(lines)


def _atomic_write(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(text, encoding="utf-8")
    tmp.replace(path)


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Consolidate P0 Closure Sprint results.")
    parser.add_argument("--outputs-root", default="outputs")
    parser.add_argument("--logs-root", default="logs")
    parser.add_argument("--report-md", default="outputs/p0_closure_sprint_report.md")
    parser.add_argument("--report-json", default="outputs/p0_closure_sprint_report.json")
    args = parser.parse_args(argv)

    report = build_p0_sprint_report(
        Path(args.outputs_root),
        logs_root=Path(args.logs_root) if args.logs_root else None,
    )
    md_text = format_p0_sprint_markdown(report)
    _atomic_write(Path(args.report_json), json.dumps(report, indent=2, sort_keys=True) + "\n")
    _atomic_write(Path(args.report_md), md_text)
    print(f"Wrote {args.report_md} and {args.report_json}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
