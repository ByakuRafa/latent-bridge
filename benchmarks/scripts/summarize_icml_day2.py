#!/usr/bin/env python3
"""Consolidated ICML/TMLR Day-2 Final Report Generator.

Generates `outputs/icml_day2_final_report.md` and `outputs/icml_day2_final_report.json`
with exact scientific p-value formatting (never `p=0`), Holm-Bonferroni family-wise
adjustments, and clearly labeled Exact McNemar p-values vs Paired Bootstrap 95% CIs.
"""

from __future__ import annotations

import argparse
import json
import math
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np

from latent_bridge_bench.evaluation.libero import wilson_confidence_interval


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
    # Compute in log-space for numerical safety on large n
    log_half_n = -float(n) * math.log(2.0)
    log_terms = [
        math.lgamma(n + 1) - math.lgamma(k + 1) - math.lgamma(n - k + 1) + log_half_n
        for k in range(k_min + 1)
    ]
    max_lt = max(log_terms)
    tail = math.exp(max_lt) * sum(math.exp(lt - max_lt) for lt in log_terms)
    return min(1.0, max(1e-300, 2.0 * tail))


def paired_exact_mcnemar_and_bootstrap(
    ref_episodes: Sequence[Mapping[str, Any]],
    cand_episodes: Sequence[Mapping[str, Any]],
    *,
    ref_condition: str,
    cand_condition: str | None = None,
    task_ids: set[int] | None = None,
    n_bootstrap: int = 2000,
    seed: int = 42,
) -> dict[str, Any]:
    """Compute paired exact two-sided McNemar p-value and paired bootstrap 95% CI."""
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
        return {
            "n_pairs": 0,
            "n01": 0,
            "n10": 0,
            "diff": None,
            "boot_ci95_low": None,
            "boot_ci95_high": None,
            "mcnemar_p_value": None,
            "holm_p_value": None,
        }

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
    return {
        "n_pairs": n_pairs,
        "n01": n01,
        "n10": n10,
        "diff": round(float(diffs.mean()), 4),
        "boot_ci95_low": round(float(ci_lo), 4),
        "boot_ci95_high": round(float(ci_hi), 4),
        "mcnemar_p_value": float(p_val),
        "holm_p_value": None,
    }


def _apply_holm_to_family(stats_list: Sequence[dict[str, Any] | None]) -> None:
    raw_ps = [
        st.get("mcnemar_p_value") if isinstance(st, dict) else None for st in stats_list
    ]
    adj_ps = holm_bonferroni_adjust(raw_ps)
    for st, adj_p in zip(stats_list, adj_ps, strict=True):
        if isinstance(st, dict):
            st["holm_p_value"] = adj_p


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


def _payload_sizes(num_latents: int, d_out: int = 960, bytes_per_elem: int = 2) -> dict[str, float]:
    n_bytes = num_latents * d_out * bytes_per_elem
    return {
        "bytes": int(n_bytes),
        "kib": round(n_bytes / 1024.0, 2),
        "kb_si": round(n_bytes / 1000.0, 2),
    }


def _load_json_if_exists(path: Path) -> dict[str, Any] | None:
    if path.is_file():
        return json.loads(path.read_text(encoding="utf-8"))
    return None


def _load_exp_results(outputs_root: Path, key: str) -> dict[str, Any] | None:
    return _load_json_if_exists(outputs_root / key / "results" / "closed_loop_results.json")


def _exp_status(outputs_root: Path, logs_root: Path | None, key: str) -> str:
    if (outputs_root / key / "results" / "closed_loop_results.json").is_file():
        return "COMPLETED"
    if (outputs_root / key / "FAILED").is_file():
        return "FAILED"
    if logs_root is not None and (logs_root / f"{key}.FAILED").is_file():
        return "FAILED"
    return "NOT_RUN"


def _fmt_rate(entry: Mapping[str, Any] | None, *, show_ci: bool = False) -> str:
    if not entry or entry.get("num_episodes", 0) == 0 or entry.get("success_rate") is None:
        return "—"
    pct = float(entry["success_rate"]) * 100.0
    if not show_ci:
        return f"{pct:.1f}% ({entry['num_success']}/{entry['num_episodes']})"
    lo = float(entry["ci95_low"]) * 100.0
    hi = float(entry["ci95_high"]) * 100.0
    return f"{pct:.1f}% [{lo:.1f}, {hi:.1f}]"


def _fmt_paired_with_holm(st: Mapping[str, Any] | None) -> str:
    if not st or st.get("mcnemar_p_value") is None:
        return "—"
    diff_pp = float(st["diff"]) * 100.0
    lo_pp = float(st["boot_ci95_low"]) * 100.0
    hi_pp = float(st["boot_ci95_high"]) * 100.0
    raw_p = format_p_value(st.get("mcnemar_p_value"))
    holm_p = format_p_value(st.get("holm_p_value"))
    return (
        f"{diff_pp:+.1f}pp (95% Boot CI [{lo_pp:+.1f},{hi_pp:+.1f}]), "
        f"McNemar {raw_p}, Holm {holm_p}"
    )


def _fmt_cuda_stats(st: Mapping[str, Any] | None) -> str:
    if not isinstance(st, Mapping) or st.get("mean") is None:
        return "—"
    return (
        f"{st['mean']:.2f} ± {st['std']:.2f} / "
        f"{st['median']:.2f} (IQR {st['iqr']:.2f}) / "
        f"{st['p95']:.2f} / {st['p99']:.2f}"
    )


def _scan_episode_accounting(outputs_root: Path) -> dict[str, Any]:
    rows: list[dict[str, Any]] = []
    total_eps = 0
    if outputs_root.is_dir():
        for res_file in sorted(outputs_root.glob("*/results/closed_loop_results.json")):
            exp_key = res_file.parent.parent.name
            try:
                data = json.loads(res_file.read_text(encoding="utf-8"))
                eps = data.get("episodes", [])
                seeds = sorted({int(e["seed"]) for e in eps if "seed" in e})
                tasks = sorted({int(e["task_id"]) for e in eps if "task_id" in e})
                conds = sorted({str(e["condition"]) for e in eps if "condition" in e})
                total_eps += len(eps)
                rows.append(
                    {
                        "experiment": exp_key,
                        "status": "COMPLETED",
                        "num_episodes": len(eps),
                        "num_conditions": len(conds),
                        "num_tasks": len(tasks),
                        "num_seeds": len(seeds),
                        "task_suite": (data.get("metadata") or {}).get("task_suite", "libero_goal"),
                    }
                )
            except Exception as exc:
                rows.append(
                    {
                        "experiment": exp_key,
                        "status": f"ERROR ({type(exc).__name__})",
                        "num_episodes": 0,
                    }
                )
    return {
        "total_completed_experiments": sum(1 for r in rows if r["status"] == "COMPLETED"),
        "total_closed_loop_episodes": total_eps,
        "experiments": rows,
    }


def build_day2_report(
    outputs_root: Path,
    *,
    day2_dir: Path | None = None,
    logs_root: Path | None = None,
) -> dict[str, Any]:
    """Assemble the full 6-section ICML/TMLR Day-2 report data structure."""
    d2_dir = day2_dir if day2_dir is not None else (outputs_root / "icml_day2")
    repro_manifest = _load_json_if_exists(d2_dir / "reproducibility_manifest.json")
    forensic_audit = _load_json_if_exists(d2_dir / "forensic_audit.json")
    cuda_summary = _load_json_if_exists(d2_dir / "cuda_profiling_summary.json")

    # Always refresh live episode accounting across outputs_root
    live_accounting = _scan_episode_accounting(outputs_root)

    seen_ids = set(range(8))
    held_ids = {8, 9}
    all_10_ids = set(range(10))

    base_data = _load_exp_results(outputs_root, "libero_goal_10tasks_10seeds")
    genv1_data = _load_exp_results(outputs_root, "libero_goal_gen_v1")
    base_eps = list(base_data.get("episodes", [])) if base_data else []
    genv1_eps = list(genv1_data.get("episodes", [])) if genv1_data else []

    # --- Section 3: Track B Hybrid OOD Router ---
    router_variants = (
        ("libero_goal_hybrid_router", "Hybrid OOD Router (gen_v1 Cross-Attn K=32)"),
        ("libero_goal_hybrid_router_mlp_pool", "Hybrid OOD Router (gen_v1 MLP-Pool K=32)"),
    )
    router_rows: list[dict[str, Any]] = []
    for key, label in router_variants:
        status = _exp_status(outputs_root, logs_root, key)
        data = _load_exp_results(outputs_root, key)
        if data is None:
            router_rows.append({"key": key, "label": label, "status": status})
            continue
        eps = list(data.get("episodes", []))
        meta_ood = (data.get("metadata") or {}).get("hybrid_ood_router") or {}
        vs_genv1_global = paired_exact_mcnemar_and_bootstrap(
            genv1_eps,
            eps,
            ref_condition="latent_bridge_correct",
            cand_condition="hybrid_ood_router",
            task_ids=all_10_ids,
        )
        vs_text_global = paired_exact_mcnemar_and_bootstrap(
            base_eps,
            eps,
            ref_condition="text_comm",
            cand_condition="hybrid_ood_router",
            task_ids=all_10_ids,
        )
        router_rows.append(
            {
                "key": key,
                "label": label,
                "status": "COMPLETED",
                "global_0_9": _rate_entry(_subset(eps, "hybrid_ood_router", all_10_ids)),
                "seen_0_7": _rate_entry(_subset(eps, "hybrid_ood_router", seen_ids)),
                "held_out_8_9": _rate_entry(_subset(eps, "hybrid_ood_router", held_ids)),
                "paraphrase_0_7": _rate_entry(
                    _subset(eps, "hybrid_ood_router_paraphrase", seen_ids)
                ),
                "ood_summary": meta_ood,
                "latency": (data.get("metadata") or {}).get("latency") or {},
                "vs_pure_latent_global": vs_genv1_global,
                "vs_pure_text_global": vs_text_global,
            }
        )
    # Apply Holm-Bonferroni to router global comparisons family
    _apply_holm_to_family(
        [r.get("vs_pure_latent_global") for r in router_rows]
        + [r.get("vs_pure_text_global") for r in router_rows]
    )

    pure_refs = {
        "pure_latent_genv1_global": _rate_entry(
            _subset(genv1_eps, "latent_bridge_correct", all_10_ids)
        ),
        "pure_latent_genv1_seen": _rate_entry(
            _subset(genv1_eps, "latent_bridge_correct", seen_ids)
        ),
        "pure_latent_genv1_held_out": _rate_entry(
            _subset(genv1_eps, "latent_bridge_correct", held_ids)
        ),
        "pure_text_8b_global": _rate_entry(_subset(base_eps, "text_comm", all_10_ids)),
        "pure_text_8b_seen": _rate_entry(_subset(base_eps, "text_comm", seen_ids)),
        "pure_text_8b_held_out": _rate_entry(_subset(base_eps, "text_comm", held_ids)),
    }

    # --- Section 4: Track C Pareto Frontier "Pareto 4B Early-Exit" Matrix ---
    pareto_specs = (
        (
            "libero_goal_gen_v1",
            "8B Cross-Attn K=32 Dual (ref)",
            "8B",
            "cross_attention",
            32,
            "dual",
        ),
        ("libero_goal_gen_v1_k4", "8B Cross-Attn K=4 Dual", "8B", "cross_attention", 4, "dual"),
        ("libero_goal_gen_v1_mlp_pool", "8B MLP-Pool K=32 Dual", "8B", "mlp_pool", 32, "dual"),
        ("libero_goal_pareto_8b_mlp_k4", "8B MLP-Pool K=4 Dual", "8B", "mlp_pool", 4, "dual"),
        (
            "libero_goal_pareto_8b_mlp_k4_earlyexit",
            "8B MLP-Pool K=4 Early-Exit (L18)",
            "8B",
            "mlp_pool",
            4,
            "early_exit_L18",
        ),
        (
            "libero_goal_gen_v1_qwen4b",
            "4B Cross-Attn K=32 Dual",
            "4B",
            "cross_attention",
            32,
            "dual",
        ),
        ("libero_goal_pareto_4b_mlp_k4", "4B MLP-Pool K=4 Dual", "4B", "mlp_pool", 4, "dual"),
        (
            "libero_goal_pareto_4b_mlp_k4_earlyexit",
            "4B MLP-Pool K=4 Early-Exit (L_mid)",
            "4B",
            "mlp_pool",
            4,
            "early_exit_Lmid",
        ),
    )
    pareto_rows: list[dict[str, Any]] = []
    for key, label, sender_sz, btype, k_lat, lmode in pareto_specs:
        status = _exp_status(outputs_root, logs_root, key)
        data = _load_exp_results(outputs_root, key)
        payload = _payload_sizes(k_lat)
        if data is None:
            pareto_rows.append(
                {
                    "key": key,
                    "label": label,
                    "status": status,
                    "sender": sender_sz,
                    "bridge_type": btype,
                    "num_latents": k_lat,
                    "layer_mode": lmode,
                    "payload_kib": payload["kib"],
                    "payload_kb_si": payload["kb_si"],
                }
            )
            continue
        eps = list(data.get("episodes", []))
        vs_ref_seen = (
            paired_exact_mcnemar_and_bootstrap(
                genv1_eps, eps, ref_condition="latent_bridge_correct", task_ids=seen_ids
            )
            if key != "libero_goal_gen_v1"
            else None
        )
        vs_ref_para = (
            paired_exact_mcnemar_and_bootstrap(
                genv1_eps, eps, ref_condition="latent_bridge_paraphrase", task_ids=seen_ids
            )
            if key != "libero_goal_gen_v1"
            else None
        )
        pareto_rows.append(
            {
                "key": key,
                "label": label,
                "status": "COMPLETED",
                "sender": sender_sz,
                "bridge_type": btype,
                "num_latents": k_lat,
                "layer_mode": lmode,
                "payload_kib": payload["kib"],
                "payload_kb_si": payload["kb_si"],
                "seen_correct": _rate_entry(_subset(eps, "latent_bridge_correct", seen_ids)),
                "paraphrase_seen": _rate_entry(_subset(eps, "latent_bridge_paraphrase", seen_ids)),
                "swapped_seen": _rate_entry(_subset(eps, "latent_bridge_swapped", seen_ids)),
                "learned_null_seen": _rate_entry(_subset(eps, "learned_null", seen_ids)),
                "latency": (data.get("metadata") or {}).get("latency") or {},
                "vs_genv1_seen": vs_ref_seen,
                "vs_genv1_para": vs_ref_para,
            }
        )
    _apply_holm_to_family([r.get("vs_genv1_seen") for r in pareto_rows])
    _apply_holm_to_family([r.get("vs_genv1_para") for r in pareto_rows])

    # --- Section 5: Track D 2nd Suite LIBERO-Spatial ---
    spatial_xattn_data = _load_exp_results(outputs_root, "libero_spatial_gen_v1_xattn")
    spatial_mlpk4_data = _load_exp_results(outputs_root, "libero_spatial_gen_v1_mlp_k4")
    spatial_section: dict[str, Any] = {
        "xattn_status": _exp_status(outputs_root, logs_root, "libero_spatial_gen_v1_xattn"),
        "mlp_k4_status": _exp_status(outputs_root, logs_root, "libero_spatial_gen_v1_mlp_k4"),
        "conditions": [],
        "paired_tests": {},
    }
    x_eps = list(spatial_xattn_data.get("episodes", [])) if spatial_xattn_data else []
    m_eps = list(spatial_mlpk4_data.get("episodes", [])) if spatial_mlpk4_data else []

    if spatial_xattn_data is not None:
        for cond_name, disp in (
            ("vla_alone_ambiguous", "SmolVLA Ambiguous (no bridge)"),
            ("learned_null", "Learned Null (XAttn K=32)"),
            ("latent_bridge_swapped", "Swapped Latent (XAttn K=32)"),
            ("latent_bridge_correct", "LatentBridge Correct (XAttn K=32)"),
            ("latent_bridge_paraphrase", "LatentBridge Paraphrase (XAttn K=32)"),
            ("text_comm", "Text-Comm goal_aligned (8B)"),
            ("vla_oracle_text", "SmolVLA Oracle Text"),
        ):
            spatial_section["conditions"].append(
                {
                    "experiment": "libero_spatial_gen_v1_xattn",
                    "condition": cond_name,
                    "label": disp,
                    "seen": _rate_entry(_subset(x_eps, cond_name, seen_ids)),
                    "held_out": _rate_entry(_subset(x_eps, cond_name, held_ids)),
                }
            )
    if spatial_mlpk4_data is not None:
        for cond_name, disp in (
            ("learned_null", "Learned Null (MLP-Pool K=4)"),
            ("latent_bridge_swapped", "Swapped Latent (MLP-Pool K=4)"),
            ("latent_bridge_correct", "LatentBridge Correct (MLP-Pool K=4)"),
            ("latent_bridge_paraphrase", "LatentBridge Paraphrase (MLP-Pool K=4)"),
        ):
            spatial_section["conditions"].append(
                {
                    "experiment": "libero_spatial_gen_v1_mlp_k4",
                    "condition": cond_name,
                    "label": disp,
                    "seen": _rate_entry(_subset(m_eps, cond_name, seen_ids)),
                    "held_out": _rate_entry(_subset(m_eps, cond_name, held_ids)),
                }
            )
    if x_eps:
        sp_tests: dict[str, Any] = {
            "xattn_correct_vs_learned_null_seen": paired_exact_mcnemar_and_bootstrap(
                x_eps,
                x_eps,
                ref_condition="learned_null",
                cand_condition="latent_bridge_correct",
                task_ids=seen_ids,
            ),
            "xattn_correct_vs_swapped_seen": paired_exact_mcnemar_and_bootstrap(
                x_eps,
                x_eps,
                ref_condition="latent_bridge_swapped",
                cand_condition="latent_bridge_correct",
                task_ids=seen_ids,
            ),
            "xattn_correct_vs_text_comm_seen": paired_exact_mcnemar_and_bootstrap(
                x_eps,
                x_eps,
                ref_condition="text_comm",
                cand_condition="latent_bridge_correct",
                task_ids=seen_ids,
            ),
        }
        if m_eps:
            sp_tests["mlpk4_vs_xattn_seen"] = paired_exact_mcnemar_and_bootstrap(
                x_eps,
                m_eps,
                ref_condition="latent_bridge_correct",
                cand_condition="latent_bridge_correct",
                task_ids=seen_ids,
            )
            sp_tests["mlpk4_vs_xattn_para"] = paired_exact_mcnemar_and_bootstrap(
                x_eps,
                m_eps,
                ref_condition="latent_bridge_paraphrase",
                cand_condition="latent_bridge_paraphrase",
                task_ids=seen_ids,
            )
        _apply_holm_to_family(list(sp_tests.values()))
        spatial_section["paired_tests"] = sp_tests

    # --- Section 6: Track E gen_v1 Ingredient Disentanglement ---
    ablation_specs = (
        (
            "libero_goal_10tasks_10seeds",
            "Baseline (Warmstart + Legacy Ortho, no para)",
            "No",
            "0.25",
            "0.0",
            "0.0",
        ),
        (
            "libero_goal_10tasks_k32_scratch",
            "Baseline Scratch (Legacy Ortho, no para)",
            "No",
            "0.25",
            "0.0",
            "0.0",
        ),
        (
            "libero_goal_ablation_para_only_ortho",
            "+ Training Paraphrases ONLY (Legacy Ortho)",
            "Yes",
            "0.25",
            "0.0",
            "0.0",
        ),
        (
            "libero_goal_ablation_para_geom_no_oracle",
            "+ Paraphrases + Geometry Preserve (no Oracle)",
            "Yes",
            "0.0",
            "0.5",
            "0.0",
        ),
        (
            "libero_goal_gen_v1",
            "Full gen_v1 (+ Paraphrases + Geom + Oracle Distill)",
            "Yes",
            "0.0",
            "0.5",
            "1.0",
        ),
    )
    ablation_rows: list[dict[str, Any]] = []
    for key, label, has_para, w_ortho, w_geom, w_ora in ablation_specs:
        status = _exp_status(outputs_root, logs_root, key)
        data = _load_exp_results(outputs_root, key)
        if data is None:
            ablation_rows.append(
                {
                    "key": key,
                    "label": label,
                    "status": status,
                    "paraphrase_cache": has_para,
                    "weight_ortho": w_ortho,
                    "geometry_preserve_weight": w_geom,
                    "oracle_distill_weight": w_ora,
                }
            )
            continue
        eps = list(data.get("episodes", []))
        vs_base_seen = (
            paired_exact_mcnemar_and_bootstrap(
                base_eps, eps, ref_condition="latent_bridge_correct", task_ids=seen_ids
            )
            if key != "libero_goal_10tasks_10seeds"
            else None
        )
        vs_base_para = (
            paired_exact_mcnemar_and_bootstrap(
                base_eps, eps, ref_condition="latent_bridge_paraphrase", task_ids=seen_ids
            )
            if key != "libero_goal_10tasks_10seeds"
            else None
        )
        vs_full_seen = (
            paired_exact_mcnemar_and_bootstrap(
                genv1_eps, eps, ref_condition="latent_bridge_correct", task_ids=seen_ids
            )
            if key != "libero_goal_gen_v1"
            else None
        )
        vs_full_para = (
            paired_exact_mcnemar_and_bootstrap(
                genv1_eps, eps, ref_condition="latent_bridge_paraphrase", task_ids=seen_ids
            )
            if key != "libero_goal_gen_v1"
            else None
        )
        ablation_rows.append(
            {
                "key": key,
                "label": label,
                "status": "COMPLETED",
                "paraphrase_cache": has_para,
                "weight_ortho": w_ortho,
                "geometry_preserve_weight": w_geom,
                "oracle_distill_weight": w_ora,
                "seen_correct": _rate_entry(_subset(eps, "latent_bridge_correct", seen_ids)),
                "paraphrase_seen": _rate_entry(_subset(eps, "latent_bridge_paraphrase", seen_ids)),
                "swapped_seen": _rate_entry(_subset(eps, "latent_bridge_swapped", seen_ids)),
                "learned_null_seen": _rate_entry(_subset(eps, "learned_null", seen_ids)),
                "vs_baseline_seen": vs_base_seen,
                "vs_baseline_para": vs_base_para,
                "vs_genv1_seen": vs_full_seen,
                "vs_genv1_para": vs_full_para,
            }
        )
    _apply_holm_to_family([r.get("vs_baseline_seen") for r in ablation_rows])
    _apply_holm_to_family([r.get("vs_baseline_para") for r in ablation_rows])
    _apply_holm_to_family([r.get("vs_genv1_seen") for r in ablation_rows])
    _apply_holm_to_family([r.get("vs_genv1_para") for r in ablation_rows])

    return {
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "outputs_root": str(outputs_root),
        "section1_reproducibility_and_audit": {
            "reproducibility_manifest": repro_manifest,
            "live_episode_accounting": live_accounting,
            "forensic_audit": forensic_audit,
        },
        "section2_cuda_profiling": cuda_summary,
        "section3_hybrid_ood_router": {
            "pure_references": pure_refs,
            "variants": router_rows,
        },
        "section4_pareto_edge_hero": pareto_rows,
        "section5_libero_spatial": spatial_section,
        "section6_genv1_disentanglement": ablation_rows,
    }


def format_day2_markdown(report: Mapping[str, Any]) -> str:
    """Render the 6-section ICML/TMLR Day-2 report in GitHub-Flavored Markdown."""
    lines: list[str] = [
        "# ICML/TMLR Day-2 Final Consolidated Report",
        "",
        f"Generated (UTC): `{report['generated_at_utc']}`",
        "",
        "> Statistical note: All rate CIs are **95% Wilson score CIs**. All paired comparisons "
        "report **Paired Bootstrap 95% CIs** (`B=2000`), **Exact Two-Sided McNemar p-values** "
        "(exact scientific notation when `< 1e-4`, never `p=0`), and "
        "**Holm–Bonferroni family-adjusted p-values**.",
        "",
    ]

    # ================= SECTION 1 =================
    s1 = report["section1_reproducibility_and_audit"]
    repro = s1.get("reproducibility_manifest") or {}
    acct = s1.get("live_episode_accounting") or {}
    audit = s1.get("forensic_audit") or {}

    lines.extend(
        ["## Section 1: Reproducibility Manifest, Episode Accounting & Forensic Audit", ""]
    )
    if repro:
        hw = repro.get("hardware") or {}
        sw = repro.get("software") or {}
        git = repro.get("git") or {}
        drv = hw.get("nvidia_driver", "—")
        cuda_rt = hw.get("cuda_runtime", "—")
        trf = sw.get("transformers", "—")
        lr_v = sw.get("lerobot", "—")
        lib_v = sw.get("libero", "—")
        lines.extend(
            [
                "### Environment & Git Reproducibility Manifest",
                "",
                "| Field | Value |",
                "| --- | --- |",
                f"| GPU | `{hw.get('gpu_name', '—')}` (`{hw.get('compute_capability', '—')}`) |",
                f"| NVIDIA Driver / CUDA Runtime | `{drv}` / `{cuda_rt}` |",
                f"| Python / PyTorch | `{sw.get('python', '—')}` / `{sw.get('torch', '—')}` |",
                f"| Transformers / LeRobot / LIBERO | `{trf}` / `{lr_v}` / `{lib_v}` |",
                f"| Git Commit (Dirty) | `{git.get('commit_short', '—')}` "
                f"(`dirty={git.get('dirty', '—')}`) |",
                "",
            ]
        )
    else:
        lines.append(
            "_Reproducibility manifest pending (run Track A `profile_cuda_and_audit.py`)._"
        )
        lines.append("")

    tot_ep_cnt = acct.get("total_closed_loop_episodes", 0)
    tot_run_cnt = acct.get("total_completed_experiments", 0)
    lines.extend(
        [
            f"### Total Closed-Loop Episode Accounting (`{tot_ep_cnt}` episodes across "
            f"`{tot_run_cnt}` completed runs)",
            "",
            "| Experiment | Suite | Status | Episodes | Conditions | Tasks | Seeds |",
            "| --- | --- | --- | ---: | ---: | ---: | ---: |",
        ]
    )
    for row in acct.get("experiments", []):
        lines.append(
            f"| `{row['experiment']}` | `{row.get('task_suite', 'libero_goal')}` | "
            f"{row['status']} | {row.get('num_episodes', 0)} | "
            f"{row.get('num_conditions', '—')} | {row.get('num_tasks', '—')} | "
            f"{row.get('num_seeds', '—')} |"
        )
    lines.append("")

    lines.extend(["### Forensic Audit of Prior Results", ""])
    if audit:
        ln = audit.get("learned_null_genv1_audit") or {}
        if ln.get("available"):
            lines.append(
                f"- **`libero_goal_gen_v1` `learned_null` audit:** "
                f"Seen `{ln['seen_success_count']}/{ln['seen_total']}`, "
                f"Held-out `{ln['held_out_success_count']}/{ln['held_out_total']}`."
            )
            for ep in ln.get("seen_success_episodes", []) + ln.get("held_out_success_episodes", []):
                lines.append(
                    f"  - Task `{ep['task_id']}` ({ep.get('split_group')}), seed `{ep['seed']}`, "
                    f"steps `{ep['steps']}`"
                )
            lines.append(f"  - Interpretation: {ln.get('interpretation', '')}")
        tc = audit.get("text_comm_held_out_reconciliation") or {}
        if tc.get("available"):
            lines.append(
                f"- **`text_comm` held-out `[8, 9]` reconciliation:** "
                f"`libero_goal_10tasks_10seeds` = `{tc['baseline_held_out_success']}` vs "
                f"`libero_goal_gen_v1_refresh_curve` = `{tc['refresh_curve_held_out_success']}` "
                f"(`{tc['num_discordant_episodes']}` discordant episodes):"
            )
            for diff in tc.get("discordant_episodes", []):
                b_steps = diff["baseline_steps"]
                r_steps = diff["refresh_curve_steps"]
                b_txt = diff["baseline_generated_text_t0"]
                r_txt = diff["refresh_curve_generated_text_t0"]
                lines.append(
                    f"  - Task `{diff['task_id']}` seed `{diff['seed']}`: "
                    f"baseline=`{diff['baseline_success']}` (steps={b_steps}, t0=`{b_txt}`) vs "
                    f"refresh_curve=`{diff['refresh_curve_success']}` "
                    f"(steps={r_steps}, t0=`{r_txt}`)"
                )
            lines.append(f"  - Interpretation: {tc.get('interpretation', '')}")
    else:
        lines.append("_Forensic audit pending (run Track A `profile_cuda_and_audit.py`)._")
    lines.append("")

    # ================= SECTION 2 =================
    lines.extend(
        [
            "## Section 2: Synchronized CUDA Event Latency, VRAM & Bridge Params/FLOPs (Track A)",
            "",
        ]
    )
    cuda = report.get("section2_cuda_profiling")
    if not cuda:
        lines.append("_Status: `NOT_RUN` (run Track A `profile_cuda_and_audit.py` to populate)._")
        lines.append("")
    else:
        lines.extend(
            [
                f"Warmup: `{cuda.get('warmup_iters')}` discarded iterations; Timed: "
                f"`{cuda.get('timed_iters')}` steady-state iterations (`torch.cuda.Event` + "
                f"`torch.cuda.synchronize()`; seq_len=`{cuda.get('measured_seq_len')}`).",
                "",
                "### Co-Resident Latency (`mean ± std / median (IQR) / P95 / P99` ms) & Memory",
                "",
                "| Profile | Layers | `slow_prefill` (ms) | `bridge_proj` (ms) | "
                "`fast_chunk` (ms) | `text_comm` (ms) | Peak Alloc VRAM (MiB/GiB) | "
                "Peak Res VRAM (MiB/GiB) | Peak RAM (MiB) |",
                "| --- | ---: | --- | --- | --- | --- | --- | --- | ---: |",
            ]
        )
        cores = cuda.get("coresident") or {}
        for pk in ("qwen8b_full", "qwen8b_early_exit", "qwen4b_full", "qwen4b_early_exit"):
            item = cores.get(pk)
            if not item:
                continue
            st = item.get("stats") or {}
            mem = item.get("memory") or {}
            alloc_str = f"{mem.get('peak_allocated_mb', '—')} / {mem.get('peak_allocated_gb', '—')}"
            res_str = f"{mem.get('peak_reserved_mb', '—')} / {mem.get('peak_reserved_gb', '—')}"
            lines.append(
                "| "
                + " | ".join(
                    [
                        f"`{pk}`",
                        str(item.get("active_decoder_layers", "—")),
                        _fmt_cuda_stats(st.get("slow_prefill_ms")),
                        _fmt_cuda_stats(st.get("bridge_proj_ms")),
                        _fmt_cuda_stats(st.get("fast_chunk_ms")),
                        _fmt_cuda_stats(st.get("text_comm_ms")),
                        alloc_str,
                        res_str,
                        str(mem.get("peak_host_ram_mb", "—")),
                    ]
                )
                + " |"
            )

        savings = cuda.get("early_exit_savings") or {}
        if savings:
            lines.extend(["", "### Physical Early-Exit Savings Summary", ""])
            for tag, sv in savings.items():
                lines.append(
                    f"- **`{tag}`:** Peak allocated VRAM `{sv['full_peak_allocated_mb']} MiB` -> "
                    f"`{sv['early_exit_peak_allocated_mb']} MiB` "
                    f"(**-{sv['allocated_saved_mb']} MiB / -{sv['allocated_saved_pct']}%**); "
                    f"slow prefill speedup: **{sv.get('slow_prefill_speedup_x')}x**."
                )

        bridges = cuda.get("bridges") or {}
        if bridges:
            lines.extend(
                [
                    "",
                    "### Bridge-Only Compute, Params, FLOPs & Synchronized CUDA Latency",
                    "",
                    "| Bridge Variant | Params (M) | MACs (GMACs) | FLOPs (GFLOPs) | "
                    "Payload (KiB / SI KB) | Latency `mean±std / med (IQR) / P95 / P99` (ms) |",
                    "| --- | ---: | ---: | ---: | --- | --- |",
                ]
            )
            for bname, binfo in bridges.items():
                p_m = binfo["trainable_params_m"]
                p_n = binfo["trainable_params"]
                lines.append(
                    f"| `{bname}` | {p_m:.3f}M (`{p_n:,}`) | "
                    f"{binfo['gmacs']:.4f} | {binfo['gflops']:.4f} | "
                    f"{binfo['payload_kib']:.2f} / {binfo['payload_kb_si']:.2f} | "
                    f"{_fmt_cuda_stats(binfo.get('latency_ms'))} |"
                )
        lines.append("")

    # ================= SECTION 3 =================
    s3 = report["section3_hybrid_ood_router"]
    prefs = s3["pure_references"]
    pl_g = _fmt_rate(prefs["pure_latent_genv1_global"], show_ci=True)
    pl_s = _fmt_rate(prefs["pure_latent_genv1_seen"])
    pl_h = _fmt_rate(prefs["pure_latent_genv1_held_out"])
    pt_g = _fmt_rate(prefs["pure_text_8b_global"], show_ci=True)
    pt_s = _fmt_rate(prefs["pure_text_8b_seen"])
    pt_h = _fmt_rate(prefs["pure_text_8b_held_out"])
    lines.extend(
        [
            "## Section 3: Zero-Leakage Hybrid OOD Router Results (Track B)",
            "",
            f"- **Pure Latent (`gen_v1` 8B) reference:** Global `[0..9]` = {pl_g} "
            f"(Seen = {pl_s}, Held-out = {pl_h})",
            f"- **Pure Text (`text_comm` 8B) reference:** Global `[0..9]` = {pt_g} "
            f"(Seen = {pt_s}, Held-out = {pt_h})",
            "",
            "| Variant | Status | Global `[0..9]` (95% CI) | Seen `[0..7]` | Held-out `[8,9]` | "
            "Paraphrase `[0..7]` | AUROC (Seen) | AUROC (Para) | TPR (Held->Text) | "
            "FPR (Seen->Text) | FPR (Para->Text) |",
            "| --- | --- | --- | --- | --- | --- | ---: | ---: | ---: | ---: | ---: |",
        ]
    )
    for row in s3["variants"]:
        if row["status"] != "COMPLETED":
            lines.append(
                f"| `{row['key']}` | {row['status']} | — | — | — | — | — | — | — | — | — |"
            )
            continue
        ood = row.get("ood_summary") or {}
        auroc_s = ood.get("ood_auroc_seen_vs_heldout")
        auroc_p = ood.get("ood_auroc_paraphrase_vs_heldout")
        tpr = ood.get("tpr_held_out_to_text")
        fpr_s = ood.get("fpr_seen_to_text")
        fpr_p = ood.get("fpr_paraphrase_to_text")
        lines.append(
            "| "
            + " | ".join(
                [
                    f"`{row['key']}`",
                    row["status"],
                    _fmt_rate(row.get("global_0_9"), show_ci=True),
                    _fmt_rate(row.get("seen_0_7")),
                    _fmt_rate(row.get("held_out_8_9")),
                    _fmt_rate(row.get("paraphrase_0_7")),
                    f"{auroc_s:.4f}" if auroc_s is not None else "—",
                    f"{auroc_p:.4f}" if auroc_p is not None else "—",
                    f"{tpr*100:.1f}%" if tpr is not None else "—",
                    f"{fpr_s*100:.1f}%" if fpr_s is not None else "—",
                    f"{fpr_p*100:.1f}%" if fpr_p is not None else "—",
                ]
            )
            + " |"
        )
        lines.append("")
        vs_lat_str = _fmt_paired_with_holm(row.get("vs_pure_latent_global"))
        vs_txt_str = _fmt_paired_with_holm(row.get("vs_pure_text_global"))
        lines.append(f"  - Global `[0..9]` vs Pure Latent: {vs_lat_str}")
        lines.append(f"  - Global `[0..9]` vs Pure Text: {vs_txt_str}")
        sens = ood.get("offline_quantile_sensitivity") or {}
        if sens:
            sens_parts = [
                f"`{qk}` (tau={sv['tau']:.4f}): TPR={sv['tpr_held_out_to_text']*100:.1f}%, "
                f"FPR_seen={sv['fpr_seen_to_text']*100:.1f}%, "
                f"FPR_para={sv['fpr_paraphrase_to_text']*100:.1f}%"
                for qk, sv in sorted(sens.items())
                if sv.get("tpr_held_out_to_text") is not None
            ]
            if sens_parts:
                lines.append("  - Offline quantile sensitivity: " + "; ".join(sens_parts))
    lines.append("")

    # ================= SECTION 4 =================
    lines.extend(
        [
            '## Section 4: Pareto Frontier "Pareto 4B Early-Exit" Matrix (Track C)',
            "",
            "| Variant | Status | Sender | Bridge | K | Layers | Payload (KiB) | "
            "Seen `[0..7]` (95% CI) | Paraphrase `[0..7]` (95% CI) | Swapped | Null | "
            "Seen vs `gen_v1` (Boot CI / McNemar / Holm) |",
            "| --- | --- | --- | --- | ---: | --- | ---: | --- | --- | --- | --- | --- |",
        ]
    )
    for row in report["section4_pareto_edge_hero"]:
        if row["status"] != "COMPLETED":
            lines.append(
                f"| {row['label']} | {row['status']} | {row['sender']} | {row['bridge_type']} | "
                f"{row['num_latents']} | {row['layer_mode']} | {row['payload_kib']:.2f} | "
                "— | — | — | — | — |"
            )
            continue
        lines.append(
            "| "
            + " | ".join(
                [
                    row["label"],
                    row["status"],
                    row["sender"],
                    row["bridge_type"],
                    str(row["num_latents"]),
                    row["layer_mode"],
                    f"{row['payload_kib']:.2f}",
                    _fmt_rate(row.get("seen_correct"), show_ci=True),
                    _fmt_rate(row.get("paraphrase_seen"), show_ci=True),
                    _fmt_rate(row.get("swapped_seen")),
                    _fmt_rate(row.get("learned_null_seen")),
                    _fmt_paired_with_holm(row.get("vs_genv1_seen")),
                ]
            )
            + " |"
        )
    lines.append("")

    # ================= SECTION 5 =================
    s5 = report["section5_libero_spatial"]
    lines.extend(
        [
            "## Section 5: 2nd Complete Closed-Loop Suite — `LIBERO-Spatial` (Track D)",
            "",
            f"Status: Cross-Attention K=32 = `{s5['xattn_status']}`, "
            f"MLP-Pool K=4 = `{s5['mlp_k4_status']}`.",
            "",
        ]
    )
    if s5["conditions"]:
        lines.extend(
            [
                "| Experiment | Condition | Seen `[0..7]` (95% CI) | Held-out `[8,9]` (95% CI) |",
                "| --- | --- | --- | --- |",
            ]
        )
        for item in s5["conditions"]:
            lines.append(
                f"| `{item['experiment']}` | {item['label']} | "
                f"{_fmt_rate(item['seen'], show_ci=True)} | "
                f"{_fmt_rate(item['held_out'], show_ci=True)} |"
            )
        if s5["paired_tests"]:
            lines.extend(
                [
                    "",
                    "### `LIBERO-Spatial` Paired Exact McNemar, Holm–Bonferroni & Bootstrap Tests",
                    "",
                ]
            )
            for tname, tstat in s5["paired_tests"].items():
                lines.append(f"- `{tname}`: {_fmt_paired_with_holm(tstat)}")
    else:
        lines.append("_Pending Track D execution._")
    lines.append("")

    # ================= SECTION 6 =================
    lines.extend(
        [
            "## Section 6: Disentangling the 3 Ingredients of `gen_v1` (Track E)",
            "",
            "| Variant | Status | Para Cache | `w_ortho` | `w_geom` | `w_oracle` | "
            "Seen `[0..7]` (95% CI) | Paraphrase `[0..7]` (95% CI) | Swapped | Null | "
            "Paraphrase vs Baseline (Boot CI / McNemar / Holm) |",
            "| --- | --- | --- | ---: | ---: | ---: | --- | --- | --- | --- | --- |",
        ]
    )
    for row in report["section6_genv1_disentanglement"]:
        if row["status"] != "COMPLETED":
            lines.append(
                f"| {row['label']} | {row['status']} | {row['paraphrase_cache']} | "
                f"{row['weight_ortho']} | {row['geometry_preserve_weight']} | "
                f"{row['oracle_distill_weight']} | — | — | — | — | — |"
            )
            continue
        lines.append(
            "| "
            + " | ".join(
                [
                    row["label"],
                    row["status"],
                    row["paraphrase_cache"],
                    row["weight_ortho"],
                    row["geometry_preserve_weight"],
                    row["oracle_distill_weight"],
                    _fmt_rate(row.get("seen_correct"), show_ci=True),
                    _fmt_rate(row.get("paraphrase_seen"), show_ci=True),
                    _fmt_rate(row.get("swapped_seen")),
                    _fmt_rate(row.get("learned_null_seen")),
                    _fmt_paired_with_holm(row.get("vs_baseline_para")),
                ]
            )
            + " |"
        )
    lines.append("")
    return "\n".join(lines)


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Generate consolidated ICML/TMLR Day-2 final report (.md and .json)."
    )
    parser.add_argument("--outputs-root", default="outputs")
    parser.add_argument("--day2-dir", default="outputs/icml_day2")
    parser.add_argument("--logs-root", default="logs")
    parser.add_argument("--report-md", default="outputs/icml_day2_final_report.md")
    parser.add_argument("--report-json", default="outputs/icml_day2_final_report.json")
    args = parser.parse_args(argv)

    report = build_day2_report(
        Path(args.outputs_root),
        day2_dir=Path(args.day2_dir),
        logs_root=Path(args.logs_root),
    )
    md_text = format_day2_markdown(report)

    md_path = Path(args.report_md)
    json_path = Path(args.report_json)
    md_path.parent.mkdir(parents=True, exist_ok=True)
    json_path.parent.mkdir(parents=True, exist_ok=True)

    md_tmp = md_path.with_suffix(".md.tmp")
    md_tmp.write_text(md_text, encoding="utf-8")
    md_tmp.replace(md_path)

    json_tmp = json_path.with_suffix(".json.tmp")
    json_tmp.write_text(json.dumps(report, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    json_tmp.replace(json_path)

    print(f"Wrote {md_path} and {json_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
