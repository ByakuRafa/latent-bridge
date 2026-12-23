#!/usr/bin/env python3
"""CPU-only Source-of-Truth Auditor for the LatentBridge IEEEtran manuscript.

Strictly read-only with respect to src/, configs/, checkpoints/, cache/, and outputs/.
Generates:
  - docs/paper/FACTS_AND_SPECS.md
  - docs/paper/audit_facts.json
"""

from __future__ import annotations

import json
import math
import re
import time
from collections import Counter, defaultdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import torch
import yaml
from scipy import stats
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score
from sklearn.preprocessing import StandardScaler

REPO_ROOT = Path(__file__).resolve().parents[2]
SRC_ROOT = REPO_ROOT / "engine" / "latent_bridge"
CONFIGS_ROOT = REPO_ROOT / "benchmarks" / "configs" / "experiments"
OUTPUTS_ROOT = REPO_ROOT / "outputs"
CHECKPOINTS_ROOT = REPO_ROOT / "checkpoints"
CACHE_ROOT = REPO_ROOT / "cache"
DOCS_PAPER = REPO_ROOT / "docs" / "paper"

BOOT_B = 10_000
BOOT_SEED = 20261218


# ---------------------------------------------------------------------------
# Statistical helpers (Wilson CI, Exact McNemar, Paired Bootstrap, TOST, Power)
# ---------------------------------------------------------------------------
def wilson_ci(k: int, n: int, z: float = 1.959963984540054) -> tuple[float, float]:
    if n <= 0:
        return (0.0, 0.0)
    p = k / n
    z2 = z * z
    denom = 1.0 + z2 / n
    center = (p + z2 / (2.0 * n)) / denom
    half = (z * math.sqrt((p * (1.0 - p) + z2 / (4.0 * n)) / n)) / denom
    return (max(0.0, center - half), min(1.0, center + half))


def exact_mcnemar_p(n_pos: int, n_neg: int) -> float:
    disc = n_pos + n_neg
    if disc == 0:
        return 1.0
    return float(stats.binomtest(min(n_pos, n_neg), n=disc, p=0.5, alternative="two-sided").pvalue)


def paired_outcomes(
    ref_eps: list[dict[str, Any]], cand_eps: list[dict[str, Any]]
) -> tuple[np.ndarray, np.ndarray, list[tuple[int, int]]]:
    ref_map = {(int(e["task_id"]), int(e["seed"])): int(bool(e["success"])) for e in ref_eps}
    cand_map = {(int(e["task_id"]), int(e["seed"])): int(bool(e["success"])) for e in cand_eps}
    keys = sorted(set(ref_map) & set(cand_map))
    r = np.array([ref_map[k] for k in keys], dtype=int)
    c = np.array([cand_map[k] for k in keys], dtype=int)
    return r, c, keys


def tango_paired_noninferiority_z(n: int, n_pos: int, n_neg: int, margin: float) -> tuple[float, float]:
    """Tango (1998) score test for paired binary non-inferiority: H0: (p_cand - p_ref) <= -margin.

    Here diff = (n_pos - n_neg) / n, and margin > 0 is the non-inferiority bound (in proportion units).
    Returns (z_stat, one_sided_p_value).
    """
    # Solve constrained MLE for q21 under H0: p1 - p2 = -margin  (equivalently p2 - p1 = +margin)
    # Using Tango (1998) quadratic formula for paired proportions.
    delta0 = -abs(margin)  # H0: p_cand - p_ref = delta0
    # Let p10 = n_pos / n (cand=1, ref=0), p01 = n_neg / n (cand=0, ref=1).
    # Under H0: pi10 - pi01 = delta0 => pi10 = pi01 + delta0.
    # Tango's score statistic: Z = (p10 - p01 - delta0) / sqrt((2 * pi01_hat + delta0 * (1 - delta0)) / n)
    p10 = n_pos / n
    p01 = n_neg / n
    # Exact constrained MLE via closed form from Tango (1998):
    # Log-likelihood in x = pi01 (with pi10 = x + delta0, pi_concordant = 1 - 2x - delta0):
    # L(x) = n_pos * log(x + delta0) + n_neg * log(x) + (n - n_pos - n_neg) * log(1 - 2x - delta0)
    # Exact quadratic from dL/dx = 0:
    # n_pos/(x + d) + n_neg/x - 2*n_c/(1 - d - 2x) = 0, where d = delta0, n_c = n - n_pos - n_neg
    d = delta0
    # Multiply by x*(x+d)*(1-d-2x):
    # n_pos*x*(1-d-2x) + n_neg*(x+d)*(1-d-2x) - 2*n_c*x*(x+d) = 0
    # Coeff of x^2: -2*n_pos - 2*n_neg - 2*n_c = -2*n
    # Coeff of x^1: n_pos*(1-d) + n_neg*(1-d) - 2*n_neg*d - 2*n_c*d
    #             = (n_pos + n_neg)*(1-d) - 2*d*(n_neg + n_c)
    #             = (n_pos + n_neg)*(1-d) - 2*d*(n - n_pos)
    # Coeff of x^0: n_neg*d*(1-d)
    # Divide by -1 => 2*n*x^2 + B_q*x + C_q = 0
    A_q = 2.0 * n
    B_q = -((n_pos + n_neg) * (1.0 - d) - 2.0 * d * (n - n_pos))
    C_q = -n_neg * d * (1.0 - d)
    disc_q = max(0.0, B_q * B_q - 4.0 * A_q * C_q)
    # Valid root lies in [max(0, -d), (1 - d)/2]
    lo_x = max(0.0, -d)
    hi_x = (1.0 - d) / 2.0
    r1 = (-B_q + math.sqrt(disc_q)) / (2.0 * A_q)
    r2 = (-B_q - math.sqrt(disc_q)) / (2.0 * A_q)
    q01 = r1 if (lo_x - 1e-12 <= r1 <= hi_x + 1e-12) else r2
    q01 = min(max(q01, lo_x + 1e-12), hi_x - 1e-12)
    var_h0 = max(1e-12, (2.0 * q01 + d * (1.0 - d)) / n)
    z = (p10 - p01 - d) / math.sqrt(var_h0)
    p_one = float(stats.norm.sf(z))
    return float(z), p_one


def paired_tost_and_ni(
    r: np.ndarray, c: np.ndarray, rng: np.random.Generator, alpha: float = 0.05
) -> dict[str, Any]:
    n = len(r)
    diff_vec = c - r  # +1 fixed, -1 broken, 0 concordant
    n_pos = int((diff_vec == 1).sum())
    n_neg = int((diff_vec == -1).sum())
    delta = float(diff_vec.mean())
    p_mcnemar = exact_mcnemar_p(n_pos, n_neg)

    # Paired bootstrap (B=10,000)
    idx = rng.integers(0, n, size=(BOOT_B, n))
    boot_deltas = diff_vec[idx].mean(axis=1)
    ci95 = (float(np.quantile(boot_deltas, 0.025)), float(np.quantile(boot_deltas, 0.975)))
    ci90 = (float(np.quantile(boot_deltas, 0.05)), float(np.quantile(boot_deltas, 0.95)))

    # Wald paired SE
    se_wald = math.sqrt(max(1e-12, ((n_pos + n_neg) / n - delta * delta) / n))
    z_crit = float(stats.norm.ppf(1.0 - alpha))

    # Tango non-inferiority p-values at standard margins (5, 10, 15, 20 pp)
    margins_report: dict[str, Any] = {}
    for m_pp in (5, 10, 15, 20):
        m = m_pp / 100.0
        z_ni, p_ni = tango_paired_noninferiority_z(n, n_pos, n_neg, m)
        # Upper one-sided test for TOST (H0: p_cand - p_ref >= +m) is symmetric by swapping r and c
        z_up, p_up = tango_paired_noninferiority_z(n, n_neg, n_pos, m)
        p_tost = max(p_ni, p_up)
        # Wald TOST
        p_wald_lo = float(stats.norm.sf((delta + m) / se_wald))
        p_wald_hi = float(stats.norm.sf((m - delta) / se_wald))
        margins_report[f"{m_pp}pp"] = {
            "tango_ni_p": round(p_ni, 6),
            "tango_tost_p": round(p_tost, 6),
            "wald_ni_p": round(p_wald_lo, 6),
            "wald_tost_p": round(max(p_wald_lo, p_wald_hi), 6),
            "boot_ni_pass": bool(ci90[0] > -m),
            "boot_tost_pass": bool(ci90[0] > -m and ci90[1] < m),
        }

    # Minimum non-inferiority margin Delta_min (Tango score & Bootstrap 90% CI lower bound)
    # Binary search for smallest m in (0, 0.99) such that tango_ni_p < alpha
    def _find_min_margin(test_fn) -> float:
        lo, hi = 0.0005, 0.95
        for _ in range(40):
            mid = 0.5 * (lo + hi)
            if test_fn(mid) < alpha:
                hi = mid
            else:
                lo = mid
        return hi

    min_ni_tango = _find_min_margin(lambda m: tango_paired_noninferiority_z(n, n_pos, n_neg, m)[1])
    min_tost_tango = _find_min_margin(
        lambda m: max(
            tango_paired_noninferiority_z(n, n_pos, n_neg, m)[1],
            tango_paired_noninferiority_z(n, n_neg, n_pos, m)[1],
        )
    )
    min_ni_boot = max(0.0, -ci90[0])
    min_tost_boot = max(abs(ci90[0]), abs(ci90[1]))
    min_ni_wald = max(0.0, -(delta - z_crit * se_wald))
    min_tost_wald = abs(delta) + z_crit * se_wald

    return {
        "n_pairs": n,
        "ref_k": int(r.sum()),
        "cand_k": int(c.sum()),
        "ref_rate_pct": round(100.0 * float(r.mean()), 2),
        "cand_rate_pct": round(100.0 * float(c.mean()), 2),
        "delta_pp": round(100.0 * delta, 2),
        "n_fixed": n_pos,
        "n_broken": n_neg,
        "p_disc": round((n_pos + n_neg) / n, 4),
        "mcnemar_p": p_mcnemar,
        "boot_ci95_pp": [round(100.0 * ci95[0], 2), round(100.0 * ci95[1], 2)],
        "boot_ci90_pp": [round(100.0 * ci90[0], 2), round(100.0 * ci90[1], 2)],
        "wald_se_pp": round(100.0 * se_wald, 2),
        "min_ni_margin_tango_pp": round(100.0 * min_ni_tango, 2),
        "min_tost_margin_tango_pp": round(100.0 * min_tost_tango, 2),
        "min_ni_margin_boot_pp": round(100.0 * min_ni_boot, 2),
        "min_tost_margin_boot_pp": round(100.0 * min_tost_boot, 2),
        "min_ni_margin_wald_pp": round(100.0 * min_ni_wald, 2),
        "min_tost_margin_wald_pp": round(100.0 * min_tost_wald, 2),
        "margins": margins_report,
    }


def mcnemar_exact_power(n: int, delta: float, p_disc: float, alpha: float = 0.05) -> float:
    """Exact unconditional power of two-sided McNemar test for sample size n,
    true difference delta = p10 - p01, and total discordant probability p_disc = p10 + p01.
    """
    if p_disc < abs(delta) or p_disc <= 0.0:
        return float("nan")
    p10 = 0.5 * (p_disc + delta)
    q = p10 / p_disc  # conditional P(n10 | n10 + n01 = m)
    power = 0.0
    # Sum over total discordant count m ~ Binomial(n, p_disc)
    m_vals = np.arange(1, n + 1)
    pmf_m = stats.binom.pmf(m_vals, n, p_disc)
    for m, pm in zip(m_vals, pmf_m):
        if pm < 1e-12:
            continue
        # Conditional rejection region for exact two-sided McNemar at level alpha
        # Find k_lo, k_hi such that binomtest(k, m, 0.5) <= alpha
        k_vals = np.arange(0, m + 1)
        # Two-sided exact binomial p-value for symmetric p=0.5: 2 * min(CDF(k), SF(k-1))
        tail = np.minimum(stats.binom.cdf(k_vals, m, 0.5), stats.binom.sf(k_vals - 1, m, 0.5))
        pvals = np.minimum(1.0, 2.0 * tail)
        rej = pvals <= alpha
        if np.any(rej):
            power += float(pm * stats.binom.pmf(k_vals[rej], m, q).sum())
    return float(power)


def compute_power_table(n: int = 80, alpha: float = 0.05) -> list[dict[str, Any]]:
    rows = []
    for p_disc in (0.10, 0.15, 0.20, 0.25):
        row: dict[str, Any] = {"n": n, "p_disc": p_disc, "power_by_delta_pp": {}}
        for d_pp in (5, 10, 15, 20):
            d = d_pp / 100.0
            pw = mcnemar_exact_power(n, d, p_disc, alpha=alpha)
            row["power_by_delta_pp"][f"{d_pp}pp"] = None if math.isnan(pw) else round(100.0 * pw, 1)
        # MDE for 80% power
        lo, hi = 0.005, min(p_disc - 1e-5, 0.90)
        if mcnemar_exact_power(n, hi, p_disc, alpha=alpha) < 0.80:
            mde80 = None
        else:
            for _ in range(24):
                mid = 0.5 * (lo + hi)
                if mcnemar_exact_power(n, mid, p_disc, alpha=alpha) >= 0.80:
                    hi = mid
                else:
                    lo = mid
            mde80 = round(100.0 * hi, 2)
        row["mde_80pct_power_pp"] = mde80
        rows.append(row)
    return rows


# ---------------------------------------------------------------------------
# 1. Source, Config & Checkpoint Inspection
# ---------------------------------------------------------------------------
def inspect_checkpoints() -> dict[str, Any]:
    out: dict[str, Any] = {}
    for ckpt_dir in sorted(CHECKPOINTS_ROOT.iterdir()):
        if not ckpt_dir.is_dir():
            continue
        pts = sorted(ckpt_dir.glob("best_bridge*.pt"))
        if not pts:
            continue
        pt_path = pts[0]
        manifest_path = Path(str(pt_path) + ".manifest.json")
        manifest = json.loads(manifest_path.read_text()) if manifest_path.is_file() else {}
        payload = torch.load(pt_path, map_location="cpu", weights_only=False)
        sd = payload.get("bridge_state_dict", {})
        bc = manifest.get("bridge_config", {})
        is_mlp = any(k.startswith("pool_mlp.") for k in sd) or bc.get("bridge_type") == "mlp_pool"
        total_params = sum(int(t.numel()) for t in sd.values())
        gamma_val = float(sd["gamma"].item()) if "gamma" in sd else None
        lw = None
        if "layer_logits" in sd:
            w = torch.softmax(sd["layer_logits"].float(), dim=0)
            lw = [round(float(x), 4) for x in w.tolist()]
        shapes = {k: list(t.shape) for k, t in sd.items()}
        out[ckpt_dir.name] = {
            "checkpoint_file": str(pt_path.relative_to(REPO_ROOT)),
            "bridge_type": "mlp_pool" if is_mlp else "cross_attention",
            "total_params": total_params,
            "d_in": int(bc.get("d_in", sd["in_norm.weight"].shape[0])) if "in_norm.weight" in sd else None,
            "d_bottleneck": int(bc.get("d_bottleneck", sd["in_proj.weight"].shape[0])) if "in_proj.weight" in sd else None,
            "d_out": int(bc.get("d_out", 960)),
            "num_latents": int(bc.get("num_latents", sd["queries"].shape[1] if "queries" in sd else sd["pool_mlp.4.weight"].shape[0] // 960)),
            "layer_mode": bc.get("layer_mode", "dual"),
            "extracted_layers": manifest.get("extracted_layers"),
            "sender_model_id": manifest.get("sender_model_id"),
            "receiver_model_id": manifest.get("receiver_model_id"),
            "alpha": round(float(payload["alpha"]), 6) if payload.get("alpha") is not None else None,
            "alpha_logit": round(float(payload["alpha_logit"]), 6) if payload.get("alpha_logit") is not None else None,
            "gamma": round(gamma_val, 6) if gamma_val is not None else None,
            "layer_weights_softmax": lw,
            "epoch": payload.get("epoch"),
            "global_step": payload.get("global_step"),
            "best_metric": round(float(payload["best_metric"]), 6) if payload.get("best_metric") is not None else None,
            "split_fingerprint": manifest.get("split_fingerprint"),
            "git_commit": manifest.get("git_commit"),
            "state_dict_shapes": shapes,
        }
    return out


def inspect_configs_and_manifests() -> dict[str, Any]:
    yamls: dict[str, Any] = {}
    for yp in sorted(CONFIGS_ROOT.glob("*.yaml")):
        yamls[yp.name] = yaml.safe_load(yp.read_text(encoding="utf-8"))

    train_manifests: dict[str, Any] = {}
    for mp in sorted(OUTPUTS_ROOT.glob("*/train_bridge_run_manifest.json")):
        train_manifests[mp.parent.name] = json.loads(mp.read_text(encoding="utf-8"))

    return {"experiment_yamls": yamls, "train_manifests": train_manifests}


def inspect_source_verbatim() -> dict[str, Any]:
    # Extract verbatim snippets / constants from src/
    qwen_src = (SRC_ROOT / "agents" / "qwen3_sender.py").read_text(encoding="utf-8")
    smolvla_src = (SRC_ROOT / "agents" / "smolvla_wrapper.py").read_text(encoding="utf-8")
    flow_src = (SRC_ROOT / "training" / "flow_calibration.py").read_text(encoding="utf-8")
    libero_eval_src = (SRC_ROOT / "evaluation" / "libero.py").read_text(encoding="utf-8")

    # Parse DEFAULT_LIBERO_SYSTEM_PROMPT
    m_sys = re.search(r"DEFAULT_LIBERO_SYSTEM_PROMPT\s*=\s*\((.*?)\)", qwen_src, re.S)
    sys_prompt = ""
    if m_sys:
        sys_prompt = "".join(re.findall(r'"([^"]*)"', m_sys.group(1)))

    # Parse format_text_comm_prompt + generate_text_comm signature/body
    m_tc_fmt = re.search(r"def format_text_comm_prompt.*?(?=\n    @torch\.inference_mode)", qwen_src, re.S)
    m_tc_gen = re.search(r"def generate_text_comm.*", qwen_src, re.S)

    # Parse compute_calibration_losses + val_score
    m_loss = re.search(r"def compute_calibration_losses.*?(?=\n\ndef _build_balanced)", flow_src, re.S)
    m_val = re.search(r"val_score\s*=\s*\((.*?)\)", flow_src, re.S)

    # Parse robosuite thresholds
    m_probe = re.search(r"if probe_coverage > 0\.0:(.*?)(?=\n    return \{)", libero_eval_src, re.S)
    m_bddl = re.search(r"def check_swapped_bddl_goal.*?(?=\n\ndef _min_valid_distance)", libero_eval_src, re.S)

    return {
        "qwen_system_prompt_libero": sys_prompt,
        "text_comm_format_src": m_tc_fmt.group(0).strip() if m_tc_fmt else "",
        "text_comm_generate_src": m_tc_gen.group(0).strip() if m_tc_gen else "",
        "smolvla_injection_facts": {
            "vlm_backbone": "HuggingFaceTB/SmolVLM2-500M-Video-Instruct (reduced to 16 VLM layers, d_vlm=960)",
            "scale_latents_by_sqrt_d": "scale_latents_by_sqrt_d: bool = True" in smolvla_src,
            "vlm_state_gating": "All 16 VLM layers: VL tokens attend strictly to VL (unmodified); latent tokens Z attend to [k_vl, k_z] and cache z_kv_per_layer[layer_idx]; proprioceptive state tokens blend (1 - alpha) * att_st_nat + alpha * att_st_with_z (smolvla_wrapper.py L494-559).",
            "expert_cross_attn_gating": "Every Action Expert cross-attention layer hooked via _scoped_gated_expert_cross_attn (smolvla_wrapper.py L572-722): default gating_mode='dual_pass' computes native orig_fn and _compute_expert_with_z_attn over [key_nat, k_z] and blends (1 - alpha) * att_expert_nat + alpha * att_expert_with_z; experimental 'fused_single_pass' skips orig_fn when alpha > 0 and inputs_embeds[0] is None.",
            "default_gating_mode": "dual_pass",
        },
        "flow_calibration_loss_src": m_loss.group(0).strip() if m_loss else "",
        "val_score_selection_src": m_val.group(0).strip() if m_val else "",
        "robosuite_probe_thresholds_src": m_probe.group(0).strip() if m_probe else "",
        "robosuite_bddl_check_src": m_bddl.group(0).strip() if m_bddl else "",
    }


# ---------------------------------------------------------------------------
# 2. Raw JSON Audits (Table III/IV anomalies, norm_matched_noise, R=50, VRAM/E2E)
# ---------------------------------------------------------------------------
def load_episodes(exp_name: str, condition: str, split_group: str | None = "seen_tasks") -> list[dict[str, Any]]:
    path = OUTPUTS_ROOT / exp_name / "results" / "closed_loop_results.json"
    d = json.loads(path.read_text(encoding="utf-8"))
    eps = [e for e in d["episodes"] if e["condition"] == condition]
    if split_group is not None:
        eps = [e for e in eps if e.get("split_group") == split_group]
    return eps


def detailed_pair_audit(
    ref_exp: str,
    ref_cond: str,
    cand_exp: str,
    cand_cond: str,
    rng: np.random.Generator,
    split_group: str = "seen_tasks",
) -> dict[str, Any]:
    ref_eps = load_episodes(ref_exp, ref_cond, split_group)
    cand_eps = load_episodes(cand_exp, cand_cond, split_group)
    r, c, keys = paired_outcomes(ref_eps, cand_eps)
    stats_out = paired_tost_and_ni(r, c, rng)
    fixed_pairs = [{"task_id": k[0], "seed": k[1]} for k, rv, cv in zip(keys, r, c) if rv == 0 and cv == 1]
    broken_pairs = [{"task_id": k[0], "seed": k[1]} for k, rv, cv in zip(keys, r, c) if rv == 1 and cv == 0]
    per_task: dict[int, dict[str, int]] = {}
    for k, rv, cv in zip(keys, r, c):
        t = per_task.setdefault(k[0], {"ref_k": 0, "cand_k": 0, "n": 0})
        t["ref_k"] += int(rv)
        t["cand_k"] += int(cv)
        t["n"] += 1
    stats_out["ref"] = f"{ref_exp}:{ref_cond}"
    stats_out["cand"] = f"{cand_exp}:{cand_cond}"
    stats_out["fixed_pairs"] = fixed_pairs
    stats_out["broken_pairs"] = broken_pairs
    stats_out["per_task"] = per_task
    return stats_out


def audit_norm_matched_noise() -> list[dict[str, Any]]:
    rows = []
    for p in sorted(OUTPUTS_ROOT.glob("*/results/closed_loop_results.json")):
        d = json.loads(p.read_text(encoding="utf-8"))
        eps = [e for e in d.get("episodes", []) if e.get("condition") == "norm_matched_noise"]
        if not eps:
            continue
        seen = [e for e in eps if e.get("split_group") == "seen_tasks"]
        held = [e for e in eps if e.get("split_group") == "held_out_tasks"]
        sk, sn = sum(bool(e["success"]) for e in seen), len(seen)
        hk, hn = sum(bool(e["success"]) for e in held), len(held)
        tk, tn = sum(bool(e["success"]) for e in eps), len(eps)
        prob_ok = sum(1 for e in eps if (e.get("causal_probe") or {}).get("probe_status") == "ok")
        rows.append(
            {
                "experiment": p.parent.parent.name,
                "seen_k": sk,
                "seen_n": sn,
                "seen_rate_pct": round(100.0 * sk / sn, 2) if sn else None,
                "seen_ci95_pct": [round(100.0 * x, 2) for x in wilson_ci(sk, sn)] if sn else None,
                "held_k": hk,
                "held_n": hn,
                "held_rate_pct": round(100.0 * hk / hn, 2) if hn else None,
                "total_k": tk,
                "total_n": tn,
                "total_ci95_pct": [round(100.0 * x, 2) for x in wilson_ci(tk, tn)],
                "probe_ok": f"{prob_ok}/{tn}",
            }
        )
    return rows


def audit_r50_reconciliation(rng: np.random.Generator) -> dict[str, Any]:
    ref_eps = load_episodes("libero_goal_gen_v1", "latent_bridge_correct", "seen_tasks")
    cand_eps = load_episodes("libero_goal_gen_v1_refresh_curve", "latent_bridge_r50", "seen_tasks")
    ref_by_key = {(int(e["task_id"]), int(e["seed"])): e for e in ref_eps}
    cand_by_key = {(int(e["task_id"]), int(e["seed"])): e for e in cand_eps}
    res = detailed_pair_audit(
        "libero_goal_gen_v1",
        "latent_bridge_correct",
        "libero_goal_gen_v1_refresh_curve",
        "latent_bridge_r50",
        rng,
    )
    discordant_details = []
    for k in sorted(set(ref_by_key) & set(cand_by_key)):
        re_, ce_ = ref_by_key[k], cand_by_key[k]
        if bool(re_["success"]) != bool(ce_["success"]):
            discordant_details.append(
                {
                    "task_id": k[0],
                    "seed": k[1],
                    "gen_v1_correct_success": bool(re_["success"]),
                    "gen_v1_correct_steps": int(re_["steps"]),
                    "refresh_curve_r50_success": bool(ce_["success"]),
                    "refresh_curve_r50_steps": int(ce_["steps"]),
                }
            )
    res["discordant_details"] = discordant_details
    return res


def audit_systems_and_e2e() -> dict[str, Any]:
    cp = json.loads((OUTPUTS_ROOT / "icml_day2" / "cuda_profiling_summary.json").read_text(encoding="utf-8"))
    cores = cp["coresident"]
    bridges = cp["bridges"]

    # R=50 env steps, n_action_steps=10 => 5 fast chunks per 1 slow cycle
    r_steps = 50
    n_act = 10
    chunks_per_slow = r_steps // n_act  # 5

    profiles_summary: dict[str, Any] = {}
    configs_to_eval = [
        ("qwen8b_full_xattn_k32", "qwen8b_full", "xattn_8b_k32_dual", False),
        ("qwen8b_full_xattn_k4", "qwen8b_full", "xattn_8b_k4_dual", False),
        ("qwen8b_full_mlp_k4", "qwen8b_full", "mlp_pool_8b_k4_dual", False),
        ("qwen8b_ee_mlp_k4", "qwen8b_early_exit", "mlp_pool_8b_l18_k4", False),
        ("qwen4b_full_xattn_k32", "qwen4b_full", "xattn_4b_k32_dual", False),
        ("qwen4b_full_mlp_k4", "qwen4b_full", "mlp_pool_4b_k4_dual", False),
        ("qwen4b_ee_mlp_k4", "qwen4b_early_exit", "mlp_pool_4b_lmid_k4", False),
        ("text_comm_8b", "qwen8b_full", None, True),
        ("text_comm_4b", "qwen4b_full", None, True),
    ]
    for label, prof_key, bridge_key, is_text in configs_to_eval:
        p = cores[prof_key]
        st = p["stats"]
        fast_ms = float(st["fast_chunk_ms"]["mean"])
        if is_text:
            slow_ms = float(st["text_comm_ms"]["mean"])
            slow_p99 = float(st["text_comm_ms"]["p99"])
            br_ms = 0.0
            payload_kib = None
            params_m = None
            gflops = None
        else:
            slow_ms = float(st["slow_prefill_ms"]["mean"])
            slow_p99 = float(st["slow_prefill_ms"]["p99"])
            b = bridges[bridge_key]
            br_ms = float(b["latency_ms"]["mean"])
            payload_kib = float(b["payload_kib"])
            params_m = round(b["trainable_params"] / 1e6, 3)
            gflops = round(float(b["gflops"]), 4)
        slow_total_ms = slow_ms + br_ms
        # Total GPU compute time for 50 env steps (1 slow cycle + 5 fast chunks)
        e2e_50steps_ms = slow_total_ms + chunks_per_slow * fast_ms
        ms_per_env_step = e2e_50steps_ms / r_steps
        effective_gpu_hz = 1000.0 / ms_per_env_step
        mem = p["memory"]
        profiles_summary[label] = {
            "profile": prof_key,
            "num_layers_active": p.get("active_decoder_layers"),
            "slow_stage_mean_ms": round(slow_ms, 2),
            "slow_stage_p99_ms": round(slow_p99, 2),
            "bridge_mean_ms": round(br_ms, 2),
            "slow_plus_bridge_ms": round(slow_total_ms, 2),
            "fast_chunk_mean_ms": round(fast_ms, 2),
            "e2e_50steps_gpu_ms": round(e2e_50steps_ms, 2),
            "ms_per_env_step": round(ms_per_env_step, 3),
            "effective_gpu_action_hz": round(effective_gpu_hz, 2),
            "sim_control_hz": 20.0,
            "sim_step_budget_ms": 50.0,
            "peak_allocated_mib": round(float(mem["peak_allocated_mb"]), 2),
            "peak_allocated_gib": round(float(mem["peak_allocated_mb"]) / 1024.0, 3),
            "peak_reserved_mib": round(float(mem["peak_reserved_mb"]), 2),
            "peak_reserved_gib": round(float(mem["peak_reserved_mb"]) / 1024.0, 3),
            "peak_host_ram_mib": round(float(mem["peak_host_ram_mb"]), 2),
            "payload_kib": payload_kib,
            "params_m": params_m,
            "gflops": gflops,
        }

    # Key E2E & slow-stage speedup ratios
    s8_txt = profiles_summary["text_comm_8b"]
    s4_txt = profiles_summary["text_comm_4b"]
    s8_x32 = profiles_summary["qwen8b_full_xattn_k32"]
    s8_ee = profiles_summary["qwen8b_ee_mlp_k4"]
    s4_ee = profiles_summary["qwen4b_ee_mlp_k4"]

    speedups = {
        "8b_xattn_k32_vs_text8b_slow_ratio": round(s8_txt["slow_plus_bridge_ms"] / s8_x32["slow_plus_bridge_ms"], 3),
        "8b_xattn_k32_vs_text8b_e2e_ratio": round(s8_txt["e2e_50steps_gpu_ms"] / s8_x32["e2e_50steps_gpu_ms"], 3),
        "8b_xattn_k32_vs_text8b_e2e_gain_pct": round(
            100.0 * (s8_txt["e2e_50steps_gpu_ms"] / s8_x32["e2e_50steps_gpu_ms"] - 1.0), 2
        ),
        "4b_ee_vs_text8b_slow_ratio": round(s8_txt["slow_plus_bridge_ms"] / s4_ee["slow_plus_bridge_ms"], 3),
        "4b_ee_vs_text8b_e2e_ratio": round(s8_txt["e2e_50steps_gpu_ms"] / s4_ee["e2e_50steps_gpu_ms"], 3),
        "4b_ee_vs_text8b_e2e_gain_pct": round(
            100.0 * (s8_txt["e2e_50steps_gpu_ms"] / s4_ee["e2e_50steps_gpu_ms"] - 1.0), 2
        ),
        "4b_ee_vs_text4b_slow_ratio": round(s4_txt["slow_plus_bridge_ms"] / s4_ee["slow_plus_bridge_ms"], 3),
        "4b_ee_vs_text4b_e2e_ratio": round(s4_txt["e2e_50steps_gpu_ms"] / s4_ee["e2e_50steps_gpu_ms"], 3),
        "4b_ee_vs_text4b_e2e_gain_pct": round(
            100.0 * (s4_txt["e2e_50steps_gpu_ms"] / s4_ee["e2e_50steps_gpu_ms"] - 1.0), 2
        ),
        "4b_ee_vs_8b_xattn_k32_slow_ratio": round(s8_x32["slow_plus_bridge_ms"] / s4_ee["slow_plus_bridge_ms"], 3),
        "4b_ee_vs_8b_xattn_k32_e2e_ratio": round(s8_x32["e2e_50steps_gpu_ms"] / s4_ee["e2e_50steps_gpu_ms"], 3),
        "4b_ee_vs_8b_xattn_k32_e2e_gain_pct": round(
            100.0 * (s8_x32["e2e_50steps_gpu_ms"] / s4_ee["e2e_50steps_gpu_ms"] - 1.0), 2
        ),
        "8b_ee_vs_8b_full_slow_ratio": round(s8_x32["slow_plus_bridge_ms"] / s8_ee["slow_plus_bridge_ms"], 3),
        "8b_ee_vs_8b_full_e2e_ratio": round(s8_x32["e2e_50steps_gpu_ms"] / s8_ee["e2e_50steps_gpu_ms"], 3),
        "8b_ee_vs_8b_full_e2e_gain_pct": round(
            100.0 * (s8_x32["e2e_50steps_gpu_ms"] / s8_ee["e2e_50steps_gpu_ms"] - 1.0), 2
        ),
    }
    return {
        "gpu_name": cp["gpu_name"],
        "measured_seq_len": cp["measured_seq_len"],
        "warmup_iters": cp["warmup_iters"],
        "timed_iters": cp["timed_iters"],
        "early_exit_savings_reported": cp["early_exit_savings"],
        "profiles": profiles_summary,
        "speedups_r50": speedups,
    }


def audit_text_comm_empirical_samples() -> dict[str, Any]:
    out: dict[str, Any] = {}
    for exp_name in ("libero_goal_10tasks_10seeds", "libero_goal_gen_v1_qwen4b", "libero_spatial_gen_v1_xattn"):
        p = OUTPUTS_ROOT / exp_name / "results" / "closed_loop_results.json"
        if not p.is_file():
            continue
        d = json.loads(p.read_text(encoding="utf-8"))
        eps = [e for e in d["episodes"] if e["condition"] == "text_comm"]
        by_task: dict[int, dict[str, Any]] = {}
        for e in eps:
            t = int(e["task_id"])
            rec = by_task.setdefault(t, {"k": 0, "n": 0, "sample_t0_texts": Counter()})
            rec["n"] += 1
            rec["k"] += int(bool(e["success"]))
            txt = e.get("generated_text") or ((e.get("generated_texts") or [""])[0])
            rec["sample_t0_texts"][str(txt)] += 1
        out[exp_name] = {
            t: {
                "k": v["k"],
                "n": v["n"],
                "top_t0_text": v["sample_t0_texts"].most_common(2),
            }
            for t, v in sorted(by_task.items())
        }
    return out


# ---------------------------------------------------------------------------
# 3. Sender Cache Leakage Audit, Paraphrase Extraction & CPU 8-Class Linear Probe
# ---------------------------------------------------------------------------
def audit_cache_and_linear_probe() -> dict[str, Any]:
    cache_dir = CACHE_ROOT / "libero_goal_gen_v1" / "sender_cache" / "shards"
    if not cache_dir.is_dir():
        return {"status": "cache_missing"}

    t0 = time.perf_counter()
    shards = sorted(cache_dir.glob("*.pt"))

    split_task_counts: dict[str, Counter[int]] = defaultdict(Counter)
    split_para_counts: dict[str, Counter[bool]] = defaultdict(Counter)
    canonical_tasks: dict[int, str] = {}
    train_paraphrases_by_task: dict[int, set[str]] = defaultdict(set)

    # Collect pooled features for linear probe (t=0 AND all keyframes)
    feats_l18: dict[str, list[np.ndarray]] = defaultdict(list)
    feats_l36: dict[str, list[np.ndarray]] = defaultdict(list)
    labels: dict[str, list[int]] = defaultdict(list)

    for sp in shards:
        recs = torch.load(sp, map_location="cpu", weights_only=False)
        for r in recs:
            split = str(r["split"])
            tid = int(r["task_id"])
            is_para = bool(r.get("is_paraphrase", False))
            fidx = int(r.get("frame_idx", -1))
            split_task_counts[split][tid] += 1
            split_para_counts[split][is_para] += 1

            prompt_line0 = str(r.get("sender_prompt", "")).splitlines()[0] if r.get("sender_prompt") else ""
            prompt_goal = prompt_line0.removeprefix("Global Manipulation Task:").strip()
            if is_para and prompt_goal:
                train_paraphrases_by_task[tid].add(prompt_goal)
            else:
                canonical_tasks.setdefault(tid, str(r.get("oracle_task_text") or r["task_text"]))

            # Only tasks [0..7] for 8-class calibrated-task linear probe
            if tid in range(8) and split in ("train", "val"):
                ss = r["sender_states"]  # [2, S, 4096] bf16
                # Mean pool over sequence tokens on CPU
                v18 = ss[0].float().mean(dim=0).numpy()
                v36 = ss[1].float().mean(dim=0).numpy()

                # Bucket keys
                bucket = f"{split}_{'para' if is_para else 'canon'}"
                feats_l18[bucket].append(v18)
                feats_l36[bucket].append(v36)
                labels[bucket].append(tid)
                if fidx == 0:
                    b0 = f"{bucket}_t0"
                    feats_l18[b0].append(v18)
                    feats_l36[b0].append(v36)
                    labels[b0].append(tid)

    # Check held-out leakage in train/val
    train_tasks = sorted(split_task_counts["train"].keys())
    val_tasks = sorted(split_task_counts["val"].keys())
    eval_tasks = sorted(split_task_counts["eval"].keys())
    zero_leakage = (set(train_tasks).isdisjoint({8, 9})) and (set(val_tasks).isdisjoint({8, 9}))

    # Fit 8-class linear probes
    probe_results: dict[str, Any] = {}

    def _fit_eval(train_buckets: list[str], eval_buckets: list[str], feature_mode: str, name: str) -> None:
        X_tr_list, y_tr_list = [], []
        for b in train_buckets:
            if not labels[b]:
                continue
            if feature_mode == "l18":
                X_tr_list.append(np.stack(feats_l18[b]))
            elif feature_mode == "l36":
                X_tr_list.append(np.stack(feats_l36[b]))
            else:
                X_tr_list.append(np.concatenate([np.stack(feats_l18[b]), np.stack(feats_l36[b])], axis=1))
            y_tr_list.append(np.array(labels[b], dtype=int))
        if not X_tr_list:
            return
        X_tr = np.concatenate(X_tr_list, axis=0)
        y_tr = np.concatenate(y_tr_list, axis=0)

        scaler = StandardScaler()
        X_tr_s = scaler.fit_transform(X_tr)
        clf = LogisticRegression(max_iter=1000, C=1.0, random_state=42)
        clf.fit(X_tr_s, y_tr)

        eval_out: dict[str, Any] = {"train_n": int(len(y_tr)), "feature_dim": int(X_tr.shape[1]), "evals": {}}
        for eb in eval_buckets:
            if not labels[eb]:
                continue
            if feature_mode == "l18":
                X_ev = np.stack(feats_l18[eb])
            elif feature_mode == "l36":
                X_ev = np.stack(feats_l36[eb])
            else:
                X_ev = np.concatenate([np.stack(feats_l18[eb]), np.stack(feats_l36[eb])], axis=1)
            y_ev = np.array(labels[eb], dtype=int)
            preds = clf.predict(scaler.transform(X_ev))
            acc = float(accuracy_score(y_ev, preds))
            f1 = float(f1_score(y_ev, preds, average="macro"))
            k_ok = int((preds == y_ev).sum())
            ci = wilson_ci(k_ok, len(y_ev))
            eval_out["evals"][eb] = {
                "k": k_ok,
                "n": int(len(y_ev)),
                "accuracy_pct": round(100.0 * acc, 2),
                "ci95_pct": [round(100.0 * ci[0], 2), round(100.0 * ci[1], 2)],
                "macro_f1": round(f1, 4),
            }
        probe_results[name] = eval_out

    eval_t0_buckets = [b for b in ("val_canon_t0", "val_para_t0") if labels[b]]
    eval_all_buckets = [b for b in ("val_canon", "val_para") if labels[b]]

    # 1) Trained ONLY on t=0 seen-train (canon+para and canon-only)
    _fit_eval(["train_canon_t0", "train_para_t0"], eval_t0_buckets, "l18", "t0_train_canon_plus_para_L18")
    _fit_eval(["train_canon_t0", "train_para_t0"], eval_t0_buckets, "l36", "t0_train_canon_plus_para_L36")
    _fit_eval(["train_canon_t0", "train_para_t0"], eval_t0_buckets, "dual", "t0_train_canon_plus_para_L18_L36")
    # Zero-shot phrasing transfer: trained ONLY on canonical t=0 -> evaluated on val_canon_t0 AND unseen-wording train_para_t0
    _fit_eval(["train_canon_t0"], eval_t0_buckets + ["train_para_t0"], "l18", "t0_train_canon_only_L18")
    _fit_eval(["train_canon_t0"], eval_t0_buckets + ["train_para_t0"], "l36", "t0_train_canon_only_L36")
    _fit_eval(["train_canon_t0"], eval_t0_buckets + ["train_para_t0"], "dual", "t0_train_canon_only_L18_L36")
    # 2) Trained on ALL keyframes seen-train
    _fit_eval(["train_canon", "train_para"], eval_all_buckets, "l18", "all_kf_train_canon_plus_para_L18")
    _fit_eval(["train_canon", "train_para"], eval_all_buckets, "dual", "all_kf_train_canon_plus_para_L18_L36")
    _fit_eval(["train_canon"], eval_all_buckets + ["train_para"], "dual", "all_kf_train_canon_only_L18_L36")

    elapsed = round(time.perf_counter() - t0, 2)
    return {
        "status": "ok",
        "elapsed_s": elapsed,
        "num_shards": len(shards),
        "split_task_counts": {sp: dict(sorted(cnt.items())) for sp, cnt in split_task_counts.items()},
        "split_paraphrase_counts": {sp: {str(k): v for k, v in cnt.items()} for sp, cnt in split_para_counts.items()},
        "zero_held_out_leakage_verified": zero_leakage,
        "train_tasks": train_tasks,
        "val_tasks": val_tasks,
        "eval_tasks": eval_tasks,
        "canonical_tasks": dict(sorted(canonical_tasks.items())),
        "train_paraphrases_by_task": {t: sorted(v) for t, v in sorted(train_paraphrases_by_task.items())},
        "bucket_sizes": {k: len(v) for k, v in sorted(labels.items())},
        "linear_probes": probe_results,
    }


# ---------------------------------------------------------------------------
# 4. Markdown Report Generation
# ---------------------------------------------------------------------------
def render_markdown(facts: dict[str, Any]) -> str:
    L: list[str] = []
    L.append("# FACTS AND SPECS — Fonte Única Verificada (LatentBridge / LIBERO)")
    L.append("")
    L.append(f"- **Gerado em (UTC):** `{facts['generated_at_utc']}`")
    L.append("- **Script auditor:** `scripts/audit_paper_facts.py` (CPU-only, somente leitura sobre `src/`, `configs/`, `checkpoints/`, `cache/`, `outputs/`)")
    L.append(f"- **Repositório (branch local):** `{facts['repo_git_head']}` | **Artefatos RTX 5090 (manifesto):** commit `{facts['day2_manifest_git']['commit_short']}` (GPU `{facts['systems']['gpu_name']}`)")
    L.append("")

    # Provenance notice
    L.append("> **Nota de proveniência de código (transparência de auditoria):** A branch local `new-core` contém integralmente `src/latent_a2a/` da base Sprint-3 (`LatentBridge` Cross-Attention, `SmolVLALatentWrapper` com `dual_pass`/`fused_single_pass`, `Qwen3VLSender`, `flow_calibration.py` com `L_FM`/`L_sep_margin`/`L_sep_floor`/`L_ortho`/`L_l16_anchor`, `libero.py` com sondas `robosuite`), bem como **todos** os checkpoints (`checkpoints/`), caches (`cache/`), resultados brutos (`outputs/*/results/closed_loop_results.json`), manifestos e logs da campanha RTX 5090. As extensões executadas no host RTX 5090 (`MLPPoolBridge`, `L_geom`, `L_oracle`, `text_comm` estilo `goal_aligned` e YAMLs `gen_v1`) são verificadas diretamente via `state_dict` (`strict=True` em `scripts/run_literature_audit_supplements.py`), manifestos de treino/avaliação, shards do cache e JSONs brutos; onde a linha de código Python exata dessas extensões não está mesclada em `src/`, a proveniência é indicada explicitamente abaixo.")
    L.append("")

    # Section 1
    L.append("## 1. Arquitetura, Injeção no SmolVLA e Valores Calibrados de $\\alpha$")
    L.append("")
    inj = facts["source_verbatim"]["smolvla_injection_facts"]
    L.append(f"- **Receptor (VLA congelado):** `lerobot/smolvla_libero` (`{inj['vlm_backbone']}`; `chunk_size=50`, `n_action_steps=10`, `action_dim=7`, `state_dim=8`, `0` parâmetros treináveis validado por `assert_receiver_frozen`).")
    L.append(f"- **Escala dos latentes na entrada do VLM:** `scale_latents_by_sqrt_d = {inj['scale_latents_by_sqrt_d']}` ($Z \\leftarrow Z \\cdot \\sqrt{{960}} \\approx 30{{,}}98 \\cdot Z$), com `position_ids` imediatamente após os tokens VL válidos (`smolvla_wrapper.py` L471–476).")
    L.append("- **Pontos exatos de injeção no SmolVLA:**")
    L.append(f"  1. **Camadas VLM (todas as 16 camadas, `smolvla_wrapper.py` L494–559):** {inj['vlm_state_gating']}")
    L.append(f"  2. **Camadas de atenção cruzada do Action Expert (`_scoped_gated_expert_cross_attn`, `smolvla_wrapper.py` L572–722):** {inj['expert_cross_attn_gating']}")
    L.append("- **Divergência `dual_pass` vs `fused_single_pass`:** em `alpha = 0,35` (benchmark dedicado em `docs/TECHNICAL_CHECKPOINT.md`), `max_abs_diff = 1,2025` na saída final de velocidade (`dual_pass = 95,86 ± 0,51 ms` vs `fused_single_pass = 77,40 ± 0,73 ms`). A equação de acoplamento de partição em camada única ilustra o desalinhamento local de atenção cuja composição não linear ao longo das camadas produz essa discrepância na velocidade final.")
    L.append("")
    L.append("### 1.1 Especificação Completa das Pontes (`XAttn` vs `MLP-Pool`)")
    L.append("")
    L.append("- **Cross-Attention (`LatentBridge`, `src/latent_a2a/bridges/hierarchical.py`):**")
    L.append("  - Mistura de camadas: $w = \\mathrm{softmax}(\\text{layer\\_logits}) \\in \\Delta^{L-1}$ (ou camada única em `layer0_only`/`layer1_only`); entrada `[B, L, S, d_in]` $\\to$ `LayerNorm(d_in)` $\\to$ `Linear(d_in, 1024)` (`d_bottleneck=1024`).")
    L.append("  - $K$ *queries* aprendíveis `[1, K, 1024]` (`N(0, 0.02)`), `LayerNorm(1024)` em Q e KV, `MultiheadAttention(embed_dim=1024, num_heads=8, dropout=0.1)` com `key_padding_mask`, conexão residual.")
    L.append("  - Bloco FFN pré-norma: `LayerNorm(1024)` $\\to$ `Linear(1024, 2048)` $\\to$ `GELU` $\\to$ `Dropout(0.1)` $\\to$ `Linear(2048, 1024)` + residual.")
    L.append("  - Projeção de saída: `LayerNorm(1024)` $\\to$ `Linear(1024, 960)` $\\to$ normalização $L_2$ por token (`eps=1e-6`) $\\times \\gamma$ escalar aprendível (`init=1.0`).")
    L.append("  - Parâmetros exatos (verificados via `state_dict`): `13.624.259` (8B `K=32`), `13.595.587` (8B `K=4`), `12.048.323` (4B `K=32`).")
    L.append("- **MLP-Pool (`MLPPoolBridge`, verificado com `strict=True` em `scripts/run_literature_audit_supplements.py` L120–173 e `state_dict` dos checkpoints):**")
    L.append("  - Mesma mistura de camadas + `LayerNorm(d_in)` $\\to$ `Linear(d_in, 1024)`.")
    L.append("  - *Pooling* mascarado sobre tokens válidos: concatenação `[mean_pool(h), max_pool(h)]` de dimensão `2 * d_bottleneck = 2048`.")
    L.append("  - `pool_mlp`: `LayerNorm(2048)` $\\to$ `Linear(2048, 2048)` $\\to$ `GELU` $\\to$ `Dropout(0.1)` $\\to$ `Linear(2048, K * 960)` $\\to$ reshape `[B, K, 960]` $\\to$ normalização $L_2$ por token (`eps=1e-6`) $\\times \\gamma$.")
    L.append("  - Parâmetros exatos (verificados via `state_dict`): `71.349.251` (8B `K=32`), `16.272.131` (8B `K=4`), `14.696.195` (4B `K=4`).")
    L.append("")
    L.append("### 1.2 Tabela Verificada de Checkpoints, $\\alpha$ Calibrado, $\\gamma$ e Pesos de Camada")
    L.append("")
    L.append("| Checkpoint | Tipo | Emissor | $d_{\\text{in}}$ | $K$ | Camadas | Parâm. | $\\alpha$ calibrado | $\\gamma$ | Pesos camada (softmax) | Melhor época / passo |")
    L.append("| --- | --- | --- | ---: | ---: | --- | ---: | ---: | ---: | --- | --- |")
    key_ckpts = [
        "libero_goal_10tasks",
        "libero_goal_10tasks_k32_scratch",
        "libero_goal_gen_v1",
        "libero_goal_gen_v1_k8",
        "libero_goal_gen_v1_k4",
        "libero_goal_gen_v1_k2",
        "libero_goal_gen_v1_k1",
        "libero_goal_gen_v1_mlp_pool",
        "libero_goal_gen_v1_layer18_only",
        "libero_goal_gen_v1_layer36_only",
        "libero_goal_gen_v1_qwen4b",
        "libero_goal_pareto_8b_mlp_k4",
        "libero_goal_pareto_8b_mlp_k4_earlyexit",
        "libero_goal_pareto_4b_mlp_k4",
        "libero_goal_pareto_4b_mlp_k4_earlyexit",
        "libero_goal_ablation_para_only_ortho",
        "libero_goal_ablation_para_geom_no_oracle",
        "libero_spatial_gen_v1_xattn",
        "libero_spatial_gen_v1_mlp_k4",
    ]
    ckpts = facts["checkpoints"]
    for name in key_ckpts:
        if name not in ckpts:
            continue
        c = ckpts[name]
        sender = (c.get("sender_model_id") or "?").replace("Qwen/", "")
        lw = str(c["layer_weights_softmax"]) if c["layer_weights_softmax"] else "—"
        L.append(
            f"| `{name}` | `{c['bridge_type']}` | `{sender}` | {c['d_in']} | {c['num_latents']} | "
            f"`{c['layer_mode']}` | {c['total_params']:,} | `{c['alpha']:.4f}` | `{c['gamma']:.4f}` | `{lw}` | ep {c['epoch']} / step {c['global_step']} |"
        )
    L.append("")

    # Section 2: Sender & text_comm
    L.append("## 2. Backbones Emissores (`Qwen3-VL-8B` vs `4B`) e Protocolo `text_comm`")
    L.append("")
    L.append("- **Profundidade e dimensões exatas (verificadas em `cache/*/sender_cache/manifest.json` e `cuda_profiling_summary.json`):**")
    L.append("  - `Qwen/Qwen3-VL-8B-Instruct`: **36 camadas** decoder no total, `d_in = 4096`, extração dual `extracted_layers = [18, 36]`, `L_mid = 18`, *early-exit* físico truncado em **18 camadas** (`qwen8b_early_exit: num_layers = 18`).")
    L.append("  - `Qwen/Qwen3-VL-4B-Instruct`: **36 camadas** decoder no total, `d_in = 2560`, extração dual `extracted_layers = [18, 36]`, `L_mid = 18`, *early-exit* físico truncado em **18 camadas** (`qwen4b_early_exit: num_layers = 18`).")
    L.append("  - Política de Token-0: `token0_policy = \"drop_first_valid_token\"`, `dtype = bfloat16`, `attn_implementation = \"sdpa\"`, `image_size = 256`, `max_seq_len = 640`, comprimento médio perfilado `seq_len = 172` (pós-remoção do Token-0 no cache: `171` tokens).")
    L.append("- **Prompt de sistema do emissor (`DEFAULT_LIBERO_SYSTEM_PROMPT`, `src/latent_a2a/agents/qwen3_sender.py` L16–21):**")
    L.append(f"  > `{facts['source_verbatim']['qwen_system_prompt_libero']}`")
    L.append("- **Decodificação `text_comm` em `src/latent_a2a/agents/qwen3_sender.py` L492–536:**")
    L.append("  - Parâmetros de decodificação: `do_sample = False` (decodificação gulosa / determinística; sem amostragem por `temperature` ou `top_p`), `max_new_tokens = 20`, truncagem pós-decodificação para `max_words = 12` palavras.")
    L.append("  - Template `subtask` em `src/latent_a2a/agents/qwen3_sender.py`: `Global Manipulation Task: {task_goal} / Visual Stream: Current camera observation. / [VLA->VLM Structured Feedback]: ... / Output ONLY a concise <= 12-word verb-led immediate subtask instruction for the low-level robot arm.`")
    L.append("  - **Regime justo `goal_aligned` (usado nos resultados de 10 sementes em `outputs/`, template verbatim em `outputs/debug_audit/granular_audit.md` L44–49):**")
    L.append("    > `Global Manipulation Goal: <CANONICAL_TASK_GOAL>` / `Inspect the camera observation and the global manipulation goal above.` / `Output ONLY a single concise lowercase imperative tabletop goal command (<= 12 words, no trailing period, no reasoning, no micro-level gripper/joint decomposition) suitable for a goal-conditioned VLA policy.`")
    L.append("  - Exemplos literais gravados em `closed_loop_results.json` (`t=0`, decodificação gulosa `do_sample=False`, `0` parâmetros treinados):")
    tc = facts["text_comm_empirical"]
    if "libero_goal_10tasks_10seeds" in tc:
        for tid in (0, 1, 2, 7, 8, 9):
            item = tc["libero_goal_10tasks_10seeds"].get(str(tid)) or tc["libero_goal_10tasks_10seeds"].get(tid)
            if item:
                top_txt = item["top_t0_text"][0][0] if item["top_t0_text"] else ""
                L.append(f"    - Goal 8B Tarefa {tid} (`{item['k']}/{item['n']}`): `\"{top_txt}\"`")
    if "libero_goal_gen_v1_qwen4b" in tc:
        item0 = tc["libero_goal_gen_v1_qwen4b"].get("0") or tc["libero_goal_gen_v1_qwen4b"].get(0)
        if item0:
            L.append(f"    - Goal 4B Tarefa 0 (`{item0['k']}/{item0['n']}`): `\"{item0['top_t0_text'][0][0]}\"` (total 4B visto: 1/80 = 1,2%)")
    L.append("")

    # Section 3: Losses, Hyperparameters & Checkpoint Selection
    L.append("## 3. Equações de Perda, Hiperparâmetros e Seleção de Checkpoint (Zero Vazamento)")
    L.append("")
    L.append("### 3.1 Equações literais em `src/latent_a2a/training/flow_calibration.py` (L135–189)")
    L.append("")
    L.append("1. **Flow Matching balanceado por tarefa ($\\mathcal{L}_{\\text{FM}}$):**")
    L.append("   $$\\mathcal{L}_{\\text{FM}} = \\frac{1}{T} \\sum_{t=0}^{T-1} \\overline{\\ell}_{\\text{FM}}^{(t)}(\\text{matched})$$")
    L.append("2. **Margem pareada e piso de separação ($\\mathcal{L}_{\\text{margin}}, \\mathcal{L}_{\\text{floor}}$):**")
    L.append("   $$\\mathcal{L}_{\\text{margin}} = \\mathbb{E}\\big[\\max\\big(0,\\; m_{\\text{target}} - (\\ell_{\\text{FM}}^{\\text{swap}} - \\ell_{\\text{FM}}^{\\text{match}})\\big)\\big], \\quad \\mathcal{L}_{\\text{floor}} = \\mathbb{E}\\big[\\max\\big(0,\\; (\\ell_{\\text{FM}}^{\\text{floor}} + m_{\\text{floor}}) - \\ell_{\\text{FM}}^{\\text{swap}}\\big)\\big]$$")
    L.append("   onde $\\ell_{\\text{FM}}^{\\text{floor}}$ é calculado com $\\alpha=0$ (`torch.no_grad()`), `margin_target = 0.35`, `floor_margin = 0.05`.")
    L.append("3. **Ortogonalidade legada ($\\mathcal{L}_{\\text{ortho}}$):**")
    L.append("   $$\\mathcal{L}_{\\text{ortho}} = \\max\\big(0,\\; \\overline{\\cos}(Z_{\\text{match}}, Z_{\\text{swap}})\\big) + 0{,}5\\,\\max\\big(0,\\; \\overline{\\cos}(\\bar{z}_{\\text{match}}, \\bar{z}_{\\text{swap}})\\big)$$")
    L.append("   onde $\\bar{z} = \\mathrm{normalize}(\\frac{1}{K}\\sum_{k=1}^K Z_k, \\ell_2)$ e `swap_idx` é um *derangement* cíclico entre tarefas no microbatch.")
    L.append("4. **Âncora L16 ($\\mathcal{L}_{\\text{L16}}$):** $\\mathcal{L}_{\\text{L16}} = \\mathrm{MSE}(\\hat{h}_{16}, h_{16}^{\\text{target}})$ (quando `l16_probe` está ativo; `weight_l16_anchor = 0.05`).")
    L.append("5. **Objetivo total (base Sprint-3 em `src/`):**")
    L.append("   $$\\mathcal{L}_{\\text{base}} = \\mathcal{L}_{\\text{FM}} + w_{\\text{margin}}(\\mathcal{L}_{\\text{margin}} + w_{\\text{floor}}\\mathcal{L}_{\\text{floor}}) + w_{\\text{ortho}}\\mathcal{L}_{\\text{ortho}} + w_{\\text{L16}}\\mathcal{L}_{\\text{L16}}$$")
    L.append("6. **Extensões da calibração revisada (`gen_v1` e ablações de componentes, verificadas via `train_bridge_run_manifest.json` e `icml_day2_final_report.json`):**")
    L.append("   - **Substituição de $\\mathcal{L}_{\\text{ortho}}$ ($w_{\\text{ortho}}: 0{,}25 \\to 0{,}0$) por Preservação Geométrica ($\\mathcal{L}_{\\text{geom}}$, $w_{\\text{geom}}=0{,}5$):** reportado nos manifestos como `tr_geometry_preserve` (`0,0010–0,0019` no final do treino); desloca o cosseno inter-tarefa médio de `-0,08` (forçado por `w_ortho=0,25`) para `+0,956` (`eRank` entre tarefas `3,51`, `literature_audit_supplements.md`).")
    L.append("   - **Destilação de velocidade do oráculo textual ($\\mathcal{L}_{\\text{oracle}}$, $w_{\\text{oracle}}=1{,}0$):** reportado nos manifestos como `tr_oracle_distill_mse` (`0,0133–0,0203`) e `val_oracle_distill_mse` (`0,0445–0,0864`) — MSE entre o campo de velocidade do receptor condicionado no latente $Z$ e o campo de velocidade do mesmo receptor congelado condicionado no texto oráculo.")
    L.append("   - **Cache de paráfrases de treino (`paraphrases_per_sample = 2`, `num_samples = 2520`, 40 shards):** amplia o conjunto de calibração exclusivamente nas tarefas `[0..7]`. *(Observação de auditoria: as linhas Python exatas de `tr_geometry_preserve` e `tr_oracle_distill_mse` residem no commit RTX 5090 `f4b6d99` ainda não mesclado em `src/`; no texto, descrever sua forma conceitual/MSE com base nos manifestos sem inventar hiperparâmetros internos não presentes em `src/`.)*")
    L.append("")
    L.append("### 3.2 Hiperparâmetros de Treinamento e Matriz de Ablação de Componentes")
    L.append("")
    base_yaml = facts["configs"]["experiment_yamls"].get("libero_goal_10tasks.yaml", {})
    cal = base_yaml.get("calibration", {})
    L.append(f"- **Otimizador e agendador (`flow_calibration.py` L269–280):** `AdamW`, `bridge_lr = {cal.get('bridge_lr')}`, `alpha_lr = {cal.get('alpha_lr')}`, `weight_decay = {cal.get('weight_decay')}`, `grad_clip_norm = {cal.get('grad_clip_norm')}`, agendador cosseno com aquecimento linear (`warmup_ratio = {cal.get('warmup_ratio')}`, `min_warmup_steps = {cal.get('min_warmup_steps')}`), `grad_accum_steps = {cal.get('grad_accum_steps')}`, `seed = {cal.get('seed')}`.")
    L.append(f"- **Gate $\\alpha$ (`AlphaGate`):** `alpha_min = {cal.get('alpha_min')}`, `alpha_max = {cal.get('alpha_max')}`, `alpha_init = {cal.get('alpha_init')}` via parametrização sigmoidal $\\alpha = \\alpha_{{\\min}} + (\\alpha_{{\\max}} - \\alpha_{{\\min}})\\sigma(\\ell_\\alpha)$.")
    L.append(f"- **Microbatches balanceados (`flow_calibration.py` L192–211):** `pairs_per_mb = 2` por tarefa $\\times$ 8 tarefas = `16` amostras/microbatch; avaliação de validação a cada `eval_every_epochs = {cal.get('eval_every_epochs')}` épocas. Nos treinos revisados (`gen_v1`, 40 épocas), `global_step = 5400` (`135` passos/época $\\times$ 40 épocas; `18` episódios/tarefa $\\times$ `5` keyframes `[0.0, 0.2, 0.4, 0.6, 0.8]` $\\times$ `3` variantes textuais [1 canônica + 2 paráfrases] = `270` amostras/tarefa $\\div 2 = 135$ microbatches/época). No baseline sem paráfrases (`10tasks_k32_scratch`), `global_step = 1800` (`45` microbatches/época $\\times$ 40 épocas).")
    L.append("- **Critério de seleção de checkpoint (`flow_calibration.py` L417–424):**")
    L.append("  `val_score = val_fm_matched + 0.5 * max(0.0, 0.25 - val_fm_margin) + 0.1 * max(0.0, val_z_cos_pool - 0.10)` (exigindo `alpha >= alpha_min`), avaliado **estritamente** sobre `val_records` das tarefas calibradas `[0..7]`.")
    L.append("")
    L.append("| Variante (Ablação dos componentes de calibração) | Cache paráf. | $w_{\\text{ortho}}$ | $w_{\\text{geom}}$ | $w_{\\text{oracle}}$ | Passos / Melhor ep. | $\\alpha$ | Calibradas `[0..7]` | Paráfrase `[0..7]` |")
    L.append("| --- | :---: | ---: | ---: | ---: | --- | ---: | --- | --- |")
    for row in facts["track_e_summary"]:
        L.append(
            f"| {row['label']} | {row['para_cache']} | {row['w_ortho']} | {row['w_geom']} | {row['w_oracle']} | "
            f"{row['global_step']} / ep {row['best_epoch']} | {row['alpha']} | {row['seen_str']} | {row['para_str']} |"
        )
    L.append("")

    # Section 4: Leakage, Paraphrases, Probes
    L.append("## 4. Auditoria de Vazamento (`[8, 9]`), Paráfrases (Treino vs Avaliação) e Sondas `robosuite`")
    L.append("")
    cache_info = facts["cache_and_probe"]
    if cache_info.get("status") == "ok":
        L.append(f"- **Auditoria direta nos `{cache_info['num_shards']}` shards de `cache/libero_goal_gen_v1/sender_cache`:**")
        L.append(f"  - `train` task IDs: `{cache_info['train_tasks']}` (contagens: `{cache_info['split_task_counts'].get('train')}`)")
        L.append(f"  - `val` task IDs: `{cache_info['val_tasks']}` (contagens: `{cache_info['split_task_counts'].get('val')}`)")
        L.append(f"  - `eval` task IDs: `{cache_info['eval_tasks']}` (contagens: `{cache_info['split_task_counts'].get('eval')}`)")
        L.append(f"  - **Zero vazamento das tarefas `[8, 9]` em `train` ou `val`:** `{cache_info['zero_held_out_leakage_verified']}` (`split_fingerprint = 9dca1986c5862278`).")
        L.append(f"  - Contagem canônico vs paráfrase por split: `{cache_info['split_paraphrase_counts']}`.")
        L.append("")
        L.append("### 4.1 Paráfrases Exatas: Treino (`sender_cache`) vs Avaliação (`configs/experiments/libero_goal_10tasks.yaml`)")
        L.append("")
        eval_paras = base_yaml.get("paraphrase_prompts", {})
        overlap_count = 0
        L.append("| Tarefa | Texto canônico (LIBERO-Goal) | Paráfrases de treino no cache (`is_paraphrase=True`) | Paráfrase inédita de avaliação (YAML) |")
        L.append("| ---: | --- | --- | --- |")
        for tid in range(10):
            canon = cache_info["canonical_tasks"].get(tid, "—")
            t_paras = cache_info["train_paraphrases_by_task"].get(tid, [])
            e_para = str(eval_paras.get(tid, eval_paras.get(str(tid), "—")))
            if e_para in t_paras:
                overlap_count += 1
            t_str = "; ".join(f"`{p}`" for p in t_paras) if t_paras else "— (não calibrada)"
            L.append(f"| {tid} | `{canon}` | {t_str} | `{e_para}` |")
        L.append("")
        L.append(f"- **Sobreposição entre paráfrases de treino e avaliação:** `{overlap_count}` / `10` (o cache de treino contém exatamente `5` paráfrases distintas por tarefa `[0..7]`, amostradas com `paraphrases_per_sample=2` por quadro).")
        L.append("")
        L.append("> **ACHADO FORENSE CRÍTICO — Confundimento no mapa `paraphrase_prompts` da Tabela IV / Track E:** Nos arquivos YAML legados (`configs/experiments/libero_goal_10tasks*.yaml`, confirmados literalmente em `outputs/debug_audit/granular_audit.md` L17–28), o dicionário `paraphrase_prompts` estava **desalinhado nas tarefas `1, 2, 3, 4, 5, 8, 9`** (p. ex., Tarefa 1 *\"put the bowl on the stove\"* recebeu *\"place the bowl onto the top of the cabinet\"*; Tarefa 4 *\"put the bowl on top of the cabinet\"* recebeu *\"slide open the top drawer of the cabinet\"*; Tarefa 5 *\"push the plate to the front of the stove\"* recebeu *\"put the bowl onto the plate\"*). As sondas físicas `robosuite` nos JSONs brutos comprovam o confundimento:")
        for row in facts["anomalies"]["paraphrase_confound_probe"]:
            drw_tag = "abriu gaveta!" if row["t4_drawer_delta"] > 0.03 else "gaveta intacta"
            L.append(
                f"> - `{row['experiment']}`: T0–T7 paráfrase = `{row['per_task_succ']}` (`{row['total_seen']}/80`, alinhadas `{{0,6,7}}` = **`{row['aligned_067_k']}/30 = {row['aligned_067_pct']:.1f}%`**) | sondas físicas: T1 `min_stv={row['t1_min_stv']:.3f}m`, T4 `drawer_delta={row['t4_drawer_delta']:.3f}m` ({drw_tag}), T5 `plate_disp={row['t5_plate_disp']:.3f}m`."
            )
        L.append("> **Consequência obrigatória para o artigo:** O salto aparente de `27,5% -> 78,8% (+51,2 pp)` entre `Baseline (10tasks_10seeds / k32_scratch)` e `gen_v1 / para_only_ortho` **está confundido pela correção do mapa de paráfrases de avaliação entre as rodadas** — nas 3 tarefas cujas paráfrases estavam alinhadas em ambos (`T0, T6, T7`), o baseline sem paráfrases de treino já obtinha `22/30 (73,3%)` vs `23/30 (76,7%)` (`+Para-only`) e `21/30 (70,0%)` (`gen_v1`). Portanto, o manuscrito **NÃO deve atribuir `+51,2 pp` ao augmentation de paráfrases** (e deve reportar a comparação limpa entre as variantes pós-correção `para_only_ortho`, `para_geom_no_oracle` e `gen_v1`, ou reavaliar o baseline com o mapa alinhado caso rode nova avaliação em GPU no futuro).")
    L.append("")
    L.append("### 4.2 Definições Exatas das Sondas Físicas `robosuite` (`src/latent_a2a/evaluation/libero.py` L80–210)")
    L.append("")
    L.append("- **Corpos monitorados (distância euclidiana 3D ao efetuador `eef_pos`):** `wooden_cabinet`, `plate_1`, `flat_stove`.")
    L.append("- **Juntas monitoradas (`data.qpos` delta absoluto máximo em relação a `t=0`):** nomes contendo `cabinet`, `drawer`, `stove`, `button` ou `knob`.")
    L.append("- **Limiares exatos de `interacted_with_swapped_target` (usados em 30 episódios alvo `sw in {0, 5, 7}`):**")
    L.append("  - `swapped_task_id == 0` (gaveta do meio): `max_drawer_joint_delta > 0.03` OU `min_dist_cabinet_m < 0.25`.")
    L.append("  - `swapped_task_id == 5` (empurrar prato): `plate_displacement_m > 0.04` OU `min_dist_plate_m < 0.16`.")
    L.append("  - `swapped_task_id == 7` (ligar fogão): `max_stove_joint_delta > 0.05` OU `min_dist_stove_m < 0.22`.")
    L.append("- **Predicados BDDL de conclusão completa do alvo trocado (`check_swapped_bddl_goal`):** `sw=0` $\\to$ `wooden_cabinet_1_middle_region.check_open()`; `sw=7` $\\to$ `flat_stove_1.check_turnon()`; `sw=5` $\\to$ `None` (sem predicado BDDL direto). Resultado observado em todos os ensaios: **`0/100` conclusões BDDL completas** vs **`30/30` (100%) / `48–50/50` (96–100%)** de redirecionamento físico direcional (`literature_audit_supplements.md`).")
    L.append("")

    # Section 5: Raw JSON Anomaly Audits
    L.append("## 5. Resolução de Anomalias nos JSONs Brutos (Tabelas I, III e IV)")
    L.append("")
    anom = facts["anomalies"]

    # 5.1 MLP-Pool K=4 & 6/7 duplication
    L.append("### 5.1 Identidade de `MLP-Pool K=4` e Auditoria da Duplicação `6/7` (LIBERO-Goal)")
    L.append("")
    g_seen = anom["goal_8b_mlpk4_vs_xattn_seen"]
    g_para = anom["goal_8b_mlpk4_vs_xattn_para"]
    g4_seen = anom["goal_4b_ee_vs_xattn_seen"]
    g4_para = anom["goal_4b_ee_vs_xattn_para"]
    L.append("- **Identidade confirmada em `scripts/generate_paper_figures.py` L492/L499:** na Tabela mestre (Tabela I), a linha `LatentBridge Compacto (MLP-Pool K=4)` em LIBERO-Goal refere-se a **`libero_goal_pareto_8b_mlp_k4` (8B MLP-Pool K=4 Dual)** — e **não** ao modelo 4B EE.")
    L.append("- **Auditoria do `6/7` em `mlpk4_vs_xattn_seen` vs `mlpk4_vs_xattn_para` (coincidência real nos JSONs brutos, NÃO erro de cópia):**")
    L.append(f"  - **Calibradas (canônico):** `8B MLP-Pool K=4` = `{g_seen['cand_k']}/80 ({g_seen['cand_rate_pct']:.1f}%)` vs `8B XAttn K=32` = `{g_seen['ref_k']}/80 ({g_seen['ref_rate_pct']:.1f}%)` $\\Rightarrow \\Delta = {g_seen['delta_pp']:+.1f}$ pp, `n+/n- = {g_seen['n_fixed']}/{g_seen['n_broken']}`, McNemar `p = {g_seen['mcnemar_p']:.4f}`.")
    L.append(f"    - 6 corrigidos (`n+`): `{[(p['task_id'], p['seed']) for p in g_seen['fixed_pairs']]}`")
    L.append(f"    - 7 quebrados (`n-`): `{[(p['task_id'], p['seed']) for p in g_seen['broken_pairs']]}`")
    L.append(f"  - **Paráfrase:** `8B MLP-Pool K=4` = `{g_para['cand_k']}/80 ({g_para['cand_rate_pct']:.1f}%)` vs `8B XAttn K=32` = `{g_para['ref_k']}/80 ({g_para['ref_rate_pct']:.1f}%)` $\\Rightarrow \\Delta = {g_para['delta_pp']:+.1f}$ pp, `n+/n- = {g_para['n_fixed']}/{g_para['n_broken']}`, McNemar `p = {g_para['mcnemar_p']:.4f}`.")
    L.append(f"    - 6 corrigidos (`n+`): `{[(p['task_id'], p['seed']) for p in g_para['fixed_pairs']]}`")
    L.append(f"    - 7 quebrados (`n-`): `{[(p['task_id'], p['seed']) for p in g_para['broken_pairs']]}`")
    L.append("  - **Veredito:** Os conjuntos de pares discordantes `(task_id, seed)` são **completamente distintos**, mas ambos os experimentos têm exatamente `n+=6` e `n-=7` (`65/80` vs `66/80` no canônico; `62/80` vs `63/80` em paráfrase). O valor de paráfrase de `8B MLP-Pool K=4` é **`77,5%` (62/80)**.")
    L.append("- **Comparação explícita com `4B MLP-Pool K=4 EE` (`libero_goal_pareto_4b_mlp_k4_earlyexit`):**")
    L.append(f"  - Canônico: `{g4_seen['cand_k']}/80 ({g4_seen['cand_rate_pct']:.1f}%)` vs `66/80 ({g4_seen['ref_rate_pct']:.1f}%)`, $\\Delta = {g4_seen['delta_pp']:+.1f}$ pp, `n+/n- = {g4_seen['n_fixed']}/{g4_seen['n_broken']}`, IC 95% boot `{g4_seen['boot_ci95_pp']}`.")
    L.append(f"  - Paráfrase: `{g4_para['cand_k']}/80 ({g4_para['cand_rate_pct']:.1f}%)` vs `63/80 ({g4_para['ref_rate_pct']:.1f}%)`, $\\Delta = {g4_para['delta_pp']:+.1f}$ pp, `n+/n- = {g4_para['n_fixed']}/{g4_para['n_broken']}`, IC 95% boot `{g4_para['boot_ci95_pp']}`.")
    L.append("")

    # 5.2 norm_matched_noise
    L.append("### 5.2 Quarto Controle Negativo: `norm_matched_noise` (Todos os Ensaios)")
    L.append("")
    L.append("| Experimento | Calibradas `[0..7]` | IC 95% Wilson | Não calibradas `[8, 9]` | Total | Cobertura sonda |")
    L.append("| --- | --- | --- | --- | --- | :---: |")
    for r in anom["norm_matched_noise"]:
        L.append(
            f"| `{r['experiment']}` | `{r['seen_k']}/{r['seen_n']}` ({r['seen_rate_pct']:.1f}%) | "
            f"`{r['seen_ci95_pct']}` | `{r['held_k']}/{r['held_n']}` ({r['held_rate_pct']:.1f}%) | "
            f"`{r['total_k']}/{r['total_n']}` | `{r['probe_ok']}` |"
        )
    L.append("")

    # 5.3 R=50 reconciliation
    r50 = anom["r50_reconciliation"]
    L.append("### 5.3 Reconciliação de `R=50`: `83,8%` (`refresh_curve`) vs `82,5%` (`gen_v1` principal)")
    L.append("")
    L.append(f"- `libero_goal_gen_v1` (`latent_bridge_correct`, `R=50`): **`{r50['ref_k']}/80 ({r50['ref_rate_pct']:.1f}%)`**.")
    L.append(f"- `libero_goal_gen_v1_refresh_curve` (`latent_bridge_r50`, `R=50`): **`{r50['cand_k']}/80 ({r50['cand_rate_pct']:.1f}%)`**.")
    L.append(f"- Diferença pareada: **`{r50['delta_pp']:+.2f}` pp** (`n+/n- = {r50['n_fixed']}/{r50['n_broken']}`, McNemar `p = {r50['mcnemar_p']:.4f}`, IC 95% boot `{r50['boot_ci95_pp']}`).")
    L.append("- **Causa verificada nos episódios brutos:** mesmo checkpoint (`libero_goal_gen_v1`), mesma cadência `R=50`, ruído estocástico independente de *flow matching* no SmolVLA entre duas execuções de avaliação. Episódios discordantes exatos:")
    for d in r50["discordant_details"]:
        L.append(
            f"  - Tarefa `{d['task_id']}`, semente `{d['seed']}`: `gen_v1`=`{d['gen_v1_correct_success']}` ({d['gen_v1_correct_steps']} passos) vs `refresh_curve R=50`=`{d['refresh_curve_r50_success']}` ({d['refresh_curve_r50_steps']} passos)"
        )
    L.append("")

    # 5.4 Pareto Dual vs EE and Track E anomalies
    L.append("### 5.4 Anomalias Internas das Tabelas III (Pareto Dual vs EE) e IV (Componentes de Calibração)")
    L.append("")
    p4_du_ee = anom["pareto_4b_ee_vs_4b_dual_seen"]
    p8_du_ee = anom["pareto_8b_ee_vs_8b_dual_seen"]
    te_geom = anom["trackE_parageom_vs_paraonly_para"]
    te_full = anom["trackE_full_vs_parageom_para"]
    L.append(f"- **Pareto 4B Dual vs 4B EE (Tabela III):** `4B MLP-Pool K=4 Dual` (`59/80 = 73,8%`) vs `4B MLP-Pool K=4 EE` (`65/80 = 81,2%`), $\\Delta = {p4_du_ee['delta_pp']:+.1f}$ pp (`n+/n- = {p4_du_ee['n_fixed']}/{p4_du_ee['n_broken']}`, McNemar `p = {p4_du_ee['mcnemar_p']:.4f}`). O ganho não significativo de EE sobre Dual no 4B concentra-se nas tarefas com diferença: `{ {t: v for t, v in p4_du_ee['per_task'].items() if v['ref_k'] != v['cand_k']} }` (em particular, `Qwen3-VL-4B L18` exibe residual sink pós-Token-0 de `265,82x`, `literature_audit_supplements.md`, mas a projeção MLP-Pool com `LayerNorm` em `L18` sozinho evita ruído de `L36`).")
    L.append(f"- **Pareto 8B Dual vs 8B EE (Tabela III):** `8B MLP-Pool K=4 Dual` (`65/80 = 81,2%`) vs `8B MLP-Pool K=4 EE` (`59/80 = 73,8%`), $\\Delta = {p8_du_ee['delta_pp']:+.1f}$ pp (`n+/n- = {p8_du_ee['n_fixed']}/{p8_du_ee['n_broken']}`, McNemar `p = {p8_du_ee['mcnemar_p']:.4f}`). Diferenças por tarefa: `{ {t: v for t, v in p8_du_ee['per_task'].items() if v['ref_k'] != v['cand_k']} }`. Ambos os contrastes Dual vs EE têm McNemar `p > 0,10` (variação compatível com ruído de semente de treino/avaliação sob $N=80$).")
    L.append(f"- **Ablação de componentes (Tabela IV) — queda transitória sem Oráculo e confundimento com Baseline:** entre as variantes avaliadas sob o mapa de paráfrases corrigido, substituir `w_ortho=0,25` por `w_geom=0,5` sem destilação do oráculo (`+Par.+Geom sem Oráculo`) altera paráfrase de `63/80 (78,8%)` para `56/80 (70,0%)` ($\\Delta = {te_geom['delta_pp']:+.1f}$ pp, `n+/n- = {te_geom['n_fixed']}/{te_geom['n_broken']}`, McNemar `p = {te_geom['mcnemar_p']:.4f}`), variação recuperada ao adicionar `w_oracle=1,0` (`gen_v1 completo`: `63/80 = 78,8%` paráfrase, `66/80 = 82,5%` canônico; $\\Delta_{{\\text{{para}}}} = {te_full['delta_pp']:+.1f}$ pp, McNemar `p = {te_full['mcnemar_p']:.4f}`). Já o salto aparente de `27,5% -> 78,8% (+51,2 pp)` contra o Baseline legado (`libero_goal_10tasks_10seeds` / `k32_scratch`) **está confundido pelo desalinhamento de `paraphrase_prompts` nas tarefas 1–5 do YAML legado** (ver Seção 4.1); portanto, **nunca** atribuir `+51,2 pp` (ou \"100% do salto\") ao *augmentation* de paráfrases sem separar esse confundimento.")
    L.append("")

    # Section 6: Systems, E2E Speedup & VRAM
    L.append("## 6. Latência Ponta a Ponta (`R=50`), Simulador 20 Hz e VRAM (Carregamento vs Alocada)")
    L.append("")
    sys_d = facts["systems"]
    L.append(f"Perfilamento via `torch.cuda.Event` + `torch.cuda.synchronize()` em `{sys_d['gpu_name']}` (`{sys_d['warmup_iters']}` warmup + `{sys_d['timed_iters']}` iterações medidas; `seq_len={sys_d['measured_seq_len']}`; `R=50` passos, `n_action_steps=10` $\\Rightarrow$ 5 chunks rápidos + 1 ciclo lento por janela de 50 passos de ambiente).")
    L.append("")
    L.append("| Configuração | Camadas | Estágio lento (ms) | Ponte (ms) | Chunk rápido (ms) | Janela 50 passos GPU (ms) | GPU efetiva (Hz) | VRAM alocada pico (GiB) | VRAM reservada/carreg. (GiB) |")
    L.append("| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |")
    for k, v in sys_d["profiles"].items():
        L.append(
            f"| `{k}` | {v['num_layers_active']} | {v['slow_stage_mean_ms']:.2f} (P99 {v['slow_stage_p99_ms']:.2f}) | "
            f"{v['bridge_mean_ms']:.2f} | {v['fast_chunk_mean_ms']:.2f} | {v['e2e_50steps_gpu_ms']:.2f} | "
            f"{v['effective_gpu_action_hz']:.1f} | **{v['peak_allocated_gib']:.2f}** ({v['peak_allocated_mib']:.0f} MiB) | "
            f"**{v['peak_reserved_gib']:.2f}** ({v['peak_reserved_mib']:.0f} MiB) |"
        )
    L.append("")
    sp = sys_d["speedups_r50"]
    L.append("- **Ganhos ponta a ponta (E2E) vs estágio lento sob `R=50`:**")
    L.append(f"  - `8B XAttn K=32` vs `Text-Comm 8B`: estágio lento **`{sp['8b_xattn_k32_vs_text8b_slow_ratio']:.2f}x`** mais rápido (`88,22` vs `35,96 ms`); **ganho ponta a ponta em throughput GPU = `{sp['8b_xattn_k32_vs_text8b_e2e_ratio']:.3f}x` (`+{sp['8b_xattn_k32_vs_text8b_e2e_gain_pct']:.1f}%`)** (`558,27` vs `506,01 ms` por 50 passos).")
    L.append(f"  - `4B MLP-Pool K=4 EE` vs `Text-Comm 8B`: estágio lento **`{sp['4b_ee_vs_text8b_slow_ratio']:.2f}x`** (`88,22` vs `13,63 ms`); **ganho ponta a ponta = `{sp['4b_ee_vs_text8b_e2e_ratio']:.3f}x` (`+{sp['4b_ee_vs_text8b_e2e_gain_pct']:.1f}%`)** (`558,27` vs `483,63 ms` por 50 passos).")
    L.append(f"  - `4B MLP-Pool K=4 EE` vs `Text-Comm 4B`: estágio lento **`{sp['4b_ee_vs_text4b_slow_ratio']:.2f}x`** (`83,70` vs `13,63 ms`); **ganho ponta a ponta = `{sp['4b_ee_vs_text4b_e2e_ratio']:.3f}x` (`+{sp['4b_ee_vs_text4b_e2e_gain_pct']:.1f}%`)** (`554,25` vs `483,63 ms`).")
    L.append(f"  - `4B MLP-Pool K=4 EE` vs `8B XAttn K=32`: estágio lento **`{sp['4b_ee_vs_8b_xattn_k32_slow_ratio']:.2f}x`**; **ganho ponta a ponta = `{sp['4b_ee_vs_8b_xattn_k32_e2e_ratio']:.3f}x` (`+{sp['4b_ee_vs_8b_xattn_k32_e2e_gain_pct']:.1f}%`)** porque 5 chunks rápidos do SmolVLA (`5 × 94 ms ≈ 470 ms`) dominam o ciclo de 50 passos.")
    L.append("  - **Teto do simulador LIBERO:** o ambiente opera em malha fechada a **20 Hz fixos** (`50 ms/passo`), enquanto o throughput efetivo em GPU varia de `89,6 Hz` (`Text-Comm 8B`) a `103,4 Hz` (`4B MLP-Pool K=4 EE`).")
    L.append("- **VRAM alocada pós-poda vs VRAM reservada de carregamento:**")
    L.append("  - `Qwen3-VL-4B EE`: alocada cai `-36,7%` (`9,24` $\\to$ `5,85 GiB`), mas a **VRAM reservada de pico no carregamento permanece `9,18 GiB`** porque o modelo completo é carregado antes do truncamento em memória; para reduzir a VRAM de pico no carregamento em produção, é necessário serializar um checkpoint pré-truncado nas 18 primeiras camadas.")
    L.append("  - `Qwen3-VL-8B EE`: alocada cai `-44,1%` (`17,34` $\\to$ `9,69 GiB`), mas a **VRAM reservada de pico no carregamento permanece `17,25 GiB`** pelo mesmo motivo.")
    L.append("")

    # Section 7: TOST & Statistical Power
    L.append("## 7. Testes Pareados de Não-Inferioridade (TOST / Tango & Bootstrap) e Poder Estatístico ($N=80$)")
    L.append("")
    L.append("Para todas as comparações pareadas em $N=80$ episódios calibrados (`8 tarefas × 10 sementes`), relatamos: diferença pareada $\\hat{\\Delta}$, pares discordantes `n+/n-`, McNemar exato bicaudal, IC 95% e IC 90% por bootstrap pareado (`B=10.000`), e a **margem mínima de não-inferioridade $\\Delta_{\\min,\\text{NI}}$** (e de equivalência simétrica TOST $\\Delta_{\\min,\\text{TOST}}$) suportada a $\\alpha = 0{,}05$ pelo teste escore pareado de Tango (1998) e pelo limite inferior do IC 90% bootstrap.")
    L.append("")
    L.append("| Comparação ($N=80$) | Cand. vs Ref. | $\\Delta$ (pp) | `n+/n-` | McNemar $p$ | IC 95% boot (pp) | IC 90% boot (pp) | $\\Delta_{\\min,\\text{NI}}$ Tango (pp) | $\\Delta_{\\min,\\text{NI}}$ Boot (pp) | $\\Delta_{\\min,\\text{TOST}}$ Tango (pp) | Passa NI @10pp / @15pp |")
    L.append("| --- | --- | ---: | :---: | ---: | --- | --- | ---: | ---: | ---: | :---: |")
    for name, r in facts["tost_comparisons"].items():
        p10 = "Sim" if r["margins"]["10pp"]["tango_ni_p"] < 0.05 else "Não"
        p15 = "Sim" if r["margins"]["15pp"]["tango_ni_p"] < 0.05 else "Não"
        L.append(
            f"| {name} | {r['cand_rate_pct']:.1f}% vs {r['ref_rate_pct']:.1f}% | {r['delta_pp']:+.1f} | "
            f"{r['n_fixed']}/{r['n_broken']} | {r['mcnemar_p']:.4f} | "
            f"[{r['boot_ci95_pp'][0]:+.1f}, {r['boot_ci95_pp'][1]:+.1f}] | "
            f"[{r['boot_ci90_pp'][0]:+.1f}, {r['boot_ci90_pp'][1]:+.1f}] | "
            f"**{r['min_ni_margin_tango_pp']:.1f}** | {r['min_ni_margin_boot_pp']:.1f} | "
            f"{r['min_tost_margin_tango_pp']:.1f} | {p10} / {p15} |"
        )
    L.append("")
    L.append("### 7.1 Análise de Poder Estatístico Exato de McNemar para $N=80$ ($\\alpha = 0{,}05$ bicaudal)")
    L.append("")
    L.append("| Taxa de pares discordantes $p_{\\text{disc}}$ | Poder para $\\Delta=5$ pp | Poder para $\\Delta=10$ pp | Poder para $\\Delta=15$ pp | Poder para $\\Delta=20$ pp | MDE (80% poder) |")
    L.append("| ---: | ---: | ---: | ---: | ---: | ---: |")
    for pw in facts["power_n80"]:
        d = pw["power_by_delta_pp"]
        def f_(v: float | None) -> str:
            return "n/a" if v is None else f"{v:.1f}%"
        mde = "n/a" if pw["mde_80pct_power_pp"] is None else f"{pw['mde_80pct_power_pp']:.1f} pp"
        L.append(f"| {pw['p_disc']:.2f} | {f_(d['5pp'])} | {f_(d['10pp'])} | {f_(d['15pp'])} | {f_(d['20pp'])} | **{mde}** |")
    L.append("")
    pw_list = facts["power_n80"]
    p5_lo = min(r["power_by_delta_pp"]["5pp"] for r in pw_list)
    p5_hi = max(r["power_by_delta_pp"]["5pp"] for r in pw_list)
    p10_lo = min(r["power_by_delta_pp"]["10pp"] for r in pw_list)
    p10_hi = max(r["power_by_delta_pp"]["10pp"] for r in pw_list)
    mde_lo = min(r["mde_80pct_power_pp"] for r in pw_list)
    mde_hi = max(r["mde_80pct_power_pp"] for r in pw_list)
    tc_map = facts["tost_comparisons"]
    k4_s = tc_map["Goal: K=4 vs K=32 (Calibradas)"]["min_ni_margin_tango_pp"]
    k4_p = tc_map["Goal: K=4 vs K=32 (Paráfrase)"]["min_ni_margin_tango_pp"]
    ee_s = tc_map["Goal: 4B MLP-Pool K=4 EE vs 8B XAttn K=32 (Calibradas)"]["min_ni_margin_tango_pp"]
    ee_p = tc_map["Goal: 4B MLP-Pool K=4 EE vs 8B XAttn K=32 (Paráfrase)"]["min_ni_margin_tango_pp"]
    sp_s = tc_map["Spatial: MLP-Pool K=4 vs XAttn K=32 (Calibradas)"]["min_ni_margin_tango_pp"]
    sp_p = tc_map["Spatial: MLP-Pool K=4 vs XAttn K=32 (Paráfrase)"]["min_ni_margin_tango_pp"]
    L.append(
        f"- **Implicação estatística direta:** sob $N=80$ e discordância típica observada ($p_{{\\text{{disc}}}} \\in [0{{,}}10; 0{{,}}25]$), "
        f"o teste exato de McNemar possui poder reduzido (`{p5_lo:.1f}%–{p5_hi:.1f}%`) para detectar diferenças de `5 pp` e poder moderado a alto "
        f"(`{p10_lo:.1f}%–{p10_hi:.1f}%`) para `10 pp`, exigindo `MDE = {mde_lo:.1f}–{mde_hi:.1f} pp` para atingir `80%` de poder. "
        f"Por isso, $p \\ge 0{{,}}05$ **nunca** autoriza declarar equivalência exata ou compressão sem perda; deve-se reportar a margem mínima de "
        f"não-inferioridade suportada a $\\alpha=0{{,}}05$ (teste escore de Tango): `K=4 vs K=32` suporta $\\Delta_{{\\min,\\text{{NI}}}} = {k4_s:.1f}$ pp "
        f"(canônico) e `{k4_p:.1f}` pp (paráfrase); `4B MLP-Pool K=4 EE vs 8B XAttn K=32` suporta `{ee_s:.1f}` pp (canônico) e `{ee_p:.1f}` pp (paráfrase); "
        f"já `Spatial MLP-Pool K=4 vs XAttn K=32` exige `{sp_s:.1f}` pp (canônico) e `{sp_p:.1f}` pp (paráfrase)."
    )
    L.append("")

    # Section 8: Offline CPU 8-class Linear Probe
    L.append("## 8. Sonda Linear Discreta de 8 Classes em CPU (`t=0` em `cache/libero_goal_gen_v1/sender_cache`)")
    L.append("")
    if cache_info.get("status") == "ok":
        L.append(f"Executada em CPU em `{cache_info['elapsed_s']:.2f} s` (`StandardScaler` + `LogisticRegression(C=1.0, max_iter=1000)` treinada **estritamente** nos shards `train` das tarefas `[0..7]` e avaliada nos shards `val` de `[0..7]`). Contagens de amostras por bucket: `{cache_info['bucket_sizes']}`.")
        L.append("")
        L.append("| Configuração da sonda linear (8 classes) | Amostras treino | Dim. | Val canônico (`k/n`, acc, IC 95%, F1) | Transferência para paráfrases inéditas (`k/n`, acc, IC 95%, F1) |")
        L.append("| --- | ---: | ---: | --- | --- |")
        for pname, pdata in cache_info["linear_probes"].items():
            evs = pdata["evals"]
            ev_c = evs.get("val_canon_t0") or evs.get("val_canon")
            ev_p = evs.get("val_para_t0") or evs.get("val_para") or evs.get("train_para_t0") or evs.get("train_para")
            def fmt(e: dict[str, Any] | None) -> str:
                if not e:
                    return "—"
                return (
                    f"{e['k']}/{e['n']} (**{e['accuracy_pct']:.1f}%**, "
                    f"IC {e['ci95_pct']}, F1={e['macro_f1']:.3f})"
                )
            L.append(f"| `{pname}` | {pdata['train_n']} | {pdata['feature_dim']} | {fmt(ev_c)} | {fmt(ev_p)} |")
        L.append("")
        L.append("- **Leitura honesta para a Discussão (baseline discreto de 3 bits / roteador de 8 classes):** uma sonda linear simples sobre a média dos estados de `Qwen3-VL-8B` em `t=0` separa as 8 tarefas calibradas com acurácia elevada (ver tabela acima), o que confirma que, em um domínio fechado de 8 tarefas estáticas, a informação de identidade de tarefa já é linearmente separável no emissor — reforçando o enquadramento honesto deste trabalho como calibração de interface latente em domínio fechado e motivando a comparação direta contra um roteador discreto de 3 bits como trabalho futuro / limitação metodológica explícita.")
    else:
        L.append("- Cache local indisponível; sonda linear não executada.")
    L.append("")

    # Section 9: eRank & Swapped reference numbers
    L.append("## 9. Síntese de Postos Efetivos (`eRank`) e Evidência Mecanicista (`K=4` $\\leftrightarrow$ `3,51`)")
    L.append("")
    L.append("Extraído de `outputs/icml_day2/literature_audit_supplements.json` (`100` amostras balanceadas de validação):")
    L.append("")
    L.append("| Variante | $K$ | Within-Packet eRank | Utilização (`eRank/K`) | Across-Task eRank (Centróides) | Cos Inter-Tarefa (Amostra / Centróide) | Cos Intra-Tarefa |")
    L.append("| --- | ---: | ---: | ---: | ---: | ---: | ---: |")
    for er in facts["erank_summary"]:
        L.append(
            f"| {er['label']} | {er['k']} | {er['within_mean']:.2f} ± {er['within_std']:.2f} | "
            f"{er['util_pct']:.1f}% | **{er['across_centroids']:.2f}** | "
            f"{er['inter_sample']:+.4f} / {er['inter_centroid']:+.4f} | {er['intra']:+.4f} |"
        )
    L.append("")
    return "\n".join(L)


def main() -> None:
    t_start = time.perf_counter()
    DOCS_PAPER.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(BOOT_SEED)

    # Read existing reproducibility & literature audit manifests
    repro = json.loads((OUTPUTS_ROOT / "icml_day2" / "reproducibility_manifest.json").read_text(encoding="utf-8"))
    day2_rep = json.loads((OUTPUTS_ROOT / "icml_day2_final_report.json").read_text(encoding="utf-8"))
    lit_supp = json.loads((OUTPUTS_ROOT / "icml_day2" / "literature_audit_supplements.json").read_text(encoding="utf-8"))

    ckpts = inspect_checkpoints()
    cfg_man = inspect_configs_and_manifests()
    src_verb = inspect_source_verbatim()
    systems = audit_systems_and_e2e()
    tc_emp = audit_text_comm_empirical_samples()
    cache_probe = audit_cache_and_linear_probe()

    # Key TOST & Non-Inferiority comparisons (N=80 calibrated tasks)
    tost_specs = [
        ("Goal: K=4 vs K=32 (Calibradas)", "libero_goal_gen_v1", "latent_bridge_correct", "libero_goal_gen_v1_k4", "latent_bridge_correct"),
        ("Goal: K=4 vs K=32 (Paráfrase)", "libero_goal_gen_v1", "latent_bridge_paraphrase", "libero_goal_gen_v1_k4", "latent_bridge_paraphrase"),
        ("Goal: K=8 vs K=32 (Calibradas)", "libero_goal_gen_v1", "latent_bridge_correct", "libero_goal_gen_v1_k8", "latent_bridge_correct"),
        ("Goal: K=2 vs K=32 (Calibradas)", "libero_goal_gen_v1", "latent_bridge_correct", "libero_goal_gen_v1_k2", "latent_bridge_correct"),
        ("Goal: K=1 vs K=32 (Calibradas)", "libero_goal_gen_v1", "latent_bridge_correct", "libero_goal_gen_v1_k1", "latent_bridge_correct"),
        ("Goal: 4B MLP-Pool K=4 EE vs 8B XAttn K=32 (Calibradas)", "libero_goal_gen_v1", "latent_bridge_correct", "libero_goal_pareto_4b_mlp_k4_earlyexit", "latent_bridge_correct"),
        ("Goal: 4B MLP-Pool K=4 EE vs 8B XAttn K=32 (Paráfrase)", "libero_goal_gen_v1", "latent_bridge_paraphrase", "libero_goal_pareto_4b_mlp_k4_earlyexit", "latent_bridge_paraphrase"),
        ("Goal: 4B XAttn K=32 vs 8B XAttn K=32 (Calibradas)", "libero_goal_gen_v1", "latent_bridge_correct", "libero_goal_gen_v1_qwen4b", "latent_bridge_correct"),
        ("Goal: 4B XAttn K=32 vs 8B XAttn K=32 (Paráfrase)", "libero_goal_gen_v1", "latent_bridge_paraphrase", "libero_goal_gen_v1_qwen4b", "latent_bridge_paraphrase"),
        ("Goal: 8B MLP-Pool K=4 Dual vs 8B XAttn K=32 (Calibradas)", "libero_goal_gen_v1", "latent_bridge_correct", "libero_goal_pareto_8b_mlp_k4", "latent_bridge_correct"),
        ("Goal: 8B MLP-Pool K=4 Dual vs 8B XAttn K=32 (Paráfrase)", "libero_goal_gen_v1", "latent_bridge_paraphrase", "libero_goal_pareto_8b_mlp_k4", "latent_bridge_paraphrase"),
        ("Spatial: MLP-Pool K=4 vs XAttn K=32 (Calibradas)", "libero_spatial_gen_v1_xattn", "latent_bridge_correct", "libero_spatial_gen_v1_mlp_k4", "latent_bridge_correct"),
        ("Spatial: MLP-Pool K=4 vs XAttn K=32 (Paráfrase)", "libero_spatial_gen_v1_xattn", "latent_bridge_paraphrase", "libero_spatial_gen_v1_mlp_k4", "latent_bridge_paraphrase"),
    ]
    tost_comparisons: dict[str, Any] = {}
    for label, r_exp, r_c, c_exp, c_c in tost_specs:
        tost_comparisons[label] = detailed_pair_audit(r_exp, r_c, c_exp, c_c, rng)

    anomalies = {
        "goal_8b_mlpk4_vs_xattn_seen": detailed_pair_audit("libero_goal_gen_v1", "latent_bridge_correct", "libero_goal_pareto_8b_mlp_k4", "latent_bridge_correct", rng),
        "goal_8b_mlpk4_vs_xattn_para": detailed_pair_audit("libero_goal_gen_v1", "latent_bridge_paraphrase", "libero_goal_pareto_8b_mlp_k4", "latent_bridge_paraphrase", rng),
        "goal_4b_ee_vs_xattn_seen": detailed_pair_audit("libero_goal_gen_v1", "latent_bridge_correct", "libero_goal_pareto_4b_mlp_k4_earlyexit", "latent_bridge_correct", rng),
        "goal_4b_ee_vs_xattn_para": detailed_pair_audit("libero_goal_gen_v1", "latent_bridge_paraphrase", "libero_goal_pareto_4b_mlp_k4_earlyexit", "latent_bridge_paraphrase", rng),
        "pareto_4b_ee_vs_4b_dual_seen": detailed_pair_audit("libero_goal_pareto_4b_mlp_k4", "latent_bridge_correct", "libero_goal_pareto_4b_mlp_k4_earlyexit", "latent_bridge_correct", rng),
        "pareto_8b_ee_vs_8b_dual_seen": detailed_pair_audit("libero_goal_pareto_8b_mlp_k4", "latent_bridge_correct", "libero_goal_pareto_8b_mlp_k4_earlyexit", "latent_bridge_correct", rng),
        "trackE_parageom_vs_paraonly_para": detailed_pair_audit("libero_goal_ablation_para_only_ortho", "latent_bridge_paraphrase", "libero_goal_ablation_para_geom_no_oracle", "latent_bridge_paraphrase", rng),
        "trackE_full_vs_parageom_para": detailed_pair_audit("libero_goal_ablation_para_geom_no_oracle", "latent_bridge_paraphrase", "libero_goal_gen_v1", "latent_bridge_paraphrase", rng),
        "norm_matched_noise": audit_norm_matched_noise(),
        "r50_reconciliation": audit_r50_reconciliation(rng),
        "paraphrase_confound_probe": [],
    }
    for exp_c in (
        "libero_goal_10tasks_10seeds",
        "libero_goal_10tasks_k32_scratch",
        "libero_goal_ablation_para_only_ortho",
        "libero_goal_ablation_para_geom_no_oracle",
        "libero_goal_gen_v1",
    ):
        eps_p = load_episodes(exp_c, "latent_bridge_paraphrase", "seen_tasks")
        by_t = [sum(bool(e["success"]) for e in eps_p if int(e["task_id"]) == t) for t in range(8)]
        aligned_k = by_t[0] + by_t[6] + by_t[7]
        t1 = [e for e in eps_p if int(e["task_id"]) == 1]
        t4 = [e for e in eps_p if int(e["task_id"]) == 4]
        t5 = [e for e in eps_p if int(e["task_id"]) == 5]
        anomalies["paraphrase_confound_probe"].append(
            {
                "experiment": exp_c,
                "per_task_succ": by_t,
                "total_seen": sum(by_t),
                "aligned_067_k": aligned_k,
                "aligned_067_pct": round(100.0 * aligned_k / 30.0, 2),
                "t1_min_stv": round(float(np.mean([e["causal_probe"]["min_dist_stove_m"] for e in t1])), 4),
                "t4_drawer_delta": round(float(np.mean([e["causal_probe"]["max_drawer_joint_delta"] for e in t4])), 4),
                "t5_plate_disp": round(float(np.mean([e["causal_probe"]["plate_displacement_m"] for e in t5])), 4),
            }
        )

    # Track E summary rows
    track_e_rows = []
    ckpt_map_te = {
        "libero_goal_10tasks_10seeds": "libero_goal_10tasks",
        "libero_goal_10tasks_k32_scratch": "libero_goal_10tasks_k32_scratch",
        "libero_goal_ablation_para_only_ortho": "libero_goal_ablation_para_only_ortho",
        "libero_goal_ablation_para_geom_no_oracle": "libero_goal_ablation_para_geom_no_oracle",
        "libero_goal_gen_v1": "libero_goal_gen_v1",
    }
    for r in day2_rep.get("section6_genv1_disentanglement", []):
        ck = ckpts.get(ckpt_map_te.get(r["key"], r["key"]), {})
        sc = r["seen_correct"]
        ps = r["paraphrase_seen"]
        track_e_rows.append(
            {
                "key": r["key"],
                "label": r["label"],
                "para_cache": "Sim" if r["paraphrase_cache"] == "Yes" else "Não",
                "w_ortho": str(r["weight_ortho"]).replace(".", ","),
                "w_geom": str(r["geometry_preserve_weight"]).replace(".", ","),
                "w_oracle": str(r["oracle_distill_weight"]).replace(".", ","),
                "global_step": ck.get("global_step"),
                "best_epoch": ck.get("epoch"),
                "alpha": f"{ck['alpha']:.4f}".replace(".", ",") if ck.get("alpha") is not None else "—",
                "seen_str": f"{100*sc['success_rate']:.1f}% ({sc['num_success']}/{sc['num_episodes']})",
                "para_str": f"{100*ps['success_rate']:.1f}% ({ps['num_success']}/{ps['num_episodes']})",
            }
        )

    # eRank summary from literature_audit_supplements.json
    erank_rows = []
    a3 = lit_supp.get("analysis_3_effective_rank", {})
    for row in a3.get("bridges", []):
        k_val = int(row["num_latents"])
        wm = float(row["within_packet_erank"]["mean"])
        ws = float(row["within_packet_erank"]["std"])
        erank_rows.append(
            {
                "key": row["key"],
                "label": row["label"],
                "k": k_val,
                "within_mean": wm,
                "within_std": ws,
                "util_pct": 100.0 * wm / k_val,
                "across_centroids": float(row["across_task_erank"]["task_centroids_uncentered"]),
                "inter_sample": float(row["pairwise_cosine_pooled"]["inter_task_sample_mean"]),
                "inter_centroid": float(row["pairwise_cosine_pooled"]["centroid_off_diag_mean"]),
                "intra": float(row["pairwise_cosine_pooled"]["intra_task_sample_mean"]),
            }
        )

    # Read current git head cleanly without modifying anything
    import subprocess

    git_head = subprocess.check_output(["git", "rev-parse", "--short", "HEAD"], cwd=REPO_ROOT, text=True).strip()

    facts = {
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "elapsed_s": round(time.perf_counter() - t_start, 2),
        "repo_git_head": git_head,
        "day2_manifest_git": repro.get("git", {}),
        "checkpoints": ckpts,
        "configs": cfg_man,
        "source_verbatim": src_verb,
        "systems": systems,
        "text_comm_empirical": tc_emp,
        "anomalies": anomalies,
        "track_e_summary": track_e_rows,
        "tost_comparisons": tost_comparisons,
        "power_n80": compute_power_table(n=80, alpha=0.05),
        "cache_and_probe": cache_probe,
        "erank_summary": erank_rows,
    }

    json_path = DOCS_PAPER / "audit_facts.json"
    md_path = DOCS_PAPER / "FACTS_AND_SPECS.md"
    json_path.write_text(json.dumps(facts, indent=2, ensure_ascii=False), encoding="utf-8")
    md_text = render_markdown(facts)
    md_path.write_text(md_text, encoding="utf-8")

    # Self-verify zero placeholders
    bad = re.findall(r"\b(?:TBD|TODO|PREENCHER)\b|\?\?\?", md_text)
    if bad:
        raise RuntimeError(f"Placeholders detected in FACTS_AND_SPECS.md: {bad}")

    print(f"OK: wrote {md_path.relative_to(REPO_ROOT)} and {json_path.relative_to(REPO_ROOT)} in {facts['elapsed_s']}s")


if __name__ == "__main__":
    main()
