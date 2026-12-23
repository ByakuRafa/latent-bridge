#!/usr/bin/env python3
"""Publication-grade figure & table pipeline for the LatentBridge RTX 5090 study.

Every number rendered by this script is parsed from the JSON artefacts under ``outputs/``
(closed-loop episode logs, CUDA-event profiling dumps and consolidated reports). Statistics
are recomputed from episode-level outcomes:

* 95% Wilson score intervals on every success rate;
* exact two-sided McNemar tests on (task, seed)-paired outcomes;
* paired bootstrap 95% CIs on paired deltas (B = 10,000, fixed RNG seed);
* Holm-Bonferroni adjustment inside explicitly declared test families.

Outputs (non-destructive, only under ``outputs/figures/``)::

    outputs/figures/{en,pt}/figXX_*.{pdf,png}
    outputs/figures/tables_ieeetran.tex      (EN)  + tables_ieeetran_pt.tex (PT-BR)
    outputs/figures/FIGURES_GUIDE.md
    outputs/figures/computed_stats.json

Usage::

    python scripts/generate_paper_figures.py --lang both
"""

from __future__ import annotations

import argparse
import json
import math
import re
import sys
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402
from matplotlib.patches import Patch  # noqa: E402
from scipy import stats  # noqa: E402

ROOT = Path(__file__).resolve().parents[2]
FIG_ROOT = ROOT / "outputs" / "figures"

SINGLE_COL = 3.5
DOUBLE_COL = 7.16
BOOT_B = 10_000
BOOT_SEED = 20261216
Z95 = 1.959963984540054
SEEN = "seen_tasks"
HELD = "held_out_tasks"

# ----------------------------------------------------------------------------------------------
# Experiment registry (directory names only -- no metrics are hard-coded).
# ----------------------------------------------------------------------------------------------
GOAL_BASE = "libero_goal_10tasks_10seeds"  # warm-start baseline + Text-Comm 8B + Oracle
GOAL_SCRATCH = "libero_goal_10tasks_k32_scratch"
GENV1 = "libero_goal_gen_v1"
GENV1_K = {1: "libero_goal_gen_v1_k1", 2: "libero_goal_gen_v1_k2", 4: "libero_goal_gen_v1_k4",
           8: "libero_goal_gen_v1_k8", 32: GENV1}
LEGACY_K = {8: "libero_goal_10tasks_k8_10seeds", 16: "libero_goal_10tasks_k16_10seeds",
            32: GOAL_SCRATCH}
GENV1_MLP32 = "libero_goal_gen_v1_mlp_pool"
GENV1_L18 = "libero_goal_gen_v1_layer18_only"
GENV1_L36 = "libero_goal_gen_v1_layer36_only"
GENV1_4B = "libero_goal_gen_v1_qwen4b"
REFRESH = "libero_goal_gen_v1_refresh_curve"
ROUTER = "libero_goal_hybrid_router"
P8_MLP4 = "libero_goal_pareto_8b_mlp_k4"
P8_MLP4_EE = "libero_goal_pareto_8b_mlp_k4_earlyexit"
P4_MLP4 = "libero_goal_pareto_4b_mlp_k4"
P4_MLP4_EE = "libero_goal_pareto_4b_mlp_k4_earlyexit"
ABL_PARA = "libero_goal_ablation_para_only_ortho"
ABL_GEOM = "libero_goal_ablation_para_geom_no_oracle"
MULTI = "libero_multisuite_gen_v1"
ZEROSHOT = "libero_zeroshot_v2"
SP_X = "libero_spatial_gen_v1_xattn"
SP_M = "libero_spatial_gen_v1_mlp_k4"

FINAL_REPORT = "outputs/icml_day2_final_report.json"
OVERNIGHT = "outputs/overnight_icml_report.json"
CUDA_RAW = "outputs/icml_day2/cuda_profiling_raw.json"
CUDA_SUMMARY = "outputs/icml_day2/cuda_profiling_summary.json"
FORENSIC = "outputs/icml_day2/forensic_audit.json"
REPRO = "outputs/icml_day2/reproducibility_manifest.json"
LIT_SUPP = "outputs/icml_day2/literature_audit_supplements.json"

COR = "latent_bridge_correct"
PARA = "latent_bridge_paraphrase"
TWO_STAGE_TASK = 3  # analysis focus task for the refresh-cadence panel (config, not a metric)

# Okabe-Ito colour-blind-safe palette
OI = {
    "black": "#000000", "orange": "#E69F00", "sky": "#56B4E9", "green": "#009E73",
    "yellow": "#F0E442", "blue": "#0072B2", "vermillion": "#D55E00", "purple": "#CC79A7",
    "grey": "#999999", "dgrey": "#555555", "lgrey": "#E6E6E6",
}

COND_STYLE = {
    "ambig": (OI["grey"], ("Ambiguous (no bridge)", "Ambíguo (sem ponte)")),
    "null": (OI["dgrey"], ("Learned Null", "Nulo aprendido")),
    "swapped": (OI["purple"], ("Swapped latent", "Latente trocado")),
    "text8b": (OI["vermillion"], ("Text-Comm (8B)", "Text-Comm (8B)")),
    "xattn": (OI["blue"], ("LatentBridge Correct (XAttn K=32)",
                           "LatentBridge Correto (XAttn K=32)")),
    "xattn_para": (OI["sky"], ("LatentBridge Paraphrase (XAttn K=32)",
                               "LatentBridge Paráfrase (XAttn K=32)")),
    "mlpk4": (OI["green"], ("LatentBridge Compact (8B MLP-Pool K=4)",
                            "LatentBridge Compacto (8B MLP-Pool K=4)")),
    "oracle": (OI["orange"], ("Oracle Text", "Texto Oráculo")),
}

_LANG = "en"


def set_lang(lang: str) -> None:
    global _LANG
    _LANG = lang


def t(en: str, pt: str) -> str:
    return pt if _LANG == "pt" else en


def dec(s: str) -> str:
    return s.replace(".", ",") if _LANG == "pt" else s


def fpct(x: float, nd: int = 1, sign: bool = False) -> str:
    s = f"{100 * x:+.{nd}f}" if sign else f"{100 * x:.{nd}f}"
    return dec(s) + "%"


def fpp(x: float, nd: int = 1) -> str:
    return dec(f"{100 * x:+.{nd}f}").replace("-", "\u2212") + " pp"


def fnum(x: float, nd: int = 2) -> str:
    return dec(f"{x:.{nd}f}")


def fp(p: float) -> str:
    """Exact p-value formatting; never renders an exact zero."""
    if p <= 0:
        s = "< 1e-300"
    elif p < 1e-4:
        s = f"{p:.2e}"
    elif p >= 0.9995:
        s = "1.00"
    else:
        s = f"{p:.3g}"
    return dec(s)


def p_eq(p: float, holm: bool = False) -> str:
    name = r"$p_{\mathrm{Holm}}$" if holm else r"$p$"
    v = fp(p)
    return f"{name} {v}" if v.startswith("<") else f"{name} = {v}"


# ----------------------------------------------------------------------------------------------
# Statistics
# ----------------------------------------------------------------------------------------------
@dataclass(frozen=True)
class Rate:
    k: int
    n: int

    @property
    def p(self) -> float:
        return self.k / self.n if self.n else 0.0

    @property
    def ci(self) -> tuple[float, float]:
        return wilson(self.k, self.n)

    @property
    def err(self) -> tuple[float, float]:
        lo, hi = self.ci
        return (self.p - lo, hi - self.p)

    def as_dict(self) -> dict[str, float]:
        lo, hi = self.ci
        return {"k": self.k, "n": self.n, "rate": round(self.p, 6),
                "wilson_lo": round(lo, 6), "wilson_hi": round(hi, 6)}

    def txt(self) -> str:
        lo, hi = self.ci
        return f"{fpct(self.p)} [{fnum(100 * lo, 1)}, {fnum(100 * hi, 1)}] ({self.k}/{self.n})"


def wilson(k: int, n: int, z: float = Z95) -> tuple[float, float]:
    if n <= 0:
        return (0.0, 0.0)
    p = k / n
    z2 = z * z
    denom = 1.0 + z2 / n
    center = (p + z2 / (2 * n)) / denom
    half = z * math.sqrt(p * (1 - p) / n + z2 / (4 * n * n)) / denom
    return (max(0.0, center - half), min(1.0, center + half))


def mcnemar_exact(n_fixed: int, n_broken: int) -> float:
    n = n_fixed + n_broken
    if n == 0:
        return 1.0
    return float(min(1.0, 2.0 * stats.binom.cdf(min(n_fixed, n_broken), n, 0.5)))


def holm(pvals: list[float]) -> list[float]:
    m = len(pvals)
    order = np.argsort(pvals)
    adj = np.empty(m)
    running = 0.0
    for rank, idx in enumerate(order):
        val = min(1.0, (m - rank) * pvals[idx])
        running = max(running, val)
        adj[idx] = running
    return adj.tolist()


@dataclass
class Paired:
    label: str
    n_pairs: int
    n_fixed: int  # reference failed, candidate succeeded
    n_broken: int  # reference succeeded, candidate failed
    delta: float
    boot_lo: float
    boot_hi: float
    p: float
    p_holm: float = float("nan")
    family: str = ""

    def as_dict(self) -> dict[str, Any]:
        d = {k: getattr(self, k) for k in ("label", "n_pairs", "n_fixed", "n_broken", "family")}
        d.update({"delta": round(self.delta, 6), "boot_ci95": [round(self.boot_lo, 6),
                                                                round(self.boot_hi, 6)],
                  "mcnemar_exact_p": self.p, "holm_p": self.p_holm})
        return d


def paired_test(ref: dict, cand: dict, label: str) -> Paired:
    keys = sorted(set(ref) & set(cand))
    if not keys:
        raise ValueError(f"No overlapping (task, seed) pairs for {label}")
    x = np.array([ref[k] for k in keys], dtype=float)
    y = np.array([cand[k] for k in keys], dtype=float)
    d = y - x
    rng = np.random.default_rng(BOOT_SEED)
    boots = d[rng.integers(0, len(d), size=(BOOT_B, len(d)))].mean(axis=1)
    lo, hi = np.percentile(boots, [2.5, 97.5])
    nf = int(((x == 0) & (y == 1)).sum())
    nb = int(((x == 1) & (y == 0)).sum())
    return Paired(label, len(keys), nf, nb, float(d.mean()), float(lo), float(hi),
                  mcnemar_exact(nf, nb))


def apply_holm(tests: list[Paired], family: str) -> list[Paired]:
    adj = holm([tt.p for tt in tests])
    for tt, a in zip(tests, adj):
        tt.p_holm = a
        tt.family = f"{family} (m={len(tests)})"
    return tests


def auroc(pos: np.ndarray, neg: np.ndarray) -> float:
    """P(pos > neg) + 0.5 P(tie) (Mann-Whitney formulation)."""
    gt = (pos[:, None] > neg[None, :]).mean()
    eq = (pos[:, None] == neg[None, :]).mean()
    return float(gt + 0.5 * eq)


# ----------------------------------------------------------------------------------------------
# Data store with automatic provenance tracking
# ----------------------------------------------------------------------------------------------
class Store:
    def __init__(self, root: Path) -> None:
        self.root = root
        self._cache: dict[str, Any] = {}
        self.current = "global"
        self.sources: dict[str, set[str]] = defaultdict(set)
        self.numbers: dict[str, list[str]] = defaultdict(list)
        self.tests: dict[str, Paired] = {}
        self.rates: dict[str, dict[str, float]] = {}
        self.crosschecks: list[dict[str, Any]] = []
        self.record = True

    def load(self, rel: str) -> Any:
        if rel not in self._cache:
            path = self.root / rel
            if not path.exists():
                raise FileNotFoundError(f"Required JSON missing: {path}")
            self._cache[rel] = json.loads(path.read_text())
        self.sources[self.current].add(rel)
        return self._cache[rel]

    def results(self, exp: str) -> dict:
        return self.load(f"outputs/{exp}/results/closed_loop_results.json")

    def episodes(self, exp: str, cond: str, split: str | None = None,
                 tasks: list[int] | None = None, success: bool | None = None) -> list[dict]:
        eps = [e for e in self.results(exp)["episodes"] if e["condition"] == cond]
        if not eps:
            raise KeyError(f"{exp}: condition '{cond}' has no episodes")
        if split is not None:
            eps = [e for e in eps if e["split_group"] == split]
        if tasks is not None:
            eps = [e for e in eps if e["task_id"] in tasks]
        if success is not None:
            eps = [e for e in eps if bool(e["success"]) == success]
        return eps

    def outcomes(self, exp: str, cond: str, split: str | None = SEEN) -> dict:
        return {(e["task_id"], e["seed"]): bool(e["success"])
                for e in self.episodes(exp, cond, split)}

    def rate(self, exp: str, cond: str, split: str | None = None,
             tasks: list[int] | None = None) -> Rate:
        eps = self.episodes(exp, cond, split, tasks)
        r = Rate(sum(bool(e["success"]) for e in eps), len(eps))
        if self.record:
            key = f"{exp}|{cond}|{split or 'all'}|{tasks if tasks is not None else '*'}"
            self.rates[key] = r.as_dict()
            if split is not None and tasks is None:
                self._crosscheck_rate(exp, cond, split, r)
        return r

    def _crosscheck_rate(self, exp: str, cond: str, split: str, r: Rate) -> None:
        bc = self.results(exp).get("by_condition", {}).get(cond, {})
        ref = bc.get("by_split_group", {}).get(split)
        if not ref:
            return
        lo, hi = r.ci
        ok = (ref["num_success"] == r.k and ref["num_episodes"] == r.n
              and abs(ref["success_ci95_low"] - lo) < 6e-5
              and abs(ref["success_ci95_high"] - hi) < 6e-5)
        self.crosschecks.append({"kind": "wilson", "item": f"{exp}:{cond}:{split}", "ok": ok})

    def split_tasks(self, exp: str, split: str) -> list[int]:
        return sorted({e["task_id"] for e in self.results(exp)["episodes"]
                       if e["split_group"] == split})

    def test(self, key: str, ref: tuple, cand: tuple, split: str | None = SEEN) -> Paired:
        """Paired test; delta = candidate - reference. ref/cand = (exp, cond)."""
        pt = paired_test(self.outcomes(*ref, split), self.outcomes(*cand, split), key)
        self.tests[key] = pt
        return pt

    def note(self, text: str) -> None:
        if self.record:
            self.numbers[self.current].append(text)

    def report(self) -> dict:
        return self.load(FINAL_REPORT)

    def overnight_exp(self, key: str) -> dict | None:
        for e in self.load(OVERNIGHT)["experiments"]:
            if e["key"] == key:
                return e
        return None

    def payload_kib(self, exp: str) -> tuple[int, float]:
        """(num_latents, BF16 payload KiB) from run metadata, falling back to reports."""
        bc = self.results(exp).get("metadata", {}).get("bridge_config")
        if bc and bc.get("num_latents") and bc.get("d_out"):
            return int(bc["num_latents"]), bc["num_latents"] * bc["d_out"] * 2 / 1024.0
        ov = self.overnight_exp(exp)
        if ov and ov.get("num_latents") and ov.get("payload_kib"):
            return int(ov["num_latents"]), float(ov["payload_kib"])
        for row in self.report()["section4_pareto_edge_hero"]:
            if row["key"] == exp:
                return int(row["num_latents"]), float(row["payload_kib"])
        raise KeyError(f"Cannot resolve payload_kib for {exp}")


# ----------------------------------------------------------------------------------------------
# Plot helpers
# ----------------------------------------------------------------------------------------------
def setup_style() -> None:
    plt.rcParams.update({
        "font.family": "sans-serif",
        "font.sans-serif": ["Liberation Sans", "Nimbus Sans", "Arial", "DejaVu Sans"],
        "mathtext.fontset": "dejavusans",
        "font.size": 8,
        "axes.titlesize": 8.5,
        "axes.titleweight": "bold",
        "axes.titlelocation": "left",
        "axes.labelsize": 8,
        "xtick.labelsize": 7,
        "ytick.labelsize": 7,
        "legend.fontsize": 6.8,
        "legend.frameon": False,
        "legend.handlelength": 1.4,
        "legend.borderaxespad": 0.3,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.linewidth": 0.6,
        "axes.axisbelow": True,
        "grid.linewidth": 0.4,
        "grid.color": "#D9D9D9",
        "xtick.major.width": 0.6,
        "ytick.major.width": 0.6,
        "xtick.major.size": 2.5,
        "ytick.major.size": 2.5,
        "lines.linewidth": 1.1,
        "errorbar.capsize": 1.6,
        "hatch.linewidth": 0.5,
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
        "savefig.dpi": 300,
        "figure.dpi": 150,
    })


def ygrid(ax) -> None:
    ax.yaxis.grid(True)
    ax.xaxis.grid(False)


def xgrid(ax) -> None:
    ax.xaxis.grid(True)
    ax.yaxis.grid(False)


FIG_ALIASES = {
    "fig04_pareto_edge_hero": "fig04_pareto_latency_accuracy_vram",
    "fig06_gen_v1_disentanglement_and_mcnemar": "fig06_calibration_ablation_and_geometry",
}


def save(fig, name: str, lang: str, written: list[Path]) -> None:
    out = FIG_ROOT / lang
    out.mkdir(parents=True, exist_ok=True)
    names = [name] + ([FIG_ALIASES[name]] if name in FIG_ALIASES else [])
    for nm in names:
        for ext in ("pdf", "png"):
            path = out / f"{nm}.{ext}"
            fig.savefig(path, bbox_inches="tight", pad_inches=0.12, dpi=300)
            written.append(path)
    plt.close(fig)


def bracket(ax, x1: float, x2: float, y: float, text: str, h: float = 1.6,
            color: str = "black", fs: float = 6.2) -> None:
    ax.plot([x1, x1, x2, x2], [y - h, y, y, y - h], lw=0.6, color=color, clip_on=False)
    ax.text((x1 + x2) / 2, y + 0.6, text, ha="center", va="bottom", fontsize=fs, color=color)


def rate_bar(ax, x, rate: Rate, width, color, hatch=None, alpha=1.0, label=None,
             value_fs=6.0, value=True, rot=90, edge=None):
    ax.bar(x, 100 * rate.p, width, color=color, alpha=alpha, hatch=hatch, label=label,
           edgecolor=edge or (color if hatch is None else "white"), linewidth=0.4, zorder=2)
    lo, hi = rate.err
    ax.errorbar(x, 100 * rate.p, yerr=[[100 * lo], [100 * hi]], fmt="none", ecolor="black",
                elinewidth=0.6, capsize=1.4, zorder=3)
    if value:
        top = 100 * rate.ci[1] + 1.2
        ax.text(x, top, dec(f"{100 * rate.p:.1f}"), ha="center", va="bottom", fontsize=value_fs,
                rotation=rot, zorder=4)


def stars(p: float) -> str:
    if p < 1e-3:
        return "***"
    if p < 1e-2:
        return "**"
    if p < 0.05:
        return "*"
    return "n.s."


def sig_label(tt: Paired, short: bool = False) -> str:
    if tt.p_holm < 0.05:
        return f"{fpp(tt.delta)}, {p_eq(tt.p_holm, True)}" if not short else \
            f"{stars(tt.p_holm)} {p_eq(tt.p_holm, True)}"
    return f"n.s. ({p_eq(tt.p_holm, True)})"


def cname(key: str) -> str:
    return t(*COND_STYLE[key][1])


def panel_note(ax, text: str, y: float = -0.32, fs: float = 6.0) -> None:
    ax.text(0.0, y, text, transform=ax.transAxes, fontsize=fs, ha="left", va="top",
            color="#333333")


# ----------------------------------------------------------------------------------------------
# Figure 01 -- master dual-suite comparison
# ----------------------------------------------------------------------------------------------
FIG01_CONDS = {
    "goal": [("ambig", GENV1, "vla_alone_ambiguous"), ("null", GENV1, "learned_null"),
             ("swapped", GENV1, "latent_bridge_swapped"), ("text8b", GOAL_BASE, "text_comm"),
             ("xattn", GENV1, COR), ("xattn_para", GENV1, PARA), ("mlpk4", P8_MLP4, COR),
             ("oracle", GOAL_BASE, "vla_oracle_text")],
    "spatial": [("ambig", SP_X, "vla_alone_ambiguous"), ("null", SP_X, "learned_null"),
                ("swapped", SP_X, "latent_bridge_swapped"), ("text8b", SP_X, "text_comm"),
                ("xattn", SP_X, COR), ("xattn_para", SP_X, PARA), ("mlpk4", SP_M, COR),
                ("oracle", SP_X, "vla_oracle_text")],
}
FIG01_MLP_PARA = {"goal": (P8_MLP4, PARA), "spatial": (SP_M, PARA)}


def suite_tests(S: Store, suite: str) -> dict[str, Paired]:
    c = {k: (e, cd) for k, e, cd in FIG01_CONDS[suite]}
    tests = {
        "xattn_vs_text": S.test(f"{suite}:xattn_vs_text8b_seen", c["text8b"], c["xattn"]),
        "xattn_vs_null": S.test(f"{suite}:xattn_vs_null_seen", c["null"], c["xattn"]),
        "xattn_vs_swapped": S.test(f"{suite}:xattn_vs_swapped_seen", c["swapped"], c["xattn"]),
        "mlp_vs_xattn": S.test(f"{suite}:mlpk4_vs_xattn_seen", c["xattn"], c["mlpk4"]),
        "mlp_vs_xattn_para": S.test(f"{suite}:mlpk4_vs_xattn_para",
                                    c["xattn_para"], FIG01_MLP_PARA[suite]),
    }
    apply_holm(list(tests.values()), f"Fig01 {suite} key comparisons")
    return tests


def fig01(S: Store, lang: str, written: list[Path]) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(DOUBLE_COL, 3.62), sharey=True)
    fig.subplots_adjust(wspace=0.06, top=0.79)
    titles = {"goal": "(a) LIBERO-Goal", "spatial": "(b) LIBERO-Spatial"}
    seen_ids = S.split_tasks(FIG01_CONDS["goal"][4][1], SEEN)
    held_ids = S.split_tasks(FIG01_CONDS["goal"][4][1], HELD)
    for ax, suite in zip(axes, ("goal", "spatial")):
        conds = FIG01_CONDS[suite]
        tests = suite_tests(S, suite)
        n_seeds = len({e["seed"] for e in S.results(conds[4][1])["episodes"]})
        x = np.arange(len(conds))
        w = 0.40
        for i, (key, exp, cond) in enumerate(conds):
            col = COND_STYLE[key][0]
            rs = S.rate(exp, cond, SEEN)
            rh = S.rate(exp, cond, HELD)
            rate_bar(ax, x[i] - w / 2, rs, w, col)
            rate_bar(ax, x[i] + w / 2, rh, w, col, hatch="//////", alpha=0.45)
            S.note(f"Fig01 {suite} {key}: seen {rs.txt()} | held-out {rh.txt()}")
        # significance brackets (Holm-adjusted exact McNemar, seen split)
        idx = {k: i for i, (k, _, _) in enumerate(conds)}
        specs = [("xattn_vs_text", idx["text8b"], idx["xattn"], 106, True),
                 ("mlp_vs_xattn", idx["xattn"], idx["mlpk4"], 120, False),
                 ("xattn_vs_null", idx["null"], idx["xattn"], 134, False)]
        for tk, a, b, y, two_line in specs:
            tt = tests[tk]
            lbl = sig_label(tt)
            if two_line and ", " in lbl:
                lbl = lbl.replace(", ", "\n", 1)
            bracket(ax, x[a] - w / 2, x[b] - w / 2, y, lbl, fs=5.7 if two_line else 6.0)
        for tk, tt in tests.items():
            S.note(f"Fig01 {suite} {tk}: {fpp(tt.delta)} boot95 [{fpp(tt.boot_lo)}, "
                   f"{fpp(tt.boot_hi)}], exact McNemar p={fp(tt.p)}, Holm p={fp(tt.p_holm)} "
                   f"(n_fixed={tt.n_fixed}, n_broken={tt.n_broken}, pairs={tt.n_pairs})")
        ax.set_xticks(x)
        ax.set_xticklabels([cname(k).replace(" (", "\n(") for k, _, _ in conds], rotation=40,
                           ha="right", rotation_mode="anchor", fontsize=6.4)
        ax.set_ylim(0, 148)
        ax.set_yticks(range(0, 101, 20))
        ax.spines["left"].set_bounds(0, 100)
        ygrid(ax)
        ax.set_title(f"{titles[suite]}  ({n_seeds} {t('seeds', 'sementes')})", pad=4)
        if suite == "goal":
            ax.set_ylabel(t("Success rate (%)", "Taxa de sucesso (%)"))
    handles = [Patch(facecolor="#777777",
                     label=t(f"Calibrated [{seen_ids[0]}..{seen_ids[-1]}]",
                             f"Calibradas [{seen_ids[0]}..{seen_ids[-1]}]")),
               Patch(facecolor="#777777", alpha=0.45, hatch="//////", edgecolor="white",
                     label=t(f"Uncalibrated [{held_ids[0]}, {held_ids[-1]}]",
                             f"Não calibradas [{held_ids[0]}, {held_ids[-1]}]"))]
    fig.legend(handles=handles, loc="upper center", ncol=2, bbox_to_anchor=(0.5, 0.96),
               fontsize=6.8)
    save(fig, "fig01_master_dual_suite_comparison", lang, written)


# ----------------------------------------------------------------------------------------------
# Figure 02 -- per-task heatmaps
# ----------------------------------------------------------------------------------------------
FIG02_ROWS = {
    "goal": [
        (("Baseline (warm-start)", "Baseline (warm-start)"), GOAL_BASE, COR),
        (("Revised cal. (XAttn K=32)", "Calib. revisada (XAttn K=32)"), GENV1, COR),
        (("Revised cal. (XAttn K=4)", "Calib. revisada (XAttn K=4)"), GENV1_K[4], COR),
        (("MLP-Pool K=32", "MLP-Pool K=32"), GENV1_MLP32, COR),
        (("Qwen3-VL-4B sender", "Emissor Qwen3-VL-4B"), GENV1_4B, COR),
        (("4B MLP-Pool K=4 (EE)", "4B MLP-Pool K=4 (EE)"), P4_MLP4_EE, COR),
        (("Text-Comm (8B)", "Text-Comm (8B)"), GOAL_BASE, "text_comm"),
        (("Text-Comm (4B)", "Text-Comm (4B)"), GENV1_4B, "text_comm"),
        (("Oracle Text", "Texto Oráculo"), GOAL_BASE, "vla_oracle_text"),
    ],
    "spatial": [
        (("Ambiguous", "Ambíguo"), SP_X, "vla_alone_ambiguous"),
        (("Learned Null", "Nulo aprendido"), SP_X, "learned_null"),
        (("Swapped", "Trocado"), SP_X, "latent_bridge_swapped"),
        (("Text-Comm (8B)", "Text-Comm (8B)"), SP_X, "text_comm"),
        (("XAttn K=32 (canon.)", "XAttn K=32 (canônico)"), SP_X, COR),
        (("XAttn K=32 (para.)", "XAttn K=32 (paráf.)"), SP_X, PARA),
        (("MLP-Pool K=4 (canon.)", "MLP-Pool K=4 (canônico)"), SP_M, COR),
        (("MLP-Pool K=4 (para.)", "MLP-Pool K=4 (paráf.)"), SP_M, PARA),
        (("Oracle Text", "Texto Oráculo"), SP_X, "vla_oracle_text"),
    ],
}


def task_matrix(S: Store, rows) -> tuple[np.ndarray, np.ndarray, np.ndarray, list[int]]:
    tasks = sorted({e["task_id"] for _, exp, _ in rows for e in S.results(exp)["episodes"]})
    K = np.zeros((len(rows), len(tasks)), int)
    N = np.zeros_like(K)
    for i, (_, exp, cond) in enumerate(rows):
        for j, tk in enumerate(tasks):
            eps = S.episodes(exp, cond, tasks=[tk])
            K[i, j] = sum(bool(e["success"]) for e in eps)
            N[i, j] = len(eps)
    return K, N, np.where(N > 0, K / np.maximum(N, 1), np.nan), tasks


def fig02(S: Store, lang: str, written: list[Path]) -> None:
    fig = plt.figure(figsize=(DOUBLE_COL, 3.15))
    outer = fig.add_gridspec(1, 2, width_ratios=[1, 1.08], wspace=0.68)
    inner_b = outer[0, 1].subgridspec(1, 2, width_ratios=[1, 0.055], wspace=0.06)
    cmap = plt.get_cmap("cividis")
    titles = {"goal": "(a) LIBERO-Goal", "spatial": "(b) LIBERO-Spatial"}
    im = None
    axes = [fig.add_subplot(outer[0, 0]), fig.add_subplot(inner_b[0, 0])]
    for ax, suite in zip(axes, ("goal", "spatial")):
        rows = FIG02_ROWS[suite]
        K, N, R, tasks = task_matrix(S, rows)
        im = ax.imshow(100 * R, cmap=cmap, vmin=0, vmax=100, aspect="auto")
        for i in range(K.shape[0]):
            for j in range(K.shape[1]):
                v = R[i, j]
                ax.text(j, i, f"{K[i, j]}/{N[i, j]}", ha="center", va="center", fontsize=5.3,
                        color="black" if v >= 0.55 else "white")
        ref_exp = rows[1][1]
        seen = S.split_tasks(ref_exp, SEEN)
        held = S.split_tasks(ref_exp, HELD)
        boundary = tasks.index(held[0]) - 0.5
        ax.axvline(boundary, color="white", lw=2.2)
        ax.axvline(boundary, color=OI["vermillion"], lw=0.9, ls="--")
        ax.set_xticks(range(len(tasks)))
        ax.set_xticklabels([str(tk) for tk in tasks])
        ax.set_yticks(range(len(rows)))
        ax.set_yticklabels([t(*lab) for lab, _, _ in rows], fontsize=6.4)
        ax.set_xlabel(t("Task ID", "ID da tarefa"))
        ax.tick_params(length=0)
        for sp in ax.spines.values():
            sp.set_visible(False)
        ax.text((len(seen) - 1) / 2, -0.68, t(f"Calibrated [{seen[0]}..{seen[-1]}]",
                                              f"Calibradas [{seen[0]}..{seen[-1]}]"),
                ha="center", va="bottom", fontsize=6.0)
        ax.text(boundary + len(held) / 2, -0.68,
                t("Uncalibrated", "Não calibr."), ha="center", va="bottom", fontsize=5.8,
                color=OI["vermillion"])
        ax.set_title(titles[suite], pad=16)
        mean_seen = R[:, : len(seen)].mean(axis=1)
        for i, (lab, exp, cond) in enumerate(rows):
            S.note(f"Fig02 {suite} {lab[0]}: per-task k = {K[i].tolist()} (n = {N[i].tolist()}), "
                   f"mean seen-task rate {fpct(mean_seen[i])}")
    cax = fig.add_subplot(inner_b[0, 1])
    cb = fig.colorbar(im, cax=cax)
    cb.set_label(t("Success rate (%)", "Taxa de sucesso (%)"), fontsize=7)
    cb.ax.tick_params(labelsize=6.5)
    cb.outline.set_linewidth(0.4)
    save(fig, "fig02_per_task_heatmap", lang, written)


# ----------------------------------------------------------------------------------------------
# Figure 03 -- rate-distortion
# ----------------------------------------------------------------------------------------------
def fig03(S: Store, lang: str, written: list[Path]) -> None:
    fig, ax = plt.subplots(figsize=(SINGLE_COL * 1.32, 2.9))
    Ks = sorted(GENV1_K)
    seen = {k: S.rate(GENV1_K[k], COR, SEEN) for k in Ks}
    para = {k: S.rate(GENV1_K[k], PARA, SEEN) for k in Ks}
    payload = {k: S.payload_kib(GENV1_K[k]) for k in Ks}
    per_lat = {round(v[1] / v[0], 6) for v in payload.values()}
    if len(per_lat) != 1:
        raise ValueError(f"Inconsistent payload per latent: {per_lat}")
    kib_per_latent = per_lat.pop()
    seen_tests = [S.test(f"rd:k{k}_vs_k32_seen", (GENV1, COR), (GENV1_K[k], COR))
                  for k in Ks if k != 32]
    para_tests = [S.test(f"rd:k{k}_vs_k32_para", (GENV1, PARA), (GENV1_K[k], PARA))
                  for k in Ks if k != 32]
    apply_holm(seen_tests, "Rate-distortion seen (K vs K=32)")
    apply_holm(para_tests, "Rate-distortion paraphrase (K vs K=32)")
    xs = np.array(Ks, float)

    def ribbon(rates, color, marker, label, ls="-"):
        y = np.array([100 * rates[k].p for k in Ks])
        lo = np.array([100 * rates[k].ci[0] for k in Ks])
        hi = np.array([100 * rates[k].ci[1] for k in Ks])
        ax.fill_between(xs, lo, hi, color=color, alpha=0.15, lw=0)
        ax.errorbar(xs, y, yerr=[y - lo, hi - y], color=color, marker=marker, ms=3.6, lw=1.1,
                    ls=ls, capsize=1.6, elinewidth=0.6, label=label, zorder=3)

    ribbon(seen, OI["blue"], "o", t("Revised cal. \u00b7 canonical [0..7]",
                                    "Calib. revisada \u00b7 canônico [0..7]"))
    ribbon(para, OI["sky"], "s", t("Revised cal. \u00b7 paraphrase [0..7]",
                                   "Calib. revisada \u00b7 paráfrase [0..7]"), "--")
    leg_k = sorted(LEGACY_K)
    legacy = {k: S.rate(LEGACY_K[k], COR, SEEN) for k in leg_k}
    ly = np.array([100 * legacy[k].p for k in leg_k])
    lerr = np.array([[100 * legacy[k].err[0] for k in leg_k], [100 * legacy[k].err[1]
                                                               for k in leg_k]])
    ax.errorbar(np.array(leg_k, float) * 1.07, ly, yerr=lerr, fmt="D", ms=3.2, mfc="white",
                mec=OI["dgrey"], ecolor=OI["dgrey"], elinewidth=0.6, capsize=1.4, lw=0,
                label=t("Legacy scratch (no para) \u00b7 canonical",
                        "Legado do zero (sem paráf.) \u00b7 canônico"), zorder=2)
    orc = S.rate(GOAL_BASE, "vla_oracle_text", SEEN)
    txt = S.rate(GOAL_BASE, "text_comm", SEEN)
    ax.axhline(100 * orc.p, color=OI["orange"], ls=(0, (4, 2)), lw=1.0)
    ax.axhline(100 * txt.p, color=OI["vermillion"], ls=(0, (4, 2)), lw=1.0)
    ax.text(1.0, 100 * orc.p + 1.2, t(f"Oracle text {fpct(orc.p)}", f"Texto oráculo "
                                      f"{fpct(orc.p)}"), color=OI["orange"], fontsize=6.4,
            ha="left", va="bottom")
    ax.text(1.0, 100 * txt.p + 1.2, t(f"Text-Comm 8B {fpct(txt.p)}", f"Text-Comm 8B "
                                      f"{fpct(txt.p)}"), color=OI["vermillion"],
            fontsize=6.4, ha="left", va="bottom")
    ax.set_xscale("log", base=2)
    ax.set_xticks([1, 2, 4, 8, 16, 32])
    ax.set_xticklabels(["1", "2", "4", "8", "16", "32"])
    ax.set_xlim(0.8, 40)
    ax.set_ylim(0, 104)
    ax.set_xlabel(t("Number of latent tokens K (log\u2082)", "Número de tokens latentes K "
                    "(log\u2082)"))
    ax.set_ylabel(t("Success rate on calibrated tasks [0..7] (%)",
                    "Taxa de sucesso em calibradas [0..7] (%)"))
    ygrid(ax)
    sec = ax.secondary_xaxis("top", functions=(lambda k: k * kib_per_latent,
                                               lambda p: p / kib_per_latent))
    pay_ticks = [k * kib_per_latent for k in (1, 2, 4, 8, 16, 32)]
    sec.set_xticks(pay_ticks)
    sec.set_xticklabels([dec(f"{p:.2f}".rstrip("0").rstrip(".")) for p in pay_ticks],
                        fontsize=6.5)
    sec.set_xlabel(t("BF16 payload per refresh (KiB)", "Carga útil BF16 por atualização (KiB)"),
                   fontsize=7)
    # Annotations: 8x compression point and K=2 degradation threshold
    k4 = seen_tests[Ks.index(4)]
    k2 = seen_tests[Ks.index(2)]
    comp = payload[32][1] / payload[4][1]
    ax.annotate(t(f"{comp:.0f}\u00d7 compression: K=4, {fnum(payload[4][1])} KiB\n"
                  f"{fpct(seen[4].p)} calib.; vs K=32 {fpp(k4.delta)},\n{p_eq(k4.p_holm, True)}"
                  f" (n.s., NI \u2264 10 pp)",
                  f"Compressão {comp:.0f}\u00d7: K=4, {fnum(payload[4][1])} KiB\n"
                  f"{fpct(seen[4].p)} calibr.; vs K=32 {fpp(k4.delta)},\n"
                  f"{p_eq(k4.p_holm, True)} (n.s., NI \u2264 10 pp)"),
                xy=(4, 100 * seen[4].p), xytext=(5.6, 30), fontsize=5.9, ha="left",
                arrowprops=dict(arrowstyle="-|>", lw=0.6, color="black", shrinkB=3),
                bbox=dict(boxstyle="round,pad=0.25", fc="white", ec=OI["blue"], lw=0.5))
    ax.annotate(t(f"Knee K=2: {fpp(k2.delta)} vs K=32\nexact McNemar {p_eq(k2.p)}\n"
                  f"({p_eq(k2.p_holm, True)}, m=4)",
                  f"Joelho K=2: {fpp(k2.delta)} vs K=32\nMcNemar exato {p_eq(k2.p)}\n"
                  f"({p_eq(k2.p_holm, True)}, m=4)"),
                xy=(2, 100 * seen[2].p), xytext=(1.05, 34), fontsize=5.9, ha="left",
                arrowprops=dict(arrowstyle="-|>", lw=0.6, color="black", shrinkB=3),
                bbox=dict(boxstyle="round,pad=0.25", fc="white", ec=OI["dgrey"], lw=0.5))
    ax.legend(loc="lower right", bbox_to_anchor=(1.0, 0.0), fontsize=6.2)
    for k in Ks:
        S.note(f"Fig03 K={k} ({fnum(payload[k][1])} KiB): seen {seen[k].txt()}, "
               f"para {para[k].txt()}")
    for tt in seen_tests + para_tests:
        S.note(f"Fig03 {tt.label}: {fpp(tt.delta)} [{fpp(tt.boot_lo)}, {fpp(tt.boot_hi)}], "
               f"exact p={fp(tt.p)}, Holm p={fp(tt.p_holm)}")
    for k in leg_k:
        S.note(f"Fig03 legacy scratch K={k}: seen {legacy[k].txt()}")
    save(fig, "fig03_rate_distortion_compression", lang, written)


# ----------------------------------------------------------------------------------------------
# Figure 04 -- Pareto / Pareto 4B Early-Exit
# ----------------------------------------------------------------------------------------------
PARETO_POINTS = [
    # id, (en, pt), coresident profile, bridge profile, (exp, cond)
    ("8b_x32", ("8B XAttn K=32", "8B XAttn K=32"), "qwen8b_full", "xattn_8b_k32_dual",
     (GENV1, COR)),
    ("8b_x4", ("8B XAttn K=4", "8B XAttn K=4"), "qwen8b_full", "xattn_8b_k4_dual",
     (GENV1_K[4], COR)),
    ("8b_m4", ("8B MLP K=4", "8B MLP K=4"), "qwen8b_full", "mlp_pool_8b_k4_dual",
     (P8_MLP4, COR)),
    ("8b_ee", ("8B MLP K=4 EE", "8B MLP K=4 EE"), "qwen8b_early_exit", "mlp_pool_8b_l18_k4",
     (P8_MLP4_EE, COR)),
    ("4b_x32", ("4B XAttn K=32", "4B XAttn K=32"), "qwen4b_full", "xattn_4b_k32_dual",
     (GENV1_4B, COR)),
    ("4b_m4", ("4B MLP K=4", "4B MLP K=4"), "qwen4b_full", "mlp_pool_4b_k4_dual",
     (P4_MLP4, COR)),
    ("4b_ee", ("4B MLP-Pool K=4 EE", "4B MLP-Pool K=4 EE"), "qwen4b_early_exit",
     "mlp_pool_4b_lmid_k4", (P4_MLP4_EE, COR)),
    ("txt8", ("Text-Comm 8B", "Text-Comm 8B"), "qwen8b_full", None, (GOAL_BASE, "text_comm")),
    ("txt4", ("Text-Comm 4B", "Text-Comm 4B"), "qwen4b_full", None, (GENV1_4B, "text_comm")),
]


def pareto_rows(S: Store) -> list[dict]:
    raw = S.load(CUDA_RAW)
    summ = S.load(CUDA_SUMMARY)
    rows = []
    for pid, lab, prof, bridge, (exp, cond) in PARETO_POINTS:
        cr = raw["coresident_raw_ms"][prof]
        mem = summ["coresident"][prof]["memory"]
        if bridge is None:
            lat = float(np.mean(cr["text_comm_ms"]))
            prefill = float("nan")
            bms = float("nan")
            payload = float("nan")
            k = 0
        else:
            prefill = float(np.mean(cr["slow_prefill_ms"]))
            bms = float(np.mean(raw["bridge_raw_ms"][bridge]))
            lat = prefill + bms
            binfo = summ["bridges"][bridge]
            payload = float(binfo["payload_kib"])
            k = int(binfo["num_latents"])
        rows.append({
            "id": pid, "label": lab, "profile": prof, "bridge": bridge, "exp": exp,
            "cond": cond, "latency_ms": lat, "prefill_ms": prefill, "bridge_ms": bms,
            "vram_gib": float(mem["peak_allocated_mb"]) / 1024.0,
            "vram_res_gib": float(mem["peak_reserved_mb"]) / 1024.0, "payload_kib": payload,
            "K": k, "seen": S.rate(exp, cond, SEEN), "para": (S.rate(exp, PARA, SEEN)
                                                              if bridge else None),
            "text": bridge is None, "sender": "4B" if "4b" in prof else "8B",
        })
    return rows


def pareto_frontier(points: list[tuple[float, float, str]]) -> list[tuple[float, float, str]]:
    best = -1.0
    front = []
    for x, y, pid in sorted(points):
        if y > best:
            front.append((x, y, pid))
            best = y
    return front


def fig04(S: Store, lang: str, written: list[Path]) -> None:
    rows = pareto_rows(S)
    fig = plt.figure(figsize=(DOUBLE_COL, 3.15))
    gs = fig.add_gridspec(1, 4, width_ratios=[2.25, 0.82, 0.82, 0.82], wspace=0.55)
    ax = fig.add_subplot(gs[0, 0])
    pay_col = {60.0: OI["blue"], 7.5: OI["green"]}
    # Explicit data coordinates for clean, overlap-free callouts with thin leader arrows
    callouts = {
        "8b_x4": ((54, 93), "left"),
        "8b_x32": ((54, 81), "left"),
        "8b_m4": ((54, 69), "left"),
        "8b_ee": ((58, 58), "left"),
        "4b_x32": ((1.5, 95), "left"),
        "4b_m4": ((1.5, 52), "left"),
        "txt8": ((56, 31), "left"),
        "txt4": ((56, 12), "left"),
    }
    for r in rows:
        col = OI["vermillion"] if r["text"] else pay_col.get(r["payload_kib"], OI["purple"])
        marker = "*" if r["id"] == "4b_ee" else ("^" if r["sender"] == "4B" else "o")
        size = 9 * r["vram_gib"] * (2.4 if marker == "*" else 1.0)
        lo, hi = r["seen"].err
        ax.errorbar(r["latency_ms"], 100 * r["seen"].p, yerr=[[100 * lo], [100 * hi]],
                    fmt="none", ecolor="#555555", elinewidth=0.5, capsize=1.2, zorder=2)
        ax.scatter(r["latency_ms"], 100 * r["seen"].p, s=size, marker=marker, color=col,
                   edgecolor="black", linewidth=0.5, zorder=4, alpha=0.95)
        name = t(*r["label"])
        S.note(f"Fig04 {r['label'][0]}: cycle {fnum(r['latency_ms'])} ms, "
               f"VRAM {fnum(r['vram_gib'])} GiB, payload "
               f"{fnum(r['payload_kib']) if not r['text'] else 'text'} KiB, "
               f"seen {r['seen'].txt()}")
        if r["id"] == "4b_ee":
            continue
        tx, ty = callouts[r["id"]][0]
        ha = callouts[r["id"]][1]
        ax.annotate(f"{name} ({fnum(r['vram_gib'])} GiB)", (r["latency_ms"], 100 * r["seen"].p),
                    xytext=(tx, ty), textcoords="data", fontsize=5.3, ha=ha, va="center",
                    color="#222222",
                    arrowprops=dict(arrowstyle="-", lw=0.45, color="#666666", shrinkB=3))
    hero = next(r for r in rows if r["id"] == "4b_ee")
    ax.annotate(t(f"4B MLP-Pool K=4 (Early Exit)\n{fnum(hero['vram_gib'])} GiB \u00b7 "
                  f"{fnum(hero['latency_ms'])} ms \u00b7 {fpct(hero['seen'].p)}",
                  f"4B MLP-Pool K=4 (Saída Antecipada)\n{fnum(hero['vram_gib'])} GiB "
                  f"\u00b7 {fnum(hero['latency_ms'])} ms \u00b7 {fpct(hero['seen'].p)}"),
                (hero["latency_ms"], 100 * hero["seen"].p), xytext=(38, 43),
                textcoords="data", fontsize=5.3, ha="left", va="center",
                arrowprops=dict(arrowstyle="-|>", lw=0.6, color="black", shrinkB=6,
                                connectionstyle="arc3,rad=-0.16"),
                bbox=dict(boxstyle="round,pad=0.25", fc="#FFF7E0", ec=OI["orange"], lw=0.6))
    front = pareto_frontier([(r["latency_ms"], 100 * r["seen"].p, r["id"]) for r in rows])
    fx = [f[0] for f in front]
    fy = [f[1] for f in front]
    ax.step(fx + [max(r["latency_ms"] for r in rows) + 5], fy + [fy[-1]], where="post",
            color="black", lw=0.7, ls=":", zorder=1,
            label=t("Pareto frontier (min latency, max success)",
                    "Fronteira de Pareto (min. latência, máx. sucesso)"))
    S.note("Fig04 Pareto-optimal set: " + ", ".join(f[2] for f in front))
    ax.set_xlim(0, 114)
    ax.set_ylim(-4, 102)
    ax.set_xlabel(t("Synchronized slow-cycle latency (ms)\nslow_prefill + bridge_proj, CUDA events",
                    "Latência sincronizada do ciclo lento (ms)\nslow_prefill + bridge_proj, "
                    "eventos CUDA"))
    ax.set_ylabel(t("Success on calibrated tasks [0..7] (%)",
                    "Sucesso em calibradas [0..7] (%)"))
    ax.grid(True)
    ax.set_title(t("(a) Latency \u00d7 accuracy \u00d7 VRAM Pareto",
                   "(a) Pareto latência \u00d7 acurácia \u00d7 VRAM"), pad=3)
    leg1 = [Line2D([], [], marker="o", ls="", color=OI["blue"], mec="black", mew=0.5, ms=4.5,
                   label=t("60 KiB payload (K=32)", "Carga 60 KiB (K=32)")),
            Line2D([], [], marker="o", ls="", color=OI["green"], mec="black", mew=0.5, ms=4.5,
                   label=t("7.5 KiB payload (K=4)", "Carga 7,5 KiB (K=4)")),
            Line2D([], [], marker="o", ls="", color=OI["vermillion"], mec="black", mew=0.5,
                   ms=4.5, label=t("Autoregressive text", "Texto autorregressivo")),
            Line2D([], [], marker="o", ls="", color="white", mec="black", mew=0.6, ms=4.5,
                   label=t("8B (size ~ VRAM)", "8B (tam. ~ VRAM)")),
            Line2D([], [], marker="^", ls="", color="white", mec="black", mew=0.6, ms=4.5,
                   label=t("4B (size ~ VRAM)", "4B (tam. ~ VRAM)")),
            Line2D([], [], color="black", ls=":", lw=0.7,
                   label=t("Pareto frontier", "Fronteira de Pareto"))]
    ax.legend(handles=leg1, loc="lower left", bbox_to_anchor=(0.0, 0.02), fontsize=5.3)

    # ---------------- Panel B -------------------------------------------------------------
    summ = S.load(CUDA_SUMMARY)
    raw = S.load(CUDA_RAW)
    savings = summ["early_exit_savings"]
    senders = [("8B", GENV1, (GOAL_BASE, "text_comm"), "qwen8b"),
               ("4B", GENV1_4B, (GENV1_4B, "text_comm"), "qwen4b")]
    acc_tests = [S.test(f"pareto:{s}_latent_vs_text_seen", txt, (exp, COR))
                 for s, exp, txt, _ in senders]
    apply_holm(acc_tests, "Fig04 latent vs text per sender")
    axb = [fig.add_subplot(gs[0, i]) for i in (1, 2, 3)]
    xb = np.arange(2)
    w = 0.38
    for i, (s, exp, txt, _) in enumerate(senders):
        rl = S.rate(exp, COR, SEEN)
        rt = S.rate(*txt, SEEN)
        rate_bar(axb[0], xb[i] - w / 2, rl, w, OI["blue"], value_fs=5.6)
        rate_bar(axb[0], xb[i] + w / 2, rt, w, OI["vermillion"], value_fs=5.6)
        tt = acc_tests[i]
        bracket(axb[0], xb[i] - w / 2, xb[i] + w / 2, 104 + 0 * i,
                f"{fpp(tt.delta)}\n{stars(tt.p_holm)}", fs=5.6)
        S.note(f"Fig04b {s}: latent {rl.txt()} vs text {rt.txt()}: gap {fpp(tt.delta)} "
               f"[{fpp(tt.boot_lo)}, {fpp(tt.boot_hi)}], exact p={fp(tt.p)}, "
               f"Holm p={fp(tt.p_holm)}")
    axb[0].set_ylim(0, 122)
    axb[0].set_yticks(range(0, 101, 25))
    axb[0].spines["left"].set_bounds(0, 100)
    axb[0].set_ylabel(t("Calibrated success (%)", "Sucesso calibradas (%)"), labelpad=1)
    axb[0].legend(handles=[Patch(color=OI["blue"], label=t("Latent K=32", "Latente K=32")),
                           Patch(color=OI["vermillion"], label=t("Text", "Texto"))],
                  loc="upper center", bbox_to_anchor=(0.5, -0.13), ncol=1, fontsize=5.8)
    for i, (s, _, _, key) in enumerate(senders):
        full = raw["coresident_raw_ms"][f"{key}_full"]["slow_prefill_ms"]
        ee = raw["coresident_raw_ms"][f"{key}_early_exit"]["slow_prefill_ms"]
        mem_f = summ["coresident"][f"{key}_full"]["memory"]["peak_allocated_mb"] / 1024
        mem_e = summ["coresident"][f"{key}_early_exit"]["memory"]["peak_allocated_mb"] / 1024
        red = 1 - mem_e / mem_f
        spd = float(np.mean(full) / np.mean(ee))
        S.crosschecks.append({"kind": "early_exit_vram_pct", "item": key,
                              "ok": abs(100 * red - savings[key]["allocated_saved_pct"]) < 0.06})
        S.crosschecks.append({"kind": "early_exit_speedup", "item": key,
                              "ok": abs(spd - savings[key]["slow_prefill_speedup_x"]) < 0.006})
        axb[1].bar(xb[i] - w / 2, mem_f, w, color=OI["dgrey"])
        axb[1].bar(xb[i] + w / 2, mem_e, w, color=OI["sky"])
        axb[1].text(xb[i] + w / 2, mem_e + 0.4, dec(f"\u2212{100 * red:.1f}%"), ha="center",
                    va="bottom", fontsize=5.6, rotation=90)
        axb[2].bar(xb[i] - w / 2, np.mean(full), w, color=OI["dgrey"],
                   yerr=np.std(full), error_kw=dict(elinewidth=0.5, capsize=1.2))
        axb[2].bar(xb[i] + w / 2, np.mean(ee), w, color=OI["sky"], yerr=np.std(ee),
                   error_kw=dict(elinewidth=0.5, capsize=1.2))
        axb[2].text(xb[i] + w / 2, np.mean(ee) + 1.0, dec(f"{spd:.2f}\u00d7"), ha="center",
                    va="bottom", fontsize=5.6, rotation=90)
        S.note(f"Fig04b {s} early exit: peak alloc {fnum(mem_f)} -> {fnum(mem_e)} GiB "
               f"(-{fnum(100 * red, 1)}%), prefill {fnum(float(np.mean(full)))} -> "
               f"{fnum(float(np.mean(ee)))} ms ({fnum(spd)}x)")
    axb[1].set_ylabel(t("Peak allocated VRAM (GiB)", "VRAM alocada pico (GiB)"), labelpad=1)
    axb[2].set_ylabel(t("Slow prefill (ms)", "Prefill lento (ms)"), labelpad=1)
    axb[1].set_ylim(0, 24)
    axb[2].set_ylim(0, 48)
    axb[1].legend(handles=[Patch(color=OI["dgrey"], label=t("Full (36 L)", "Completo (36 c.)")),
                           Patch(color=OI["sky"], label=t("Early exit", "Saída antecip."))],
                  loc="upper center", bbox_to_anchor=(1.15, -0.13), ncol=2, fontsize=5.8)
    for a in axb:
        a.set_xticks(xb)
        a.set_xticklabels(["8B", "4B"])
        ygrid(a)
    axb[0].set_title(t("(b) Sender scaling & early-exit savings",
                       "(b) Escala do emissor e ganhos da saída antecipada"), pad=3)
    save(fig, "fig04_pareto_edge_hero", lang, written)


# ----------------------------------------------------------------------------------------------
# Figure 05 -- CUDA latency distributions & tails
# ----------------------------------------------------------------------------------------------
def fig05(S: Store, lang: str, written: list[Path]) -> None:
    raw = S.load(CUDA_RAW)
    cr = raw["coresident_raw_ms"]
    dists = [
        (t("8B full \u00b7 latent prefill", "8B completo \u00b7 prefill latente"),
         cr["qwen8b_full"]["slow_prefill_ms"], OI["blue"]),
        (t("8B early exit \u00b7 latent prefill", "8B saída antecip. \u00b7 prefill latente"),
         cr["qwen8b_early_exit"]["slow_prefill_ms"], OI["sky"]),
        (t("4B full \u00b7 latent prefill", "4B completo \u00b7 prefill latente"),
         cr["qwen4b_full"]["slow_prefill_ms"], OI["green"]),
        (t("4B early exit \u00b7 latent prefill", "4B saída antecip. \u00b7 prefill latente"),
         cr["qwen4b_early_exit"]["slow_prefill_ms"], "#7FCDBB"),
        (t("8B full \u00b7 Text-Comm decode", "8B completo \u00b7 decodificação Text-Comm"),
         cr["qwen8b_full"]["text_comm_ms"], OI["vermillion"]),
        (t("4B full \u00b7 Text-Comm decode", "4B completo \u00b7 decodificação Text-Comm"),
         cr["qwen4b_full"]["text_comm_ms"], OI["orange"]),
    ]
    fig = plt.figure(figsize=(DOUBLE_COL, 2.85))
    gs = fig.add_gridspec(1, 2, width_ratios=[1.55, 1.0], wspace=0.28)
    ax = fig.add_subplot(gs[0, 0])
    rng = np.random.default_rng(0)
    ypos = np.arange(len(dists))[::-1]
    for y, (lab, vals, col) in zip(ypos, dists):
        v = np.asarray(vals, float)
        if v.size == 0:
            raise ValueError(f"Empty CUDA distribution for {lab}")
        vp = ax.violinplot(v, positions=[y], vert=False, widths=0.8, showextrema=False)
        for b in vp["bodies"]:
            b.set_facecolor(col)
            b.set_edgecolor("black")
            b.set_linewidth(0.4)
            b.set_alpha(0.55)
        ax.boxplot(v, positions=[y], vert=False, widths=0.25, showfliers=False,
                   medianprops=dict(color="black", lw=0.8), boxprops=dict(lw=0.5),
                   whiskerprops=dict(lw=0.5), capprops=dict(lw=0.5))
        ax.scatter(v, y + rng.uniform(-0.3, 0.3, v.size), s=0.8, color=col, alpha=0.5, lw=0,
                   zorder=1)
        p50, p95, p99 = np.percentile(v, [50, 95, 99])
        ax.plot([p95, p95], [y - 0.38, y + 0.38], color="black", lw=0.6, ls="--")
        ax.plot([p99, p99], [y - 0.38, y + 0.38], color=OI["vermillion"], lw=0.8)
        ax.text(p99 + 1.8, y, dec(f"P50 {p50:.2f} \u00b7 P99 {p99:.2f}"), va="center",
                fontsize=5.8)
        S.note(f"Fig05a {lab if _LANG == 'en' else ''}: n={v.size}, mean {fnum(v.mean())}, "
               f"P50 {fnum(p50)}, P95 {fnum(p95)}, P99 {fnum(p99)} ms")
    ax.set_yticks(ypos)
    ax.set_yticklabels([d[0] for d in dists], fontsize=6.4)
    ax.set_xlim(0, 125)
    ax.set_xlabel(t("Steady-state latency per call (ms)", "Latência em regime por chamada (ms)"))
    xgrid(ax)
    ax.set_title(t(f"(a) Steady-state CUDA events ({raw['timed_iters']} timed after "
                   f"{raw['warmup_iters']} warm-up iters)",
                   f"(a) Eventos CUDA em regime ({raw['timed_iters']} medições após "
                   f"{raw['warmup_iters']} de aquecimento)"), pad=3)
    ax.legend(handles=[Line2D([], [], color="black", ls="--", lw=0.6, label="P95"),
                       Line2D([], [], color=OI["vermillion"], lw=0.8, label="P99")],
              loc="upper right", fontsize=6.0)

    # ---------------- Panel B: closed-loop tail latency ---------------------------------
    lat = S.results(REFRESH)["metadata"]["latency"]
    sp, bp, tc = lat["slow_prefill_stats"], lat["bridge_proj_stats"], lat["text_comm_stats"]
    pcts = [("P50", "median"), ("P95", "p95"), ("P99", "p99")]
    lat_vals = [sp[k] + bp[k] for _, k in pcts]
    txt_vals = [tc[k] for _, k in pcts]
    ax2 = fig.add_subplot(gs[0, 1])
    xb = np.arange(len(pcts))
    w = 0.38
    ax2.bar(xb - w / 2, lat_vals, w, color=OI["blue"],
            label=t(f"Latent: slow_prefill + bridge_proj (n={sp['count']})",
                    f"Latente: slow_prefill + bridge_proj (n={sp['count']})"))
    ax2.bar(xb + w / 2, txt_vals, w, color=OI["vermillion"],
            label=t(f"Text-Comm autoregressive (n={tc['count']})",
                    f"Text-Comm autorregressivo (n={tc['count']})"))
    for i in range(len(pcts)):
        ax2.text(xb[i] - w / 2, lat_vals[i] + 2, fnum(lat_vals[i], 1), ha="center", fontsize=5.8)
        ax2.text(xb[i] + w / 2, txt_vals[i] + 2, fnum(txt_vals[i], 1), ha="center", fontsize=5.8)
        ratio = txt_vals[i] / lat_vals[i]
        ax2.text(xb[i], txt_vals[i] + 13, dec(f"{ratio:.2f}\u00d7"), ha="center", fontsize=6.4,
                 fontweight="bold")
        S.note(f"Fig05b closed-loop {pcts[i][0]}: latent {fnum(lat_vals[i])} ms vs text "
               f"{fnum(txt_vals[i])} ms ({fnum(ratio)}x)")
    ax2.set_xticks(xb)
    ax2.set_xticklabels([p for p, _ in pcts])
    ax2.set_ylim(0, 225)
    ax2.set_ylabel(t("Closed-loop latency (ms)", "Latência em malha fechada (ms)"))
    ygrid(ax2)
    ax2.legend(loc="upper left", fontsize=5.9)
    ax2.set_title(t("(b) Closed-loop tails (refresh-curve run)",
                    "(b) Caudas em malha fechada (execução refresh-curve)"), pad=3)
    save(fig, "fig05_cuda_latency_distributions_and_tails", lang, written)


# ----------------------------------------------------------------------------------------------
# Figure 06 -- calibration-component ablation & latent geometry shift (forensically aligned)
# ----------------------------------------------------------------------------------------------
ABL_ALL = [
    (("Baseline\n(warm-start)", "Baseline\n(warm-start)"), GOAL_BASE, False, "trackE_baseline_warmstart", 0.25, 0.0, 0.0),
    (("Baseline\n(scratch)", "Baseline\ndo zero"), GOAL_SCRATCH, False, "trackE_baseline_scratch", 0.25, 0.0, 0.0),
    (("Paraphrases\n+ ortho.", "Paráfrases\n+ orto."), ABL_PARA, True, "trackE_para_only_ortho", 0.25, 0.0, 0.0),
    (("Paraphrases\n+ geom.", "Paráfrases\n+ geom."), ABL_GEOM, True, "trackE_para_geom_no_oracle", 0.0, 0.5, 0.0),
    (("Full revised\ncalibration", "Calib. revisada\ncompleta"), GENV1, True, "gen_v1_k32", 0.0, 0.5, 1.0),
]


def ablation_aligned_tests(S: Store) -> dict[str, Paired]:
    tests = {
        "geom_vs_para_seen": S.test("abl:geom_vs_para_seen", (ABL_PARA, COR), (ABL_GEOM, COR)),
        "geom_vs_para_para": S.test("abl:geom_vs_para_para", (ABL_PARA, PARA), (ABL_GEOM, PARA)),
        "full_vs_geom_seen": S.test("abl:full_vs_geom_seen", (ABL_GEOM, COR), (GENV1, COR)),
        "full_vs_geom_para": S.test("abl:full_vs_geom_para", (ABL_GEOM, PARA), (GENV1, PARA)),
        "full_vs_para_seen": S.test("abl:full_vs_para_seen", (ABL_PARA, COR), (GENV1, COR)),
        "full_vs_para_para": S.test("abl:full_vs_para_para", (ABL_PARA, PARA), (GENV1, PARA)),
    }
    apply_holm(list(tests.values()), "Calibration-component aligned comparisons")
    return tests


def fig06(S: Store, lang: str, written: list[Path]) -> None:
    fig = plt.figure(figsize=(DOUBLE_COL, 3.25))
    fig.subplots_adjust(right=0.97)
    outer = fig.add_gridspec(1, 2, width_ratios=[1.42, 1.0], wspace=0.28)
    ax = fig.add_subplot(outer[0, 0])
    tests = ablation_aligned_tests(S)
    x = np.arange(len(ABL_ALL))
    w = 0.36
    for i, (lab, exp, has_aligned_para, _, _, _, _) in enumerate(ABL_ALL):
        rs = S.rate(exp, COR, SEEN)
        if has_aligned_para:
            rp = S.rate(exp, PARA, SEEN)
            rate_bar(ax, x[i] - w / 2, rs, w, OI["blue"], value_fs=5.6, rot=0)
            rate_bar(ax, x[i] + w / 2, rp, w, OI["sky"], value_fs=5.6, rot=0)
            S.note(f"Fig06a {lab[0].replace(chr(10), ' ')}: calibrated {rs.txt()}, aligned para {rp.txt()}")
        else:
            rate_bar(ax, x[i], rs, w, OI["blue"], value_fs=5.6, rot=0)
            S.note(f"Fig06a {lab[0].replace(chr(10), ' ')}: calibrated {rs.txt()} (legacy para excluded)")
    ax.axvline(1.5, color="#888888", lw=0.7, ls="--", zorder=1)
    ax.text(0.5, 114, t("Legacy YAML\n(canonical only)", "YAML legado\n(só canônico)"),
            ha="center", va="top", fontsize=5.6, color="#555555")
    ax.text(3.0, 114, t("Aligned paraphrase map", "Mapa de paráfrases alinhado"),
            ha="center", va="top", fontsize=5.6, color="#333333")
    tg = tests["full_vs_geom_seen"]
    tp = tests["full_vs_geom_para"]
    bracket(ax, x[3] - w / 2, x[4] - w / 2, 100, f"n.s. ({p_eq(tg.p_holm, True)})", fs=5.3)
    bracket(ax, x[2] + w / 2, x[4] + w / 2, 120, f"paráf.: n.s. ({p_eq(tp.p_holm, True)})"
            if lang == "pt" else f"para.: n.s. ({p_eq(tp.p_holm, True)})", fs=5.3)
    for k, tt in tests.items():
        S.note(f"Fig06a {k}: {fpp(tt.delta)} boot95 [{fpp(tt.boot_lo)}, {fpp(tt.boot_hi)}], "
               f"exact p={fp(tt.p)}, Holm p={fp(tt.p_holm)}")
    ax.set_xticks(x)
    ax.set_xticklabels([t(*lab) for lab, *_ in ABL_ALL], fontsize=5.9)
    ax.set_ylim(0, 134)
    ax.set_yticks(range(0, 101, 20))
    ax.spines["left"].set_bounds(0, 100)
    ax.set_ylabel(t("Success on calibrated [0..7] (%)", "Sucesso em calibradas [0..7] (%)"))
    ygrid(ax)
    ax.legend(handles=[Patch(color=OI["blue"], label=t("Canonical [0..7]", "Canônico [0..7]")),
                       Patch(color=OI["sky"], label=t("Paraphrase [0..7] (aligned)",
                                                      "Paráfrase [0..7] (alinhado)"))],
              loc="upper center", bbox_to_anchor=(0.5, -0.17), ncol=2, fontsize=5.9)
    ax.set_title(t("(a) Calibration-component ablation", "(a) Ablação dos componentes de calibração"),
                 pad=3)

    # ---------------- Panel B: latent geometry shift across aligned variants ----------------
    lit = S.load(LIT_SUPP)["analysis_3_effective_rank"]["bridges"]
    by_key = {b["key"]: b for b in lit}
    geom_items = [
        (("Paraphrases\n+ ortho.", "Paráfrases\n+ orto."), "trackE_para_only_ortho", OI["dgrey"]),
        (("Paraphrases\n+ geom.", "Paráfrases\n+ geom."), "trackE_para_geom_no_oracle", OI["sky"]),
        (("Full revised\ncalibration", "Calib. revisada\ncompleta"), "gen_v1_k32", OI["blue"]),
    ]
    right = outer[0, 1].subgridspec(2, 1, hspace=0.28)
    axc = fig.add_subplot(right[0])
    axe = fig.add_subplot(right[1])
    xg = np.arange(len(geom_items))
    cos_vals = [by_key[k]["pairwise_cosine_pooled"]["centroid_off_diag_mean"]
                for _, k, _ in geom_items]
    er_vals = [by_key[k]["across_task_erank"]["task_centroids_uncentered"]
               for _, k, _ in geom_items]
    cols = [c for _, _, c in geom_items]
    axc.bar(xg, cos_vals, width=0.52, color=cols, edgecolor="black", linewidth=0.4, zorder=3)
    axc.axhline(0.0, color="black", lw=0.6)
    for xi, v in zip(xg, cos_vals):
        off = 0.06 if v >= 0 else -0.06
        va = "bottom" if v >= 0 else "top"
        axc.text(xi, v + off, dec(f"{v:+.3f}").replace("-", "\u2212"), ha="center", va=va,
                 fontsize=5.8, fontweight="bold")
    axc.set_ylim(-0.35, 1.25)
    axc.set_yticks([-0.2, 0.0, 0.5, 1.0])
    axc.set_yticklabels([dec(f"{v:.1f}").replace("-", "\u2212") for v in (-0.2, 0.0, 0.5, 1.0)])
    axc.set_xticks(xg)
    axc.set_xticklabels([])
    axc.set_ylabel(t("Centroid cos.", "Cos. centróides"), fontsize=7)
    ygrid(axc)
    axc.set_title(t("(b) Inter-task geometry shift ([0..7])",
                    "(b) Deslocamento geométrico ([0..7])"), fontsize=8.0, pad=3)

    axe.bar(xg, er_vals, width=0.52, color=cols, edgecolor="black", linewidth=0.4, zorder=3)
    axe.axhline(4.0, color=OI["vermillion"], lw=0.8, ls="--", zorder=2)
    axe.text(2.42, 4.18, "K = 4", ha="right", va="bottom", fontsize=5.6, color=OI["vermillion"])
    for xi, v in zip(xg, er_vals):
        if v > 4.2:
            axe.text(xi, v + 0.25, fnum(v, 2), ha="center", va="bottom", fontsize=5.8,
                     fontweight="bold")
        else:
            axe.text(xi, v - 0.35, fnum(v, 2), ha="center", va="top", fontsize=5.8,
                     fontweight="bold", color="white")
    axe.set_ylim(0, 8.8)
    axe.set_yticks([0, 2, 4, 6, 8])
    axe.set_xticks(xg)
    axe.set_xticklabels([t(*lab) for lab, _, _ in geom_items], fontsize=5.9)
    axe.set_ylabel(t("Across-task eRank", "eRank entre tarefas"), fontsize=7)
    ygrid(axe)
    for (lab, k, _), cv, ev in zip(geom_items, cos_vals, er_vals):
        S.note(f"Fig06b {lab[0].replace(chr(10), ' ')}: centroid cos {cv:+.4f}, "
               f"across-task eRank {ev:.2f}")
    save(fig, "fig06_gen_v1_disentanglement_and_mcnemar", lang, written)


# ----------------------------------------------------------------------------------------------
# Figure 07 -- architecture compute & layer ablation
# ----------------------------------------------------------------------------------------------
BRIDGE_RUNS = [
    ("xattn_8b_k32_dual", ("8B XAttn K=32 dual", "8B XAttn K=32 dual"), GENV1),
    ("mlp_pool_8b_k32_dual", ("8B MLP-Pool K=32 dual", "8B MLP-Pool K=32 dual"), GENV1_MLP32),
    ("xattn_8b_k4_dual", ("8B XAttn K=4 dual", "8B XAttn K=4 dual"), GENV1_K[4]),
    ("xattn_8b_l18_k4", ("8B XAttn K=4 L18", "8B XAttn K=4 L18"), None),
    ("mlp_pool_8b_k4_dual", ("8B MLP-Pool K=4 dual", "8B MLP-Pool K=4 dual"), P8_MLP4),
    ("mlp_pool_8b_l18_k4", ("8B MLP-Pool K=4 L18 (EE)", "8B MLP-Pool K=4 L18 (EE)"), P8_MLP4_EE),
    ("xattn_4b_k32_dual", ("4B XAttn K=32 dual", "4B XAttn K=32 dual"), GENV1_4B),
    ("mlp_pool_4b_k4_dual", ("4B MLP-Pool K=4 dual", "4B MLP-Pool K=4 dual"), P4_MLP4),
    ("mlp_pool_4b_lmid_k4", ("4B MLP-Pool K=4 L_mid (EE)", "4B MLP-Pool K=4 L_mid (EE)"),
     P4_MLP4_EE),
]
LAYER_RUNS = [
    (("Dual L18+L36\n(XAttn)", "Dual L18+L36\n(XAttn)"), GENV1),
    (("L18 only\n(XAttn)", "Só L18\n(XAttn)"), GENV1_L18),
    (("L36 only\n(XAttn)", "Só L36\n(XAttn)"), GENV1_L36),
    (("Dual\n(MLP-Pool)", "Dual\n(MLP-Pool)"), GENV1_MLP32),
]


def layer_tests(S: Store) -> dict[str, Paired]:
    tests = {}
    for cond, tag in ((COR, "seen"), (PARA, "para")):
        tests[f"l18_vs_l36_{tag}"] = S.test(f"layer:l18_vs_l36_{tag}", (GENV1_L36, cond),
                                            (GENV1_L18, cond))
        for name, exp in (("l18", GENV1_L18), ("l36", GENV1_L36), ("mlp", GENV1_MLP32)):
            tests[f"{name}_vs_dual_{tag}"] = S.test(f"layer:{name}_vs_dual_{tag}", (GENV1, cond),
                                                    (exp, cond))
    apply_holm(list(tests.values()), "Fig07 layer/architecture ablation")
    return tests


def fig07(S: Store, lang: str, written: list[Path]) -> None:
    summ = S.load(CUDA_SUMMARY)["bridges"]
    raw = S.load(CUDA_RAW)["bridge_raw_ms"]
    fig = plt.figure(figsize=(DOUBLE_COL, 3.1))
    outer = fig.add_gridspec(1, 2, width_ratios=[1.6, 1.0], wspace=0.22)
    inner = outer[0, 0].subgridspec(1, 4, width_ratios=[1, 0.8, 0.8, 1.1], wspace=0.12)
    axs = [fig.add_subplot(inner[0, i]) for i in range(4)]
    y = np.arange(len(BRIDGE_RUNS))[::-1]
    for yi, (bk, lab, exp) in zip(y, BRIDGE_RUNS):
        b = summ[bk]
        col = OI["blue"] if b["bridge_type"] == "cross_attention" else OI["green"]
        params = b["trainable_params"] / 1e6
        lat = np.asarray(raw[bk], float)
        axs[0].barh(yi, params, color=col, height=0.62)
        axs[0].text(params + 1.0, yi, dec(f"{params:.2f}M"), va="center", fontsize=5.6)
        axs[1].barh(yi, b["gflops"], color=col, height=0.62, alpha=0.8)
        axs[1].text(b["gflops"] + 0.05, yi, fnum(b["gflops"]), va="center", fontsize=5.6)
        med = float(np.median(lat))
        q1, q3 = np.percentile(lat, [25, 75])
        axs[2].errorbar(med, yi, xerr=[[med - q1], [q3 - med]], fmt="o", color=col, ms=3,
                        capsize=1.2, elinewidth=0.6)
        axs[2].text(med + 0.03, yi, fnum(med, 2), va="center", fontsize=5.6, ha="left")
        if exp is not None:
            r = S.rate(exp, COR, SEEN)
            lo, hi = r.err
            axs[3].errorbar(100 * r.p, yi, xerr=[[100 * lo], [100 * hi]], fmt="D", color=col,
                            ms=3, capsize=1.2, elinewidth=0.6, mec="black", mew=0.3)
            axs[3].text(101, yi, dec(f"{100 * r.p:.1f}"), va="center", fontsize=5.6)
            acc = r.txt()
        else:
            axs[3].text(70, yi, t("no closed-loop run", "sem execução em malha"), va="center",
                        fontsize=5.4, color="#777777", ha="center", style="italic")
            acc = "n/a (compute-only profile)"
        S.note(f"Fig07a {lab[0]}: {b['trainable_params']:,} params ({fnum(params)}M), "
               f"{fnum(b['gflops'], 3)} GFLOPs, median {fnum(med, 3)} ms, payload "
               f"{fnum(b['payload_kib'])} KiB, seen {acc}")
    axs[0].set_yticks(y)
    axs[0].set_yticklabels([t(*lab) for _, lab, _ in BRIDGE_RUNS], fontsize=6.2)
    for a in axs[1:]:
        a.set_yticks(y)
        a.set_yticklabels([])
        a.tick_params(axis="y", length=0)
    for a in axs:
        xgrid(a)
        a.set_ylim(-0.6, len(BRIDGE_RUNS) - 0.4)
    axs[0].set_xlim(0, 95)
    axs[1].set_xlim(0, 3.4)
    axs[2].set_xlim(0.0, 0.56)
    axs[3].set_xlim(40, 112)
    axs[0].set_xlabel(t("Params (M)", "Parâm. (M)"), fontsize=7)
    axs[1].set_xlabel("GFLOPs", fontsize=7)
    axs[2].set_xlabel(t("Bridge ms\n(median, IQR)", "Ponte ms\n(mediana, IIQ)"), fontsize=7)
    axs[3].set_xlabel(t("Calibrated success (%)\n95% Wilson", "Sucesso calibradas (%)\nWilson 95%"),
                      fontsize=7)
    axs[3].set_xticks([40, 60, 80, 100])
    axs[0].set_title(t("(a) Bridge parameters vs. compute vs. accuracy",
                       "(a) Parâmetros da ponte vs. custo vs. acurácia"), pad=3)
    axs[0].legend(handles=[Patch(color=OI["blue"], label="Cross-Attn"),
                           Patch(color=OI["green"], label="MLP-Pool")],
                  loc="upper center", bbox_to_anchor=(0.5, -0.22), ncol=2, fontsize=5.8)

    # ---------------- Panel B: layer ablation ---------------------------------------
    axl = fig.add_subplot(outer[0, 1])
    tests = layer_tests(S)
    x = np.arange(len(LAYER_RUNS))
    w = 0.38
    for i, (lab, exp) in enumerate(LAYER_RUNS):
        rs = S.rate(exp, COR, SEEN)
        rp = S.rate(exp, PARA, SEEN)
        rate_bar(axl, x[i] - w / 2, rs, w, OI["blue"], value_fs=5.6)
        rate_bar(axl, x[i] + w / 2, rp, w, OI["sky"], value_fs=5.6)
        S.note(f"Fig07b {lab[0].replace(chr(10), ' ')}: seen {rs.txt()}, para {rp.txt()}")
    ts = tests["l18_vs_l36_seen"]
    tp = tests["l18_vs_l36_para"]
    bracket(axl, x[1] - w / 2, x[2] - w / 2, 108, t(f"L18 vs L36 canon.: {sig_label(ts)}",
                                                    f"L18 vs L36 canôn.: {sig_label(ts)}"),
            fs=5.6)
    bracket(axl, x[1] + w / 2, x[2] + w / 2, 121, t(f"para: {sig_label(tp)}",
                                                    f"paráfrase: {sig_label(tp)}"), fs=5.6)
    for k, tt in tests.items():
        S.note(f"Fig07b {k}: {fpp(tt.delta)} [{fpp(tt.boot_lo)}, {fpp(tt.boot_hi)}], exact "
               f"p={fp(tt.p)}, Holm p={fp(tt.p_holm)}")
    axl.set_xticks(x)
    axl.set_xticklabels([t(*lab) for lab, _ in LAYER_RUNS], fontsize=6.2)
    axl.set_ylim(0, 136)
    axl.set_yticks(range(0, 101, 20))
    axl.spines["left"].set_bounds(0, 100)
    axl.set_ylabel(t("Success, calibrated [0..7] (%)", "Sucesso, calibradas [0..7] (%)"))
    ygrid(axl)
    axl.legend(handles=[Patch(color=OI["blue"], label=t("Canonical [0..7]", "Canônico [0..7]")),
                        Patch(color=OI["sky"], label=t("Paraphrase", "Paráfrase"))],
               loc="upper center", bbox_to_anchor=(0.5, -0.2), ncol=2, fontsize=6.2)
    axl.set_title(t("(b) Sender-layer ablation (K=32)", "(b) Ablação de camada do emissor "
                    "(K=32)"), pad=3)
    save(fig, "fig07_architecture_layers_and_compute", lang, written)


# ----------------------------------------------------------------------------------------------
# Figure 08 -- refresh cadence & steps to success
# ----------------------------------------------------------------------------------------------
REFRESH_CONDS = [("R=10", "latent_bridge_r10"), ("R=20", "latent_bridge_r20"),
                 ("R=50", "latent_bridge_r50"), ("static t\u2080", "latent_bridge_static_t0")]


def refresh_tests(S: Store) -> list[Paired]:
    tests = []
    ref = (REFRESH, "latent_bridge_r50")
    for lab, cond in REFRESH_CONDS:
        if cond == ref[1]:
            continue
        tests.append(S.test(f"refresh:{cond}_vs_r50_seen", ref, (REFRESH, cond)))
    t3 = [paired_test({k: v for k, v in S.outcomes(*ref).items() if k[0] == TWO_STAGE_TASK},
                      {k: v for k, v in S.outcomes(REFRESH, cond).items()
                       if k[0] == TWO_STAGE_TASK}, f"refresh:{cond}_vs_r50_task{TWO_STAGE_TASK}")
          for _, cond in REFRESH_CONDS if cond != ref[1]]
    for tt in t3:
        S.tests[tt.label] = tt
    return apply_holm(tests + t3, "Fig08 refresh cadence vs R=50")


def fig08(S: Store, lang: str, written: list[Path]) -> None:
    fig = plt.figure(figsize=(DOUBLE_COL, 2.95))
    gs = fig.add_gridspec(1, 3, width_ratios=[1.0, 1.05, 0.9], wspace=0.32)
    ax = fig.add_subplot(gs[0, 0])
    x = np.arange(len(REFRESH_CONDS))
    agg = [S.rate(REFRESH, c, SEEN) for _, c in REFRESH_CONDS]
    t3 = [S.rate(REFRESH, c, tasks=[TWO_STAGE_TASK]) for _, c in REFRESH_CONDS]
    tests = refresh_tests(S)
    for rates, col, mk, lab, dx, is_agg in (
        (agg, OI["blue"], "o", t("Aggregate calibrated [0..7]", "Agregado calibradas [0..7]"), -0.06,
         True),
        (t3, OI["vermillion"], "s", t(f"Task {TWO_STAGE_TASK} (2-stage)",
                                      f"Tarefa {TWO_STAGE_TASK} (2 etapas)"), 0.06, False)):
        yv = np.array([100 * r.p for r in rates])
        err = np.array([[100 * r.err[0] for r in rates], [100 * r.err[1] for r in rates]])
        ax.errorbar(x + dx, yv, yerr=err, marker=mk, color=col, ms=3.6, capsize=1.6,
                    elinewidth=0.6, lw=1.1, label=lab)
        for xi, (yy, r) in enumerate(zip(yv, rates)):
            if is_agg:
                ax.text(xi + dx, 100 * r.ci[1] + 2.0, dec(f"{yy:.1f}"), fontsize=5.6,
                        ha="center", va="bottom", color=col)
            elif xi >= 2:
                ax.text(xi + dx, yy - 6.0, dec(f"{yy:.1f}"), fontsize=5.6,
                        ha="center", va="top", color=col)
            else:
                ax.text(xi + dx + 0.12, yy, dec(f"{yy:.1f}"), fontsize=5.6,
                        ha="left", va="center", color=col)
    txt = S.rate(REFRESH, "text_comm", SEEN)
    ax.axhline(100 * txt.p, color=OI["vermillion"], ls=(0, (4, 2)), lw=0.8, alpha=0.7)
    ax.text(len(x) - 1 + 0.25, 100 * txt.p + 1.5, t(f"Text-Comm calib. {fpct(txt.p)}",
                                                    f"Text-Comm calibr. {fpct(txt.p)}"),
            fontsize=5.8, ha="right", color=OI["vermillion"])
    ax.set_xticks(x)
    ax.set_xticklabels([lab for lab, _ in REFRESH_CONDS])
    ax.set_xlim(-0.45, len(x) - 0.55)
    ax.set_ylim(0, 104)
    ax.set_xlabel(t("Latent refresh period (env steps)", "Período de atualização latente "
                    "(passos)"))
    ax.set_ylabel(t("Success rate (%)", "Taxa de sucesso (%)"))
    ygrid(ax)
    ax.legend(loc="lower left", fontsize=6.0)
    ax.set_title(t("(a) Refresh cadence", "(a) Cadência de atualização"), pad=3)
    for lab, r_a, r_t in zip(REFRESH_CONDS, agg, t3):
        S.note(f"Fig08a {lab[0]}: aggregate seen {r_a.txt()}, task {TWO_STAGE_TASK} {r_t.txt()}")
    for tt in tests:
        S.note(f"Fig08a {tt.label}: {fpp(tt.delta)} [{fpp(tt.boot_lo)}, {fpp(tt.boot_hi)}], "
               f"exact p={fp(tt.p)}, Holm p={fp(tt.p_holm)}")
    S.note(f"Fig08a text-comm reference: {txt.txt()}")

    # ---------------- Panel B: steps to success --------------------------------------
    groups = {
        "goal": [(t("Oracle", "Oráculo"), GOAL_BASE, "vla_oracle_text", OI["orange"]),
                 ("XAttn K=32", GENV1, COR, OI["blue"]),
                 ("XAttn K=4", GENV1_K[4], COR, OI["sky"]),
                 ("4B MLP K=4 EE", P4_MLP4_EE, COR, OI["green"]),
                 ("Text-Comm 8B", GOAL_BASE, "text_comm", OI["vermillion"])],
        "spatial": [(t("Oracle", "Oráculo"), SP_X, "vla_oracle_text", OI["orange"]),
                    ("XAttn K=32", SP_X, COR, OI["blue"]),
                    ("MLP-Pool K=4", SP_M, COR, OI["green"]),
                    ("Text-Comm 8B", SP_X, "text_comm", OI["vermillion"])],
    }
    rng = np.random.default_rng(1)
    for col, (suite, title) in enumerate((("goal", "(b) LIBERO-Goal"),
                                          ("spatial", "(c) LIBERO-Spatial"))):
        axb = fig.add_subplot(gs[0, col + 1])
        horizon = max(e["steps"] for _, exp, cond, _ in groups[suite]
                      for e in S.episodes(exp, cond, SEEN, success=False))
        data = []
        for i, (lab, exp, cond, c) in enumerate(groups[suite]):
            steps = np.array([e["steps"] for e in S.episodes(exp, cond, SEEN, success=True)])
            data.append(steps)
            if steps.size >= 3:
                vp = axb.violinplot(steps, positions=[i], widths=0.75, showextrema=False)
                for b in vp["bodies"]:
                    b.set_facecolor(c)
                    b.set_alpha(0.35)
                    b.set_edgecolor("none")
            axb.boxplot(steps, positions=[i], widths=0.28, showfliers=False,
                        medianprops=dict(color="black", lw=0.9), boxprops=dict(lw=0.5),
                        whiskerprops=dict(lw=0.5), capprops=dict(lw=0.5))
            axb.scatter(i + rng.uniform(-0.17, 0.17, steps.size), steps, s=2.2, color=c,
                        alpha=0.8, lw=0, zorder=3)
            axb.text(i, horizon + 4, f"n={steps.size}\n{t('med', 'med')} "
                     f"{int(np.median(steps))}", ha="center", va="bottom", fontsize=5.4)
            S.note(f"Fig08{'b' if suite == 'goal' else 'c'} {lab} ({exp}:{cond}): "
                   f"successful seen episodes n={steps.size}, median {np.median(steps):.0f}, "
                   f"IQR [{np.percentile(steps, 25):.0f}, {np.percentile(steps, 75):.0f}] steps")
        axb.axhline(horizon, color="#888888", lw=0.6, ls="--")
        axb.text(len(groups[suite]) - 0.5, horizon - 3,
                 t(f"horizon {horizon}", f"horizonte {horizon}"), ha="right", va="top",
                 fontsize=5.6, color="#666666")
        axb.set_xticks(range(len(groups[suite])))
        axb.set_xticklabels([g[0] for g in groups[suite]], rotation=30, ha="right",
                            rotation_mode="anchor", fontsize=6.2)
        axb.set_ylim(0, horizon + 40)
        axb.spines["left"].set_bounds(0, horizon)
        ygrid(axb)
        if suite == "goal":
            axb.set_ylabel(t("Steps to success (successful calibrated episodes)",
                             "Passos até o sucesso (episódios calibrados bem-sucedidos)"))
        axb.set_title(title, pad=3)
    save(fig, "fig08_refresh_cadence_and_steps_to_success", lang, written)


# ----------------------------------------------------------------------------------------------
# Figure 09 -- physical probes
# ----------------------------------------------------------------------------------------------
def strip_probe(ax, groups, metric, positions, width=0.18, horizontal=False, rng=None):
    """groups: list of (label, episodes, color). Filled = success, hollow = failure."""
    for pos, (lab, eps, col) in zip(positions, groups):
        vals = np.array([e["causal_probe"].get(metric) for e in eps], dtype=float)
        succ = np.array([bool(e["success"]) for e in eps])
        ok = ~np.isnan(vals)
        vals, succ = vals[ok], succ[ok]
        jit = rng.uniform(-width, width, vals.size)
        if horizontal:
            ax.scatter(vals[succ], pos + jit[succ], s=6, color=col, lw=0.3, edgecolor=col,
                       zorder=3)
            ax.scatter(vals[~succ], pos + jit[~succ], s=6, facecolor="white", edgecolor=col,
                       lw=0.5, zorder=3)
            if vals.size:
                ax.plot([np.median(vals)] * 2, [pos - 0.32, pos + 0.32], color="black", lw=1.1,
                        zorder=4)
        else:
            ax.scatter(pos + jit[succ], vals[succ], s=6, color=col, lw=0.3, edgecolor=col,
                       zorder=3)
            ax.scatter(pos + jit[~succ], vals[~succ], s=6, facecolor="white", edgecolor=col,
                       lw=0.5, zorder=3)
            if vals.size:
                ax.plot([pos - width * 1.3, pos + width * 1.3], [np.median(vals)] * 2,
                        color="black", lw=1.1, zorder=4)


def fig09(S: Store, lang: str, written: list[Path]) -> None:
    fig = plt.figure(figsize=(DOUBLE_COL, 4.9))
    outer = fig.add_gridspec(2, 1, height_ratios=[1.0, 1.05], hspace=0.62)
    top = outer[0].subgridspec(1, 2, wspace=0.12)
    bot = outer[1].subgridspec(1, 3, wspace=0.10)
    rng = np.random.default_rng(3)
    held = S.split_tasks(GENV1, HELD)
    conds_a = [(t("Ambiguous", "Ambíguo"), GENV1, "vla_alone_ambiguous", OI["grey"]),
               ("Text-Comm 8B", GOAL_BASE, "text_comm", OI["vermillion"]),
               ("LatentBridge XAttn K=32", GENV1, COR, OI["blue"]),
               (t("Oracle text", "Texto oráculo"), GOAL_BASE, "vla_oracle_text", OI["orange"])]
    metrics_a = [("min_dist_plate_m", t("plate", "prato")),
                 ("min_dist_stove_m", t("stove", "fogão")),
                 ("min_dist_cabinet_m", t("cabinet", "armário"))]
    axes_a = []
    for j, tk in enumerate(held):
        ax = fig.add_subplot(top[0, j], sharey=axes_a[0] if axes_a else None)
        axes_a.append(ax)
        nC = len(conds_a)
        succ_txt = []
        for m_i, (metric, mlab) in enumerate(metrics_a):
            pos = m_i + (np.arange(nC) - (nC - 1) / 2) * 0.2
            groups = [(lab, S.episodes(exp, cond, tasks=[tk]), c)
                      for lab, exp, cond, c in conds_a]
            strip_probe(ax, groups, metric, pos, width=0.06, rng=rng)
        for lab, exp, cond, c in conds_a:
            eps = S.episodes(exp, cond, tasks=[tk])
            k = sum(bool(e["success"]) for e in eps)
            succ_txt.append(f"{k}/{len(eps)}")
            meds = {m: float(np.median([e["causal_probe"][m] for e in eps])) for m, _ in
                    metrics_a}
            S.note(f"Fig09a task {tk} {lab} ({exp}:{cond}): success {k}/{len(eps)}; median "
                   + ", ".join(f"{m}={v:.3f}" for m, v in meds.items()))
        ax.set_xticks(range(len(metrics_a)))
        ax.set_xticklabels([t(f"min dist. to {m}", f"dist. mín. ao {m}") for _, m in metrics_a],
                           fontsize=6.4)
        ax.set_xlim(-0.55, len(metrics_a) - 0.45)
        ygrid(ax)
        for s in range(1, len(metrics_a)):
            ax.axvline(s - 0.5, color="#CCCCCC", lw=0.4)
        ax.set_title(t(f"Uncalibrated task {tk} \u00b7 success Amb {succ_txt[0]}, Text "
                       f"{succ_txt[1]}, LB {succ_txt[2]}, Oracle {succ_txt[3]}",
                       f"Tarefa não calibrada {tk} \u00b7 sucesso Amb {succ_txt[0]}, Texto "
                       f"{succ_txt[1]}, LB {succ_txt[2]}, Oráculo {succ_txt[3]}"),
                     fontsize=6.5, fontweight="normal", pad=3)
        if j == 0:
            ax.set_ylabel(t("Min. EEF\u2013object distance (m)",
                            "Dist. mín. EEF\u2013objeto (m)"))
        else:
            plt.setp(ax.get_yticklabels(), visible=False)
    axes_a[0].text(0, 1.17, t("(a) Uncalibrated LIBERO-Goal tasks [8, 9]: physical attractor probes",
                              "(a) Tarefas LIBERO-Goal não calibradas [8, 9]: sondas físicas"),
                   transform=axes_a[0].transAxes, fontsize=8.5, fontweight="bold")
    handles = [Line2D([], [], marker="o", ls="", color=c, ms=4, label=lab)
               for lab, _, _, c in conds_a]
    handles += [Line2D([], [], marker="o", ls="", mfc="#444444", mec="#444444", ms=4,
                       label=t("filled = success", "cheio = sucesso")),
                Line2D([], [], marker="o", ls="", mfc="white", mec="#444444", ms=4,
                       label=t("hollow = failure", "vazado = falha")),
                Line2D([], [], color="black", lw=1.1, label=t("median", "mediana"))]
    axes_a[1].legend(handles=handles, loc="upper left", bbox_to_anchor=(1.01, 1.02),
                     fontsize=6.0)

    # ---------------- Panel B: spatial causal probes --------------------------------
    conds_b = [(t("Ambiguous", "Ambíguo"), SP_X, "vla_alone_ambiguous", OI["grey"]),
               (t("Learned Null", "Nulo aprendido"), SP_X, "learned_null", OI["dgrey"]),
               (t("Swapped", "Trocado"), SP_X, "latent_bridge_swapped", OI["purple"]),
               ("Text-Comm 8B", SP_X, "text_comm", OI["vermillion"]),
               ("LB XAttn K=32", SP_X, COR, OI["blue"]),
               ("LB MLP-Pool K=4", SP_M, COR, OI["green"]),
               (t("Oracle text", "Texto oráculo"), SP_X, "vla_oracle_text", OI["orange"])]
    metrics_b = [("bowl_displacement_m", t("Bowl displacement (m)", "Deslocamento da tigela (m)")),
                 ("min_dist_bowl_m", t("Min. EEF\u2013bowl dist. (m)",
                                       "Dist. mín. EEF\u2013tigela (m)")),
                 ("eef_path_length_m", t("EEF path length (m)", "Comprimento do caminho EEF (m)"))]
    seen_sp = S.split_tasks(SP_X, SEEN)
    yb = np.arange(len(conds_b))[::-1]
    axes_b = []
    for j, (metric, mlab) in enumerate(metrics_b):
        ax = fig.add_subplot(bot[0, j])
        axes_b.append(ax)
        groups = [(lab, S.episodes(exp, cond, SEEN), c) for lab, exp, cond, c in conds_b]
        for yy, (lab, eps, c) in zip(yb, groups):
            vals = np.array([e["causal_probe"][metric] for e in eps], float)
            ax.boxplot(vals, positions=[yy], vert=False, widths=0.55, showfliers=False,
                       medianprops=dict(lw=0), boxprops=dict(lw=0.5, color="#555555"),
                       whiskerprops=dict(lw=0.5, color="#555555"), capprops=dict(lw=0.5))
        strip_probe(ax, groups, metric, yb, width=0.2, horizontal=True, rng=rng)
        ax.set_yticks(yb)
        ax.set_yticklabels([g[0] for g in conds_b] if j == 0 else [], fontsize=6.4)
        if j:
            ax.tick_params(axis="y", length=0)
        ax.set_xlabel(mlab, fontsize=7)
        xgrid(ax)
        for lab, exp, cond, _ in conds_b:
            vals = [e["causal_probe"][metric] for e in S.episodes(exp, cond, SEEN)]
            S.note(f"Fig09b {lab} ({exp}:{cond}) {metric}: median {np.median(vals):.3f}, "
                   f"IQR [{np.percentile(vals, 25):.3f}, {np.percentile(vals, 75):.3f}]")
    axes_b[0].text(0, 1.06, t(f"(b) LIBERO-Spatial causal probes (calibrated [{seen_sp[0]}..{seen_sp[-1]}], filled = success)",
                              f"(b) Sondas causais LIBERO-Spatial (calibradas [{seen_sp[0]}..{seen_sp[-1]}], cheio = sucesso)"),
                   transform=axes_b[0].transAxes, fontsize=8.5, fontweight="bold")
    save(fig, "fig09_physical_probes_and_failure_diagnostics", lang, written)


# ----------------------------------------------------------------------------------------------
# Figure 10 -- structural limits & OOD routing
# ----------------------------------------------------------------------------------------------
STRUCT_RUNS = [
    (("Revised cal.\n(8 tasks)", "Calib. revisada\n(8 tarefas)"), GENV1),
    (("Multi-suite\n(28, unbalanced)", "Multi-suíte\n(28, desbalanc.)"), MULTI),
    (("Multi-suite bal.\n(28 + repr. distill)", "Multi-suíte bal.\n(28 + dest. repr.)"), ZEROSHOT),
]


def fig10(S: Store, lang: str, written: list[Path]) -> None:
    fig = plt.figure(figsize=(DOUBLE_COL, 2.95))
    gs = fig.add_gridspec(1, 2, width_ratios=[1.1, 1.0], wspace=0.25)
    ax = fig.add_subplot(gs[0, 0])
    x = np.arange(len(STRUCT_RUNS))
    w = 0.26
    tests = []
    for exp in (MULTI, ZEROSHOT):
        for cond, tag in ((COR, "seen"), (PARA, "para")):
            tests.append(S.test(f"struct:{exp}_vs_genv1_{tag}", (GENV1, cond), (exp, cond)))
    apply_holm(tests, "Fig10 multi-suite vs gen_v1")
    for i, (lab, exp) in enumerate(STRUCT_RUNS):
        rs = S.rate(exp, COR, SEEN)
        rp = S.rate(exp, PARA, SEEN)
        rh = S.rate(exp, COR, HELD)
        rate_bar(ax, x[i] - w, rs, w, OI["blue"], value_fs=5.6)
        rate_bar(ax, x[i], rp, w, OI["sky"], value_fs=5.6)
        rate_bar(ax, x[i] + w, rh, w, OI["vermillion"], value_fs=5.6, hatch="//////", alpha=0.6)
        S.note(f"Fig10a {lab[0].replace(chr(10), ' ')}: seen {rs.txt()}, para {rp.txt()}, "
               f"held-out {rh.txt()}")
    for j, exp in enumerate((MULTI, ZEROSHOT)):
        tt = tests[2 * j]
        bracket(ax, x[0] - w, x[j + 1] - w, 103 + 12 * j,
                t(f"calib.: {sig_label(tt)}", f"calibr.: {sig_label(tt)}"), fs=5.6)
    for tt in tests:
        S.note(f"Fig10a {tt.label}: {fpp(tt.delta)} [{fpp(tt.boot_lo)}, {fpp(tt.boot_hi)}], "
               f"exact p={fp(tt.p)}, Holm p={fp(tt.p_holm)}")
    ax.set_xticks(x)
    ax.set_xticklabels([t(*lab) for lab, _ in STRUCT_RUNS], fontsize=6.2)
    ax.set_ylim(0, 128)
    ax.set_yticks(range(0, 101, 20))
    ax.spines["left"].set_bounds(0, 100)
    ax.set_ylabel(t("Success rate (%)", "Taxa de sucesso (%)"))
    ygrid(ax)
    held = S.split_tasks(GENV1, HELD)
    ax.legend(handles=[Patch(color=OI["blue"], label=t("Canonical [0..7]", "Canônico [0..7]")),
                       Patch(color=OI["sky"], label=t("Paraphrase [0..7]", "Paráfrase [0..7]")),
                       Patch(facecolor=OI["vermillion"], alpha=0.6, hatch="//////",
                             edgecolor="white", label=t(f"Uncalibrated [{held[0]}, {held[-1]}]",
                                                        f"Não calibradas [{held[0]}, {held[-1]}]"))],
              loc="upper right", bbox_to_anchor=(1.0, 1.0), fontsize=5.8, ncol=1)
    ax.set_title(t("(a) Multi-suite scaling & zero-shot boundary",
                   "(a) Escala multi-suíte e limite zero-shot"), pad=3)

    # ---------------- Panel B: OOD score distributions --------------------------------
    axo = fig.add_subplot(gs[0, 1])
    eps = S.results(ROUTER)["episodes"]
    meta = S.results(ROUTER)["metadata"]["hybrid_ood_router"]
    tau_vals = {round(e["ood_threshold_tau"], 9) for e in eps}
    if len(tau_vals) != 1:
        raise ValueError(f"Inconsistent tau across episodes: {tau_vals}")
    tau = tau_vals.pop()
    q = meta["calibration"]["quantile"]
    splits = [("seen", t("Calibrated [0..7]", "Calibradas [0..7]"), OI["blue"]),
              ("paraphrase", t("Para. [0..7]", "Paráf. [0..7]"), OI["sky"]),
              ("held_out", t(f"Uncalibrated [{held[0]}, {held[-1]}]",
                             f"Não calibradas [{held[0]}, {held[-1]}]"), OI["vermillion"])]
    vals = {s: np.array([e["ood_max_cos"] for e in eps if e["ood_true_split"] == s])
            for s, _, _ in splits}
    lo = min(v.min() for v in vals.values()) - 0.05
    hi = max(v.max() for v in vals.values()) + 0.05
    grid = np.linspace(lo, hi, 300)
    bins = np.linspace(lo, hi, 22)
    for s, lab, c in splits:
        v = vals[s]
        axo.hist(v, bins=bins, density=True, color=c, alpha=0.22, edgecolor="none")
        kde = stats.gaussian_kde(v)
        axo.plot(grid, kde(grid), color=c, lw=1.2, label=f"{lab} (n={v.size})")
        frac_text = float((v < tau).mean())
        S.note(f"Fig10b {s}: n={v.size}, median ood_max_cos {np.median(v):.3f}, "
               f"routed-to-text fraction (score < tau) {fpct(frac_text)}")
    axo.axvline(tau, color="black", lw=0.9, ls="--")
    au_seen = auroc(vals["seen"], vals["held_out"])
    au_para = auroc(vals["paraphrase"], vals["held_out"])
    rep = meta
    S.crosschecks.append({"kind": "auroc", "item": "seen_vs_heldout",
                          "ok": abs(au_seen - rep["ood_auroc_seen_vs_heldout"]) < 6e-4})
    S.crosschecks.append({"kind": "auroc", "item": "paraphrase_vs_heldout",
                          "ok": abs(au_para - rep["ood_auroc_paraphrase_vs_heldout"]) < 6e-4})
    ymax = axo.get_ylim()[1]
    axo.text(tau - 0.01, ymax * 0.94, dec(f"\u03c4 = {tau:.3f}\n(q = {q:.2f})"), ha="right",
             va="top", fontsize=6.0)
    tpr = float((vals["held_out"] < tau).mean())
    fpr = float((vals["seen"] < tau).mean())
    axo.text(0.98, 0.97, t(f"AUROC calib. vs uncalib. = {fnum(au_seen, 3)}\n"
                           f"AUROC para. vs uncalib. = {fnum(au_para, 3)}\n"
                           f"TPR(uncalib.\u2192text) = {fpct(tpr)}\nFPR(calib.\u2192text) = "
                           f"{fpct(fpr)}",
                           f"AUROC cal. vs não cal. = {fnum(au_seen, 3)}\n"
                           f"AUROC paráf. vs não cal. = {fnum(au_para, 3)}\n"
                           f"TPR(não cal.\u2192texto) = {fpct(tpr)}\nFPR(cal.\u2192texto) = "
                           f"{fpct(fpr)}"),
             transform=axo.transAxes, ha="right", va="top", fontsize=5.6,
             bbox=dict(boxstyle="round,pad=0.25", fc="white", ec="#999999", lw=0.5))
    S.note(f"Fig10b tau={tau:.6f} (q={q}); AUROC seen-vs-heldout {au_seen:.3f}, "
           f"para-vs-heldout {au_para:.3f}; TPR {fpct(tpr)}, FPR {fpct(fpr)}")
    axo.set_xlabel(t("t=0 OOD score: max cosine to calibrated prototypes",
                     "Escore OOD em t=0: cosseno máx. aos protótipos calibrados"))
    axo.set_ylabel(t("Density", "Densidade"))
    axo.set_ylim(0, ymax * 1.46)
    ygrid(axo)
    axo.legend(loc="upper left", fontsize=5.5)
    axo.set_title(t("(b) Failure of naive t=0 cosine OOD routing",
                    "(b) Falha do roteamento OOD ingênuo em t=0"), pad=3)
    save(fig, "fig10_structural_limits_zeroshot_and_ood", lang, written)


# ----------------------------------------------------------------------------------------------
# Cross-checks against consolidated reports
# ----------------------------------------------------------------------------------------------
def crosscheck_reports(S: Store) -> None:
    rep = S.report()
    sp = rep["section5_libero_spatial"]["paired_tests"]
    mapping = {"xattn_correct_vs_learned_null_seen": "spatial:xattn_vs_null_seen",
               "xattn_correct_vs_swapped_seen": "spatial:xattn_vs_swapped_seen",
               "xattn_correct_vs_text_comm_seen": "spatial:xattn_vs_text8b_seen",
               "mlpk4_vs_xattn_seen": "spatial:mlpk4_vs_xattn_seen",
               "mlpk4_vs_xattn_para": "spatial:mlpk4_vs_xattn_para"}
    for rk, mk in mapping.items():
        r, m = sp[rk], S.tests[mk]
        ok = math.isclose(r["mcnemar_p_value"], m.p, rel_tol=1e-6) and \
            math.isclose(r["holm_p_value"], m.p_holm, rel_tol=1e-6) and \
            abs(abs(r["diff"]) - abs(m.delta)) < 1e-9
        S.crosschecks.append({"kind": "mcnemar+holm vs final report", "item": rk, "ok": ok})
    for row in rep["section6_genv1_disentanglement"]:
        v = row.get("vs_genv1_para")
        key = f"vs_genv1_para:{row['key']}"
        if v and key in S.tests:
            m = S.tests[key]
            ok = math.isclose(v["mcnemar_p_value"], m.p, rel_tol=1e-6) and \
                math.isclose(v["holm_p_value"], m.p_holm, rel_tol=1e-6)
            S.crosschecks.append({"kind": "mcnemar+holm vs final report", "item": key, "ok": ok})
    tot = rep["section1_reproducibility_and_audit"]["live_episode_accounting"]
    n = 0
    for e in tot["experiments"]:
        n += len(S.results(e["experiment"])["episodes"])
    S.crosschecks.append({"kind": "episode accounting", "item":
                          f"{tot['total_completed_experiments']} runs",
                          "ok": n == tot["total_closed_loop_episodes"]})


# ----------------------------------------------------------------------------------------------
# Insights mined from episode-level logs
# ----------------------------------------------------------------------------------------------
def mine_insights(S: Store) -> list[tuple[str, str]]:
    S.current = "insights"
    out: list[tuple[str, str]] = []
    acct = S.report()["section1_reproducibility_and_audit"]["live_episode_accounting"]
    goal_runs = [e["experiment"] for e in acct["experiments"]
                 if e["task_suite"] == "libero_goal" and e["num_seeds"] == 10]
    # (1) seed hardness pooled over latent-correct seen episodes of all 10-seed Goal runs
    by_seed = defaultdict(lambda: [0, 0])
    by_task = defaultdict(lambda: [0, 0])
    for exp in goal_runs:
        for e in S.results(exp)["episodes"]:
            if e["condition"] in (COR, "latent_bridge_r50") and e["split_group"] == SEEN:
                by_seed[e["seed"]][0] += int(bool(e["success"]))
                by_seed[e["seed"]][1] += 1
                by_task[e["task_id"]][0] += int(bool(e["success"]))
                by_task[e["task_id"]][1] += 1
    seeds = sorted(by_seed)
    table = np.array([[by_seed[s][0], by_seed[s][1] - by_seed[s][0]] for s in seeds])
    chi2, p_seed, dof, _ = stats.chi2_contingency(table)
    rates = {s: by_seed[s][0] / by_seed[s][1] for s in seeds}
    hard, easy = min(rates, key=rates.get), max(rates, key=rates.get)
    out.append((
        f"**Seed hardness is weak but present.** Pooling every latent-correct seen-task episode "
        f"from the {len(goal_runs)} ten-seed LIBERO-Goal runs (n={table.sum()}), success ranges "
        f"from {fpct(rates[hard])} (seed {hard}) to {fpct(rates[easy])} (seed {easy}); "
        f"chi-square homogeneity test chi2={chi2:.1f}, dof={dof}, p = {fp(p_seed)} "
        f"(descriptive: episodes from different runs share initial states and are correlated).",
        f"**A dificuldade por semente é fraca, mas presente.** Agregando todos os episódios "
        f"latentes corretos em tarefas vistas das {len(goal_runs)} execuções LIBERO-Goal com 10 "
        f"sementes (n={table.sum()}), o sucesso varia de {fpct(rates[hard])} (semente {hard}) a "
        f"{fpct(rates[easy])} (semente {easy}); teste qui-quadrado chi2={chi2:.1f}, gl={dof}, "
        f"p = {fp(p_seed)} (descritivo: episódios de execuções diferentes compartilham estados "
        f"iniciais e são correlacionados)."))
    # (2) per-task hardness and receiver-inherent difficulty
    tasks = sorted(by_task)
    trates = {tk: by_task[tk][0] / by_task[tk][1] for tk in tasks}
    orc = {tk: S.rate(GOAL_BASE, "vla_oracle_text", tasks=[tk]).p for tk in tasks}
    rho, p_rho = stats.spearmanr([trates[tk] for tk in tasks], [orc[tk] for tk in tasks])
    worst = min(trates, key=trates.get)
    out.append((
        f"**Per-task difficulty is receiver-inherent.** Across all latent runs, the hardest seen "
        f"task is task {worst} ({fpct(trates[worst])} pooled); per-task latent success correlates "
        f"with Oracle-text per-task success (Spearman rho = {fnum(float(rho))}, p = "
        f"{fp(float(p_rho))}), i.e. the residual latent gap concentrates where the frozen SmolVLA "
        f"policy itself is weakest.",
        f"**A dificuldade por tarefa é inerente ao receptor.** Em todas as execuções latentes, a "
        f"tarefa vista mais difícil é a {worst} ({fpct(trates[worst])} agregado); o sucesso "
        f"latente por tarefa correlaciona-se com o do texto oráculo (Spearman rho = "
        f"{fnum(float(rho))}, p = {fp(float(p_rho))}), ou seja, a lacuna residual concentra-se "
        f"onde a própria política SmolVLA congelada é mais fraca."))
    # (3) step efficiency vs oracle on co-successful pairs
    for suite, oracle, latent in (("LIBERO-Goal", (GOAL_BASE, "vla_oracle_text"), (GENV1, COR)),
                                  ("LIBERO-Spatial", (SP_X, "vla_oracle_text"), (SP_X, COR))):
        so = {(e["task_id"], e["seed"]): e["steps"]
              for e in S.episodes(*oracle, SEEN, success=True)}
        sl = {(e["task_id"], e["seed"]): e["steps"]
              for e in S.episodes(*latent, SEEN, success=True)}
        common = sorted(set(so) & set(sl))
        diff = np.array([sl[k] - so[k] for k in common], float)
        w = stats.wilcoxon(diff) if np.any(diff != 0) else None
        pw = float(w.pvalue) if w is not None else 1.0
        out.append((
            f"**Latent control is as decisive as oracle text ({suite}).** On the {len(common)} "
            f"(task, seed) pairs where both LatentBridge XAttn and Oracle text succeed, the median "
            f"step difference is {np.median(diff):+.0f} steps (mean {diff.mean():+.1f}); Wilcoxon "
            f"signed-rank p = {fp(pw)}.",
            f"**O controle latente é tão decisivo quanto o texto oráculo ({suite}).** Nos "
            f"{len(common)} pares (tarefa, semente) em que LatentBridge XAttn e o oráculo têm "
            f"sucesso, a diferença mediana é de {np.median(diff):+.0f} passos (média "
            f"{dec(f'{diff.mean():+.1f}')}); Wilcoxon p = {fp(pw)}."))
    # (4) held-out attractor: distance to stove/plate on the first held-out task
    held = S.split_tasks(GENV1, HELD)
    for tk in held:
        lb = S.episodes(GENV1, COR, tasks=[tk])
        oc = S.episodes(GOAL_BASE, "vla_oracle_text", tasks=[tk])
        tc = S.episodes(GOAL_BASE, "text_comm", tasks=[tk])
        res = []
        for m in ("min_dist_stove_m", "min_dist_plate_m"):
            a = np.array([e["causal_probe"][m] for e in lb])
            b = np.array([e["causal_probe"][m] for e in oc])
            c = np.array([e["causal_probe"][m] for e in tc])
            pmw = float(stats.mannwhitneyu(a, b).pvalue)
            res.append((m, np.median(a), np.median(b), np.median(c), pmw))
        txt_en = "; ".join(f"{m.replace('_m', '')}: LB {a:.3f} m vs Oracle {b:.3f} m vs Text "
                           f"{c:.3f} m (Mann-Whitney LB vs Oracle p = {fp(p)})"
                           for m, a, b, c, p in res)
        txt_pt = "; ".join(f"{m.replace('_m', '')}: LB {dec(f'{a:.3f}')} m vs Oráculo "
                           f"{dec(f'{b:.3f}')} m vs Texto {dec(f'{c:.3f}')} m (Mann-Whitney "
                           f"LB vs Oráculo p = {fp(p)})" for m, a, b, c, p in res)
        out.append((f"**Held-out task {tk} probe medians.** {txt_en}.",
                    f"**Medianas das sondas na tarefa não vista {tk}.** {txt_pt}."))
    # (5) Spatial: text-comm message collapse
    tc = S.episodes(SP_X, "text_comm")
    per_task = defaultdict(set)
    for e in tc:
        for s in e.get("generated_texts") or [e.get("generated_text") or ""]:
            per_task[e["task_id"]].add(s.strip().lower())
    all_msgs = set().union(*per_task.values())
    dominant = max(all_msgs, key=lambda m: sum(m in v for v in per_task.values()))
    n_dom = sum(dominant in v for v in per_task.values())
    out.append((
        f"**Why Text-Comm collapses on LIBERO-Spatial.** The 8B sender emitted only "
        f"{len(all_msgs)} distinct messages across {len(per_task)} spatial tasks; the message "
        f"'{dominant}' appears in {n_dom}/{len(per_task)} tasks. Spatial tasks differ only by "
        f"*which* black bowl to pick, so a short referring expression is ambiguous, whereas the "
        f"continuous latent preserves the spatial referent.",
        f"**Por que o Text-Comm colapsa no LIBERO-Spatial.** O emissor 8B gerou apenas "
        f"{len(all_msgs)} mensagens distintas em {len(per_task)} tarefas espaciais; a mensagem "
        f"'{dominant}' aparece em {n_dom}/{len(per_task)} tarefas. As tarefas espaciais diferem "
        f"apenas em *qual* tigela preta pegar, logo uma expressão curta é ambígua, enquanto o "
        f"latente contínuo preserva o referente espacial."))
    # (6) Spatial: bowl displacement on failures (grasp-but-misplace vs no-interaction)
    for lab, exp in (("XAttn K=32", SP_X), ("MLP-Pool K=4", SP_M)):
        fails = S.episodes(exp, COR, SEEN, success=False)
        moved = [e for e in fails if e["causal_probe"]["bowl_displacement_m"] > 0.05]
        out.append((
            f"**Spatial failure mode ({lab}).** {len(moved)}/{len(fails)} failed seen episodes "
            f"still displaced a bowl by > 5 cm, i.e. most failures are manipulation/placement "
            f"errors after correct grounding rather than grounding failures."
            if len(moved) * 2 >= len(fails) else
            f"**Spatial failure mode ({lab}).** Only {len(moved)}/{len(fails)} failed seen "
            f"episodes displaced a bowl by > 5 cm, i.e. most failures never engage the object.",
            f"**Modo de falha espacial ({lab}).** {len(moved)}/{len(fails)} episódios vistos que "
            f"falharam ainda deslocaram uma tigela em > 5 cm, ou seja, a maioria das falhas é de "
            f"manipulação/posicionamento após o aterramento correto."
            if len(moved) * 2 >= len(fails) else
            f"**Modo de falha espacial ({lab}).** Apenas {len(moved)}/{len(fails)} episódios "
            f"vistos que falharam deslocaram uma tigela em > 5 cm, ou seja, a maioria das falhas "
            f"nem chega a interagir com o objeto."))
    # (7) Determinism of the bridge-free ambiguous condition across runs
    amb_runs = [e for e in goal_runs
                if any(x["condition"] == "vla_alone_ambiguous" for x in S.results(e)["episodes"])]
    outs = [S.outcomes(e, "vla_alone_ambiguous", None) for e in amb_runs]
    keys = sorted(set.intersection(*[set(o) for o in outs]))
    agree = np.mean([len({o[k] for o in outs}) == 1 for k in keys])
    succ_tot = sum(sum(o.values()) for o in outs)
    out.append((
        f"**Simulator determinism check.** The bridge-free Ambiguous condition was re-run in "
        f"{len(amb_runs)} ten-seed Goal runs; outcomes agree on {fpct(float(agree))} of "
        f"{len(keys)} (task, seed) cells ({succ_tot} total successes over "
        f"{len(amb_runs) * len(keys)} episodes), supporting cross-run (task, seed) pairing.",
        f"**Verificação de determinismo do simulador.** A condição Ambígua sem ponte foi repetida "
        f"em {len(amb_runs)} execuções Goal com 10 sementes; os resultados coincidem em "
        f"{fpct(float(agree))} das {len(keys)} células (tarefa, semente) ({succ_tot} sucessos em "
        f"{len(amb_runs) * len(keys)} episódios), o que sustenta o pareamento entre execuções."))
    # (8) Router routing decisions
    eps = S.results(ROUTER)["episodes"]
    rt = defaultdict(lambda: [0, 0])
    for e in eps:
        rt[e["ood_true_split"]][0] += int(e["routed_branch"] == "text")
        rt[e["ood_true_split"]][1] += 1
    txt = ", ".join(f"{s}: {a}/{b}" for s, (a, b) in sorted(rt.items()))
    out.append((f"**Router decisions (episodes routed to text).** {txt} -- the held-out tasks "
                f"that most needed the text fallback were never routed to it.",
                f"**Decisões do roteador (episódios roteados para texto).** {txt} -- as tarefas "
                f"não vistas, que mais precisavam do fallback textual, nunca foram roteadas."))
    return out


# ----------------------------------------------------------------------------------------------
# LaTeX tables
# ----------------------------------------------------------------------------------------------
def tex_esc(s: str) -> str:
    return (s.replace("\\", r"\textbackslash{}").replace("_", r"\_").replace("%", r"\%")
            .replace("&", r"\&").replace("#", r"\#").replace("\n", " "))


def tex_rate(r: Rate) -> str:
    lo, hi = r.ci
    return f"{dec(f'{100 * r.p:.1f}')} [{dec(f'{100 * lo:.1f}')}, {dec(f'{100 * hi:.1f}')}]"


def tex_p(p: float) -> str:
    s = fp(p)
    m = re.match(r"^(-?[\d.,]+)e([+-]\d+)$", s)
    if m:
        return f"${m.group(1)}\\times10^{{{int(m.group(2))}}}$"
    return s


def tex_pp(x: float) -> str:
    return dec(f"{100 * x:+.1f}")


def build_tables(S: Store) -> str:
    S.record = False
    parts = [f"% Auto-generated by scripts/generate_paper_figures.py ({_LANG}). Do not edit.\n"
             "% Requires \\usepackage{booktabs}. Rates: % with 95% Wilson CIs. Paired tests: "
             "exact McNemar, Holm-adjusted; Delta CIs: paired bootstrap (B=10,000).\n"]
    # --- Table 1: master dual suite -----------------------------------------------------
    rows = []
    for key in COND_STYLE:
        cells = [tex_esc(cname(key))]
        for suite in ("goal", "spatial"):
            exp, cond = next((e, c) for k, e, c in FIG01_CONDS[suite] if k == key)
            rs, rh = S.rate(exp, cond, SEEN), S.rate(exp, cond, HELD)
            cells += [tex_rate(rs), f"{rs.k}/{rs.n}", tex_rate(rh), f"{rh.k}/{rh.n}"]
        rows.append(" & ".join(cells) + r" \\")
    tests_rows = []
    for suite in ("goal", "spatial"):
        for tt in [v for k, v in S.tests.items() if k.startswith(f"{suite}:")]:
            tests_rows.append(" & ".join([
                "Goal" if suite == "goal" else "Spatial", tex_esc(tt.label.split(":", 1)[1]),
                tex_pp(tt.delta), f"[{tex_pp(tt.boot_lo)}, {tex_pp(tt.boot_hi)}]",
                f"{tt.n_fixed}/{tt.n_broken}", tex_p(tt.p), tex_p(tt.p_holm)]) + r" \\")
    parts.append(r"""
\begin{table*}[t]
\centering
\caption{%s}
\label{tab:master_dual_suite}
\footnotesize
\setlength{\tabcolsep}{3.5pt}
\begin{tabular}{lcccccccc}
\toprule
 & \multicolumn{4}{c}{LIBERO-Goal} & \multicolumn{4}{c}{LIBERO-Spatial} \\
\cmidrule(lr){2-5}\cmidrule(lr){6-9}
%s & %s & $k/n$ & %s & $k/n$ & %s & $k/n$ & %s & $k/n$ \\
\midrule
%s
\bottomrule
\end{tabular}

\vspace{4pt}
\begin{tabular}{llccccc}
\toprule
%s & %s & $\Delta$ (pp) & %s & $n_{+}/n_{-}$ & $p$ (McNemar) & $p_{\mathrm{Holm}}$ \\
\midrule
%s
\bottomrule
\end{tabular}
\end{table*}
""" % (t("Master dual-suite closed-loop comparison (10 seeds). Success rate (\\%) with 95\\% "
         "Wilson CIs on calibrated [0..7] and uncalibrated [8, 9] tasks; bottom: paired tests "
         "on calibrated tasks ($n_{+}$ = fixed, $n_{-}$ = broken by the candidate).",
         "Comparação mestre em malha fechada nas duas suítes (10 sementes). Taxa de sucesso "
         "(\\%) com IC 95\\% de Wilson em tarefas calibradas [0..7] e não calibradas [8, 9]; "
         "abaixo: testes pareados em calibradas ($n_{+}$ = corrigidos, $n_{-}$ = quebrados pelo candidato)."),
       t("Condition", "Condição"), t("Calibrated", "Calibradas"), t("Uncalibrated", "Não calibradas"),
       t("Calibrated", "Calibradas"), t("Uncalibrated", "Não calibradas"), "\n".join(rows),
       t("Suite", "Suíte"), t("Comparison", "Comparação"), t("Boot. 95\\% CI", "IC 95\\% boot."),
       "\n".join(tests_rows)))
    # --- Table 2: rate distortion ----------------------------------------------------
    rd = []
    for k in sorted(GENV1_K):
        exp = GENV1_K[k]
        nl, kib = S.payload_kib(exp)
        rs, rp = S.rate(exp, COR, SEEN), S.rate(exp, PARA, SEEN)
        comp = S.payload_kib(GENV1)[1] / kib
        if k == 32:
            dcell = ["--", "--", "--", "--"]
        else:
            tt = S.tests[f"rd:k{k}_vs_k32_seen"]
            dcell = [tex_pp(tt.delta), f"[{tex_pp(tt.boot_lo)}, {tex_pp(tt.boot_hi)}]",
                     tex_p(tt.p), tex_p(tt.p_holm)]
        rd.append(" & ".join([str(nl), dec(f"{kib:.2f}"), dec(f"{comp:.0f}") + r"$\times$",
                              tex_rate(rs), tex_rate(rp)] + dcell) + r" \\")
    parts.append(r"""
\begin{table*}[t]
\centering
\caption{%s}
\label{tab:rate_distortion}
\footnotesize
\begin{tabular}{rrrcccccc}
\toprule
$K$ & %s & %s & %s & %s & $\Delta_{\mathrm{seen}}$ (pp) & %s & $p$ & $p_{\mathrm{Holm}}$ \\
\midrule
%s
\bottomrule
\end{tabular}
\end{table*}
""" % (t("Rate--distortion sweep of the revised calibration (Cross-Attn, dual layers, Qwen3-VL-8B). Deltas are "
         "paired against $K{=}32$ on calibrated tasks [0..7] (Holm family of 4).",
         "Varredura taxa--distorção da calibração revisada (Cross-Attn, camadas duplas, Qwen3-VL-8B). "
         "Deltas pareados contra $K{=}32$ em tarefas calibradas [0..7] (família de Holm com 4 testes)."),
       t("Payload (KiB)", "Carga (KiB)"), t("Compr.", "Compr."), t("Calibrated (\\%)", "Calibradas (\\%)"),
       t("Paraphrase (\\%)", "Paráfrase (\\%)"), t("Boot. 95\\% CI", "IC 95\\% boot."),
       "\n".join(rd)))
    # --- Table 3: Pareto & CUDA ------------------------------------------------------
    raw = S.load(CUDA_RAW)
    summ = S.load(CUDA_SUMMARY)
    pr = []
    for r in pareto_rows(S):
        cr = raw["coresident_raw_ms"][r["profile"]]
        if r["text"]:
            v = np.asarray(cr["text_comm_ms"], float)
            params = gfl = "--"
            pay = "--"
        else:
            v = np.asarray(cr["slow_prefill_ms"], float)
            b = summ["bridges"][r["bridge"]]
            params = dec(f"{b['trainable_params'] / 1e6:.2f}")
            gfl = dec(f"{b['gflops']:.2f}")
            pay = dec(f"{r['payload_kib']:.2f}")
        para = tex_rate(r["para"]) if r["para"] else "--"
        pr.append(" & ".join([
            tex_esc(t(*r["label"])), params, gfl, pay,
            dec(f"{np.mean(v):.2f}"), dec(f"{np.percentile(v, 99):.2f}"),
            dec(f"{r['latency_ms']:.2f}"), dec(f"{r['vram_gib']:.2f}"),
            dec(f"{r['vram_res_gib']:.2f}"),
            tex_rate(r["seen"]), para]) + r" \\")
    parts.append(r"""
\begin{table*}[t]
\centering
\caption{%s}
\label{tab:pareto_cuda}
\footnotesize
\setlength{\tabcolsep}{2.8pt}
\begin{tabular}{lrrrrrrrrcc}
\toprule
%s & %s & GFLOPs & %s & %s & %s & %s & %s & %s & %s & %s \\
\midrule
%s
\bottomrule
\end{tabular}
\end{table*}
""" % (t(f"Pareto and CUDA-event profiling on an {summ['gpu_name']} "
         f"({summ['timed_iters']} timed iterations after {summ['warmup_iters']} warm-up). For "
         "latent rows the stage is the slow prefill; for Text-Comm rows it is autoregressive "
         "decoding. Cycle = prefill mean + bridge mean. Peak VRAM reports both post-pruning "
         "allocated and peak loading reserved memory.",
         f"Pareto e perfilamento por eventos CUDA numa {summ['gpu_name']} "
         f"({summ['timed_iters']} iterações medidas após {summ['warmup_iters']} de aquecimento). "
         "Nas linhas latentes o estágio é o prefill lento; nas de Text-Comm, a decodificação "
         "autorregressiva. Ciclo = média do prefill + média da ponte. Reporta-se tanto VRAM alocada "
         "pós-poda quanto reservada de pico no carregamento."),
       t("Configuration", "Configuração"), t("Params (M)", "Parâm. (M)"),
       t("Payload (KiB)", "Carga (KiB)"), t("Stage mean (ms)", "Média estágio (ms)"),
       t("Stage P99 (ms)", "P99 estágio (ms)"), t("Cycle (ms)", "Ciclo (ms)"),
       t("Alloc VRAM (GiB)", "VRAM aloc. (GiB)"), t("Res. VRAM (GiB)", "VRAM res. (GiB)"),
       t("Calibrated (\\%)", "Calibradas (\\%)"),
       t("Paraphrase (\\%)", "Paráfrase (\\%)"), "\n".join(pr)))
    # --- Table 4: Calibration-component ablation (forensically aligned) --------------
    te = []
    for lab, exp, has_aligned_para, geom_key, wo, wg, wor in ABL_ALL:
        rs = S.rate(exp, COR, SEEN)
        rp_str = tex_rate(S.rate(exp, PARA, SEEN)) if has_aligned_para else "--"
        cache_str = t("Yes", "Sim") if has_aligned_para else t("No", "Não")
        if exp == ABL_GEOM:
            ts = S.tests["abl:geom_vs_para_seen"]
            tp = S.tests["abl:geom_vs_para_para"]
            dc = [tex_pp(ts.delta), tex_p(ts.p_holm), tex_pp(tp.delta), tex_p(tp.p_holm)]
        elif exp == GENV1:
            ts = S.tests["abl:full_vs_geom_seen"]
            tp = S.tests["abl:full_vs_geom_para"]
            dc = [tex_pp(ts.delta), tex_p(ts.p_holm), tex_pp(tp.delta), tex_p(tp.p_holm)]
        else:
            dc = ["--"] * 4
        te.append(" & ".join([
            tex_esc(t(*lab)), cache_str,
            dec(f"{wo:.2f}" if wo == 0.25 else f"{wo:.1f}"),
            dec(f"{wg:.1f}"), dec(f"{wor:.1f}"),
            tex_rate(rs), rp_str] + dc) + r" \\")
    parts.append(r"""
\begin{table*}[t]
\centering
\caption{%s}
\label{tab:calibration_ablation}
\footnotesize
\setlength{\tabcolsep}{3.0pt}
\begin{tabular}{lcccccccccc}
\toprule
%s & %s & $w_{\mathrm{ortho}}$ & $w_{\mathrm{geom}}$ & $w_{\mathrm{oracle}}$ & %s & %s & %s \\
\midrule
%s
\bottomrule
\end{tabular}
\end{table*}
""" % (t("Calibration-component ablation on LIBERO-Goal calibrated tasks [0..7]. Legacy baseline "
         "paraphrase cells are omitted (--) due to prompt-mapping misalignment audited via physical "
         "probes. Paired step deltas ($\\Delta$) compare adjacent post-fix aligned variants (exact "
         "McNemar, Holm family of 6).",
         "Ablação dos componentes de calibração nas tarefas calibradas [0..7] do LIBERO-Goal. "
         "Células de paráfrase dos baselines legados são omitidas (--) devido ao desalinhamento "
         "no mapeamento de prompts auditado por sondas físicas. Os deltas pareados ($\\Delta$) "
         "comparam variantes adjacentes com mapa alinhado (McNemar exato, família de Holm m=6)."),
       t("Variant", "Variante"), t("Para. cache", "Cache paráf."),
       t("Calibrated (\\%)", "Calibradas (\\%)"),
       t("Paraphrase (\\%)", "Paráfrase (\\%)"),
       r"$\Delta_{\mathrm{cal}}$ & $p_{\mathrm{Holm}}$ & "
       r"$\Delta_{\mathrm{par}}$ & $p_{\mathrm{Holm}}$", "\n".join(te)))
    S.record = True
    return "".join(parts)


# ----------------------------------------------------------------------------------------------
# Guide
# ----------------------------------------------------------------------------------------------
FIG_META = {
    "fig01_master_dual_suite_comparison": (
        "Master dual-suite comparison with 95% Wilson CIs on calibrated [0..7] and uncalibrated "
        "[8, 9] tasks; brackets show Holm-adjusted exact McNemar tests (5-test family per suite).",
        "Comparação mestre nas duas suítes com IC 95% de Wilson em tarefas calibradas [0..7] e "
        "não calibradas [8, 9]; colchetes mostram McNemar exato com ajuste de Holm (m=5 por suíte)."),
    "fig02_per_task_heatmap": (
        "Per-task success (k/10 per cell) for LIBERO-Goal and LIBERO-Spatial; the dashed line "
        "separates calibrated [0..7] from uncalibrated [8, 9] tasks.",
        "Sucesso por tarefa (k/10 por célula) em LIBERO-Goal e LIBERO-Spatial; a linha "
        "tracejada separa tarefas calibradas [0..7] de não calibradas [8, 9]."),
    "fig03_rate_distortion_compression": (
        "Rate-distortion of the latent channel: success vs number of latent tokens K (bottom) "
        "and BF16 payload (top), with Wilson ribbons, legacy scratch points and text/oracle "
        "references.",
        "Taxa-distorção do canal latente: sucesso vs número de tokens latentes K (abaixo) e "
        "carga BF16 (acima), com faixas de Wilson, pontos legados e referências texto/oráculo."),
    "fig04_pareto_edge_hero": (
        "(a) Latency-accuracy-VRAM Pareto frontier from synchronized CUDA events; (b) sender "
        "scaling (latent vs text) and physical early-exit savings.",
        "(a) Fronteira de Pareto latência-acurácia-VRAM a partir de eventos CUDA sincronizados; "
        "(b) escala do emissor (latente vs texto) e ganhos físicos da saída antecipada."),
    "fig05_cuda_latency_distributions_and_tails": (
        "(a) Raw steady-state CUDA-event latency distributions (violin, box, P95/P99); "
        "(b) closed-loop P50/P95/P99 of latent prefill vs autoregressive text.",
        "(a) Distribuições brutas de latência por eventos CUDA (violino, caixa, P95/P99); "
        "(b) P50/P95/P99 em malha fechada do prefill latente vs texto autorregressivo."),
    "fig06_gen_v1_disentanglement_and_mcnemar": (
        "(a) Calibration-component ablation across canonical [0..7] and forensically aligned "
        "paraphrase [0..7] evaluations; (b) inter-task centroid cosine and across-task eRank shift.",
        "(a) Ablação dos componentes de calibração em canônico [0..7] e paráfrases alinhadas "
        "[0..7]; (b) deslocamento do cosseno entre centróides e do eRank entre tarefas."),
    "fig07_architecture_layers_and_compute": (
        "(a) Bridge parameters, GFLOPs, CUDA latency and closed-loop accuracy; (b) sender-layer "
        "ablation (dual vs L18-only vs L36-only vs MLP-Pool).",
        "(a) Parâmetros, GFLOPs, latência CUDA e acurácia em malha fechada das pontes; "
        "(b) ablação de camada do emissor (dual vs só L18 vs só L36 vs MLP-Pool)."),
    "fig08_refresh_cadence_and_steps_to_success": (
        "(a) Refresh-cadence curve (aggregate calibrated vs the 2-stage task); (b, c) steps-to-success "
        "distributions of successful calibrated episodes.",
        "(a) Curva de cadência de atualização (agregado calibradas vs tarefa de 2 etapas); (b, c) "
        "distribuições de passos até o sucesso em episódios calibrados bem-sucedidos."),
    "fig09_physical_probes_and_failure_diagnostics": (
        "(a) Physical probes on uncalibrated LIBERO-Goal tasks [8, 9] (minimum end-effector distances); "
        "(b) LIBERO-Spatial causal probes (bowl displacement, approach distance, path length).",
        "(a) Sondas físicas nas tarefas LIBERO-Goal não calibradas [8, 9] (distâncias mínimas do efetuador); "
        "(b) sondas causais LIBERO-Spatial (deslocamento da tigela, aproximação, caminho)."),
    "fig10_structural_limits_zeroshot_and_ood": (
        "(a) Multi-suite scaling and the structural zero-shot boundary; (b) t=0 OOD score "
        "distributions explaining the failure of naive routing.",
        "(a) Escala multi-suíte e o limite estrutural zero-shot; (b) distribuições do escore OOD "
        "em t=0 que explicam a falha do roteamento ingênuo."),
}


def build_guide(S: Store, insights: list[tuple[str, str]], files: list[Path]) -> str:
    rep = S.report()
    acct = rep["section1_reproducibility_and_audit"]["live_episode_accounting"]
    man = S.load(REPRO)
    L = ["# FIGURES_GUIDE -- LatentBridge RTX 5090 paper figures", "",
         "Auto-generated by `scripts/generate_paper_figures.py`. Every number below is parsed "
         "from `outputs/**.json` at generation time.", "",
         f"- Closed-loop accounting: **{acct['total_closed_loop_episodes']} episodes** across "
         f"**{acct['total_completed_experiments']} completed runs**.",
         f"- Hardware: {man['hardware']['gpu_name']} ({man['hardware']['compute_capability']}), "
         f"CUDA {man['hardware']['cuda_runtime']}, torch {man['software']['torch']}; git "
         f"`{man['git']['commit_short']}`.",
         "- Statistics: 95% Wilson score CIs on rates; exact two-sided McNemar on (task, seed) "
         f"pairs; paired bootstrap 95% CIs (B = {BOOT_B}, seed {BOOT_SEED}); Holm-Bonferroni "
         "within the declared family (listed per test in `computed_stats.json`).",
         "- Languages: `en/` (ICML/TMLR) and `pt/` (TCC IEEEtran, decimal comma). Formats: "
         "vector PDF (Type-42 fonts) and 300-DPI PNG.", "",
         "## Figure catalogue", ""]
    for name, (cap_en, cap_pt) in FIG_META.items():
        fid = name[:5]
        L += [f"### `{name}`", "",
              f"- Files: `en/{name}.pdf`, `en/{name}.png`, `pt/{name}.pdf`, `pt/{name}.png`",
              "- JSON sources: " + ", ".join(f"`{s}`" for s in sorted(S.sources.get(fid, []))),
              f"- Caption (EN): {cap_en}",
              f"- Legenda (PT-BR): {cap_pt}", "", "<details><summary>Key numbers verified "
              "(click)</summary>", ""]
        L += [f"- {n}" for n in S.numbers.get(fid, [])]
        L += ["", "</details>", ""]
    L += ["## Cross-checks against consolidated reports", "",
          "| Check | Item | Status |", "| --- | --- | --- |"]
    for c in S.crosschecks:
        L.append(f"| {c['kind']} | `{c['item']}` | {'PASS' if c['ok'] else 'MISMATCH'} |")
    n_ok = sum(c["ok"] for c in S.crosschecks)
    L += ["", f"{n_ok}/{len(S.crosschecks)} cross-checks passed.", ""]
    L += ["## Statistical-honesty notes (auto-derived)", ""]
    for key, tt in sorted(S.tests.items()):
        if tt.p < 0.05 <= tt.p_holm:
            L.append(f"- `{key}`: raw exact McNemar p = {fp(tt.p)} is < 0.05 but Holm-adjusted "
                     f"p = {fp(tt.p_holm)} ({tt.family}) is not; report as a trend, not a "
                     f"family-wise significant effect.")
    eq = [k for k, tt in S.tests.items() if tt.p_holm >= 0.05 and abs(tt.delta) <= 0.1]
    L.append("- No significant difference at the alpha = 0.05 family-wise level "
             "(|Delta| <= 10 pp, Holm p >= 0.05; evaluate paired TOST for formal non-inferiority): "
             + ", ".join(f"`{k}`" for k in sorted(eq)))
    L += ["", "## New / non-obvious empirical patterns (mined from episode-level JSONs)", ""]
    for en, pt in insights:
        L += [f"- {en}", f"  - *PT-BR:* {pt}"]
    L += ["", "## Generated files", ""]
    L += [f"- `{p.relative_to(ROOT)}`" for p in sorted(set(files))]
    return "\n".join(L) + "\n"


# ----------------------------------------------------------------------------------------------
# Verification
# ----------------------------------------------------------------------------------------------
FIG_NAMES = list(FIG_META)
BAD_TOKENS = re.compile(r"\bNaN\b|\bnan\b|\bNone\b|p\s*=\s*0(?![.,\d])")


def verify(langs: list[str]) -> bool:
    ok = True
    n = 0
    for lang in langs:
        for name in FIG_NAMES:
            for ext in ("pdf", "png"):
                p = FIG_ROOT / lang / f"{name}.{ext}"
                if not p.exists():
                    print(f"[FAIL] missing {p}")
                    ok = False
                    continue
                n += 1
                size = p.stat().st_size
                if ext == "png":
                    img = plt.imread(p)
                    std = float(np.std(img))
                    if size <= 20 * 1024 or std <= 0:
                        print(f"[FAIL] {p.name} ({lang}) size={size} std={std:.4f}")
                        ok = False
                elif size <= 5 * 1024:
                    print(f"[FAIL] {p} suspiciously small ({size} B)")
                    ok = False
    print(f"[verify] {n} image files found for langs={langs}")
    for rel in ("tables_ieeetran.tex", "FIGURES_GUIDE.md"):
        p = FIG_ROOT / rel
        if not p.exists():
            print(f"[FAIL] missing {p}")
            ok = False
            continue
        bad = BAD_TOKENS.findall(p.read_text())
        if bad:
            print(f"[FAIL] {rel} contains forbidden tokens: {sorted(set(bad))}")
            ok = False
    print("[verify] PASS" if ok else "[verify] FAIL")
    return ok


# ----------------------------------------------------------------------------------------------
# Main
# ----------------------------------------------------------------------------------------------
FIGURES = [fig01, fig02, fig03, fig04, fig05, fig06, fig07, fig08, fig09, fig10]


def json_safe(o: Any) -> Any:
    if isinstance(o, float):
        return None if (math.isnan(o) or math.isinf(o)) else o
    if isinstance(o, dict):
        return {k: json_safe(v) for k, v in o.items()}
    if isinstance(o, (list, tuple)):
        return [json_safe(v) for v in o]
    return o


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--lang", choices=["en", "pt", "both"], default="both")
    ap.add_argument("--no-verify", action="store_true")
    args = ap.parse_args(argv)
    langs = ["en", "pt"] if args.lang == "both" else [args.lang]
    setup_style()
    S = Store(ROOT)
    written: list[Path] = []
    FIG_ROOT.mkdir(parents=True, exist_ok=True)
    for li, lang in enumerate(langs):
        set_lang(lang)
        S.record = li == 0
        for fn in FIGURES:
            S.current = fn.__name__
            fn(S, lang, written)
            print(f"[{lang}] {fn.__name__} done")
    S.current = "crosscheck"
    S.record = True
    crosscheck_reports(S)
    set_lang("en")
    insights_en = [en for en, _ in mine_insights(S)]
    set_lang("pt")
    insights_pt = [pt for _, pt in mine_insights(S)]
    insights = list(zip(insights_en, insights_pt))
    for lang in ("en", "pt"):
        set_lang(lang)
        tex = build_tables(S)
        name = "tables_ieeetran.tex" if lang == "en" else "tables_ieeetran_pt.tex"
        (FIG_ROOT / name).write_text(tex)
        written.append(FIG_ROOT / name)
    set_lang("en")
    stats_path = FIG_ROOT / "computed_stats.json"
    stats_path.write_text(json.dumps(json_safe({
        "boot_B": BOOT_B, "boot_seed": BOOT_SEED,
        "rates": S.rates, "paired_tests": {k: v.as_dict() for k, v in S.tests.items()},
        "crosschecks": S.crosschecks}), indent=1))
    written.append(stats_path)
    written.append(FIG_ROOT / "FIGURES_GUIDE.md")
    (FIG_ROOT / "FIGURES_GUIDE.md").write_text(build_guide(S, insights, written))
    n_ok = sum(c["ok"] for c in S.crosschecks)
    print(f"[crosscheck] {n_ok}/{len(S.crosschecks)} passed")
    for c in S.crosschecks:
        if not c["ok"]:
            print(f"   MISMATCH {c}")
    print("\n[insights]")
    for en, _ in insights:
        print(" -", en)
    if args.no_verify:
        return 0
    return 0 if verify(langs) else 1


if __name__ == "__main__":
    sys.exit(main())
