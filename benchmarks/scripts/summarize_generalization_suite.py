#!/usr/bin/env python3
"""Summarize generalization upgrade experiments vs. the 10-seed LIBERO-Goal baseline."""

from __future__ import annotations

import argparse
import json
import math
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Mapping, Sequence

from latent_bridge_bench.evaluation.libero import wilson_confidence_interval


@dataclass(frozen=True)
class ExperimentSpec:
    key: str
    label: str
    stage: str
    num_latents: int
    warmstart: str


EXPERIMENTS: tuple[ExperimentSpec, ...] = (
    ExperimentSpec(
        key="libero_goal_10tasks_10seeds",
        label="Baseline (K=32 warmstart, ortho)",
        stage="Baseline",
        num_latents=32,
        warmstart="500M_full_2500_250_250",
    ),
    ExperimentSpec(
        key="libero_goal_gen_v1",
        label="Stage A (8-task + para + distill + geom)",
        stage="Stage A",
        num_latents=32,
        warmstart="scratch",
    ),
    ExperimentSpec(
        key="libero_multisuite_gen_v1",
        label="Stage B (28-task multisuite + distill + geom)",
        stage="Stage B",
        num_latents=32,
        warmstart="scratch",
    ),
    ExperimentSpec(
        key="libero_goal_10tasks_k32_scratch",
        label="Stage C (K=32 scratch, 10 seeds)",
        stage="Stage C",
        num_latents=32,
        warmstart="scratch",
    ),
    ExperimentSpec(
        key="libero_goal_10tasks_k16_10seeds",
        label="Stage C (K=16 scratch, 10 seeds)",
        stage="Stage C",
        num_latents=16,
        warmstart="scratch",
    ),
    ExperimentSpec(
        key="libero_goal_10tasks_k8_10seeds",
        label="Stage C (K=8 scratch, 10 seeds)",
        stage="Stage C",
        num_latents=8,
        warmstart="scratch",
    ),
)


def exact_mcnemar_p_value(
    baseline_episodes: Sequence[Mapping[str, Any]],
    candidate_episodes: Sequence[Mapping[str, Any]],
    *,
    condition: str,
    task_ids: set[int] | None = None,
) -> dict[str, Any]:
    """Compute exact two-sided McNemar p-value over shared (task_id, seed) pairs."""
    base_map: dict[tuple[int, int], bool] = {}
    for ep in baseline_episodes:
        if ep.get("condition") != condition:
            continue
        tid = int(ep["task_id"])
        if task_ids is not None and tid not in task_ids:
            continue
        base_map[(tid, int(ep["seed"]))] = bool(ep.get("success", False))

    cand_map: dict[tuple[int, int], bool] = {}
    for ep in candidate_episodes:
        if ep.get("condition") != condition:
            continue
        tid = int(ep["task_id"])
        if task_ids is not None and tid not in task_ids:
            continue
        cand_map[(tid, int(ep["seed"]))] = bool(ep.get("success", False))

    shared_keys = sorted(set(base_map.keys()) & set(cand_map.keys()))
    n_pairs = len(shared_keys)
    n01 = 0  # baseline fail, candidate pass
    n10 = 0  # baseline pass, candidate fail
    for k in shared_keys:
        b_ok = base_map[k]
        c_ok = cand_map[k]
        if not b_ok and c_ok:
            n01 += 1
        elif b_ok and not c_ok:
            n10 += 1

    n_disc = n01 + n10
    if n_pairs == 0:
        return {"n_pairs": 0, "n01": 0, "n10": 0, "p_value": None}
    if n_disc == 0:
        return {"n_pairs": n_pairs, "n01": 0, "n10": 0, "p_value": 1.0}

    k_min = min(n01, n10)
    tail = sum(math.comb(n_disc, k) for k in range(k_min + 1)) * (0.5**n_disc)
    p_val = min(1.0, 2.0 * tail)
    return {
        "n_pairs": n_pairs,
        "n01": n01,
        "n10": n10,
        "p_value": round(p_val, 6),
    }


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


def _extract_metrics(
    spec: ExperimentSpec,
    data: Mapping[str, Any],
    baseline_data: Mapping[str, Any] | None,
) -> dict[str, Any]:
    episodes: list[Mapping[str, Any]] = list(data.get("episodes", []))
    base_episodes: list[Mapping[str, Any]] = (
        list(baseline_data.get("episodes", [])) if baseline_data is not None else []
    )
    seen_ids = set(range(8))
    held_ids = {8, 9}

    def _subset(cond: str, tids: set[int] | None = None) -> list[Mapping[str, Any]]:
        return [
            e
            for e in episodes
            if e.get("condition") == cond and (tids is None or int(e["task_id"]) in tids)
        ]

    metrics: dict[str, Any] = {
        "seen_correct": _rate_entry(_subset("latent_bridge_correct", seen_ids)),
        "held_out_correct": _rate_entry(_subset("latent_bridge_correct", held_ids)),
        "task_8": _rate_entry(_subset("latent_bridge_correct", {8})),
        "task_9": _rate_entry(_subset("latent_bridge_correct", {9})),
        "paraphrase_seen": _rate_entry(_subset("latent_bridge_paraphrase", seen_ids)),
        "swapped_seen": _rate_entry(_subset("latent_bridge_swapped", seen_ids)),
        "learned_null_seen": _rate_entry(_subset("learned_null", seen_ids)),
        "static_t0_seen": _rate_entry(_subset("latent_bridge_static_t0", seen_ids)),
        "vla_ambig_seen": _rate_entry(_subset("vla_alone_ambiguous", seen_ids)),
    }

    mcnemar_vs_baseline: dict[str, Any] = {}
    if baseline_data is not None and spec.key != "libero_goal_10tasks_10seeds":
        mcnemar_vs_baseline = {
            "seen_correct": exact_mcnemar_p_value(
                base_episodes, episodes, condition="latent_bridge_correct", task_ids=seen_ids
            ),
            "held_out_correct": exact_mcnemar_p_value(
                base_episodes, episodes, condition="latent_bridge_correct", task_ids=held_ids
            ),
            "paraphrase_seen": exact_mcnemar_p_value(
                base_episodes, episodes, condition="latent_bridge_paraphrase", task_ids=seen_ids
            ),
        }

    latency = (data.get("metadata") or {}).get("latency") or {}
    payload_kb_bf16 = round((spec.num_latents * 960 * 2) / 1024.0, 2)
    return {
        "key": spec.key,
        "label": spec.label,
        "stage": spec.stage,
        "status": "COMPLETED",
        "num_latents": spec.num_latents,
        "warmstart": spec.warmstart,
        "payload_kb_bf16": payload_kb_bf16,
        "total_episodes": int(data.get("total_episodes", len(episodes))),
        "metrics": metrics,
        "mcnemar_vs_baseline": mcnemar_vs_baseline,
        "latency": {
            "slow_prefill_ms": latency.get("slow_prefill_ms"),
            "bridge_proj_ms": latency.get("bridge_proj_ms"),
            "fast_chunk_ms": latency.get("fast_chunk_ms"),
            "end_to_end_hz": latency.get("end_to_end_hz"),
        },
    }


def _fmt_rate(entry: Mapping[str, Any] | None, *, show_ci: bool = False) -> str:
    if not entry or entry.get("num_episodes", 0) == 0 or entry.get("success_rate") is None:
        return "—"
    pct = float(entry["success_rate"]) * 100.0
    if not show_ci:
        return f"{pct:.1f}% ({entry['num_success']}/{entry['num_episodes']})"
    lo = float(entry["ci95_low"]) * 100.0
    hi = float(entry["ci95_high"]) * 100.0
    return f"{pct:.1f}% [{lo:.1f}, {hi:.1f}]"


def _fmt_p(mc: Mapping[str, Any] | None) -> str:
    if not mc or mc.get("p_value") is None:
        return "—"
    return f"p={mc['p_value']:.4g} (+{mc['n01']}/-{mc['n10']})"


def build_generalization_report(outputs_root: Path) -> dict[str, Any]:
    """Load baseline and any completed Stage A/B/C runs and compute report payload."""
    loaded: dict[str, dict[str, Any]] = {}
    for spec in EXPERIMENTS:
        res_path = outputs_root / spec.key / "results" / "closed_loop_results.json"
        if res_path.is_file():
            loaded[spec.key] = json.loads(res_path.read_text(encoding="utf-8"))

    baseline_data = loaded.get("libero_goal_10tasks_10seeds")
    rows: list[dict[str, Any]] = []
    for spec in EXPERIMENTS:
        if spec.key not in loaded:
            rows.append(
                {
                    "key": spec.key,
                    "label": spec.label,
                    "stage": spec.stage,
                    "status": "NOT_RUN",
                    "num_latents": spec.num_latents,
                    "warmstart": spec.warmstart,
                    "payload_kb_bf16": round((spec.num_latents * 960 * 2) / 1024.0, 2),
                }
            )
        else:
            rows.append(_extract_metrics(spec, loaded[spec.key], baseline_data))

    return {
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "outputs_root": str(outputs_root),
        "baseline_key": "libero_goal_10tasks_10seeds",
        "experiments": rows,
    }


def format_report_markdown(report: Mapping[str, Any]) -> str:
    """Render human-readable generalization & compression comparison tables."""
    lines: list[str] = [
        "# LatentBridge Generalization & Compression Suite Report",
        "",
        f"Generated: `{report['generated_at_utc']}`",
        "",
        "## 1. Generalization Comparison (Baseline vs. Stage A & Stage B)",
        "",
        "| Experiment | Status | Seen [0..7] (95% CI) | Held-out [8,9] (95% CI) "
        "| Task 8 | Task 9 | Paraphrase [0..7] (95% CI) | Swapped | Learned Null | Static t0 |",
        "| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |",
    ]
    gen_keys = {"libero_goal_10tasks_10seeds", "libero_goal_gen_v1", "libero_multisuite_gen_v1"}
    by_key = {row["key"]: row for row in report["experiments"]}
    for key in ("libero_goal_10tasks_10seeds", "libero_goal_gen_v1", "libero_multisuite_gen_v1"):
        row = by_key[key]
        if row["status"] != "COMPLETED":
            lines.append(
                f"| `{row['key']}` | NOT_RUN | — | — | — | — | — | — | — | — |"
            )
            continue
        m = row["metrics"]
        lines.append(
            "| "
            + " | ".join(
                [
                    f"`{row['key']}`",
                    row["status"],
                    _fmt_rate(m["seen_correct"], show_ci=True),
                    _fmt_rate(m["held_out_correct"], show_ci=True),
                    _fmt_rate(m["task_8"]),
                    _fmt_rate(m["task_9"]),
                    _fmt_rate(m["paraphrase_seen"], show_ci=True),
                    _fmt_rate(m["swapped_seen"]),
                    _fmt_rate(m["learned_null_seen"]),
                    _fmt_rate(m["static_t0_seen"]),
                ]
            )
            + " |"
        )

    lines.extend(
        [
            "",
            "### Paired Exact McNemar Tests vs. Baseline (`libero_goal_10tasks_10seeds`)",
            "",
            "| Experiment | Status | Seen [0..7] p-val (+gain/-loss) "
            "| Held-out [8,9] p-val | Paraphrase [0..7] p-val |",
            "| --- | --- | --- | --- | --- |",
        ]
    )
    for row in report["experiments"]:
        if row["key"] == "libero_goal_10tasks_10seeds":
            continue
        if row["status"] != "COMPLETED":
            lines.append(f"| `{row['key']}` | NOT_RUN | — | — | — |")
            continue
        mc = row.get("mcnemar_vs_baseline") or {}
        lines.append(
            f"| `{row['key']}` | {row['status']} | {_fmt_p(mc.get('seen_correct'))} | "
            f"{_fmt_p(mc.get('held_out_correct'))} | {_fmt_p(mc.get('paraphrase_seen'))} |"
        )

    lines.extend(
        [
            "",
            "## 2. Bandwidth Compression & Warm-Start Ablation (10 Seeds)",
            "",
            "| Experiment | Status | K | Init | Payload (bf16 KB) | Seen [0..7] (95% CI) "
            "| Held-out [8,9] | Paraphrase [0..7] | Slow (ms) | Bridge (ms) | Fast (ms) | E2E Hz |",
            "| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |",
        ]
    )
    comp_keys = (
        "libero_goal_10tasks_10seeds",
        "libero_goal_10tasks_k32_scratch",
        "libero_goal_10tasks_k16_10seeds",
        "libero_goal_10tasks_k8_10seeds",
    )
    for key in comp_keys:
        row = by_key[key]
        if row["status"] != "COMPLETED":
            lines.append(
                f"| `{row['key']}` | NOT_RUN | {row['num_latents']} | {row['warmstart']} | "
                f"{row['payload_kb_bf16']} | — | — | — | — | — | — | — |"
            )
            continue
        m = row["metrics"]
        lat = row["latency"]
        lines.append(
            "| "
            + " | ".join(
                [
                    f"`{row['key']}`",
                    row["status"],
                    str(row["num_latents"]),
                    row["warmstart"],
                    str(row["payload_kb_bf16"]),
                    _fmt_rate(m["seen_correct"], show_ci=True),
                    _fmt_rate(m["held_out_correct"]),
                    _fmt_rate(m["paraphrase_seen"]),
                    str(lat.get("slow_prefill_ms") or "—"),
                    str(lat.get("bridge_proj_ms") or "—"),
                    str(lat.get("fast_chunk_ms") or "—"),
                    str(lat.get("end_to_end_hz") or "—"),
                ]
            )
            + " |"
        )

    del gen_keys
    return "\n".join(lines) + "\n"


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Generate generalization_suite_report.md/.json from completed outputs."
    )
    parser.add_argument("--outputs-root", default="outputs")
    parser.add_argument("--report-md", default="outputs/generalization_suite_report.md")
    parser.add_argument("--report-json", default="outputs/generalization_suite_report.json")
    args = parser.parse_args(argv)

    outputs_root = Path(args.outputs_root)
    report = build_generalization_report(outputs_root)
    md_text = format_report_markdown(report)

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
