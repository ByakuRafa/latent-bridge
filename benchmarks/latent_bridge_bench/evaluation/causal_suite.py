"""Reusable protocol-configured causal condition runner and serializers."""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Callable, Sequence


@dataclass(frozen=True)
class CausalConditionSpec:
    """Protocol-defined causal evaluation condition."""

    name: str
    use_bridge: bool = False
    prompt_mode: str = "oracle"  # "oracle", "ambiguous", "swapped_task", "text_cot"
    alpha_mode: str = "zero"  # "zero", "calibrated"
    description: str = ""
    slow_refresh_steps: int | None = None
    extra: dict[str, Any] = field(default_factory=dict)

    @classmethod
    def from_dict(cls, raw: dict[str, Any]) -> CausalConditionSpec:
        raw_refresh = raw.get("slow_refresh_steps")
        return cls(
            name=str(raw["name"]),
            use_bridge=bool(raw.get("use_bridge", False)),
            prompt_mode=str(raw.get("prompt_mode", "oracle")),
            alpha_mode=str(raw.get("alpha_mode", "zero")),
            description=str(raw.get("description", "")),
            slow_refresh_steps=int(raw_refresh) if raw_refresh is not None else None,
            extra=dict(raw.get("extra", {})),
        )


def save_causal_results_json(results: dict[str, Any], path: Path | str) -> Path:
    """Atomically write causal evaluation results to JSON."""
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    tmp = target.with_suffix(target.suffix + ".tmp")
    tmp.write_text(json.dumps(results, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    tmp.replace(target)
    return target


def format_causal_results_markdown(results: dict[str, Any]) -> str:
    """Render causal evaluation summary table (with 95% Wilson CI) as Markdown."""
    lines = [
        "# Causal Evaluation Summary",
        "",
        "| Condition | Episodes | Success Rate | 95% Wilson CI | Probe Coverage |",
        "| :--- | ---: | ---: | ---: | ---: |",
    ]
    by_cond = results.get("by_condition", {})
    for cond_name, stats in by_cond.items():
        n_eps = int(stats.get("num_episodes", 0))
        sr = float(stats.get("success_rate", 0.0))
        lo = stats.get("success_ci95_low")
        hi = stats.get("success_ci95_high")
        ci_str = f"[{float(lo):.1%}, {float(hi):.1%}]" if lo is not None and hi is not None else "-"
        cov = stats.get("mean_probe_coverage")
        cov_str = f"{float(cov):.1%}" if cov is not None else "unavailable"
        lines.append(f"| `{cond_name}` | {n_eps} | {sr:.1%} | {ci_str} | {cov_str} |")
    lines.append("")

    has_tasks = any(bool(stats.get("by_task")) for stats in by_cond.values())
    if has_tasks:
        lines.extend(
            [
                "## Per-Task Breakdown",
                "",
                "| Condition | Task | Episodes | Success Rate | 95% Wilson CI |",
                "| :--- | :--- | ---: | ---: | ---: |",
            ]
        )
        for cond_name, stats in by_cond.items():
            by_task = stats.get("by_task", {})
            for task_key, t_stats in sorted(by_task.items()):
                tn = int(t_stats.get("num_episodes", 0))
                tsr = float(t_stats.get("success_rate", 0.0))
                tlo = t_stats.get("success_ci95_low")
                thi = t_stats.get("success_ci95_high")
                tci = (
                    f"[{float(tlo):.1%}, {float(thi):.1%}]"
                    if tlo is not None and thi is not None
                    else "-"
                )
                lines.append(f"| `{cond_name}` | `{task_key}` | {tn} | {tsr:.1%} | {tci} |")
        lines.append("")
    return "\n".join(lines)


def save_causal_results_markdown(results: dict[str, Any], path: Path | str) -> Path:
    """Atomically write causal evaluation Markdown summary."""
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    tmp = target.with_suffix(target.suffix + ".tmp")
    tmp.write_text(format_causal_results_markdown(results), encoding="utf-8")
    tmp.replace(target)
    return target


class CausalSuiteRunner:
    """Executes protocol-configured causal conditions and aggregates structured results."""

    def __init__(self, conditions: Sequence[CausalConditionSpec]) -> None:
        if len(conditions) == 0:
            raise ValueError("CausalSuiteRunner requires at least one condition.")
        self.conditions = list(conditions)

    def run(
        self,
        execute_condition_fn: Callable[[CausalConditionSpec], list[dict[str, Any]]],
        *,
        summarize_fn: Callable[[list[dict[str, Any]]], dict[str, Any]] | None = None,
        metadata: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        """Run all configured conditions in order and return aggregated report."""
        all_episodes: list[dict[str, Any]] = []
        for spec in self.conditions:
            ep_rows = execute_condition_fn(spec)
            all_episodes.extend(ep_rows)

        summary = summarize_fn(all_episodes) if summarize_fn is not None else {}
        return {
            "conditions": [asdict(c) for c in self.conditions],
            "metadata": dict(metadata or {}),
            "episodes": all_episodes,
            **summary,
        }
