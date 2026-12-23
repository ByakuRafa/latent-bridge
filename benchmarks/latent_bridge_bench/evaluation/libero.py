"""LIBERO-Goal closed-loop metrics, fixed robosuite scene probe, and lazy media export."""

from __future__ import annotations

import math
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np


def extract_env_success(info: Mapping[str, Any]) -> bool:
    """Extract episode success boolean from Gymnasium/LeRobot VecEnv info dict."""
    if "final_info" in info:
        fi = info["final_info"]
        if isinstance(fi, dict):
            val = fi.get("is_success", [False])
            return bool(val[0] if hasattr(val, "__len__") else val)
        if isinstance(fi, (list, tuple)) and len(fi) > 0 and isinstance(fi[0], dict):
            return bool(fi[0].get("is_success", False))
    if "is_success" in info:
        val = info["is_success"]
        return bool(val[0] if hasattr(val, "__len__") else val)
    return False


def get_inner_robosuite_env(vec_env: Any) -> Any | None:
    """Unwrap LeRobot/Gymnasium VecEnv layers to locate the underlying robosuite env."""
    if vec_env is None:
        return None
    try:
        if hasattr(vec_env, "envs") and vec_env.envs:
            base = vec_env.envs[0]
        elif hasattr(vec_env, "_envs") and vec_env._envs:
            base = vec_env._envs[0]
        else:
            base = vec_env
        visited: set[int] = set()
        cursor: Any = base
        while cursor is not None and id(cursor) not in visited:
            visited.add(id(cursor))
            if hasattr(cursor, "sim"):
                return cursor
            next_cursor = None
            for attr in ("_env", "env", "unwrapped"):
                cand = getattr(cursor, attr, None)
                if cand is not None and id(cand) not in visited:
                    next_cursor = cand
                    break
            cursor = next_cursor
    except Exception:
        return None
    return None


def read_scene_probes(inner_env: Any, eef_pos: np.ndarray | Sequence[float]) -> dict[str, Any]:
    """Read tabletop object distances and joint positions without emitting sentinel 9.9.

    When `inner_env` or `sim` is unavailable, `probe_status` is `"unavailable"` and all
    distance fields are `None`.
    """
    eef_arr = np.asarray(eef_pos, dtype=np.float32)
    probe: dict[str, Any] = {
        "probe_status": "unavailable",
        "eef_pos": eef_arr.tolist(),
        "dist_cabinet": None,
        "dist_plate": None,
        "dist_stove": None,
        "dist_bowl": None,
        "plate_pos": None,
        "bowl_pos": None,
        "task_joints": {},
    }
    if inner_env is None or not hasattr(inner_env, "sim"):
        return probe

    try:
        sim = inner_env.sim
        model = sim.model
        data = sim.data

        def _body_pos(substr: str) -> np.ndarray | None:
            for b_i, b_n in enumerate(model.body_names):
                if substr in str(b_n).lower():
                    return np.asarray(data.body_xpos[b_i], dtype=np.float32).copy()
            return None

        cab_p = _body_pos("wooden_cabinet")
        plt_p = _body_pos("plate_1")
        if plt_p is None:
            plt_p = _body_pos("plate")
        stv_p = _body_pos("flat_stove")
        bowl_p = _body_pos("akita_black_bowl")
        if bowl_p is None:
            bowl_p = _body_pos("bowl")
        any_valid = False
        if cab_p is not None:
            probe["dist_cabinet"] = float(np.linalg.norm(eef_arr - cab_p))
            any_valid = True
        if plt_p is not None:
            probe["plate_pos"] = plt_p.tolist()
            probe["dist_plate"] = float(np.linalg.norm(eef_arr - plt_p))
            any_valid = True
        if stv_p is not None:
            probe["dist_stove"] = float(np.linalg.norm(eef_arr - stv_p))
            any_valid = True
        if bowl_p is not None:
            probe["bowl_pos"] = bowl_p.tolist()
            probe["dist_bowl"] = float(np.linalg.norm(eef_arr - bowl_p))
            any_valid = True

        j_vals: dict[str, float] = {}
        for j_i, j_n in enumerate(model.joint_names):
            jl = str(j_n).lower()
            if any(k in jl for k in ("cabinet", "drawer", "stove", "button", "knob")):
                q_adr = int(model.jnt_qposadr[j_i])
                j_vals[str(j_n)] = float(data.qpos[q_adr])
        probe["task_joints"] = j_vals
        if not any_valid and eef_arr.size >= 3 and bool(np.all(np.isfinite(eef_arr))):
            any_valid = len(getattr(model, "body_names", ())) > 0
        probe["probe_status"] = "ok" if any_valid else "unavailable"
    except Exception:
        probe["probe_status"] = "unavailable"
    return probe


def check_swapped_bddl_goal(
    inner_env: Any,
    swapped_task_id: int,
    *,
    task_suite: str = "libero_goal",
) -> bool | None:
    """Best-effort BDDL predicate check on shared scene for swapped task goal satisfaction."""
    if task_suite != "libero_goal":
        return None
    if inner_env is None or not hasattr(inner_env, "object_states_dict"):
        return None
    try:
        osd = inner_env.object_states_dict
        if swapped_task_id == 0:
            return bool(osd["wooden_cabinet_1_middle_region"].check_open())
        if swapped_task_id == 7:
            return bool(osd["flat_stove_1"].check_turnon())
        if swapped_task_id == 5:
            return None
    except Exception:
        return None
    return None


def _min_valid_distance(probes_seq: Sequence[Mapping[str, Any]], key: str) -> float | None:
    vals = [float(p[key]) for p in probes_seq if p.get(key) is not None]
    if not vals:
        return None
    return round(min(vals), 4)


def compute_causal_switch_summary(
    init_probe: Mapping[str, Any],
    probes_seq: Sequence[Mapping[str, Any]],
    swapped_task_id: int,
    swapped_bddl_ok: bool | None,
    *,
    task_suite: str = "libero_goal",
) -> dict[str, Any]:
    """Summarize physical movement toward swapped target without legacy 9.9 sentinels."""
    if not probes_seq:
        return {
            "swapped_task_id": swapped_task_id,
            "swapped_bddl_goal_satisfied": swapped_bddl_ok,
            "interacted_with_swapped_target": None,
            "probe_status": "unavailable",
            "probe_coverage": 0.0,
            "min_dist_cabinet_m": None,
            "min_dist_plate_m": None,
            "min_dist_stove_m": None,
            "min_dist_bowl_m": None,
            "plate_displacement_m": None,
            "bowl_displacement_m": None,
            "eef_path_length_m": None,
            "eef_displacement_m": None,
            "max_drawer_joint_delta": None,
            "max_stove_joint_delta": None,
        }

    valid_steps = sum(1 for p in probes_seq if p.get("probe_status") == "ok")
    probe_coverage = round(float(valid_steps) / float(len(probes_seq)), 4)

    min_dist_cab = _min_valid_distance(probes_seq, "dist_cabinet")
    min_dist_plt = _min_valid_distance(probes_seq, "dist_plate")
    min_dist_stv = _min_valid_distance(probes_seq, "dist_stove")
    min_dist_bowl = _min_valid_distance(probes_seq, "dist_bowl")

    plate_disp: float | None = None
    if init_probe.get("plate_pos") is not None and probes_seq[-1].get("plate_pos") is not None:
        plate_disp = round(
            float(
                np.linalg.norm(
                    np.asarray(probes_seq[-1]["plate_pos"], dtype=np.float32)
                    - np.asarray(init_probe["plate_pos"], dtype=np.float32)
                )
            ),
            4,
        )

    bowl_disp: float | None = None
    if init_probe.get("bowl_pos") is not None and probes_seq[-1].get("bowl_pos") is not None:
        bowl_disp = round(
            float(
                np.linalg.norm(
                    np.asarray(probes_seq[-1]["bowl_pos"], dtype=np.float32)
                    - np.asarray(init_probe["bowl_pos"], dtype=np.float32)
                )
            ),
            4,
        )

    eef_path_len: float | None = None
    eef_disp: float | None = None
    try:
        eef_pts = [
            np.asarray(p["eef_pos"], dtype=np.float32)
            for p in [init_probe, *probes_seq]
            if p.get("eef_pos") is not None
        ]
        if len(eef_pts) >= 2:
            diffs = [
                float(np.linalg.norm(eef_pts[i] - eef_pts[i - 1]))
                for i in range(1, len(eef_pts))
            ]
            eef_path_len = round(sum(diffs), 4)
            eef_disp = round(float(np.linalg.norm(eef_pts[-1] - eef_pts[0])), 4)
    except Exception:
        eef_path_len = None
        eef_disp = None

    init_j = init_probe.get("task_joints") or {}
    max_drawer_delta = 0.0
    max_stove_delta = 0.0
    has_joint_readings = False
    for p in probes_seq:
        pj = p.get("task_joints") or {}
        if pj:
            has_joint_readings = True
        for jn, jv in pj.items():
            d = abs(float(jv) - float(init_j.get(jn, jv)))
            jl = str(jn).lower()
            if "cabinet" in jl or "drawer" in jl:
                max_drawer_delta = max(max_drawer_delta, d)
            if "stove" in jl or "button" in jl or "knob" in jl:
                max_stove_delta = max(max_stove_delta, d)

    interacted: bool | None = None
    if probe_coverage > 0.0 and task_suite == "libero_goal":
        if swapped_task_id == 0:
            interacted = bool(
                (max_drawer_delta > 0.03) or (min_dist_cab is not None and min_dist_cab < 0.25)
            )
        elif swapped_task_id == 5:
            interacted = bool(
                (plate_disp is not None and plate_disp > 0.04)
                or (min_dist_plt is not None and min_dist_plt < 0.16)
            )
        elif swapped_task_id == 7:
            interacted = bool(
                (max_stove_delta > 0.05) or (min_dist_stv is not None and min_dist_stv < 0.22)
            )

    return {
        "swapped_task_id": swapped_task_id,
        "swapped_bddl_goal_satisfied": swapped_bddl_ok,
        "interacted_with_swapped_target": interacted,
        "probe_status": "ok" if probe_coverage > 0.0 else "unavailable",
        "probe_coverage": probe_coverage,
        "min_dist_cabinet_m": min_dist_cab,
        "min_dist_plate_m": min_dist_plt,
        "min_dist_stove_m": min_dist_stv,
        "min_dist_bowl_m": min_dist_bowl,
        "plate_displacement_m": plate_disp,
        "bowl_displacement_m": bowl_disp,
        "eef_path_length_m": eef_path_len,
        "eef_displacement_m": eef_disp,
        "max_drawer_joint_delta": round(max_drawer_delta, 4) if has_joint_readings else None,
        "max_stove_joint_delta": round(max_stove_delta, 4) if has_joint_readings else None,
    }


def wilson_confidence_interval(
    successes: int,
    total: int,
    *,
    z: float = 1.959963984540054,
) -> tuple[float, float]:
    """Compute the 95% Wilson score confidence interval for a binomial proportion."""
    if total <= 0:
        return (0.0, 0.0)
    k = max(0, min(int(successes), int(total)))
    n = float(total)
    p = k / n
    z2 = z * z
    denom = 1.0 + z2 / n
    center = (p + z2 / (2.0 * n)) / denom
    half_width = (z * math.sqrt((p * (1.0 - p) + z2 / (4.0 * n)) / n)) / denom
    low = max(0.0, round(center - half_width, 4))
    high = min(1.0, round(center + half_width, 4))
    return (low, high)


def summarize_libero_rollouts(episodes: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    """Aggregate closed-loop LIBERO rollout metrics by condition, task, split group, and seed."""
    by_condition: dict[str, dict[str, Any]] = {}
    by_seed: dict[str, dict[str, Any]] = {}
    probe_coverages: list[float] = []

    grouped_cond: dict[str, list[Mapping[str, Any]]] = {}
    grouped_seed: dict[str, list[Mapping[str, Any]]] = {}
    for ep in episodes:
        cond = str(ep.get("condition", "unknown"))
        grouped_cond.setdefault(cond, []).append(ep)
        seed_key = str(ep.get("seed", "unknown"))
        grouped_seed.setdefault(seed_key, []).append(ep)
        cp = ep.get("causal_probe") or {}
        if cp.get("probe_coverage") is not None:
            probe_coverages.append(float(cp["probe_coverage"]))

    for cond, rows in grouped_cond.items():
        succ = sum(1 for r in rows if bool(r.get("success", False)))
        ci_low, ci_high = wilson_confidence_interval(succ, len(rows))
        covs = [
            float((r.get("causal_probe") or {})["probe_coverage"])
            for r in rows
            if (r.get("causal_probe") or {}).get("probe_coverage") is not None
        ]
        swapped_interacted = [
            bool((r.get("causal_probe") or {})["interacted_with_swapped_target"])
            for r in rows
            if (r.get("causal_probe") or {}).get("interacted_with_swapped_target") is not None
        ]
        by_task: dict[str, dict[str, Any]] = {}
        by_split_group: dict[str, dict[str, Any]] = {}
        for r in rows:
            tk = str(r.get("task_id", "unknown"))
            bucket = by_task.setdefault(tk, {"num_episodes": 0, "num_success": 0})
            bucket["num_episodes"] += 1
            if bool(r.get("success", False)):
                bucket["num_success"] += 1

            sg = r.get("split_group")
            if sg is not None:
                sg_key = str(sg)
                sg_bucket = by_split_group.setdefault(
                    sg_key, {"num_episodes": 0, "num_success": 0}
                )
                sg_bucket["num_episodes"] += 1
                if bool(r.get("success", False)):
                    sg_bucket["num_success"] += 1

        for tb in by_task.values():
            tb_n = int(tb["num_episodes"])
            tb_s = int(tb["num_success"])
            tb_lo, tb_hi = wilson_confidence_interval(tb_s, tb_n)
            tb["success_rate"] = round(tb_s / max(1, tb_n), 4)
            tb["success_ci95_low"] = tb_lo
            tb["success_ci95_high"] = tb_hi

        for sb in by_split_group.values():
            sb_n = int(sb["num_episodes"])
            sb_s = int(sb["num_success"])
            sb_lo, sb_hi = wilson_confidence_interval(sb_s, sb_n)
            sb["success_rate"] = round(sb_s / max(1, sb_n), 4)
            sb["success_ci95_low"] = sb_lo
            sb["success_ci95_high"] = sb_hi

        cond_entry: dict[str, Any] = {
            "num_episodes": len(rows),
            "num_success": succ,
            "success_rate": round(succ / max(1, len(rows)), 4),
            "success_ci95_low": ci_low,
            "success_ci95_high": ci_high,
            "mean_probe_coverage": round(sum(covs) / len(covs), 4) if covs else None,
            "swapped_target_interaction_rate": (
                round(sum(1 for x in swapped_interacted if x) / len(swapped_interacted), 4)
                if swapped_interacted
                else None
            ),
            "by_task": by_task,
        }
        if by_split_group:
            cond_entry["by_split_group"] = by_split_group
        by_condition[cond] = cond_entry

    for sk, rows in grouped_seed.items():
        succ = sum(1 for r in rows if bool(r.get("success", False)))
        s_lo, s_hi = wilson_confidence_interval(succ, len(rows))
        by_seed[sk] = {
            "num_episodes": len(rows),
            "num_success": succ,
            "success_rate": round(succ / max(1, len(rows)), 4),
            "success_ci95_low": s_lo,
            "success_ci95_high": s_hi,
        }

    return {
        "total_episodes": len(episodes),
        "overall_probe_coverage": (
            round(sum(probe_coverages) / len(probe_coverages), 4) if probe_coverages else 0.0
        ),
        "by_condition": by_condition,
        "by_seed": by_seed,
    }


def save_rollout_mp4(
    frames: Sequence[np.ndarray],
    output_path: Path | str,
    *,
    fps: int = 20,
) -> Path:
    """Write RGB frames to an MP4 file using lazy imageio import."""
    import imageio.v2 as imageio

    target = Path(output_path)
    target.parent.mkdir(parents=True, exist_ok=True)
    imageio.mimsave(str(target), list(frames), fps=fps)
    return target


def save_summary_figure(
    results: Mapping[str, Any],
    output_path: Path | str,
) -> Path:
    """Render a 300-DPI bar chart of per-condition success rates using lazy matplotlib."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    by_cond = results.get("by_condition", {})
    names = list(by_cond.keys())
    rates = [float(by_cond[n].get("success_rate", 0.0)) * 100.0 for n in names]

    fig, ax = plt.subplots(figsize=(7, 4), dpi=300)
    ax.bar(names, rates)
    ax.set_ylabel("Success Rate (%)")
    ax.set_ylim(0.0, 105.0)
    ax.set_title("LIBERO-Goal Closed-Loop Causal Suite")
    plt.xticks(rotation=15, ha="right")
    fig.tight_layout()

    target = Path(output_path)
    target.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(target, dpi=300)
    plt.close(fig)
    return target
