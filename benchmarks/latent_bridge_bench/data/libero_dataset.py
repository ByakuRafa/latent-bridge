"""LIBERO-Goal dataset loading and deterministic episode-disjoint split management."""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Iterable, Mapping, Sequence

import numpy as np
import torch

DEFAULT_TARGET_TASK_IDS: tuple[int, ...] = (0, 5, 7)
DEFAULT_KEYFRAME_FRACS: tuple[float, ...] = (0.0, 0.2, 0.4, 0.6, 0.8)

VLM_LIBERO_SYSTEM_PROMPT = (
    "You are a System-2 Embodied Robotics Planner supervising a 7-DoF Franka robot arm on a "
    "tabletop kitchen scene. Analyze the current agentview camera frame and manipulation goal to "
    "encode the exact target object, spatial affordance, manipulation phase, and corrective "
    "motor intent."
)


def format_libero_slow_prompt(task_goal: str) -> str:
    """Format the exact Phase 2 v4 System-2 slow prompt for LIBERO-Goal."""
    return (
        f"Global Manipulation Task: {task_goal}\n"
        "Visual Stream: Current agentview RGB frame.\n"
        "Encode the exact target object, spatial relationship, and immediate motor intent."
    )


def resolve_paraphrase_goal(
    task_id: int,
    default_goal: str,
    paraphrase_map: Mapping[int | str, str] | None = None,
) -> str:
    """Resolve an unseen prompt paraphrase for `task_id`, falling back to `default_goal`."""
    if not paraphrase_map:
        return default_goal
    if task_id in paraphrase_map:
        return str(paraphrase_map[task_id])
    if str(task_id) in paraphrase_map:
        return str(paraphrase_map[str(task_id)])
    return default_goal


def format_libero_paraphrase_prompt(
    task_goal: str,
    paraphrase: str | None = None,
) -> str:
    """Format an unseen paraphrased System-2 slow prompt without retraining LatentBridge."""
    goal_text = paraphrase.strip() if paraphrase and paraphrase.strip() else task_goal
    return format_libero_slow_prompt(goal_text)


@dataclass(frozen=True)
class LiberoSplitConfig:
    """Configuration for deterministic episode-disjoint LIBERO-Goal splits."""

    dataset_id: str = "lerobot/libero"
    receiver_model_id: str = "lerobot/smolvla_libero"
    task_suite: str = "libero_goal"
    target_task_ids: tuple[int, ...] = DEFAULT_TARGET_TASK_IDS
    train_task_ids: tuple[int, ...] | None = None
    held_out_task_ids: tuple[int, ...] = ()
    train_eps_per_task: int = 18
    val_eps_per_task: int = 4
    eval_eps_per_task: int = 0
    keyframe_fracs: tuple[float, ...] = DEFAULT_KEYFRAME_FRACS
    chunk_size: int = 50
    action_dim: int = 7
    state_dim: int = 8

    @property
    def effective_train_task_ids(self) -> tuple[int, ...]:
        """Task IDs eligible for bridge training (defaults to all target_task_ids)."""
        return self.train_task_ids if self.train_task_ids is not None else self.target_task_ids

    def __post_init__(self) -> None:
        if len(self.target_task_ids) == 0:
            raise ValueError("target_task_ids cannot be empty.")
        train_set = set(self.effective_train_task_ids)
        held_out_set = set(self.held_out_task_ids)
        if not train_set:
            raise ValueError("train_task_ids cannot be empty.")
        if not train_set.isdisjoint(held_out_set):
            overlap = sorted(train_set & held_out_set)
            raise ValueError(
                f"train_task_ids and held_out_task_ids must be disjoint, overlap={overlap}"
            )
        if self.train_eps_per_task <= 0 or self.val_eps_per_task <= 0:
            raise ValueError("train_eps_per_task and val_eps_per_task must be positive.")
        if self.eval_eps_per_task < 0:
            raise ValueError("eval_eps_per_task cannot be negative.")
        if len(self.keyframe_fracs) == 0:
            raise ValueError("keyframe_fracs cannot be empty.")


@dataclass(frozen=True)
class EpisodeSplitResult:
    """Deterministic disjoint episode split assignment with SHA-256 fingerprint."""

    task_ids: tuple[int, ...]
    train_ep_ids: frozenset[int]
    val_ep_ids: frozenset[int]
    eval_ep_ids: frozenset[int]
    ep_to_task_id: dict[int, int] = field(repr=False)
    split_by_ep: dict[int, str] = field(repr=False)
    split_fingerprint: str = ""
    train_task_ids: tuple[int, ...] = ()
    held_out_task_ids: tuple[int, ...] = ()

    @property
    def selected_ep_ids(self) -> list[int]:
        """Sorted list of all selected episode IDs across train, val, and eval."""
        return sorted(self.train_ep_ids | self.val_ep_ids | self.eval_ep_ids)


def compute_split_fingerprint(
    *,
    task_ids: Sequence[int],
    train_ep_ids: Iterable[int],
    val_ep_ids: Iterable[int],
    eval_ep_ids: Iterable[int] = (),
    keyframe_fracs: Sequence[float] = DEFAULT_KEYFRAME_FRACS,
    train_task_ids: Sequence[int] | None = None,
    held_out_task_ids: Sequence[int] = (),
) -> str:
    """Compute a deterministic SHA-256 fingerprint for a dataset split configuration."""
    payload: dict[str, Any] = {
        "task_ids": [int(t) for t in sorted(task_ids)],
        "train_ep_ids": [int(e) for e in sorted(train_ep_ids)],
        "val_ep_ids": [int(e) for e in sorted(val_ep_ids)],
        "eval_ep_ids": [int(e) for e in sorted(eval_ep_ids)],
        "keyframe_fracs": [round(float(f), 6) for f in keyframe_fracs],
    }
    if held_out_task_ids:
        payload["train_task_ids"] = [int(t) for t in sorted(train_task_ids or task_ids)]
        payload["held_out_task_ids"] = [int(t) for t in sorted(held_out_task_ids)]
    encoded = json.dumps(payload, sort_keys=True, separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()[:16]


def build_disjoint_episode_splits(
    episodes_by_task: Mapping[int, Sequence[int]],
    config: LiberoSplitConfig,
) -> EpisodeSplitResult:
    """Assign deterministic, strictly disjoint train/val/eval episode IDs per task."""
    train_eps: set[int] = set()
    val_eps: set[int] = set()
    eval_eps: set[int] = set()
    ep_to_task: dict[int, int] = {}
    split_by_ep: dict[int, str] = {}

    held_out_set = set(config.held_out_task_ids)
    train_task_set = set(config.effective_train_task_ids)
    needed_train_task = (
        config.train_eps_per_task + config.val_eps_per_task + config.eval_eps_per_task
    )
    needed_held_out = max(1, config.eval_eps_per_task or config.val_eps_per_task)

    for tid in sorted(config.target_task_ids):
        if tid not in episodes_by_task:
            raise KeyError(f"Task ID {tid} not found in episodes_by_task.")
        ep_list = sorted({int(e) for e in episodes_by_task[tid]})

        if tid in held_out_set:
            if len(ep_list) < needed_held_out:
                raise ValueError(
                    f"Held-out task {tid} has only {len(ep_list)} episodes; "
                    f"need at least {needed_held_out}."
                )
            for ep in ep_list[:needed_held_out]:
                eval_eps.add(ep)
                ep_to_task[ep] = tid
                split_by_ep[ep] = "eval"
            continue

        if tid not in train_task_set:
            continue

        if len(ep_list) < needed_train_task:
            raise ValueError(
                f"Task {tid} has only {len(ep_list)} episodes; need at least {needed_train_task}."
            )
        tr = ep_list[: config.train_eps_per_task]
        val_end = config.train_eps_per_task + config.val_eps_per_task
        va = ep_list[config.train_eps_per_task : val_end]
        ev = ep_list[val_end:needed_train_task]

        for ep in tr:
            train_eps.add(ep)
            ep_to_task[ep] = tid
            split_by_ep[ep] = "train"
        for ep in va:
            val_eps.add(ep)
            ep_to_task[ep] = tid
            split_by_ep[ep] = "val"
        for ep in ev:
            eval_eps.add(ep)
            ep_to_task[ep] = tid
            split_by_ep[ep] = "eval"

    if not train_eps.isdisjoint(val_eps):
        raise AssertionError("Episode leakage detected between train and val splits!")
    if not train_eps.isdisjoint(eval_eps):
        raise AssertionError("Episode leakage detected between train and eval splits!")
    if not val_eps.isdisjoint(eval_eps):
        raise AssertionError("Episode leakage detected between val and eval splits!")

    fp = compute_split_fingerprint(
        task_ids=config.target_task_ids,
        train_ep_ids=train_eps,
        val_ep_ids=val_eps,
        eval_ep_ids=eval_eps,
        keyframe_fracs=config.keyframe_fracs,
        train_task_ids=config.effective_train_task_ids,
        held_out_task_ids=config.held_out_task_ids,
    )
    return EpisodeSplitResult(
        task_ids=tuple(config.target_task_ids),
        train_ep_ids=frozenset(train_eps),
        val_ep_ids=frozenset(val_eps),
        eval_ep_ids=frozenset(eval_eps),
        ep_to_task_id=ep_to_task,
        split_by_ep=split_by_ep,
        split_fingerprint=fp,
        train_task_ids=tuple(sorted(train_task_set)),
        held_out_task_ids=tuple(sorted(held_out_set)),
    )


def _load_libero_norm_stats(
    receiver_model_id: str,
    *,
    state_dim: int,
    action_dim: int,
    local_files_only: bool,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    from huggingface_hub import hf_hub_download
    from safetensors.torch import load_file as load_safetensors

    norm_path = hf_hub_download(
        receiver_model_id,
        "policy_preprocessor_step_5_normalizer_processor.safetensors",
        local_files_only=local_files_only,
    )
    norm_sd = load_safetensors(norm_path)
    return (
        norm_sd["observation.state.mean"].float().cpu()[:state_dim],
        norm_sd["observation.state.std"].float().cpu()[:state_dim],
        norm_sd["action.mean"].float().cpu()[:action_dim],
        norm_sd["action.std"].float().cpu()[:action_dim],
    )


def _decode_video_frames_for_specs(
    specs: list[dict[str, Any]],
    *,
    dataset_id: str,
    ep_meta_map: Mapping[int, Mapping[str, Any]],
    ds_fps: float,
    local_files_only: bool,
) -> None:
    import av
    from huggingface_hub import hf_hub_download

    for ck, cam_out in (
        ("observation.images.image", "agentview"),
        ("observation.images.image2", "wrist"),
    ):
        grouped: dict[tuple[int, int], list[tuple[float, dict[str, Any]]]] = {}
        for sp in specs:
            sp.pop("parquet_row", None)
            em = ep_meta_map[sp["episode_id"]]
            c_idx = int(em[f"videos/{ck}/chunk_index"])
            f_idx = int(em[f"videos/{ck}/file_index"])
            from_ts = float(em[f"videos/{ck}/from_timestamp"])
            target_sec = from_ts + float(sp["frame_idx"]) / ds_fps
            grouped.setdefault((c_idx, f_idx), []).append((target_sec, sp))

        for (c_idx, f_idx), reqs in grouped.items():
            rel_vid = f"videos/{ck}/chunk-{c_idx:03d}/file-{f_idx:03d}.mp4"
            local_mp4 = hf_hub_download(
                repo_id=dataset_id,
                repo_type="dataset",
                filename=rel_vid,
                local_files_only=local_files_only,
            )
            reqs.sort(key=lambda x: x[0])
            with av.open(local_mp4) as container:
                stream = container.streams.video[0]
                tb = float(stream.time_base)
                for target_sec, sp in reqs:
                    seek_pts = max(0, int((target_sec - 1.5) / tb))
                    container.seek(seek_pts, stream=stream, any_frame=False, backward=True)
                    best_img = None
                    best_err = float("inf")
                    for frame in container.decode(stream):
                        pts_sec = float(frame.pts * tb) if frame.pts is not None else 0.0
                        err = abs(pts_sec - target_sec)
                        if err < best_err:
                            best_err = err
                            best_img = frame.to_image().convert("RGB")
                        if pts_sec >= target_sec - (0.25 / ds_fps):
                            break
                    if best_img is None:
                        raise RuntimeError(f"Failed to decode {rel_vid} at {target_sec:.3f}s")
                    sp[cam_out] = np.asarray(best_img, dtype=np.uint8)


def load_libero_goal_samples(
    config: LiberoSplitConfig,
    *,
    local_files_only: bool = False,
    decode_images: bool = True,
) -> tuple[list[dict[str, Any]], EpisodeSplitResult, dict[str, torch.Tensor]]:
    """Load LIBERO-Goal keyframe samples and deterministic episode-disjoint splits.

    Heavy imports (`huggingface_hub`, `pyarrow`, `pandas`, `libero`, `av`) are strictly lazy.
    """
    import pandas as pd
    import pyarrow.parquet as pq
    from huggingface_hub import snapshot_download
    from libero.libero import benchmark as libero_benchmark

    state_mean, state_std, action_mean, action_std = _load_libero_norm_stats(
        config.receiver_model_id,
        state_dim=config.state_dim,
        action_dim=config.action_dim,
        local_files_only=local_files_only,
    )

    ds_snap_dir = Path(
        snapshot_download(
            config.dataset_id,
            repo_type="dataset",
            allow_patterns=[
                "meta/info.json",
                "meta/tasks.parquet",
                "meta/episodes/**/*.parquet",
                "data/**/*.parquet",
            ],
            local_files_only=local_files_only,
        )
    )
    ds_info = json.loads((ds_snap_dir / "meta" / "info.json").read_text(encoding="utf-8"))
    ds_fps = float(ds_info.get("fps", 10.0))
    tasks_df = pq.read_table(ds_snap_dir / "meta" / "tasks.parquet").to_pandas().reset_index()

    task_text_col = None
    for col_c in tasks_df.columns:
        vals = tasks_df[col_c].astype(str).tolist()
        if any(" " in v and len(v) > 8 for v in vals[:10]):
            task_text_col = col_c
            break
    if task_text_col is None:
        raise RuntimeError(f"Could not locate task string column in {tasks_df.columns.tolist()}")
    tasks_df["_task_str"] = tasks_df[task_text_col].astype(str).str.strip()

    goal_suite = libero_benchmark.get_benchmark_dict()[config.task_suite]()
    target_task_text: dict[int, str] = {
        tid: goal_suite.get_task(tid).language for tid in config.target_task_ids
    }
    dataset_tidx_to_libero_tid: dict[int, int] = {}
    for tid, t_lang in target_task_text.items():
        matched = tasks_df[tasks_df["_task_str"] == t_lang]
        if len(matched) != 1:
            raise ValueError(f"Expected 1 match for Task {tid} ({t_lang!r}), got {len(matched)}")
        dataset_tidx_to_libero_tid[int(matched["task_index"].iloc[0])] = tid

    target_tidx_set = set(dataset_tidx_to_libero_tid.keys())
    data_tables: list[pd.DataFrame] = []
    for pf in sorted((ds_snap_dir / "data").rglob("*.parquet")):
        df_p = pq.read_table(pf).to_pandas()
        df_sub = df_p[df_p["task_index"].isin(target_tidx_set)]
        if len(df_sub) > 0:
            data_tables.append(df_sub)
    data_target_df = pd.concat(data_tables, ignore_index=True)

    episodes_by_task: dict[int, list[int]] = {}
    for ds_tidx, tid in dataset_tidx_to_libero_tid.items():
        ep_list = sorted(
            data_target_df.loc[data_target_df["task_index"] == ds_tidx, "episode_index"]
            .unique()
            .astype(int)
            .tolist()
        )
        episodes_by_task[tid] = ep_list

    split_result = build_disjoint_episode_splits(episodes_by_task, config)

    selected_specs: list[dict[str, Any]] = []
    for ep_id in split_result.selected_ep_ids:
        ep_df = (
            data_target_df[data_target_df["episode_index"] == ep_id]
            .sort_values("frame_index")
            .reset_index(drop=True)
        )
        ep_len = len(ep_df)
        tid = split_result.ep_to_task_id[ep_id]
        t_text = target_task_text[tid]
        split = split_result.split_by_ep[ep_id]

        pick_positions = [int(round(fr * (ep_len - 1))) for fr in config.keyframe_fracs]
        if len(set(pick_positions)) != len(config.keyframe_fracs):
            raise ValueError(f"Duplicate keyframes in ep {ep_id}: {pick_positions}")

        all_actions = np.stack(
            [np.asarray(x, dtype=np.float32) for x in ep_df["action"].tolist()], axis=0
        )
        all_states = np.stack(
            [np.asarray(x, dtype=np.float32) for x in ep_df["observation.state"].tolist()],
            axis=0,
        )

        for pos in pick_positions:
            raw_st = torch.from_numpy(all_states[pos][: config.state_dim]).float()
            norm_st = (raw_st - state_mean) / (state_std + 1e-8)

            chunk_arr = np.zeros((config.chunk_size, config.action_dim), dtype=np.float32)
            pad_arr = np.zeros((config.chunk_size,), dtype=bool)
            for h in range(config.chunk_size):
                src_i = pos + h
                if src_i < ep_len:
                    chunk_arr[h] = all_actions[src_i][: config.action_dim]
                    pad_arr[h] = False
                else:
                    chunk_arr[h] = all_actions[ep_len - 1][: config.action_dim]
                    pad_arr[h] = True
            raw_act_chunk = torch.from_numpy(chunk_arr).float()
            norm_act_chunk = (raw_act_chunk - action_mean.view(1, -1)) / (
                action_std.view(1, -1) + 1e-8
            )

            selected_specs.append(
                {
                    "uid": f"{config.task_suite}_t{tid}_ep{ep_id:04d}_f{pos:04d}",
                    "split": split,
                    "task_id": tid,
                    "task_text": t_text,
                    "episode_id": ep_id,
                    "frame_idx": int(ep_df.loc[pos, "frame_index"]),
                    "ep_pos": pos,
                    "ep_len": ep_len,
                    "global_index": int(ep_df.loc[pos, "index"])
                    if "index" in ep_df.columns
                    else -1,
                    "raw_state": raw_st,
                    "state_norm": norm_st,
                    "action_chunk": raw_act_chunk,
                    "action_chunk_norm": norm_act_chunk,
                    "action_is_pad": torch.from_numpy(pad_arr),
                    "parquet_row": ep_df.loc[pos].to_dict(),
                }
            )

    if decode_images:
        ep_meta_tables = [
            pq.read_table(pf).to_pandas()
            for pf in sorted((ds_snap_dir / "meta" / "episodes").rglob("*.parquet"))
        ]
        ep_meta_df = pd.concat(ep_meta_tables, ignore_index=True)
        ep_meta_map: dict[int, dict[str, Any]] = {
            int(row["episode_index"]): row.to_dict() for _, row in ep_meta_df.iterrows()
        }
        _decode_video_frames_for_specs(
            selected_specs,
            dataset_id=config.dataset_id,
            ep_meta_map=ep_meta_map,
            ds_fps=ds_fps,
            local_files_only=local_files_only,
        )

    norm_stats = {
        "state_mean": state_mean,
        "state_std": state_std,
        "action_mean": action_mean,
        "action_std": action_std,
    }
    return selected_specs, split_result, norm_stats
