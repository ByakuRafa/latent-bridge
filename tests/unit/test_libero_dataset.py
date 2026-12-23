"""Offline CPU unit tests for LIBERO-Goal deterministic disjoint episode splits."""

from __future__ import annotations

import pytest

from latent_bridge_bench.data.libero_dataset import (
    LiberoSplitConfig,
    build_disjoint_episode_splits,
    format_libero_slow_prompt,
)


def test_disjoint_episode_splits_v4_tasks_0_5_7() -> None:
    episodes_by_task = {
        0: list(range(0, 25)),
        5: list(range(100, 125)),
        7: list(range(200, 225)),
    }
    cfg = LiberoSplitConfig(
        target_task_ids=(0, 5, 7),
        train_eps_per_task=18,
        val_eps_per_task=4,
        eval_eps_per_task=3,
    )
    split1 = build_disjoint_episode_splits(episodes_by_task, cfg)
    split2 = build_disjoint_episode_splits(episodes_by_task, cfg)

    assert split1.task_ids == (0, 5, 7)
    assert len(split1.train_ep_ids) == 54
    assert len(split1.val_ep_ids) == 12
    assert len(split1.eval_ep_ids) == 9
    assert split1.train_ep_ids.isdisjoint(split1.val_ep_ids)
    assert split1.train_ep_ids.isdisjoint(split1.eval_ep_ids)
    assert split1.val_ep_ids.isdisjoint(split1.eval_ep_ids)
    assert split1.split_fingerprint == split2.split_fingerprint
    assert len(split1.split_fingerprint) == 16


def test_split_fingerprint_changes_when_tasks_or_counts_change() -> None:
    episodes_by_task = {
        0: list(range(0, 25)),
        5: list(range(100, 125)),
        7: list(range(200, 225)),
        1: list(range(300, 325)),
    }
    s_base = build_disjoint_episode_splits(
        episodes_by_task,
        LiberoSplitConfig(target_task_ids=(0, 5, 7), train_eps_per_task=18, val_eps_per_task=4),
    )
    s_diff = build_disjoint_episode_splits(
        episodes_by_task,
        LiberoSplitConfig(target_task_ids=(0, 1, 5, 7), train_eps_per_task=18, val_eps_per_task=4),
    )
    assert s_base.split_fingerprint != s_diff.split_fingerprint


def test_disjoint_splits_rejects_insufficient_episodes() -> None:
    episodes_by_task = {0: [1, 2, 3], 5: list(range(30)), 7: list(range(30))}
    cfg = LiberoSplitConfig(target_task_ids=(0, 5, 7), train_eps_per_task=18, val_eps_per_task=4)
    with pytest.raises(ValueError, match="Task 0 has only 3 episodes"):
        build_disjoint_episode_splits(episodes_by_task, cfg)


def test_format_libero_slow_prompt_matches_v4_template() -> None:
    prompt = format_libero_slow_prompt("open the middle drawer of the cabinet")
    assert "Global Manipulation Task: open the middle drawer of the cabinet" in prompt
    assert "Visual Stream: Current agentview RGB frame." in prompt
