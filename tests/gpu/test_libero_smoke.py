"""GPU integration smoke test for LIBERO-Goal preflight + 1-episode closed-loop rollout."""

from __future__ import annotations

import pytest
import torch

from latent_bridge.agents.smolvla_wrapper import verify_flip_images_behavior
from latent_bridge_bench.evaluation.latency import CudaSynchronizedTimer
from latent_bridge_bench.evaluation.libero import (
    compute_causal_switch_summary,
    extract_env_success,
    get_inner_robosuite_env,
    read_scene_probes,
)
from latent_bridge_bench.runtime.mujoco import configure_mujoco_gl, ensure_libero_config


@pytest.mark.gpu
def test_libero_goal_1_episode_closed_loop_smoke() -> None:
    if not torch.cuda.is_available():
        pytest.skip("CUDA required for GPU LIBERO smoke test.")

    configure_mujoco_gl("egl")
    ensure_libero_config()
    lerobot_envs = pytest.importorskip("lerobot.envs.factory")
    lerobot_cfg = pytest.importorskip("lerobot.envs.configs")

    flip_res = verify_flip_images_behavior(
        lambda img: torch.flip(img, dims=[-2, -1]),
        expect_flip=True,
    )
    assert flip_res.passed is True

    env = lerobot_envs.make_env(
        lerobot_cfg.LiberoEnvConfig(
            task="libero_goal",
            task_ids=[0],
            fps=20,
            observation_height=256,
            observation_width=256,
            control_mode="relative",
        ),
        n_envs=1,
    )["libero_goal"][0]

    try:
        obs, _ = env.reset(seed=0)
        inner_env = get_inner_robosuite_env(env)
        init_probe = read_scene_probes(inner_env, obs["observation.state"][0, :3])
        probes_seq = []

        with CudaSynchronizedTimer() as step_timer:
            act = torch.zeros((1, 7)).numpy()
            obs, _, _, _, info = env.step(act)
            _ = extract_env_success(info)
            probes_seq.append(read_scene_probes(inner_env, obs["observation.state"][0, :3]))
    finally:
        env.close()

    assert step_timer.elapsed_ms > 0.0
    summary = compute_causal_switch_summary(
        init_probe, probes_seq, swapped_task_id=5, swapped_bddl_ok=None
    )
    assert summary["probe_coverage"] > 0.0
    assert summary["min_dist_cabinet_m"] is not None
