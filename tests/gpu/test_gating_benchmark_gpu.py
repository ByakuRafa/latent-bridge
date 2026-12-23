"""GPU smoke test for dual_pass vs. fused_single_pass alpha gating on real SmolVLA."""

from __future__ import annotations

import numpy as np
import pytest
import torch

from latent_bridge.agents.smolvla_wrapper import (
    ProtectedSmolVLALatentWrapper,
    SmolVLAWrapperConfig,
)
from latent_bridge.core.config import load_config
from latent_bridge.core.contracts import parse_torch_dtype
from latent_bridge_bench.evaluation.gating_benchmark import (
    GatingBenchmarkConfig,
    run_gating_benchmark,
)


@pytest.mark.gpu
def test_gating_benchmark_real_smolvla_gpu() -> None:
    if not torch.cuda.is_available():
        pytest.skip("CUDA GPU required for real SmolVLA gating benchmark.")

    from lerobot.policies.smolvla.modeling_smolvla import SmolVLAPolicy

    cfg = load_config(profile="rtx5090_coresident")
    policy = SmolVLAPolicy.from_pretrained(
        cfg.hardware.receiver_model_id, local_files_only=cfg.paths.local_files_only
    )
    dev = torch.device("cuda:0")
    policy.to(device=dev, dtype=parse_torch_dtype(cfg.hardware.receiver_dtype)).eval()
    policy.requires_grad_(False)

    wrapper = ProtectedSmolVLALatentWrapper(
        policy,
        SmolVLAWrapperConfig(receiver_dtype=cfg.hardware.receiver_dtype, gating_mode="dual_pass"),
    )
    cameras = {k: np.zeros((256, 256, 3), dtype=np.uint8) for k in wrapper.camera_keys}
    raw_state = torch.zeros((wrapper.state_dim,), dtype=torch.float32)
    z_latent = torch.randn((1, 32, wrapper.d_vlm), dtype=torch.float32) * 0.1

    report = run_gating_benchmark(
        wrapper,
        cameras=cameras,
        raw_state=raw_state,
        task_text="open the middle drawer of the cabinet",
        z_latent=z_latent,
        config=GatingBenchmarkConfig(alphas=(0.0, 0.35), warmup_iters=2, bench_iters=5, atol=1e-1),
    )
    assert report.default_gating_mode == "dual_pass"
    assert report.results_by_alpha["0.0000"]["alpha0_exact_vs_vla_alone"] is True
