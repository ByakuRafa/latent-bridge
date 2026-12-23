"""Marked GPU integration tests for RTX 5090 (sm_120) and V100 (sm_70) co-residency."""

from __future__ import annotations

import gc
from pathlib import Path

import numpy as np
import pytest
import torch

from latent_bridge.agents.qwen3_sender import Qwen3SenderConfig, Qwen3VLSender
from latent_bridge.agents.smolvla_wrapper import (
    ProtectedSmolVLALatentWrapper,
    SmolVLAWrapperConfig,
    run_wrapper_integrity_suite,
)
from latent_bridge.bridges.hierarchical import LatentBridge
from latent_bridge.core.config import find_repo_root, load_hardware_profile
from latent_bridge.core.contracts import parse_torch_dtype
from latent_bridge.runtime.device import detect_device_capabilities


def _find_compatible_bridge_checkpoint(ckpt_root: Path) -> Path | None:
    if not ckpt_root.is_dir():
        return None
    expected_keys = set(LatentBridge().state_dict().keys())
    for pt_path in sorted(ckpt_root.rglob("*.pt")):
        payload = torch.load(pt_path, map_location="cpu", weights_only=False)
        state = payload.get("bridge_state_dict", payload) if isinstance(payload, dict) else None
        if isinstance(state, dict) and set(state.keys()) == expected_keys:
            return pt_path
    return None


@pytest.mark.gpu
def test_coresident_qwen3_smolvla_vram_and_6_of_6_integrity() -> None:
    """Validate Qwen3-VL-8B + SmolVLA co-residency, hooks vs hidden_states VRAM, and 6/6 suite."""
    if not torch.cuda.is_available():
        pytest.skip("CUDA is not available on this host.")

    caps = detect_device_capabilities(0)
    if caps.total_vram_gb < 15.0:
        pytest.skip(
            f"Requires >= 15 GB VRAM for model co-residency (found {caps.total_vram_gb:.2f} GB)."
        )

    profile_name = "rtx5090_coresident" if caps.bf16_native_hw else "v100_cluster"
    profile = load_hardware_profile(profile_name)
    receiver_dtype = parse_torch_dtype(profile.receiver_dtype)
    receiver_device = torch.device(
        profile.receiver_device if profile.receiver_device != "cpu" else "cuda:0"
    )

    from lerobot.policies.smolvla.modeling_smolvla import SmolVLAPolicy

    # 1. Load frozen LatentBridge (strict=True if checkpoint present)
    bridge = LatentBridge().to(device=receiver_device, dtype=torch.float32)
    ckpt_path = _find_compatible_bridge_checkpoint(find_repo_root() / "checkpoints")
    if ckpt_path is not None:
        payload = torch.load(ckpt_path, map_location=receiver_device, weights_only=False)
        state = payload.get("bridge_state_dict", payload) if isinstance(payload, dict) else payload
        bridge.load_state_dict(state, strict=True)
    bridge.eval()
    bridge.requires_grad_(False)

    # 2. Load frozen SmolVLA receiver
    policy = SmolVLAPolicy.from_pretrained(
        profile.receiver_model_id,
        local_files_only=profile.offline_mode,
    ).to(device=receiver_device, dtype=receiver_dtype)
    policy.eval()
    policy.requires_grad_(False)

    wrapper = ProtectedSmolVLALatentWrapper(
        policy,
        config=SmolVLAWrapperConfig(
            scale_latents_by_sqrt_d=True,
            receiver_dtype=profile.receiver_dtype,
        ),
    )

    # 3. Load frozen Qwen3-VL-8B sender and compare hidden_states vs forward_hooks VRAM
    sender_cfg_hs = Qwen3SenderConfig.from_hardware_profile(profile)
    sender_cfg_hk = Qwen3SenderConfig(
        model_id=sender_cfg_hs.model_id,
        selected_layers=sender_cfg_hs.selected_layers,
        sender_dtype=sender_cfg_hs.sender_dtype,
        attn_implementation=sender_cfg_hs.attn_implementation,
        sender_device_map=sender_cfg_hs.sender_device_map,
        sender_extraction_mode="forward_hooks",
        token0_policy=sender_cfg_hs.token0_policy,
        fp16_isfinite_guard=sender_cfg_hs.fp16_isfinite_guard,
        local_files_only=sender_cfg_hs.local_files_only,
    )
    sender = Qwen3VLSender(sender_cfg_hs).load()

    synthetic_img = np.zeros((256, 256, 3), dtype=np.uint8)
    synthetic_img[:128, :, :] = 220

    torch.cuda.reset_peak_memory_stats(0)
    res_hs = sender.extract_prefill(
        [[synthetic_img]],
        ["pick up the bowl and place it on the plate"],
        output_device=receiver_device,
    )
    peak_alloc_hs_gb = torch.cuda.max_memory_allocated(0) / (1024.0**3)
    peak_res_hs_gb = torch.cuda.max_memory_reserved(0) / (1024.0**3)

    sender.config = sender_cfg_hk
    torch.cuda.reset_peak_memory_stats(0)
    res_hk = sender.extract_prefill(
        [[synthetic_img]],
        ["pick up the bowl and place it on the plate"],
        output_device=receiver_device,
    )
    peak_alloc_hk_gb = torch.cuda.max_memory_allocated(0) / (1024.0**3)
    peak_res_hk_gb = torch.cuda.max_memory_reserved(0) / (1024.0**3)

    max_extract_diff = float((res_hs.sender_states - res_hk.sender_states).abs().max().item())
    assert max_extract_diff == 0.0, f"hidden_states vs forward_hooks mismatch: {max_extract_diff}"
    assert peak_alloc_hk_gb <= peak_alloc_hs_gb + 0.1
    assert peak_res_hs_gb >= peak_alloc_hs_gb
    assert peak_res_hk_gb >= peak_alloc_hk_gb

    # 4. Run 6/6 mathematical integrity suite on real SmolVLA + bridge
    with torch.inference_mode():
        z_correct = bridge(res_hk.sender_states, res_hk.sender_valid_mask)
        z_swapped = bridge(torch.flip(res_hk.sender_states, dims=[2]), res_hk.sender_valid_mask)

    cameras = {ck: torch.rand(1, 3, 256, 256, device=receiver_device) for ck in wrapper.camera_keys}
    raw_state = torch.zeros(wrapper.state_dim, device=receiver_device)
    report = run_wrapper_integrity_suite(
        wrapper,
        cameras=cameras,
        raw_state=raw_state,
        task_text="pick up the bowl",
        z_correct=z_correct,
        z_swapped=z_swapped,
        preset="v2_phase1",
        alpha_test=0.30,
        bridge=bridge,
    )
    assert report.passed, f"6/6 wrapper integrity failed: {report.checks} | {report.metrics}"

    del sender, policy, wrapper, bridge
    gc.collect()
    torch.cuda.empty_cache()
