"""Unit tests for portable paths, YAML hardware profiles, and env var overrides."""

from __future__ import annotations

from pathlib import Path

from latent_bridge.core.config import (
    list_hardware_profiles,
    load_config,
    load_hardware_profile,
    load_paths_config,
)

EXPECTED_PROFILES = [
    "a100_coresident",
    "dev_local",
    "rtx5090_coresident",
    "t4_cached",
    "v100_cluster",
]


def test_all_five_hardware_profiles_load_cleanly() -> None:
    available = list_hardware_profiles()
    for name in EXPECTED_PROFILES:
        assert name in available
        prof = load_hardware_profile(name)
        assert prof.name == name
        assert prof.bridge_dtype == "float32"


def test_rtx5090_and_v100_profile_contracts() -> None:
    rtx5090 = load_hardware_profile("rtx5090_coresident")
    assert rtx5090.target_arch == "sm_120"
    assert rtx5090.execution_mode == "coresident_bf16"
    assert rtx5090.sender_dtype == "bfloat16"
    assert rtx5090.receiver_dtype == "bfloat16"
    assert rtx5090.enforce_legacy_36gb_gate is False
    assert "forward_hooks" in rtx5090.supported_extraction_modes
    assert rtx5090.mujoco_gl == "egl"

    v100 = load_hardware_profile("v100_cluster")
    assert v100.target_arch == "sm_70"
    assert v100.fp16_isfinite_guard is True
    assert "flash_attention_2" in v100.forbidden_attn_implementations
    assert v100.attn_implementation == "sdpa"
    assert v100.attn_fallback == "eager"
    assert v100.sender_device_map == "auto"
    assert v100.receiver_device == "cuda:1"
    assert "bf16_emulated" in v100.supported_precision_fallbacks


def test_default_checkpoints_root_resolves_to_repo_checkpoints() -> None:
    paths = load_paths_config(environ={})
    assert paths.checkpoints_root == (paths.project_root / "checkpoints").resolve()
    assert paths.local_files_only is False


def test_env_var_overrides_take_precedence(tmp_path: Path) -> None:
    custom_root = tmp_path / "root"
    custom_ckpt = tmp_path / "custom_ckpts"
    custom_cache = tmp_path / "custom_cache"
    custom_out = tmp_path / "custom_out"
    repo_root = load_paths_config(environ={}).project_root

    paths = load_paths_config(
        paths_file=repo_root / "benchmarks" / "configs" / "paths.yaml",
        environ={
            "LATENT_BRIDGE_ROOT": str(custom_root),
            "LATENT_BRIDGE_CHECKPOINT_ROOT": str(custom_ckpt),
            "LATENT_BRIDGE_CACHE_ROOT": str(custom_cache),
            "LATENT_BRIDGE_OUTPUT_ROOT": str(custom_out),
        },
    )
    assert paths.project_root == custom_root.resolve()
    assert paths.checkpoints_root == custom_ckpt.resolve()
    assert paths.cache_root == custom_cache.resolve()
    assert paths.outputs_root == custom_out.resolve()


def test_offline_mode_reacts_to_hf_hub_offline_env() -> None:
    paths = load_paths_config(environ={"HF_HUB_OFFLINE": "1"})
    assert paths.offline_mode is True
    assert paths.local_files_only is True

    cfg = load_config(
        profile="rtx5090_coresident",
        environ={"TRANSFORMERS_OFFLINE": "true"},
        overrides=["hardware.sender_extraction_mode=forward_hooks"],
    )
    assert cfg.paths.local_files_only is True
    assert cfg.hardware.sender_extraction_mode == "forward_hooks"
