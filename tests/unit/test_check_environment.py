"""Unit tests for check_environment CLI and explicit-only MuJoCo osmesa policy."""

from __future__ import annotations

import json
import os
from pathlib import Path

import pytest
import yaml

from latent_bridge.runtime.device import DeviceCapabilities
from latent_bridge_bench.cli.check_environment import main as check_env_main
from latent_bridge_bench.runtime.mujoco import configure_mujoco_gl, ensure_libero_config


def test_default_diagnostic_mode_exits_zero_and_outputs_valid_json(
    capsys: pytest.CaptureFixture[str],
) -> None:
    rc = check_env_main(["--json"])
    assert rc == 0

    captured = capsys.readouterr()
    payload = json.loads(captured.out)
    assert payload["selected_profile"] == "dev_local"
    assert payload["strict"] is False
    assert "dev_local" in payload["supported_profiles"]
    check_names = {chk["name"] for chk in payload["checks"]}
    assert {
        "python",
        "torch_cuda",
        "compute_capability",
        "kernel_probe",
        "vram",
        "transformers",
        "lerobot",
        "mujoco_libero",
        "offline_hf_paths",
    }.issubset(check_names)


def test_strict_rtx5090_fails_on_mocked_cpu_host(
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    fake_cpu_caps = DeviceCapabilities(
        cuda_available=False,
        device_count=0,
        device_name="cpu",
        compute_capability="cpu",
        major=0,
        minor=0,
        total_vram_gb=0.0,
        torch_version="2.6.0",
        cuda_version=None,
        bf16_native_hw=False,
        bf16_emulated=False,
    )
    monkeypatch.setattr(
        "latent_bridge_bench.cli.check_environment.detect_device_capabilities",
        lambda: fake_cpu_caps,
    )
    monkeypatch.setattr(
        "latent_bridge_bench.cli.check_environment.get_vram_telemetry",
        lambda: None,
    )

    rc = check_env_main(["--strict", "--profile", "rtx5090_coresident", "--json"])
    assert rc == 1

    payload = json.loads(capsys.readouterr().out)
    assert payload["strict_passed"] is False
    assert len(payload["strict_failures"]) > 0


def test_mujoco_osmesa_requires_explicit_opt_in(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("MUJOCO_GL", raising=False)
    monkeypatch.delenv("PYOPENGL_PLATFORM", raising=False)

    with pytest.raises(ValueError, match="explicit opt-in"):
        configure_mujoco_gl("osmesa", explicit_osmesa=False)

    selected = configure_mujoco_gl("osmesa", explicit_osmesa=True)
    assert selected == "osmesa"


def test_sm75_and_sm70_never_report_native_bf16(monkeypatch: pytest.MonkeyPatch) -> None:
    from types import SimpleNamespace

    import torch

    from latent_bridge.runtime.device import detect_device_capabilities

    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "device_count", lambda: 1)
    monkeypatch.setattr(
        torch.cuda,
        "get_device_properties",
        lambda _idx: SimpleNamespace(
            major=7,
            minor=5,
            name="NVIDIA GeForce RTX 2060",
            total_memory=6 * 1024**3,
        ),
    )

    def _fake_is_bf16_supported(*, including_emulation: bool = True) -> bool:
        return including_emulation

    monkeypatch.setattr(torch.cuda, "is_bf16_supported", _fake_is_bf16_supported)
    caps = detect_device_capabilities(0)
    assert caps.compute_capability == "sm_75"
    assert caps.bf16_native_hw is False
    assert caps.bf16_emulated is True
    assert caps.bf16_supported is False


def test_ensure_libero_config_writes_valid_yaml_and_preserves_existing(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.delenv("LIBERO_CONFIG_PATH", raising=False)
    cfg_dir = tmp_path / "libero_cfg"
    ds_dir = tmp_path / "libero_datasets"

    cfg_path = ensure_libero_config(config_dir=cfg_dir, datasets_dir=ds_dir)
    assert cfg_path == cfg_dir / "config.yaml"
    assert cfg_path.is_file()
    assert ds_dir.is_dir()
    assert os.environ["LIBERO_CONFIG_PATH"] == str(cfg_dir.resolve())

    parsed = yaml.safe_load(cfg_path.read_text(encoding="utf-8"))
    assert set(parsed.keys()) == {
        "benchmark_root",
        "bddl_files",
        "init_states",
        "datasets",
        "assets",
    }
    assert parsed["datasets"] == str(ds_dir.resolve())

    # Existing config.yaml must not be overwritten
    custom_payload = dict(parsed)
    custom_payload["datasets"] = str(tmp_path / "custom_keep")
    cfg_path.write_text(yaml.safe_dump(custom_payload, sort_keys=False), encoding="utf-8")

    cfg_path_again = ensure_libero_config()
    assert cfg_path_again == cfg_path
    reloaded = yaml.safe_load(cfg_path.read_text(encoding="utf-8"))
    assert reloaded["datasets"] == str(tmp_path / "custom_keep")
