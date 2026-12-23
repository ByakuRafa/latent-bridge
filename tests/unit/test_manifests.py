"""Unit tests for versioned artifact manifests and fail-closed validation."""

from __future__ import annotations

import logging
from pathlib import Path

import pytest

from latent_bridge.core.manifests import (
    CheckpointManifest,
    SenderCacheManifest,
)


def _sample_cache_manifest(**overrides: object) -> SenderCacheManifest:
    base = dict(
        gpu_arch="sm_120",
        torch_version="2.6.0+cu128",
        sender_dtype="bfloat16",
        receiver_dtype="bfloat16",
        bridge_dtype="float32",
        extracted_layers=[18, 36],
        drop_token0=True,
        token0_policy="drop_first_valid_token",
        split_fingerprint="libero_goal_ep_0_19",
        num_shards=4,
        num_samples=200,
    )
    base.update(overrides)
    return SenderCacheManifest(**base)


def test_manifest_round_trip_serialization(tmp_path: Path) -> None:
    ckpt = CheckpointManifest(
        gpu_arch="sm_120",
        torch_version="2.6.0",
        bridge_config={"d_in": 4096, "d_bottleneck": 1024, "d_out": 960, "num_tokens": 32},
        split_fingerprint="libero_goal_ep_0_19",
        step=500,
        best_metric=0.123,
    )
    out_file = tmp_path / "checkpoint_manifest.json"
    ckpt.save(out_file)

    loaded = CheckpointManifest.load(out_file)
    assert loaded.gpu_arch == "sm_120"
    assert loaded.step == 500
    assert loaded.best_metric == 0.123
    assert loaded.bridge_config["d_out"] == 960


def test_fail_closed_blocks_fp16_vs_bf16_cache_mixing() -> None:
    v100_cache = _sample_cache_manifest(gpu_arch="sm_70", sender_dtype="float16")
    rtx5090_expected = _sample_cache_manifest(gpu_arch="sm_120", sender_dtype="bfloat16")

    with pytest.raises(ValueError, match="cannot mix precisions"):
        v100_cache.validate_compatible(rtx5090_expected)


@pytest.mark.parametrize(
    "field_override,expected_msg",
    [
        ({"extracted_layers": [36, 18]}, "extracted_layers mismatch"),
        ({"drop_token0": False}, "drop_token0 mismatch"),
        ({"token0_policy": "slice_index_0"}, "token0_policy mismatch"),
        ({"sender_revision": "deadbeef"}, "sender_revision mismatch"),
        ({"split_fingerprint": "other_split"}, "split_fingerprint mismatch"),
        ({"gpu_arch": "sm_70"}, "cross-architecture latency comparison is invalid"),
    ],
)
def test_fail_closed_rejects_critical_mismatches(
    field_override: dict[str, object],
    expected_msg: str,
) -> None:
    actual = _sample_cache_manifest(**field_override)
    expected = _sample_cache_manifest()
    with pytest.raises(ValueError, match=expected_msg):
        actual.validate_compatible(expected, check_latency_arch=True)


def test_allow_override_logs_warning_and_returns_mismatches(
    caplog: pytest.LogCaptureFixture,
) -> None:
    actual = _sample_cache_manifest(gpu_arch="sm_70", sender_dtype="float16")
    expected = _sample_cache_manifest(gpu_arch="sm_120", sender_dtype="bfloat16")

    with caplog.at_level(logging.WARNING):
        mismatches = actual.validate_compatible(expected, allow_override=True)

    assert len(mismatches) == 2
    assert any("override" in rec.message.lower() for rec in caplog.records)


def test_empty_expected_split_fingerprint_is_allowed() -> None:
    actual = _sample_cache_manifest(split_fingerprint="bfd79018b1e7835e")
    expected = _sample_cache_manifest(split_fingerprint="")
    assert actual.validate_compatible(expected) == []
