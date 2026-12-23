"""Offline CPU unit tests for sharded bfloat16/float16 sender cache and fail-closed manifests."""

from __future__ import annotations

from pathlib import Path

import pytest
import torch

from latent_bridge.core.manifests import SenderCacheManifest
from latent_bridge.data.sender_cache import ShardedSenderCacheReader, ShardedSenderCacheWriter


def _make_manifest(**overrides: object) -> SenderCacheManifest:
    defaults: dict[str, object] = {
        "gpu_arch": "sm_120",
        "sender_dtype": "bfloat16",
        "receiver_dtype": "bfloat16",
        "bridge_dtype": "float32",
        "extracted_layers": [18, 36],
        "drop_token0": True,
        "token0_policy": "drop_first_valid_token",
        "split_fingerprint": "abc123def456",
    }
    defaults.update(overrides)
    return SenderCacheManifest(**defaults)  # type: ignore[arg-type]


def _make_records(n: int, dtype: torch.dtype = torch.bfloat16) -> list[dict[str, object]]:
    rows: list[dict[str, object]] = []
    for i in range(n):
        rows.append(
            {
                "uid": f"sample_{i:03d}",
                "split": "train" if i < n - 1 else "val",
                "task_id": [0, 5, 7][i % 3],
                "sender_states": torch.randn((2, 6, 16), dtype=dtype),
            }
        )
    return rows


def test_sharded_cache_save_load_and_resume(tmp_path: Path) -> None:
    cache_dir = tmp_path / "sender_cache"
    manifest = _make_manifest()
    records = _make_records(5, dtype=torch.bfloat16)

    # Partial write: flush 2 records (1 shard), simulate interruption before remaining 3
    writer1 = ShardedSenderCacheWriter(cache_dir, manifest, shard_size=2, resume=True)
    writer1.add_records(records[:2])
    assert (cache_dir / "shards" / "shard_00000.pt").is_file()

    # Resume with full list: first 2 UIDs skipped, remaining 3 written
    writer2 = ShardedSenderCacheWriter(cache_dir, manifest, shard_size=2, resume=True)
    assert writer2.seen_uids == frozenset({"sample_000", "sample_001"})
    added = writer2.add_records(records)
    assert added == 3
    final_manifest = writer2.finalize()
    assert final_manifest.num_samples == 5
    assert final_manifest.num_shards == 3

    reader = ShardedSenderCacheReader(cache_dir, expected_manifest=manifest)
    loaded = reader.load_all()
    assert len(loaded) == 5
    assert [r["uid"] for r in loaded] == [r["uid"] for r in records]
    by_split = reader.load_by_split()
    assert len(by_split["train"]) == 4
    assert len(by_split["val"]) == 1


@pytest.mark.parametrize(
    "bad_field",
    [
        {"sender_dtype": "float16"},
        {"gpu_arch": "sm_70"},
        {"extracted_layers": [12, 24]},
        {"drop_token0": False},
        {"split_fingerprint": "different_fp"},
    ],
)
def test_sharded_cache_fail_closed_rejections(tmp_path: Path, bad_field: dict[str, object]) -> None:
    cache_dir = tmp_path / "sender_cache"
    manifest = _make_manifest()
    writer = ShardedSenderCacheWriter(cache_dir, manifest, shard_size=4)
    writer.add_records(_make_records(3, dtype=torch.bfloat16))
    writer.finalize()

    mismatched = _make_manifest(**bad_field)
    with pytest.raises(ValueError, match="Incompatible artifact manifest"):
        ShardedSenderCacheReader(cache_dir, expected_manifest=mismatched)


def test_sharded_cache_rejects_dtype_mismatch_in_record(tmp_path: Path) -> None:
    cache_dir = tmp_path / "sender_cache"
    manifest = _make_manifest(sender_dtype="bfloat16")
    writer = ShardedSenderCacheWriter(cache_dir, manifest, shard_size=2)
    with pytest.raises(ValueError, match="Precision mismatch"):
        writer.add_record(
            {
                "uid": "bad_fp16",
                "sender_states": torch.randn((2, 4, 16), dtype=torch.float16),
            }
        )
