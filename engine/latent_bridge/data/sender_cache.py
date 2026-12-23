"""Sharded bfloat16/float16 sender cache writer and fail-closed reader."""

from __future__ import annotations

import json
import logging
from pathlib import Path
from typing import Any, Iterable, Sequence

import torch

from latent_bridge.core.contracts import parse_torch_dtype
from latent_bridge.core.manifests import SenderCacheManifest

_LOGGER = logging.getLogger(__name__)


def _atomic_torch_save(payload: Any, target: Path) -> Path:
    target.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = target.with_suffix(target.suffix + ".tmp")
    torch.save(payload, tmp_path)
    tmp_path.replace(target)
    return target


def _atomic_write_json(payload: dict[str, Any], target: Path) -> Path:
    target.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = target.with_suffix(target.suffix + ".tmp")
    tmp_path.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    tmp_path.replace(target)
    return target


def _validate_record_tensor(record: dict[str, Any], expected_dtype: torch.dtype) -> None:
    if "sender_states" not in record:
        raise ValueError("Cache record missing required 'sender_states' tensor.")
    states = record["sender_states"]
    if not isinstance(states, torch.Tensor):
        raise TypeError(f"Expected 'sender_states' to be torch.Tensor, got {type(states).__name__}")
    if states.dtype != expected_dtype:
        raise ValueError(
            f"Precision mismatch in cache record: expected {expected_dtype}, got {states.dtype}"
        )
    if not torch.isfinite(states).all():
        raise FloatingPointError("Non-finite values detected in cached 'sender_states'.")


class ShardedSenderCacheWriter:
    """Atomic, resumable sharded writer for frozen sender hidden-state caches."""

    def __init__(
        self,
        cache_dir: Path | str,
        manifest: SenderCacheManifest,
        *,
        shard_size: int = 64,
        resume: bool = True,
    ) -> None:
        if shard_size <= 0:
            raise ValueError(f"shard_size must be positive, got {shard_size}")
        self.cache_dir = Path(cache_dir)
        self.manifest = manifest
        self.shard_size = int(shard_size)
        self.expected_dtype = parse_torch_dtype(manifest.sender_dtype)
        self.shards_dir = self.cache_dir / "shards"
        self.index_path = self.cache_dir / "index.json"
        self.manifest_path = self.cache_dir / "manifest.json"

        self.cache_dir.mkdir(parents=True, exist_ok=True)
        self.shards_dir.mkdir(parents=True, exist_ok=True)

        self._shard_files: list[str] = []
        self._seen_uids: set[str] = set()
        self._total_samples: int = 0
        self._buffer: list[dict[str, Any]] = []

        if resume and self.index_path.is_file():
            self._load_existing_index()

    def _load_existing_index(self) -> None:
        if self.manifest_path.is_file():
            existing_manifest = SenderCacheManifest.load(self.manifest_path)
            existing_manifest.validate_compatible(self.manifest)
        raw = json.loads(self.index_path.read_text(encoding="utf-8"))
        valid_shards: list[str] = []
        seen_uids: set[str] = set()
        total = 0
        for rel_name in raw.get("shards", []):
            shard_path = self.cache_dir / rel_name
            if not shard_path.is_file():
                _LOGGER.warning("Missing shard %s during resume; stopping scan.", shard_path)
                break
            records = torch.load(shard_path, map_location="cpu", weights_only=False)
            if not isinstance(records, list):
                raise ValueError(f"Corrupt shard {shard_path}: expected list of dicts")
            for rec in records:
                _validate_record_tensor(rec, self.expected_dtype)
                uid = str(rec.get("uid", ""))
                if uid:
                    seen_uids.add(uid)
            valid_shards.append(rel_name)
            total += len(records)
        self._shard_files = valid_shards
        self._seen_uids = seen_uids
        self._total_samples = total

    @property
    def seen_uids(self) -> frozenset[str]:
        """UIDs already persisted in completed shards (used for resume)."""
        return frozenset(self._seen_uids)

    def add_record(self, record: dict[str, Any]) -> bool:
        """Buffer a single sender record; returns False if UID already exists on resume."""
        uid = str(record.get("uid", ""))
        if uid and uid in self._seen_uids:
            return False
        _validate_record_tensor(record, self.expected_dtype)
        normalized = dict(record)
        normalized["sender_states"] = normalized["sender_states"].detach().cpu().contiguous()
        self._buffer.append(normalized)
        if uid:
            self._seen_uids.add(uid)
        if len(self._buffer) >= self.shard_size:
            self.flush()
        return True

    def add_records(self, records: Iterable[dict[str, Any]]) -> int:
        """Add multiple records, returning how many new records were accepted."""
        added = 0
        for rec in records:
            if self.add_record(rec):
                added += 1
        return added

    def flush(self) -> Path | None:
        """Write any buffered records to the next atomic shard and update index.json."""
        if not self._buffer:
            return None
        shard_idx = len(self._shard_files)
        rel_name = f"shards/shard_{shard_idx:05d}.pt"
        shard_path = self.cache_dir / rel_name
        _atomic_torch_save(self._buffer, shard_path)
        self._shard_files.append(rel_name)
        self._total_samples += len(self._buffer)
        self._buffer = []
        _atomic_write_json(
            {
                "shards": self._shard_files,
                "num_shards": len(self._shard_files),
                "num_samples": self._total_samples,
            },
            self.index_path,
        )
        return shard_path

    def finalize(self) -> SenderCacheManifest:
        """Flush remaining records and atomically persist the final SenderCacheManifest."""
        self.flush()
        _atomic_write_json(
            {
                "shards": self._shard_files,
                "num_shards": len(self._shard_files),
                "num_samples": self._total_samples,
            },
            self.index_path,
        )
        final_manifest = SenderCacheManifest(
            schema_version=self.manifest.schema_version,
            gpu_arch=self.manifest.gpu_arch,
            torch_version=self.manifest.torch_version,
            sender_model_id=self.manifest.sender_model_id,
            sender_revision=self.manifest.sender_revision,
            receiver_model_id=self.manifest.receiver_model_id,
            receiver_revision=self.manifest.receiver_revision,
            sender_dtype=self.manifest.sender_dtype,
            receiver_dtype=self.manifest.receiver_dtype,
            bridge_dtype=self.manifest.bridge_dtype,
            attn_implementation=self.manifest.attn_implementation,
            extracted_layers=list(self.manifest.extracted_layers),
            drop_token0=self.manifest.drop_token0,
            token0_policy=self.manifest.token0_policy,
            bridge_config=dict(self.manifest.bridge_config),
            git_commit=self.manifest.git_commit,
            seed=self.manifest.seed,
            split_fingerprint=self.manifest.split_fingerprint,
            extra=dict(self.manifest.extra),
            num_shards=len(self._shard_files),
            num_samples=self._total_samples,
        )
        final_manifest.save(self.manifest_path)
        return final_manifest


class ShardedSenderCacheReader:
    """Fail-closed reader for sharded sender hidden-state caches."""

    def __init__(
        self,
        cache_dir: Path | str,
        *,
        expected_manifest: SenderCacheManifest | None = None,
        allow_override: bool = False,
    ) -> None:
        self.cache_dir = Path(cache_dir)
        self.manifest_path = self.cache_dir / "manifest.json"
        self.index_path = self.cache_dir / "index.json"
        if not self.manifest_path.is_file():
            raise FileNotFoundError(f"Sender cache manifest not found: {self.manifest_path}")
        if not self.index_path.is_file():
            raise FileNotFoundError(f"Sender cache index not found: {self.index_path}")

        self.manifest = SenderCacheManifest.load(self.manifest_path)
        if expected_manifest is not None:
            self.manifest.validate_compatible(
                expected_manifest,
                allow_override=allow_override,
            )
        self.expected_dtype = parse_torch_dtype(self.manifest.sender_dtype)
        self._index = json.loads(self.index_path.read_text(encoding="utf-8"))

    def load_all(self) -> list[dict[str, Any]]:
        """Load and validate all cached records across shards."""
        records: list[dict[str, Any]] = []
        shard_list: Sequence[str] = self._index.get("shards", [])
        if self.manifest.num_shards and len(shard_list) != self.manifest.num_shards:
            raise ValueError(
                f"Shard count mismatch: manifest={self.manifest.num_shards}, "
                f"index={len(shard_list)}"
            )
        for rel_name in shard_list:
            shard_path = self.cache_dir / rel_name
            if not shard_path.is_file():
                raise FileNotFoundError(f"Missing sender cache shard: {shard_path}")
            shard_records = torch.load(shard_path, map_location="cpu", weights_only=False)
            if not isinstance(shard_records, list):
                raise ValueError(f"Invalid shard payload in {shard_path}")
            for rec in shard_records:
                _validate_record_tensor(rec, self.expected_dtype)
                records.append(rec)
        if self.manifest.num_samples and len(records) != self.manifest.num_samples:
            raise ValueError(
                f"Sample count mismatch: manifest={self.manifest.num_samples}, "
                f"loaded={len(records)}"
            )
        return records

    def load_by_split(self) -> dict[str, list[dict[str, Any]]]:
        """Load all records grouped by their 'split' key (train/val/eval)."""
        grouped: dict[str, list[dict[str, Any]]] = {}
        for rec in self.load_all():
            split_name = str(rec.get("split", "train"))
            grouped.setdefault(split_name, []).append(rec)
        return grouped
