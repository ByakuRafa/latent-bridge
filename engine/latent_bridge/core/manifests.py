"""Versioned artifact manifests with fail-closed compatibility validation."""

from __future__ import annotations

import json
import logging
from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, TypeVar

SCHEMA_VERSION = "1.0.0"

_LOGGER = logging.getLogger(__name__)
TManifest = TypeVar("TManifest", bound="ArtifactManifest")


def _normalize_dtype_label(dtype_str: str) -> str:
    mapping = {
        "fp16": "float16",
        "float16": "float16",
        "torch.float16": "float16",
        "bf16": "bfloat16",
        "bfloat16": "bfloat16",
        "torch.bfloat16": "bfloat16",
        "fp32": "float32",
        "float32": "float32",
        "torch.float32": "float32",
    }
    key = str(dtype_str).strip().lower()
    return mapping.get(key, key)


@dataclass(frozen=True)
class ArtifactManifest:
    """Base versioned manifest recording provenance and compatibility invariants."""

    schema_version: str = SCHEMA_VERSION
    artifact_type: str = "artifact"
    gpu_arch: str = "cpu"
    torch_version: str = ""
    sender_model_id: str = "Qwen/Qwen3-VL-8B-Instruct"
    sender_revision: str = "main"
    receiver_model_id: str = "lerobot/smolvla_base"
    receiver_revision: str = "main"
    sender_dtype: str = "bfloat16"
    receiver_dtype: str = "bfloat16"
    bridge_dtype: str = "float32"
    attn_implementation: str = "sdpa"
    extracted_layers: list[int] = field(default_factory=lambda: [18, 36])
    drop_token0: bool = True
    token0_policy: str = "drop_first_valid_token"
    bridge_config: dict[str, Any] = field(default_factory=dict)
    git_commit: str = "unknown"
    seed: int = 0
    split_fingerprint: str = ""
    created_at_utc: str = field(
        default_factory=lambda: datetime.now(timezone.utc).isoformat()
    )
    extra: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        """Serialize manifest to a JSON-safe dictionary."""
        return asdict(self)

    def to_json(self, *, indent: int = 2) -> str:
        """Serialize manifest to a formatted JSON string."""
        return json.dumps(self.to_dict(), indent=indent, sort_keys=True)

    def save(self, path: Path | str) -> Path:
        """Write manifest JSON atomically to disk."""
        target = Path(path)
        target.parent.mkdir(parents=True, exist_ok=True)
        tmp_path = target.with_suffix(target.suffix + ".tmp")
        tmp_path.write_text(self.to_json() + "\n", encoding="utf-8")
        tmp_path.replace(target)
        return target

    @classmethod
    def from_dict(cls: type[TManifest], data: dict[str, Any]) -> TManifest:
        """Construct a manifest instance from a dictionary."""
        known_fields = set(cls.__dataclass_fields__.keys())
        filtered = {k: v for k, v in data.items() if k in known_fields}
        return cls(**filtered)

    @classmethod
    def from_json(cls: type[TManifest], raw: str) -> TManifest:
        """Deserialize a manifest from a JSON string."""
        parsed = json.loads(raw)
        if not isinstance(parsed, dict):
            raise ValueError(f"Expected JSON object for manifest, got {type(parsed).__name__}")
        return cls.from_dict(parsed)

    @classmethod
    def load(cls: type[TManifest], path: Path | str) -> TManifest:
        """Load a manifest JSON file from disk."""
        target = Path(path)
        return cls.from_json(target.read_text(encoding="utf-8"))

    def validate_compatible(
        self,
        expected: ArtifactManifest,
        *,
        check_latency_arch: bool = False,
        allow_override: bool = False,
        logger: logging.Logger | None = None,
    ) -> list[str]:
        """Fail-closed compatibility check against an expected manifest.

        Raises ValueError on any mismatch unless `allow_override=True`, in which case
        mismatches are logged as warnings and returned.
        """
        mismatches: list[str] = []

        if self.schema_version != expected.schema_version:
            mismatches.append(
                f"schema_version mismatch: {self.schema_version!r} != {expected.schema_version!r}"
            )

        for field_name in ("sender_dtype", "receiver_dtype", "bridge_dtype"):
            actual_dt = _normalize_dtype_label(getattr(self, field_name))
            expected_dt = _normalize_dtype_label(getattr(expected, field_name))
            if actual_dt != expected_dt:
                mismatches.append(
                    f"{field_name} mismatch (cannot mix precisions such as fp16 vs bf16): "
                    f"{actual_dt!r} != {expected_dt!r}"
                )

        actual_layers = [int(x) for x in self.extracted_layers]
        expected_layers = [int(x) for x in expected.extracted_layers]
        if actual_layers != expected_layers:
            actual_mode = (self.bridge_config or {}).get("layer_mode")
            expected_mode = (expected.bridge_config or {}).get("layer_mode")
            early_exit_compatible = (
                actual_mode == "layer0_only"
                and expected_mode == "layer0_only"
                and len(expected_layers) == 1
                and len(actual_layers) >= 1
                and actual_layers[0] == expected_layers[0]
            )
            if not early_exit_compatible:
                mismatches.append(
                    f"extracted_layers mismatch: {self.extracted_layers!r} != "
                    f"{expected.extracted_layers!r}"
                )

        if self.drop_token0 != expected.drop_token0:
            mismatches.append(
                f"drop_token0 mismatch: {self.drop_token0!r} != {expected.drop_token0!r}"
            )

        if self.token0_policy != expected.token0_policy:
            mismatches.append(
                f"token0_policy mismatch: {self.token0_policy!r} != {expected.token0_policy!r}"
            )

        for field_name in (
            "sender_model_id",
            "sender_revision",
            "receiver_model_id",
            "receiver_revision",
            "split_fingerprint",
        ):
            actual_val = getattr(self, field_name)
            expected_val = getattr(expected, field_name)
            if field_name == "split_fingerprint" and not expected_val:
                continue
            if actual_val != expected_val:
                mismatches.append(
                    f"{field_name} mismatch: {actual_val!r} != {expected_val!r}"
                )

        if self.gpu_arch != expected.gpu_arch:
            arch_msg = (
                f"gpu_arch mismatch ({self.gpu_arch!r} != {expected.gpu_arch!r})"
            )
            if check_latency_arch:
                arch_msg += " — cross-architecture latency comparison is invalid"
            mismatches.append(arch_msg)

        if mismatches:
            summary = "; ".join(mismatches)
            if allow_override:
                active_logger = logger or _LOGGER
                active_logger.warning(
                    "Manifest compatibility override enabled; ignoring mismatches: %s",
                    summary,
                )
                return mismatches
            raise ValueError(f"Incompatible artifact manifest: {summary}")

        return []


@dataclass(frozen=True)
class SenderCacheManifest(ArtifactManifest):
    """Manifest for sharded sender hidden-state caches."""

    artifact_type: str = "sender_cache"
    num_shards: int = 0
    num_samples: int = 0


@dataclass(frozen=True)
class CheckpointManifest(ArtifactManifest):
    """Manifest for trained LatentBridge checkpoints."""

    artifact_type: str = "checkpoint"
    step: int = 0
    best_metric: float | None = None
