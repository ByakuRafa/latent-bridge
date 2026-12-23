"""Tensor contracts and pure-PyTorch validation helpers for latent A2A messages."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import torch

_DTYPE_ALIASES: dict[str, torch.dtype] = {
    "float32": torch.float32,
    "fp32": torch.float32,
    "float16": torch.float16,
    "fp16": torch.float16,
    "bfloat16": torch.bfloat16,
    "bf16": torch.bfloat16,
}


def parse_torch_dtype(dtype: str | torch.dtype) -> torch.dtype:
    """Resolve a dtype name (e.g. 'bf16', 'bfloat16', 'fp16', 'fp32') to torch.dtype."""
    if isinstance(dtype, torch.dtype):
        return dtype
    key = str(dtype).strip().lower()
    if key in _DTYPE_ALIASES:
        return _DTYPE_ALIASES[key]
    raise ValueError(f"Unsupported torch dtype specification: {dtype!r}")


def compute_token_l2_norms(tensor: torch.Tensor) -> torch.Tensor:
    """Compute per-token L2 norms for a [B, K, d] latent tensor in float32."""
    if tensor.ndim != 3:
        raise ValueError(
            f"Expected 3D latent tensor [B, K, d], got shape {tuple(tensor.shape)}"
        )
    return torch.linalg.vector_norm(tensor.to(torch.float32), ord=2, dim=-1)


def check_token_l2_norms(
    tensor: torch.Tensor,
    *,
    min_norm: float | None = None,
    max_norm: float | None = None,
) -> torch.Tensor:
    """Validate per-token L2 norms against optional bounds and return the norm tensor."""
    norms = compute_token_l2_norms(tensor)
    if not torch.all(torch.isfinite(norms)):
        raise ValueError("Latent tensor produced non-finite L2 norms (NaN or Inf).")

    if min_norm is not None:
        observed_min = float(norms.min().item())
        if observed_min < min_norm:
            raise ValueError(
                f"Latent token L2 norm min {observed_min:.6f} is below min_norm={min_norm:.6f}"
            )
    if max_norm is not None:
        observed_max = float(norms.max().item())
        if observed_max > max_norm:
            raise ValueError(
                f"Latent token L2 norm max {observed_max:.6f} exceeds max_norm={max_norm:.6f}"
            )
    return norms


def validate_latent_tensor(
    tensor: torch.Tensor,
    *,
    expected_batch_size: int | None = None,
    expected_k: int | None = None,
    expected_dim: int | None = None,
    expected_dtype: str | torch.dtype | None = None,
    check_finite: bool = True,
    min_token_l2_norm: float | None = None,
    max_token_l2_norm: float | None = None,
) -> None:
    """Validate shape [B, K, d], dtype, finiteness, and token L2 norms."""
    if not isinstance(tensor, torch.Tensor):
        raise TypeError(f"Expected torch.Tensor, got {type(tensor).__name__}")
    if tensor.ndim != 3:
        raise ValueError(f"Expected 3D tensor [B, K, d], got shape {tuple(tensor.shape)}")

    bsz, num_tokens, dim = tensor.shape
    if expected_batch_size is not None and bsz != expected_batch_size:
        raise ValueError(f"Expected batch size {expected_batch_size}, got {bsz}")
    if expected_k is not None and num_tokens != expected_k:
        raise ValueError(f"Expected K={expected_k} latent tokens, got {num_tokens}")
    if expected_dim is not None and dim != expected_dim:
        raise ValueError(f"Expected latent dim d={expected_dim}, got {dim}")

    if expected_dtype is not None:
        target_dtype = parse_torch_dtype(expected_dtype)
        if tensor.dtype != target_dtype:
            raise ValueError(f"Expected dtype {target_dtype}, got {tensor.dtype}")

    if check_finite and not torch.all(torch.isfinite(tensor)):
        non_finite = int((~torch.isfinite(tensor)).sum().item())
        raise ValueError(
            f"Latent tensor failed torch.isfinite guard: {non_finite} non-finite elements "
            f"(shape={tuple(tensor.shape)}, dtype={tensor.dtype})"
        )

    if min_token_l2_norm is not None or max_token_l2_norm is not None:
        check_token_l2_norms(
            tensor,
            min_norm=min_token_l2_norm,
            max_norm=max_token_l2_norm,
        )


@dataclass(frozen=True)
class LatentMessage:
    """Validated latent communication packet transferred from sender/bridge to receiver."""

    tensor: torch.Tensor
    layer_indices: tuple[int, ...] = (18, 36)
    sender_model_id: str = ""
    metadata: dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        validate_latent_tensor(self.tensor, check_finite=True)

    @property
    def shape(self) -> tuple[int, int, int]:
        bsz, num_tokens, dim = self.tensor.shape
        return (int(bsz), int(num_tokens), int(dim))

    @property
    def dtype(self) -> torch.dtype:
        return self.tensor.dtype

    @property
    def device(self) -> torch.device:
        return self.tensor.device

    @property
    def nbytes(self) -> int:
        return int(self.tensor.numel() * self.tensor.element_size())

    def validate(
        self,
        *,
        expected_batch_size: int | None = None,
        expected_k: int | None = None,
        expected_dim: int | None = None,
        expected_dtype: str | torch.dtype | None = None,
        min_token_l2_norm: float | None = None,
        max_token_l2_norm: float | None = None,
    ) -> None:
        """Run full contract validation against expected receiver dimensions and norms."""
        validate_latent_tensor(
            self.tensor,
            expected_batch_size=expected_batch_size,
            expected_k=expected_k,
            expected_dim=expected_dim,
            expected_dtype=expected_dtype,
            check_finite=True,
            min_token_l2_norm=min_token_l2_norm,
            max_token_l2_norm=max_token_l2_norm,
        )


def transfer_latent_message(
    message: LatentMessage,
    *,
    target_device: str | torch.device,
    target_dtype: str | torch.dtype | None = None,
    non_blocking: bool = False,
) -> LatentMessage:
    """Transfer a LatentMessage across devices/dtypes while enforcing finiteness."""
    validate_latent_tensor(message.tensor, check_finite=True)
    resolved_dtype = (
        parse_torch_dtype(target_dtype) if target_dtype is not None else message.tensor.dtype
    )
    moved = message.tensor.to(
        device=target_device,
        dtype=resolved_dtype,
        non_blocking=non_blocking,
    )
    validate_latent_tensor(moved, expected_dtype=resolved_dtype, check_finite=True)
    new_meta = dict(message.metadata)
    new_meta["transferred_from"] = str(message.device)
    new_meta["transferred_to"] = str(moved.device)
    return LatentMessage(
        tensor=moved,
        layer_indices=message.layer_indices,
        sender_model_id=message.sender_model_id,
        metadata=new_meta,
    )
