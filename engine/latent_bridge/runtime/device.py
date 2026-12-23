"""GPU/CUDA capability detection, kernel probes, attention/dtype policy, and VRAM telemetry."""

from __future__ import annotations

import time
from dataclasses import dataclass
from typing import Any

import torch
import torch.nn.functional as F

from latent_bridge.core.config import HardwareProfile
from latent_bridge.core.contracts import parse_torch_dtype


@dataclass(frozen=True)
class DeviceCapabilities:
    """Detected compute capabilities for the active host."""

    cuda_available: bool
    device_count: int
    device_name: str
    compute_capability: str  # e.g. "sm_120", "sm_70", or "cpu"
    major: int
    minor: int
    total_vram_gb: float
    torch_version: str
    cuda_version: str | None
    bf16_native_hw: bool
    bf16_emulated: bool

    @property
    def bf16_supported(self) -> bool:
        """Return True only when hardware has native bf16 Tensor Cores (sm_80+)."""
        return self.bf16_native_hw


@dataclass(frozen=True)
class VramTelemetry:
    """Snapshot of CUDA memory usage in GiB."""

    device_index: int
    total_gb: float
    free_gb: float
    allocated_gb: float
    reserved_gb: float


@dataclass(frozen=True)
class KernelProbeResult:
    """Result of an explicit matmul + SDPA kernel smoke test."""

    status: str  # PASS, UNSUPPORTED, FAIL
    dtype: str
    device: str
    matmul_ok: bool
    sdpa_ok: bool
    detail: str


def detect_device_capabilities(device_index: int = 0) -> DeviceCapabilities:
    """Inspect PyTorch and CUDA compute capability without triggering heavy allocations."""
    cuda_ok = torch.cuda.is_available()
    torch_ver = torch.__version__
    cuda_ver = getattr(torch.version, "cuda", None)

    if not cuda_ok:
        return DeviceCapabilities(
            cuda_available=False,
            device_count=0,
            device_name="cpu",
            compute_capability="cpu",
            major=0,
            minor=0,
            total_vram_gb=0.0,
            torch_version=torch_ver,
            cuda_version=cuda_ver,
            bf16_native_hw=False,
            bf16_emulated=False,
        )

    count = torch.cuda.device_count()
    idx = min(device_index, max(count - 1, 0))
    props = torch.cuda.get_device_properties(idx)
    major, minor = int(props.major), int(props.minor)
    arch = f"sm_{major}{minor}"
    total_gb = float(props.total_memory) / (1024.0**3)
    is_bf16_fn = getattr(torch.cuda, "is_bf16_supported", None)
    if is_bf16_fn is not None:
        try:
            bf16_native = bool(is_bf16_fn(including_emulation=False)) and (major >= 8)
        except TypeError:
            bf16_native = major >= 8
        bf16_any = bool(is_bf16_fn())
    else:
        bf16_native = major >= 8
        bf16_any = major >= 8
    bf16_emulated = bool(bf16_any and not bf16_native)

    return DeviceCapabilities(
        cuda_available=True,
        device_count=count,
        device_name=str(props.name),
        compute_capability=arch,
        major=major,
        minor=minor,
        total_vram_gb=round(total_gb, 3),
        torch_version=torch_ver,
        cuda_version=cuda_ver,
        bf16_native_hw=bf16_native,
        bf16_emulated=bf16_emulated,
    )


def get_vram_telemetry(device_index: int = 0) -> VramTelemetry | None:
    """Return current VRAM telemetry for a CUDA device, or None on CPU."""
    if not torch.cuda.is_available():
        return None
    idx = min(device_index, max(torch.cuda.device_count() - 1, 0))
    free_bytes, total_bytes = torch.cuda.mem_get_info(idx)
    allocated_bytes = torch.cuda.memory_allocated(idx)
    reserved_bytes = torch.cuda.memory_reserved(idx)
    gib = 1024.0**3
    return VramTelemetry(
        device_index=idx,
        total_gb=round(total_bytes / gib, 3),
        free_gb=round(free_bytes / gib, 3),
        allocated_gb=round(allocated_bytes / gib, 3),
        reserved_gb=round(reserved_bytes / gib, 3),
    )


def probe_matmul_and_sdpa(
    dtype_name: str = "bfloat16",
    *,
    device: str | torch.device | None = None,
) -> KernelProbeResult:
    """Explicitly run a small matmul + SDPA kernel probe (never called on import)."""
    target_device = torch.device(
        device if device is not None else ("cuda:0" if torch.cuda.is_available() else "cpu")
    )
    dtype = parse_torch_dtype(dtype_name)

    if target_device.type == "cuda" and not torch.cuda.is_available():
        return KernelProbeResult(
            status="UNSUPPORTED",
            dtype=str(dtype),
            device=str(target_device),
            matmul_ok=False,
            sdpa_ok=False,
            detail="CUDA requested but torch.cuda.is_available() is False.",
        )

    if target_device.type == "cuda" and dtype == torch.bfloat16:
        caps = detect_device_capabilities(target_device.index or 0)
        if not caps.bf16_native_hw:
            return KernelProbeResult(
                status="UNSUPPORTED",
                dtype=str(dtype),
                device=str(target_device),
                matmul_ok=False,
                sdpa_ok=False,
                detail=(
                    f"Native bfloat16 is not supported on {caps.compute_capability} "
                    f"(bf16_emulated={caps.bf16_emulated})."
                ),
            )

    matmul_ok = False
    sdpa_ok = False
    try:
        a = torch.randn((2, 16, 64), device=target_device, dtype=dtype)
        b = torch.randn((2, 64, 16), device=target_device, dtype=dtype)
        c = torch.matmul(a, b)
        matmul_ok = bool(torch.all(torch.isfinite(c)).item())

        q = torch.randn((1, 4, 16, 32), device=target_device, dtype=dtype)
        k = torch.randn((1, 4, 16, 32), device=target_device, dtype=dtype)
        v = torch.randn((1, 4, 16, 32), device=target_device, dtype=dtype)
        attn_out = F.scaled_dot_product_attention(q, k, v)
        sdpa_ok = bool(torch.all(torch.isfinite(attn_out)).item())

        if target_device.type == "cuda":
            torch.cuda.synchronize(target_device)

        status = "PASS" if (matmul_ok and sdpa_ok) else "FAIL"
        return KernelProbeResult(
            status=status,
            dtype=str(dtype),
            device=str(target_device),
            matmul_ok=matmul_ok,
            sdpa_ok=sdpa_ok,
            detail="matmul and SDPA kernels produced finite outputs.",
        )
    except Exception as exc:
        return KernelProbeResult(
            status="FAIL",
            dtype=str(dtype),
            device=str(target_device),
            matmul_ok=matmul_ok,
            sdpa_ok=sdpa_ok,
            detail=f"{type(exc).__name__}: {exc}",
        )


def resolve_attention_policy(
    profile: HardwareProfile,
    capabilities: DeviceCapabilities,
) -> str:
    """Resolve safe attention implementation, rejecting flash_attention_2 on sm_70."""
    requested = profile.attn_implementation
    if requested in profile.forbidden_attn_implementations:
        raise ValueError(
            f"Attention implementation {requested!r} is forbidden for profile {profile.name!r}."
        )
    if capabilities.compute_capability == "sm_70" and requested == "flash_attention_2":
        raise ValueError(
            "flash_attention_2 is unsupported on Volta (sm_70); use 'sdpa' or 'eager'."
        )
    if requested == "flash_attention_2":
        try:
            __import__("flash_attn")
        except ImportError:
            return profile.attn_fallback
    return requested


def resolve_precision_policy(
    profile: HardwareProfile,
    capabilities: DeviceCapabilities,
) -> dict[str, str]:
    """Resolve effective sender/receiver/bridge dtypes for the current hardware."""
    sender_dt = profile.sender_dtype
    receiver_dt = profile.receiver_dtype
    bridge_dt = profile.bridge_dtype

    if (
        capabilities.cuda_available
        and not capabilities.bf16_native_hw
        and (sender_dt in {"bfloat16", "bf16"} or receiver_dt in {"bfloat16", "bf16"})
    ):
        fallback = profile.precision_fallback
        if fallback == "bf16_emulated":
            sender_dt = "float16" if sender_dt in {"bfloat16", "bf16"} else sender_dt
            receiver_dt = "float16" if receiver_dt in {"bfloat16", "bf16"} else receiver_dt
        elif fallback in {"float32", "fp32", "float16", "fp16"}:
            sender_dt = fallback
            receiver_dt = fallback

    return {
        "sender_dtype": sender_dt,
        "receiver_dtype": receiver_dt,
        "bridge_dtype": bridge_dt,
    }


class CudaSynchronizedTimer:
    """Context manager measuring wall-clock latency with optional CUDA synchronization."""

    def __init__(self, device: str | torch.device | None = None) -> None:
        self.device = device
        self.elapsed_ms: float = 0.0
        self._start: float = 0.0

    def _sync(self) -> None:
        if torch.cuda.is_available():
            if self.device is not None and torch.device(self.device).type == "cuda":
                torch.cuda.synchronize(self.device)
            elif self.device is None:
                torch.cuda.synchronize()

    def __enter__(self) -> CudaSynchronizedTimer:
        self._sync()
        self._start = time.perf_counter()
        return self

    def __exit__(self, *_: Any) -> None:
        self._sync()
        self.elapsed_ms = (time.perf_counter() - self._start) * 1000.0
