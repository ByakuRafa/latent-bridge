"""Hardware capability detection, precision policies, and CUDA timing helpers."""

from latent_bridge.runtime.device import (
    CudaSynchronizedTimer,
    DeviceCapabilities,
    KernelProbeResult,
    VramTelemetry,
    detect_device_capabilities,
    resolve_attention_policy,
)

__all__ = [
    "CudaSynchronizedTimer",
    "DeviceCapabilities",
    "KernelProbeResult",
    "VramTelemetry",
    "detect_device_capabilities",
    "resolve_attention_policy",
]
