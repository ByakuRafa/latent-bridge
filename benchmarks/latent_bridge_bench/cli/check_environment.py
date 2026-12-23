"""Modular non-fatal preflight diagnostic CLI for latent-bridge."""

from __future__ import annotations

import argparse
import importlib.metadata as importlib_metadata
import json
import platform
import sys
from dataclasses import asdict, dataclass
from typing import Any, Sequence

from latent_bridge.core.config import (
    HardwareProfile,
    RuntimeConfig,
    list_hardware_profiles,
    load_config,
    load_hardware_profile,
)
from latent_bridge.runtime.device import (
    DeviceCapabilities,
    detect_device_capabilities,
    get_vram_telemetry,
    probe_matmul_and_sdpa,
    resolve_attention_policy,
)
from latent_bridge_bench.runtime.mujoco import probe_mujoco_headless


@dataclass(frozen=True)
class SubsystemCheck:
    """Single subsystem diagnostic status."""

    name: str
    status: str  # PASS, WARN, UNSUPPORTED, SKIPPED, FAIL
    detail: str
    metadata: dict[str, Any]


def _pkg_version(pkg_name: str) -> str | None:
    try:
        return importlib_metadata.version(pkg_name)
    except importlib_metadata.PackageNotFoundError:
        return None


def _is_profile_supported(
    profile: HardwareProfile,
    caps: DeviceCapabilities,
) -> tuple[bool, list[str]]:
    reasons: list[str] = []
    if profile.requires_cuda and not caps.cuda_available:
        reasons.append("CUDA not available")
    if (
        profile.requires_cuda
        and caps.cuda_available
        and profile.supported_compute_capabilities
        and caps.compute_capability not in profile.supported_compute_capabilities
    ):
        reasons.append(
            f"compute capability {caps.compute_capability} not in "
            f"{list(profile.supported_compute_capabilities)}"
        )
    if profile.requires_cuda and caps.cuda_available and caps.total_vram_gb < profile.min_vram_gb:
        reasons.append(
            f"VRAM {caps.total_vram_gb:.2f} GB < required {profile.min_vram_gb:.2f} GB"
        )
    try:
        resolve_attention_policy(profile, caps)
    except ValueError as exc:
        reasons.append(str(exc))

    return (len(reasons) == 0), reasons


def run_preflight(
    *,
    profile_name: str | None = None,
    strict: bool = False,
    mujoco_gl: str | None = None,
) -> dict[str, Any]:
    """Execute modular preflight checks and return a structured report."""
    selected_profile_name = profile_name or "dev_local"
    cfg: RuntimeConfig = load_config(profile=selected_profile_name)
    caps = detect_device_capabilities()
    vram = get_vram_telemetry()

    checks: list[SubsystemCheck] = []

    # 1. Python
    py_ver = platform.python_version()
    py_ok = sys.version_info >= (3, 10)
    checks.append(
        SubsystemCheck(
            name="python",
            status="PASS" if py_ok else "FAIL",
            detail=f"Python {py_ver} ({platform.system()} {platform.machine()})",
            metadata={"version": py_ver, "platform": platform.system()},
        )
    )

    # 2. Torch / CUDA / Driver
    if caps.cuda_available:
        checks.append(
            SubsystemCheck(
                name="torch_cuda",
                status="PASS",
                detail=(
                    f"torch={caps.torch_version}, cuda={caps.cuda_version}, "
                    f"devices={caps.device_count} ({caps.device_name})"
                ),
                metadata={
                    "torch_version": caps.torch_version,
                    "cuda_version": caps.cuda_version,
                    "device_count": caps.device_count,
                    "device_name": caps.device_name,
                },
            )
        )
    else:
        checks.append(
            SubsystemCheck(
                name="torch_cuda",
                status="WARN" if not cfg.hardware.requires_cuda else "UNSUPPORTED",
                detail=f"torch={caps.torch_version}, CUDA unavailable (CPU mode)",
                metadata={
                    "torch_version": caps.torch_version,
                    "cuda_version": caps.cuda_version,
                    "device_count": 0,
                },
            )
        )

    # 3. Compute Capability
    checks.append(
        SubsystemCheck(
            name="compute_capability",
            status="PASS" if caps.cuda_available else "SKIPPED",
            detail=(
                f"{caps.compute_capability} "
                f"(bf16_native_hw={caps.bf16_native_hw}, bf16_emulated={caps.bf16_emulated})"
                if caps.cuda_available
                else "No CUDA GPU detected (cpu)"
            ),
            metadata={
                "compute_capability": caps.compute_capability,
                "bf16_native_hw": caps.bf16_native_hw,
                "bf16_emulated": caps.bf16_emulated,
            },
        )
    )

    # 4. Matmul + SDPA kernel probe
    probe_dtype = cfg.hardware.sender_dtype if caps.cuda_available else "float32"
    probe_device = "cuda:0" if caps.cuda_available else "cpu"
    kernel_res = probe_matmul_and_sdpa(dtype_name=probe_dtype, device=probe_device)
    checks.append(
        SubsystemCheck(
            name="kernel_probe",
            status=kernel_res.status,
            detail=f"[{kernel_res.device}, {kernel_res.dtype}] {kernel_res.detail}",
            metadata=asdict(kernel_res),
        )
    )

    # 5. VRAM
    if vram is not None:
        checks.append(
            SubsystemCheck(
                name="vram",
                status="PASS",
                detail=(
                    f"total={vram.total_gb:.2f} GB, free={vram.free_gb:.2f} GB, "
                    f"allocated={vram.allocated_gb:.2f} GB"
                ),
                metadata=asdict(vram),
            )
        )
    else:
        checks.append(
            SubsystemCheck(
                name="vram",
                status="SKIPPED",
                detail="VRAM telemetry skipped (no CUDA device).",
                metadata={},
            )
        )

    # 6. Transformers
    tf_ver = _pkg_version("transformers")
    checks.append(
        SubsystemCheck(
            name="transformers",
            status="PASS" if tf_ver else "SKIPPED",
            detail=f"transformers=={tf_ver}" if tf_ver else "transformers not installed",
            metadata={"version": tf_ver},
        )
    )

    # 7. LeRobot
    lerobot_ver = _pkg_version("lerobot")
    checks.append(
        SubsystemCheck(
            name="lerobot",
            status="PASS" if lerobot_ver else "SKIPPED",
            detail=f"lerobot=={lerobot_ver}" if lerobot_ver else "lerobot not installed",
            metadata={"version": lerobot_ver},
        )
    )

    # 8. MuJoCo / LIBERO headless render
    explicit_osmesa = mujoco_gl == "osmesa"
    effective_gl = mujoco_gl if mujoco_gl is not None else cfg.hardware.mujoco_gl
    mj_res = probe_mujoco_headless(backend=effective_gl, explicit_osmesa=explicit_osmesa)
    checks.append(
        SubsystemCheck(
            name="mujoco_libero",
            status=mj_res.status,
            detail=mj_res.detail,
            metadata=asdict(mj_res),
        )
    )

    # 9. Offline HF / Paths status
    ckpt_exists = cfg.paths.checkpoints_root.is_dir()
    checks.append(
        SubsystemCheck(
            name="offline_hf_paths",
            status="PASS",
            detail=(
                f"offline_mode={cfg.paths.local_files_only}, "
                f"checkpoints_root={cfg.paths.checkpoints_root} (exists={ckpt_exists})"
            ),
            metadata={
                "project_root": str(cfg.paths.project_root),
                "checkpoints_root": str(cfg.paths.checkpoints_root),
                "checkpoints_exists": ckpt_exists,
                "cache_root": str(cfg.paths.cache_root),
                "outputs_root": str(cfg.paths.outputs_root),
                "hf_cache_root": str(cfg.paths.hf_cache_root) if cfg.paths.hf_cache_root else None,
                "local_files_only": cfg.paths.local_files_only,
            },
        )
    )

    # Supported hardware profiles on current host
    profile_matrix: dict[str, dict[str, Any]] = {}
    supported_profiles: list[str] = []
    for name in list_hardware_profiles():
        prof = load_hardware_profile(name)
        ok, reasons = _is_profile_supported(prof, caps)
        profile_matrix[name] = {"supported": ok, "reasons": reasons}
        if ok:
            supported_profiles.append(name)

    strict_failures: list[str] = []
    if strict:
        prof_ok, prof_reasons = _is_profile_supported(cfg.hardware, caps)
        if not prof_ok:
            strict_failures.extend(prof_reasons)
        if kernel_res.status not in {"PASS"}:
            strict_failures.append(f"kernel_probe={kernel_res.status}: {kernel_res.detail}")
        if cfg.hardware.requires_mujoco and mj_res.status != "PASS":
            strict_failures.append(f"mujoco_libero={mj_res.status}: {mj_res.detail}")

    return {
        "selected_profile": selected_profile_name,
        "strict": strict,
        "strict_passed": len(strict_failures) == 0,
        "strict_failures": strict_failures,
        "supported_profiles": supported_profiles,
        "profile_matrix": profile_matrix,
        "checks": [asdict(c) for c in checks],
    }


def _format_human_report(report: dict[str, Any]) -> str:
    lines: list[str] = []
    lines.append(
        f"latent-bridge Preflight (profile={report['selected_profile']}, strict={report['strict']})"
    )
    lines.append("-" * 72)
    for chk in report["checks"]:
        lines.append(f"[{chk['status']:11s}] {chk['name']:20s} : {chk['detail']}")
    lines.append("-" * 72)
    supported_str = ", ".join(report["supported_profiles"]) or "none"
    lines.append(f"Supported hardware profiles: {supported_str}")
    if report["strict"] and not report["strict_passed"]:
        lines.append("STRICT MODE FAILURES:")
        for reason in report["strict_failures"]:
            lines.append(f"  - {reason}")
    return "\n".join(lines)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Diagnostic preflight check for latent-bridge environments."
    )
    parser.add_argument(
        "--profile",
        default=None,
        help="Hardware profile name from benchmarks/configs/hardware/ (default: dev_local).",
    )
    parser.add_argument(
        "--strict",
        action="store_true",
        help="Exit non-zero if any required capability for the selected profile fails.",
    )
    parser.add_argument(
        "--json",
        action="store_true",
        dest="json_output",
        help="Emit machine-readable JSON report.",
    )
    parser.add_argument(
        "--mujoco-gl",
        choices=("egl", "osmesa"),
        default=None,
        help="Explicitly override MuJoCo GL backend (osmesa requires explicit flag).",
    )
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)

    report = run_preflight(
        profile_name=args.profile,
        strict=args.strict,
        mujoco_gl=args.mujoco_gl,
    )

    if args.json_output:
        print(json.dumps(report, indent=2))
    else:
        print(_format_human_report(report))

    if args.strict and not report["strict_passed"]:
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
