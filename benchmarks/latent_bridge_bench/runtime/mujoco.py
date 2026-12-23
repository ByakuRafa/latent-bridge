"""Strictly lazy MuJoCo/LIBERO headless renderer bootstrap (EGL / explicit OSMesa)."""

from __future__ import annotations

import importlib.util
import os
import platform
from dataclasses import dataclass
from pathlib import Path

import yaml

from latent_bridge.core.config import find_repo_root

_ALLOWED_BACKENDS = frozenset({"egl", "osmesa"})


@dataclass(frozen=True)
class MujocoProbeResult:
    """Result of lazy MuJoCo headless rendering probe."""

    status: str  # PASS, SKIPPED, UNSUPPORTED, FAIL
    backend: str | None
    mujoco_installed: bool
    libero_installed: bool
    detail: str


def configure_mujoco_gl(
    backend: str | None = "egl",
    *,
    explicit_osmesa: bool = False,
) -> str | None:
    """Set MUJOCO_GL and PYOPENGL_PLATFORM before any MuJoCo/LIBERO import.

    `osmesa` is only allowed when explicitly requested; never used as a silent fallback.
    """
    if backend is None:
        return None

    normalized = backend.strip().lower()
    if normalized not in _ALLOWED_BACKENDS:
        allowed = sorted(_ALLOWED_BACKENDS)
        raise ValueError(
            f"Unsupported MuJoCo GL backend {backend!r}; expected one of {allowed}"
        )

    if normalized == "osmesa" and not explicit_osmesa:
        raise ValueError(
            "osmesa backend requires explicit opt-in (explicit_osmesa=True); "
            "silent fallback to osmesa is disallowed."
        )

    os.environ["MUJOCO_GL"] = normalized
    os.environ["PYOPENGL_PLATFORM"] = normalized
    return normalized


def _resolve_libero_benchmark_root(fallback_dir: Path) -> Path:
    """Locate the installed ``libero/libero`` package directory without importing ``libero``."""
    spec = importlib.util.find_spec("libero")
    if spec is not None and spec.submodule_search_locations:
        pkg_root = Path(next(iter(spec.submodule_search_locations)))
        return (pkg_root / "libero").resolve()
    return (fallback_dir / "libero").resolve()


def ensure_libero_config(
    config_dir: Path | str | None = None,
    datasets_dir: Path | str | None = None,
) -> Path:
    """Ensure ``LIBERO_CONFIG_PATH/config.yaml`` exists before importing ``libero.libero``.

    Prevents ``libero.libero`` from prompting stdin interactively on first import, which hangs
    non-interactive test runs and Slurm batch jobs.
    """
    if config_dir is not None:
        resolved_config_dir = Path(config_dir).expanduser().resolve()
    else:
        env_cfg = os.environ.get("LIBERO_CONFIG_PATH", "").strip()
        if env_cfg:
            resolved_config_dir = Path(env_cfg).expanduser().resolve()
        else:
            resolved_config_dir = (find_repo_root() / "cache" / "libero").resolve()

    if datasets_dir is not None:
        resolved_datasets_dir = Path(datasets_dir).expanduser().resolve()
    else:
        resolved_datasets_dir = (resolved_config_dir / "datasets").resolve()

    resolved_config_dir.mkdir(parents=True, exist_ok=True)
    resolved_datasets_dir.mkdir(parents=True, exist_ok=True)
    os.environ["LIBERO_CONFIG_PATH"] = str(resolved_config_dir)

    config_file = resolved_config_dir / "config.yaml"
    if not config_file.is_file():
        benchmark_root = _resolve_libero_benchmark_root(resolved_config_dir)
        payload = {
            "benchmark_root": str(benchmark_root),
            "bddl_files": str(benchmark_root / "bddl_files"),
            "init_states": str(benchmark_root / "init_files"),
            "datasets": str(resolved_datasets_dir),
            "assets": str(benchmark_root / "assets"),
        }
        tmp_file = resolved_config_dir / f".config.{os.getpid()}.yaml.tmp"
        tmp_file.write_text(yaml.safe_dump(payload, sort_keys=False), encoding="utf-8")
        tmp_file.replace(config_file)

    return config_file


def probe_mujoco_headless(
    backend: str | None = "egl",
    *,
    explicit_osmesa: bool = False,
) -> MujocoProbeResult:
    """Lazily probe MuJoCo and LIBERO availability without crashing on Windows/headless hosts."""
    if backend is None:
        return MujocoProbeResult(
            status="SKIPPED",
            backend=None,
            mujoco_installed=False,
            libero_installed=False,
            detail="MuJoCo headless check skipped (no mujoco_gl configured for this profile).",
        )

    if platform.system() == "Windows" and backend.strip().lower() == "egl":
        return MujocoProbeResult(
            status="UNSUPPORTED",
            backend=backend,
            mujoco_installed=False,
            libero_installed=False,
            detail="EGL headless MuJoCo rendering is unsupported on Windows; skipped safely.",
        )

    configured = configure_mujoco_gl(backend, explicit_osmesa=explicit_osmesa)

    try:
        import mujoco  # noqa: F401
        mujoco_ok = True
    except ImportError as exc:
        return MujocoProbeResult(
            status="SKIPPED",
            backend=configured,
            mujoco_installed=False,
            libero_installed=False,
            detail=f"mujoco not installed ({exc}).",
        )
    except Exception as exc:
        return MujocoProbeResult(
            status="UNSUPPORTED",
            backend=configured,
            mujoco_installed=False,
            libero_installed=False,
            detail=f"MuJoCo failed to initialize with {configured}: {type(exc).__name__}: {exc}",
        )

    ensure_libero_config()
    try:
        import libero  # noqa: F401
        libero_ok = True
    except ImportError:
        libero_ok = False

    try:
        model = mujoco.MjModel.from_xml_string("<mujoco><worldbody/></mujoco>")
        data = mujoco.MjData(model)
        with mujoco.Renderer(model, height=32, width=32) as renderer:
            renderer.update_scene(data)
            _ = renderer.render()
        return MujocoProbeResult(
            status="PASS",
            backend=configured,
            mujoco_installed=mujoco_ok,
            libero_installed=libero_ok,
            detail=f"MuJoCo offscreen render succeeded with backend={configured}.",
        )
    except Exception as exc:
        return MujocoProbeResult(
            status="UNSUPPORTED",
            backend=configured,
            mujoco_installed=mujoco_ok,
            libero_installed=libero_ok,
            detail=f"MuJoCo offscreen render failed for {configured}: {type(exc).__name__}: {exc}",
        )
