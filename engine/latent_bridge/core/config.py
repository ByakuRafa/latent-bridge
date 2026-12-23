"""OS-agnostic configuration loader, path resolution, and offline-mode helpers."""

from __future__ import annotations

import os
from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import Any, Mapping, Sequence

import yaml

_TRUTHY_ENV_VALUES = frozenset({"1", "true", "yes", "on"})


def is_offline_env(environ: Mapping[str, str] | None = None) -> bool:
    """Return True if HF_HUB_OFFLINE or TRANSFORMERS_OFFLINE requests offline mode."""
    env = os.environ if environ is None else environ
    for key in ("HF_HUB_OFFLINE", "TRANSFORMERS_OFFLINE"):
        val = env.get(key, "").strip().lower()
        if val in _TRUTHY_ENV_VALUES:
            return True
    return False


def _get_env_with_legacy(
    env: Mapping[str, str],
    primary: str,
    legacy: str,
) -> str:
    val = env.get(primary, "").strip()
    if val:
        return val
    return env.get(legacy, "").strip()


def _resolve_configs_dir(project_root: Path) -> Path:
    bench_cfg = project_root / "benchmarks" / "configs"
    if bench_cfg.is_dir():
        return bench_cfg
    return project_root / "configs"


def find_repo_root(start: Path | None = None, environ: Mapping[str, str] | None = None) -> Path:
    """Locate the project root via LATENT_BRIDGE_ROOT (or legacy LATENT_A2A_ROOT)."""
    env = os.environ if environ is None else environ
    env_root = _get_env_with_legacy(env, "LATENT_BRIDGE_ROOT", "LATENT_A2A_ROOT")
    if env_root:
        return Path(env_root).expanduser().resolve()

    cursor = (start or Path(__file__)).expanduser().resolve()
    if cursor.is_file():
        cursor = cursor.parent

    for candidate in (cursor, *cursor.parents):
        has_pyproject = (candidate / "pyproject.toml").is_file()
        has_paths_yaml = (candidate / "benchmarks" / "configs" / "paths.yaml").is_file() or (
            candidate / "configs" / "paths.yaml"
        ).is_file()
        if has_pyproject or has_paths_yaml:
            return candidate

    return Path.cwd().resolve()


def _resolve_path(raw_value: str | Path, base_root: Path) -> Path:
    path = Path(raw_value).expanduser()
    if path.is_absolute():
        return path.resolve()
    return (base_root / path).resolve()


@dataclass(frozen=True)
class PathsConfig:
    """Resolved, OS-agnostic filesystem paths and offline-mode settings."""

    project_root: Path
    checkpoints_root: Path
    cache_root: Path
    outputs_root: Path
    hf_cache_root: Path | None = None
    offline_mode: bool = False

    @property
    def local_files_only(self) -> bool:
        """Whether Hugging Face / model loaders must only use local cached files."""
        return self.offline_mode or is_offline_env()

    def ensure_directories(self) -> None:
        """Create configured output/cache/checkpoint directories if missing."""
        self.checkpoints_root.mkdir(parents=True, exist_ok=True)
        self.cache_root.mkdir(parents=True, exist_ok=True)
        self.outputs_root.mkdir(parents=True, exist_ok=True)
        if self.hf_cache_root is not None:
            self.hf_cache_root.mkdir(parents=True, exist_ok=True)


@dataclass(frozen=True)
class HardwareProfile:
    """Typed hardware and precision execution profile."""

    name: str
    description: str = ""
    target_arch: str = "cpu"
    supported_compute_capabilities: tuple[str, ...] = ()
    execution_mode: str = "offline_unit"
    supported_execution_modes: tuple[str, ...] = ("offline_unit",)

    sender_model_id: str = "Qwen/Qwen3-VL-8B-Instruct"
    receiver_model_id: str = "lerobot/smolvla_base"

    sender_dtype: str = "float32"
    receiver_dtype: str = "float32"
    bridge_dtype: str = "float32"
    precision_fallback: str = "float32"
    supported_precision_fallbacks: tuple[str, ...] = ()

    attn_implementation: str = "eager"
    attn_fallback: str = "eager"
    forbidden_attn_implementations: tuple[str, ...] = ()

    sender_device_map: str = "cpu"
    receiver_device: str = "cpu"
    sender_extraction_mode: str = "hidden_states"
    supported_extraction_modes: tuple[str, ...] = ("hidden_states", "forward_hooks")

    fp16_isfinite_guard: bool = False
    min_vram_gb: float = 0.0
    enforce_legacy_36gb_gate: bool = False
    requires_cuda: bool = False
    requires_mujoco: bool = False
    mujoco_gl: str | None = None
    offline_mode: bool = False


@dataclass(frozen=True)
class RuntimeConfig:
    """Top-level configuration combining portable paths and a hardware profile."""

    paths: PathsConfig
    hardware: HardwareProfile
    extras: dict[str, Any] = field(default_factory=dict)


def _read_yaml_dict(path: Path) -> dict[str, Any]:
    if not path.is_file():
        raise FileNotFoundError(f"Configuration file not found: {path}")
    with path.open("r", encoding="utf-8") as handle:
        loaded = yaml.safe_load(handle)
    if loaded is None:
        return {}
    if not isinstance(loaded, dict):
        raise ValueError(f"Expected YAML mapping in {path}, got {type(loaded).__name__}")
    return loaded


def load_paths_config(
    paths_file: Path | str | None = None,
    *,
    root: Path | str | None = None,
    environ: Mapping[str, str] | None = None,
) -> PathsConfig:
    """Load `paths.yaml` and apply `LATENT_BRIDGE_*` (or legacy `LATENT_A2A_*`) overrides."""
    env = os.environ if environ is None else environ
    project_root = (
        Path(root).expanduser().resolve() if root is not None else find_repo_root(environ=env)
    )
    yaml_path = (
        _resolve_path(paths_file, project_root)
        if paths_file is not None
        else (_resolve_configs_dir(project_root) / "paths.yaml")
    )
    raw = _read_yaml_dict(yaml_path)

    ckpt_raw = _get_env_with_legacy(
        env, "LATENT_BRIDGE_CHECKPOINT_ROOT", "LATENT_A2A_CHECKPOINT_ROOT"
    ) or raw.get("checkpoints_root", "./checkpoints")
    cache_raw = _get_env_with_legacy(
        env, "LATENT_BRIDGE_CACHE_ROOT", "LATENT_A2A_CACHE_ROOT"
    ) or raw.get("cache_root", "./cache")
    outputs_raw = _get_env_with_legacy(
        env, "LATENT_BRIDGE_OUTPUT_ROOT", "LATENT_A2A_OUTPUT_ROOT"
    ) or raw.get("outputs_root", "./outputs")
    hf_raw = _get_env_with_legacy(
        env, "LATENT_BRIDGE_HF_CACHE_ROOT", "LATENT_A2A_HF_CACHE_ROOT"
    ) or raw.get("hf_cache_root")

    offline_flag = bool(raw.get("offline_mode", False)) or is_offline_env(env)

    return PathsConfig(
        project_root=project_root,
        checkpoints_root=_resolve_path(ckpt_raw, project_root),
        cache_root=_resolve_path(cache_raw, project_root),
        outputs_root=_resolve_path(outputs_raw, project_root),
        hf_cache_root=_resolve_path(hf_raw, project_root) if hf_raw else None,
        offline_mode=offline_flag,
    )


def list_hardware_profiles(
    hardware_dir: Path | str | None = None,
    *,
    root: Path | str | None = None,
) -> list[str]:
    """Return sorted profile names available in `benchmarks/configs/hardware/`."""
    project_root = Path(root).expanduser().resolve() if root is not None else find_repo_root()
    hw_dir = (
        Path(hardware_dir).expanduser().resolve()
        if hardware_dir is not None
        else (_resolve_configs_dir(project_root) / "hardware")
    )
    if not hw_dir.is_dir():
        return []
    return sorted(p.stem for p in hw_dir.glob("*.yaml") if p.is_file())


def load_hardware_profile(
    profile: str = "dev_local",
    *,
    hardware_dir: Path | str | None = None,
    root: Path | str | None = None,
) -> HardwareProfile:
    """Load a hardware profile YAML from `benchmarks/configs/hardware/<profile>.yaml`."""
    project_root = Path(root).expanduser().resolve() if root is not None else find_repo_root()
    hw_dir = (
        Path(hardware_dir).expanduser().resolve()
        if hardware_dir is not None
        else (_resolve_configs_dir(project_root) / "hardware")
    )
    profile_path = Path(profile)
    if profile_path.suffix in {".yaml", ".yml"} and profile_path.is_file():
        target = profile_path.resolve()
    else:
        target = hw_dir / f"{profile}.yaml"

    raw = _read_yaml_dict(target)

    return HardwareProfile(
        name=str(raw.get("name", target.stem)),
        description=str(raw.get("description", "")),
        target_arch=str(raw.get("target_arch", "cpu")),
        supported_compute_capabilities=tuple(raw.get("supported_compute_capabilities") or ()),
        execution_mode=str(raw.get("execution_mode", "offline_unit")),
        supported_execution_modes=tuple(raw.get("supported_execution_modes") or ()),
        sender_model_id=str(raw.get("sender_model_id", "Qwen/Qwen3-VL-8B-Instruct")),
        receiver_model_id=str(raw.get("receiver_model_id", "lerobot/smolvla_base")),
        sender_dtype=str(raw.get("sender_dtype", "float32")),
        receiver_dtype=str(raw.get("receiver_dtype", "float32")),
        bridge_dtype=str(raw.get("bridge_dtype", "float32")),
        precision_fallback=str(raw.get("precision_fallback", "float32")),
        supported_precision_fallbacks=tuple(raw.get("supported_precision_fallbacks") or ()),
        attn_implementation=str(raw.get("attn_implementation", "eager")),
        attn_fallback=str(raw.get("attn_fallback", "eager")),
        forbidden_attn_implementations=tuple(raw.get("forbidden_attn_implementations") or ()),
        sender_device_map=str(raw.get("sender_device_map", "cpu")),
        receiver_device=str(raw.get("receiver_device", "cpu")),
        sender_extraction_mode=str(raw.get("sender_extraction_mode", "hidden_states")),
        supported_extraction_modes=tuple(
            raw.get("supported_extraction_modes") or ("hidden_states", "forward_hooks")
        ),
        fp16_isfinite_guard=bool(raw.get("fp16_isfinite_guard", False)),
        min_vram_gb=float(raw.get("min_vram_gb", 0.0)),
        enforce_legacy_36gb_gate=bool(raw.get("enforce_legacy_36gb_gate", False)),
        requires_cuda=bool(raw.get("requires_cuda", False)),
        requires_mujoco=bool(raw.get("requires_mujoco", False)),
        mujoco_gl=raw.get("mujoco_gl"),
        offline_mode=bool(raw.get("offline_mode", False)),
    )


def _coerce_bool(val: Any) -> bool:
    if isinstance(val, bool):
        return val
    if isinstance(val, str):
        lowered = val.strip().lower()
        if lowered in _TRUTHY_ENV_VALUES:
            return True
        if lowered in {"0", "false", "no", "off"}:
            return False
    raise ValueError(f"Cannot coerce {val!r} to bool")


def apply_overrides(
    config: RuntimeConfig,
    overrides: Mapping[str, Any] | Sequence[str] | None,
) -> RuntimeConfig:
    """Apply dotted key=value overrides (from CLI or dict) onto a RuntimeConfig."""
    if not overrides:
        return config

    override_map: dict[str, Any] = {}
    if isinstance(overrides, Mapping):
        override_map.update(overrides)
    else:
        for item in overrides:
            if "=" not in item:
                raise ValueError(f"Override must be in 'key=value' format, got: {item!r}")
            key, val = item.split("=", 1)
            override_map[key.strip()] = val.strip()

    paths_updates: dict[str, Any] = {}
    hw_updates: dict[str, Any] = {}
    extras_updates: dict[str, Any] = dict(config.extras)

    for key, val in override_map.items():
        if key.startswith("paths."):
            field_name = key[len("paths.") :]
            if field_name == "offline_mode":
                paths_updates[field_name] = _coerce_bool(val)
            elif field_name in {"checkpoints_root", "cache_root", "outputs_root", "hf_cache_root"}:
                paths_updates[field_name] = (
                    None
                    if val in {None, "null", "None", ""}
                    else _resolve_path(val, config.paths.project_root)
                )
            else:
                raise KeyError(f"Unknown paths config field: {field_name!r}")
        elif key.startswith("hardware."):
            field_name = key[len("hardware.") :]
            if not hasattr(config.hardware, field_name):
                raise KeyError(f"Unknown hardware profile field: {field_name!r}")
            current = getattr(config.hardware, field_name)
            if isinstance(current, bool):
                hw_updates[field_name] = _coerce_bool(val)
            elif isinstance(current, float):
                hw_updates[field_name] = float(val)
            else:
                hw_updates[field_name] = val
        elif hasattr(config.hardware, key):
            current = getattr(config.hardware, key)
            if isinstance(current, bool):
                hw_updates[key] = _coerce_bool(val)
            elif isinstance(current, float):
                hw_updates[key] = float(val)
            else:
                hw_updates[key] = val
        else:
            extras_updates[key] = val

    new_paths = replace(config.paths, **paths_updates) if paths_updates else config.paths
    new_hw = replace(config.hardware, **hw_updates) if hw_updates else config.hardware
    return RuntimeConfig(paths=new_paths, hardware=new_hw, extras=extras_updates)


def load_config(
    profile: str = "dev_local",
    *,
    paths_file: Path | str | None = None,
    hardware_dir: Path | str | None = None,
    root: Path | str | None = None,
    overrides: Mapping[str, Any] | Sequence[str] | None = None,
    environ: Mapping[str, str] | None = None,
) -> RuntimeConfig:
    """Load paths + hardware profile, merge offline flags, and apply CLI overrides."""
    paths = load_paths_config(paths_file=paths_file, root=root, environ=environ)
    hardware = load_hardware_profile(profile=profile, hardware_dir=hardware_dir, root=root)
    if hardware.offline_mode and not paths.offline_mode:
        paths = replace(paths, offline_mode=True)
    cfg = RuntimeConfig(paths=paths, hardware=hardware)
    return apply_overrides(cfg, overrides)
