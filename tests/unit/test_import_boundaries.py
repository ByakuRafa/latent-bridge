"""Unit tests enforcing strict import boundaries (benchmarks -> engine) and repo hygiene."""

from __future__ import annotations

import ast
import subprocess
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
ENGINE_ROOT = REPO_ROOT / "engine" / "latent_bridge"
BENCH_ROOT = REPO_ROOT / "benchmarks" / "latent_bridge_bench"
CONFIGS_ROOT = REPO_ROOT / "benchmarks" / "configs"


def test_import_latent_bridge_has_no_heavy_side_effects() -> None:
    code = (
        "import sys, latent_bridge; "
        "forbidden = ['transformers', 'lerobot', 'mujoco', 'libero', 'huggingface_hub', "
        "'latent_bridge_bench']; "
        "loaded = [m for m in forbidden if m in sys.modules]; "
        "assert not loaded, f'Heavy or benchmark modules loaded on import: {loaded}'"
    )
    proc = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, check=False)
    assert proc.returncode == 0, proc.stderr or proc.stdout


def test_engine_has_zero_benchmark_or_simulator_imports() -> None:
    forbidden_roots = {"latent_bridge_bench", "libero", "mujoco", "robosuite"}
    violations: list[str] = []
    for py_file in sorted(ENGINE_ROOT.rglob("*.py")):
        tree = ast.parse(py_file.read_text(encoding="utf-8"))
        for node in ast.walk(tree):
            if isinstance(node, ast.ImportFrom) and node.module:
                top = node.module.split(".")[0]
                if top in forbidden_roots:
                    violations.append(f"{py_file.relative_to(REPO_ROOT)} imports {node.module}")
            elif isinstance(node, ast.Import):
                for alias in node.names:
                    top = alias.name.split(".")[0]
                    if top in forbidden_roots:
                        violations.append(f"{py_file.relative_to(REPO_ROOT)} imports {alias.name}")
    assert not violations, "Engine boundary violation:\n" + "\n".join(violations)


def test_core_modules_respect_import_hierarchy() -> None:
    code = (
        "import sys; "
        "import latent_bridge.core.config, latent_bridge.core.contracts, "
        "latent_bridge.core.manifests, latent_bridge.bridges; "
        "forbidden = ['transformers', 'lerobot', 'mujoco', 'libero', 'latent_bridge_bench']; "
        "loaded = [m for m in forbidden if m in sys.modules]; "
        "assert not loaded, f'Forbidden imports in core/bridges: {loaded}'"
    )
    proc = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, check=False)
    assert proc.returncode == 0, proc.stderr or proc.stdout


def test_no_hardcoded_colab_or_personal_paths_in_code_or_configs() -> None:
    text_suffixes = {".py", ".yaml", ".yml", ".toml", ".sh"}
    for root in (ENGINE_ROOT, BENCH_ROOT, CONFIGS_ROOT, REPO_ROOT / "examples"):
        for file_path in root.rglob("*"):
            if not file_path.is_file() or file_path.suffix not in text_suffixes:
                continue
            content = file_path.read_text(encoding="utf-8")
            assert "/content/drive" not in content, f"Found /content/drive in {file_path}"
            assert "/home/rafa" not in content, f"Found /home/rafa in {file_path}"
