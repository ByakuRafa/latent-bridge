"""End-to-end experiment pipelines with lazy submodule exports."""

from __future__ import annotations

from typing import Any

_LIBERO_EXPORTS = {
    "load_experiment_yaml",
    "run_cache_sender",
    "run_eval_libero",
    "run_full_pipeline",
    "run_train_bridge",
}
_SO100_EXPORTS = {
    "run_eval_so100",
}

__all__ = sorted(_LIBERO_EXPORTS | _SO100_EXPORTS)


def __getattr__(name: str) -> Any:
    if name in _LIBERO_EXPORTS:
        from latent_bridge_bench.pipelines import libero_closed_loop

        return getattr(libero_closed_loop, name)
    if name in _SO100_EXPORTS:
        from latent_bridge_bench.pipelines import so100_offline

        return getattr(so100_offline, name)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
