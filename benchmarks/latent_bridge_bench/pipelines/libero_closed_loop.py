"""End-to-end LIBERO-Goal closed-loop pipeline (cache -> calibrate -> evaluate)."""

from __future__ import annotations

import json
import subprocess
import time
from dataclasses import asdict
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np
import torch
import yaml

from latent_bridge.agents.qwen3_sender import (
    Qwen3SenderConfig,
    Qwen3VLSender,
    build_domain_fewshot_system_prompt,
)
from latent_bridge.agents.smolvla_wrapper import (
    ProtectedSmolVLALatentWrapper,
    SmolVLAWrapperConfig,
)
from latent_bridge.bridges.hierarchical import LatentBridge, LatentBridgeConfig
from latent_bridge.core.config import RuntimeConfig, load_config
from latent_bridge.core.contracts import parse_torch_dtype
from latent_bridge.core.manifests import ArtifactManifest, CheckpointManifest, SenderCacheManifest
from latent_bridge.data.sender_cache import ShardedSenderCacheReader, ShardedSenderCacheWriter
from latent_bridge.runtime.device import detect_device_capabilities, resolve_attention_policy
from latent_bridge.training.checkpoint import (
    load_bridge_warmstart,
    load_checkpoint_validated,
    save_checkpoint_atomic,
)
from latent_bridge.training.flow_calibration import (
    AlphaGate,
    FlowCalibrationConfig,
    assert_receiver_frozen,
    calibrate_learned_null_latent,
    run_flow_calibration,
)
from latent_bridge_bench.data.libero_dataset import (
    LiberoSplitConfig,
    format_libero_paraphrase_prompt,
    format_libero_slow_prompt,
    load_libero_goal_samples,
    resolve_paraphrase_goal,
)
from latent_bridge_bench.evaluation.causal_suite import (
    CausalConditionSpec,
    CausalSuiteRunner,
    save_causal_results_json,
    save_causal_results_markdown,
)
from latent_bridge_bench.evaluation.latency import (
    CudaSynchronizedTimer,
    build_latency_summary,
    compute_latency_stats,
)
from latent_bridge_bench.evaluation.libero import (
    check_swapped_bddl_goal,
    compute_causal_switch_summary,
    extract_env_success,
    get_inner_robosuite_env,
    read_scene_probes,
    summarize_libero_rollouts,
)
from latent_bridge_bench.runtime.mujoco import configure_mujoco_gl, ensure_libero_config


def _get_git_commit(project_root: Path) -> str:
    try:
        proc = subprocess.run(
            ["git", "rev-parse", "--short", "HEAD"],
            cwd=str(project_root),
            capture_output=True,
            text=True,
            check=False,
            timeout=3,
        )
        if proc.returncode == 0 and proc.stdout.strip():
            return proc.stdout.strip()
    except Exception:
        pass
    return "unknown"


def _apply_experiment_overrides(raw: dict[str, Any], overrides: Sequence[str]) -> dict[str, Any]:
    updated = dict(raw)
    for item in overrides:
        if "=" not in item:
            raise ValueError(f"Override must be in 'key=value' format, got: {item!r}")
        dotted_key, val_str = item.split("=", 1)
        parsed_val = yaml.safe_load(val_str.strip())
        parts = [p.strip() for p in dotted_key.split(".") if p.strip()]
        cursor: dict[str, Any] = updated
        for part in parts[:-1]:
            nxt = cursor.get(part)
            if not isinstance(nxt, dict):
                nxt = {}
            else:
                nxt = dict(nxt)
            cursor[part] = nxt
            cursor = nxt
        cursor[parts[-1]] = parsed_val
    return updated


def load_experiment_yaml(
    experiment_path: Path | str,
    *,
    overrides: Sequence[str] = (),
) -> dict[str, Any]:
    """Load an experiment YAML file and apply optional key=value dot-overrides."""
    path = Path(experiment_path)
    if not path.is_file():
        raise FileNotFoundError(f"Experiment config not found: {path}")
    raw = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
    if not isinstance(raw, dict):
        raise ValueError(f"Expected YAML mapping in {path}, got {type(raw).__name__}")
    return _apply_experiment_overrides(raw, overrides) if overrides else raw


def _write_run_manifest(output_dir: Path, stage_name: str, payload: dict[str, Any]) -> Path:
    output_dir.mkdir(parents=True, exist_ok=True)
    target = output_dir / f"{stage_name}_run_manifest.json"
    tmp = target.with_suffix(".json.tmp")
    tmp.write_text(
        json.dumps(payload, indent=2, sort_keys=True, default=str) + "\n", encoding="utf-8"
    )
    tmp.replace(target)
    return target


def _build_split_config(exp: Mapping[str, Any]) -> LiberoSplitConfig:
    raw_train = exp.get("train_task_ids")
    raw_held = exp.get("held_out_task_ids", [])
    suite_name = str(exp.get("benchmark_suite") or exp.get("task_suite", "libero_goal"))
    return LiberoSplitConfig(
        dataset_id=str(exp.get("dataset_id", "lerobot/libero")),
        receiver_model_id=str(exp.get("receiver_model_id", "lerobot/smolvla_libero")),
        task_suite=suite_name,
        target_task_ids=tuple(int(t) for t in exp.get("target_task_ids", [0, 5, 7])),
        train_task_ids=tuple(int(t) for t in raw_train) if raw_train is not None else None,
        held_out_task_ids=tuple(int(t) for t in raw_held),
        train_eps_per_task=int(exp.get("train_eps_per_task", 18)),
        val_eps_per_task=int(exp.get("val_eps_per_task", 4)),
        eval_eps_per_task=int(exp.get("eval_eps_per_task", 0)),
        keyframe_fracs=tuple(
            float(f) for f in exp.get("keyframe_fracs", [0.0, 0.2, 0.4, 0.6, 0.8])
        ),
        chunk_size=int(exp.get("chunk_size", 50)),
        action_dim=int(exp.get("action_dim", 7)),
        state_dim=int(exp.get("state_dim", 8)),
    )


def _resolve_exp_early_exit_layer(exp: Mapping[str, Any]) -> int | str | None:
    raw = exp.get("early_exit_layer")
    if raw is None:
        return None
    if isinstance(raw, bool):
        raise ValueError("early_exit_layer cannot be a bool.")
    if isinstance(raw, str):
        norm = raw.strip().lower()
        if not norm or norm == "none":
            return None
        if norm == "mid":
            return "mid"
        return int(norm)
    return int(raw)


def _resolve_exp_sender_layers(exp: Mapping[str, Any]) -> tuple[int, ...] | str:
    raw = exp.get("sender_layers", exp.get("extracted_layers"))
    if isinstance(raw, str):
        if raw.strip().lower() == "auto":
            return "auto"
        raise ValueError(f"Unsupported sender_layers/extracted_layers string: {raw!r}")
    if raw is None:
        sender_id = str(exp.get("sender_model_id", "Qwen/Qwen3-VL-8B-Instruct"))
        if sender_id != "Qwen/Qwen3-VL-8B-Instruct":
            return "auto"
        return (18, 36)
    return tuple(int(x) for x in raw)


def _build_bridge_config(
    exp: Mapping[str, Any],
    *,
    d_in: int | None = None,
    num_sender_layers: int | None = None,
) -> LatentBridgeConfig:
    resolved_d_in = int(d_in if d_in is not None else exp.get("d_in", 4096))
    raw_layers = _resolve_exp_sender_layers(exp)
    if num_sender_layers is not None:
        resolved_layers_count = int(num_sender_layers)
    elif isinstance(raw_layers, tuple):
        resolved_layers_count = len(raw_layers)
    else:
        resolved_layers_count = 2
    return LatentBridgeConfig(
        d_in=resolved_d_in,
        num_latents=int(exp.get("num_latents", 32)),
        num_sender_layers=resolved_layers_count,
        bridge_type=str(exp.get("bridge_type", "cross_attention")),
        layer_mode=str(exp.get("layer_mode", "dual")),
    )


def _resolve_sender_cache_dir(
    *,
    cfg: RuntimeConfig,
    exp: Mapping[str, Any],
    exp_name: str,
    cache_dir: Path | str | None,
) -> Path:
    if cache_dir is not None:
        return Path(cache_dir)
    raw_override = exp.get("sender_cache_dir")
    if raw_override is not None and str(raw_override).strip():
        override_path = Path(str(raw_override))
        return (
            override_path
            if override_path.is_absolute()
            else (cfg.paths.project_root / override_path)
        )
    return cfg.paths.cache_root / exp_name / "sender_cache"


def _build_expected_manifest(
    *,
    artifact_cls: type[ArtifactManifest],
    cfg: RuntimeConfig,
    exp: Mapping[str, Any],
    split_fingerprint: str = "",
    extracted_layers: Sequence[int] | None = None,
    d_in: int | None = None,
) -> Any:
    caps = detect_device_capabilities()
    attn = resolve_attention_policy(cfg.hardware, caps)
    if extracted_layers is not None:
        layers_list = [int(x) for x in extracted_layers]
    else:
        raw_layers = _resolve_exp_sender_layers(exp)
        layers_list = list(raw_layers) if isinstance(raw_layers, tuple) else [18, 36]
    bridge_cfg = _build_bridge_config(
        exp,
        d_in=d_in,
        num_sender_layers=len(layers_list),
    )
    return artifact_cls(
        gpu_arch=caps.compute_capability
        if cfg.hardware.requires_cuda
        else cfg.hardware.target_arch,
        torch_version=torch.__version__,
        sender_model_id=str(exp.get("sender_model_id", cfg.hardware.sender_model_id)),
        sender_revision=str(exp.get("sender_revision", "main")),
        receiver_model_id=str(exp.get("receiver_model_id", cfg.hardware.receiver_model_id)),
        receiver_revision=str(exp.get("receiver_revision", "main")),
        sender_dtype=cfg.hardware.sender_dtype,
        receiver_dtype=cfg.hardware.receiver_dtype,
        bridge_dtype=cfg.hardware.bridge_dtype,
        attn_implementation=attn,
        extracted_layers=layers_list,
        drop_token0=bool(exp.get("drop_token0", True)),
        token0_policy=str(exp.get("token0_policy", "drop_first_valid_token")),
        bridge_config=asdict(bridge_cfg),
        git_commit=_get_git_commit(cfg.paths.project_root),
        seed=int(exp.get("calibration", {}).get("seed", 42)),
        split_fingerprint=split_fingerprint,
    )


def _normalize_prompt_text(text: str) -> str:
    return " ".join(str(text).strip().lower().split())


def pool_sender_hidden_state(sender_states: torch.Tensor) -> torch.Tensor:
    """Pool Token-0-stripped sender hidden states [L, S, d] into a unit-L2 vector [L*d]."""
    st = sender_states.detach().to(device="cpu", dtype=torch.float32)
    if st.ndim == 4:
        if st.shape[0] != 1:
            raise ValueError(f"Expected batch size 1 for 4D sender_states, got {tuple(st.shape)}")
        st = st[0]
    if st.ndim != 3:
        raise ValueError(f"Expected 3D sender_states [L, S, d], got {tuple(st.shape)}")
    # Sequence mean per layer, per-layer L2 norm so L_mid and L_last have balanced scale.
    layer_means = torch.nn.functional.normalize(st.mean(dim=1), p=2, dim=-1, eps=1e-8)
    return torch.nn.functional.normalize(layer_means.reshape(-1), p=2, dim=-1, eps=1e-8)


def pool_sender_mean_concat(
    sender_states: torch.Tensor,
    layer_indices: Sequence[int] | None = None,
) -> np.ndarray:
    """Mean-pool Token-0-stripped sender hidden states [L, S, d] per layer and concatenate."""
    st = sender_states.detach().to(device="cpu", dtype=torch.float32)
    if st.ndim == 4:
        if st.shape[0] != 1:
            raise ValueError(f"Expected batch size 1 for 4D sender_states, got {tuple(st.shape)}")
        st = st[0]
    if st.ndim != 3:
        raise ValueError(f"Expected 3D sender_states [L, S, d], got {tuple(st.shape)}")
    if layer_indices is not None:
        idxs = [int(i) for i in layer_indices]
        if not idxs or any(i < 0 or i >= st.shape[0] for i in idxs):
            raise ValueError(
                f"layer_indices={idxs} out of range for sender_states with {st.shape[0]} layers."
            )
        st = st[idxs]
    return st.mean(dim=1).reshape(-1).numpy().astype(np.float64, copy=False)


class _ScipyMultinomialLogRegPipeline:
    """Deterministic StandardScaler + L2 multinomial logistic regression (exact sklearn equiv)."""

    def __init__(self, *, C: float = 1.0, max_iter: int = 1000) -> None:
        self.C = float(C)
        self.max_iter = int(max_iter)
        self.mean_: np.ndarray | None = None
        self.scale_: np.ndarray | None = None
        self.classes_: np.ndarray | None = None
        self.coef_: np.ndarray | None = None
        self.intercept_: np.ndarray | None = None

    def fit(self, X: np.ndarray, y: np.ndarray) -> _ScipyMultinomialLogRegPipeline:
        from scipy.optimize import minimize
        from scipy.special import log_softmax

        X_f = np.asarray(X, dtype=np.float64)
        y_arr = np.asarray(y, dtype=np.int64)
        classes = np.unique(y_arr)
        n_samples, n_features = X_f.shape
        n_classes = int(classes.size)
        if n_classes < 2:
            raise ValueError(f"DiscreteTaskRouter requires >= 2 classes, got {n_classes}.")

        mean = X_f.mean(axis=0)
        std = X_f.std(axis=0)
        scale = np.where(std == 0.0, 1.0, std)
        X_std = (X_f - mean) / scale

        class_to_idx = {int(c): i for i, c in enumerate(classes)}
        y_idx = np.array([class_to_idx[int(v)] for v in y_arr], dtype=np.int64)
        Y_onehot = np.zeros((n_samples, n_classes), dtype=np.float64)
        Y_onehot[np.arange(n_samples), y_idx] = 1.0

        inv_c = 1.0 / self.C

        def _loss_and_grad(params: np.ndarray) -> tuple[float, np.ndarray]:
            W = params[: n_classes * n_features].reshape(n_classes, n_features)
            b = params[n_classes * n_features :]
            logits = X_std @ W.T + b[None, :]
            log_probs = log_softmax(logits, axis=1)
            probs = np.exp(log_probs)
            nll = -np.sum(log_probs[np.arange(n_samples), y_idx])
            loss = float(nll + 0.5 * inv_c * np.sum(W * W))
            diff = probs - Y_onehot
            grad_W = diff.T @ X_std + inv_c * W
            grad_b = diff.sum(axis=0)
            grad = np.concatenate([grad_W.reshape(-1), grad_b], axis=0)
            return loss, grad

        init_params = np.zeros(n_classes * n_features + n_classes, dtype=np.float64)
        res = minimize(
            _loss_and_grad,
            init_params,
            method="L-BFGS-B",
            jac=True,
            options={"maxiter": self.max_iter},
        )
        w_opt = res.x[: n_classes * n_features].reshape(n_classes, n_features)
        b_opt = res.x[n_classes * n_features :]
        self.mean_ = mean
        self.scale_ = scale
        self.classes_ = classes
        self.coef_ = w_opt
        self.intercept_ = b_opt
        return self

    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        from scipy.special import softmax

        assert (
            self.mean_ is not None
            and self.scale_ is not None
            and self.coef_ is not None
            and self.intercept_ is not None
        )
        X_f = np.asarray(X, dtype=np.float64)
        X_std = (X_f - self.mean_) / self.scale_
        logits = X_std @ self.coef_.T + self.intercept_[None, :]
        return softmax(logits, axis=1)


class DiscreteTaskRouter:
    """Zero-leakage 3-bit discrete 8-class linear router fitted strictly on seen train shards."""

    def __init__(
        self,
        *,
        pipeline: Any,
        classes: tuple[int, ...],
        canonical_map: dict[int, str],
        seen_task_ids: tuple[int, ...],
        held_out_task_ids: tuple[int, ...],
        layer_indices: tuple[int, ...] | None,
        C: float,
        max_iter: int,
        random_state: int,
        backend: str,
        feature_dim: int,
        num_train_records: int,
        train_accuracy: float,
    ) -> None:
        self._pipeline = pipeline
        self.classes = tuple(int(c) for c in classes)
        self.canonical_map = {int(k): str(v) for k, v in canonical_map.items()}
        self.seen_task_ids = tuple(int(t) for t in seen_task_ids)
        self.held_out_task_ids = tuple(int(t) for t in held_out_task_ids)
        self.layer_indices = (
            tuple(int(i) for i in layer_indices) if layer_indices is not None else None
        )
        self.C = float(C)
        self.max_iter = int(max_iter)
        self.random_state = int(random_state)
        self.backend = str(backend)
        self.feature_dim = int(feature_dim)
        self.num_train_records = int(num_train_records)
        self.train_accuracy = float(train_accuracy)

    @classmethod
    def fit(
        cls,
        *,
        train_records: Sequence[Mapping[str, Any]],
        seen_task_ids: Sequence[int],
        held_out_task_ids: Sequence[int],
        canonical_map: Mapping[int, str],
        held_out_canonical_texts: Sequence[str] = (),
        eval_paraphrase_texts: Sequence[str] = (),
        layer_indices: Sequence[int] | None = None,
        C: float = 1.0,
        max_iter: int = 1000,
        random_state: int = 0,
    ) -> DiscreteTaskRouter:
        """Fit a deterministic StandardScaler + LogisticRegression(C=1.0) on seen train shards.

        STRICT ANTI-LEAKAGE: raises ValueError if ANY held-out task_id, non-train split,
        held-out canonical text, or eval paraphrase enters training or canonical_map.
        """
        seen_set = {int(t) for t in seen_task_ids}
        held_set = {int(t) for t in held_out_task_ids}
        if not seen_set:
            raise ValueError("DiscreteTaskRouter requires non-empty seen_task_ids.")
        if not seen_set.isdisjoint(held_set):
            raise ValueError(
                f"Anti-leakage violation: seen_task_ids and held_out_task_ids overlap: "
                f"{sorted(seen_set & held_set)}"
            )

        cleaned_map = {int(k): str(v).strip() for k, v in canonical_map.items()}
        map_keys = set(cleaned_map.keys())
        leaked_map_keys = map_keys & held_set
        if leaked_map_keys:
            raise ValueError(
                f"Anti-leakage violation in DiscreteTaskRouter: held-out task_ids "
                f"{sorted(leaked_map_keys)} appeared in canonical_map!"
            )
        if map_keys != seen_set:
            raise ValueError(
                f"DiscreteTaskRouter canonical_map keys {sorted(map_keys)} must match "
                f"seen_task_ids {sorted(seen_set)} exactly."
            )
        if any(not txt for txt in cleaned_map.values()):
            raise ValueError("DiscreteTaskRouter canonical_map cannot contain empty strings.")

        held_norm_texts = {
            _normalize_prompt_text(t) for t in held_out_canonical_texts if str(t).strip()
        }
        eval_para_norm = {
            _normalize_prompt_text(t) for t in eval_paraphrase_texts if str(t).strip()
        }
        for tid, txt in cleaned_map.items():
            norm_txt = _normalize_prompt_text(txt)
            if norm_txt in held_norm_texts:
                raise ValueError(
                    f"Anti-leakage violation in DiscreteTaskRouter: canonical_map[{tid}] "
                    f"matches held-out canonical text {txt!r}!"
                )

        if not train_records:
            raise ValueError("DiscreteTaskRouter requires non-empty seen train_records.")

        features: list[np.ndarray] = []
        labels: list[int] = []
        present_tids: set[int] = set()
        for rec in train_records:
            tid = int(rec["task_id"])
            if tid in held_set:
                raise ValueError(
                    f"Anti-leakage violation in DiscreteTaskRouter: held-out task_id {tid} "
                    "appeared in train_records!"
                )
            if tid not in seen_set:
                raise ValueError(
                    f"Anti-leakage violation in DiscreteTaskRouter: non-seen task_id {tid} "
                    "appeared in train_records!"
                )
            rec_split = rec.get("split")
            if rec_split is None or str(rec_split) != "train":
                raise ValueError(
                    f"Anti-leakage violation in DiscreteTaskRouter: expected split 'train', "
                    f"got {rec_split!r} for task_id {tid}!"
                )
            for field_name in ("task_text", "oracle_task_text", "sender_prompt"):
                raw_val = rec.get(field_name)
                if not raw_val:
                    continue
                norm_val = _normalize_prompt_text(str(raw_val))
                for h_txt in held_norm_texts:
                    if norm_val == h_txt or h_txt in norm_val:
                        raise ValueError(
                            f"Anti-leakage violation in DiscreteTaskRouter: held-out canonical "
                            f"text {h_txt!r} found in {field_name!r}!"
                        )
                for p_txt in eval_para_norm:
                    if norm_val == p_txt or p_txt in norm_val:
                        raise ValueError(
                            f"Anti-leakage violation in DiscreteTaskRouter: eval paraphrase "
                            f"text {p_txt!r} found in {field_name!r}!"
                        )
            features.append(
                pool_sender_mean_concat(rec["sender_states"], layer_indices=layer_indices)
            )
            labels.append(tid)
            present_tids.add(tid)

        missing_tids = sorted(seen_set - present_tids)
        if missing_tids:
            raise ValueError(
                f"DiscreteTaskRouter missing train records for seen_task_ids={missing_tids}."
            )

        X = np.stack(features, axis=0)
        y = np.asarray(labels, dtype=np.int64)

        try:
            from sklearn.linear_model import LogisticRegression
            from sklearn.pipeline import Pipeline
            from sklearn.preprocessing import StandardScaler

            pipe: Any = Pipeline(
                [
                    ("scaler", StandardScaler()),
                    (
                        "clf",
                        LogisticRegression(
                            C=float(C),
                            max_iter=int(max_iter),
                            random_state=int(random_state),
                        ),
                    ),
                ]
            )
            pipe.fit(X, y)
            classes_arr = pipe.named_steps["clf"].classes_
            probs_train = pipe.predict_proba(X)
            backend = "sklearn"
        except ImportError:
            pipe = _ScipyMultinomialLogRegPipeline(C=float(C), max_iter=int(max_iter))
            pipe.fit(X, y)
            classes_arr = pipe.classes_
            probs_train = pipe.predict_proba(X)
            backend = "scipy_lbfgs"

        classes_tuple = tuple(int(c) for c in classes_arr)
        pred_train = np.array(
            [classes_tuple[int(idx)] for idx in np.argmax(probs_train, axis=1)], dtype=np.int64
        )
        train_acc = float(np.mean(pred_train == y))

        return cls(
            pipeline=pipe,
            classes=classes_tuple,
            canonical_map=cleaned_map,
            seen_task_ids=tuple(sorted(seen_set)),
            held_out_task_ids=tuple(sorted(held_set)),
            layer_indices=(
                tuple(int(i) for i in layer_indices) if layer_indices is not None else None
            ),
            C=float(C),
            max_iter=int(max_iter),
            random_state=int(random_state),
            backend=backend,
            feature_dim=int(X.shape[1]),
            num_train_records=int(X.shape[0]),
            train_accuracy=train_acc,
        )

    def predict(self, sender_states: torch.Tensor) -> dict[str, Any]:
        """Predict discrete class c in seen_task_ids (3 bits) and look up canonical_map[c]."""
        vec = pool_sender_mean_concat(sender_states, layer_indices=self.layer_indices)[None, :]
        probs_row = self._pipeline.predict_proba(vec)[0]
        best_idx = int(np.argmax(probs_row))
        pred_tid = int(self.classes[best_idx])
        confidence = float(probs_row[best_idx])
        return {
            "pred_task_id": pred_tid,
            "confidence": confidence,
            "routed_text": self.canonical_map[pred_tid],
            "probs": {
                int(c): round(float(p), 6)
                for c, p in zip(self.classes, probs_row, strict=True)
            },
        }

    def evaluate_records(self, records: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
        """Evaluate offline classification accuracy on a list of cached sender records."""
        if not records:
            return {"count": 0, "num_correct": 0, "accuracy": None}
        correct = 0
        for rec in records:
            pred = self.predict(rec["sender_states"])
            if int(pred["pred_task_id"]) == int(rec["task_id"]):
                correct += 1
        return {
            "count": len(records),
            "num_correct": correct,
            "accuracy": round(float(correct) / float(len(records)), 4),
        }

    def calibration_metadata(self) -> dict[str, Any]:
        """Serialize router fit provenance (zero held-out leakage) for results/manifest."""
        return {
            "seen_task_ids": list(self.seen_task_ids),
            "held_out_task_ids": list(self.held_out_task_ids),
            "classes": list(self.classes),
            "canonical_map": {str(k): v for k, v in sorted(self.canonical_map.items())},
            "layer_indices": list(self.layer_indices) if self.layer_indices is not None else "all",
            "C": self.C,
            "max_iter": self.max_iter,
            "random_state": self.random_state,
            "backend": self.backend,
            "feature_dim": self.feature_dim,
            "num_train_records": self.num_train_records,
            "train_accuracy": round(self.train_accuracy, 4),
        }


def compute_ood_auroc(
    in_dist_scores: Sequence[float],
    ood_scores: Sequence[float],
) -> float | None:
    """Exact rank-based AUROC where lower cosine similarity (`s_max`) indicates OOD.

    Positive class = OOD (`ood_scores`), Negative class = ID (`in_dist_scores`).
    OOD score is `-s_max`, so `s_ood < s_id` counts as a concordant pair (+1.0).
    """
    n_id = len(in_dist_scores)
    n_ood = len(ood_scores)
    if n_id == 0 or n_ood == 0:
        return None
    id_arr = np.asarray(in_dist_scores, dtype=np.float64)
    ood_arr = np.asarray(ood_scores, dtype=np.float64)
    # Pairwise comparison: ood_score < id_score => concordant (1.0), equal => tie (0.5)
    diff = id_arr[None, :] - ood_arr[:, None]  # [n_ood, n_id]
    concordant = float(np.sum(diff > 0.0) + 0.5 * np.sum(diff == 0.0))
    return round(concordant / float(n_id * n_ood), 6)


class HybridOODRouter:
    """Zero-leakage cosine-centroid OOD router fitted strictly on seen train/val shards."""

    def __init__(
        self,
        *,
        centroids: dict[int, torch.Tensor],
        global_mean: torch.Tensor,
        tau: float,
        quantile: float,
        sensitivity_thresholds: dict[str, float],
        seen_task_ids: tuple[int, ...],
        held_out_task_ids: tuple[int, ...],
        val_score_stats: dict[str, float | int],
        num_train_records: int,
        num_val_records: int,
    ) -> None:
        self.centroids = {
            int(k): v.detach().to("cpu", dtype=torch.float32) for k, v in centroids.items()
        }
        self.global_mean = global_mean.detach().to("cpu", dtype=torch.float32)
        self.task_ids_ordered = tuple(sorted(self.centroids.keys()))
        self._centroid_matrix = torch.stack(
            [self.centroids[tid] for tid in self.task_ids_ordered], dim=0
        )  # [M, D]
        self.tau = float(tau)
        self.quantile = float(quantile)
        self.sensitivity_thresholds = dict(sensitivity_thresholds)
        self.seen_task_ids = tuple(seen_task_ids)
        self.held_out_task_ids = tuple(held_out_task_ids)
        self.val_score_stats = dict(val_score_stats)
        self.num_train_records = int(num_train_records)
        self.num_val_records = int(num_val_records)

    @classmethod
    def fit(
        cls,
        *,
        train_records: Sequence[Mapping[str, Any]],
        val_records: Sequence[Mapping[str, Any]],
        seen_task_ids: Sequence[int],
        held_out_task_ids: Sequence[int],
        held_out_canonical_texts: Sequence[str] = (),
        quantile: float = 0.05,
        sensitivity_quantiles: Sequence[float] = (0.01, 0.05, 0.10),
    ) -> HybridOODRouter:
        """Fit unit-L2 per-task centroids on seen train records and calibrate tau on seen val.

        STRICT ANTI-LEAKAGE: raises ValueError if ANY held-out task_id, non-seen task_id,
        or held-out canonical text appears in `train_records` or `val_records`.
        """
        seen_set = {int(t) for t in seen_task_ids}
        held_set = {int(t) for t in held_out_task_ids}
        if not seen_set:
            raise ValueError("HybridOODRouter requires non-empty seen_task_ids.")
        if not seen_set.isdisjoint(held_set):
            raise ValueError(
                f"Anti-leakage violation: seen_task_ids and held_out_task_ids overlap: "
                f"{sorted(seen_set & held_set)}"
            )
        if not (0.0 < float(quantile) < 1.0):
            raise ValueError(f"quantile must lie in (0, 1), got {quantile}")

        held_norm_texts = {
            _normalize_prompt_text(t) for t in held_out_canonical_texts if str(t).strip()
        }

        def _assert_no_leakage(recs: Sequence[Mapping[str, Any]], expected_split: str) -> None:
            for rec in recs:
                tid = int(rec["task_id"])
                if tid in held_set:
                    raise ValueError(
                        f"Anti-leakage violation in HybridOODRouter ({expected_split}): "
                        f"held-out task_id {tid} appeared in calibration records!"
                    )
                if tid not in seen_set:
                    raise ValueError(
                        f"Anti-leakage violation in HybridOODRouter ({expected_split}): "
                        f"non-seen task_id {tid} appeared in calibration records!"
                    )
                rec_split = rec.get("split")
                if rec_split is not None and str(rec_split) != expected_split:
                    raise ValueError(
                        f"Anti-leakage violation in HybridOODRouter: expected split "
                        f"{expected_split!r}, got {rec_split!r} for task_id {tid}."
                    )
                for field_name in ("task_text", "oracle_task_text", "sender_prompt"):
                    raw_val = rec.get(field_name)
                    if not raw_val:
                        continue
                    norm_val = _normalize_prompt_text(str(raw_val))
                    for h_txt in held_norm_texts:
                        if norm_val == h_txt or h_txt in norm_val:
                            raise ValueError(
                                f"Anti-leakage violation in HybridOODRouter ({expected_split}): "
                                f"held-out canonical text {h_txt!r} found in {field_name!r}!"
                            )

        _assert_no_leakage(train_records, "train")
        _assert_no_leakage(val_records, "val")
        if not train_records:
            raise ValueError("HybridOODRouter requires non-empty seen train_records.")
        if not val_records:
            raise ValueError("HybridOODRouter requires non-empty seen val_records.")

        pooled_train: list[tuple[int, torch.Tensor]] = [
            (int(rec["task_id"]), pool_sender_hidden_state(rec["sender_states"]))
            for rec in train_records
        ]
        # Isotropic mean centering using ONLY seen training shards (removes shared prompt/scene
        # anisotropy without touching held-out data).
        global_mean = torch.stack([v for _, v in pooled_train], dim=0).mean(dim=0)

        by_task: dict[int, list[torch.Tensor]] = {tid: [] for tid in sorted(seen_set)}
        for tid, vec in pooled_train:
            centered = torch.nn.functional.normalize(vec - global_mean, p=2, dim=-1, eps=1e-8)
            by_task[tid].append(centered)

        missing = [tid for tid, vecs in by_task.items() if not vecs]
        if missing:
            raise ValueError(
                f"HybridOODRouter missing train records for seen_task_ids={missing}."
            )

        centroids: dict[int, torch.Tensor] = {}
        for tid, vecs in by_task.items():
            mean_v = torch.stack(vecs, dim=0).mean(dim=0)
            centroids[tid] = torch.nn.functional.normalize(mean_v, p=2, dim=-1, eps=1e-8)

        centroid_mat = torch.stack([centroids[tid] for tid in sorted(seen_set)], dim=0)
        val_scores: list[float] = []
        for rec in val_records:
            h_raw = pool_sender_hidden_state(rec["sender_states"])
            h_pool = torch.nn.functional.normalize(h_raw - global_mean, p=2, dim=-1, eps=1e-8)
            sims = torch.mv(centroid_mat, h_pool)
            val_scores.append(float(sims.max().item()))

        val_arr = np.asarray(val_scores, dtype=np.float64)
        tau = float(np.quantile(val_arr, float(quantile)))
        sens = {
            f"q_{float(q):.2f}": round(float(np.quantile(val_arr, float(q))), 6)
            for q in sensitivity_quantiles
        }
        val_stats: dict[str, float | int] = {
            "count": int(val_arr.size),
            "mean": round(float(np.mean(val_arr)), 6),
            "std": round(float(np.std(val_arr)), 6),
            "median": round(float(np.median(val_arr)), 6),
            "min": round(float(np.min(val_arr)), 6),
            "max": round(float(np.max(val_arr)), 6),
        }
        return cls(
            centroids=centroids,
            global_mean=global_mean,
            tau=tau,
            quantile=float(quantile),
            sensitivity_thresholds=sens,
            seen_task_ids=tuple(sorted(seen_set)),
            held_out_task_ids=tuple(sorted(held_set)),
            val_score_stats=val_stats,
            num_train_records=len(train_records),
            num_val_records=len(val_records),
        )

    def route(self, sender_states: torch.Tensor) -> dict[str, Any]:
        """Score a single t=0 sender hidden state and choose 'latent' vs 'text'."""
        h_raw = pool_sender_hidden_state(sender_states)
        h_pool = torch.nn.functional.normalize(h_raw - self.global_mean, p=2, dim=-1, eps=1e-8)
        sims = torch.mv(self._centroid_matrix, h_pool)
        best_idx = int(torch.argmax(sims).item())
        s_max = float(sims[best_idx].item())
        nearest_tid = int(self.task_ids_ordered[best_idx])
        branch = "latent" if s_max >= self.tau else "text"
        return {
            "s_max": s_max,
            "tau": self.tau,
            "nearest_task_id": nearest_tid,
            "routed_branch": branch,
        }

    def calibration_metadata(self) -> dict[str, Any]:
        """Serialize calibration metadata (zero held-out leakage) for results/manifest."""
        return {
            "tau": round(self.tau, 6),
            "quantile": self.quantile,
            "sensitivity_thresholds": dict(self.sensitivity_thresholds),
            "seen_task_ids": list(self.seen_task_ids),
            "held_out_task_ids": list(self.held_out_task_ids),
            "val_score_stats": dict(self.val_score_stats),
            "num_train_records": self.num_train_records,
            "num_val_records": self.num_val_records,
        }


def summarize_hybrid_ood_episodes(
    episodes: Sequence[Mapping[str, Any]],
    router: HybridOODRouter,
) -> dict[str, Any]:
    """Compute OOD AUROC, TPR, FPR (seen & paraphrase), quantile sensitivity, and success."""
    routed = [e for e in episodes if e.get("routed_branch") is not None]
    seen_eps = [e for e in routed if e.get("ood_true_split") == "seen"]
    held_eps = [e for e in routed if e.get("ood_true_split") == "held_out"]
    para_eps = [e for e in routed if e.get("ood_true_split") == "paraphrase"]

    seen_scores = [float(e["ood_max_cos"]) for e in seen_eps]
    held_scores = [float(e["ood_max_cos"]) for e in held_eps]
    para_scores = [float(e["ood_max_cos"]) for e in para_eps]

    def _rate(num: int, den: int) -> float | None:
        return round(float(num) / float(den), 4) if den > 0 else None

    tpr_held = _rate(sum(1 for e in held_eps if e["routed_branch"] == "text"), len(held_eps))
    fpr_seen = _rate(sum(1 for e in seen_eps if e["routed_branch"] == "text"), len(seen_eps))
    fpr_para = _rate(sum(1 for e in para_eps if e["routed_branch"] == "text"), len(para_eps))

    canonical_all = [e for e in routed if e.get("ood_true_split") in {"seen", "held_out"}]
    global_sr = _rate(sum(1 for e in canonical_all if bool(e.get("success"))), len(canonical_all))
    seen_sr = _rate(sum(1 for e in seen_eps if bool(e.get("success"))), len(seen_eps))
    held_sr = _rate(sum(1 for e in held_eps if bool(e.get("success"))), len(held_eps))
    para_sr = _rate(sum(1 for e in para_eps if bool(e.get("success"))), len(para_eps))

    offline_sens: dict[str, Any] = {}
    for q_key, tau_q in router.sensitivity_thresholds.items():
        offline_sens[q_key] = {
            "tau": tau_q,
            "tpr_held_out_to_text": _rate(
                sum(1 for s in held_scores if s < tau_q), len(held_scores)
            ),
            "fpr_seen_to_text": _rate(sum(1 for s in seen_scores if s < tau_q), len(seen_scores)),
            "fpr_paraphrase_to_text": _rate(
                sum(1 for s in para_scores if s < tau_q), len(para_scores)
            ),
        }

    return {
        "calibration": router.calibration_metadata(),
        "counts": {
            "seen": len(seen_eps),
            "held_out": len(held_eps),
            "paraphrase": len(para_eps),
            "global_0_9": len(canonical_all),
        },
        "ood_auroc_seen_vs_heldout": compute_ood_auroc(seen_scores, held_scores),
        "ood_auroc_paraphrase_vs_heldout": compute_ood_auroc(para_scores, held_scores),
        "ood_auroc_all_in_dist_vs_heldout": compute_ood_auroc(
            seen_scores + para_scores, held_scores
        ),
        "tpr_held_out_to_text": tpr_held,
        "fpr_seen_to_text": fpr_seen,
        "fpr_paraphrase_to_text": fpr_para,
        "global_0_9_success_rate": global_sr,
        "seen_0_7_success_rate": seen_sr,
        "held_out_8_9_success_rate": held_sr,
        "paraphrase_0_7_success_rate": para_sr,
        "offline_quantile_sensitivity": offline_sens,
    }


def _validate_train_paraphrases(
    *,
    train_paraphrases_by_task: Mapping[Any, Any] | None,
    held_out_task_ids: Sequence[int],
    eval_paraphrases: Mapping[Any, Any] | None = None,
    held_out_canonical_texts: Sequence[str] = (),
) -> dict[int, list[str]]:
    """Validate train paraphrases against held-out tasks and eval paraphrases (fail-closed)."""
    if not train_paraphrases_by_task:
        return {}
    held_out_set = {int(t) for t in held_out_task_ids}
    forbidden_norm: set[str] = {
        _normalize_prompt_text(txt) for txt in held_out_canonical_texts if str(txt).strip()
    }
    if eval_paraphrases:
        for txt in eval_paraphrases.values():
            if str(txt).strip():
                forbidden_norm.add(_normalize_prompt_text(str(txt)))

    cleaned: dict[int, list[str]] = {}
    for raw_tid, raw_phrases in train_paraphrases_by_task.items():
        tid = int(raw_tid)
        if tid in held_out_set:
            raise ValueError(
                f"Anti-leakage violation: held-out task_id {tid} appears in "
                "train_paraphrases_by_task."
            )
        if not isinstance(raw_phrases, (list, tuple)) or len(raw_phrases) == 0:
            raise ValueError(
                f"train_paraphrases_by_task[{tid}] must be a non-empty list of strings."
            )
        task_phrases: list[str] = []
        for phrase in raw_phrases:
            p_str = str(phrase).strip()
            if not p_str:
                raise ValueError(f"Empty training paraphrase found for task_id {tid}.")
            if _normalize_prompt_text(p_str) in forbidden_norm:
                raise ValueError(
                    f"Anti-leakage violation: training paraphrase {p_str!r} for task {tid} "
                    "overlaps with evaluation paraphrases or held-out task prompts."
                )
            task_phrases.append(p_str)
        cleaned[tid] = task_phrases
    return cleaned


def _load_cache_samples_with_extra_suites(
    exp: Mapping[str, Any],
    *,
    split_cfg: LiberoSplitConfig,
    local_files_only: bool,
) -> tuple[list[dict[str, Any]], Any, dict[str, Any]]:
    """Load primary suite samples plus optional filtered extra_train_suites."""
    from libero.libero import benchmark as libero_benchmark

    primary_samples, split_res, _ = load_libero_goal_samples(
        split_cfg, local_files_only=local_files_only
    )
    for s in primary_samples:
        s["suite"] = split_cfg.task_suite
        s["global_task_id"] = int(s["task_id"])

    suite_dict = libero_benchmark.get_benchmark_dict()
    primary_bench = suite_dict[split_cfg.task_suite]()
    held_out_canonical = [
        primary_bench.get_task(int(tid)).language for tid in split_cfg.held_out_task_ids
    ]
    held_out_norm = {_normalize_prompt_text(t) for t in held_out_canonical}

    extra_suites = [str(x) for x in (exp.get("extra_train_suites") or []) if str(x).strip()]
    extra_manifest_info: dict[str, Any] = {
        "held_out_canonical_texts": held_out_canonical,
        "extra_train_suites": {},
    }
    all_samples = list(primary_samples)

    extra_eps = int(exp.get("extra_suite_train_eps_per_task", 7))
    extra_kfs = tuple(
        float(f) for f in exp.get("extra_suite_keyframe_fracs", [0.0, 0.4, 0.8])
    )

    for suite_idx, suite_name in enumerate(extra_suites):
        if suite_name == split_cfg.task_suite:
            raise ValueError(
                f"extra_train_suites cannot repeat primary task_suite {suite_name!r}."
            )
        bench = suite_dict[suite_name]()
        kept_tids: list[int] = []
        kept_langs: dict[int, str] = {}
        filtered_out: list[dict[str, Any]] = []
        for tid in range(int(bench.n_tasks)):
            lang = str(bench.get_task(tid).language)
            if _normalize_prompt_text(lang) in held_out_norm:
                filtered_out.append({"task_id": tid, "language": lang})
                continue
            kept_tids.append(tid)
            kept_langs[tid] = lang
        if not kept_tids:
            continue

        extra_cfg = LiberoSplitConfig(
            dataset_id=split_cfg.dataset_id,
            receiver_model_id=split_cfg.receiver_model_id,
            task_suite=suite_name,
            target_task_ids=tuple(kept_tids),
            train_task_ids=tuple(kept_tids),
            held_out_task_ids=(),
            train_eps_per_task=extra_eps,
            val_eps_per_task=1,
            eval_eps_per_task=0,
            keyframe_fracs=extra_kfs,
            chunk_size=split_cfg.chunk_size,
            action_dim=split_cfg.action_dim,
            state_dim=split_cfg.state_dim,
        )
        suite_samples, _, _ = load_libero_goal_samples(
            extra_cfg, local_files_only=local_files_only
        )
        tid_offset = (suite_idx + 1) * 100
        kept_train = 0
        for s in suite_samples:
            if s["split"] != "train":
                continue
            s["suite"] = suite_name
            s["global_task_id"] = tid_offset + int(s["task_id"])
            all_samples.append(s)
            kept_train += 1
        extra_manifest_info["extra_train_suites"][suite_name] = {
            "task_id_offset": tid_offset,
            "kept_task_ids": kept_tids,
            "kept_task_languages": kept_langs,
            "filtered_out_held_out_matches": filtered_out,
            "num_train_keyframes": kept_train,
        }

    return all_samples, split_res, extra_manifest_info


def run_cache_sender(
    *,
    experiment_path: Path | str,
    hardware_profile: str = "dev_local",
    paths_file: Path | str | None = None,
    overrides: Sequence[str] = (),
    offline: bool = False,
    dry_run: bool = False,
    cache_dir: Path | str | None = None,
    shard_size: int = 64,
) -> dict[str, Any]:
    """Stage 1: Extract and shard frozen Qwen3-VL sender hidden states."""
    exp = load_experiment_yaml(experiment_path, overrides=overrides)
    cfg = load_config(
        profile=hardware_profile,
        paths_file=paths_file,
        overrides=[f"offline_mode={str(offline).lower()}"] if offline else (),
    )
    split_cfg = _build_split_config(exp)
    exp_name = str(exp.get("experiment_name", "libero_goal_v4"))
    target_cache_dir = _resolve_sender_cache_dir(
        cfg=cfg, exp=exp, exp_name=exp_name, cache_dir=cache_dir
    )
    output_dir = cfg.paths.outputs_root / exp_name

    combined_eval_paraphrases: dict[Any, Any] = {}
    combined_eval_paraphrases.update(exp.get("paraphrase_prompts") or {})
    combined_eval_paraphrases.update(exp.get("eval_paraphrases") or {})
    train_paraphrases = _validate_train_paraphrases(
        train_paraphrases_by_task=exp.get("train_paraphrases_by_task"),
        held_out_task_ids=split_cfg.held_out_task_ids,
        eval_paraphrases=combined_eval_paraphrases,
    )
    extra_suites = [str(x) for x in (exp.get("extra_train_suites") or []) if str(x).strip()]
    paraphrases_per_sample = int(exp.get("paraphrases_per_sample", 2))

    if dry_run:
        expected_manifest = _build_expected_manifest(
            artifact_cls=SenderCacheManifest, cfg=cfg, exp=exp
        )
        manifest_file = target_cache_dir / "manifest.json"
        existing_valid = False
        if manifest_file.is_file():
            SenderCacheManifest.load(manifest_file).validate_compatible(
                expected_manifest, allow_override=True
            )
            existing_valid = True
        summary = {
            "stage": "cache_sender",
            "dry_run": True,
            "experiment_name": exp_name,
            "hardware_profile": cfg.hardware.name,
            "execution_mode": cfg.hardware.execution_mode,
            "cache_dir": str(target_cache_dir),
            "existing_manifest_found": existing_valid,
            "target_task_ids": list(split_cfg.target_task_ids),
            "train_paraphrase_tasks": sorted(train_paraphrases.keys()),
            "paraphrases_per_sample": paraphrases_per_sample if train_paraphrases else 0,
            "extra_train_suites": extra_suites,
            "offline": bool(offline or cfg.paths.local_files_only),
        }
        _write_run_manifest(output_dir, "cache_sender_dry_run", summary)
        return summary

    local_only = bool(offline or cfg.paths.local_files_only)
    samples, split_res, extra_manifest_info = _load_cache_samples_with_extra_suites(
        exp, split_cfg=split_cfg, local_files_only=local_only
    )
    _validate_train_paraphrases(
        train_paraphrases_by_task=train_paraphrases,
        held_out_task_ids=split_cfg.held_out_task_ids,
        eval_paraphrases=combined_eval_paraphrases,
        held_out_canonical_texts=extra_manifest_info["held_out_canonical_texts"],
    )
    sender_model_id = str(exp.get("sender_model_id", cfg.hardware.sender_model_id))
    sender_layers_spec = _resolve_exp_sender_layers(exp)
    sender_cfg = Qwen3SenderConfig.from_hardware_profile(
        cfg.hardware,
        model_id=sender_model_id,
        local_files_only=local_only,
        selected_layers=sender_layers_spec,  # type: ignore[arg-type]
        token0_policy=str(exp.get("token0_policy", "drop_first_valid_token")),  # type: ignore[arg-type]
    )
    sender = Qwen3VLSender(sender_cfg).load()
    resolved_layers = list(sender.selected_layers)
    resolved_d_in = int(sender.hidden_size)
    expected_manifest = _build_expected_manifest(
        artifact_cls=SenderCacheManifest,
        cfg=cfg,
        exp=exp,
        split_fingerprint=split_res.split_fingerprint,
        extracted_layers=resolved_layers,
        d_in=resolved_d_in,
    )
    writer = ShardedSenderCacheWriter(
        target_cache_dir, expected_manifest, shard_size=shard_size, resume=True
    )

    cache_jobs: list[tuple[dict[str, Any], str, str, bool]] = []
    for s in samples:
        canon_prompt = format_libero_slow_prompt(s["task_text"])
        cache_jobs.append((s, str(s["uid"]), canon_prompt, False))
        if (
            s["split"] == "train"
            and s.get("suite") == split_cfg.task_suite
            and int(s["task_id"]) in train_paraphrases
            and paraphrases_per_sample > 0
        ):
            p_list = train_paraphrases[int(s["task_id"])]
            k_pick = min(paraphrases_per_sample, len(p_list))
            offset = (int(s["episode_id"]) * 7 + int(s["frame_idx"])) % len(p_list)
            for j in range(k_pick):
                p_idx = (offset + j) % len(p_list)
                p_goal = p_list[p_idx]
                cache_jobs.append(
                    (s, f"{s['uid']}__p{p_idx}", format_libero_slow_prompt(p_goal), True)
                )

    pending = [job for job in cache_jobs if job[1] not in writer.seen_uids]
    for s, rec_uid, prompt_str, is_para in pending:
        res = sender.extract_prefill(
            images_per_sample=[[s["agentview"]]],
            prompts=[prompt_str],
            output_device="cpu",
        )
        writer.add_record(
            {
                "uid": rec_uid,
                "sample_uid": s["uid"],
                "suite": s.get("suite", split_cfg.task_suite),
                "split": s["split"],
                "task_id": int(s.get("global_task_id", s["task_id"])),
                "suite_task_id": int(s["task_id"]),
                "task_text": s["task_text"],
                "oracle_task_text": s["task_text"],
                "sender_prompt": prompt_str,
                "is_paraphrase": is_para,
                "episode_id": s["episode_id"],
                "frame_idx": s["frame_idx"],
                "state_norm": s["state_norm"],
                "action_chunk": s["action_chunk"],
                "action_chunk_norm": s["action_chunk_norm"],
                "action_is_pad": s["action_is_pad"],
                "sender_states": res.per_sample_states[0],
            }
        )

    final_manifest = writer.finalize()
    primary_tasks = {
        int(tid): str(
            next(
                (
                    s["task_text"]
                    for s in samples
                    if s.get("suite") == split_cfg.task_suite and int(s["task_id"]) == int(tid)
                ),
                "",
            )
        )
        for tid in split_cfg.effective_train_task_ids
    }
    summary = {
        "stage": "cache_sender",
        "dry_run": False,
        "experiment_name": exp_name,
        "cache_dir": str(target_cache_dir),
        "num_shards": final_manifest.num_shards,
        "num_samples": final_manifest.num_samples,
        "split_fingerprint": split_res.split_fingerprint,
        "primary_train_tasks": primary_tasks,
        "train_paraphrase_tasks": sorted(train_paraphrases.keys()),
        "paraphrases_per_sample": paraphrases_per_sample if train_paraphrases else 0,
        "extra_train_suites_info": extra_manifest_info["extra_train_suites"],
        "held_out_canonical_texts": extra_manifest_info["held_out_canonical_texts"],
    }
    _write_run_manifest(output_dir, "cache_sender", summary)
    return summary


def run_train_bridge(
    *,
    experiment_path: Path | str,
    hardware_profile: str = "dev_local",
    paths_file: Path | str | None = None,
    overrides: Sequence[str] = (),
    offline: bool = False,
    dry_run: bool = False,
    cache_dir: Path | str | None = None,
    checkpoint_path: Path | str | None = None,
) -> dict[str, Any]:
    """Stage 2: Calibrate LatentBridge against frozen SmolVLA using sharded sender cache."""
    exp = load_experiment_yaml(experiment_path, overrides=overrides)
    cfg = load_config(
        profile=hardware_profile,
        paths_file=paths_file,
        overrides=[f"offline_mode={str(offline).lower()}"] if offline else (),
    )
    exp_name = str(exp.get("experiment_name", "libero_goal_v4"))
    target_cache_dir = _resolve_sender_cache_dir(
        cfg=cfg, exp=exp, exp_name=exp_name, cache_dir=cache_dir
    )
    if checkpoint_path is not None:
        target_ckpt = Path(checkpoint_path)
    elif exp.get("checkpoint_path") is not None and str(exp.get("checkpoint_path")).strip():
        raw_ckpt = Path(str(exp["checkpoint_path"]))
        target_ckpt = raw_ckpt if raw_ckpt.is_absolute() else (cfg.paths.project_root / raw_ckpt)
    else:
        target_ckpt = cfg.paths.checkpoints_root / exp_name / "best_bridge_libero_goal.pt"
    output_dir = cfg.paths.outputs_root / exp_name
    cal_raw = exp.get("calibration", {})
    cal_cfg = FlowCalibrationConfig(
        epochs=int(cal_raw.get("epochs", 16)),
        bridge_lr=float(cal_raw.get("bridge_lr", 8e-5)),
        alpha_lr=float(cal_raw.get("alpha_lr", 2e-3)),
        weight_decay=float(cal_raw.get("weight_decay", 1e-2)),
        grad_clip_norm=float(cal_raw.get("grad_clip_norm", 1.0)),
        alpha_min=float(cal_raw.get("alpha_min", 0.15)),
        alpha_max=float(cal_raw.get("alpha_max", 0.85)),
        alpha_init=float(cal_raw.get("alpha_init", 0.35)),
        margin_target=float(cal_raw.get("margin_target", 0.35)),
        floor_margin=float(cal_raw.get("floor_margin", 0.05)),
        weight_margin=float(
            cal_raw.get("weight_margin", cal_raw.get("margin_weight", 1.0))
        ),
        weight_floor=float(cal_raw.get("weight_floor", 0.5)),
        weight_ortho=float(
            cal_raw.get("weight_ortho", cal_raw.get("ortho_weight", 0.25))
        ),
        weight_l16_anchor=float(cal_raw.get("weight_l16_anchor", 0.05)),
        oracle_distill_weight=float(cal_raw.get("oracle_distill_weight", 0.0)),
        vlm_repr_distill_weight=float(cal_raw.get("vlm_repr_distill_weight", 0.0)),
        geometry_preserve_weight=float(cal_raw.get("geometry_preserve_weight", 0.0)),
        sender_noise_std=float(cal_raw.get("sender_noise_std", 0.0)),
        balanced_task_sampling=bool(cal_raw.get("balanced_task_sampling", False)),
        grad_accum_steps=int(cal_raw.get("grad_accum_steps", 1)),
        eval_every_epochs=int(cal_raw.get("eval_every_epochs", 2)),
        seed=int(cal_raw.get("seed", 42)),
    )
    pairs_per_mb = int(cal_raw.get("pairs_per_mb", 2))

    if dry_run:
        summary = {
            "stage": "train_bridge",
            "dry_run": True,
            "experiment_name": exp_name,
            "hardware_profile": cfg.hardware.name,
            "cache_dir": str(target_cache_dir),
            "checkpoint_path": str(target_ckpt),
            "calibration_config": asdict(cal_cfg),
            "bridge_config": asdict(_build_bridge_config(exp)),
            "sender_model_id": str(exp.get("sender_model_id", cfg.hardware.sender_model_id)),
            "sender_layers": _resolve_exp_sender_layers(exp),
            "offline": bool(offline or cfg.paths.local_files_only),
        }
        _write_run_manifest(output_dir, "train_bridge_dry_run", summary)
        return summary

    raw_layers_spec = _resolve_exp_sender_layers(exp)
    cache_manifest_path = target_cache_dir / "manifest.json"
    resolved_cache_layers: list[int] | None = (
        list(raw_layers_spec) if isinstance(raw_layers_spec, tuple) else None
    )
    inferred_d_in: int | None = int(exp["d_in"]) if exp.get("d_in") is not None else None
    if cache_manifest_path.is_file():
        peek_manifest = SenderCacheManifest.load(cache_manifest_path)
        if resolved_cache_layers is None:
            resolved_cache_layers = [int(x) for x in peek_manifest.extracted_layers]
        if inferred_d_in is None and isinstance(peek_manifest.bridge_config, dict):
            raw_d_in = peek_manifest.bridge_config.get("d_in")
            if raw_d_in is not None:
                inferred_d_in = int(raw_d_in)

    expected_cache_manifest = _build_expected_manifest(
        artifact_cls=SenderCacheManifest,
        cfg=cfg,
        exp=exp,
        extracted_layers=resolved_cache_layers,
        d_in=inferred_d_in,
    )
    reader = ShardedSenderCacheReader(target_cache_dir, expected_manifest=expected_cache_manifest)
    by_split = reader.load_by_split()
    train_records = by_split.get("train", [])
    val_records = by_split.get("val", [])
    if train_records:
        inferred_d_in = int(train_records[0]["sender_states"].shape[-1])
        inferred_num_layers = int(train_records[0]["sender_states"].shape[0])
    else:
        inferred_num_layers = len(reader.manifest.extracted_layers)

    from lerobot.policies.smolvla.modeling_smolvla import SmolVLAPolicy

    local_only = bool(offline or cfg.paths.local_files_only)
    receiver_id = str(exp.get("receiver_model_id", cfg.hardware.receiver_model_id))
    policy = SmolVLAPolicy.from_pretrained(receiver_id, local_files_only=local_only)
    policy.eval()
    policy.requires_grad_(False)
    assert_receiver_frozen(policy)

    dev = torch.device(cfg.hardware.receiver_device)
    policy.to(device=dev, dtype=parse_torch_dtype(cfg.hardware.receiver_dtype))
    wrapper = ProtectedSmolVLALatentWrapper(
        policy,
        SmolVLAWrapperConfig(
            scale_latents_by_sqrt_d=True,
            receiver_dtype=cfg.hardware.receiver_dtype,
        ),
    )

    ambig_prompt = str(exp.get("ambiguous_prompt", "\n"))
    split_cfg = _build_split_config(exp)
    from latent_bridge_bench.data.libero_dataset import _load_libero_norm_stats

    state_mean, state_std, _, _ = _load_libero_norm_stats(
        receiver_id,
        state_dim=split_cfg.state_dim,
        action_dim=split_cfg.action_dim,
        local_files_only=local_only,
    )
    all_records = train_records + val_records
    needs_oracle_distill = (
        cal_cfg.oracle_distill_weight > 0.0 or cal_cfg.vlm_repr_distill_weight > 0.0
    )
    needs_oracle_cache = needs_oracle_distill and any(
        "oracle_vl_cache" not in r for r in all_records
    )
    if any("vl_cache" not in r for r in all_records) or needs_oracle_cache:
        if exp.get("extra_train_suites"):
            samples, _, _ = _load_cache_samples_with_extra_suites(
                exp, split_cfg=split_cfg, local_files_only=local_only
            )
        else:
            samples, _, _ = load_libero_goal_samples(split_cfg, local_files_only=local_only)
        sample_by_uid = {s["uid"]: s for s in samples}
        train_uids = {r["uid"] for r in train_records}
        vl_cache_by_sample: dict[str, dict[str, Any]] = {}
        oracle_vl_cache_by_sample: dict[str, dict[str, Any]] = {}
        l16_by_sample: dict[str, tuple[torch.Tensor, torch.Tensor, torch.Tensor]] = {}
        with torch.no_grad():
            for idx, r in enumerate(all_records):
                sample_uid = str(r.get("sample_uid") or r["uid"])
                s = sample_by_uid[sample_uid]
                cams = {
                    "observation.images.camera1": s["agentview"],
                    "observation.images.camera2": s["wrist"],
                }
                if "vl_cache" not in r:
                    if sample_uid not in vl_cache_by_sample:
                        vl_cache_by_sample[sample_uid] = wrapper.precompute_frozen_vl_prefix(
                            cameras=cams,
                            raw_state=s["raw_state"],
                            task_text=ambig_prompt,
                            state_mean=state_mean,
                            state_std=state_std,
                        )
                    r["vl_cache"] = vl_cache_by_sample[sample_uid]
                oracle_text = str(r.get("oracle_task_text") or r["task_text"])
                if needs_oracle_distill and "oracle_vl_cache" not in r:
                    if sample_uid not in oracle_vl_cache_by_sample:
                        oracle_vl_cache_by_sample[sample_uid] = wrapper.precompute_frozen_vl_prefix(
                            cameras=cams,
                            raw_state=s["raw_state"],
                            task_text=oracle_text,
                            state_mean=state_mean,
                            state_std=state_std,
                        )
                    r["oracle_vl_cache"] = oracle_vl_cache_by_sample[sample_uid]
                if r["uid"] in train_uids and "target_l16" not in r:
                    if sample_uid not in l16_by_sample:
                        g_pr = torch.Generator(device="cpu").manual_seed(42 + 9000 + idx)
                        x_pr = torch.randn(
                            (1, wrapper.chunk_size, wrapper.max_action_dim),
                            generator=g_pr,
                            dtype=torch.float32,
                        )
                        t_pr = torch.full((1,), 0.5, dtype=torch.float32)
                        t_l16 = wrapper.extract_layer16_expert_features(
                            cameras=cams,
                            raw_state=s["raw_state"],
                            task_text=oracle_text,
                            z_latent=None,
                            alpha=0.0,
                            state_mean=state_mean,
                            state_std=state_std,
                            x_probe=x_pr,
                            t_probe=t_pr,
                        )
                        l16_by_sample[sample_uid] = (
                            x_pr.squeeze(0),
                            t_pr.squeeze(0),
                            t_l16.squeeze(0).detach().cpu(),
                        )
                    xp_s, tp_s, tl16_s = l16_by_sample[sample_uid]
                    r["x_probe"] = xp_s
                    r["t_probe"] = tp_s
                    r["target_l16"] = tl16_s

    bridge_cfg = _build_bridge_config(
        exp, d_in=inferred_d_in, num_sender_layers=inferred_num_layers
    )
    bridge = LatentBridge(bridge_cfg)
    warmstart_name = exp.get("warmstart_checkpoint")
    if warmstart_name is not None and str(warmstart_name).strip():
        ws_path = cfg.paths.checkpoints_root / str(warmstart_name)
        if not ws_path.is_file():
            raise FileNotFoundError(
                f"Configured warmstart_checkpoint not found: {ws_path}"
            )
        load_bridge_warmstart(ws_path, bridge, map_location="cpu")

    ckpt_manifest = _build_expected_manifest(
        artifact_cls=CheckpointManifest,
        cfg=cfg,
        exp=exp,
        split_fingerprint=reader.manifest.split_fingerprint,
        extracted_layers=list(reader.manifest.extracted_layers),
        d_in=bridge_cfg.d_in,
    )
    cal_result = run_flow_calibration(
        bridge=bridge,
        receiver_wrapper=wrapper,
        train_records=train_records,
        val_records=val_records,
        config=cal_cfg,
        manifest=ckpt_manifest,
        checkpoint_path=target_ckpt,
        alpha_gate=AlphaGate(
            alpha_min=cal_cfg.alpha_min,
            alpha_max=cal_cfg.alpha_max,
            alpha_init=cal_cfg.alpha_init,
        ),
        pairs_per_mb=pairs_per_mb,
        device=dev,
    )
    saved_ckpt_path = cal_result.checkpoint_path or target_ckpt
    best_ckpt_res = load_checkpoint_validated(
        saved_ckpt_path,
        bridge=bridge,
        expected_manifest=ckpt_manifest,
        map_location=dev,
    )
    bridge.eval()
    bridge.requires_grad_(False)
    learned_null_z = calibrate_learned_null_latent(
        bridge=bridge,
        receiver_wrapper=wrapper,
        records=train_records,
        alpha=cal_result.alpha_calibrated,
        num_steps=int(cal_raw.get("learned_null_steps", 20)),
        lr=float(cal_raw.get("learned_null_lr", 1e-2)),
        seed=cal_cfg.seed,
        device=dev,
    )
    save_checkpoint_atomic(
        saved_ckpt_path,
        bridge=bridge,
        manifest=ckpt_manifest,
        global_step=best_ckpt_res.global_step,
        epoch=best_ckpt_res.epoch,
        best_metric=best_ckpt_res.best_metric,
        alpha=best_ckpt_res.alpha,
        alpha_logit=best_ckpt_res.alpha_logit,
        extra={
            **(best_ckpt_res.extra or {}),
            "learned_null_z": learned_null_z.detach().cpu(),
        },
    )
    best_hist = next(
        (h for h in cal_result.history if h.get("epoch") == cal_result.best_epoch),
        cal_result.history[-1] if cal_result.history else {},
    )
    summary = {
        "stage": "train_bridge",
        "dry_run": False,
        "experiment_name": exp_name,
        "best_epoch": cal_result.best_epoch,
        "best_val_score": cal_result.best_val_score,
        "val_fm_matched": best_hist.get("val_fm_matched"),
        "val_fm_swapped": best_hist.get("val_fm_swapped"),
        "val_z_cos_pool": best_hist.get("val_z_cos_pool"),
        "val_oracle_distill_mse": best_hist.get("val_oracle_distill_mse"),
        "tr_oracle_distill_mse": best_hist.get("tr_oracle_distill_mse"),
        "val_vlm_repr_distill_mse": best_hist.get("val_vlm_repr_distill_mse"),
        "tr_vlm_repr_distill_mse": best_hist.get("tr_vlm_repr_distill_mse"),
        "tr_geometry_preserve": best_hist.get("tr_geometry_preserve"),
        "bridge_type": bridge_cfg.bridge_type,
        "layer_mode": bridge_cfg.layer_mode,
        "d_in": bridge_cfg.d_in,
        "alpha_calibrated": cal_result.alpha_calibrated,
        "global_step": cal_result.global_step,
        "checkpoint_path": str(cal_result.checkpoint_path),
    }
    _write_run_manifest(output_dir, "train_bridge", summary)
    return summary


def run_eval_libero(
    *,
    experiment_path: Path | str,
    hardware_profile: str = "dev_local",
    paths_file: Path | str | None = None,
    checkpoint_path: Path | str | None = None,
    overrides: Sequence[str] = (),
    offline: bool = False,
    dry_run: bool = False,
    synthetic_rollout_fn: Any | None = None,
) -> dict[str, Any]:
    """Stage 3: Closed-loop LIBERO-Goal causal eval with synchronized latency & fixed probe."""
    exp = load_experiment_yaml(experiment_path, overrides=overrides)
    cfg = load_config(
        profile=hardware_profile,
        paths_file=paths_file,
        overrides=[f"offline_mode={str(offline).lower()}"] if offline else (),
    )
    exp_name = str(exp.get("experiment_name", "libero_goal_v4"))
    output_dir = cfg.paths.outputs_root / exp_name
    if checkpoint_path is not None:
        target_ckpt = Path(checkpoint_path)
    elif exp.get("checkpoint_path") is not None and str(exp.get("checkpoint_path")).strip():
        raw_ckpt = Path(str(exp["checkpoint_path"]))
        target_ckpt = raw_ckpt if raw_ckpt.is_absolute() else (cfg.paths.project_root / raw_ckpt)
    else:
        target_ckpt = cfg.paths.checkpoints_root / exp_name / "best_bridge_libero_goal.pt"
    conditions = [CausalConditionSpec.from_dict(c) for c in exp.get("causal_conditions", [])]
    split_cfg = _build_split_config(exp)
    task_ids = list(split_cfg.target_task_ids)
    train_task_ids = list(split_cfg.effective_train_task_ids)
    held_out_task_ids = list(split_cfg.held_out_task_ids)
    eval_seeds = [int(s) for s in exp.get("eval_seeds", [0, 1, 2])]
    early_exit_layer = _resolve_exp_early_exit_layer(exp)
    needs_bridge = any(c.use_bridge for c in conditions)
    needs_ood_router = any(
        c.prompt_mode in {"hybrid_ood_router", "hybrid_ood_router_paraphrase"} for c in conditions
    )
    needs_discrete_router = any(
        c.prompt_mode in {"discrete_router_canonical", "discrete_router_paraphrase"}
        for c in conditions
    )
    needs_fewshot_text = any(
        c.prompt_mode in {"text_comm_fewshot", "text_comm_fewshot_paraphrase"} for c in conditions
    )
    text_comm_mode = str(exp.get("text_comm_mode", "goal_aligned"))
    if text_comm_mode not in {"goal_aligned", "domain_fewshot"}:
        raise ValueError(
            f"Unsupported text_comm_mode={text_comm_mode!r}; "
            "expected 'goal_aligned' or 'domain_fewshot'."
        )
    text_comm_max_new_tokens = (
        int(exp["text_comm_max_new_tokens"])
        if exp.get("text_comm_max_new_tokens") is not None
        else None
    )
    text_comm_max_words = (
        int(exp["text_comm_max_words"]) if exp.get("text_comm_max_words") is not None else None
    )
    if (needs_ood_router or needs_fewshot_text) and early_exit_layer is not None:
        raise ValueError(
            "hybrid_ood_router / text_comm_fewshot requires full sender depth for text generation; "
            "cannot combine with early_exit_layer truncation."
        )

    if dry_run:
        caps = detect_device_capabilities()
        summary = {
            "stage": "eval_libero",
            "dry_run": True,
            "experiment_name": exp_name,
            "task_suite": split_cfg.task_suite,
            "hardware_profile": cfg.hardware.name,
            "execution_mode": cfg.hardware.execution_mode,
            "gpu_arch": caps.compute_capability,
            "checkpoint_path": str(target_ckpt) if needs_bridge else None,
            "needs_bridge": needs_bridge,
            "target_task_ids": task_ids,
            "train_task_ids": train_task_ids,
            "held_out_task_ids": held_out_task_ids,
            "paraphrase_tasks_configured": sorted(
                int(k) for k in (exp.get("paraphrase_prompts") or {}).keys()
            ),
            "eval_seeds": eval_seeds,
            "conditions": [c.name for c in conditions],
            "early_exit_layer": early_exit_layer,
            "needs_ood_router": needs_ood_router,
            "needs_discrete_router": needs_discrete_router,
            "needs_fewshot_text": needs_fewshot_text,
            "text_comm_mode": text_comm_mode,
            "text_comm_max_new_tokens": text_comm_max_new_tokens,
            "text_comm_max_words": text_comm_max_words,
            "ood_router_quantile": float(exp.get("ood_router_quantile", 0.05))
            if needs_ood_router
            else None,
            "sender_cache_dir": str(
                _resolve_sender_cache_dir(cfg=cfg, exp=exp, exp_name=exp_name, cache_dir=None)
            )
            if (needs_ood_router or needs_discrete_router)
            else None,
            "mujoco_gl": exp.get("mujoco_gl", cfg.hardware.mujoco_gl),
            "flip_images": bool(exp.get("flip_images", True)),
            "offline": bool(offline or cfg.paths.local_files_only),
        }
        _write_run_manifest(output_dir, "eval_libero_dry_run", summary)
        return summary

    if synthetic_rollout_fn is not None:
        runner = CausalSuiteRunner(conditions)
        results = runner.run(
            lambda cond: synthetic_rollout_fn(cond, task_ids, eval_seeds),
            summarize_fn=summarize_libero_rollouts,
            metadata={"experiment_name": exp_name, "mode": "synthetic"},
        )
        json_path = save_causal_results_json(
            results, output_dir / "results" / "closed_loop_results.json"
        )
        md_path = save_causal_results_markdown(
            results, output_dir / "results" / "closed_loop_results.md"
        )
        summary = {
            "stage": "eval_libero",
            "dry_run": False,
            "experiment_name": exp_name,
            "results_json": str(json_path),
            "results_markdown": str(md_path),
            "total_episodes": results["total_episodes"],
            "overall_probe_coverage": results["overall_probe_coverage"],
        }
        _write_run_manifest(output_dir, "eval_libero", summary)
        return summary

    configure_mujoco_gl(str(exp.get("mujoco_gl", cfg.hardware.mujoco_gl or "egl")))
    ensure_libero_config(
        config_dir=cfg.paths.cache_root / "libero",
        datasets_dir=cfg.paths.cache_root / "libero" / "datasets",
    )
    from lerobot.envs.configs import LiberoEnvConfig
    from lerobot.envs.factory import make_env
    from lerobot.policies.smolvla.modeling_smolvla import SmolVLAPolicy
    from libero.libero import benchmark as libero_benchmark

    local_only = bool(offline or cfg.paths.local_files_only)
    receiver_id = str(exp.get("receiver_model_id", cfg.hardware.receiver_model_id))
    policy = SmolVLAPolicy.from_pretrained(receiver_id, local_files_only=local_only)
    policy.eval()
    policy.requires_grad_(False)
    assert_receiver_frozen(policy)

    dev = torch.device(cfg.hardware.receiver_device)
    policy.to(device=dev, dtype=parse_torch_dtype(cfg.hardware.receiver_dtype))
    wrapper = ProtectedSmolVLALatentWrapper(
        policy,
        SmolVLAWrapperConfig(
            scale_latents_by_sqrt_d=True,
            receiver_dtype=cfg.hardware.receiver_dtype,
        ),
    )

    sender: Qwen3VLSender | None = None
    needs_sender = any(
        (c.use_bridge and c.prompt_mode not in {"learned_null", "norm_matched_noise"})
        or c.prompt_mode
        in {
            "text_cot",
            "text_comm_fewshot",
            "text_comm_fewshot_paraphrase",
            "hybrid_ood_router",
            "hybrid_ood_router_paraphrase",
            "discrete_router_canonical",
            "discrete_router_paraphrase",
        }
        for c in conditions
    )
    sender_model_id = str(exp.get("sender_model_id", cfg.hardware.sender_model_id))
    sender_layers_spec = _resolve_exp_sender_layers(exp)
    if needs_sender:
        sender_cfg = Qwen3SenderConfig.from_hardware_profile(
            cfg.hardware,
            model_id=sender_model_id,
            local_files_only=local_only,
            selected_layers=sender_layers_spec,  # type: ignore[arg-type]
            token0_policy=str(exp.get("token0_policy", "drop_first_valid_token")),  # type: ignore[arg-type]
            early_exit_layer=early_exit_layer,  # type: ignore[arg-type]
            text_comm_mode=text_comm_mode,  # type: ignore[arg-type]
            text_comm_max_new_tokens=text_comm_max_new_tokens,
        )
        sender = Qwen3VLSender(sender_cfg).load()

    resolved_eval_layers: list[int] | None = (
        list(sender.selected_layers)
        if sender is not None
        else (list(sender_layers_spec) if isinstance(sender_layers_spec, tuple) else None)
    )
    resolved_eval_d_in: int | None = (
        int(sender.hidden_size)
        if sender is not None
        else (int(exp["d_in"]) if exp.get("d_in") is not None else None)
    )
    eval_bridge_cfg: LatentBridgeConfig | None = None
    bridge: LatentBridge | None = None
    ckpt_res: Any | None = None
    alpha_calibrated = 0.0
    gamma_scale = 0.0
    if needs_bridge:
        ckpt_sidecar = target_ckpt.with_suffix(target_ckpt.suffix + ".manifest.json")
        bridge_num_layers: int | None = (
            len(resolved_eval_layers) if resolved_eval_layers is not None else None
        )
        if ckpt_sidecar.is_file():
            peek_ckpt_manifest = CheckpointManifest.load(ckpt_sidecar)
            ckpt_layers = [int(x) for x in peek_ckpt_manifest.extracted_layers]
            if isinstance(peek_ckpt_manifest.bridge_config, dict):
                raw_d_in = peek_ckpt_manifest.bridge_config.get("d_in")
                if resolved_eval_d_in is None and raw_d_in is not None:
                    resolved_eval_d_in = int(raw_d_in)
                raw_num_l = peek_ckpt_manifest.bridge_config.get("num_sender_layers")
                if raw_num_l is not None:
                    bridge_num_layers = int(raw_num_l)
            if early_exit_layer is not None and sender is not None:
                exit_idx = sender.early_exit_layer_resolved
                if ckpt_layers and exit_idx is not None and ckpt_layers[0] != exit_idx:
                    raise ValueError(
                        f"Early-exit layer mismatch: sender truncated at layer {exit_idx}, "
                        f"but checkpoint expects layer0={ckpt_layers[0]} "
                        f"(extracted_layers={ckpt_layers})."
                    )
                resolved_eval_layers = list(sender.selected_layers)
                if bridge_num_layers is None or bridge_num_layers == 1:
                    bridge_num_layers = len(ckpt_layers)
            elif resolved_eval_layers is None:
                resolved_eval_layers = ckpt_layers
                if bridge_num_layers is None:
                    bridge_num_layers = len(ckpt_layers)

        eval_bridge_cfg = _build_bridge_config(
            exp,
            d_in=resolved_eval_d_in,
            num_sender_layers=bridge_num_layers,
        )
        if (
            sender is not None
            and len(sender.selected_layers) == 1
            and eval_bridge_cfg.num_sender_layers > 1
            and eval_bridge_cfg.layer_mode != "layer0_only"
        ):
            raise ValueError(
                "Physical early-exit sender outputs 1 layer, which requires "
                f"layer_mode='layer0_only', got {eval_bridge_cfg.layer_mode!r}."
            )
        bridge = LatentBridge(eval_bridge_cfg).to(dev)
        expected_ckpt_manifest = _build_expected_manifest(
            artifact_cls=CheckpointManifest,
            cfg=cfg,
            exp=exp,
            extracted_layers=resolved_eval_layers,
            d_in=eval_bridge_cfg.d_in,
        )
        ckpt_res = load_checkpoint_validated(
            target_ckpt,
            bridge=bridge,
            expected_manifest=expected_ckpt_manifest,
            map_location=dev,
        )
        alpha_calibrated = float(ckpt_res.alpha if ckpt_res.alpha is not None else 0.35)
        gamma_scale = float(bridge.gamma.detach().abs().item())

    from latent_bridge_bench.data.libero_dataset import _load_libero_norm_stats

    state_mean, state_std, action_mean, action_std = _load_libero_norm_stats(
        receiver_id,
        state_dim=split_cfg.state_dim,
        action_dim=split_cfg.action_dim,
        local_files_only=local_only,
    )
    goal_suite = libero_benchmark.get_benchmark_dict()[split_cfg.task_suite]()
    task_texts = {tid: goal_suite.get_task(tid).language for tid in task_ids}
    paraphrase_map = exp.get("paraphrase_prompts") or {}
    use_paraphrase = bool(exp.get("use_paraphrase", False))
    swap_map = {int(k): int(v) for k, v in exp.get("swap_task_map", {0: 5, 5: 7, 7: 0}).items()}
    held_out_set = set(held_out_task_ids)

    learned_null_z: torch.Tensor | None = None
    if any(c.prompt_mode == "learned_null" for c in conditions):
        raw_null = ((ckpt_res.extra if ckpt_res is not None else None) or {}).get("learned_null_z")
        if not isinstance(raw_null, torch.Tensor):
            raise ValueError(
                f"Condition 'learned_null' requested, but checkpoint {target_ckpt} "
                "does not contain a calibrated 'learned_null_z' tensor."
            )
        learned_null_z = raw_null.to(device=dev, dtype=torch.float32)

    held_out_canonical = [goal_suite.get_task(int(tid)).language for tid in held_out_task_ids]
    seen_canonical_map = {
        int(tid): str(goal_suite.get_task(int(tid)).language) for tid in train_task_ids
    }

    ood_router: HybridOODRouter | None = None
    if needs_ood_router:
        router_cache_dir = _resolve_sender_cache_dir(
            cfg=cfg, exp=exp, exp_name=exp_name, cache_dir=None
        )
        router_reader = ShardedSenderCacheReader(router_cache_dir)
        router_splits = router_reader.load_by_split()
        ood_router = HybridOODRouter.fit(
            train_records=router_splits.get("train", []),
            val_records=router_splits.get("val", []),
            seen_task_ids=train_task_ids,
            held_out_task_ids=held_out_task_ids,
            held_out_canonical_texts=held_out_canonical,
            quantile=float(exp.get("ood_router_quantile", 0.05)),
        )

    discrete_router: DiscreteTaskRouter | None = None
    discrete_router_val_diag: dict[str, Any] | None = None
    if needs_discrete_router:
        router_cache_dir = _resolve_sender_cache_dir(
            cfg=cfg, exp=exp, exp_name=exp_name, cache_dir=None
        )
        router_reader = ShardedSenderCacheReader(router_cache_dir)
        router_splits = router_reader.load_by_split()
        raw_layer_idxs = exp.get("discrete_router_layer_indices")
        layer_idxs = (
            [int(i) for i in raw_layer_idxs] if raw_layer_idxs is not None else None
        )
        eval_para_texts = [str(v) for v in paraphrase_map.values() if str(v).strip()]
        discrete_router = DiscreteTaskRouter.fit(
            train_records=router_splits.get("train", []),
            seen_task_ids=train_task_ids,
            held_out_task_ids=held_out_task_ids,
            canonical_map=seen_canonical_map,
            held_out_canonical_texts=held_out_canonical,
            eval_paraphrase_texts=eval_para_texts,
            layer_indices=layer_idxs,
            C=float(exp.get("discrete_router_c", 1.0)),
            max_iter=int(exp.get("discrete_router_max_iter", 1000)),
            random_state=int(exp.get("discrete_router_seed", 0)),
        )
        val_recs_diag = [
            r for r in router_splits.get("val", []) if int(r["task_id"]) in set(train_task_ids)
        ]
        discrete_router_val_diag = discrete_router.evaluate_records(val_recs_diag)

    fewshot_system_prompt: str | None = None
    if needs_fewshot_text or text_comm_mode == "domain_fewshot":
        fewshot_system_prompt = build_domain_fewshot_system_prompt(
            seen_canonical_tasks=[seen_canonical_map[int(tid)] for tid in train_task_ids],
            held_out_canonical_tasks=held_out_canonical,
            suite_name=split_cfg.task_suite,
        )

    slow_ms_list: list[float] = []
    bridge_ms_list: list[float] = []
    fast_ms_list: list[float] = []
    text_comm_ms_list: list[float] = []
    router_ms_list: list[float] = []

    max_env_steps = int(exp.get("max_env_steps", 300))
    slow_refresh_steps = int(exp.get("slow_refresh_steps", 50))
    n_action_steps = int(exp.get("n_action_steps", 10))
    ambig_prompt = str(exp.get("ambiguous_prompt", "\n"))
    text_comm_style = str(exp.get("text_comm_style", "subtask"))

    def _run_condition(cond: CausalConditionSpec) -> list[dict[str, Any]]:
        rows: list[dict[str, Any]] = []
        alpha_val = alpha_calibrated if cond.alpha_mode == "calibrated" else 0.0
        active_refresh_steps = cond.slow_refresh_steps or slow_refresh_steps
        is_router_cond = cond.prompt_mode in {"hybrid_ood_router", "hybrid_ood_router_paraphrase"}
        is_discrete_router_cond = cond.prompt_mode in {
            "discrete_router_canonical",
            "discrete_router_paraphrase",
        }
        is_fewshot_text_cond = cond.prompt_mode in {
            "text_comm_fewshot",
            "text_comm_fewshot_paraphrase",
        }
        cond_task_ids = (
            [int(t) for t in cond.extra["task_ids"]]
            if isinstance(cond.extra, dict) and cond.extra.get("task_ids") is not None
            else task_ids
        )
        for tid in cond_task_ids:
            env = make_env(
                LiberoEnvConfig(
                    task=split_cfg.task_suite,
                    task_ids=[tid],
                    fps=int(exp.get("env_fps", 20)),
                    observation_height=int(exp.get("observation_height", 256)),
                    observation_width=int(exp.get("observation_width", 256)),
                    control_mode="relative",
                ),
                n_envs=1,
            )[split_cfg.task_suite][tid]
            swapped_tid = swap_map.get(tid, tid)
            try:
                for sd in eval_seeds:
                    policy.reset()
                    obs, _ = env.reset(seed=sd)
                    inner_env = get_inner_robosuite_env(env)
                    init_probe = read_scene_probes(inner_env, obs["observation.state"][0, :3])
                    probes_seq: list[dict[str, Any]] = []
                    swapped_bddl_ever = False
                    active_z: torch.Tensor | None = None
                    ep_alpha_val = alpha_val
                    routed_branch: str | None = None
                    ood_route_info: dict[str, Any] | None = None
                    discrete_route_info: dict[str, Any] | None = None
                    ep_slow_prefill_ms: float | None = None
                    ep_router_infer_ms: float | None = None
                    ep_fast_chunk_ms_list: list[float] = []
                    ep_text_comm_ms_list: list[float] = []
                    generated_token_counts: list[int] = []
                    action_queue: list[np.ndarray] = []
                    generated_texts: list[str] = []
                    done = False
                    success = False
                    step = 0
                    max_steps = min(max_env_steps, int(env.call("_max_episode_steps")[0]))
                    local_prompt = (
                        task_texts[tid]
                        if cond.prompt_mode == "oracle" and not cond.use_bridge
                        else ambig_prompt
                    )
                    base_slow_goal = (
                        task_texts[swapped_tid]
                        if cond.prompt_mode == "swapped_task"
                        else task_texts[tid]
                    )
                    if use_paraphrase or cond.prompt_mode == "paraphrase":
                        slow_prompt_text = format_libero_paraphrase_prompt(
                            base_slow_goal,
                            resolve_paraphrase_goal(
                                swapped_tid if cond.prompt_mode == "swapped_task" else tid,
                                base_slow_goal,
                                paraphrase_map,
                            ),
                        )
                    else:
                        slow_prompt_text = format_libero_slow_prompt(base_slow_goal)
                    if cond.prompt_mode in {
                        "hybrid_ood_router_paraphrase",
                        "discrete_router_paraphrase",
                    }:
                        slow_prompt_text = format_libero_paraphrase_prompt(
                            base_slow_goal,
                            resolve_paraphrase_goal(tid, base_slow_goal, paraphrase_map),
                        )

                    while not done and step < max_steps:
                        if step % active_refresh_steps == 0:
                            if cond.prompt_mode == "learned_null" and cond.use_bridge:
                                active_z = learned_null_z
                                action_queue.clear()
                            elif cond.prompt_mode == "norm_matched_noise" and cond.use_bridge:
                                assert bridge is not None
                                g_noise = torch.Generator(device="cpu").manual_seed(
                                    sd * 1000 + step
                                )
                                raw_noise = torch.randn(
                                    (1, int(bridge.config.num_latents), int(bridge.config.d_out)),
                                    generator=g_noise,
                                    dtype=torch.float32,
                                )
                                active_z = (
                                    torch.nn.functional.normalize(raw_noise, p=2, dim=-1)
                                    * gamma_scale
                                ).to(dev)
                                action_queue.clear()
                            elif is_router_cond:
                                assert (
                                    sender is not None
                                    and ood_router is not None
                                    and bridge is not None
                                )
                                router_text_goal = (
                                    resolve_paraphrase_goal(tid, base_slow_goal, paraphrase_map)
                                    if cond.prompt_mode == "hybrid_ood_router_paraphrase"
                                    else base_slow_goal
                                )
                                if step == 0:
                                    with CudaSynchronizedTimer() as t_slow:
                                        res = sender.extract_prefill(
                                            images_per_sample=[
                                                [obs["observation.images.image"][0]]
                                            ],
                                            prompts=[slow_prompt_text],
                                            output_device=dev,
                                        )
                                    slow_ms_list.append(t_slow.elapsed_ms)
                                    ood_route_info = ood_router.route(res.per_sample_states[0])
                                    routed_branch = str(ood_route_info["routed_branch"])
                                    if routed_branch == "latent":
                                        with (
                                            CudaSynchronizedTimer() as t_br,
                                            torch.inference_mode(),
                                        ):
                                            st_in = res.per_sample_states[0].unsqueeze(0).to(dev)
                                            mk_in = torch.ones(
                                                (1, st_in.shape[2]), dtype=torch.bool, device=dev
                                            )
                                            active_z = bridge(st_in, mk_in)
                                        bridge_ms_list.append(t_br.elapsed_ms)
                                        local_prompt = ambig_prompt
                                        ep_alpha_val = alpha_calibrated
                                    else:
                                        with CudaSynchronizedTimer() as t_text:
                                            local_prompt = sender.generate_text_comm(
                                                images=[obs["observation.images.image"][0]],
                                                task_goal=router_text_goal,
                                                prompt_style=text_comm_style,
                                            )
                                        text_comm_ms_list.append(t_text.elapsed_ms)
                                        generated_texts.append(local_prompt)
                                        active_z = None
                                        ep_alpha_val = 0.0
                                    action_queue.clear()
                                elif routed_branch == "latent":
                                    with CudaSynchronizedTimer() as t_slow:
                                        res = sender.extract_prefill(
                                            images_per_sample=[
                                                [obs["observation.images.image"][0]]
                                            ],
                                            prompts=[slow_prompt_text],
                                            output_device=dev,
                                        )
                                    slow_ms_list.append(t_slow.elapsed_ms)
                                    with CudaSynchronizedTimer() as t_br, torch.inference_mode():
                                        st_in = res.per_sample_states[0].unsqueeze(0).to(dev)
                                        mk_in = torch.ones(
                                            (1, st_in.shape[2]), dtype=torch.bool, device=dev
                                        )
                                        active_z = bridge(st_in, mk_in)
                                    bridge_ms_list.append(t_br.elapsed_ms)
                                    action_queue.clear()
                                else:
                                    with CudaSynchronizedTimer() as t_text:
                                        local_prompt = sender.generate_text_comm(
                                            images=[obs["observation.images.image"][0]],
                                            task_goal=router_text_goal,
                                            prompt_style=text_comm_style,
                                        )
                                    text_comm_ms_list.append(t_text.elapsed_ms)
                                    generated_texts.append(local_prompt)
                                    action_queue.clear()
                            elif is_discrete_router_cond:
                                assert sender is not None and discrete_router is not None
                                if step == 0:
                                    with CudaSynchronizedTimer() as t_slow:
                                        res = sender.extract_prefill(
                                            images_per_sample=[
                                                [obs["observation.images.image"][0]]
                                            ],
                                            prompts=[slow_prompt_text],
                                            output_device="cpu",
                                        )
                                    ep_slow_prefill_ms = t_slow.elapsed_ms
                                    slow_ms_list.append(t_slow.elapsed_ms)
                                    t_r0 = time.perf_counter()
                                    discrete_route_info = discrete_router.predict(
                                        res.per_sample_states[0]
                                    )
                                    ep_router_infer_ms = (time.perf_counter() - t_r0) * 1000.0
                                    router_ms_list.append(ep_router_infer_ms)
                                    local_prompt = str(discrete_route_info["routed_text"])
                                    active_z = None
                                    ep_alpha_val = 0.0
                                    action_queue.clear()
                            elif is_fewshot_text_cond:
                                assert sender is not None and fewshot_system_prompt is not None
                                text_goal = (
                                    resolve_paraphrase_goal(tid, base_slow_goal, paraphrase_map)
                                    if cond.prompt_mode == "text_comm_fewshot_paraphrase"
                                    else base_slow_goal
                                )
                                with CudaSynchronizedTimer() as t_text:
                                    local_prompt = sender.generate_text_comm(
                                        images=[obs["observation.images.image"][0]],
                                        task_goal=text_goal,
                                        prompt_style="domain_fewshot",
                                        system_prompt_override=fewshot_system_prompt,
                                        max_new_tokens=text_comm_max_new_tokens,
                                        max_words=text_comm_max_words,
                                    )
                                text_comm_ms_list.append(t_text.elapsed_ms)
                                ep_text_comm_ms_list.append(t_text.elapsed_ms)
                                generated_texts.append(local_prompt)
                                generated_token_counts.append(
                                    int(sender.last_num_generated_tokens)
                                )
                                active_z = None
                                ep_alpha_val = 0.0
                                action_queue.clear()
                            elif cond.prompt_mode == "text_cot":
                                assert sender is not None
                                text_goal = (
                                    resolve_paraphrase_goal(
                                        swapped_tid if cond.prompt_mode == "swapped_task" else tid,
                                        base_slow_goal,
                                        paraphrase_map,
                                    )
                                    if use_paraphrase
                                    else base_slow_goal
                                )
                                with CudaSynchronizedTimer() as t_text:
                                    local_prompt = sender.generate_text_comm(
                                        images=[obs["observation.images.image"][0]],
                                        task_goal=text_goal,
                                        prompt_style=text_comm_style,
                                    )
                                text_comm_ms_list.append(t_text.elapsed_ms)
                                generated_texts.append(local_prompt)
                                action_queue.clear()
                            elif cond.use_bridge:
                                assert sender is not None and bridge is not None
                                with CudaSynchronizedTimer() as t_slow:
                                    res = sender.extract_prefill(
                                        images_per_sample=[[obs["observation.images.image"][0]]],
                                        prompts=[slow_prompt_text],
                                        output_device=dev,
                                    )
                                slow_ms_list.append(t_slow.elapsed_ms)
                                with CudaSynchronizedTimer() as t_br, torch.inference_mode():
                                    st_in = res.per_sample_states[0].unsqueeze(0).to(dev)
                                    mk_in = torch.ones(
                                        (1, st_in.shape[2]), dtype=torch.bool, device=dev
                                    )
                                    active_z = bridge(st_in, mk_in)
                                bridge_ms_list.append(t_br.elapsed_ms)
                                action_queue.clear()

                        if not action_queue:
                            cams = {
                                "observation.images.camera1": obs["observation.images.image"][0],
                                "observation.images.camera2": obs["observation.images.image2"][0],
                            }
                            with CudaSynchronizedTimer() as t_fast:
                                pred = wrapper.predict_action_chunk(
                                    cameras=cams,
                                    raw_state=obs["observation.state"][0],
                                    task_text=local_prompt,
                                    z_latent=active_z,
                                    alpha=ep_alpha_val,
                                    state_mean=state_mean,
                                    state_std=state_std,
                                    action_mean=action_mean,
                                    action_std=action_std,
                                )
                            fast_ms_list.append(t_fast.elapsed_ms)
                            ep_fast_chunk_ms_list.append(t_fast.elapsed_ms)
                            chunk_np = (
                                pred["action_chunk_unnorm"][0, :n_action_steps, :].cpu().numpy()
                            )
                            action_queue = [chunk_np[k : k + 1] for k in range(n_action_steps)]

                        act_np = action_queue.pop(0)
                        obs, _, terminated, truncated, info = env.step(act_np)
                        step += 1
                        if extract_env_success(info):
                            success = True
                        done = bool(terminated[0] or truncated[0])
                        if step % 10 == 0 or done or step == max_steps:
                            probes_seq.append(
                                read_scene_probes(inner_env, obs["observation.state"][0, :3])
                            )
                            if cond.prompt_mode == "swapped_task":
                                if (
                                    check_swapped_bddl_goal(
                                        inner_env, swapped_tid, task_suite=split_cfg.task_suite
                                    )
                                    is True
                                ):
                                    swapped_bddl_ever = True

                    causal_probe = compute_causal_switch_summary(
                        init_probe,
                        probes_seq,
                        swapped_tid,
                        swapped_bddl_ever if cond.prompt_mode == "swapped_task" else None,
                        task_suite=split_cfg.task_suite,
                    )
                    row: dict[str, Any] = {
                        "task_id": tid,
                        "split_group": (
                            "held_out_tasks" if tid in held_out_set else "seen_tasks"
                        ),
                        "condition": cond.name,
                        "seed": sd,
                        "success": bool(success),
                        "steps": int(step),
                        "causal_probe": causal_probe,
                    }
                    if cond.prompt_mode == "text_cot":
                        row["generated_text"] = generated_texts[0] if generated_texts else ""
                        row["generated_texts"] = generated_texts
                    if is_fewshot_text_cond:
                        row["generated_text"] = generated_texts[0] if generated_texts else ""
                        row["generated_text_t0"] = generated_texts[0] if generated_texts else ""
                        row["generated_texts"] = generated_texts
                        row["num_generated_tokens"] = (
                            generated_token_counts[0] if generated_token_counts else 0
                        )
                        row["num_generated_tokens_list"] = generated_token_counts
                        row["text_comm_ms_list"] = [round(x, 4) for x in ep_text_comm_ms_list]
                    if is_discrete_router_cond and discrete_route_info is not None:
                        pred_tid = int(discrete_route_info["pred_task_id"])
                        row["router_pred_task_id"] = pred_tid
                        row["router_confidence"] = round(
                            float(discrete_route_info["confidence"]), 6
                        )
                        row["router_correct"] = bool(pred_tid == tid and tid not in held_out_set)
                        row["routed_text"] = str(discrete_route_info["routed_text"])
                        row["slow_prefill_ms"] = (
                            round(float(ep_slow_prefill_ms), 4)
                            if ep_slow_prefill_ms is not None
                            else None
                        )
                        row["router_infer_ms"] = (
                            round(float(ep_router_infer_ms), 4)
                            if ep_router_infer_ms is not None
                            else None
                        )
                        row["fast_chunk_ms"] = (
                            round(float(np.mean(ep_fast_chunk_ms_list)), 4)
                            if ep_fast_chunk_ms_list
                            else None
                        )
                    if is_router_cond and ood_route_info is not None:
                        true_split = (
                            "held_out"
                            if tid in held_out_set
                            else (
                                "paraphrase"
                                if cond.prompt_mode == "hybrid_ood_router_paraphrase"
                                else "seen"
                            )
                        )
                        row["ood_max_cos"] = round(float(ood_route_info["s_max"]), 6)
                        row["ood_threshold_tau"] = round(float(ood_route_info["tau"]), 6)
                        row["ood_nearest_task_id"] = int(ood_route_info["nearest_task_id"])
                        row["routed_branch"] = str(ood_route_info["routed_branch"])
                        row["ood_true_split"] = true_split
                        if routed_branch == "text":
                            row["generated_text"] = generated_texts[0] if generated_texts else ""
                            row["generated_texts"] = generated_texts
                    rows.append(row)
            finally:
                env.close()
        return rows

    runner = CausalSuiteRunner(conditions)
    results = runner.run(
        _run_condition,
        summarize_fn=summarize_libero_rollouts,
        metadata={
            "experiment_name": exp_name,
            "task_suite": split_cfg.task_suite,
            "hardware_profile": cfg.hardware.name,
            "sender_model_id": sender_model_id,
            "extracted_layers": resolved_eval_layers,
            "early_exit_layer": (
                sender.early_exit_layer_resolved
                if sender is not None
                else early_exit_layer
            ),
            "sender_is_truncated": bool(sender.is_truncated) if sender is not None else False,
            "bridge_config": asdict(eval_bridge_cfg) if eval_bridge_cfg is not None else None,
            "text_comm_config": {
                "text_comm_mode": text_comm_mode,
                "text_comm_max_new_tokens": text_comm_max_new_tokens,
                "text_comm_max_words": text_comm_max_words,
                "fewshot_system_prompt": fewshot_system_prompt,
            }
            if (needs_fewshot_text or text_comm_mode == "domain_fewshot")
            else None,
        },
    )
    caps = detect_device_capabilities()
    latency = build_latency_summary(
        gpu_arch=caps.compute_capability,
        dtype=cfg.hardware.sender_dtype,
        mode=cfg.hardware.execution_mode,
        slow_prefill_ms_list=slow_ms_list,
        bridge_proj_ms_list=bridge_ms_list,
        fast_chunk_ms_list=fast_ms_list,
        text_comm_ms_list=text_comm_ms_list,
        n_action_steps=n_action_steps,
        slow_refresh_steps=slow_refresh_steps,
    )
    results["metadata"]["latency"] = latency.to_dict()
    ood_summary: dict[str, Any] | None = None
    if ood_router is not None:
        ood_summary = summarize_hybrid_ood_episodes(results["episodes"], ood_router)
        ood_summary["realized_latency"] = latency.to_dict()
        results["metadata"]["hybrid_ood_router"] = ood_summary
    discrete_router_summary: dict[str, Any] | None = None
    if discrete_router is not None:
        canon_seen = [
            e
            for e in results["episodes"]
            if e.get("condition") == "discrete_router_canonical"
            and int(e["task_id"]) not in held_out_set
        ]
        canon_held = [
            e
            for e in results["episodes"]
            if e.get("condition") == "discrete_router_canonical"
            and int(e["task_id"]) in held_out_set
        ]
        para_seen = [
            e
            for e in results["episodes"]
            if e.get("condition") == "discrete_router_paraphrase"
            and int(e["task_id"]) not in held_out_set
        ]

        def _acc(eps_sub: Sequence[Mapping[str, Any]]) -> float | None:
            if not eps_sub:
                return None
            return round(
                sum(1 for e in eps_sub if bool(e.get("router_correct"))) / float(len(eps_sub)),
                4,
            )

        discrete_router_summary = {
            "calibration": discrete_router.calibration_metadata(),
            "offline_val_diagnostic": discrete_router_val_diag,
            "canonical_seen_router_accuracy": _acc(canon_seen),
            "canonical_held_out_router_accuracy": _acc(canon_held),
            "paraphrase_seen_router_accuracy": _acc(para_seen),
            "router_infer_stats_ms": compute_latency_stats(router_ms_list),
            "realized_latency": latency.to_dict(),
        }
        results["metadata"]["discrete_task_router"] = discrete_router_summary
    json_path = save_causal_results_json(
        results, output_dir / "results" / "closed_loop_results.json"
    )
    md_path = save_causal_results_markdown(
        results, output_dir / "results" / "closed_loop_results.md"
    )
    summary = {
        "stage": "eval_libero",
        "dry_run": False,
        "experiment_name": exp_name,
        "task_suite": split_cfg.task_suite,
        "results_json": str(json_path),
        "results_markdown": str(md_path),
        "total_episodes": results["total_episodes"],
        "overall_probe_coverage": results["overall_probe_coverage"],
        "latency": latency.to_dict(),
    }
    if ood_summary is not None:
        summary["hybrid_ood_router"] = ood_summary
    if discrete_router_summary is not None:
        summary["discrete_task_router"] = discrete_router_summary
    _write_run_manifest(output_dir, "eval_libero", summary)
    return summary


def run_full_pipeline(
    *,
    experiment_path: Path | str,
    hardware_profile: str = "dev_local",
    paths_file: Path | str | None = None,
    overrides: Sequence[str] = (),
    offline: bool = False,
    dry_run: bool = False,
) -> dict[str, Any]:
    """Execute cache -> train -> eval end-to-end."""
    c_res = run_cache_sender(
        experiment_path=experiment_path,
        hardware_profile=hardware_profile,
        paths_file=paths_file,
        overrides=overrides,
        offline=offline,
        dry_run=dry_run,
    )
    t_res = run_train_bridge(
        experiment_path=experiment_path,
        hardware_profile=hardware_profile,
        paths_file=paths_file,
        overrides=overrides,
        offline=offline,
        dry_run=dry_run,
    )
    e_res = run_eval_libero(
        experiment_path=experiment_path,
        hardware_profile=hardware_profile,
        paths_file=paths_file,
        checkpoint_path=t_res.get("checkpoint_path"),
        overrides=overrides,
        offline=offline,
        dry_run=dry_run,
    )
    return {"cache_sender": c_res, "train_bridge": t_res, "eval_libero": e_res}
