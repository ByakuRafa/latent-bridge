#!/usr/bin/env python3
"""Track S4: Pre-Truncated 18-Layer Early-Exit Loading VRAM & Parity Audit.

Proves that loading Qwen3-VL directly with `config.text_config.num_hidden_layers = 18`
(never allocating layers 18..35 on GPU) drops BOTH peak allocated AND peak reserved VRAM
from process start, while matching post-load pruned layer-18 hidden states numerically.

Spawns fresh isolated subprocesses per model so `torch.cuda.max_memory_reserved()` is
100% clean from process start. Writes zero temporary model weights to disk.

Output:
  - outputs/p0_sprint_pretruncated_vram/vram_audit.json
"""

from __future__ import annotations

import argparse
import gc
import inspect
import json
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Sequence

import numpy as np
import torch
import torch.nn as nn

from latent_bridge.agents.qwen3_sender import (
    Qwen3SenderConfig,
    Qwen3VLSender,
    _resolve_transformer_root,
)
from latent_bridge.bridges.hierarchical import LatentBridge, LatentBridgeConfig
from latent_bridge.core.config import load_config
from latent_bridge.core.contracts import parse_torch_dtype
from latent_bridge.runtime.device import detect_device_capabilities, resolve_attention_policy
from latent_bridge_bench.data.libero_dataset import format_libero_slow_prompt

MODEL_SPECS: dict[str, dict[str, Any]] = {
    "qwen4b_pretruncated": {
        "label": "Qwen3-VL-4B (Pre-Truncated L18 + SmolVLA + MLP-K4)",
        "sender_model_id": "Qwen/Qwen3-VL-4B-Instruct",
        "exit_layer": 18,
        "baseline_cuda_profile_key": "qwen4b_early_exit",
        "baseline_full_key": "qwen4b_full",
    },
    "qwen8b_pretruncated": {
        "label": "Qwen3-VL-8B (Pre-Truncated L18 + SmolVLA + MLP-K4)",
        "sender_model_id": "Qwen/Qwen3-VL-8B-Instruct",
        "exit_layer": 18,
        "baseline_cuda_profile_key": "qwen8b_early_exit",
        "baseline_full_key": "qwen8b_full",
    },
}


def _read_vm_hwm_mib() -> float | None:
    status_path = Path("/proc/self/status")
    if not status_path.is_file():
        return None
    try:
        for line in status_path.read_text(encoding="utf-8").splitlines():
            if line.startswith("VmHWM:"):
                parts = line.split()
                if len(parts) >= 2:
                    return round(float(parts[1]) / 1024.0, 2)
    except OSError:
        return None
    return None


def _compute_stats(values: Sequence[float]) -> dict[str, float | int] | None:
    if not values:
        return None
    arr = np.asarray(values, dtype=np.float64)
    q25, q50, q75, q95, q99 = np.percentile(arr, [25, 50, 75, 95, 99])
    return {
        "count": int(arr.size),
        "mean": round(float(np.mean(arr)), 4),
        "std": round(float(np.std(arr)), 4),
        "median": round(float(q50), 4),
        "iqr": round(float(q75 - q25), 4),
        "p95": round(float(q95), 4),
        "p99": round(float(q99), 4),
        "min": round(float(np.min(arr)), 4),
        "max": round(float(np.max(arr)), 4),
    }


def _ensure_cuda_device(device_spec: str | torch.device = "cuda:0") -> torch.device:
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is required for pre-truncated VRAM audit.")
    dev = torch.device(device_spec)
    if dev.type != "cuda":
        raise ValueError(f"Expected CUDA device, got {dev!r}")
    if dev.index is None:
        dev = torch.device("cuda", 0)
    torch.cuda.set_device(dev)
    torch.cuda.init()
    probe = torch.empty((1,), dtype=torch.uint8, device=dev)
    del probe
    torch.cuda.synchronize(dev)
    torch.cuda.empty_cache()
    return dev


def _cuda_time_callable(fn: Any, *, warmup: int, iters: int) -> list[float]:
    for _ in range(warmup):
        fn()
    torch.cuda.synchronize()
    times_ms: list[float] = []
    for _ in range(iters):
        start_ev = torch.cuda.Event(enable_timing=True)
        end_ev = torch.cuda.Event(enable_timing=True)
        torch.cuda.synchronize()
        start_ev.record()
        fn()
        end_ev.record()
        torch.cuda.synchronize()
        times_ms.append(round(float(start_ev.elapsed_time(end_ev)), 4))
    return times_ms


def _load_pretruncated_qwen_sender(
    *,
    model_id: str,
    exit_layer: int,
    hardware_profile: str,
    offline: bool,
) -> Qwen3VLSender:
    """Load Qwen3-VL directly with text_config.num_hidden_layers=exit_layer."""
    from transformers import AutoConfig, AutoProcessor, Qwen3VLForConditionalGeneration

    cfg = load_config(
        profile=hardware_profile,
        overrides=[f"offline_mode={str(offline).lower()}"] if offline else (),
    )
    caps = detect_device_capabilities()
    attn_impl = resolve_attention_policy(cfg.hardware, caps)
    sender_dtype = parse_torch_dtype(cfg.hardware.sender_dtype)

    hf_cfg = AutoConfig.from_pretrained(model_id, local_files_only=offline)
    if getattr(hf_cfg, "text_config", None) is None or not hasattr(
        hf_cfg.text_config, "num_hidden_layers"
    ):
        raise AttributeError(
            f"Expected text_config.num_hidden_layers on {type(hf_cfg).__name__} for {model_id}."
        )
    hf_cfg.text_config.num_hidden_layers = int(exit_layer)

    sig = inspect.signature(Qwen3VLForConditionalGeneration.from_pretrained)
    dtype_kw = (
        {"dtype": sender_dtype} if "dtype" in sig.parameters else {"torch_dtype": sender_dtype}
    )
    device_map: Any = (
        cfg.hardware.sender_device_map
        if cfg.hardware.sender_device_map in {"cpu", "auto"}
        else {"": cfg.hardware.sender_device_map}
    )

    model = Qwen3VLForConditionalGeneration.from_pretrained(
        model_id,
        config=hf_cfg,
        device_map=device_map,
        low_cpu_mem_usage=True,
        local_files_only=offline,
        attn_implementation=attn_impl,
        **dtype_kw,
    )
    # Match post-load early-exit semantics: pre-norm hidden_states[exit_layer], no lm_head
    root = _resolve_transformer_root(model)
    if isinstance(getattr(root, "norm", None), nn.Module):
        setattr(root, "norm", nn.Identity())
    if hasattr(model, "lm_head"):
        setattr(model, "lm_head", nn.Identity())

    model.eval()
    model.requires_grad_(False)
    processor = AutoProcessor.from_pretrained(model_id, local_files_only=offline)

    sender_cfg = Qwen3SenderConfig.from_hardware_profile(
        cfg.hardware,
        model_id=model_id,
        local_files_only=offline,
        selected_layers=(int(exit_layer),),
        token0_policy="drop_first_valid_token",
        early_exit_layer=None,
    )
    return Qwen3VLSender(sender_cfg, model=model, processor=processor)


def _make_dummy_input() -> tuple[np.ndarray, str]:
    rng = np.random.default_rng(42)
    img_agent = rng.integers(0, 255, size=(256, 256, 3), dtype=np.uint8)
    slow_prompt = format_libero_slow_prompt("open the middle drawer of the cabinet")
    return img_agent, slow_prompt


def _run_vram_worker(
    *,
    model_key: str,
    hardware_profile: str,
    warmup: int,
    iters: int,
    offline: bool,
) -> dict[str, Any]:
    """Isolated process measuring clean from-start peak allocated & reserved VRAM + latency."""
    from lerobot.policies.smolvla.modeling_smolvla import SmolVLAPolicy

    spec = MODEL_SPECS[model_key]
    cfg = load_config(
        profile=hardware_profile,
        overrides=[f"offline_mode={str(offline).lower()}"] if offline else (),
    )
    dev = _ensure_cuda_device(cfg.hardware.receiver_device)
    torch.cuda.reset_peak_memory_stats(dev)

    # 1. Co-resident frozen SmolVLA in bfloat16
    policy = SmolVLAPolicy.from_pretrained("lerobot/smolvla_libero", local_files_only=offline)
    policy.eval()
    policy.requires_grad_(False)
    policy.to(device=dev, dtype=parse_torch_dtype(cfg.hardware.receiver_dtype))

    # 2. Pre-truncated 18-layer Qwen3-VL sender (layers 18..35 NEVER allocated on GPU)
    sender = _load_pretruncated_qwen_sender(
        model_id=spec["sender_model_id"],
        exit_layer=int(spec["exit_layer"]),
        hardware_profile=hardware_profile,
        offline=offline,
    )
    root = _resolve_transformer_root(sender.model)  # type: ignore[arg-type]
    active_layers = len(getattr(root, "layers"))

    # 3. Co-resident MLP-Pool K=4 layer0_only bridge
    bridge = LatentBridge(
        LatentBridgeConfig(
            d_in=sender.hidden_size,
            num_latents=4,
            num_sender_layers=2,
            bridge_type="mlp_pool",
            layer_mode="layer0_only",
        )
    ).to(dev).eval()

    gc.collect()
    torch.cuda.synchronize(dev)
    torch.cuda.empty_cache()

    post_load_allocated_mib = round(torch.cuda.memory_allocated(dev) / (1024.0**2), 2)
    post_load_reserved_mib = round(torch.cuda.memory_reserved(dev) / (1024.0**2), 2)
    load_peak_allocated_mib = round(torch.cuda.max_memory_allocated(dev) / (1024.0**2), 2)
    load_peak_reserved_mib = round(torch.cuda.max_memory_reserved(dev) / (1024.0**2), 2)

    img_agent, slow_prompt = _make_dummy_input()
    sample_res = sender.extract_prefill(
        images_per_sample=[[img_agent]],
        prompts=[slow_prompt],
        output_device=dev,
    )
    measured_seq_len = int(sample_res.per_sample_states[0].shape[1])

    def _run_slow() -> None:
        res = sender.extract_prefill(
            images_per_sample=[[img_agent]],
            prompts=[slow_prompt],
            output_device=dev,
        )
        st_in = res.per_sample_states[0].unsqueeze(0)
        mk_in = torch.ones((1, st_in.shape[2]), dtype=torch.bool, device=dev)
        with torch.inference_mode():
            _ = bridge(st_in, mk_in)

    slow_times = _cuda_time_callable(_run_slow, warmup=warmup, iters=iters)
    torch.cuda.synchronize(dev)

    peak_allocated_mib = round(torch.cuda.max_memory_allocated(dev) / (1024.0**2), 2)
    peak_reserved_mib = round(torch.cuda.max_memory_reserved(dev) / (1024.0**2), 2)
    host_vmhwm_mib = _read_vm_hwm_mib()

    return {
        "model_key": model_key,
        "label": spec["label"],
        "sender_model_id": spec["sender_model_id"],
        "exit_layer": int(spec["exit_layer"]),
        "active_decoder_layers": int(active_layers),
        "d_in": int(sender.hidden_size),
        "measured_seq_len": measured_seq_len,
        "warmup_iters": warmup,
        "timed_iters": iters,
        "peak_allocated_mib": peak_allocated_mib,
        "peak_allocated_gib": round(peak_allocated_mib / 1024.0, 3),
        "peak_reserved_mib": peak_reserved_mib,
        "peak_reserved_gib": round(peak_reserved_mib / 1024.0, 3),
        "load_peak_allocated_mib": load_peak_allocated_mib,
        "load_peak_allocated_gib": round(load_peak_allocated_mib / 1024.0, 3),
        "load_peak_reserved_mib": load_peak_reserved_mib,
        "load_peak_reserved_gib": round(load_peak_reserved_mib / 1024.0, 3),
        "steady_allocated_mib": post_load_allocated_mib,
        "steady_allocated_gib": round(post_load_allocated_mib / 1024.0, 3),
        "steady_reserved_mib": post_load_reserved_mib,
        "steady_reserved_gib": round(post_load_reserved_mib / 1024.0, 3),
        "host_vmhwm_mib": host_vmhwm_mib,
        "host_vmhwm_gib": round(host_vmhwm_mib / 1024.0, 3) if host_vmhwm_mib is not None else None,
        "slow_prefill_ms": _compute_stats(slow_times),
    }


def _run_parity_worker(
    *,
    model_key: str,
    hardware_profile: str,
    offline: bool,
) -> dict[str, Any]:
    """Isolated process checking numerical output parity: pre-truncated L18 vs post-load pruned."""
    spec = MODEL_SPECS[model_key]
    cfg = load_config(
        profile=hardware_profile,
        overrides=[f"offline_mode={str(offline).lower()}"] if offline else (),
    )
    _ensure_cuda_device(cfg.hardware.receiver_device)
    img_agent, slow_prompt = _make_dummy_input()

    # 1. Pre-truncated 18-layer load
    pre_sender = _load_pretruncated_qwen_sender(
        model_id=spec["sender_model_id"],
        exit_layer=int(spec["exit_layer"]),
        hardware_profile=hardware_profile,
        offline=offline,
    )
    out_pre = pre_sender.extract_prefill(
        images_per_sample=[[img_agent]],
        prompts=[slow_prompt],
        output_device="cpu",
    ).per_sample_states[0].float()
    del pre_sender
    gc.collect()
    torch.cuda.empty_cache()

    # 2. Post-load pruned 18-layer reference (existing Qwen3VLSender early_exit_layer=18)
    post_cfg = Qwen3SenderConfig.from_hardware_profile(
        cfg.hardware,
        model_id=spec["sender_model_id"],
        local_files_only=offline,
        selected_layers="auto",
        token0_policy="drop_first_valid_token",
        early_exit_layer=int(spec["exit_layer"]),
    )
    post_sender = Qwen3VLSender(post_cfg).load()
    out_post = post_sender.extract_prefill(
        images_per_sample=[[img_agent]],
        prompts=[slow_prompt],
        output_device="cpu",
    ).per_sample_states[0].float()
    del post_sender
    gc.collect()
    torch.cuda.empty_cache()

    diff = (out_pre - out_post).abs()
    max_abs_diff = float(diff.max().item())
    mean_abs_diff = float(diff.mean().item())
    cos_sim = float(
        torch.nn.functional.cosine_similarity(
            out_pre.reshape(1, -1), out_post.reshape(1, -1), dim=-1
        ).item()
    )
    return {
        "model_key": model_key,
        "shape_pre": list(out_pre.shape),
        "shape_post": list(out_post.shape),
        "max_abs_diff": max_abs_diff,
        "mean_abs_diff": mean_abs_diff,
        "cosine_similarity": round(cos_sim, 8),
        "exact_bitwise_parity": bool(max_abs_diff == 0.0),
        "parity_passed": bool(max_abs_diff < 1e-3 and out_pre.shape == out_post.shape),
    }


def _invoke_worker(cmd: list[str]) -> dict[str, Any]:
    proc = subprocess.run(cmd, capture_output=True, text=True, check=False)
    if proc.returncode != 0:
        raise RuntimeError(
            f"Worker command failed (rc={proc.returncode}): {' '.join(cmd)}\n"
            f"STDOUT:\n{proc.stdout}\nSTDERR:\n{proc.stderr}"
        )
    lines = [ln.strip() for ln in proc.stdout.splitlines() if ln.strip()]
    for ln in reversed(lines):
        if ln.startswith("{") and ln.endswith("}"):
            return json.loads(ln)
    raise RuntimeError(f"Could not parse worker JSON output from stdout:\n{proc.stdout}")


def _atomic_write_json(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    tmp.replace(path)


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Track S4: Pre-truncated 18-layer early-exit VRAM & parity audit."
    )
    parser.add_argument("--hardware", default="rtx5090_coresident")
    parser.add_argument("--warmup", type=int, default=20)
    parser.add_argument("--iters", type=int, default=200)
    parser.add_argument("--offline", action="store_true")
    parser.add_argument(
        "--output",
        default="outputs/p0_sprint_pretruncated_vram/vram_audit.json",
    )
    parser.add_argument(
        "--baseline-cuda-summary",
        default="outputs/icml_day2/cuda_profiling_summary.json",
    )
    parser.add_argument("--worker", choices=sorted(MODEL_SPECS.keys()), default=None)
    parser.add_argument("--parity-worker", choices=sorted(MODEL_SPECS.keys()), default=None)
    args = parser.parse_args(argv)

    if args.worker is not None:
        res = _run_vram_worker(
            model_key=args.worker,
            hardware_profile=args.hardware,
            warmup=args.warmup,
            iters=args.iters,
            offline=args.offline,
        )
        print(json.dumps(res, sort_keys=True))
        return 0

    if args.parity_worker is not None:
        res = _run_parity_worker(
            model_key=args.parity_worker,
            hardware_profile=args.hardware,
            offline=args.offline,
        )
        print(json.dumps(res, sort_keys=True))
        return 0

    baseline_path = Path(args.baseline_cuda_summary)
    baseline_coresident: dict[str, Any] = {}
    if baseline_path.is_file():
        baseline_coresident = json.loads(baseline_path.read_text(encoding="utf-8")).get(
            "coresident", {}
        )

    models_out: dict[str, Any] = {}
    for model_key, spec in MODEL_SPECS.items():
        base_cmd = [
            sys.executable,
            str(Path(__file__).resolve()),
            "--hardware",
            args.hardware,
            "--warmup",
            str(args.warmup),
            "--iters",
            str(args.iters),
        ]
        if args.offline:
            base_cmd.append("--offline")

        vram_res = _invoke_worker([*base_cmd, "--worker", model_key])
        parity_res = _invoke_worker([*base_cmd, "--parity-worker", model_key])
        if not parity_res.get("parity_passed"):
            raise RuntimeError(
                f"Numerical parity check FAILED for {model_key}: {parity_res}"
            )

        base_ee = baseline_coresident.get(spec["baseline_cuda_profile_key"]) or {}
        base_ee_mem = base_ee.get("memory") or {}
        base_full = baseline_coresident.get(spec["baseline_full_key"]) or {}
        base_full_mem = base_full.get("memory") or {}

        saved_reserved_gib: float | None = None
        if base_ee_mem.get("peak_reserved_gb") is not None:
            saved_reserved_gib = round(
                float(base_ee_mem["peak_reserved_gb"]) - float(vram_res["peak_reserved_gib"]), 3
            )

        models_out[model_key] = {
            **vram_res,
            "numerical_parity": parity_res,
            "comparison_vs_post_load_pruning": {
                "post_load_pruned_peak_allocated_gib": base_ee_mem.get("peak_allocated_gb"),
                "post_load_pruned_peak_reserved_gib": base_ee_mem.get("peak_reserved_gb"),
                "full_depth_peak_reserved_gib": base_full_mem.get("peak_reserved_gb"),
                "peak_reserved_reduction_gib": saved_reserved_gib,
            },
        }

    report = {
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "hardware_profile": args.hardware,
        "offline": bool(args.offline),
        "warmup_iters": args.warmup,
        "timed_iters": args.iters,
        "models": models_out,
    }
    out_path = Path(args.output)
    _atomic_write_json(out_path, report)
    print(json.dumps(report, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
