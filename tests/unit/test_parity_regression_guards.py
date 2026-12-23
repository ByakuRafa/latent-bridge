"""Offline regression tests for Stage 2/3 parity bugs."""

from __future__ import annotations

import inspect
from pathlib import Path

from latent_bridge_bench.evaluation.latency import build_latency_summary
from latent_bridge_bench.pipelines import libero_closed_loop


def test_train_bridge_uses_ambiguous_prompt_and_raw_state() -> None:
    src = inspect.getsource(libero_closed_loop.run_train_bridge)
    assert "task_text=ambig_prompt" in src
    assert 'raw_state=s["raw_state"]' in src
    assert "state_mean=state_mean" in src
    assert "state_std=state_std" in src
    assert "extract_layer16_expert_features" in src
    assert 'r["target_l16"]' in src
    assert '"observation.images.camera1"' in src
    assert '"observation.images.camera2"' in src
    assert 'raw_state=r["state_norm"]' not in src
    precompute_block = src.split("precompute_frozen_vl_prefix(")[1].split(")")[0]
    assert "task_text=ambig_prompt" in precompute_block
    assert 'task_text=r["task_text"]' not in precompute_block


def test_train_bridge_raises_if_warmstart_missing() -> None:
    src = inspect.getsource(libero_closed_loop.run_train_bridge)
    assert "if not ws_path.is_file():" in src
    assert "raise FileNotFoundError" in src


def test_eval_libero_builds_latency_after_runner() -> None:
    src = inspect.getsource(libero_closed_loop.run_eval_libero)
    run_idx = src.index("runner.run(")
    lat_idx = src.index("build_latency_summary(")
    assert lat_idx > run_idx


def test_warmstart_checkpoint_exists_in_config() -> None:
    import yaml

    cfg = yaml.safe_load(
        Path(
            "benchmarks/configs/experiments/05_ablations/goal_ablation_warmstart_ortho.yaml"
        ).read_text(encoding="utf-8")
    )
    assert cfg["warmstart_checkpoint"] == "500M_full_2500_250_250/best_bridge.pt"


def test_build_latency_summary_nonempty() -> None:
    summary = build_latency_summary(
        gpu_arch="sm_120",
        dtype="bfloat16",
        mode="coresident_bf16",
        slow_prefill_ms_list=[25.0, 27.0],
        bridge_proj_ms_list=[1.0, 1.2],
        fast_chunk_ms_list=[10.0, 11.0],
        text_comm_ms_list=[260.0, 282.0],
        n_action_steps=10,
        slow_refresh_steps=50,
    )
    d = summary.to_dict()
    assert d["num_samples"] == 2
    assert d["slow_prefill_ms"] == 26.0
    assert d["text_comm_ms"] == 271.0
    assert d["speedup_slow_cycle"] == 10.0
    assert d["end_to_end_hz"] is not None and d["end_to_end_hz"] > 0.0


def test_text_cot_latency_isolated_from_slow_prefill_ms() -> None:
    src = inspect.getsource(libero_closed_loop.run_eval_libero)
    assert "text_comm_ms_list: list[float] = []" in src
    assert "text_comm_ms_list=text_comm_ms_list" in src
    text_cot_block = src.split('elif cond.prompt_mode == "text_cot":')[1].split(
        "elif cond.use_bridge:"
    )[0]
    assert "text_comm_ms_list.append(" in text_cot_block
    assert "slow_ms_list.append(" not in text_cot_block
    assert 'row["generated_text"]' in src
    assert 'row["generated_texts"]' in src


def test_paraphrase_condition_routes_through_format_libero_paraphrase_prompt() -> None:
    src = inspect.getsource(libero_closed_loop.run_eval_libero)
    assert 'if use_paraphrase or cond.prompt_mode == "paraphrase":' in src
    para_block = src.split('if use_paraphrase or cond.prompt_mode == "paraphrase":')[1].split(
        "else:"
    )[0]
    assert "format_libero_paraphrase_prompt(" in para_block


def test_learned_null_checkpoint_persistence_preserves_25_bridge_keys(tmp_path: Path) -> None:
    from typing import Any

    import torch
    import torch.nn as nn

    from latent_bridge.bridges.hierarchical import LatentBridge, LatentBridgeConfig
    from latent_bridge.core.manifests import CheckpointManifest
    from latent_bridge.training.checkpoint import (
        load_checkpoint_validated,
        save_checkpoint_atomic,
    )
    from latent_bridge.training.flow_calibration import calibrate_learned_null_latent

    class _TinyReceiver(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.chunk_size = 4
            self.max_action_dim = 7
            self.d_vlm = 16
            self.proj = nn.Linear(16, 7, bias=False)
            self.eval()
            self.requires_grad_(False)

        def forward_flow_matching_from_cached_vl(
            self,
            vc: list[Any],
            actions_norm_padded: torch.Tensor,
            action_is_pad: torch.Tensor,
            z_latent: torch.Tensor,
            alpha: float | torch.Tensor,
            noise: torch.Tensor,
            time_t: torch.Tensor,
        ) -> tuple[torch.Tensor, None]:
            del vc, action_is_pad, time_t
            pred = self.proj(z_latent.mean(dim=1)).unsqueeze(1).expand_as(actions_norm_padded)
            loss = ((pred * float(alpha) - (actions_norm_padded - noise)) ** 2).mean(dim=(1, 2))
            return loss, None

    bridge = LatentBridge(
        LatentBridgeConfig(d_in=16, d_bottleneck=8, d_out=16, num_latents=4, num_heads=2)
    )
    assert len(bridge.state_dict()) == 25

    receiver = _TinyReceiver()
    records = [
        {
            "vl_cache": {},
            "action_chunk_norm": torch.ones((4, 7), dtype=torch.float32),
            "action_is_pad": torch.zeros((4,), dtype=torch.bool),
        }
    ]
    z_null = calibrate_learned_null_latent(
        bridge=bridge,
        receiver_wrapper=receiver,
        records=records,
        alpha=0.35,
        num_steps=5,
        sample_noise_fn=lambda shape, dev: torch.zeros(shape, device=dev),
        sample_time_fn=lambda bsz, dev: torch.full((bsz,), 0.5, device=dev),
    )

    manifest = CheckpointManifest(
        gpu_arch="cpu",
        torch_version=torch.__version__,
        sender_model_id="test/sender",
        sender_revision="main",
        receiver_model_id="test/receiver",
        receiver_revision="main",
        sender_dtype="float32",
        receiver_dtype="float32",
        bridge_dtype="float32",
        attn_implementation="eager",
        extracted_layers=[18, 36],
        drop_token0=True,
        token0_policy="drop_first_valid_token",
        bridge_config={"d_in": 16, "d_out": 16, "num_latents": 4},
        git_commit="test",
        seed=42,
        split_fingerprint="fp123",
    )
    ckpt_path = tmp_path / "best_bridge.pt"
    save_checkpoint_atomic(
        ckpt_path,
        bridge=bridge,
        manifest=manifest,
        global_step=10,
        epoch=2,
        best_metric=0.1,
        alpha=0.35,
        alpha_logit=-0.6,
        extra={"learned_null_z": z_null.detach().cpu()},
    )

    payload = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    assert len(payload["bridge_state_dict"]) == 25
    assert "learned_null_z" not in payload["bridge_state_dict"]
    assert torch.allclose(payload["extra"]["learned_null_z"], z_null.cpu())

    reloaded = LatentBridge(
        LatentBridgeConfig(d_in=16, d_bottleneck=8, d_out=16, num_latents=4, num_heads=2)
    )
    res = load_checkpoint_validated(
        ckpt_path,
        bridge=reloaded,
        expected_manifest=manifest,
        map_location="cpu",
    )
    assert res.extra is not None
    assert torch.allclose(res.extra["learned_null_z"], z_null.cpu())

    eval_src = inspect.getsource(libero_closed_loop.run_eval_libero)
    assert "does not contain a calibrated 'learned_null_z' tensor." in eval_src


def test_qwen3_text_comm_prompt_style_goal_aligned() -> None:
    from latent_bridge.agents.qwen3_sender import Qwen3VLSender

    subtask_prompt = Qwen3VLSender.format_text_comm_prompt("open the middle drawer of the cabinet")
    assert "subtask instruction" in subtask_prompt

    goal_prompt = Qwen3VLSender.format_text_comm_prompt(
        "open the middle drawer of the cabinet",
        prompt_style="goal_aligned",
    )
    assert "lowercase imperative tabletop goal command" in goal_prompt
    assert "no trailing period" in goal_prompt
    assert "subtask instruction" not in goal_prompt


def test_causal_condition_slow_refresh_steps_override() -> None:
    from latent_bridge_bench.evaluation.causal_suite import CausalConditionSpec

    default_spec = CausalConditionSpec.from_dict({"name": "default_cond"})
    assert default_spec.slow_refresh_steps is None

    static_spec = CausalConditionSpec.from_dict(
        {"name": "static_t0", "use_bridge": True, "slow_refresh_steps": 9999}
    )
    assert static_spec.slow_refresh_steps == 9999

    eval_src = inspect.getsource(libero_closed_loop.run_eval_libero)
    assert "active_refresh_steps = cond.slow_refresh_steps or slow_refresh_steps" in eval_src
    assert "if step % active_refresh_steps == 0:" in eval_src


def test_train_bridge_warmstart_none_and_sender_cache_dir_override(tmp_path: Path) -> None:
    from latent_bridge.core.config import load_config

    cfg = load_config(profile="dev_local")
    resolved = libero_closed_loop._resolve_sender_cache_dir(
        cfg=cfg,
        exp={"sender_cache_dir": "cache/libero_goal_10tasks/sender_cache"},
        exp_name="libero_goal_10tasks_k16",
        cache_dir=None,
    )
    assert resolved == cfg.paths.project_root / "cache/libero_goal_10tasks/sender_cache"

    src = inspect.getsource(libero_closed_loop.run_train_bridge)
    assert "if warmstart_name is not None and str(warmstart_name).strip():" in src
    assert "_build_bridge_config(exp)" in src


def test_oracle_distill_and_geometry_preserve_keep_receiver_frozen(tmp_path: Path) -> None:
    import pytest
    import torch
    import torch.nn as nn

    from latent_bridge.bridges.hierarchical import LatentBridge, LatentBridgeConfig
    from latent_bridge.core.manifests import CheckpointManifest
    from latent_bridge.training.flow_calibration import (
        FlowCalibrationConfig,
        compute_calibration_losses,
        compute_sender_geometry_matrix,
        run_flow_calibration,
    )

    class _VelMockReceiver(nn.Module):
        def __init__(self, d_out: int = 16, chunk_size: int = 4, action_dim: int = 7) -> None:
            super().__init__()
            self.chunk_size = chunk_size
            self.max_action_dim = action_dim
            self.policy = nn.Linear(d_out, action_dim, bias=False)
            self.eval()
            self.requires_grad_(False)

        def forward_flow_matching_from_cached_vl(
            self,
            cached_vl_list: list[dict[str, object]],
            actions_norm_padded: torch.Tensor,
            action_is_pad: torch.Tensor,
            z_latent: torch.Tensor,
            alpha: float | torch.Tensor,
            noise: torch.Tensor,
            time_t: torch.Tensor,
            x_probe: torch.Tensor | None = None,
            t_probe: torch.Tensor | None = None,
            return_velocity: bool = False,
        ) -> tuple[torch.Tensor, ...]:
            del action_is_pad, time_t, x_probe, t_probe
            bias = torch.stack([c["bias"] for c in cached_vl_list], dim=0)  # type: ignore[arg-type]
            z_pool = z_latent.mean(dim=1)
            vel = (self.policy(z_pool) * alpha + bias).unsqueeze(1).expand_as(actions_norm_padded)
            target_v = noise - actions_norm_padded
            loss = ((vel - target_v) ** 2).mean(dim=(1, 2))
            if return_velocity:
                return loss, None, vel
            return loss, None

    torch.manual_seed(7)
    bridge = LatentBridge(
        LatentBridgeConfig(
            d_in=16, d_bottleneck=16, d_out=16, num_latents=4, num_heads=4, ffn_dim=32
        )
    )
    receiver = _VelMockReceiver()
    receiver_before = {k: v.detach().clone() for k, v in receiver.policy.state_dict().items()}

    def _make_recs(n: int) -> list[dict[str, object]]:
        recs: list[dict[str, object]] = []
        for tid in (0, 1):
            for i in range(n):
                recs.append(
                    {
                        "uid": f"t{tid}_{i}",
                        "task_id": tid,
                        "task_text": f"task {tid}",
                        "oracle_task_text": f"task {tid}",
                        "sender_states": torch.randn((2, 4, 16), dtype=torch.float32) + tid * 0.5,
                        "action_chunk_norm": torch.randn((4, 7), dtype=torch.float32),
                        "action_is_pad": torch.zeros((4,), dtype=torch.bool),
                        "vl_cache": {"bias": torch.zeros((7,), dtype=torch.float32)},
                        "oracle_vl_cache": {"bias": torch.full((7,), float(tid + 1) * 0.25)},
                    }
                )
        return recs

    cfg = FlowCalibrationConfig(
        epochs=2,
        eval_every_epochs=1,
        weight_ortho=0.0,
        weight_margin=0.05,
        oracle_distill_weight=1.0,
        geometry_preserve_weight=0.5,
        sender_noise_std=0.02,
        seed=42,
    )
    manifest = CheckpointManifest(
        gpu_arch="cpu",
        sender_dtype="float32",
        receiver_dtype="float32",
        bridge_dtype="float32",
        split_fingerprint="fp_gen_test",
    )
    res = run_flow_calibration(
        bridge=bridge,
        receiver_wrapper=receiver,
        train_records=_make_recs(2),
        val_records=_make_recs(1),
        config=cfg,
        manifest=manifest,
        checkpoint_path=tmp_path / "gen_bridge.pt",
        pairs_per_mb=1,
        sample_noise_fn=lambda shape, dev: torch.zeros(shape, device=dev),
        sample_time_fn=lambda bsz, dev: torch.full((bsz,), 0.5, device=dev),
        device="cpu",
    )
    assert res.global_step == 4
    assert "val_oracle_distill_mse" in res.history[-1]
    assert res.history[-1]["tr_oracle_distill_mse"] >= 0.0
    assert res.history[-1]["tr_geometry_preserve"] >= 0.0
    for k, v in receiver.policy.state_dict().items():
        assert torch.equal(receiver_before[k], v)
        assert v.grad is None

    st = torch.randn((4, 2, 5, 16))
    mk = torch.ones((4, 5), dtype=torch.bool)
    sim_s = compute_sender_geometry_matrix(st, mk)
    assert sim_s.shape == (4, 4) and not sim_s.requires_grad
    z = torch.randn((4, 3, 16), requires_grad=True)
    vb = torch.randn((4, 4, 7), requires_grad=True)
    vo = torch.zeros((4, 4, 7))
    bd = compute_calibration_losses(
        fm_matched=torch.ones(4),
        fm_swapped=torch.ones(4) * 1.5,
        fm_floor=torch.ones(4) * 1.2,
        z_matched=z,
        z_swapped=z[[1, 2, 3, 0]],
        swap_idx=[1, 2, 3, 0],
        config=cfg,
        num_tasks=2,
        v_pred_bridge=vb,
        v_pred_oracle=vo,
        sender_sim_matrix=sim_s,
    )
    assert bd.oracle_distill.item() == pytest.approx((vb.detach() ** 2).mean().item(), rel=1e-5)
    assert bd.geometry_preserve.item() > 0.0


def test_train_paraphrase_anti_leakage_guards() -> None:
    import pytest

    # Reject held-out task_id appearing in train_paraphrases_by_task
    with pytest.raises(ValueError, match="held-out task_id 8"):
        libero_closed_loop._validate_train_paraphrases(
            train_paraphrases_by_task={8: ["place the bowl on the plate"]},
            held_out_task_ids=[8, 9],
            eval_paraphrases={0: "pull open the middle cabinet drawer"},
        )

    # Reject training paraphrase overlapping eval paraphrase (case/whitespace normalized)
    with pytest.raises(ValueError, match="overlaps with evaluation paraphrases"):
        libero_closed_loop._validate_train_paraphrases(
            train_paraphrases_by_task={0: ["  Pull Open The Middle Cabinet Drawer  "]},
            held_out_task_ids=[8, 9],
            eval_paraphrases={0: "pull open the middle cabinet drawer"},
        )

    # Reject training paraphrase overlapping held-out canonical task text
    with pytest.raises(ValueError, match="overlaps with evaluation paraphrases or held-out"):
        libero_closed_loop._validate_train_paraphrases(
            train_paraphrases_by_task={1: ["put the bowl on the plate"]},
            held_out_task_ids=[8, 9],
            eval_paraphrases={},
            held_out_canonical_texts=[
                "put the bowl on the plate",
                "put the wine bottle on the rack",
            ],
        )

    # Accept strictly disjoint paraphrases
    cleaned = libero_closed_loop._validate_train_paraphrases(
        train_paraphrases_by_task={0: ["pull out the middle drawer"]},
        held_out_task_ids=[8, 9],
        eval_paraphrases={0: "pull open the middle cabinet drawer"},
        held_out_canonical_texts=["put the bowl on the plate"],
    )
    assert cleaned == {0: ["pull out the middle drawer"]}


def test_summarize_generalization_suite_runs_on_baseline(tmp_path: Path) -> None:
    import importlib.util
    import json
    import sys

    script_path = Path("benchmarks/scripts/summarize_generalization_suite.py").resolve()
    spec = importlib.util.spec_from_file_location("summarize_generalization_suite", script_path)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = mod
    spec.loader.exec_module(mod)

    # Build a self-contained synthetic baseline closed_loop_results.json (62/80 = 0.775)
    synth_outputs = tmp_path / "outputs"
    base_results = synth_outputs / "libero_goal_10tasks_10seeds" / "results"
    base_results.mkdir(parents=True, exist_ok=True)
    synth_eps = []
    for tid in range(8):
        for sd in range(10):
            idx = tid * 10 + sd
            synth_eps.append(
                {
                    "condition": "latent_bridge_correct",
                    "task_id": tid,
                    "split_group": "seen_tasks",
                    "seed": sd,
                    "success": idx < 62,
                }
            )
    (base_results / "closed_loop_results.json").write_text(
        json.dumps({"episodes": synth_eps}), encoding="utf-8"
    )

    md_out = tmp_path / "report.md"
    json_out = tmp_path / "report.json"
    rc = mod.main(
        [
            "--outputs-root",
            str(synth_outputs),
            "--report-md",
            str(md_out),
            "--report-json",
            str(json_out),
        ]
    )
    assert rc == 0
    assert md_out.is_file() and json_out.is_file()
    payload = json.loads(json_out.read_text(encoding="utf-8"))
    by_key = {row["key"]: row for row in payload["experiments"]}
    assert by_key["libero_goal_10tasks_10seeds"]["status"] == "COMPLETED"
    assert by_key["libero_goal_10tasks_10seeds"]["metrics"]["seen_correct"]["success_rate"] == 0.775
    assert by_key["libero_goal_gen_v1"]["status"] in {"NOT_RUN", "COMPLETED"}

    # Verify exact McNemar p-value math
    base_eps = [
        {"condition": "latent_bridge_correct", "task_id": 0, "seed": i, "success": False}
        for i in range(10)
    ]
    cand_eps = [
        {"condition": "latent_bridge_correct", "task_id": 0, "seed": i, "success": i < 8}
        for i in range(10)
    ]
    mc = mod.exact_mcnemar_p_value(base_eps, cand_eps, condition="latent_bridge_correct")
    assert mc["n_pairs"] == 10 and mc["n01"] == 8 and mc["n10"] == 0
    assert mc["p_value"] < 0.01


def test_bridge_mlp_pool_and_layer_modes() -> None:
    import torch

    from latent_bridge.bridges.hierarchical import (
        EXPECTED_BRIDGE_PARAM_COUNT,
        LatentBridge,
        LatentBridgeConfig,
    )

    # Default bridge preserves exact param count and 25 state_dict keys
    default_bridge = LatentBridge(LatentBridgeConfig())
    assert sum(p.numel() for p in default_bridge.parameters()) == EXPECTED_BRIDGE_PARAM_COUNT
    assert len(default_bridge.state_dict()) == 25

    # MLP-pool baseline produces normalized [B, K, d_out] with gradients
    mlp_bridge = LatentBridge(
        LatentBridgeConfig(
            d_in=32,
            d_bottleneck=16,
            d_out=24,
            num_latents=6,
            num_heads=4,
            ffn_dim=32,
            bridge_type="mlp_pool",
        )
    )
    st = torch.randn((3, 2, 7, 32), dtype=torch.float32)
    mk = torch.tensor(
        [
            [True, True, True, True, False, False, False],
            [True, True, True, True, True, True, True],
            [True, True, False, False, False, False, False],
        ],
        dtype=torch.bool,
    )
    out = mlp_bridge(st, mk)
    assert out.shape == (3, 6, 24)
    assert torch.all(torch.isfinite(out))
    norms = torch.linalg.vector_norm(out, ord=2, dim=-1)
    assert torch.allclose(norms, torch.ones_like(norms), atol=1e-4)
    out.sum().backward()
    assert mlp_bridge.gamma.grad is not None

    # layer0_only ignores layer 1; layer1_only ignores layer 0
    st_alt_l1 = st.clone()
    st_alt_l1[:, 1] = torch.randn_like(st_alt_l1[:, 1]) * 10.0
    st_alt_l0 = st.clone()
    st_alt_l0[:, 0] = torch.randn_like(st_alt_l0[:, 0]) * 10.0

    b_l0 = LatentBridge(
        LatentBridgeConfig(
            d_in=32, d_bottleneck=16, d_out=24, num_latents=4, num_heads=4, layer_mode="layer0_only"
        )
    ).eval()
    b_l1 = LatentBridge(
        LatentBridgeConfig(
            d_in=32, d_bottleneck=16, d_out=24, num_latents=4, num_heads=4, layer_mode="layer1_only"
        )
    ).eval()
    with torch.no_grad():
        assert torch.allclose(b_l0(st, mk), b_l0(st_alt_l1, mk), atol=1e-6)
        assert not torch.allclose(b_l0(st, mk), b_l0(st_alt_l0, mk), atol=1e-4)
        assert torch.allclose(b_l1(st, mk), b_l1(st_alt_l0, mk), atol=1e-6)
        assert not torch.allclose(b_l1(st, mk), b_l1(st_alt_l1, mk), atol=1e-4)


def test_vlm_repr_distill_and_balanced_task_sampling(tmp_path: Path) -> None:
    import torch
    import torch.nn as nn

    from latent_bridge.bridges.hierarchical import LatentBridge, LatentBridgeConfig
    from latent_bridge.core.manifests import CheckpointManifest
    from latent_bridge.training.flow_calibration import (
        FlowCalibrationConfig,
        compute_balanced_sample_weights,
        run_flow_calibration,
    )

    class _ReprMockReceiver(nn.Module):
        def __init__(self, d_out: int = 16, chunk_size: int = 4, d_expert: int = 12) -> None:
            super().__init__()
            self.chunk_size = chunk_size
            self.max_action_dim = 7
            self.d_expert = d_expert
            self.policy = nn.ModuleDict(
                {
                    "repr_proj": nn.Linear(d_out, d_expert, bias=False),
                    "act_proj": nn.Linear(d_expert, 7, bias=False),
                }
            )
            self.eval()
            self.requires_grad_(False)

        def forward_flow_matching_from_cached_vl(
            self,
            cached_vl_list: list[dict[str, object]],
            actions_norm_padded: torch.Tensor,
            action_is_pad: torch.Tensor,
            z_latent: torch.Tensor,
            alpha: float | torch.Tensor,
            noise: torch.Tensor,
            time_t: torch.Tensor,
            x_probe: torch.Tensor | None = None,
            t_probe: torch.Tensor | None = None,
            return_velocity: bool = False,
            return_expert_repr: bool = False,
        ) -> tuple[torch.Tensor, ...]:
            del action_is_pad, time_t, x_probe, t_probe
            bias = torch.stack([c["bias"] for c in cached_vl_list], dim=0)  # type: ignore[arg-type]
            z_pool = z_latent.mean(dim=1)
            expert_repr = (
                self.policy["repr_proj"](z_pool) * alpha + bias
            ).unsqueeze(1).expand(-1, self.chunk_size, -1)
            vel = self.policy["act_proj"](expert_repr)
            target_v = noise - actions_norm_padded
            loss = ((vel - target_v) ** 2).mean(dim=(1, 2))
            if return_velocity and return_expert_repr:
                return loss, None, vel, expert_repr
            if return_velocity:
                return loss, None, vel
            if return_expert_repr:
                return loss, None, expert_repr
            return loss, None

    torch.manual_seed(11)
    bridge = LatentBridge(
        LatentBridgeConfig(
            d_in=16, d_bottleneck=16, d_out=16, num_latents=4, num_heads=4, ffn_dim=32
        )
    )
    receiver = _ReprMockReceiver()
    receiver_before = {k: v.detach().clone() for k, v in receiver.policy.state_dict().items()}

    # Unbalanced multi-suite records: 2 primary tasks (8 recs each), 2 extra tasks (2 recs each)
    train_recs: list[dict[str, object]] = []
    for suite, tid, count in (
        ("libero_goal", 0, 8),
        ("libero_goal", 1, 8),
        ("libero_spatial", 100, 2),
        ("libero_object", 200, 2),
    ):
        for i in range(count):
            train_recs.append(
                {
                    "uid": f"{suite}_{tid}_{i}",
                    "suite": suite,
                    "task_id": tid,
                    "sender_states": torch.randn((2, 4, 16), dtype=torch.float32) + tid * 0.01,
                    "action_chunk_norm": torch.randn((4, 7), dtype=torch.float32),
                    "action_is_pad": torch.zeros((4,), dtype=torch.bool),
                    "vl_cache": {"bias": torch.zeros((12,), dtype=torch.float32)},
                    "oracle_vl_cache": {"bias": torch.full((12,), float((tid % 5) + 1) * 0.2)},
                }
            )
    val_recs = [train_recs[0], train_recs[8]]

    weights = compute_balanced_sample_weights(train_recs)
    primary_mass = float(weights[:16].sum().item())
    extra_mass = float(weights[16:].sum().item())
    assert abs(primary_mass - 0.5) < 1e-6
    assert abs(extra_mass - 0.5) < 1e-6

    cfg = FlowCalibrationConfig(
        epochs=2,
        eval_every_epochs=1,
        weight_ortho=0.0,
        weight_margin=0.02,
        oracle_distill_weight=1.0,
        vlm_repr_distill_weight=1.0,
        geometry_preserve_weight=0.5,
        balanced_task_sampling=True,
        seed=42,
    )
    manifest = CheckpointManifest(
        gpu_arch="cpu",
        sender_dtype="float32",
        receiver_dtype="float32",
        bridge_dtype="float32",
        split_fingerprint="fp_repr_test",
    )
    res = run_flow_calibration(
        bridge=bridge,
        receiver_wrapper=receiver,
        train_records=train_recs,
        val_records=val_recs,
        config=cfg,
        manifest=manifest,
        checkpoint_path=tmp_path / "repr_bridge.pt",
        pairs_per_mb=1,
        sample_noise_fn=lambda shape, dev: torch.zeros(shape, device=dev),
        sample_time_fn=lambda bsz, dev: torch.full((bsz,), 0.5, device=dev),
        device="cpu",
    )
    assert res.global_step >= 2
    assert res.history[-1]["tr_vlm_repr_distill_mse"] >= 0.0
    assert res.history[-1]["val_vlm_repr_distill_mse"] >= 0.0
    for k, v in receiver.policy.state_dict().items():
        assert torch.equal(receiver_before[k], v)
        assert v.grad is None


def test_tail_latency_stats_and_dynamic_sender_auto_layers() -> None:
    from types import SimpleNamespace

    import torch.nn as nn

    from latent_bridge.agents.qwen3_sender import Qwen3SenderConfig, Qwen3VLSender
    from latent_bridge_bench.evaluation.latency import build_latency_summary, compute_latency_stats

    stats = compute_latency_stats([10.0, 20.0, 30.0, 40.0, 100.0])
    assert stats is not None
    assert stats["mean"] == 40.0
    assert stats["median"] == 30.0
    assert stats["p95"] >= stats["median"]
    assert stats["p99"] >= stats["p95"]
    assert stats["std"] > 0.0
    assert stats["count"] == 5

    summary = build_latency_summary(
        gpu_arch="sm_120",
        dtype="bfloat16",
        mode="coresident_bf16",
        slow_prefill_ms_list=[24.0, 25.0, 26.0, 40.0],
        bridge_proj_ms_list=[0.8, 0.9, 1.0, 1.5],
        fast_chunk_ms_list=[9.0, 10.0, 11.0, 12.0],
        text_comm_ms_list=[250.0, 260.0, 270.0, 300.0],
    )
    d = summary.to_dict()
    assert d["slow_prefill_stats"]["p95"] is not None
    assert d["bridge_proj_stats"]["p99"] is not None
    assert d["text_comm_stats"]["median"] == 265.0
    assert d["fast_chunk_stats"]["std"] > 0.0

    class _Mock4BSender(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.config = SimpleNamespace(
                text_config=SimpleNamespace(num_hidden_layers=36, hidden_size=2560)
            )
            self.dummy = nn.Linear(4, 4)

    sender = Qwen3VLSender(
        Qwen3SenderConfig(model_id="Qwen/Qwen3-VL-4B-Instruct", selected_layers="auto"),
        model=_Mock4BSender(),
    )
    assert sender.selected_layers == (18, 36)
    assert sender.hidden_size == 2560


def test_hybrid_ood_router_anti_leakage_and_auroc() -> None:
    import pytest
    import torch

    from latent_bridge_bench.pipelines.libero_closed_loop import (
        HybridOODRouter,
        compute_ood_auroc,
    )

    def _rec(tid: int, split: str, base_val: float, text: str = "seen task") -> dict[str, object]:
        vec = torch.zeros((2, 4, 8), dtype=torch.float32)
        vec[:, :, tid % 8] = 1.0
        vec += base_val * 0.01
        return {
            "task_id": tid,
            "split": split,
            "task_text": text,
            "oracle_task_text": text,
            "sender_states": vec,
        }

    train_recs = [
        _rec(0, "train", 1.0),
        _rec(0, "train", 1.1),
        _rec(1, "train", 1.0),
        _rec(1, "train", 1.2),
    ]
    val_recs = [_rec(0, "val", 1.0), _rec(0, "val", 1.3), _rec(1, "val", 1.15)]

    # Fail loudly if held-out task_id enters train_records
    with pytest.raises(ValueError, match="held-out task_id 8"):
        HybridOODRouter.fit(
            train_records=[*train_recs, _rec(8, "train", 1.0)],
            val_records=val_recs,
            seen_task_ids=[0, 1],
            held_out_task_ids=[8, 9],
        )

    # Fail loudly if held-out task_id enters val_records
    with pytest.raises(ValueError, match="held-out task_id 9"):
        HybridOODRouter.fit(
            train_records=train_recs,
            val_records=[*val_recs, _rec(9, "val", 1.0)],
            seen_task_ids=[0, 1],
            held_out_task_ids=[8, 9],
        )

    # Fail loudly if held-out canonical text appears in calibration records
    with pytest.raises(ValueError, match="held-out canonical text"):
        HybridOODRouter.fit(
            train_records=[
                *train_recs,
                _rec(0, "train", 1.0, text="put the bowl on the plate"),
            ],
            val_records=val_recs,
            seen_task_ids=[0, 1],
            held_out_task_ids=[8, 9],
            held_out_canonical_texts=["put the bowl on the plate"],
        )

    # Clean fit and routing
    router = HybridOODRouter.fit(
        train_records=train_recs,
        val_records=val_recs,
        seen_task_ids=[0, 1],
        held_out_task_ids=[8, 9],
        held_out_canonical_texts=["put the bowl on the plate"],
        quantile=0.05,
    )
    assert set(router.sensitivity_thresholds.keys()) == {"q_0.01", "q_0.05", "q_0.10"}

    # In-distribution state routes to latent; orthogonal OOD state routes to text
    in_dist_state = _rec(0, "val", 1.05)["sender_states"]
    assert isinstance(in_dist_state, torch.Tensor)
    r_in = router.route(in_dist_state)
    assert r_in["routed_branch"] == "latent"
    assert r_in["nearest_task_id"] == 0

    ood_state = torch.zeros((2, 4, 8), dtype=torch.float32)
    ood_state[:, :, 5] = 1.0
    r_ood = router.route(ood_state)
    assert r_ood["routed_branch"] == "text"
    assert r_ood["s_max"] < r_in["s_max"]

    # AUROC exact checks: lower s_max = OOD
    assert compute_ood_auroc([0.95, 0.92, 0.90], [0.40, 0.50]) == 1.0
    assert compute_ood_auroc([0.50, 0.50], [0.50, 0.50]) == 0.5
    assert compute_ood_auroc([0.30, 0.40], [0.90, 0.95]) == 0.0
    assert compute_ood_auroc([], [0.40]) is None


def test_early_exit_truncation_and_text_comm_guard() -> None:
    from types import SimpleNamespace

    import pytest
    import torch
    import torch.nn as nn

    from latent_bridge.agents.qwen3_sender import Qwen3SenderConfig, Qwen3VLSender
    from latent_bridge.bridges.hierarchical import LatentBridge, LatentBridgeConfig

    class _MockBlock(nn.Module):
        def __init__(self, d: int = 8) -> None:
            super().__init__()
            self.lin = nn.Linear(d, d)

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            return self.lin(x)

    class _MockQwenModel(nn.Module):
        def __init__(self, n_layers: int = 6, d: int = 8) -> None:
            super().__init__()
            self.config = SimpleNamespace(
                text_config=SimpleNamespace(num_hidden_layers=n_layers, hidden_size=d)
            )
            self.language_model = nn.Module()
            self.language_model.layers = nn.ModuleList([_MockBlock(d) for _ in range(n_layers)])
            self.language_model.norm = nn.LayerNorm(d)
            self.lm_head = nn.Linear(d, 16)

    mock = _MockQwenModel(n_layers=6, d=8)
    sender = Qwen3VLSender(
        Qwen3SenderConfig(
            model_id="Qwen/Qwen3-VL-4B-Instruct",
            selected_layers="auto",
            early_exit_layer="mid",
        ),
        model=mock,
    )
    assert sender.is_truncated is True
    assert sender.early_exit_layer_resolved == 3
    assert sender.selected_layers == (3,)
    assert len(mock.language_model.layers) == 3
    assert isinstance(mock.language_model.norm, nn.Identity)
    assert isinstance(mock.lm_head, nn.Identity)

    # Guard blocks generate_text_comm on truncated early-exit sender
    with pytest.raises(RuntimeError, match="generate_text_comm is unsupported"):
        sender.generate_text_comm(images=[], task_goal="open the middle drawer")

    # 1-layer early-exit tensor works seamlessly with layer0_only bridge trained on 2-layer cache
    bridge = LatentBridge(
        LatentBridgeConfig(
            d_in=8,
            d_bottleneck=8,
            d_out=12,
            num_latents=4,
            num_heads=2,
            ffn_dim=16,
            num_sender_layers=2,
            bridge_type="mlp_pool",
            layer_mode="layer0_only",
        )
    ).eval()
    st_2l = torch.randn((2, 2, 5, 8), dtype=torch.float32)
    st_1l = st_2l[:, :1, :, :]
    mk = torch.ones((2, 5), dtype=torch.bool)
    with torch.no_grad():
        assert torch.allclose(bridge(st_2l, mk), bridge(st_1l, mk), atol=1e-6)


def test_summarize_icml_day2_holm_bonferroni_and_pvalue_format(tmp_path: Path) -> None:
    import importlib.util
    import sys

    import pytest

    script_path = Path("benchmarks/scripts/summarize_icml_day2.py").resolve()
    spec = importlib.util.spec_from_file_location("summarize_icml_day2", script_path)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = mod
    spec.loader.exec_module(mod)

    # Never emit p=0
    tiny_fmt = mod.format_p_value(1.4e-11)
    assert tiny_fmt == "p=1.40e-11"
    assert tiny_fmt != "p=0"
    assert mod.format_p_value(0.0) == "p<1e-300"
    assert mod.format_p_value(0.0221) == "p=0.0221"
    assert mod.format_p_value(None) == "—"

    # Holm-Bonferroni exact step-down check
    raw = [0.001, 0.04, 0.03, None, 0.01]
    adj = mod.holm_bonferroni_adjust(raw)
    assert adj[0] == pytest.approx(0.004)  # 4 * 0.001
    assert adj[4] == pytest.approx(0.03)   # 3 * 0.01
    assert adj[2] == pytest.approx(0.06)   # 2 * 0.03
    assert adj[1] == pytest.approx(0.06)   # max(0.06, 1 * 0.04) = 0.06 (monotonicity)
    assert adj[3] is None

    # Exact McNemar p-value on 41 discordant successes (0 losses) never becomes 0
    ref_eps = [
        {
            "condition": "latent_bridge_paraphrase",
            "task_id": i // 10,
            "seed": i % 10,
            "success": False,
        }
        for i in range(50)
    ]
    cand_eps = [
        {
            "condition": "latent_bridge_paraphrase",
            "task_id": i // 10,
            "seed": i % 10,
            "success": i < 41,
        }
        for i in range(50)
    ]
    res = mod.paired_exact_mcnemar_and_bootstrap(
        ref_eps, cand_eps, ref_condition="latent_bridge_paraphrase"
    )
    assert res["mcnemar_p_value"] > 0.0
    assert mod.format_p_value(res["mcnemar_p_value"]).startswith("p=")
    assert "p=0" not in mod.format_p_value(res["mcnemar_p_value"])


def test_checkpoint_manifest_early_exit_layer0_only_compatibility() -> None:
    import pytest

    from latent_bridge.core.manifests import CheckpointManifest

    actual = CheckpointManifest(
        gpu_arch="sm_120",
        sender_dtype="bfloat16",
        receiver_dtype="bfloat16",
        bridge_dtype="float32",
        extracted_layers=[18, 36],
        bridge_config={"layer_mode": "layer0_only", "num_sender_layers": 2},
    )

    # Valid: layer0_only [18, 36] <-> truncated early-exit [18]
    expected_ok = CheckpointManifest(
        gpu_arch="sm_120",
        sender_dtype="bfloat16",
        receiver_dtype="bfloat16",
        bridge_dtype="float32",
        extracted_layers=[18],
        bridge_config={"layer_mode": "layer0_only", "num_sender_layers": 2},
    )
    assert actual.validate_compatible(expected_ok) == []

    # Invalid: wrong exit layer [20] != [18]
    expected_wrong_layer = CheckpointManifest(
        gpu_arch="sm_120",
        sender_dtype="bfloat16",
        receiver_dtype="bfloat16",
        bridge_dtype="float32",
        extracted_layers=[20],
        bridge_config={"layer_mode": "layer0_only", "num_sender_layers": 2},
    )
    with pytest.raises(ValueError, match="extracted_layers mismatch"):
        actual.validate_compatible(expected_wrong_layer)

    # Invalid: dual mode cannot validate against truncated [18]
    actual_dual = CheckpointManifest(
        gpu_arch="sm_120",
        sender_dtype="bfloat16",
        receiver_dtype="bfloat16",
        bridge_dtype="float32",
        extracted_layers=[18, 36],
        bridge_config={"layer_mode": "dual", "num_sender_layers": 2},
    )
    with pytest.raises(ValueError, match="extracted_layers mismatch"):
        actual_dual.validate_compatible(expected_ok)

    # Invalid: layer0_only with dual expected mode still fails
    expected_dual = CheckpointManifest(
        gpu_arch="sm_120",
        sender_dtype="bfloat16",
        receiver_dtype="bfloat16",
        bridge_dtype="float32",
        extracted_layers=[18],
        bridge_config={"layer_mode": "dual", "num_sender_layers": 2},
    )
    with pytest.raises(ValueError, match="extracted_layers mismatch"):
        actual.validate_compatible(expected_dual)


def test_discrete_task_router_anti_leakage_and_prediction() -> None:
    import pytest
    import torch

    from latent_bridge_bench.pipelines.libero_closed_loop import DiscreteTaskRouter

    seen_ids = list(range(8))
    held_ids = [8, 9]
    canon_map = {tid: f"canonical seen task {tid}" for tid in seen_ids}
    held_texts = ["put the bowl on the plate", "put the wine bottle on the rack"]

    def _rec(tid: int, split: str = "train", offset: float = 0.0, text: str | None = None) -> dict:
        vec = torch.zeros((2, 4, 16), dtype=torch.float32)
        vec[0, :, tid % 16] = 2.0 + offset
        vec[1, :, (tid + 8) % 16] = 2.0 - offset
        t_str = text if text is not None else f"canonical seen task {tid}"
        return {
            "task_id": tid,
            "split": split,
            "task_text": t_str,
            "oracle_task_text": t_str,
            "sender_prompt": t_str,
            "sender_states": vec,
        }

    train_recs = [
        _rec(tid, "train", offset=0.05 * j) for tid in seen_ids for j in range(3)
    ]

    # Reject held-out task_id 8 in train_records
    with pytest.raises(ValueError, match="held-out task_id 8"):
        DiscreteTaskRouter.fit(
            train_records=[*train_recs, _rec(8, "train")],
            seen_task_ids=seen_ids,
            held_out_task_ids=held_ids,
            canonical_map=canon_map,
            held_out_canonical_texts=held_texts,
        )

    # Reject held-out task_id 9 in train_records
    with pytest.raises(ValueError, match="held-out task_id 9"):
        DiscreteTaskRouter.fit(
            train_records=[*train_recs, _rec(9, "train")],
            seen_task_ids=seen_ids,
            held_out_task_ids=held_ids,
            canonical_map=canon_map,
            held_out_canonical_texts=held_texts,
        )

    # Reject split != "train" (e.g. val or eval)
    with pytest.raises(ValueError, match="expected split 'train'"):
        DiscreteTaskRouter.fit(
            train_records=[*train_recs, _rec(0, "val")],
            seen_task_ids=seen_ids,
            held_out_task_ids=held_ids,
            canonical_map=canon_map,
            held_out_canonical_texts=held_texts,
        )

    # Reject canonical_map containing held-out task_id
    with pytest.raises(ValueError, match="held-out task_ids"):
        DiscreteTaskRouter.fit(
            train_records=train_recs,
            seen_task_ids=seen_ids,
            held_out_task_ids=held_ids,
            canonical_map={**canon_map, 8: held_texts[0]},
            held_out_canonical_texts=held_texts,
        )

    # Clean fit and exact prediction on seen tasks
    router = DiscreteTaskRouter.fit(
        train_records=train_recs,
        seen_task_ids=seen_ids,
        held_out_task_ids=held_ids,
        canonical_map=canon_map,
        held_out_canonical_texts=held_texts,
    )
    assert set(router.canonical_map.keys()) == set(seen_ids)
    assert router.train_accuracy == 1.0
    pred = router.predict(_rec(3, "val", offset=0.02)["sender_states"])
    assert pred["pred_task_id"] == 3
    assert pred["routed_text"] == canon_map[3]
    assert 0.0 < pred["confidence"] <= 1.0


def test_domain_fewshot_prompt_anti_leakage_and_defaults() -> None:
    import pytest

    from latent_bridge.agents.qwen3_sender import (
        Qwen3SenderConfig,
        Qwen3VLSender,
        build_domain_fewshot_system_prompt,
    )

    # Verify backward-compatible defaults remain unchanged
    default_cfg = Qwen3SenderConfig()
    assert default_cfg.text_comm_mode == "goal_aligned"
    assert default_cfg.text_comm_max_new_tokens is None

    # LIBERO-Goal [0..7] vs [8, 9]
    goal_seen = [
        "open the middle drawer of the cabinet",
        "put the bowl on the stove",
        "put the wine bottle on top of the cabinet",
        "open the top drawer and put the bowl inside",
        "put the bowl on top of the cabinet",
        "push the plate to the front of the stove",
        "put the cream cheese in the bowl",
        "turn on the stove",
    ]
    goal_held = [
        "put the bowl on the plate",
        "put the wine bottle on the rack",
    ]
    goal_prompt = build_domain_fewshot_system_prompt(
        goal_seen, held_out_canonical_tasks=goal_held, suite_name="libero_goal"
    )
    for h in goal_held:
        assert h not in goal_prompt.lower()
    for s in goal_seen:
        assert s in goal_prompt

    # LIBERO-Spatial [0..7] vs [8, 9]
    spatial_seen = [
        "pick up the black bowl between the plate and the ramekin and place it on the plate",
        "pick up the black bowl next to the ramekin and place it on the plate",
        "pick up the black bowl from table center and place it on the plate",
        "pick up the black bowl on the cookie box and place it on the plate",
        "pick up the black bowl in the top drawer of the wooden cabinet and place it on the plate",
        "pick up the black bowl on the ramekin and place it on the plate",
        "pick up the black bowl next to the cookie box and place it on the plate",
        "pick up the black bowl on the stove and place it on the plate",
    ]
    spatial_held = [
        "pick up the black bowl next to the plate and place it on the plate",
        "pick up the black bowl on the wooden cabinet and place it on the plate",
    ]
    spatial_prompt = build_domain_fewshot_system_prompt(
        spatial_seen, held_out_canonical_tasks=spatial_held, suite_name="libero_spatial"
    )
    for h in spatial_held:
        assert h not in spatial_prompt.lower()

    # Leakage assertion must raise ValueError if held-out canonical text enters seen list
    with pytest.raises(ValueError, match="Anti-leakage violation"):
        build_domain_fewshot_system_prompt(
            [*goal_seen, goal_held[0]],
            held_out_canonical_tasks=goal_held,
            suite_name="libero_goal",
        )
    with pytest.raises(ValueError, match="Anti-leakage violation"):
        build_domain_fewshot_system_prompt(
            [*spatial_seen, spatial_held[1]],
            held_out_canonical_tasks=spatial_held,
            suite_name="libero_spatial",
        )

    # Verify domain_fewshot user prompt formatter works cleanly
    fs_user = Qwen3VLSender.format_text_comm_prompt(
        "open the middle drawer of the cabinet", prompt_style="domain_fewshot"
    )
    assert "lowercase imperative tabletop goal command" in fs_user


def test_s1_paraphrase_yamls_match_gen_v1_exactly() -> None:
    import yaml

    ref = yaml.safe_load(
        Path("benchmarks/configs/experiments/01_protocols/goal_latent_xattn_k32.yaml").read_text(encoding="utf-8")
    )
    ref_para = {int(k): str(v) for k, v in ref["paraphrase_prompts"].items()}
    assert len(ref_para) == 10

    for cfg_name in (
        "benchmarks/configs/experiments/05_ablations/goal_ablation_warmstart_ortho.yaml",
        "benchmarks/configs/experiments/05_ablations/goal_ablation_scratch_ortho.yaml",
    ):
        cand = yaml.safe_load(Path(cfg_name).read_text(encoding="utf-8"))
        cand_para = {int(k): str(v) for k, v in cand["paraphrase_prompts"].items()}
        assert cand_para == ref_para, f"Paraphrase mismatch in {cfg_name}"
        assert len(cand["causal_conditions"]) == 1
        assert cand["causal_conditions"][0]["name"] == "latent_bridge_paraphrase"
        assert cand["eval_seeds"] == list(range(10))


def test_summarize_p0_closure_sprint_tango_and_pending(tmp_path: Path) -> None:
    import importlib.util
    import sys

    script_path = Path("benchmarks/scripts/summarize_p0_closure_sprint.py").resolve()
    spec = importlib.util.spec_from_file_location("summarize_p0_closure_sprint", script_path)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = mod
    spec.loader.exec_module(mod)

    # Tango paired non-inferiority sanity check: equal proportions on N=80 -> NI at -10pp
    tn = mod.tango_paired_non_inferiority(n10=2, n01=2, n_total=80, margin=0.10)
    assert tn["non_inferior_at_005"] is True
    assert tn["tango_ci95_low"] < 0.0 < tn["tango_ci95_high"]

    # Clean partial/pending report rendering
    md_out = tmp_path / "p0_report.md"
    json_out = tmp_path / "p0_report.json"
    rc = mod.main(
        [
            "--outputs-root",
            "outputs",
            "--report-md",
            str(md_out),
            "--report-json",
            str(json_out),
        ]
    )
    assert rc == 0
    assert md_out.is_file() and json_out.is_file()
    md_text = md_out.read_text(encoding="utf-8")
    assert "## Section 1:" in md_text
    assert "## Section 2:" in md_text
    assert "## Section 3:" in md_text
    assert "## Section 4:" in md_text



