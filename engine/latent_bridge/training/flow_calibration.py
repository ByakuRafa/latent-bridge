"""Frozen-VLA LatentBridge flow-matching calibration loop (LIBERO Phase 2 v4 parity)."""

from __future__ import annotations

import math
import random
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Mapping, Sequence

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import WeightedRandomSampler

from latent_bridge.core.manifests import CheckpointManifest
from latent_bridge.training.checkpoint import save_checkpoint_atomic


@dataclass(frozen=True)
class FlowCalibrationConfig:
    """Hyperparameters for frozen-VLA LatentBridge calibration."""

    epochs: int = 16
    bridge_lr: float = 8e-5
    alpha_lr: float = 2e-3
    weight_decay: float = 1e-2
    grad_clip_norm: float = 1.0
    warmup_ratio: float = 0.1
    min_warmup_steps: int = 5
    alpha_min: float = 0.15
    alpha_max: float = 0.85
    alpha_init: float = 0.35
    margin_target: float = 0.35
    floor_margin: float = 0.05
    weight_margin: float = 1.0
    weight_floor: float = 0.5
    weight_ortho: float = 0.25
    weight_l16_anchor: float = 0.05
    oracle_distill_weight: float = 0.0
    vlm_repr_distill_weight: float = 0.0
    geometry_preserve_weight: float = 0.0
    sender_noise_std: float = 0.0
    balanced_task_sampling: bool = False
    grad_accum_steps: int = 1
    eval_every_epochs: int = 2
    seed: int = 42

    def __post_init__(self) -> None:
        if self.epochs <= 0:
            raise ValueError(f"epochs must be positive, got {self.epochs}")
        if self.bridge_lr <= 0 or self.alpha_lr <= 0:
            raise ValueError("Learning rates must be positive.")
        if not (0.0 <= self.alpha_min < self.alpha_max <= 1.0):
            raise ValueError(f"Invalid alpha bounds: [{self.alpha_min}, {self.alpha_max}]")
        if not (self.alpha_min <= self.alpha_init <= self.alpha_max):
            raise ValueError(
                f"alpha_init={self.alpha_init} must lie in [{self.alpha_min}, {self.alpha_max}]"
            )
        if self.grad_accum_steps <= 0:
            raise ValueError("grad_accum_steps must be positive.")
        if (
            self.oracle_distill_weight < 0.0
            or self.vlm_repr_distill_weight < 0.0
            or self.geometry_preserve_weight < 0.0
            or self.sender_noise_std < 0.0
        ):
            raise ValueError(
                "oracle_distill_weight, vlm_repr_distill_weight, geometry_preserve_weight, "
                "and sender_noise_std must be >= 0."
            )


class AlphaGate(nn.Module):
    """Learnable bounded injection gate alpha in [alpha_min, alpha_max]."""

    def __init__(
        self,
        *,
        alpha_min: float = 0.15,
        alpha_max: float = 0.85,
        alpha_init: float = 0.35,
    ) -> None:
        super().__init__()
        self.alpha_min = float(alpha_min)
        self.alpha_max = float(alpha_max)
        init_p = (float(alpha_init) - self.alpha_min) / (self.alpha_max - self.alpha_min)
        init_p = min(max(init_p, 1e-4), 1.0 - 1e-4)
        init_logit = math.log(init_p / (1.0 - init_p))
        self.alpha_logit = nn.Parameter(torch.tensor(init_logit, dtype=torch.float32))

    def forward(self) -> torch.Tensor:
        return self.alpha_min + (self.alpha_max - self.alpha_min) * torch.sigmoid(self.alpha_logit)


@dataclass(frozen=True)
class CalibrationLossBreakdown:
    """Scalar loss breakdown for a single calibration step."""

    total_loss: torch.Tensor
    fm_matched: torch.Tensor
    sep_margin: torch.Tensor
    sep_floor: torch.Tensor
    ortho: torch.Tensor
    l16_anchor: torch.Tensor
    z_cos_tok: torch.Tensor
    z_cos_pool: torch.Tensor
    oracle_distill: torch.Tensor
    geometry_preserve: torch.Tensor
    vlm_repr_distill: torch.Tensor


@dataclass(frozen=True)
class FlowCalibrationResult:
    """Summary of a completed LatentBridge calibration run."""

    best_epoch: int
    best_val_score: float
    alpha_calibrated: float
    global_step: int
    checkpoint_path: Path | None
    history: list[dict[str, Any]] = field(default_factory=list)


def assert_receiver_frozen(receiver_module: nn.Module) -> None:
    """Fail-closed check ensuring the receiver VLA has 0 trainable parameters."""
    trainable = sum(p.numel() for p in receiver_module.parameters() if p.requires_grad)
    if trainable != 0:
        raise AssertionError(
            f"Receiver must be 100% frozen (0 trainable params), found {trainable}."
        )


def build_cosine_warmup_scheduler(
    optimizer: torch.optim.Optimizer,
    *,
    num_warmup_steps: int,
    num_training_steps: int,
) -> torch.optim.lr_scheduler.LambdaLR:
    """Cosine decay with linear warmup matching transformers.get_cosine_schedule_with_warmup."""
    warmup = max(0, int(num_warmup_steps))
    total = max(1, int(num_training_steps))

    def _lr_lambda(current_step: int) -> float:
        if current_step < warmup and warmup > 0:
            return float(current_step) / float(warmup)
        progress = float(current_step - warmup) / float(max(1, total - warmup))
        progress = min(max(progress, 0.0), 1.0)
        return max(0.0, 0.5 * (1.0 + math.cos(math.pi * progress)))

    return torch.optim.lr_scheduler.LambdaLR(optimizer, _lr_lambda)


@torch.no_grad()
def compute_sender_geometry_matrix(
    sender_states: torch.Tensor,
    sender_valid_mask: torch.Tensor,
) -> torch.Tensor:
    """Compute detached [B, B] pairwise cosine similarity of pooled sender states."""
    mask = (
        sender_valid_mask.to(device=sender_states.device, dtype=torch.float32)
        .unsqueeze(1)
        .unsqueeze(-1)
    )
    pooled_seq = (sender_states.float() * mask).sum(dim=2) / mask.sum(dim=2).clamp(min=1.0)
    pooled_flat = F.normalize(pooled_seq.reshape(sender_states.shape[0], -1), p=2, dim=-1)
    return (pooled_flat @ pooled_flat.T).detach()


def compute_calibration_losses(
    *,
    fm_matched: torch.Tensor,
    fm_swapped: torch.Tensor,
    fm_floor: torch.Tensor,
    z_matched: torch.Tensor,
    z_swapped: torch.Tensor,
    swap_idx: Sequence[int] | torch.Tensor,
    config: FlowCalibrationConfig,
    l16_probe: torch.Tensor | None = None,
    target_l16: torch.Tensor | None = None,
    num_tasks: int = 3,
    v_pred_bridge: torch.Tensor | None = None,
    v_pred_oracle: torch.Tensor | None = None,
    repr_bridge: torch.Tensor | None = None,
    repr_oracle: torch.Tensor | None = None,
    sender_sim_matrix: torch.Tensor | None = None,
) -> CalibrationLossBreakdown:
    """Compute flow-matching + margin + ortho/geometry-preserve + L16 + oracle-distill loss."""
    if num_tasks > 1 and fm_matched.shape[0] >= num_tasks and fm_matched.shape[0] % num_tasks == 0:
        l_fm_matched = sum(fm_matched[t::num_tasks].mean() for t in range(num_tasks)) / float(
            num_tasks
        )
    else:
        l_fm_matched = fm_matched.mean()

    l_sep_margin = F.relu(config.margin_target - (fm_swapped - fm_matched)).mean()
    l_sep_floor = F.relu((fm_floor + config.floor_margin) - fm_swapped).mean()

    z_cos_tok = F.cosine_similarity(z_matched, z_swapped, dim=-1).mean()
    z_pool = F.normalize(z_matched.mean(dim=1), p=2, dim=-1)
    idx_tensor = (
        swap_idx
        if isinstance(swap_idx, torch.Tensor)
        else torch.as_tensor(list(swap_idx), dtype=torch.long, device=z_pool.device)
    )
    z_cos_pool = F.cosine_similarity(z_pool, z_pool[idx_tensor], dim=-1).mean()
    l_ortho = F.relu(z_cos_tok) + 0.5 * F.relu(z_cos_pool)

    if l16_probe is not None and target_l16 is not None:
        l_l16_anchor = F.mse_loss(l16_probe, target_l16)
    else:
        l_l16_anchor = z_matched.new_zeros((), dtype=torch.float32)

    if (
        config.oracle_distill_weight > 0.0
        and v_pred_bridge is not None
        and v_pred_oracle is not None
    ):
        l_oracle_distill = F.mse_loss(v_pred_bridge.float(), v_pred_oracle.detach().float())
    else:
        l_oracle_distill = z_matched.new_zeros((), dtype=torch.float32)

    if (
        config.vlm_repr_distill_weight > 0.0
        and repr_bridge is not None
        and repr_oracle is not None
    ):
        l_vlm_repr_distill = F.mse_loss(repr_bridge.float(), repr_oracle.detach().float())
    else:
        l_vlm_repr_distill = z_matched.new_zeros((), dtype=torch.float32)

    bsz = z_pool.shape[0]
    if config.geometry_preserve_weight > 0.0 and sender_sim_matrix is not None and bsz >= 2:
        off_diag = ~torch.eye(bsz, dtype=torch.bool, device=z_pool.device)
        sim_z = z_pool @ z_pool.T
        sim_sender = sender_sim_matrix.to(device=z_pool.device, dtype=sim_z.dtype).detach()
        l_geom = F.mse_loss(sim_z[off_diag], sim_sender[off_diag])
    else:
        l_geom = z_matched.new_zeros((), dtype=torch.float32)

    total_loss = (
        l_fm_matched
        + config.weight_margin * (l_sep_margin + config.weight_floor * l_sep_floor)
        + config.weight_ortho * l_ortho
        + config.weight_l16_anchor * l_l16_anchor
        + config.oracle_distill_weight * l_oracle_distill
        + config.vlm_repr_distill_weight * l_vlm_repr_distill
        + config.geometry_preserve_weight * l_geom
    )
    return CalibrationLossBreakdown(
        total_loss=total_loss,
        fm_matched=l_fm_matched,
        sep_margin=l_sep_margin,
        sep_floor=l_sep_floor,
        ortho=l_ortho,
        l16_anchor=l_l16_anchor,
        z_cos_tok=z_cos_tok,
        z_cos_pool=z_cos_pool,
        oracle_distill=l_oracle_distill,
        geometry_preserve=l_geom,
        vlm_repr_distill=l_vlm_repr_distill,
    )


def _build_balanced_microbatches(
    train_by_task: Mapping[int, Sequence[dict[str, Any]]],
    *,
    task_ids: Sequence[int],
    pairs_per_mb: int,
    rng: random.Random,
) -> list[list[dict[str, Any]]]:
    min_count = min(len(train_by_task[tid]) for tid in task_ids)
    idx_by_t = {tid: list(range(len(train_by_task[tid]))) for tid in task_ids}
    for tid in task_ids:
        rng.shuffle(idx_by_t[tid])

    microbatches: list[list[dict[str, Any]]] = []
    for k_start in range(0, min_count - (min_count % pairs_per_mb), pairs_per_mb):
        mb: list[dict[str, Any]] = []
        for off in range(pairs_per_mb):
            for tid in task_ids:
                mb.append(train_by_task[tid][idx_by_t[tid][k_start + off]])
        microbatches.append(mb)
    return microbatches


def compute_balanced_sample_weights(
    train_records: Sequence[Mapping[str, Any]],
) -> torch.Tensor:
    """Compute per-record sampling weights balancing primary vs extra suites and per-task counts.

    When multiple suites exist (e.g. `libero_goal` + extra suites), allocates 50% probability mass
    to the primary suite (`task_id < 100`) and divides the remaining 50% evenly across extra
    suites, then divides uniformly across tasks within each suite and records within each task.
    When only a single suite exists, weights each record inversely proportional to its task count.
    """
    n = len(train_records)
    if n == 0:
        return torch.zeros((0,), dtype=torch.double)

    suite_tasks: dict[str, dict[int, list[int]]] = {}
    for idx, rec in enumerate(train_records):
        tid = int(rec["task_id"])
        suite = str(rec.get("suite") or ("primary" if tid < 100 else "extra"))
        suite_tasks.setdefault(suite, {}).setdefault(tid, []).append(idx)

    weights = torch.zeros((n,), dtype=torch.double)
    suites = sorted(suite_tasks.keys())
    if len(suites) <= 1:
        only_tasks = suite_tasks[suites[0]]
        n_tasks = float(len(only_tasks))
        for indices in only_tasks.values():
            w = 1.0 / (n_tasks * float(len(indices)))
            for idx in indices:
                weights[idx] = w
        return weights

    # Identify primary suite as the one containing the smallest task_id (< 100)
    primary_suite = min(suites, key=lambda s: min(suite_tasks[s].keys()))
    extra_suites = [s for s in suites if s != primary_suite]
    suite_mass: dict[str, float] = {primary_suite: 0.5}
    for s in extra_suites:
        suite_mass[s] = 0.5 / float(len(extra_suites))

    for s_name, tasks_map in suite_tasks.items():
        n_tasks = float(len(tasks_map))
        s_mass = suite_mass[s_name]
        for indices in tasks_map.values():
            w = s_mass / (n_tasks * float(len(indices)))
            for idx in indices:
                weights[idx] = w
    return weights


def _build_weighted_microbatches(
    train_records: Sequence[dict[str, Any]],
    *,
    sample_weights: torch.Tensor,
    batch_size: int,
    num_samples_per_epoch: int,
    generator: torch.Generator,
) -> list[list[dict[str, Any]]]:
    sampler = WeightedRandomSampler(
        weights=sample_weights,
        num_samples=num_samples_per_epoch,
        replacement=True,
        generator=generator,
    )
    sampled_indices = list(sampler)
    microbatches: list[list[dict[str, Any]]] = []
    eff_bsz = max(2, min(int(batch_size), len(sampled_indices)))
    for start in range(0, len(sampled_indices) - (len(sampled_indices) % eff_bsz), eff_bsz):
        microbatches.append([train_records[i] for i in sampled_indices[start : start + eff_bsz]])
    return microbatches


def _task_aware_swap_indices(
    mb_recs: Sequence[Mapping[str, Any]],
    rng: random.Random,
) -> list[int]:
    bsz = len(mb_recs)
    tids = [int(r["task_id"]) for r in mb_recs]
    swap_idx: list[int] = []
    for i, tid in enumerate(tids):
        candidates = [j for j, other_tid in enumerate(tids) if other_tid != tid]
        if candidates:
            swap_idx.append(rng.choice(candidates))
        else:
            swap_idx.append((i + 1) % bsz)
    return swap_idx


def _derangement_swap_indices(batch_size: int, num_tasks: int, shift_step: int) -> list[int]:
    if num_tasks <= 1 or batch_size % num_tasks != 0:
        return [(i + 1) % batch_size for i in range(batch_size)]
    shift = 1 + (shift_step % (num_tasks - 1))
    return [
        (i // num_tasks) * num_tasks + ((i % num_tasks) + shift) % num_tasks
        for i in range(batch_size)
    ]


def run_flow_calibration(
    *,
    bridge: nn.Module,
    receiver_wrapper: Any,
    train_records: Sequence[dict[str, Any]],
    val_records: Sequence[dict[str, Any]],
    config: FlowCalibrationConfig,
    manifest: CheckpointManifest,
    checkpoint_path: Path | str | None = None,
    alpha_gate: AlphaGate | None = None,
    pairs_per_mb: int = 2,
    sample_noise_fn: Callable[[tuple[int, ...], torch.device], torch.Tensor] | None = None,
    sample_time_fn: Callable[[int, torch.device], torch.Tensor] | None = None,
    device: torch.device | str = "cpu",
) -> FlowCalibrationResult:
    """Run frozen-VLA LatentBridge calibration over cached VL prefixes & sender states."""
    dev = torch.device(device)
    bridge.to(dev)
    if hasattr(receiver_wrapper, "policy"):
        assert_receiver_frozen(receiver_wrapper.policy)
    elif isinstance(receiver_wrapper, nn.Module):
        assert_receiver_frozen(receiver_wrapper)

    gate = (
        alpha_gate
        if alpha_gate is not None
        else AlphaGate(
            alpha_min=config.alpha_min,
            alpha_max=config.alpha_max,
            alpha_init=config.alpha_init,
        )
    ).to(dev)

    train_by_task: dict[int, list[dict[str, Any]]] = {}
    for rec in train_records:
        train_by_task.setdefault(int(rec["task_id"]), []).append(rec)
    task_ids = sorted(train_by_task.keys())
    num_tasks = len(task_ids)

    min_per_task = min(len(train_by_task[t]) for t in task_ids)
    weighted_batch_size = max(8, min(16, len(train_records)))
    sample_weights = (
        compute_balanced_sample_weights(train_records) if config.balanced_task_sampling else None
    )
    if config.balanced_task_sampling:
        weighted_epoch_samples = max(weighted_batch_size, len(train_records))
        num_mb = max(1, weighted_epoch_samples // weighted_batch_size)
    else:
        weighted_epoch_samples = 0
        num_mb = max(1, (min_per_task // pairs_per_mb))
    opt_steps_per_ep = max(1, math.ceil(num_mb / config.grad_accum_steps))
    total_opt_steps = opt_steps_per_ep * config.epochs
    warmup_steps = max(config.min_warmup_steps, int(total_opt_steps * config.warmup_ratio))

    optimizer = torch.optim.AdamW(
        [
            {"params": list(bridge.parameters()), "lr": config.bridge_lr},
            {"params": [gate.alpha_logit], "lr": config.alpha_lr},
        ],
        weight_decay=config.weight_decay,
    )
    scheduler = build_cosine_warmup_scheduler(
        optimizer,
        num_warmup_steps=warmup_steps,
        num_training_steps=total_opt_steps,
    )

    if sample_noise_fn is None:
        sample_noise_fn = receiver_wrapper.vlm_flow.sample_noise
    if sample_time_fn is None:
        sample_time_fn = receiver_wrapper.vlm_flow.sample_time

    rng = random.Random(config.seed + 707)
    sampler_gen = torch.Generator(device="cpu").manual_seed(config.seed + 1337)
    history: list[dict[str, Any]] = []
    best_val_score = float("inf")
    best_epoch = 0
    best_alpha = float(gate().item())
    global_step = 0
    saved_ckpt: Path | None = None

    for ep_i in range(config.epochs):
        bridge.train()
        gate.train()
        if config.balanced_task_sampling and sample_weights is not None:
            microbatches = _build_weighted_microbatches(
                train_records,
                sample_weights=sample_weights,
                batch_size=weighted_batch_size,
                num_samples_per_epoch=weighted_epoch_samples,
                generator=sampler_gen,
            )
        else:
            microbatches = _build_balanced_microbatches(
                train_by_task, task_ids=task_ids, pairs_per_mb=pairs_per_mb, rng=rng
            )
        optimizer.zero_grad(set_to_none=True)
        tr_m, tr_sw, tr_fl, tr_zcos, tr_ora, tr_geom, tr_repr = [], [], [], [], [], [], []

        for mb_idx, mb_recs in enumerate(microbatches):
            bsz_mb = len(mb_recs)
            swap_idx = (
                _task_aware_swap_indices(mb_recs, rng)
                if config.balanced_task_sampling
                else _derangement_swap_indices(bsz_mb, num_tasks, mb_idx)
            )

            max_s = max(int(r["sender_states"].shape[1]) for r in mb_recs)
            num_layers, _, d_in = mb_recs[0]["sender_states"].shape
            st_b = torch.zeros((bsz_mb, num_layers, max_s, d_in), dtype=torch.float32, device=dev)
            mk_b = torch.zeros((bsz_mb, max_s), dtype=torch.bool, device=dev)
            for b_i, r in enumerate(mb_recs):
                s_len = int(r["sender_states"].shape[1])
                st_b[b_i, :, :s_len, :] = r["sender_states"].to(device=dev, dtype=torch.float32)
                mk_b[b_i, :s_len] = True

            act_b = torch.stack([r["action_chunk_norm"] for r in mb_recs], dim=0).to(dev)
            pad_b = torch.stack([r["action_is_pad"] for r in mb_recs], dim=0).to(dev)
            vl_caches = [r["vl_cache"] for r in mb_recs]

            xp_b = (
                torch.stack([r["x_probe"] for r in mb_recs], dim=0).to(dev)
                if "x_probe" in mb_recs[0]
                else None
            )
            tp_b = (
                torch.stack([r["t_probe"] for r in mb_recs], dim=0).to(dev)
                if "t_probe" in mb_recs[0]
                else None
            )
            tl16_b = (
                torch.stack([r["target_l16"] for r in mb_recs], dim=0).to(dev)
                if "target_l16" in mb_recs[0]
                else None
            )

            sender_sim = (
                compute_sender_geometry_matrix(st_b, mk_b)
                if config.geometry_preserve_weight > 0.0
                else None
            )
            st_in = st_b
            if config.sender_noise_std > 0.0:
                valid_vals = st_b.masked_select(mk_b[:, None, :, None])
                h_std = (
                    valid_vals.std().clamp(min=1e-6)
                    if valid_vals.numel() > 1
                    else st_b.std().clamp(min=1e-6)
                )
                noise_h = torch.randn_like(st_b) * (config.sender_noise_std * h_std)
                st_in = st_b + noise_h * mk_b[:, None, :, None].float()

            z_b = bridge(st_in, mk_b)
            z_sw = z_b[swap_idx]
            a_cur = gate()

            noise_fm = sample_noise_fn(
                (bsz_mb, receiver_wrapper.chunk_size, receiver_wrapper.max_action_dim),
                dev,
            )
            time_fm = sample_time_fn(bsz_mb, dev)

            with torch.no_grad():
                fm_floor, _ = receiver_wrapper.forward_flow_matching_from_cached_vl(
                    vl_caches, act_b, pad_b, z_b.detach(), 0.0, noise_fm, time_fm
                )

            v_pred_bridge: torch.Tensor | None = None
            v_pred_oracle: torch.Tensor | None = None
            repr_bridge: torch.Tensor | None = None
            repr_oracle: torch.Tensor | None = None
            need_vel = config.oracle_distill_weight > 0.0
            need_repr = config.vlm_repr_distill_weight > 0.0
            if need_vel or need_repr:
                if not all("oracle_vl_cache" in r for r in mb_recs):
                    raise ValueError(
                        "oracle_distill_weight > 0 or vlm_repr_distill_weight > 0 requires "
                        "'oracle_vl_cache' on each record."
                    )
                oracle_vl_caches = [r["oracle_vl_cache"] for r in mb_recs]
                oracle_kwargs: dict[str, Any] = {}
                if need_vel:
                    oracle_kwargs["return_velocity"] = True
                if need_repr:
                    oracle_kwargs["return_expert_repr"] = True
                with torch.no_grad():
                    oracle_out = receiver_wrapper.forward_flow_matching_from_cached_vl(
                        oracle_vl_caches,
                        act_b,
                        pad_b,
                        z_b.detach(),
                        0.0,
                        noise_fm,
                        time_fm,
                        **oracle_kwargs,
                    )
                    if need_vel and need_repr:
                        v_pred_oracle, repr_oracle = oracle_out[2], oracle_out[3]
                    elif need_vel:
                        v_pred_oracle = oracle_out[2]
                    else:
                        repr_oracle = oracle_out[2]
                bridge_out = receiver_wrapper.forward_flow_matching_from_cached_vl(
                    vl_caches,
                    act_b,
                    pad_b,
                    z_b,
                    a_cur,
                    noise_fm,
                    time_fm,
                    x_probe=xp_b,
                    t_probe=tp_b,
                    **oracle_kwargs,
                )
                fm_matched, l16_probe = bridge_out[0], bridge_out[1]
                if need_vel and need_repr:
                    v_pred_bridge, repr_bridge = bridge_out[2], bridge_out[3]
                elif need_vel:
                    v_pred_bridge = bridge_out[2]
                else:
                    repr_bridge = bridge_out[2]
            else:
                fm_matched, l16_probe = receiver_wrapper.forward_flow_matching_from_cached_vl(
                    vl_caches,
                    act_b,
                    pad_b,
                    z_b,
                    a_cur,
                    noise_fm,
                    time_fm,
                    x_probe=xp_b,
                    t_probe=tp_b,
                )
            fm_swapped, _ = receiver_wrapper.forward_flow_matching_from_cached_vl(
                vl_caches, act_b, pad_b, z_sw, a_cur, noise_fm, time_fm
            )

            losses = compute_calibration_losses(
                fm_matched=fm_matched,
                fm_swapped=fm_swapped,
                fm_floor=fm_floor,
                z_matched=z_b,
                z_swapped=z_sw,
                swap_idx=swap_idx,
                config=config,
                l16_probe=l16_probe,
                target_l16=tl16_b,
                num_tasks=1 if config.balanced_task_sampling else num_tasks,
                v_pred_bridge=v_pred_bridge,
                v_pred_oracle=v_pred_oracle,
                repr_bridge=repr_bridge,
                repr_oracle=repr_oracle,
                sender_sim_matrix=sender_sim,
            )
            (losses.total_loss / float(config.grad_accum_steps)).backward()

            tr_m.append(float(losses.fm_matched.item()))
            tr_sw.append(float(fm_swapped.mean().item()))
            tr_fl.append(float(fm_floor.mean().item()))
            tr_zcos.append(float(losses.z_cos_pool.item()))
            tr_ora.append(float(losses.oracle_distill.item()))
            tr_geom.append(float(losses.geometry_preserve.item()))
            tr_repr.append(float(losses.vlm_repr_distill.item()))

            if ((mb_idx + 1) % config.grad_accum_steps == 0) or (mb_idx + 1 == len(microbatches)):
                torch.nn.utils.clip_grad_norm_(
                    list(bridge.parameters()) + [gate.alpha_logit],
                    config.grad_clip_norm,
                )
                optimizer.step()
                scheduler.step()
                optimizer.zero_grad(set_to_none=True)
                global_step += 1

        ep_num = ep_i + 1
        cur_alpha = float(gate().item())
        ep_rec: dict[str, Any] = {
            "epoch": ep_num,
            "tr_fm_matched": float(sum(tr_m) / max(1, len(tr_m))),
            "tr_fm_swapped": float(sum(tr_sw) / max(1, len(tr_sw))),
            "tr_fm_floor": float(sum(tr_fl) / max(1, len(tr_fl))),
            "tr_z_cos_pool": float(sum(tr_zcos) / max(1, len(tr_zcos))),
            "tr_oracle_distill_mse": float(sum(tr_ora) / max(1, len(tr_ora))),
            "tr_vlm_repr_distill_mse": float(sum(tr_repr) / max(1, len(tr_repr))),
            "tr_geometry_preserve": float(sum(tr_geom) / max(1, len(tr_geom))),
            "alpha": cur_alpha,
        }

        if val_records and (ep_num % config.eval_every_epochs == 0 or ep_num == config.epochs):
            val_m = _evaluate_val_split(
                bridge=bridge,
                receiver_wrapper=receiver_wrapper,
                val_records=val_records,
                alpha_val=cur_alpha,
                sample_noise_fn=sample_noise_fn,
                sample_time_fn=sample_time_fn,
                device=dev,
                compute_oracle_distill=config.oracle_distill_weight > 0.0,
                compute_vlm_repr_distill=config.vlm_repr_distill_weight > 0.0,
            )
            if config.oracle_distill_weight > 0.0 or config.vlm_repr_distill_weight > 0.0:
                val_score = (
                    val_m["val_fm_matched"]
                    + config.oracle_distill_weight * val_m["val_oracle_distill_mse"]
                    + config.vlm_repr_distill_weight * val_m["val_vlm_repr_distill_mse"]
                    + 0.5 * max(0.0, 0.25 - val_m["val_fm_margin"])
                )
            else:
                val_score = (
                    val_m["val_fm_matched"]
                    + 0.5 * max(0.0, 0.25 - val_m["val_fm_margin"])
                    + 0.1 * max(0.0, val_m["val_z_cos_pool"] - 0.10)
                )
            ep_rec.update(val_m)
            ep_rec["val_score"] = val_score
            if cur_alpha >= config.alpha_min - 1e-6 and val_score < best_val_score:
                best_val_score = val_score
                best_epoch = ep_num
                best_alpha = cur_alpha
                if checkpoint_path is not None:
                    saved_ckpt, _ = save_checkpoint_atomic(
                        checkpoint_path,
                        bridge=bridge,
                        manifest=manifest,
                        optimizer=optimizer,
                        scheduler=scheduler,
                        global_step=global_step,
                        epoch=ep_num,
                        best_metric=val_score,
                        alpha=cur_alpha,
                        alpha_logit=float(gate.alpha_logit.item()),
                    )
        history.append(ep_rec)

    if checkpoint_path is not None and saved_ckpt is None:
        saved_ckpt, _ = save_checkpoint_atomic(
            checkpoint_path,
            bridge=bridge,
            manifest=manifest,
            optimizer=optimizer,
            scheduler=scheduler,
            global_step=global_step,
            epoch=config.epochs,
            best_metric=best_val_score if math.isfinite(best_val_score) else None,
            alpha=float(gate().item()),
            alpha_logit=float(gate.alpha_logit.item()),
        )

    return FlowCalibrationResult(
        best_epoch=best_epoch or config.epochs,
        best_val_score=best_val_score if math.isfinite(best_val_score) else ep_rec["tr_fm_matched"],
        alpha_calibrated=best_alpha,
        global_step=global_step,
        checkpoint_path=saved_ckpt,
        history=history,
    )


@torch.inference_mode()
def _evaluate_val_split(
    *,
    bridge: nn.Module,
    receiver_wrapper: Any,
    val_records: Sequence[dict[str, Any]],
    alpha_val: float,
    sample_noise_fn: Callable[[tuple[int, ...], torch.device], torch.Tensor],
    sample_time_fn: Callable[[int, torch.device], torch.Tensor],
    device: torch.device,
    compute_oracle_distill: bool = False,
    compute_vlm_repr_distill: bool = False,
) -> dict[str, float]:
    bridge.eval()
    bsz = len(val_records)
    max_s = max(int(r["sender_states"].shape[1]) for r in val_records)
    num_layers, _, d_in = val_records[0]["sender_states"].shape
    st_v = torch.zeros((bsz, num_layers, max_s, d_in), dtype=torch.float32, device=device)
    mk_v = torch.zeros((bsz, max_s), dtype=torch.bool, device=device)
    for i, r in enumerate(val_records):
        s_len = int(r["sender_states"].shape[1])
        st_v[i, :, :s_len, :] = r["sender_states"].to(device=device, dtype=torch.float32)
        mk_v[i, :s_len] = True

    z_all = bridge(st_v, mk_v)
    swap_idx = [(i + 1) % bsz for i in range(bsz)]
    for i in range(bsz):
        if bsz > 1 and int(val_records[i]["task_id"]) == int(val_records[swap_idx[i]]["task_id"]):
            for j in range(bsz):
                if int(val_records[j]["task_id"]) != int(val_records[i]["task_id"]):
                    swap_idx[i] = j
                    break

    z_sw = z_all[swap_idx]
    z_cos_tok = float(F.cosine_similarity(z_all, z_sw, dim=-1).mean().item())
    z_pool = F.normalize(z_all.mean(dim=1), p=2, dim=-1)
    z_cos_pool = float(F.cosine_similarity(z_pool, z_pool[swap_idx], dim=-1).mean().item())

    act_all = torch.stack([r["action_chunk_norm"] for r in val_records], dim=0).to(device)
    pad_all = torch.stack([r["action_is_pad"] for r in val_records], dim=0).to(device)
    vc = [r["vl_cache"] for r in val_records]
    oracle_vc: list[Any] | None = None
    if compute_oracle_distill or compute_vlm_repr_distill:
        if not all("oracle_vl_cache" in r for r in val_records):
            raise ValueError(
                "oracle_distill_weight > 0 or vlm_repr_distill_weight > 0 requires "
                "'oracle_vl_cache' on validation records."
            )
        oracle_vc = [r["oracle_vl_cache"] for r in val_records]

    fm_m_acc: list[float] = []
    fm_sw_acc: list[float] = []
    fm_fl_acc: list[float] = []
    oracle_mse_acc: list[float] = []
    repr_mse_acc: list[float] = []
    val_chunk = 64
    for d_i in range(3):
        g_v = torch.Generator(device=device).manual_seed(5500 + d_i)
        n_v = torch.randn(
            (bsz, receiver_wrapper.chunk_size, receiver_wrapper.max_action_dim),
            generator=g_v,
            device=device,
            dtype=torch.float32,
        )
        t_v = torch.rand((bsz,), generator=g_v, device=device, dtype=torch.float32) * 0.90 + 0.05
        m_sum = 0.0
        sw_sum = 0.0
        fl_sum = 0.0
        ora_sum = 0.0
        repr_sum = 0.0
        for s_i in range(0, bsz, val_chunk):
            e_i = min(bsz, s_i + val_chunk)
            w = float(e_i - s_i)
            vc_s = vc[s_i:e_i]
            act_s = act_all[s_i:e_i]
            pad_s = pad_all[s_i:e_i]
            z_s = z_all[s_i:e_i]
            z_sw_s = z_sw[s_i:e_i]
            n_s = n_v[s_i:e_i]
            t_s = t_v[s_i:e_i]
            if (compute_oracle_distill or compute_vlm_repr_distill) and oracle_vc is not None:
                val_kwargs: dict[str, Any] = {}
                if compute_oracle_distill:
                    val_kwargs["return_velocity"] = True
                if compute_vlm_repr_distill:
                    val_kwargs["return_expert_repr"] = True
                br_out = receiver_wrapper.forward_flow_matching_from_cached_vl(
                    vc_s,
                    act_s,
                    pad_s,
                    z_s,
                    alpha_val,
                    n_s,
                    t_s,
                    **val_kwargs,
                )
                or_out = receiver_wrapper.forward_flow_matching_from_cached_vl(
                    oracle_vc[s_i:e_i],
                    act_s,
                    pad_s,
                    z_s,
                    0.0,
                    n_s,
                    t_s,
                    **val_kwargs,
                )
                fm_m = br_out[0]
                if compute_oracle_distill and compute_vlm_repr_distill:
                    ora_sum += float(F.mse_loss(br_out[2].float(), or_out[2].float()).item()) * w
                    repr_sum += float(F.mse_loss(br_out[3].float(), or_out[3].float()).item()) * w
                elif compute_oracle_distill:
                    ora_sum += float(F.mse_loss(br_out[2].float(), or_out[2].float()).item()) * w
                else:
                    repr_sum += float(F.mse_loss(br_out[2].float(), or_out[2].float()).item()) * w
            else:
                fm_m, _ = receiver_wrapper.forward_flow_matching_from_cached_vl(
                    vc_s, act_s, pad_s, z_s, alpha_val, n_s, t_s
                )
            fm_s, _ = receiver_wrapper.forward_flow_matching_from_cached_vl(
                vc_s, act_s, pad_s, z_sw_s, alpha_val, n_s, t_s
            )
            fm_f, _ = receiver_wrapper.forward_flow_matching_from_cached_vl(
                vc_s, act_s, pad_s, z_s, 0.0, n_s, t_s
            )
            m_sum += float(fm_m.mean().item()) * w
            sw_sum += float(fm_s.mean().item()) * w
            fl_sum += float(fm_f.mean().item()) * w
        fm_m_acc.append(m_sum / float(max(1, bsz)))
        fm_sw_acc.append(sw_sum / float(max(1, bsz)))
        fm_fl_acc.append(fl_sum / float(max(1, bsz)))
        if compute_oracle_distill:
            oracle_mse_acc.append(ora_sum / float(max(1, bsz)))
        if compute_vlm_repr_distill:
            repr_mse_acc.append(repr_sum / float(max(1, bsz)))

    val_m = float(sum(fm_m_acc) / len(fm_m_acc))
    val_sw = float(sum(fm_sw_acc) / len(fm_sw_acc))
    val_fl = float(sum(fm_fl_acc) / len(fm_fl_acc))
    return {
        "val_fm_matched": val_m,
        "val_fm_swapped": val_sw,
        "val_fm_floor": val_fl,
        "val_fm_margin": val_sw - val_m,
        "val_z_cos_tok": z_cos_tok,
        "val_z_cos_pool": z_cos_pool,
        "val_oracle_distill_mse": (
            float(sum(oracle_mse_acc) / len(oracle_mse_acc)) if oracle_mse_acc else 0.0
        ),
        "val_vlm_repr_distill_mse": (
            float(sum(repr_mse_acc) / len(repr_mse_acc)) if repr_mse_acc else 0.0
        ),
    }


def calibrate_learned_null_latent(
    *,
    bridge: nn.Module,
    receiver_wrapper: Any,
    records: Sequence[dict[str, Any]],
    alpha: float = 0.35,
    num_steps: int = 20,
    lr: float = 1e-2,
    seed: int = 42,
    batch_size: int = 32,
    sample_noise_fn: Callable[[tuple[int, ...], torch.device], torch.Tensor] | None = None,
    sample_time_fn: Callable[[int, torch.device], torch.Tensor] | None = None,
    device: torch.device | str = "cpu",
) -> torch.Tensor:
    """Fit a single scene-independent unit-L2 vector scaled by `bridge.gamma` with frozen receiver.

    Used by the `learned_null` causal control condition to separate constant latent-injection bias
    from scene-conditioned semantic communication.
    """
    if not records:
        raise ValueError("calibrate_learned_null_latent requires at least one calibration record.")
    dev = torch.device(device)
    if hasattr(receiver_wrapper, "policy"):
        assert_receiver_frozen(receiver_wrapper.policy)
    elif isinstance(receiver_wrapper, nn.Module):
        assert_receiver_frozen(receiver_wrapper)

    num_latents = int(getattr(getattr(bridge, "config", None), "num_latents", 32))
    default_d_out = getattr(receiver_wrapper, "d_vlm", 960)
    d_out = int(getattr(getattr(bridge, "config", None), "d_out", default_d_out))
    gamma_param = getattr(bridge, "gamma", None)
    gamma_scale = (
        gamma_param.detach().to(device=dev, dtype=torch.float32).abs()
        if isinstance(gamma_param, torch.Tensor)
        else torch.tensor(1.0, device=dev, dtype=torch.float32)
    )

    gen = torch.Generator(device="cpu").manual_seed(seed)
    init_vec = torch.randn((1, num_latents, d_out), generator=gen, dtype=torch.float32).to(dev)
    null_raw = nn.Parameter(init_vec)
    opt = torch.optim.AdamW([null_raw], lr=lr, weight_decay=0.0)

    if sample_noise_fn is None:
        sample_noise_fn = receiver_wrapper.vlm_flow.sample_noise
    if sample_time_fn is None:
        sample_time_fn = receiver_wrapper.vlm_flow.sample_time

    n_total = len(records)
    eff_bsz = min(n_total, max(1, int(batch_size)))

    for _ in range(max(1, int(num_steps))):
        if n_total <= eff_bsz:
            mb_records = records
        else:
            idx = torch.randperm(n_total, generator=gen)[:eff_bsz].tolist()
            mb_records = [records[i] for i in idx]
        bsz = len(mb_records)
        act_all = torch.stack([r["action_chunk_norm"] for r in mb_records], dim=0).to(dev)
        pad_all = torch.stack([r["action_is_pad"] for r in mb_records], dim=0).to(dev)
        vc = [r["vl_cache"] for r in mb_records]

        opt.zero_grad(set_to_none=True)
        z_unit = F.normalize(null_raw, p=2, dim=-1)
        z_null = (z_unit * gamma_scale).expand(bsz, -1, -1)
        n_t = sample_noise_fn(
            (bsz, receiver_wrapper.chunk_size, receiver_wrapper.max_action_dim),
            dev,
        )
        t_t = sample_time_fn(bsz, dev)
        fm_loss, _ = receiver_wrapper.forward_flow_matching_from_cached_vl(
            vc, act_all, pad_all, z_null, float(alpha), n_t, t_t
        )
        loss = fm_loss.mean()
        loss.backward()
        opt.step()

    with torch.no_grad():
        z_final = F.normalize(null_raw.detach(), p=2, dim=-1) * gamma_scale
    return z_final.detach()
