"""N:1 reactive dual-rate VLM->VLA controller with structured VLA->VLM feedback."""

from __future__ import annotations

import time
from dataclasses import asdict, dataclass
from typing import Any, Callable, Dict, List, Literal, Optional, Sequence, Tuple

import numpy as np
import torch

ControllerCondition = Literal["vla_alone", "text_comm", "latent"]


@dataclass(frozen=True)
class DualRateConfig:
    """Configuration for the N:1 dual-rate VLM->VLA control loop."""

    fast_to_slow_ratio: int = 10
    stall_threshold: float = 0.25
    jump_threshold: float = 12.0
    seed: int = 42

    def __post_init__(self) -> None:
        if self.fast_to_slow_ratio < 1:
            raise ValueError(f"fast_to_slow_ratio must be >= 1, got {self.fast_to_slow_ratio}")


@dataclass
class VLAExecutionFeedback:
    """Structured fast-window execution summary propagated from VLA to VLM on slow refresh."""

    slow_cycle_idx: int
    fast_steps_executed: int
    current_state: List[float]
    state_displacement_l2: float
    executed_actions_summary: Dict[str, Any]
    progress_estimate: float
    detected_stall_or_failure: bool
    anomaly_reason: str

    def to_prompt_block(self) -> str:
        """Render feedback as a structured text block for the slow VLM prompt."""
        st_round = [round(x, 2) for x in self.current_state]
        mean_act = [round(x, 2) for x in self.executed_actions_summary.get("mean_action", [])]
        status_tag = (
            f"ALERT ({self.anomaly_reason})" if self.detected_stall_or_failure else "NOMINAL"
        )
        return (
            f"[VLA->VLM Structured Feedback | Cycle {self.slow_cycle_idx}]\n"
            f"  - Fast Reactive Steps Executed : {self.fast_steps_executed}\n"
            f"  - Latest Robot Joint State     : {st_round}\n"
            f"  - {self.fast_steps_executed}-Step State Displacement : "
            f"{self.state_displacement_l2:.3f}\n"
            f"  - Executed Actions Mean        : {mean_act} "
            f"(step_L2_mean={self.executed_actions_summary.get('mean_action_l2', 0.0):.3f})\n"
            f"  - Estimated Task Progress      : {100.0 * self.progress_estimate:.1f}%\n"
            f"  - Execution Health Status      : {status_tag}"
        )


@dataclass(frozen=True)
class SlowContext:
    """Payload passed to slow VLM/bridge callables at each slow refresh cycle."""

    cycle_idx: int
    fast_step_idx: int
    base_task_goal: str
    observation: Dict[str, Any]
    feedback: Optional[VLAExecutionFeedback]


def build_vla_feedback_from_window(
    slow_cycle_idx: int,
    states_window: Sequence[torch.Tensor],
    actions_window: Sequence[torch.Tensor],
    step_idx: int,
    total_episode_steps: int,
    *,
    perturbation_occurred: bool = False,
    stall_threshold: float = 0.25,
    jump_threshold: float = 12.0,
) -> VLAExecutionFeedback:
    """Summarize a fast-control window into structured VLA->VLM feedback."""
    st_stack = torch.stack([s.detach().float().cpu().view(-1) for s in states_window], dim=0)
    act_stack = torch.stack([a.detach().float().cpu().view(-1) for a in actions_window], dim=0)

    disp_l2 = float((st_stack[-1] - st_stack[0]).norm().item()) if st_stack.shape[0] >= 2 else 0.0
    step_diffs = (
        (st_stack[1:] - st_stack[:-1]).norm(dim=-1) if st_stack.shape[0] >= 2 else torch.zeros(1)
    )
    max_step_jump = float(step_diffs.max().item())
    progress_est = float(np.clip(step_idx / max(1, total_episode_steps), 0.0, 1.0))

    anomaly, reason = False, "nominal_progression"
    if perturbation_occurred or max_step_jump > jump_threshold:
        anomaly = True
        reason = f"mid_cycle_perturbation_or_state_jump(max_jump={max_step_jump:.2f})"
    elif disp_l2 < stall_threshold and progress_est < 0.92:
        anomaly = True
        reason = f"motion_stall_detected(disp_l2={disp_l2:.3f})"

    summary = {
        "mean_action": act_stack.mean(dim=0).tolist(),
        "std_action": act_stack.std(dim=0, unbiased=False).tolist(),
        "mean_action_l2": float(act_stack.norm(dim=-1).mean().item()),
        "gripper_delta": (
            float((act_stack[-1, -1] - act_stack[0, -1]).item())
            if act_stack.shape[-1] >= 1
            else 0.0
        ),
    }
    return VLAExecutionFeedback(
        slow_cycle_idx=slow_cycle_idx,
        fast_steps_executed=int(act_stack.shape[0]),
        current_state=st_stack[-1].tolist(),
        state_displacement_l2=disp_l2,
        executed_actions_summary=summary,
        progress_estimate=progress_est,
        detected_stall_or_failure=anomaly,
        anomaly_reason=reason,
    )


def apply_mid_episode_perturbation(
    cameras: Dict[str, Any],
    raw_state: torch.Tensor,
    *,
    pixel_shift_px: int = 28,
    joint_delta_deg: float = 6.5,
) -> Tuple[Dict[str, Any], torch.Tensor]:
    """Apply deterministic visual shift and state jump to test mid-cycle fast reactivity."""
    pert_cams: Dict[str, Any] = {}
    for k_cam, cam_val in cameras.items():
        if isinstance(cam_val, torch.Tensor):
            shifted_t = torch.roll(cam_val, shifts=pixel_shift_px, dims=-1)
            pert_cams[k_cam] = shifted_t
        elif isinstance(cam_val, np.ndarray):
            shifted_np = np.roll(cam_val.copy(), shift=pixel_shift_px, axis=1)
            pert_cams[k_cam] = shifted_np
        else:
            from PIL import Image

            arr = np.asarray(cam_val.convert("RGB")).copy()
            shifted = np.roll(arr, shift=pixel_shift_px, axis=1)
            shifted[:, :pixel_shift_px, :] = 20
            pert_cams[k_cam] = Image.fromarray(shifted)

    pert_state = raw_state.clone().float()
    delta_vec = torch.tensor(
        [joint_delta_deg, -joint_delta_deg, 0.5 * joint_delta_deg, 0.0, 0.0, 0.0],
        device=pert_state.device,
        dtype=pert_state.dtype,
    )
    n_d = min(pert_state.shape[-1], delta_vec.numel())
    pert_state[..., :n_d] = pert_state[..., :n_d] + delta_vec[:n_d]
    return pert_cams, pert_state


class DualRateVLMVLAController:
    """Decoupled N:1 reactive VLM->VLA controller using injected slow/fast callables."""

    def __init__(
        self,
        *,
        fast_step_fn: Callable[..., Dict[str, Any]],
        slow_latent_fn: Callable[[SlowContext], Tuple[torch.Tensor, float] | torch.Tensor]
        | None = None,
        slow_text_fn: Callable[[SlowContext], Tuple[str, float] | str] | None = None,
        perturbation_fn: Callable[
            [Dict[str, Any], torch.Tensor, int], Tuple[Dict[str, Any], torch.Tensor]
        ]
        | None = None,
        config: DualRateConfig | None = None,
    ) -> None:
        self.config = config if config is not None else DualRateConfig()
        self.fast_step_fn = fast_step_fn
        self.slow_latent_fn = slow_latent_fn
        self.slow_text_fn = slow_text_fn
        self.perturbation_fn = perturbation_fn

    @torch.inference_mode()
    def run_episode_window(
        self,
        *,
        condition: ControllerCondition,
        base_task_goal: str,
        step_observations: Sequence[Dict[str, Any]],
        alpha: float = 1.0,
        inject_perturbation_at_step: Optional[int] = None,
    ) -> Dict[str, Any]:
        """Execute an N:1 dual-rate rollout over a sequence of observations."""
        if condition not in {"vla_alone", "text_comm", "latent"}:
            raise ValueError(
                f"Unsupported condition={condition!r}; "
                "expected 'vla_alone', 'text_comm', or 'latent'."
            )
        if not step_observations:
            raise ValueError("step_observations must be non-empty.")

        ratio = self.config.fast_to_slow_ratio
        total_steps = len(step_observations)

        active_z_latent: Optional[torch.Tensor] = None
        active_task_prompt: str = base_task_goal
        slow_call_count = 0
        fast_call_count = 0
        virtual_clock_ms = 0.0
        last_latent_birth_ms = 0.0

        window_states: list[torch.Tensor] = []
        window_actions: list[torch.Tensor] = []
        window_perturbed = False
        latest_feedback: Optional[VLAExecutionFeedback] = None

        step_logs: list[dict[str, Any]] = []
        feedback_logs: list[dict[str, Any]] = []
        slow_latents_history: list[torch.Tensor] = []

        for fast_step_idx, obs in enumerate(step_observations):
            cycle_idx = fast_step_idx // ratio
            context_age = fast_step_idx % ratio
            cams_cur = dict(obs["cameras"])
            raw_state = obs["state"]
            state_cur = (
                raw_state
                if isinstance(raw_state, torch.Tensor)
                else torch.as_tensor(raw_state, dtype=torch.float32)
            )

            if context_age == 0 and fast_step_idx > 0:
                latest_feedback = build_vla_feedback_from_window(
                    slow_cycle_idx=cycle_idx - 1,
                    states_window=window_states,
                    actions_window=window_actions,
                    step_idx=fast_step_idx,
                    total_episode_steps=int(obs.get("total_episode_steps", total_steps)),
                    perturbation_occurred=window_perturbed,
                    stall_threshold=self.config.stall_threshold,
                    jump_threshold=self.config.jump_threshold,
                )
                feedback_logs.append(asdict(latest_feedback))
                window_states = []
                window_actions = []
                window_perturbed = False

            slow_ms_this_step = 0.0
            if context_age == 0:
                slow_ctx = SlowContext(
                    cycle_idx=cycle_idx,
                    fast_step_idx=fast_step_idx,
                    base_task_goal=base_task_goal,
                    observation=obs,
                    feedback=latest_feedback,
                )
                if condition == "vla_alone":
                    active_z_latent = None
                    active_task_prompt = base_task_goal
                elif condition == "text_comm":
                    if self.slow_text_fn is None:
                        raise RuntimeError("slow_text_fn is required for condition='text_comm'.")
                    slow_call_count += 1
                    t0 = time.perf_counter()
                    text_res = self.slow_text_fn(slow_ctx)
                    measured_ms = (time.perf_counter() - t0) * 1000.0
                    if isinstance(text_res, tuple):
                        subtask_txt, reported_ms = text_res
                        slow_ms_this_step = float(reported_ms)
                    else:
                        subtask_txt = str(text_res)
                        slow_ms_this_step = measured_ms
                    active_z_latent = None
                    active_task_prompt = f"{base_task_goal}. Current step: {subtask_txt}"
                elif condition == "latent":
                    if self.slow_latent_fn is None:
                        raise RuntimeError("slow_latent_fn is required for condition='latent'.")
                    slow_call_count += 1
                    t0 = time.perf_counter()
                    lat_res = self.slow_latent_fn(slow_ctx)
                    measured_ms = (time.perf_counter() - t0) * 1000.0
                    if isinstance(lat_res, tuple):
                        active_z_latent, reported_ms = lat_res
                        slow_ms_this_step = float(reported_ms)
                    else:
                        active_z_latent = lat_res
                        slow_ms_this_step = measured_ms
                    active_task_prompt = base_task_goal
                    slow_latents_history.append(active_z_latent.detach().cpu())

                virtual_clock_ms += slow_ms_this_step
                last_latent_birth_ms = virtual_clock_ms

            is_perturbed_step = (
                inject_perturbation_at_step is not None
                and fast_step_idx == inject_perturbation_at_step
            )
            if is_perturbed_step:
                if self.perturbation_fn is not None:
                    cams_exec, state_exec = self.perturbation_fn(cams_cur, state_cur, fast_step_idx)
                else:
                    cams_exec, state_exec = apply_mid_episode_perturbation(cams_cur, state_cur)
                window_perturbed = True
            else:
                cams_exec, state_exec = cams_cur, state_cur

            tf0 = time.perf_counter()
            pred_out = self.fast_step_fn(
                cameras=cams_exec,
                raw_state=state_exec,
                task_text=active_task_prompt,
                z_latent=active_z_latent,
                alpha=alpha,
                fast_step_idx=fast_step_idx,
                cycle_idx=cycle_idx,
                context_age=context_age,
            )
            fast_ms = (time.perf_counter() - tf0) * 1000.0
            fast_call_count += 1
            virtual_clock_ms += fast_ms

            action_tensor = pred_out.get("action_step_unnorm", pred_out.get("action_step_norm"))
            if action_tensor is None:
                raise KeyError(
                    "fast_step_fn must return 'action_step_unnorm' or 'action_step_norm'."
                )
            action_vec = (
                action_tensor[0].detach().cpu()
                if action_tensor.ndim > 1
                else action_tensor.detach().cpu()
            )
            window_states.append(state_exec)
            window_actions.append(action_vec)

            step_logs.append(
                {
                    "fast_step_idx": fast_step_idx,
                    "cycle_idx": cycle_idx,
                    "context_age": context_age,
                    "slow_latency_ms": slow_ms_this_step,
                    "fast_latency_ms": fast_ms,
                    "context_age_ms": (
                        (virtual_clock_ms - last_latent_birth_ms)
                        if condition != "vla_alone"
                        else 0.0
                    ),
                    "perturbed": is_perturbed_step,
                    "task_prompt": active_task_prompt,
                    "pred_action": action_vec,
                }
            )

        if window_states and window_actions:
            final_fb = build_vla_feedback_from_window(
                slow_cycle_idx=(total_steps - 1) // ratio,
                states_window=window_states,
                actions_window=window_actions,
                step_idx=total_steps,
                total_episode_steps=int(
                    step_observations[-1].get("total_episode_steps", total_steps)
                ),
                perturbation_occurred=window_perturbed,
                stall_threshold=self.config.stall_threshold,
                jump_threshold=self.config.jump_threshold,
            )
            feedback_logs.append(asdict(final_fb))

        return {
            "condition": condition,
            "total_steps": total_steps,
            "slow_calls": slow_call_count,
            "fast_calls": fast_call_count,
            "step_logs": step_logs,
            "feedback_logs": feedback_logs,
            "slow_latents_history": slow_latents_history,
        }
