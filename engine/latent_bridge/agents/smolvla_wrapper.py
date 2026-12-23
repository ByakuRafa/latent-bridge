"""Protected SmolVLA latent wrapper, signature guard, flip_images check, and 6/6 integrity suite."""

from __future__ import annotations

import contextlib
import inspect
import math
from dataclasses import dataclass, field
from typing import Any, Callable, Dict, List, Literal, Optional, Sequence, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from latent_bridge.core.contracts import parse_torch_dtype

EXPECTED_CROSS_ATTN_PARAMS: tuple[str, ...] = (
    "model_layers",
    "inputs_embeds",
    "layer_idx",
    "position_ids",
    "attention_mask",
    "batch_size",
    "head_dim",
    "use_cache",
    "past_key_values",
)


@dataclass(frozen=True)
class IntegrityTolerancePreset:
    """Numerical tolerance preset for the 6/6 wrapper integrity suite."""

    name: str
    vl_hidden_atol: float
    vl_kv_atol: float
    alpha0_atol: float
    repeat_atol: float = 0.0


INTEGRITY_TOLERANCE_PRESETS: dict[str, IntegrityTolerancePreset] = {
    "v2_phase1": IntegrityTolerancePreset(
        name="v2_phase1",
        vl_hidden_atol=1e-5,
        vl_kv_atol=1e-5,
        alpha0_atol=1e-5,
        repeat_atol=0.0,
    ),
    "v3b_phase2": IntegrityTolerancePreset(
        name="v3b_phase2",
        vl_hidden_atol=0.0,
        vl_kv_atol=0.0,
        alpha0_atol=0.0,
        repeat_atol=0.0,
    ),
}


@dataclass(frozen=True)
class SmolVLAWrapperConfig:
    """Configuration for ProtectedSmolVLALatentWrapper."""

    scale_latents_by_sqrt_d: bool = True
    receiver_dtype: str = "float32"
    expected_d_vlm: int | None = 960
    strict_cross_attn_signature: bool = True
    gating_mode: Literal["dual_pass", "fused_single_pass"] = "dual_pass"

    def __post_init__(self) -> None:
        parse_torch_dtype(self.receiver_dtype)
        if self.expected_d_vlm is not None and self.expected_d_vlm <= 0:
            raise ValueError(f"expected_d_vlm must be positive, got {self.expected_d_vlm}")
        if self.gating_mode not in ("dual_pass", "fused_single_pass"):
            raise ValueError(
                f"gating_mode must be 'dual_pass' or 'fused_single_pass', got {self.gating_mode!r}"
            )


@dataclass(frozen=True)
class SmolVLAHelpers:
    """Lazy-loaded or injected LeRobot / Transformers helpers."""

    make_att_2d_masks: Callable[[torch.Tensor, torch.Tensor], torch.Tensor]
    apply_rope: Callable[[torch.Tensor, torch.Tensor], torch.Tensor]
    euler_integrate: Callable[..., torch.Tensor]
    dynamic_cache_cls: type[Any]

    @classmethod
    def from_lerobot(cls) -> SmolVLAHelpers:
        """Lazily import official LeRobot and Transformers helpers."""
        from lerobot.policies.common.flow_matching import euler_integrate
        from lerobot.policies.common.vla_utils import make_att_2d_masks
        from lerobot.policies.smolvla.smolvlm_with_expert import apply_rope
        from transformers import DynamicCache

        return cls(
            make_att_2d_masks=make_att_2d_masks,
            apply_rope=apply_rope,
            euler_integrate=euler_integrate,
            dynamic_cache_cls=DynamicCache,
        )


@dataclass(frozen=True)
class FlipVerificationResult:
    """Result of functional flip_images=True preprocessing check."""

    passed: bool
    expect_flip: bool
    observed_flipped: bool
    top_mean: float
    bottom_mean: float
    detail: str


@dataclass(frozen=True)
class IntegritySuiteReport:
    """Structured report from the 6/6 mathematical integrity verification suite."""

    passed: bool
    preset: str
    checks: dict[str, bool]
    metrics: dict[str, Any] = field(default_factory=dict)


def verify_cross_attn_signature(fn: Callable[..., Any]) -> None:
    """Guard against upstream LeRobot API drift before monkey-patching forward_cross_attn_layer."""
    sig = inspect.signature(fn)
    actual_params = tuple(sig.parameters.keys())
    if len(actual_params) < len(EXPECTED_CROSS_ATTN_PARAMS):
        raise RuntimeError(
            "LeRobot API drift detected in forward_cross_attn_layer: "
            f"expected at least {EXPECTED_CROSS_ATTN_PARAMS}, got {actual_params}."
        )
    if actual_params[: len(EXPECTED_CROSS_ATTN_PARAMS)] != EXPECTED_CROSS_ATTN_PARAMS:
        raise RuntimeError(
            "LeRobot API drift detected in forward_cross_attn_layer parameter order/names: "
            f"expected prefix {EXPECTED_CROSS_ATTN_PARAMS}, got {actual_params}."
        )


def verify_flip_images_behavior(
    preprocess_fn: Callable[[torch.Tensor], torch.Tensor],
    *,
    expect_flip: bool = True,
    image_size: int = 32,
    raise_on_fail: bool = True,
) -> FlipVerificationResult:
    """Functionally test image orientation preprocessing using an asymmetric synthetic image.

    Creates a [1, 3, H, W] float32 image with a white top half (1.0) and black bottom half (0.0).
    When flip_images=True (180-degree / vertical flip), the top half becomes dark and bottom bright.
    """
    if image_size < 4 or image_size % 2 != 0:
        raise ValueError(f"image_size must be an even integer >= 4, got {image_size}")

    img = torch.zeros((1, 3, image_size, image_size), dtype=torch.float32)
    half = image_size // 2
    img[:, :, :half, :] = 1.0

    out = preprocess_fn(img)
    if out.ndim == 3:
        out = out.unsqueeze(0)
    if out.ndim != 4:
        raise ValueError(f"Expected 3D/4D preprocessed image tensor, got shape {tuple(out.shape)}")

    out_h = out.shape[-2]
    out_half = out_h // 2
    top_mean = float(out[:, :, :out_half, :].float().mean().item())
    bottom_mean = float(out[:, :, out_half:, :].float().mean().item())
    observed_flipped = bottom_mean > top_mean and (bottom_mean - top_mean) > 0.5
    observed_unflipped = top_mean > bottom_mean and (top_mean - bottom_mean) > 0.5

    passed = observed_flipped if expect_flip else observed_unflipped
    detail = (
        f"expect_flip={expect_flip}, observed_flipped={observed_flipped}, "
        f"top_mean={top_mean:.4f}, bottom_mean={bottom_mean:.4f}"
    )
    res = FlipVerificationResult(
        passed=passed,
        expect_flip=expect_flip,
        observed_flipped=observed_flipped,
        top_mean=top_mean,
        bottom_mean=bottom_mean,
        detail=detail,
    )
    if raise_on_fail and not passed:
        raise AssertionError(f"Functional flip_images verification failed: {detail}")
    return res


class ProtectedSmolVLALatentWrapper(nn.Module):
    """Asymmetric 2D Prefix-LM + Anti-Dilution Gated Cross-Attention wrapper for frozen SmolVLA."""

    def __init__(
        self,
        policy: Any,
        config: SmolVLAWrapperConfig | None = None,
        *,
        scale_latents_by_sqrt_d: bool = True,
        helpers: SmolVLAHelpers | None = None,
    ) -> None:
        super().__init__()
        self.config = (
            config
            if config is not None
            else SmolVLAWrapperConfig(scale_latents_by_sqrt_d=scale_latents_by_sqrt_d)
        )
        self.policy = policy
        self.policy.eval()
        self.policy.requires_grad_(False)
        self.scale_latents_by_sqrt_d = bool(self.config.scale_latents_by_sqrt_d)
        self._helpers = helpers

        self.vlm_flow = self.policy.model
        self.vlm_with_expert = self.vlm_flow.vlm_with_expert
        self.tokenizer = self.vlm_with_expert.processor.tokenizer

        self.d_vlm = int(self.vlm_with_expert.config.text_config.hidden_size)
        self.d_expert = int(self.vlm_with_expert.expert_hidden_size)
        self.chunk_size = int(self.policy.config.chunk_size)
        self.max_action_dim = int(self.policy.config.max_action_dim)
        self.action_dim = int(self.policy.config.action_feature.shape[0])
        self.state_dim = int(self.policy.config.input_features["observation.state"].shape[0])
        self.camera_keys: List[str] = list(self.policy.config.image_features.keys())
        self.tokenizer_max_len = int(self.policy.config.tokenizer_max_length)
        self.last_debug_info: Dict[str, Any] = {}

        if self.config.expected_d_vlm is not None and self.d_vlm != self.config.expected_d_vlm:
            raise ValueError(f"Expected d_vlm={self.config.expected_d_vlm}, got {self.d_vlm}")
        trainable = sum(p.numel() for p in self.policy.parameters() if p.requires_grad)
        if trainable != 0:
            raise RuntimeError(f"Frozen SmolVLA policy has {trainable} trainable parameters!")
        if self.config.strict_cross_attn_signature:
            verify_cross_attn_signature(self.vlm_with_expert.forward_cross_attn_layer)

    def _get_helpers(self) -> SmolVLAHelpers:
        if self._helpers is None:
            self._helpers = SmolVLAHelpers.from_lerobot()
        return self._helpers

    @property
    def device(self) -> torch.device:
        return next(self.policy.parameters()).device

    @property
    def dtype(self) -> torch.dtype:
        return next(self.policy.parameters()).dtype

    def prepare_latent_payload(
        self,
        z_latent: torch.Tensor,
        *,
        target_device: torch.device | str | None = None,
        target_dtype: torch.dtype | None = None,
    ) -> torch.Tensor:
        """Validate finiteness/shape and transfer z_latent across devices (e.g. 2x V100)."""
        if z_latent.ndim != 3 or z_latent.shape[2] != self.d_vlm:
            raise ValueError(
                f"Expected z_latent [B, K, {self.d_vlm}], got shape {tuple(z_latent.shape)}"
            )
        if not torch.all(torch.isfinite(z_latent)):
            raise ValueError("z_latent contains non-finite values (NaN or Inf).")
        dev = target_device if target_device is not None else self.device
        dt = target_dtype if target_dtype is not None else self.dtype
        return z_latent.to(device=dev, dtype=dt)

    def tokenize_task(
        self,
        tasks: Sequence[str],
        device: torch.device,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        formatted = [t if t.endswith("\n") else f"{t}\n" for t in tasks]
        enc = self.tokenizer(
            formatted,
            padding="max_length",
            padding_side="right",
            truncation=True,
            max_length=self.tokenizer_max_len,
            return_tensors="pt",
        )
        return enc["input_ids"].to(device), enc["attention_mask"].to(
            device=device, dtype=torch.bool
        )

    @staticmethod
    def _coerce_chw_float01(img: Any, device: torch.device) -> torch.Tensor:
        if not isinstance(img, (torch.Tensor, np.ndarray)):
            arr = np.asarray(img.convert("RGB"), dtype=np.float32) / 255.0
            return (
                torch.from_numpy(arr)
                .permute(2, 0, 1)
                .unsqueeze(0)
                .to(device=device, dtype=torch.float32)
            )
        t = torch.from_numpy(img) if isinstance(img, np.ndarray) else img
        if t.ndim == 3:
            if t.shape[-1] == 3 and t.shape[0] != 3:
                t = t.permute(2, 0, 1)
            t = t.unsqueeze(0)
        elif t.ndim == 4 and t.shape[-1] == 3 and t.shape[1] != 3:
            t = t.permute(0, 3, 1, 2)
        if t.dtype == torch.uint8:
            t = t.to(torch.float32) / 255.0
        else:
            t = t.to(torch.float32)
            if float(t.max().item()) > 1.5:
                t = t / 255.0
        return t.clamp(0.0, 1.0).to(device=device)

    def build_policy_batch(
        self,
        cameras: Dict[str, Any] | Sequence[Any] | Any,
        raw_state: torch.Tensor | np.ndarray,
        task_text: str | Sequence[str],
        state_mean: Optional[torch.Tensor] = None,
        state_std: Optional[torch.Tensor] = None,
    ) -> Dict[str, torch.Tensor]:
        dev = self.device
        st_t = torch.from_numpy(raw_state) if isinstance(raw_state, np.ndarray) else raw_state
        if st_t.ndim == 1:
            st_t = st_t.unsqueeze(0)
        st_t = st_t.to(device=dev, dtype=torch.float32)
        bsz = int(st_t.shape[0])

        if st_t.shape[-1] < self.state_dim:
            st_t = F.pad(st_t, (0, self.state_dim - st_t.shape[-1]))
        elif st_t.shape[-1] > self.state_dim:
            st_t = st_t[:, : self.state_dim]

        if state_mean is not None and state_std is not None:
            sm = state_mean.to(device=dev, dtype=torch.float32).view(1, -1)[:, : self.state_dim]
            ss = state_std.to(device=dev, dtype=torch.float32).view(1, -1)[:, : self.state_dim]
            norm_state = (st_t - sm) / (ss + 1e-8)
        else:
            norm_state = st_t

        batch: Dict[str, torch.Tensor] = {"observation.state": norm_state}
        if isinstance(cameras, dict):
            cam_values = list(cameras.values())
            matched_direct = False
            for ck in self.camera_keys:
                if ck in cameras:
                    t_c = self._coerce_chw_float01(cameras[ck], dev)
                    batch[ck] = (
                        t_c.expand(bsz, -1, -1, -1) if t_c.shape[0] == 1 and bsz > 1 else t_c
                    )
                    matched_direct = True
            if not matched_direct:
                for idx, val in enumerate(cam_values[: len(self.camera_keys)]):
                    t_c = self._coerce_chw_float01(val, dev)
                    batch[self.camera_keys[idx]] = (
                        t_c.expand(bsz, -1, -1, -1) if t_c.shape[0] == 1 and bsz > 1 else t_c
                    )
        elif isinstance(cameras, (list, tuple)):
            for idx, val in enumerate(cameras[: len(self.camera_keys)]):
                t_c = self._coerce_chw_float01(val, dev)
                batch[self.camera_keys[idx]] = (
                    t_c.expand(bsz, -1, -1, -1) if t_c.shape[0] == 1 and bsz > 1 else t_c
                )
        else:
            t_c = self._coerce_chw_float01(cameras, dev)
            batch[self.camera_keys[0]] = (
                t_c.expand(bsz, -1, -1, -1) if t_c.shape[0] == 1 and bsz > 1 else t_c
            )

        tasks_list = [task_text] * bsz if isinstance(task_text, str) else list(task_text)
        lang_tokens, lang_masks = self.tokenize_task(tasks_list, dev)
        batch["observation.language.tokens"] = lang_tokens
        batch["observation.language.attention_mask"] = lang_masks
        return batch

    @staticmethod
    def _apply_vlm_block(
        layer: nn.Module, x_in: torch.Tensor, att_out: torch.Tensor
    ) -> torch.Tensor:
        o_proj_dtype = layer.self_attn.o_proj.weight.dtype
        if att_out.dtype != o_proj_dtype:
            att_out = att_out.to(o_proj_dtype)
        o = layer.self_attn.o_proj(att_out) + x_in.to(dtype=o_proj_dtype)
        res = o.clone()
        mlp_in = layer.post_attention_layernorm(o).to(dtype=layer.mlp.gate_proj.weight.dtype)
        return layer.mlp(mlp_in) + res

    def _resolve_module_dtype(
        self, module: Any, fallback: torch.dtype | None = None
    ) -> torch.dtype:
        weight = getattr(module, "weight", None)
        if isinstance(weight, torch.Tensor):
            return weight.dtype
        mod_dtype = getattr(module, "dtype", None)
        if isinstance(mod_dtype, torch.dtype):
            return mod_dtype
        if hasattr(module, "parameters"):
            try:
                return next(module.parameters()).dtype
            except StopIteration:
                pass
        return fallback if fallback is not None else self.dtype

    def _align_prefix_inputs(
        self,
        images: List[torch.Tensor],
        state: torch.Tensor,
    ) -> Tuple[List[torch.Tensor], torch.Tensor]:
        state_dtype = self._resolve_module_dtype(getattr(self.vlm_flow, "state_proj", None))
        img_module = getattr(self.vlm_flow, "img_proj", None)
        if img_module is None and hasattr(self.vlm_with_expert, "get_vlm_model"):
            img_module = getattr(self.vlm_with_expert.get_vlm_model(), "vision_model", None)
        img_dtype = self._resolve_module_dtype(img_module, fallback=state_dtype)
        aligned_images = [
            img.to(dtype=img_dtype) if img.dtype != img_dtype else img for img in images
        ]
        aligned_state = state.to(dtype=state_dtype) if state.dtype != state_dtype else state
        return aligned_images, aligned_state

    def _align_suffix_inputs(
        self,
        x_t: torch.Tensor,
        t_in: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        action_in_dtype = self._resolve_module_dtype(
            getattr(self.vlm_flow, "action_in_proj", None)
        )
        aligned_x = x_t.to(dtype=action_in_dtype) if x_t.dtype != action_in_dtype else x_t
        aligned_t = t_in.to(dtype=action_in_dtype) if t_in.dtype != action_in_dtype else t_in
        return aligned_x, aligned_t

    def _run_asymmetric_prefix_and_fill_cache(
        self,
        images: List[torch.Tensor],
        img_masks: List[torch.Tensor],
        lang_tokens: torch.Tensor,
        lang_masks: torch.Tensor,
        state: torch.Tensor,
        z_latent: Optional[torch.Tensor] = None,
        alpha: float | torch.Tensor = 1.0,
        capture_vl_hidden: bool = False,
    ) -> Tuple[
        torch.Tensor,
        Any,
        Optional[Dict[int, Tuple[torch.Tensor, torch.Tensor]]],
        Dict[int, torch.Tensor],
    ]:
        helpers = self._get_helpers()
        aligned_images, aligned_state = self._align_prefix_inputs(images, state)
        nat_embs, nat_pad_masks, nat_att_masks = self.vlm_flow.embed_prefix(
            aligned_images, img_masks, lang_tokens, lang_masks, state=aligned_state
        )
        bsz, l_nat, _ = nat_embs.shape
        vlm_dev = nat_embs.device
        vl_len = int(nat_att_masks[0].nonzero(as_tuple=False)[0].item())
        st_len = l_nat - vl_len

        nat_2d_mask = helpers.make_att_2d_masks(nat_pad_masks, nat_att_masks)
        nat_pos_ids = torch.cumsum(nat_pad_masks, dim=1) - 1
        vl_2d_mask = nat_2d_mask[:, :vl_len, :vl_len]
        st_2d_mask = nat_2d_mask[:, vl_len:, :]

        vlm_layers = self.vlm_with_expert.get_vlm_model().text_model.layers
        head_dim = self.vlm_with_expert.vlm.config.text_config.head_dim
        attn_iface = self.vlm_with_expert.get_attention_interface()
        past_key_values = helpers.dynamic_cache_cls()

        z_kv_per_layer: Optional[Dict[int, Tuple[torch.Tensor, torch.Tensor]]] = None
        if z_latent is not None:
            z_cur = self.prepare_latent_payload(
                z_latent, target_device=vlm_dev, target_dtype=nat_embs.dtype
            )
            if self.scale_latents_by_sqrt_d:
                z_cur = z_cur * math.sqrt(self.d_vlm)
            k_lat = int(z_cur.shape[1])
            z_pad_mask = torch.ones((bsz, k_lat), dtype=torch.bool, device=vlm_dev)
            vl_valid_counts = nat_pad_masks[:, :vl_len].sum(dim=1, keepdim=True)
            z_pos_ids = vl_valid_counts + torch.arange(k_lat, device=vlm_dev)[None, :]
            z_att_mask = torch.cat([nat_pad_masks[:, :vl_len], z_pad_mask], dim=1)[
                :, None, :
            ].expand(bsz, k_lat, vl_len + k_lat)
            state_with_z_mask = torch.cat(
                [st_2d_mask, z_pad_mask[:, None, :].expand(bsz, st_len, k_lat)], dim=-1
            )
            z_kv_per_layer = {}
        else:
            z_cur = None

        g_t = (
            alpha if isinstance(alpha, torch.Tensor) else torch.tensor(float(alpha), device=vlm_dev)
        )
        vl_cur = nat_embs[:, :vl_len]
        st_cur = nat_embs[:, vl_len:]
        vl_hidden_by_layer: Dict[int, torch.Tensor] = {}

        for layer_idx, vlm_layer in enumerate(vlm_layers):
            q_dtype = vlm_layer.self_attn.q_proj.weight.dtype
            h_vl = vlm_layer.input_layernorm(vl_cur).to(dtype=q_dtype)
            q_vl = helpers.apply_rope(
                vlm_layer.self_attn.q_proj(h_vl).view(bsz, vl_len, -1, head_dim),
                nat_pos_ids[:, :vl_len],
            )
            k_vl = helpers.apply_rope(
                vlm_layer.self_attn.k_proj(h_vl).view(bsz, vl_len, -1, head_dim),
                nat_pos_ids[:, :vl_len],
            )
            v_vl = vlm_layer.self_attn.v_proj(h_vl).view(bsz, vl_len, -1, head_dim)
            att_vl = attn_iface(vl_2d_mask, bsz, head_dim, q_vl, k_vl, v_vl)
            vl_cur = self._apply_vlm_block(vlm_layer, vl_cur, att_vl)

            h_st = vlm_layer.input_layernorm(st_cur).to(dtype=q_dtype)
            q_st = helpers.apply_rope(
                vlm_layer.self_attn.q_proj(h_st).view(bsz, st_len, -1, head_dim),
                nat_pos_ids[:, vl_len:],
            )
            k_st = helpers.apply_rope(
                vlm_layer.self_attn.k_proj(h_st).view(bsz, st_len, -1, head_dim),
                nat_pos_ids[:, vl_len:],
            )
            v_st = vlm_layer.self_attn.v_proj(h_st).view(bsz, st_len, -1, head_dim)

            k_nat = torch.cat([k_vl, k_st], dim=1)
            v_nat = torch.cat([v_vl, v_st], dim=1)
            past_key_values.update(k_nat.transpose(1, 2), v_nat.transpose(1, 2), layer_idx)
            att_st_nat = attn_iface(st_2d_mask, bsz, head_dim, q_st, k_nat, v_nat)

            if z_cur is not None and z_kv_per_layer is not None:
                h_z = vlm_layer.input_layernorm(z_cur).to(dtype=q_dtype)
                q_z = helpers.apply_rope(
                    vlm_layer.self_attn.q_proj(h_z).view(bsz, k_lat, -1, head_dim), z_pos_ids
                )
                k_z = helpers.apply_rope(
                    vlm_layer.self_attn.k_proj(h_z).view(bsz, k_lat, -1, head_dim), z_pos_ids
                )
                v_z = vlm_layer.self_attn.v_proj(h_z).view(bsz, k_lat, -1, head_dim)
                z_kv_per_layer[layer_idx] = (k_z, v_z)

                att_z = attn_iface(
                    z_att_mask,
                    bsz,
                    head_dim,
                    q_z,
                    torch.cat([k_vl, k_z], dim=1),
                    torch.cat([v_vl, v_z], dim=1),
                )
                z_cur = self._apply_vlm_block(vlm_layer, z_cur, att_z)

                att_st_with_z = attn_iface(
                    state_with_z_mask,
                    bsz,
                    head_dim,
                    q_st,
                    torch.cat([k_nat, k_z], dim=1),
                    torch.cat([v_nat, v_z], dim=1),
                )
                g_cast = g_t.to(device=att_st_nat.device, dtype=att_st_nat.dtype)
                att_st_final = (1.0 - g_cast) * att_st_nat + g_cast * att_st_with_z
            else:
                att_st_final = att_st_nat

            st_cur = self._apply_vlm_block(vlm_layer, st_cur, att_st_final)
            if capture_vl_hidden:
                vl_hidden_by_layer[layer_idx] = vl_cur.detach()

        self.last_debug_info = {
            "native_prefix_len": l_nat,
            "vl_len": vl_len,
            "latent_tokens": int(z_latent.shape[1]) if z_latent is not None else 0,
            "alpha": float(g_t.detach().item()),
        }
        return nat_pad_masks, past_key_values, z_kv_per_layer, vl_hidden_by_layer

    @contextlib.contextmanager
    def _scoped_gated_expert_cross_attn(
        self,
        z_kv_per_layer: Optional[Dict[int, Tuple[torch.Tensor, torch.Tensor]]],
        alpha: float | torch.Tensor,
        gating_mode: Optional[Literal["dual_pass", "fused_single_pass"]] = None,
    ):
        if z_kv_per_layer is None:
            yield
            return

        mode = gating_mode if gating_mode is not None else self.config.gating_mode
        if mode not in ("dual_pass", "fused_single_pass"):
            raise ValueError(
                f"gating_mode must be 'dual_pass' or 'fused_single_pass', got {mode!r}"
            )

        orig_fn = self.vlm_with_expert.forward_cross_attn_layer
        if self.config.strict_cross_attn_signature:
            verify_cross_attn_signature(orig_fn)

        helpers = self._get_helpers()
        attn_iface = self.vlm_with_expert.get_attention_interface()

        def _compute_expert_with_z_attn(
            expert_layer: Any,
            inputs_embeds: Sequence[Any],
            layer_idx: int,
            position_ids: torch.Tensor,
            attention_mask: torch.Tensor,
            batch_size: int,
            head_dim: int,
            past_key_values: Any,
        ) -> torch.Tensor:
            k_z, v_z = z_kv_per_layer[layer_idx]
            key_nat = past_key_values.layers[layer_idx].keys.transpose(1, 2)
            val_nat = past_key_values.layers[layer_idx].values.transpose(1, 2)

            expert_h = expert_layer.input_layernorm(inputs_embeds[1]).to(
                dtype=expert_layer.self_attn.q_proj.weight.dtype
            )
            exp_shape = (*expert_h.shape[:-1], -1, expert_layer.self_attn.head_dim)
            exp_q = expert_layer.self_attn.q_proj(expert_h).view(exp_shape)
            exp_pos = position_ids - torch.min(position_ids, dim=1, keepdim=True).values
            exp_q = helpers.apply_rope(exp_q, exp_pos)

            _k_all = torch.cat([key_nat, k_z], dim=1).to(
                dtype=expert_layer.self_attn.k_proj.weight.dtype
            )
            _k_all = _k_all.reshape(*_k_all.shape[:2], -1)
            exp_k_all = expert_layer.self_attn.k_proj(_k_all).view(
                *_k_all.shape[:-1], -1, expert_layer.self_attn.head_dim
            )

            _v_all = torch.cat([val_nat, v_z], dim=1).to(
                dtype=expert_layer.self_attn.v_proj.weight.dtype
            )
            _v_all = _v_all.reshape(*_v_all.shape[:2], -1)
            exp_v_all = expert_layer.self_attn.v_proj(_v_all).view(
                *_v_all.shape[:-1], -1, expert_layer.self_attn.head_dim
            )

            exp_mask_nat = attention_mask[:, -inputs_embeds[1].shape[1] :, : key_nat.shape[1]]
            z_mask_exp = torch.ones(
                (batch_size, inputs_embeds[1].shape[1], k_z.shape[1]),
                dtype=exp_mask_nat.dtype,
                device=exp_mask_nat.device,
            )
            exp_mask_all = torch.cat([exp_mask_nat, z_mask_exp], dim=-1)
            return attn_iface(
                exp_mask_all, batch_size, head_dim, exp_q, exp_k_all, exp_v_all
            )

        def _gated_cross_attn_layer(
            model_layers,
            inputs_embeds,
            layer_idx,
            position_ids,
            attention_mask,
            batch_size,
            head_dim,
            use_cache=True,
            past_key_values=None,
        ):
            alpha_scalar = (
                float(alpha.detach().item()) if isinstance(alpha, torch.Tensor) else float(alpha)
            )
            expert_layer = model_layers[1][layer_idx]

            # Experimental single-pass path: skip second expert attention pass when alpha > 0
            # and inputs_embeds[0] is None; fall back to orig_fn at alpha == 0.0 for exact parity.
            if (
                mode == "fused_single_pass"
                and expert_layer is not None
                and layer_idx in z_kv_per_layer
                and inputs_embeds[0] is None
                and alpha_scalar > 0.0
            ):
                att_expert_with_z = _compute_expert_with_z_attn(
                    expert_layer,
                    inputs_embeds,
                    layer_idx,
                    position_ids,
                    attention_mask,
                    batch_size,
                    head_dim,
                    past_key_values,
                )
                return [None, att_expert_with_z], past_key_values

            att_outputs, past_key_values = orig_fn(
                model_layers,
                inputs_embeds,
                layer_idx,
                position_ids,
                attention_mask,
                batch_size,
                head_dim,
                use_cache=use_cache,
                past_key_values=past_key_values,
            )
            if expert_layer is not None and layer_idx in z_kv_per_layer:
                att_expert_nat = att_outputs[-1]
                if alpha_scalar == 0.0 and not (
                    isinstance(alpha, torch.Tensor) and alpha.requires_grad
                ):
                    return att_outputs, past_key_values
                att_expert_with_z = _compute_expert_with_z_attn(
                    expert_layer,
                    inputs_embeds,
                    layer_idx,
                    position_ids,
                    attention_mask,
                    batch_size,
                    head_dim,
                    past_key_values,
                )
                g_t = (
                    alpha
                    if isinstance(alpha, torch.Tensor)
                    else torch.tensor(float(alpha), device=att_expert_nat.device)
                )
                g_cast = g_t.to(device=att_expert_nat.device, dtype=att_expert_nat.dtype)
                att_outputs[-1] = (1.0 - g_cast) * att_expert_nat + g_cast * att_expert_with_z

            return att_outputs, past_key_values

        self.vlm_with_expert.forward_cross_attn_layer = _gated_cross_attn_layer
        try:
            yield
        finally:
            self.vlm_with_expert.forward_cross_attn_layer = orig_fn

    def precompute_frozen_vl_prefix(
        self,
        cameras: Any,
        raw_state: torch.Tensor,
        task_text: str,
        state_mean: Optional[torch.Tensor] = None,
        state_std: Optional[torch.Tensor] = None,
    ) -> Dict[str, Any]:
        """Precompute invariant VL KVs and state embeddings (zero z_latent/alpha dependence)."""
        helpers = self._get_helpers()
        batch = self.build_policy_batch(
            cameras, raw_state, task_text, state_mean=state_mean, state_std=state_std
        )
        images, img_masks = self.policy.prepare_images(batch)
        state_padded = self.policy.prepare_state(batch)
        lang_tokens = batch["observation.language.tokens"]
        lang_masks = batch["observation.language.attention_mask"]

        aligned_images, aligned_state = self._align_prefix_inputs(images, state_padded)
        nat_embs, nat_pad_masks, nat_att_masks = self.vlm_flow.embed_prefix(
            aligned_images, img_masks, lang_tokens, lang_masks, state=aligned_state
        )
        bsz, _, _ = nat_embs.shape
        vl_len = int(nat_att_masks[0].nonzero(as_tuple=False)[0].item())
        nat_2d_mask = helpers.make_att_2d_masks(nat_pad_masks, nat_att_masks)
        nat_pos_ids = torch.cumsum(nat_pad_masks, dim=1) - 1
        vl_2d_mask = nat_2d_mask[:, :vl_len, :vl_len]
        st_2d_mask = nat_2d_mask[:, vl_len:, :]

        vlm_layers = self.vlm_with_expert.get_vlm_model().text_model.layers
        head_dim = self.vlm_with_expert.vlm.config.text_config.head_dim
        attn_iface = self.vlm_with_expert.get_attention_interface()

        vl_cur = nat_embs[:, :vl_len]
        k_vl_layers: List[torch.Tensor] = []
        v_vl_layers: List[torch.Tensor] = []
        for vlm_layer in vlm_layers:
            q_dtype = vlm_layer.self_attn.q_proj.weight.dtype
            h_vl = vlm_layer.input_layernorm(vl_cur).to(dtype=q_dtype)
            q_vl = helpers.apply_rope(
                vlm_layer.self_attn.q_proj(h_vl).view(bsz, vl_len, -1, head_dim),
                nat_pos_ids[:, :vl_len],
            )
            k_vl = helpers.apply_rope(
                vlm_layer.self_attn.k_proj(h_vl).view(bsz, vl_len, -1, head_dim),
                nat_pos_ids[:, :vl_len],
            )
            v_vl = vlm_layer.self_attn.v_proj(h_vl).view(bsz, vl_len, -1, head_dim)
            k_vl_layers.append(k_vl.detach().to(device="cpu", dtype=torch.bfloat16))
            v_vl_layers.append(v_vl.detach().to(device="cpu", dtype=torch.bfloat16))
            att_vl = attn_iface(vl_2d_mask, bsz, head_dim, q_vl, k_vl, v_vl)
            vl_cur = self._apply_vlm_block(vlm_layer, vl_cur, att_vl)

        return {
            "st_init": nat_embs[:, vl_len:].detach().cpu(),
            "nat_pad_masks": nat_pad_masks.detach().cpu(),
            "st_2d_mask": st_2d_mask.detach().cpu(),
            "nat_pos_ids": nat_pos_ids.detach().cpu(),
            "vl_len": vl_len,
            "st_dtype": nat_embs.dtype,
            "k_vl_layers": k_vl_layers,
            "v_vl_layers": v_vl_layers,
        }

    def _compute_suffix_velocity(
        self,
        nat_pad_masks: torch.Tensor,
        past_key_values: Any,
        x_t: torch.Tensor,
        t_in: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        helpers = self._get_helpers()
        bsz = int(nat_pad_masks.shape[0])
        aligned_x_t, aligned_t_in = self._align_suffix_inputs(x_t, t_in)
        suffix_embs, suffix_pad_masks, suffix_att_masks = self.vlm_flow.embed_suffix(
            aligned_x_t, aligned_t_in
        )
        suffix_len = suffix_pad_masks.shape[1]
        prefix_len = nat_pad_masks.shape[1]
        prefix_pad_2d = nat_pad_masks[:, None, :].expand(bsz, suffix_len, prefix_len)
        suffix_att_2d = helpers.make_att_2d_masks(suffix_pad_masks, suffix_att_masks)
        full_att_2d = torch.cat([prefix_pad_2d, suffix_att_2d], dim=2)
        prefix_offsets = torch.sum(nat_pad_masks, dim=-1)[:, None]
        pos_ids = prefix_offsets + torch.cumsum(suffix_pad_masks, dim=1) - 1

        pkv_copy = helpers.dynamic_cache_cls()
        for li in range(len(past_key_values.layers)):
            pkv_copy.update(past_key_values.layers[li].keys, past_key_values.layers[li].values, li)

        outputs_embeds, _ = self.vlm_with_expert.forward(
            attention_mask=full_att_2d,
            position_ids=pos_ids,
            past_key_values=pkv_copy,
            inputs_embeds=[None, suffix_embs],
            use_cache=True,
        )
        suffix_out = outputs_embeds[1][:, -self.chunk_size :]
        action_out_dtype = self._resolve_module_dtype(
            getattr(self.vlm_flow, "action_out_proj", None)
        )
        v_t = self.vlm_flow.action_out_proj(suffix_out.to(dtype=action_out_dtype))
        return v_t.float(), suffix_out.float()

    def _run_suffix_velocity(
        self,
        nat_pad_masks: torch.Tensor,
        past_key_values: Any,
        z_kv_per_layer: Optional[Dict[int, Tuple[torch.Tensor, torch.Tensor]]],
        alpha: float | torch.Tensor,
        x_t: torch.Tensor,
        t_in: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        with self._scoped_gated_expert_cross_attn(z_kv_per_layer=z_kv_per_layer, alpha=alpha):
            return self._compute_suffix_velocity(
                nat_pad_masks=nat_pad_masks,
                past_key_values=past_key_values,
                x_t=x_t,
                t_in=t_in,
            )

    def forward_flow_matching_from_cached_vl(
        self,
        cached_vl_list: Sequence[Dict[str, Any]],
        actions_norm_padded: torch.Tensor,
        action_is_pad: torch.Tensor,
        z_latent: torch.Tensor,
        alpha: float | torch.Tensor,
        noise: torch.Tensor,
        time_t: torch.Tensor,
        x_probe: Optional[torch.Tensor] = None,
        t_probe: Optional[torch.Tensor] = None,
        return_velocity: bool = False,
        return_expert_repr: bool = False,
    ) -> (
        Tuple[torch.Tensor, Optional[torch.Tensor]]
        | Tuple[torch.Tensor, Optional[torch.Tensor], torch.Tensor]
        | Tuple[torch.Tensor, Optional[torch.Tensor], torch.Tensor, torch.Tensor]
    ):
        helpers = self._get_helpers()
        dev = self.device
        bsz = len(cached_vl_list)
        vl_len = int(cached_vl_list[0]["vl_len"])
        st_dtype = cached_vl_list[0]["st_dtype"]

        st_cur = torch.cat([c["st_init"] for c in cached_vl_list], dim=0).to(
            device=dev, dtype=st_dtype
        )
        nat_pad_masks = torch.cat([c["nat_pad_masks"] for c in cached_vl_list], dim=0).to(
            device=dev
        )
        st_2d_mask = torch.cat([c["st_2d_mask"] for c in cached_vl_list], dim=0).to(device=dev)
        nat_pos_ids = torch.cat([c["nat_pos_ids"] for c in cached_vl_list], dim=0).to(device=dev)
        st_len = int(st_cur.shape[1])

        vlm_layers = self.vlm_with_expert.get_vlm_model().text_model.layers
        head_dim = self.vlm_with_expert.vlm.config.text_config.head_dim
        attn_iface = self.vlm_with_expert.get_attention_interface()
        past_key_values = helpers.dynamic_cache_cls()

        z_cur = self.prepare_latent_payload(z_latent, target_device=dev, target_dtype=st_dtype)
        if self.scale_latents_by_sqrt_d:
            z_cur = z_cur * math.sqrt(self.d_vlm)
        k_lat = int(z_cur.shape[1])
        z_pad_mask = torch.ones((bsz, k_lat), dtype=torch.bool, device=dev)
        vl_valid_counts = nat_pad_masks[:, :vl_len].sum(dim=1, keepdim=True)
        z_pos_ids = vl_valid_counts + torch.arange(k_lat, device=dev)[None, :]
        z_att_mask = torch.cat([nat_pad_masks[:, :vl_len], z_pad_mask], dim=1)[:, None, :].expand(
            bsz, k_lat, vl_len + k_lat
        )
        state_with_z_mask = torch.cat(
            [st_2d_mask, z_pad_mask[:, None, :].expand(bsz, st_len, k_lat)], dim=-1
        )
        z_kv_per_layer: Dict[int, Tuple[torch.Tensor, torch.Tensor]] = {}
        g_t = alpha if isinstance(alpha, torch.Tensor) else torch.tensor(float(alpha), device=dev)

        for layer_idx, vlm_layer in enumerate(vlm_layers):
            kv_dtype = vlm_layer.self_attn.k_proj.weight.dtype
            k_vl = torch.cat([c["k_vl_layers"][layer_idx] for c in cached_vl_list], dim=0).to(
                device=dev, dtype=kv_dtype
            )
            v_vl = torch.cat([c["v_vl_layers"][layer_idx] for c in cached_vl_list], dim=0).to(
                device=dev, dtype=kv_dtype
            )

            h_st = vlm_layer.input_layernorm(st_cur).to(
                dtype=vlm_layer.self_attn.q_proj.weight.dtype
            )
            q_st = helpers.apply_rope(
                vlm_layer.self_attn.q_proj(h_st).view(bsz, st_len, -1, head_dim),
                nat_pos_ids[:, vl_len:],
            )
            k_st = helpers.apply_rope(
                vlm_layer.self_attn.k_proj(h_st).view(bsz, st_len, -1, head_dim),
                nat_pos_ids[:, vl_len:],
            )
            v_st = vlm_layer.self_attn.v_proj(h_st).view(bsz, st_len, -1, head_dim)

            k_nat = torch.cat([k_vl, k_st], dim=1)
            v_nat = torch.cat([v_vl, v_st], dim=1)
            past_key_values.update(k_nat.transpose(1, 2), v_nat.transpose(1, 2), layer_idx)
            att_st_nat = attn_iface(st_2d_mask, bsz, head_dim, q_st, k_nat, v_nat)

            h_z = vlm_layer.input_layernorm(z_cur).to(dtype=vlm_layer.self_attn.q_proj.weight.dtype)
            q_z = helpers.apply_rope(
                vlm_layer.self_attn.q_proj(h_z).view(bsz, k_lat, -1, head_dim), z_pos_ids
            )
            k_z = helpers.apply_rope(
                vlm_layer.self_attn.k_proj(h_z).view(bsz, k_lat, -1, head_dim), z_pos_ids
            )
            v_z = vlm_layer.self_attn.v_proj(h_z).view(bsz, k_lat, -1, head_dim)
            z_kv_per_layer[layer_idx] = (k_z, v_z)

            att_z = attn_iface(
                z_att_mask,
                bsz,
                head_dim,
                q_z,
                torch.cat([k_vl, k_z], dim=1),
                torch.cat([v_vl, v_z], dim=1),
            )
            z_cur = self._apply_vlm_block(vlm_layer, z_cur, att_z)

            att_st_with_z = attn_iface(
                state_with_z_mask,
                bsz,
                head_dim,
                q_st,
                torch.cat([k_nat, k_z], dim=1),
                torch.cat([v_nat, v_z], dim=1),
            )
            g_cast = g_t.to(device=att_st_nat.device, dtype=att_st_nat.dtype)
            att_st_final = (1.0 - g_cast) * att_st_nat + g_cast * att_st_with_z
            st_cur = self._apply_vlm_block(vlm_layer, st_cur, att_st_final)

        t_exp = time_t.to(device=dev, dtype=torch.float32)[:, None, None]
        act_f32 = actions_norm_padded.to(device=dev, dtype=torch.float32)
        if act_f32.shape[-1] < noise.shape[-1]:
            act_f32 = F.pad(act_f32, (0, noise.shape[-1] - act_f32.shape[-1]))
        noise_f32 = noise.to(device=dev, dtype=torch.float32)
        x_t = t_exp * noise_f32 + (1.0 - t_exp) * act_f32
        u_t = noise_f32 - act_f32

        v_t, suffix_out = self._run_suffix_velocity(
            nat_pad_masks,
            past_key_values,
            z_kv_per_layer,
            g_t,
            x_t,
            time_t.to(device=dev, dtype=torch.float32),
        )
        sq_err = F.mse_loss(
            u_t[:, :, : self.action_dim], v_t[:, :, : self.action_dim], reduction="none"
        )
        valid_mask = (~action_is_pad.to(device=dev))[:, :, None].expand_as(sq_err).float()
        per_sample_mse = (sq_err * valid_mask).sum(dim=(1, 2)) / valid_mask.sum(dim=(1, 2)).clamp(
            min=1.0
        )

        l16_probe: Optional[torch.Tensor] = None
        if x_probe is not None and t_probe is not None:
            _, l16_probe = self._run_suffix_velocity(
                nat_pad_masks,
                past_key_values,
                z_kv_per_layer,
                g_t,
                x_probe.to(device=dev, dtype=torch.float32),
                t_probe.to(device=dev, dtype=torch.float32),
            )
        if return_velocity and return_expert_repr:
            return per_sample_mse, l16_probe, v_t[:, :, : self.action_dim], suffix_out
        if return_velocity:
            return per_sample_mse, l16_probe, v_t[:, :, : self.action_dim]
        if return_expert_repr:
            return per_sample_mse, l16_probe, suffix_out
        return per_sample_mse, l16_probe

    def forward_flow_matching_full(
        self,
        cameras: Any,
        raw_state: torch.Tensor,
        task_text: str | Sequence[str],
        actions_norm_padded: torch.Tensor,
        action_is_pad: torch.Tensor,
        z_latent: Optional[torch.Tensor],
        alpha: float | torch.Tensor,
        noise: torch.Tensor,
        time_t: torch.Tensor,
        state_mean: Optional[torch.Tensor] = None,
        state_std: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        batch = self.build_policy_batch(
            cameras, raw_state, task_text, state_mean=state_mean, state_std=state_std
        )
        images, img_masks = self.policy.prepare_images(batch)
        state_padded = self.policy.prepare_state(batch)
        lang_tokens = batch["observation.language.tokens"]
        lang_masks = batch["observation.language.attention_mask"]
        nat_pad_masks, past_key_values, z_kv_per_layer, _ = (
            self._run_asymmetric_prefix_and_fill_cache(
                images,
                img_masks,
                lang_tokens,
                lang_masks,
                state_padded,
                z_latent=z_latent,
                alpha=alpha,
            )
        )
        dev = self.device
        t_exp = time_t.to(device=dev, dtype=torch.float32)[:, None, None]
        act_f32 = actions_norm_padded.to(device=dev, dtype=torch.float32)
        if act_f32.shape[-1] < noise.shape[-1]:
            act_f32 = F.pad(act_f32, (0, noise.shape[-1] - act_f32.shape[-1]))
        noise_f32 = noise.to(device=dev, dtype=torch.float32)
        x_t = t_exp * noise_f32 + (1.0 - t_exp) * act_f32
        u_t = noise_f32 - act_f32
        v_t, _ = self._run_suffix_velocity(
            nat_pad_masks,
            past_key_values,
            z_kv_per_layer,
            alpha,
            x_t,
            time_t.to(device=dev, dtype=torch.float32),
        )
        sq_err = F.mse_loss(
            u_t[:, :, : self.action_dim], v_t[:, :, : self.action_dim], reduction="none"
        )
        valid_mask = (~action_is_pad.to(device=dev))[:, :, None].expand_as(sq_err).float()
        return (sq_err * valid_mask).sum(dim=(1, 2)) / valid_mask.sum(dim=(1, 2)).clamp(min=1.0)

    def extract_layer16_expert_features(
        self,
        cameras: Any,
        raw_state: torch.Tensor,
        task_text: str | Sequence[str],
        z_latent: Optional[torch.Tensor] = None,
        alpha: float | torch.Tensor = 1.0,
        state_mean: Optional[torch.Tensor] = None,
        state_std: Optional[torch.Tensor] = None,
        x_probe: Optional[torch.Tensor] = None,
        t_probe: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        helpers = self._get_helpers()
        batch = self.build_policy_batch(
            cameras, raw_state, task_text, state_mean=state_mean, state_std=state_std
        )
        images, img_masks = self.policy.prepare_images(batch)
        state_padded = self.policy.prepare_state(batch)
        lang_tokens = batch["observation.language.tokens"]
        lang_masks = batch["observation.language.attention_mask"]
        bsz = int(state_padded.shape[0])
        dev = state_padded.device

        nat_pad_masks, past_key_values, z_kv_per_layer, _ = (
            self._run_asymmetric_prefix_and_fill_cache(
                images,
                img_masks,
                lang_tokens,
                lang_masks,
                state_padded,
                z_latent=z_latent,
                alpha=alpha,
            )
        )
        x_in = (
            torch.zeros(
                (bsz, self.chunk_size, self.max_action_dim), device=dev, dtype=torch.float32
            )
            if x_probe is None
            else x_probe.to(device=dev, dtype=torch.float32)
        )
        t_in = (
            torch.full((bsz,), 0.5, device=dev, dtype=torch.float32)
            if t_probe is None
            else t_probe.to(device=dev, dtype=torch.float32)
        )
        aligned_x_in, aligned_t_in = self._align_suffix_inputs(x_in, t_in)
        suffix_embs, suffix_pad_masks, suffix_att_masks = self.vlm_flow.embed_suffix(
            aligned_x_in, aligned_t_in
        )
        suffix_len = suffix_pad_masks.shape[1]
        prefix_len = nat_pad_masks.shape[1]
        prefix_pad_2d = nat_pad_masks[:, None, :].expand(bsz, suffix_len, prefix_len)
        suffix_att_2d = helpers.make_att_2d_masks(suffix_pad_masks, suffix_att_masks)
        full_att_2d = torch.cat([prefix_pad_2d, suffix_att_2d], dim=2)
        prefix_offsets = torch.sum(nat_pad_masks, dim=-1)[:, None]
        pos_ids = prefix_offsets + torch.cumsum(suffix_pad_masks, dim=1) - 1

        with self._scoped_gated_expert_cross_attn(z_kv_per_layer=z_kv_per_layer, alpha=alpha):
            outputs_embeds, _ = self.vlm_with_expert.forward(
                attention_mask=full_att_2d,
                position_ids=pos_ids,
                past_key_values=past_key_values,
                inputs_embeds=[None, suffix_embs],
                use_cache=True,
            )
        return outputs_embeds[1][:, -self.chunk_size :].float()

    @torch.inference_mode()
    def predict_action_chunk(
        self,
        cameras: Any,
        raw_state: torch.Tensor | np.ndarray,
        task_text: str | Sequence[str],
        z_latent: Optional[torch.Tensor] = None,
        alpha: float = 1.0,
        noise: Optional[torch.Tensor] = None,
        state_mean: Optional[torch.Tensor] = None,
        state_std: Optional[torch.Tensor] = None,
        action_mean: Optional[torch.Tensor] = None,
        action_std: Optional[torch.Tensor] = None,
        capture_vl_hidden: bool = False,
        gating_mode: Optional[Literal["dual_pass", "fused_single_pass"]] = None,
    ) -> Dict[str, Any]:
        helpers = self._get_helpers()
        batch = self.build_policy_batch(
            cameras, raw_state, task_text, state_mean=state_mean, state_std=state_std
        )
        images, img_masks = self.policy.prepare_images(batch)
        state_padded = self.policy.prepare_state(batch)
        lang_tokens = batch["observation.language.tokens"]
        lang_masks = batch["observation.language.attention_mask"]
        bsz = int(state_padded.shape[0])

        noise_in = (
            self.vlm_flow.sample_noise(
                (bsz, self.chunk_size, self.max_action_dim), state_padded.device
            ).to(dtype=torch.float32)
            if noise is None
            else noise.to(device=state_padded.device, dtype=torch.float32)
        )

        nat_pad_masks, past_key_values, z_kv_per_layer, vl_hidden = (
            self._run_asymmetric_prefix_and_fill_cache(
                images,
                img_masks,
                lang_tokens,
                lang_masks,
                state_padded,
                z_latent=z_latent,
                alpha=alpha,
                capture_vl_hidden=capture_vl_hidden,
            )
        )

        def _denoise_step(
            input_x_t: torch.Tensor, current_timestep: torch.Tensor
        ) -> torch.Tensor:
            v_t, _ = self._compute_suffix_velocity(
                nat_pad_masks=nat_pad_masks,
                past_key_values=past_key_values,
                x_t=input_x_t,
                t_in=current_timestep,
            )
            return v_t.to(dtype=input_x_t.dtype)

        with self._scoped_gated_expert_cross_attn(
            z_kv_per_layer=z_kv_per_layer, alpha=alpha, gating_mode=gating_mode
        ):
            raw_chunk_32 = helpers.euler_integrate(
                _denoise_step,
                noise_in,
                self.vlm_flow.config.num_steps,
                rtc_processor=self.vlm_flow.rtc_processor,
                rtc_enabled=self.vlm_flow._rtc_enabled(),
            )

        norm_chunk = raw_chunk_32[:, :, : self.action_dim].to(dtype=torch.float32)
        if action_mean is not None and action_std is not None:
            am = action_mean.to(device=norm_chunk.device, dtype=torch.float32).view(1, 1, -1)[
                :, :, : self.action_dim
            ]
            asd = action_std.to(device=norm_chunk.device, dtype=torch.float32).view(1, 1, -1)[
                :, :, : self.action_dim
            ]
            unnorm_chunk = norm_chunk * asd + am
        else:
            unnorm_chunk = norm_chunk

        out: Dict[str, Any] = {
            "action_chunk_norm": norm_chunk,
            "action_step_norm": norm_chunk[:, 0, :],
            "action_chunk_unnorm": unnorm_chunk,
            "action_step_unnorm": unnorm_chunk[:, 0, :],
        }
        if capture_vl_hidden:
            out["vl_hidden_by_layer"] = vl_hidden
            out["past_key_values"] = past_key_values
        return out


@torch.inference_mode()
def run_wrapper_integrity_suite(
    wrapper: ProtectedSmolVLALatentWrapper,
    *,
    cameras: Any,
    raw_state: torch.Tensor | np.ndarray,
    task_text: str,
    z_correct: torch.Tensor,
    z_swapped: torch.Tensor,
    preset: Literal["v2_phase1", "v3b_phase2"] = "v2_phase1",
    alpha_test: float = 0.30,
    noise: Optional[torch.Tensor] = None,
    state_mean: Optional[torch.Tensor] = None,
    state_std: Optional[torch.Tensor] = None,
    action_mean: Optional[torch.Tensor] = None,
    action_std: Optional[torch.Tensor] = None,
    bridge: Optional[nn.Module] = None,
) -> IntegritySuiteReport:
    """Execute the 6/6 mathematical integrity suite against a frozen SmolVLA wrapper."""
    if preset not in INTEGRITY_TOLERANCE_PRESETS:
        raise ValueError(
            f"Unknown integrity preset {preset!r}; "
            f"expected one of {tuple(INTEGRITY_TOLERANCE_PRESETS)}"
        )
    tol = INTEGRITY_TOLERANCE_PRESETS[preset]

    dev = wrapper.device
    fixed_noise = (
        noise.to(device=dev, dtype=torch.float32)
        if noise is not None
        else torch.randn(
            (1, wrapper.chunk_size, wrapper.max_action_dim),
            generator=torch.Generator(device=dev).manual_seed(777),
            device=dev,
            dtype=torch.float32,
        )
    )

    # Check 1: 0 trainable parameters
    vla_trainable = sum(p.numel() for p in wrapper.policy.parameters() if p.requires_grad)
    bridge_trainable = (
        sum(p.numel() for p in bridge.parameters() if p.requires_grad) if bridge is not None else 0
    )
    chk_1 = vla_trainable == 0 and bridge_trainable == 0

    # Check 2: Zero visual/lang hidden & KV-cache drift at alpha=1.0
    out_native = wrapper.predict_action_chunk(
        cameras,
        raw_state,
        task_text,
        z_latent=None,
        alpha=0.0,
        noise=fixed_noise,
        state_mean=state_mean,
        state_std=state_std,
        action_mean=action_mean,
        action_std=action_std,
        capture_vl_hidden=True,
    )
    out_z1 = wrapper.predict_action_chunk(
        cameras,
        raw_state,
        task_text,
        z_latent=z_correct,
        alpha=1.0,
        noise=fixed_noise,
        state_mean=state_mean,
        state_std=state_std,
        action_mean=action_mean,
        action_std=action_std,
        capture_vl_hidden=True,
    )
    vl_len = int(wrapper.last_debug_info["vl_len"])
    num_vlm_layers = len(out_native["vl_hidden_by_layer"])
    max_vl_hidden_diff = max(
        float(
            (out_z1["vl_hidden_by_layer"][li] - out_native["vl_hidden_by_layer"][li])
            .abs()
            .max()
            .item()
        )
        for li in range(num_vlm_layers)
    )
    max_vl_kv_diff = max(
        max(
            float(
                (
                    out_z1["past_key_values"].layers[li].keys[:, :, :vl_len]
                    - out_native["past_key_values"].layers[li].keys[:, :, :vl_len]
                )
                .abs()
                .max()
                .item()
            ),
            float(
                (
                    out_z1["past_key_values"].layers[li].values[:, :, :vl_len]
                    - out_native["past_key_values"].layers[li].values[:, :, :vl_len]
                )
                .abs()
                .max()
                .item()
            ),
        )
        for li in range(num_vlm_layers)
    )
    chk_2 = max_vl_hidden_diff <= tol.vl_hidden_atol and max_vl_kv_diff <= tol.vl_kv_atol

    # Check 3: alpha=0.0 equivalence across z_correct, z_zero, z_noise
    z_zero = torch.zeros_like(z_correct)
    target_norm = float(torch.linalg.vector_norm(z_correct.float(), ord=2, dim=-1).mean().item())
    gen_noise = torch.Generator(device=z_correct.device).manual_seed(999)
    z_noise = F.normalize(
        torch.randn(
            z_correct.shape, generator=gen_noise, device=z_correct.device, dtype=torch.float32
        ),
        p=2,
        dim=-1,
    ) * max(target_norm, 1e-6)

    alpha0_diffs: dict[str, float] = {}
    for name, z_val in (("z_correct", z_correct), ("z_zero", z_zero), ("z_noise", z_noise)):
        out_a0 = wrapper.predict_action_chunk(
            cameras,
            raw_state,
            task_text,
            z_latent=z_val,
            alpha=0.0,
            noise=fixed_noise,
            state_mean=state_mean,
            state_std=state_std,
            action_mean=action_mean,
            action_std=action_std,
        )
        alpha0_diffs[name] = float(
            (out_a0["action_chunk_norm"] - out_native["action_chunk_norm"]).abs().max().item()
        )
    chk_3 = max(alpha0_diffs.values()) <= tol.alpha0_atol

    # Check 4: Non-zero causal sensitivity at alpha_test
    out_corr_1 = wrapper.predict_action_chunk(
        cameras,
        raw_state,
        task_text,
        z_latent=z_correct,
        alpha=alpha_test,
        noise=fixed_noise,
        state_mean=state_mean,
        state_std=state_std,
        action_mean=action_mean,
        action_std=action_std,
    )
    out_corr_2 = wrapper.predict_action_chunk(
        cameras,
        raw_state,
        task_text,
        z_latent=z_correct,
        alpha=alpha_test,
        noise=fixed_noise,
        state_mean=state_mean,
        state_std=state_std,
        action_mean=action_mean,
        action_std=action_std,
    )
    out_swap = wrapper.predict_action_chunk(
        cameras,
        raw_state,
        task_text,
        z_latent=z_swapped,
        alpha=alpha_test,
        noise=fixed_noise,
        state_mean=state_mean,
        state_std=state_std,
        action_mean=action_mean,
        action_std=action_std,
    )
    a_corr = out_corr_1["action_chunk_norm"]
    a_unnorm = out_corr_1["action_chunk_unnorm"]
    causal_l2 = float((a_corr - out_swap["action_chunk_norm"]).norm().item())
    chk_4 = causal_l2 > 0.0

    # Check 5: Output shape, dtype, finiteness
    chk_5 = bool(
        a_corr.shape == (1, wrapper.chunk_size, wrapper.action_dim)
        and a_corr.dtype == torch.float32
        and torch.all(torch.isfinite(a_corr)).item()
        and torch.all(torch.isfinite(a_unnorm)).item()
    )

    # Check 6: Deterministic repeat accuracy
    repeat_err = float((a_corr - out_corr_2["action_chunk_norm"]).abs().max().item())
    chk_6 = repeat_err <= tol.repeat_atol

    checks = {
        "zero_trainable_params": chk_1,
        "zero_vl_kv_corruption": chk_2,
        "alpha_zero_equivalence": chk_3,
        "nonzero_causal_sensitivity": chk_4,
        "output_shape_dtype_finiteness": chk_5,
        "deterministic_repeat": chk_6,
    }
    return IntegritySuiteReport(
        passed=all(checks.values()),
        preset=preset,
        checks=checks,
        metrics={
            "vla_trainable": vla_trainable,
            "bridge_trainable": bridge_trainable,
            "max_vl_hidden_diff": max_vl_hidden_diff,
            "max_vl_kv_diff": max_vl_kv_diff,
            "alpha0_diffs": alpha0_diffs,
            "causal_l2": causal_l2,
            "alpha_test": alpha_test,
            "repeat_err": repeat_err,
            "output_shape": tuple(a_corr.shape),
        },
    )
