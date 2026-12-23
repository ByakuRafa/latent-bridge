"""Frozen Qwen3-VL sender wrapper with dual-layer extraction, Token-0 stripping, and NaN guard."""

from __future__ import annotations

import gc
import inspect
from dataclasses import dataclass
from typing import Any, Literal, Sequence

import torch
import torch.nn as nn

from latent_bridge.core.config import HardwareProfile
from latent_bridge.core.contracts import parse_torch_dtype
from latent_bridge.runtime.device import detect_device_capabilities, resolve_attention_policy

DEFAULT_LIBERO_SYSTEM_PROMPT = (
    "You are a System-2 Embodied Robotics Planner supervising a 7-DoF Franka robot arm on a "
    "tabletop kitchen scene. Analyze the current agentview camera frame and manipulation goal to "
    "encode the exact target object, spatial affordance, manipulation phase, and corrective "
    "motor intent."
)

DEFAULT_ROBOT_SYSTEM_PROMPT = (
    "You are System-2 Embodied Robotics Planner supervising a robot arm. "
    "Analyze the chronological camera frames, global manipulation goal, and any VLA execution "
    "feedback to infer the current manipulation phase (reaching, grasping, lifting, transporting, "
    "placing/stacking) and guide the fast motor policy."
)


def _norm_canonical_text(text: str) -> str:
    return " ".join(str(text).strip().lower().split())


def build_domain_fewshot_system_prompt(
    seen_canonical_tasks: Sequence[str],
    *,
    held_out_canonical_tasks: Sequence[str] = (),
    suite_name: str = "libero_goal",
) -> str:
    """Build a zero-leakage domain_fewshot system prompt from ONLY calibrated seen tasks.

    STRICT ANTI-LEAKAGE: raises ValueError if ANY canonical string from `held_out_canonical_tasks`
    appears anywhere in the constructed system prompt.
    """
    cleaned_seen: list[str] = []
    for raw in seen_canonical_tasks:
        txt = str(raw).strip()
        if not txt:
            raise ValueError("seen_canonical_tasks cannot contain empty strings.")
        cleaned_seen.append(txt)
    if not cleaned_seen:
        raise ValueError("domain_fewshot system prompt requires non-empty seen_canonical_tasks.")

    examples_block = "\n".join(f"- {t}" for t in cleaned_seen)
    prompt = (
        f"You are a System-2 Embodied Robotics Planner supervising a 7-DoF Franka robot arm on a "
        f"tabletop kitchen scene ({suite_name}).\n"
        "Below are the canonical lowercase imperative command phrasings for known domain skills:\n"
        f"{examples_block}\n\n"
        "Instructions:\n"
        "1. Inspect the camera observation and the user's manipulation goal.\n"
        "2. If the image and user instruction correspond to one of the known domain skills above, "
        "output the EXACT matching canonical imperative command from the list.\n"
        "3. If the request specifies a different or unseen goal not in the list above, output a "
        "concise lowercase imperative command in the exact same style specifying the target "
        "object and exact spatial relation/destination.\n"
        "4. Output ONLY the single lowercase command line with no explanations, no quotes, "
        "no bullet prefix, and no trailing period."
    )

    norm_prompt = _norm_canonical_text(prompt)
    for raw_held in held_out_canonical_tasks:
        norm_held = _norm_canonical_text(raw_held)
        if not norm_held:
            continue
        if norm_held in norm_prompt:
            raise ValueError(
                f"Anti-leakage violation: held-out canonical task text {raw_held!r} "
                "appears in domain_fewshot system prompt!"
            )
    return prompt


@dataclass(frozen=True)
class Qwen3SenderConfig:
    """Configuration for the frozen Qwen3-VL sender model and feature extraction."""

    model_id: str = "Qwen/Qwen3-VL-8B-Instruct"
    selected_layers: tuple[int, ...] | Literal["auto"] = (18, 36)
    sender_dtype: str = "bfloat16"
    attn_implementation: str = "sdpa"
    sender_device_map: str = "auto"
    sender_extraction_mode: Literal["hidden_states", "forward_hooks"] = "hidden_states"
    token0_policy: Literal["slice_index_0", "drop_first_valid_token"] = "drop_first_valid_token"
    max_seq_len: int = 640
    image_size: int = 256
    fp16_isfinite_guard: bool = True
    isfinite_fallback_policy: Literal["raise", "bf16_emulated", "float32"] = "raise"
    local_files_only: bool = False
    system_prompt: str = DEFAULT_LIBERO_SYSTEM_PROMPT
    early_exit_layer: int | Literal["mid"] | None = None
    text_comm_mode: Literal["goal_aligned", "domain_fewshot"] = "goal_aligned"
    text_comm_max_new_tokens: int | None = None

    def __post_init__(self) -> None:
        if self.text_comm_mode not in {"goal_aligned", "domain_fewshot"}:
            raise ValueError(
                f"Unsupported text_comm_mode={self.text_comm_mode!r}; "
                "expected 'goal_aligned' or 'domain_fewshot'."
            )
        if self.text_comm_max_new_tokens is not None:
            if isinstance(self.text_comm_max_new_tokens, bool) or self.text_comm_max_new_tokens < 1:
                raise ValueError(
                    f"text_comm_max_new_tokens must be a positive int or None, "
                    f"got {self.text_comm_max_new_tokens!r}"
                )
        if self.selected_layers != "auto":
            if len(self.selected_layers) < 1:
                raise ValueError("selected_layers must contain at least one layer index.")
            if any(idx < 0 for idx in self.selected_layers):
                raise ValueError(
                    f"selected_layers must be non-negative, got {self.selected_layers}"
                )
        if self.early_exit_layer is not None:
            if isinstance(self.early_exit_layer, bool):
                raise ValueError("early_exit_layer cannot be a bool.")
            if isinstance(self.early_exit_layer, str):
                if self.early_exit_layer.strip().lower() != "mid":
                    raise ValueError(
                        f"Unsupported early_exit_layer={self.early_exit_layer!r}; "
                        "expected positive int, 'mid', or None."
                    )
            elif not isinstance(self.early_exit_layer, int) or self.early_exit_layer < 1:
                raise ValueError(
                    f"early_exit_layer must be a positive int, 'mid', or None; "
                    f"got {self.early_exit_layer!r}"
                )
        if self.sender_extraction_mode not in {"hidden_states", "forward_hooks"}:
            raise ValueError(
                f"Unsupported sender_extraction_mode={self.sender_extraction_mode!r}; "
                "expected 'hidden_states' or 'forward_hooks'."
            )
        if self.token0_policy not in {"slice_index_0", "drop_first_valid_token"}:
            raise ValueError(
                f"Unsupported token0_policy={self.token0_policy!r}; "
                "expected 'slice_index_0' or 'drop_first_valid_token'."
            )
        if self.isfinite_fallback_policy not in {"raise", "bf16_emulated", "float32"}:
            raise ValueError(
                f"Unsupported isfinite_fallback_policy={self.isfinite_fallback_policy!r}"
            )
        if self.max_seq_len <= 0:
            raise ValueError(f"max_seq_len must be positive, got {self.max_seq_len}")

    @classmethod
    def from_hardware_profile(
        cls,
        profile: HardwareProfile,
        *,
        model_id: str | None = None,
        local_files_only: bool | None = None,
        selected_layers: tuple[int, ...] | Literal["auto"] = (18, 36),
        token0_policy: Literal[
            "slice_index_0", "drop_first_valid_token"
        ] = "drop_first_valid_token",
        early_exit_layer: int | Literal["mid"] | None = None,
        text_comm_mode: Literal["goal_aligned", "domain_fewshot"] = "goal_aligned",
        text_comm_max_new_tokens: int | None = None,
    ) -> Qwen3SenderConfig:
        """Build a Qwen3SenderConfig from a HardwareProfile."""
        caps = detect_device_capabilities()
        attn_impl = resolve_attention_policy(profile, caps)
        offline = profile.offline_mode if local_files_only is None else local_files_only
        mode: Literal["hidden_states", "forward_hooks"] = (
            "forward_hooks"
            if profile.sender_extraction_mode == "forward_hooks"
            else "hidden_states"
        )
        return cls(
            model_id=model_id if model_id is not None else profile.sender_model_id,
            selected_layers=selected_layers,
            sender_dtype=profile.sender_dtype,
            attn_implementation=attn_impl,
            sender_device_map=profile.sender_device_map,
            sender_extraction_mode=mode,
            token0_policy=token0_policy,
            fp16_isfinite_guard=profile.fp16_isfinite_guard
            or profile.sender_dtype in {"float16", "fp16"},
            local_files_only=offline,
            early_exit_layer=early_exit_layer,
            text_comm_mode=text_comm_mode,
            text_comm_max_new_tokens=text_comm_max_new_tokens,
        )


@dataclass(frozen=True)
class Qwen3ExtractionResult:
    """Extracted dual-layer sender hidden states and validity mask."""

    sender_states: torch.Tensor  # [B, num_layers, S, d_in]
    sender_valid_mask: torch.Tensor  # [B, S] bool
    per_sample_states: tuple[torch.Tensor, ...]  # each [num_layers, S_i, d_in]


def _unwrap_hook_output(output: Any) -> torch.Tensor:
    if isinstance(output, torch.Tensor):
        return output
    if (
        isinstance(output, (tuple, list))
        and len(output) > 0
        and isinstance(output[0], torch.Tensor)
    ):
        return output[0]
    raise TypeError(f"Unexpected hook output type: {type(output).__name__}")


def _resolve_transformer_root(model: nn.Module) -> nn.Module:
    """Locate the parent module owning decoder `layers` (nn.ModuleList)."""
    candidates = [
        getattr(getattr(model, "model", None), "language_model", None),
        getattr(model, "language_model", None),
        getattr(model, "model", None),
        model,
    ]
    for root in candidates:
        if root is None:
            continue
        layers = getattr(root, "layers", None)
        if isinstance(layers, nn.ModuleList) and len(layers) > 0:
            return root
    raise AttributeError(
        "Could not locate decoder ModuleList ('layers') on sender model."
    )


def _resolve_transformer_blocks_and_norm(
    model: nn.Module,
) -> tuple[nn.ModuleList, nn.Module | None, nn.Module | None]:
    """Locate (decoder_layers, final_norm, embed_tokens) across HuggingFace or mocked models."""
    root = _resolve_transformer_root(model)
    layers = getattr(root, "layers")
    norm = getattr(root, "norm", None)
    embed = getattr(root, "embed_tokens", None)
    return (
        layers,
        norm if isinstance(norm, nn.Module) else None,
        embed if isinstance(embed, nn.Module) else None,
    )


class Qwen3VLSender:
    """Frozen Qwen3-VL sender with dual-layer extraction, Token-0 stripping, and NaN guard."""

    def __init__(
        self,
        config: Qwen3SenderConfig,
        *,
        model: nn.Module | None = None,
        processor: Any | None = None,
    ) -> None:
        self.config = config
        self.model = model
        self.processor = processor
        self._dtype = parse_torch_dtype(config.sender_dtype)
        self._resolved_layers: tuple[int, ...] | None = (
            None if config.selected_layers == "auto" else tuple(config.selected_layers)
        )
        self._early_exit_resolved: int | None = None
        self._is_truncated: bool = False
        self._original_num_layers: int | None = None
        self.last_num_generated_tokens: int = 0
        if self.model is not None:
            self._freeze_and_validate_model(self.model)
            if self.config.early_exit_layer is not None:
                self._apply_early_exit_truncation()
            self._resolve_model_layers()

    @property
    def early_exit_layer_resolved(self) -> int | None:
        """Resolved physical early-exit layer index, or None if running full depth."""
        return self._early_exit_resolved

    @property
    def is_truncated(self) -> bool:
        """Whether decoder layers above early_exit_layer have been physically removed."""
        return self._is_truncated

    def _apply_early_exit_truncation(self) -> None:
        """Physically truncate decoder layers in-place to [:early_exit_layer] and free VRAM."""
        if self.config.early_exit_layer is None or self.model is None or self._is_truncated:
            return
        root = _resolve_transformer_root(self.model)
        layers = getattr(root, "layers")
        orig_num_layers = len(layers)
        self._original_num_layers = orig_num_layers
        if isinstance(self.config.early_exit_layer, str):
            target = max(1, orig_num_layers // 2)
        else:
            target = int(self.config.early_exit_layer)
        if target < 1 or target > orig_num_layers:
            raise ValueError(
                f"early_exit_layer={target} out of range for model with "
                f"{orig_num_layers} decoder layers."
            )
        if target < orig_num_layers:
            kept_layers = nn.ModuleList(list(layers[:target]))
            del layers[target:]
            setattr(root, "layers", kept_layers)
            # Replace final RMSNorm with Identity so hidden_states[target] matches full model's
            # pre-norm intermediate residual stream at layer `target` bit-for-bit.
            if isinstance(getattr(root, "norm", None), nn.Module):
                setattr(root, "norm", nn.Identity())
            # Replace lm_head with Identity to skip vocab projection and free un-tied lm_head VRAM.
            if hasattr(self.model, "lm_head"):
                setattr(self.model, "lm_head", nn.Identity())
            self._is_truncated = True
            gc.collect()
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
        self._early_exit_resolved = target
        self._resolved_layers = (target,)

    def _resolve_model_layers(self) -> tuple[int, ...]:
        if self._resolved_layers is not None:
            return self._resolved_layers
        if self.model is None:
            raise RuntimeError("Cannot resolve 'auto' selected_layers before model is loaded.")
        num_layers: int | None = None
        model_cfg = getattr(self.model, "config", None)
        text_cfg = getattr(model_cfg, "text_config", None) if model_cfg is not None else None
        if text_cfg is not None and getattr(text_cfg, "num_hidden_layers", None) is not None:
            num_layers = int(text_cfg.num_hidden_layers)
        elif model_cfg is not None and getattr(model_cfg, "num_hidden_layers", None) is not None:
            num_layers = int(model_cfg.num_hidden_layers)
        else:
            layers, _, _ = _resolve_transformer_blocks_and_norm(self.model)
            num_layers = len(layers)
        if num_layers <= 0:
            raise ValueError(f"Invalid num_hidden_layers={num_layers} on sender model.")
        self._resolved_layers = (max(1, num_layers // 2), num_layers)
        return self._resolved_layers

    @property
    def selected_layers(self) -> tuple[int, ...]:
        """Resolved tuple of extracted layer indices."""
        if self._resolved_layers is not None:
            return self._resolved_layers
        return self._resolve_model_layers()

    @property
    def hidden_size(self) -> int:
        """Dynamic hidden dimension d_in read from loaded sender model config."""
        if self.model is not None:
            model_cfg = getattr(self.model, "config", None)
            text_cfg = getattr(model_cfg, "text_config", None) if model_cfg is not None else None
            if text_cfg is not None and getattr(text_cfg, "hidden_size", None) is not None:
                return int(text_cfg.hidden_size)
            if model_cfg is not None and getattr(model_cfg, "hidden_size", None) is not None:
                return int(model_cfg.hidden_size)
        return 4096

    @staticmethod
    def _freeze_and_validate_model(model: nn.Module) -> None:
        model.eval()
        model.requires_grad_(False)
        trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
        if trainable != 0:
            raise RuntimeError(
                f"Sender model must be 100% frozen, found {trainable} trainable params."
            )
        for mod in model.modules():
            cls_name = type(mod).__name__.lower()
            if any(q in cls_name for q in ("4bit", "8bit", "bnb", "awq", "gptq")):
                raise RuntimeError(f"Quantized sender modules are forbidden: {cls_name}")

    def load(self) -> Qwen3VLSender:
        """Lazily load frozen Qwen3-VL model and processor honoring hardware & offline settings."""
        if self.model is not None and self.processor is not None:
            return self

        caps = detect_device_capabilities()
        if (
            caps.compute_capability == "sm_70"
            and self.config.attn_implementation == "flash_attention_2"
        ):
            raise ValueError(
                "flash_attention_2 is unsupported on Volta (sm_70); use 'sdpa' or 'eager'."
            )

        from transformers import AutoProcessor, Qwen3VLForConditionalGeneration

        sig = inspect.signature(Qwen3VLForConditionalGeneration.from_pretrained)
        dtype_kw = (
            {"dtype": self._dtype} if "dtype" in sig.parameters else {"torch_dtype": self._dtype}
        )

        device_map: Any
        if self.config.sender_device_map in {"cpu", "auto"}:
            device_map = self.config.sender_device_map
        else:
            device_map = {"": self.config.sender_device_map}

        load_kwargs: dict[str, Any] = {
            "device_map": device_map,
            "low_cpu_mem_usage": True,
            "local_files_only": self.config.local_files_only,
            "attn_implementation": self.config.attn_implementation,
            **dtype_kw,
        }
        model = Qwen3VLForConditionalGeneration.from_pretrained(
            self.config.model_id,
            **load_kwargs,
        )
        self._freeze_and_validate_model(model)
        self.model = model
        if self.config.early_exit_layer is not None:
            self._apply_early_exit_truncation()
        processor = AutoProcessor.from_pretrained(
            self.config.model_id,
            local_files_only=self.config.local_files_only,
        )
        self.processor = processor
        self._resolve_model_layers()
        return self

    def _input_device(self) -> torch.device:
        if self.model is None:
            return torch.device("cpu")
        for param in self.model.parameters():
            if param.device.type != "meta":
                return param.device
        return torch.device("cpu")

    def _run_hidden_states_forward(self, model_inputs: dict[str, Any]) -> dict[int, torch.Tensor]:
        assert self.model is not None
        out = self.model(
            **model_inputs,
            output_hidden_states=True,
            use_cache=False,
            logits_to_keep=1,
            return_dict=True,
        )
        hidden_states = out.hidden_states
        return {layer_idx: hidden_states[layer_idx] for layer_idx in self.selected_layers}

    def _run_forward_hooks_forward(self, model_inputs: dict[str, Any]) -> dict[int, torch.Tensor]:
        assert self.model is not None
        layers, final_norm, embed_tokens = _resolve_transformer_blocks_and_norm(self.model)
        num_layers = len(layers)
        captured: dict[int, torch.Tensor] = {}
        handles: list[Any] = []

        def _make_hook(layer_idx: int):
            def _hook(_mod: nn.Module, _inp: Any, output: Any) -> None:
                captured[layer_idx] = _unwrap_hook_output(output)

            return _hook

        try:
            for layer_idx in self.selected_layers:
                if layer_idx > num_layers:
                    raise ValueError(
                        f"Requested layer {layer_idx} exceeds model num_layers={num_layers}."
                    )
                if layer_idx == 0:
                    if embed_tokens is not None:
                        handles.append(embed_tokens.register_forward_hook(_make_hook(0)))
                    else:

                        def _pre_hook(_mod: nn.Module, inp: tuple[Any, ...]) -> None:
                            captured[0] = inp[0]

                        handles.append(layers[0].register_forward_pre_hook(_pre_hook))
                elif layer_idx == num_layers and final_norm is not None:
                    handles.append(final_norm.register_forward_hook(_make_hook(layer_idx)))
                else:
                    handles.append(
                        layers[layer_idx - 1].register_forward_hook(_make_hook(layer_idx))
                    )

            self.model(
                **model_inputs,
                output_hidden_states=False,
                use_cache=False,
                logits_to_keep=1,
                return_dict=True,
            )
        finally:
            for handle in handles:
                handle.remove()

        missing = [idx for idx in self.selected_layers if idx not in captured]
        if missing:
            raise RuntimeError(f"forward_hooks failed to capture layers: {missing}")
        return captured

    def _check_isfinite(self, layer_map: dict[int, torch.Tensor]) -> None:
        if not self.config.fp16_isfinite_guard:
            return
        for layer_idx, tensor in layer_map.items():
            if not torch.all(torch.isfinite(tensor)):
                non_finite = int((~torch.isfinite(tensor)).sum().item())
                raise FloatingPointError(
                    f"Non-finite hidden states detected at Qwen3 layer {layer_idx} "
                    f"(dtype={tensor.dtype}, non_finite_count={non_finite}). "
                    "On Volta sm_70 under fp16, switch to bf16_emulated or float32 fallback."
                )

    def _strip_token0_and_pack(
        self,
        layer_map: dict[int, torch.Tensor],
        attention_mask: torch.Tensor,
        *,
        output_device: str | torch.device = "cpu",
        output_dtype: torch.dtype | None = None,
    ) -> Qwen3ExtractionResult:
        layers_ordered = [layer_map[idx] for idx in self.selected_layers]
        bsz, seq_len, hidden_dim = layers_ordered[0].shape
        if attention_mask.shape != (bsz, seq_len):
            raise ValueError(
                f"Expected attention_mask shape {(bsz, seq_len)}, got {tuple(attention_mask.shape)}"
            )
        target_dtype = output_dtype if output_dtype is not None else layers_ordered[0].dtype
        attn_bool = attention_mask.bool()
        per_sample: list[torch.Tensor] = []

        for b_idx in range(bsz):
            if self.config.token0_policy == "slice_index_0":
                if seq_len <= 1:
                    raise ValueError("Cannot apply slice_index_0 with sequence length <= 1.")
                per_layer = [layer_t[b_idx, 1:, :] for layer_t in layers_ordered]
                valid_b = attn_bool[b_idx, 1:]
                # Keep only valid tokens if desired? No: slice_index_0 preserves padded sequence
                # length S-1 and relies on sender_valid_mask, truncated to max_seq_len.
                stacked = torch.stack(per_layer, dim=0)  # [L, S-1, d]
                if stacked.shape[1] > self.config.max_seq_len:
                    stacked = stacked[:, -self.config.max_seq_len :, :]
                    valid_b = valid_b[-self.config.max_seq_len :]
                # Store full [L, S', d] and track valid_b
                per_sample.append((stacked, valid_b))  # type: ignore[arg-type]
            else:
                # drop_first_valid_token (LIBERO Phase 2 policy)
                valid_row = attn_bool[b_idx]
                valid_count = int(valid_row.sum().item())
                if valid_count <= 1:
                    raise ValueError(
                        f"Batch row {b_idx} has only {valid_count} valid token(s); "
                        "cannot drop Token 0 attention sink."
                    )
                per_layer = [layer_t[b_idx][valid_row][1:, :] for layer_t in layers_ordered]
                stacked = torch.stack(per_layer, dim=0)  # [L, valid_count-1, d]
                if stacked.shape[1] > self.config.max_seq_len:
                    stacked = stacked[:, -self.config.max_seq_len :, :]
                valid_b = torch.ones(stacked.shape[1], dtype=torch.bool, device=stacked.device)
                per_sample.append((stacked, valid_b))  # type: ignore[arg-type]

        # Pack per-sample tensors into [B, L, max_len, d] + [B, max_len] mask
        max_len = max(item[0].shape[1] for item in per_sample)  # type: ignore[index]
        num_layers = len(layers_ordered)
        batched = torch.zeros(
            (bsz, num_layers, max_len, hidden_dim),
            dtype=target_dtype,
            device=output_device,
        )
        batched_mask = torch.zeros((bsz, max_len), dtype=torch.bool, device=output_device)
        clean_samples: list[torch.Tensor] = []

        for b_idx, (st_b, mask_b) in enumerate(per_sample):  # type: ignore[misc]
            cur_len = st_b.shape[1]
            st_moved = st_b.to(device=output_device, dtype=target_dtype).contiguous()
            batched[b_idx, :, :cur_len, :] = st_moved
            batched_mask[b_idx, :cur_len] = mask_b.to(device=output_device)
            clean_samples.append(st_moved)

        return Qwen3ExtractionResult(
            sender_states=batched,
            sender_valid_mask=batched_mask,
            per_sample_states=tuple(clean_samples),
        )

    @torch.inference_mode()
    def extract_from_inputs(
        self,
        model_inputs: dict[str, Any],
        *,
        output_device: str | torch.device = "cpu",
        output_dtype: torch.dtype | None = None,
    ) -> Qwen3ExtractionResult:
        """Run frozen sender forward pass on tokenized inputs and strip Token 0."""
        if self.model is None:
            raise RuntimeError("Sender model is not loaded. Call .load() or pass model=...")
        if "attention_mask" not in model_inputs:
            raise KeyError("model_inputs must include 'attention_mask'.")

        in_dev = self._input_device()
        prepared = {
            k: (v.to(in_dev) if isinstance(v, torch.Tensor) else v) for k, v in model_inputs.items()
        }

        if self.config.sender_extraction_mode == "forward_hooks":
            layer_map = self._run_forward_hooks_forward(prepared)
        else:
            layer_map = self._run_hidden_states_forward(prepared)

        self._check_isfinite(layer_map)
        return self._strip_token0_and_pack(
            layer_map,
            prepared["attention_mask"],
            output_device=output_device,
            output_dtype=output_dtype,
        )

    def _prepare_multimodal_inputs(
        self,
        images_per_sample: Sequence[Sequence[Any]],
        prompts: Sequence[str],
        *,
        system_prompt_override: str | None = None,
    ) -> dict[str, Any]:
        if self.processor is None:
            raise RuntimeError("Sender processor is not loaded. Call .load() or pass processor=...")
        if len(images_per_sample) != len(prompts):
            raise ValueError("images_per_sample and prompts must have the same batch length.")

        from PIL import Image
        from qwen_vl_utils import process_vision_info

        pvi_sig = inspect.signature(process_vision_info)
        pvi_kw = {"image_patch_size": 16} if "image_patch_size" in pvi_sig.parameters else {}
        active_system_prompt = (
            system_prompt_override
            if system_prompt_override is not None
            else self.config.system_prompt
        )

        chat_texts: list[str] = []
        all_images: list[Any] = []
        all_videos: list[Any] = []
        for imgs, prompt_text in zip(images_per_sample, prompts, strict=True):
            blocks: list[dict[str, Any]] = []
            for img in imgs:
                pil_img = img if isinstance(img, Image.Image) else Image.fromarray(img)
                blocks.append(
                    {
                        "type": "image",
                        "image": pil_img.convert("RGB"),
                        "resized_height": self.config.image_size,
                        "resized_width": self.config.image_size,
                    }
                )
            blocks.append({"type": "text", "text": prompt_text})
            msgs = [
                {"role": "system", "content": active_system_prompt},
                {"role": "user", "content": blocks},
            ]
            chat_texts.append(
                self.processor.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
            )
            img_in, vid_in = process_vision_info(msgs, **pvi_kw)
            if img_in:
                all_images.extend(img_in)
            if vid_in:
                all_videos.extend(vid_in)

        proc_kwargs: dict[str, Any] = {
            "text": chat_texts,
            "images": all_images or None,
            "padding": True,
            "return_tensors": "pt",
        }
        if all_videos:
            proc_kwargs["videos"] = all_videos
        return dict(self.processor(**proc_kwargs))

    @torch.inference_mode()
    def extract_prefill(
        self,
        images_per_sample: Sequence[Sequence[Any]],
        prompts: Sequence[str],
        *,
        output_device: str | torch.device = "cpu",
        output_dtype: torch.dtype | None = None,
    ) -> Qwen3ExtractionResult:
        """Prepare multimodal chat inputs and extract dual-layer hidden states."""
        self.load()
        model_inputs = self._prepare_multimodal_inputs(images_per_sample, prompts)
        return self.extract_from_inputs(
            model_inputs,
            output_device=output_device,
            output_dtype=output_dtype,
        )

    @staticmethod
    def format_text_comm_prompt(
        task_goal: str,
        *,
        feedback_block: str | None = None,
        max_words: int = 12,
        prompt_style: str = "subtask",
    ) -> str:
        """Format a fair, verb-constrained Text-CoT prompt (`subtask` or `goal_aligned`)."""
        if prompt_style == "subtask":
            fb = (
                f"\n{feedback_block}\n"
                if feedback_block
                else "\n[VLA->VLM Structured Feedback]: Initial cycle (no prior fast steps).\n"
            )
            return (
                f"Global Manipulation Task: {task_goal}\n"
                f"Visual Stream: Current camera observation.{fb}"
                f"Output ONLY a concise <= {max_words}-word verb-led immediate subtask instruction "
                "for the low-level robot arm."
            )
        if prompt_style == "goal_aligned":
            return (
                f"Global Manipulation Goal: {task_goal}\n"
                "Inspect the camera observation and the global manipulation goal above.\n"
                f"Output ONLY a single concise lowercase imperative tabletop goal command "
                f"(<= {max_words} words, no trailing period, no reasoning, no micro-level "
                "gripper/joint decomposition) suitable for a goal-conditioned VLA policy."
            )
        if prompt_style == "domain_fewshot":
            return (
                f"Global Manipulation Goal: {task_goal}\n"
                "Inspect the camera observation and the global manipulation goal above.\n"
                "Output ONLY the single lowercase imperative tabletop goal command "
                "(no bullet, no quotes, no trailing period, no reasoning)."
            )
        raise ValueError(f"Unsupported prompt_style: {prompt_style!r}")

    @torch.inference_mode()
    def generate_text_comm(
        self,
        images: Sequence[Any],
        task_goal: str,
        *,
        feedback_block: str | None = None,
        max_new_tokens: int | None = None,
        max_words: int | None = None,
        prompt_style: str = "subtask",
        system_prompt_override: str | None = None,
    ) -> str:
        """Run separated verb-constrained Text-CoT generation (never mixed with latent prefill)."""
        if self.config.early_exit_layer is not None or self._is_truncated:
            raise RuntimeError(
                f"generate_text_comm is unsupported on a truncated early-exit sender "
                f"(early_exit_layer={self.config.early_exit_layer!r}); decoder layers above "
                "the exit layer and lm_head have been physically removed."
            )
        self.load()
        assert self.model is not None and self.processor is not None

        eff_max_new_tokens = (
            int(max_new_tokens)
            if max_new_tokens is not None
            else (
                int(self.config.text_comm_max_new_tokens)
                if self.config.text_comm_max_new_tokens is not None
                else 20
            )
        )
        if max_words is not None:
            eff_max_words = int(max_words)
        elif max_new_tokens is not None or self.config.text_comm_max_new_tokens is not None:
            eff_max_words = max(24, eff_max_new_tokens)
        else:
            eff_max_words = 12

        prompt = self.format_text_comm_prompt(
            task_goal,
            feedback_block=feedback_block,
            max_words=eff_max_words,
            prompt_style=prompt_style,
        )
        model_inputs = self._prepare_multimodal_inputs(
            [images],
            [prompt],
            system_prompt_override=system_prompt_override,
        )
        in_dev = self._input_device()
        prepared = {
            k: (v.to(in_dev) if isinstance(v, torch.Tensor) else v) for k, v in model_inputs.items()
        }
        gen_ids = self.model.generate(
            **prepared, max_new_tokens=eff_max_new_tokens, do_sample=False
        )
        prompt_len = int(prepared["input_ids"].shape[1])
        gen_tokens = gen_ids[0, prompt_len:]
        self.last_num_generated_tokens = int(gen_tokens.numel())
        decoded = self.processor.decode(gen_tokens, skip_special_tokens=True)
        if prompt_style == "domain_fewshot":
            first_line = next(
                (ln.strip() for ln in decoded.splitlines() if ln.strip()),
                decoded.strip(),
            )
            first_line = first_line.lstrip("-*• ").strip().strip("\"'`")
            words = first_line.split()
            text = " ".join(words[:eff_max_words]).rstrip(".").lower()
            return text
        words = decoded.strip().split()
        text = " ".join(words[:eff_max_words])
        if prompt_style == "goal_aligned":
            text = text.rstrip(".").lower()
        return text
