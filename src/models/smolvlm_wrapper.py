"""SmolVLM (SmolVLM-256M / 500M) integration with QueryGuidedTokenPruner.

Supports two complementary integration paths:
  1. ``prepare_pruned_inputs`` / ``generate``: runs vision_model + connector,
     prunes visual tokens via QueryGuidedTokenPruner, and feeds pruned
     ``inputs_embeds`` + aligned ``attention_mask`` + ``position_ids`` into
     the language decoder / ``generate()``.
  2. ``attach_hooks`` / ``detach_hooks``: attaches lightweight PyTorch forward
     pre-hooks on ``SmolVLMModel`` and ``text_model`` so standard
     ``model(**inputs)`` and ``model.generate(**inputs)`` prune visual tokens
     immediately after the connector/inputs_merger before LLM prefill.
"""

from __future__ import annotations

import math
import time
from typing import Any, Dict, Optional, Sequence, Tuple

import torch

from src.pruner.qtsm_pruner import QueryGuidedTokenPruner
from .base import BaseQTSMWrapper, PruningTelemetry


def _unpack_image_features(image_outputs: Any) -> torch.Tensor:
    """Normalize transformers v4 (Tensor/list) and v5 (BaseModelOutput) outputs."""
    if hasattr(image_outputs, "pooler_output") and image_outputs.pooler_output is not None:
        feats = image_outputs.pooler_output
    elif hasattr(image_outputs, "last_hidden_state") and not isinstance(
        image_outputs, torch.Tensor
    ):
        feats = image_outputs.last_hidden_state
    else:
        feats = image_outputs

    if isinstance(feats, (tuple, list)):
        if len(feats) == 0:
            raise ValueError("Empty image features returned by vision connector")
        if feats[0].ndim == 2:
            # List of (N_patches, d) per image -> flatten into (1, sum_N, d) or stack
            return torch.cat(feats, dim=0).unsqueeze(0)
        return torch.cat(feats, dim=1)
    return feats


def _sync_if_cuda(device: torch.device) -> None:
    if device.type == "cuda" and torch.cuda.is_available():
        torch.cuda.synchronize(device)


def _get_cache_seq_len(past_kv: Any) -> int:
    if past_kv is None:
        return 0
    if hasattr(past_kv, "get_seq_length"):
        return int(past_kv.get_seq_length())
    if isinstance(past_kv, (tuple, list)) and len(past_kv) > 0 and len(past_kv[0]) > 0:
        return int(past_kv[0][0].shape[2])
    return 0


class QTSMSmolVLMWrapper(BaseQTSMWrapper):
    """Plug-and-play QTSM-VLM wrapper for Hugging Face SmolVLM models.

    Works with ``SmolVLMForConditionalGeneration`` (``model.model``) as well as
    ``SmolVLMModel`` directly.
    """

    def __init__(
        self,
        model: Any,
        pruner: QueryGuidedTokenPruner,
        processor: Optional[Any] = None,
        exclude_query_token_ids: Optional[Sequence[int]] = None,
        use_llm_layer0: bool = False,
        tile_shape: Optional[Tuple[int, int]] = None,
        sync_for_timing: bool = False,
    ) -> None:
        super().__init__(model=model, pruner=pruner, processor=processor)
        self.core = getattr(model, "model", model)
        self.image_token_id = self._resolve_image_token_id()
        self.exclude_query_token_ids = self._resolve_excluded_token_ids(
            exclude_query_token_ids
        )
        self.use_llm_layer0 = bool(use_llm_layer0)
        self.tile_shape = tile_shape if tile_shape is not None else self._resolve_tile_shape()
        self.sync_for_timing = bool(sync_for_timing)

        # State used by forward hooks during model.generate()
        self._captured_input_ids: Optional[torch.Tensor] = None
        self._kept_prompt_mask: Optional[torch.Tensor] = None
        self._orig_prompt_len: Optional[int] = None
        self._decode_trim_count: int = 0

    def _resolve_excluded_token_ids(
        self, explicit_ids: Optional[Sequence[int]]
    ) -> set[int]:
        excluded = set(explicit_ids or ())
        if self.processor is not None:
            tok = getattr(self.processor, "tokenizer", self.processor)
            all_special = getattr(tok, "all_special_ids", None)
            if all_special:
                excluded.update(int(i) for i in all_special if i is not None)
        return excluded

    def _resolve_tile_shape(self) -> Optional[Tuple[int, int]]:
        seq_len = getattr(self.core, "image_seq_len", None)
        if isinstance(seq_len, int) and seq_len > 1:
            side = math.isqrt(seq_len)
            if side * side == seq_len:
                return (side, side)
        return None

    def _resolve_image_token_id(self) -> int:
        if hasattr(self.core, "image_token_id"):
            return int(self.core.image_token_id)
        cfg = getattr(self.model, "config", None)
        if cfg is not None and hasattr(cfg, "image_token_id"):
            return int(cfg.image_token_id)
        raise AttributeError(
            "Could not resolve image_token_id from SmolVLM model or config"
        )

    def _get_text_embeddings(self, input_ids: torch.Tensor) -> torch.Tensor:
        embed_layer = self.core.text_model.get_input_embeddings()
        return embed_layer(input_ids)

    def _extract_visual_features(
        self,
        pixel_values: torch.Tensor,
        pixel_attention_mask: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        if hasattr(self.core, "get_image_features"):
            if pixel_attention_mask is not None:
                raw = self.core.get_image_features(
                    pixel_values=pixel_values,
                    pixel_attention_mask=pixel_attention_mask,
                )
            else:
                raw = self.core.get_image_features(pixel_values=pixel_values)
            return _unpack_image_features(raw)

        # Fallback: direct vision_model -> connector path
        vision_out = (
            self.core.vision_model(
                pixel_values=pixel_values,
                patch_attention_mask=pixel_attention_mask,
            )
            if pixel_attention_mask is not None
            else self.core.vision_model(pixel_values=pixel_values)
        )
        hidden = (
            vision_out.last_hidden_state
            if hasattr(vision_out, "last_hidden_state")
            else vision_out[0]
        )
        return self.core.connector(hidden)

    def _merge_modalities(
        self,
        input_ids: torch.Tensor,
        inputs_embeds: torch.Tensor,
        image_hidden_states: torch.Tensor,
    ) -> torch.Tensor:
        if hasattr(self.core, "inputs_merger"):
            return self.core.inputs_merger(
                input_ids=input_ids,
                inputs_embeds=inputs_embeds,
                image_hidden_states=image_hidden_states,
            )
        # Generic scatter fallback matching SmolVLM's <image> mask replacement
        merged = inputs_embeds.clone()
        image_mask = input_ids == self.image_token_id
        flat_features = image_hidden_states.reshape(-1, merged.shape[-1]).to(
            dtype=merged.dtype, device=merged.device
        )
        num_slots = int(image_mask.sum().item())
        if flat_features.shape[0] != num_slots:
            raise ValueError(
                f"Image feature count ({flat_features.shape[0]}) does not match "
                f"image token slots ({num_slots}) in input_ids"
            )
        merged[image_mask] = flat_features
        return merged

    def _build_query_mask(
        self,
        input_ids_row: torch.Tensor,
        attention_mask_row: torch.Tensor,
        vis_mask_row: torch.Tensor,
    ) -> torch.Tensor:
        query_mask = (~vis_mask_row) & attention_mask_row.bool()
        for tok_id in self.exclude_query_token_ids:
            query_mask = query_mask & (input_ids_row != tok_id)
        # Fallback to all non-image tokens if exclusion leaves nothing
        if not bool(query_mask.any()):
            query_mask = ~vis_mask_row
        return query_mask

    def _compute_layer0_saliency(
        self,
        x_v: torch.Tensor,
        x_t: torch.Tensor,
        spatial_shape: Optional[Tuple[int, int]],
        tile_shape: Optional[Tuple[int, int]],
    ) -> Optional[torch.Tensor]:
        """Compute cross-modal saliency via frozen LLM Layer-0 Q/K projections."""
        if not (
            self.use_llm_layer0
            and type(self.pruner) is QueryGuidedTokenPruner
            and self.pruner.training_free
        ):
            return None

        text_model = getattr(self.core, "text_model", None)
        layers = getattr(text_model, "layers", None) if text_model is not None else None
        if not layers or len(layers) == 0:
            return None

        layer0 = layers[0]
        ln = getattr(layer0, "input_layernorm", None)
        attn = getattr(layer0, "self_attn", None)
        if ln is None or attn is None:
            return None
        q_proj = getattr(attn, "q_proj", None)
        k_proj = getattr(attn, "k_proj", None)
        if q_proj is None or k_proj is None:
            return None

        target_dtype = q_proj.weight.dtype
        norm_v = ln(x_v.to(dtype=target_dtype))
        norm_t = ln(x_t.to(dtype=target_dtype))

        q_states = q_proj(norm_t)  # (B, N_t, H_q * d_h)
        k_states = k_proj(norm_v)  # (B, N_v, H_kv * d_h)

        head_dim = getattr(attn, "head_dim", None)
        if head_dim is None:
            cfg = getattr(attn, "config", None) or getattr(text_model, "config", None)
            num_heads = getattr(cfg, "num_attention_heads", None)
            if not num_heads:
                return None
            head_dim = q_states.shape[-1] // int(num_heads)

        n_q_heads = q_states.shape[-1] // head_dim
        n_kv_heads = k_states.shape[-1] // head_dim

        q_4d = q_states.view(q_states.shape[0], q_states.shape[1], n_q_heads, head_dim).transpose(1, 2)
        k_4d = k_states.view(k_states.shape[0], k_states.shape[1], n_kv_heads, head_dim).transpose(1, 2)
        if n_kv_heads != n_q_heads and n_q_heads % n_kv_heads == 0:
            k_4d = k_4d.repeat_interleave(n_q_heads // n_kv_heads, dim=1)

        return self.pruner.compute_saliency_from_qk(
            visual_keys=k_4d,
            text_queries=q_4d,
            spatial_shape=spatial_shape,
            tile_shape=tile_shape,
        )

    def _embed_query_text(
        self, query_text: Optional[str], device: torch.device
    ) -> Optional[torch.Tensor]:
        if not query_text or self.processor is None:
            return None
        tok = getattr(self.processor, "tokenizer", self.processor)
        encoded = tok(query_text, add_special_tokens=False, return_tensors="pt")
        q_ids = encoded["input_ids"]
        if q_ids.numel() == 0:
            return None
        return self._get_text_embeddings(q_ids.to(device=device))

    def _prune_merged_sequence(
        self,
        input_ids: torch.Tensor,
        merged_embeds: torch.Tensor,
        attention_mask: Optional[torch.Tensor] = None,
        spatial_shape: Optional[Tuple[int, int]] = None,
        pruning_ratio: Optional[float] = None,
        query_embeds: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """Prune visual token positions inside merged multimodal embeddings.

        Returns:
            Tuple of:
              - pruned_embeds: (B, L_pruned, d)
              - pruned_attention_mask: (B, L_pruned)
              - pruned_position_ids: (B, L_pruned)
              - cache_position: (L_pruned,)
              - full_keep_mask: (B, L_orig) boolean mask of retained sequence slots
        """
        bsz, seq_len, hidden_dim = merged_embeds.shape
        device = merged_embeds.device
        if attention_mask is None:
            attention_mask = torch.ones((bsz, seq_len), dtype=torch.long, device=device)

        is_image = input_ids == self.image_token_id
        full_keep_mask = torch.ones((bsz, seq_len), dtype=torch.bool, device=device)

        per_sample_embeds = []
        per_sample_masks = []
        kept_indices_list = []
        saliency_list = []
        n_v_total = 0
        k_total = 0
        n_t_total = 0

        if self.sync_for_timing:
            _sync_if_cuda(device)
        t0 = time.perf_counter()

        for b in range(bsz):
            vis_mask_b = is_image[b]
            vis_positions = vis_mask_b.nonzero(as_tuple=True)[0]
            num_vis = int(vis_positions.numel())

            if num_vis == 0:
                per_sample_embeds.append(merged_embeds[b])
                per_sample_masks.append(attention_mask[b])
                continue

            x_v = merged_embeds[b, vis_positions].unsqueeze(0)  # (1, N_v, d)
            if query_embeds is not None:
                x_t = query_embeds[b : b + 1] if query_embeds.shape[0] > 1 else query_embeds[:1]
            else:
                query_mask_b = self._build_query_mask(
                    input_ids[b], attention_mask[b], vis_mask_b
                )
                x_t = merged_embeds[b, query_mask_b].unsqueeze(0)   # (1, N_t, d)

            # Ensure pruner dtype/device matches embeddings if pruner has weights
            self._sync_pruner_to(x_v)
            eff_tile = self.tile_shape
            pre_saliency = self._compute_layer0_saliency(
                x_v, x_t, spatial_shape=spatial_shape, tile_shape=eff_tile
            )
            if type(self.pruner) is QueryGuidedTokenPruner or hasattr(
                self.pruner, "tile_shape"
            ):
                result = self.pruner(
                    visual_tokens=x_v,
                    text_tokens=x_t,
                    spatial_shape=spatial_shape,
                    tile_shape=eff_tile,
                    pruning_ratio=pruning_ratio,
                    precomputed_saliency=pre_saliency,
                )
            else:
                result = self.pruner(
                    visual_tokens=x_v,
                    text_tokens=x_t,
                    spatial_shape=spatial_shape,
                    pruning_ratio=pruning_ratio,
                )
            kept_vis = result.kept_indices[0]  # (k,)
            kept_seq_positions = vis_positions[kept_vis]

            keep_b = ~vis_mask_b
            keep_b[kept_seq_positions] = True
            full_keep_mask[b] = keep_b

            per_sample_embeds.append(merged_embeds[b, keep_b])
            per_sample_masks.append(attention_mask[b, keep_b])

            kept_indices_list.append(kept_vis)
            saliency_list.append(result.saliency_scores[0])
            n_v_total = num_vis
            k_total = int(kept_vis.numel())
            n_t_total = int(x_t.shape[1])

        if self.sync_for_timing:
            _sync_if_cuda(device)
        pruner_ms = (time.perf_counter() - t0) * 1000.0

        lengths = [t.shape[0] for t in per_sample_embeds]
        max_len = max(lengths)

        if all(length == max_len for length in lengths):
            pruned_embeds = torch.stack(per_sample_embeds, dim=0)
            pruned_mask = torch.stack(per_sample_masks, dim=0)
        else:
            # Left-pad uneven pruned sequences cleanly for causal LM decoding
            pruned_embeds = merged_embeds.new_zeros((bsz, max_len, hidden_dim))
            pruned_mask = attention_mask.new_zeros((bsz, max_len))
            for b, (emb, msk) in enumerate(zip(per_sample_embeds, per_sample_masks)):
                pad_len = max_len - emb.shape[0]
                pruned_embeds[b, pad_len:] = emb
                pruned_mask[b, pad_len:] = msk

        pruned_position_ids = (pruned_mask.long().cumsum(dim=-1) - 1).clamp(min=0)
        cache_position = torch.arange(max_len, dtype=torch.long, device=device)

        if kept_indices_list:
            # Pad or stack telemetry tensors when shapes match
            try:
                kept_idx_tensor = torch.stack(kept_indices_list, dim=0)
                saliency_tensor = torch.stack(saliency_list, dim=0)
            except RuntimeError:
                kept_idx_tensor = kept_indices_list[0].unsqueeze(0)
                saliency_tensor = saliency_list[0].unsqueeze(0)

            self.last_telemetry = PruningTelemetry(
                num_visual_tokens_before=n_v_total,
                num_visual_tokens_after=k_total,
                num_text_tokens=n_t_total,
                seq_len_before=seq_len,
                seq_len_after=max_len,
                pruner_latency_ms=pruner_ms,
                kept_indices=kept_idx_tensor,
                saliency_scores=saliency_tensor,
            )

        return (
            pruned_embeds,
            pruned_mask,
            pruned_position_ids,
            cache_position,
            full_keep_mask,
        )

    @torch.no_grad()
    def prepare_pruned_inputs(
        self,
        input_ids: torch.Tensor,
        pixel_values: Optional[torch.Tensor] = None,
        pixel_attention_mask: Optional[torch.Tensor] = None,
        attention_mask: Optional[torch.Tensor] = None,
        spatial_shape: Optional[Tuple[int, int]] = None,
        pruning_ratio: Optional[float] = None,
        query_text: Optional[str] = None,
    ) -> Dict[str, torch.Tensor]:
        """Run vision_model + connector, prune visual tokens, and return aligned decoder inputs."""
        text_embeds = self._get_text_embeddings(input_ids)
        query_embeds = self._embed_query_text(query_text, input_ids.device)

        if pixel_values is not None:
            image_features = self._extract_visual_features(
                pixel_values=pixel_values,
                pixel_attention_mask=pixel_attention_mask,
            )
            merged_embeds = self._merge_modalities(
                input_ids=input_ids,
                inputs_embeds=text_embeds,
                image_hidden_states=image_features,
            )
        else:
            merged_embeds = text_embeds

        pruned_embeds, pruned_mask, pruned_pos_ids, cache_pos, _ = (
            self._prune_merged_sequence(
                input_ids=input_ids,
                merged_embeds=merged_embeds,
                attention_mask=attention_mask,
                spatial_shape=spatial_shape,
                pruning_ratio=pruning_ratio,
                query_embeds=query_embeds,
            )
        )

        return {
            "inputs_embeds": pruned_embeds,
            "attention_mask": pruned_mask,
            "position_ids": pruned_pos_ids,
            "cache_position": cache_pos,
        }

    @torch.no_grad()
    def generate(
        self,
        input_ids: torch.Tensor,
        pixel_values: Optional[torch.Tensor] = None,
        pixel_attention_mask: Optional[torch.Tensor] = None,
        attention_mask: Optional[torch.Tensor] = None,
        spatial_shape: Optional[Tuple[int, int]] = None,
        pruning_ratio: Optional[float] = None,
        query_text: Optional[str] = None,
        **generate_kwargs: Any,
    ) -> Any:
        """Prune visual tokens before prefill and run ``model.generate``."""
        was_hooked = self.is_hooked
        if was_hooked:
            self.detach_hooks()
        try:
            pruned_inputs = self.prepare_pruned_inputs(
                input_ids=input_ids,
                pixel_values=pixel_values,
                pixel_attention_mask=pixel_attention_mask,
                attention_mask=attention_mask,
                spatial_shape=spatial_shape,
                pruning_ratio=pruning_ratio,
                query_text=query_text,
            )
            # GenerationMixin computes cache_position/position_ids from inputs_embeds
            # and attention_mask; passing inputs_embeds skips re-running vision_model.
            return self.model.generate(
                inputs_embeds=pruned_inputs["inputs_embeds"],
                attention_mask=pruned_inputs["attention_mask"],
                **generate_kwargs,
            )
        finally:
            if was_hooked:
                self.attach_hooks()

    def attach_hooks(self) -> None:
        """Attach PyTorch pre-forward hooks between connector/inputs_merger and text_model."""
        if self.is_hooked:
            return

        def _core_pre_hook(
            _module: Any, args: Tuple[Any, ...], kwargs: Dict[str, Any]
        ) -> None:
            input_ids = kwargs.get("input_ids")
            if input_ids is None and len(args) > 0:
                input_ids = args[0]
            if input_ids is not None:
                self._captured_input_ids = input_ids
                # Reset per-prompt decode state when a new multi-token prefill begins
                if input_ids.shape[1] > 1:
                    self._kept_prompt_mask = None
                    self._orig_prompt_len = None
                    self._decode_trim_count = 0

        def _text_model_pre_hook(
            _module: Any, args: Tuple[Any, ...], kwargs: Dict[str, Any]
        ) -> Optional[Tuple[Tuple[Any, ...], Dict[str, Any]]]:
            inputs_embeds = kwargs.get("inputs_embeds")
            attention_mask = kwargs.get("attention_mask")
            position_ids = kwargs.get("position_ids")
            cache_position = kwargs.get("cache_position")
            past_kv = kwargs.get("past_key_values")
            if past_kv is None:
                past_kv = kwargs.get("cache")

            past_len = _get_cache_seq_len(past_kv)

            # Prefill phase: merged embeddings include image slots and KV cache is empty.
            if (
                inputs_embeds is not None
                and past_len == 0
                and inputs_embeds.shape[1] > 1
                and self._captured_input_ids is not None
                and self._captured_input_ids.shape[:2] == inputs_embeds.shape[:2]
                and bool((self._captured_input_ids == self.image_token_id).any())
            ):
                orig_len = inputs_embeds.shape[1]
                (
                    pruned_embeds,
                    pruned_mask,
                    pruned_pos_ids,
                    pruned_cache_pos,
                    _,
                ) = self._prune_merged_sequence(
                    input_ids=self._captured_input_ids,
                    merged_embeds=inputs_embeds,
                    attention_mask=attention_mask,
                )
                self._orig_prompt_len = orig_len
                self._kept_prompt_mask = pruned_mask
                self._decode_trim_count = orig_len - pruned_embeds.shape[1]

                new_kwargs = dict(kwargs)
                new_kwargs["inputs_embeds"] = pruned_embeds
                new_kwargs["attention_mask"] = pruned_mask
                if position_ids is not None or "position_ids" in kwargs:
                    new_kwargs["position_ids"] = pruned_pos_ids
                if cache_position is not None or "cache_position" in kwargs:
                    new_kwargs["cache_position"] = pruned_cache_pos
                return args, new_kwargs

            # Decode phase during raw model.generate(): align attention_mask,
            # position_ids, and cache_position to the truncated KV cache length.
            if (
                self._decode_trim_count > 0
                and self._kept_prompt_mask is not None
                and self._orig_prompt_len is not None
                and past_len > 0
            ):
                new_kwargs = dict(kwargs)
                if attention_mask is not None and attention_mask.shape[1] > self._orig_prompt_len:
                    gen_tail = attention_mask[:, self._orig_prompt_len :]
                    new_kwargs["attention_mask"] = torch.cat(
                        [self._kept_prompt_mask, gen_tail], dim=1
                    )
                if cache_position is not None:
                    new_kwargs["cache_position"] = cache_position - self._decode_trim_count
                if position_ids is not None:
                    new_kwargs["position_ids"] = position_ids - self._decode_trim_count
                return args, new_kwargs

            return None

        self._hook_handles.append(
            self.core.register_forward_pre_hook(_core_pre_hook, with_kwargs=True)
        )
        self._hook_handles.append(
            self.core.text_model.register_forward_pre_hook(
                _text_model_pre_hook, with_kwargs=True
            )
        )
