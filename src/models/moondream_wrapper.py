"""Moondream2 integration with QueryGuidedTokenPruner.

Supports both Hugging Face ``vikhyatk/moondream2`` revisions:
  - Classic interface (e.g. 2024-08-26): ``vision_encoder`` -> ``input_embeds``
    -> ``text_model``.
  - Modular KV-prefill interface (2025+ / main): ``model._run_vision_encoder``
    -> ``encode_image`` -> ``query``.
"""

from __future__ import annotations

import functools
import time
from typing import Any, Optional, Tuple

import torch

from src.pruner.qtsm_pruner import QueryGuidedTokenPruner
from .base import BaseQTSMWrapper, PruningTelemetry


def _sync_if_cuda(device: torch.device) -> None:
    if device.type == "cuda" and torch.cuda.is_available():
        torch.cuda.synchronize(device)


class QTSMMoondream2Wrapper(BaseQTSMWrapper):
    """Plug-and-play QTSM-VLM wrapper for ``vikhyatk/moondream2``."""

    def __init__(
        self,
        model: Any,
        pruner: QueryGuidedTokenPruner,
        tokenizer: Optional[Any] = None,
        sync_for_timing: bool = False,
    ) -> None:
        super().__init__(model=model, pruner=pruner, processor=tokenizer)
        self.tokenizer = tokenizer
        self.sync_for_timing = bool(sync_for_timing)
        self.backend = self._detect_backend()
        self._pending_query_embeds: Optional[torch.Tensor] = None
        self._pending_spatial_shape: Optional[Tuple[int, int]] = None
        self._pending_pruning_ratio: Optional[float] = None
        self._orig_run_vision_encoder: Optional[Any] = None

    @property
    def is_hooked(self) -> bool:
        return len(self._hook_handles) > 0 or self._orig_run_vision_encoder is not None

    def detach_hooks(self) -> None:
        super().detach_hooks()
        if self._orig_run_vision_encoder is not None:
            inner = getattr(self.model, "model", self.model)
            inner._run_vision_encoder = self._orig_run_vision_encoder
            self._orig_run_vision_encoder = None

    def _detect_backend(self) -> str:
        if hasattr(self.model, "vision_encoder") and hasattr(
            self.model, "input_embeds"
        ):
            return "classic"
        inner = getattr(self.model, "model", self.model)
        if hasattr(inner, "_run_vision_encoder") or (
            hasattr(inner, "_vis_enc") and hasattr(inner, "_prefill")
        ):
            return "modular"
        raise AttributeError(
            "Unsupported Moondream2 interface: expected either "
            "(vision_encoder, input_embeds) or (model._run_vision_encoder)."
        )

    def _encode_query_embeddings(self, prompt: str, device: torch.device) -> torch.Tensor:
        if self.tokenizer is None:
            raise ValueError(
                "tokenizer must be provided to compute query embeddings in Moondream2"
            )
        try:
            encoded = self.tokenizer(
                prompt, add_special_tokens=False, return_tensors="pt"
            )
            input_ids = encoded["input_ids"]
            if input_ids.numel() == 0:
                encoded = self.tokenizer(prompt, return_tensors="pt")
                input_ids = encoded["input_ids"]
        except TypeError:
            encoded = self.tokenizer(prompt, return_tensors="pt")
            input_ids = encoded["input_ids"]

        input_ids = input_ids.to(device)

        if self.backend == "classic":
            embed_fn = self.model.text_model.get_input_embeddings()
            return embed_fn(input_ids)

        inner = getattr(self.model, "model", self.model)
        if hasattr(inner, "_embed"):
            return inner._embed(input_ids)
        if hasattr(inner, "text"):
            text_mod = inner.text
            wte = None
            if hasattr(text_mod, "wte"):
                wte = text_mod.wte
            elif isinstance(
                text_mod, (torch.nn.ModuleDict, torch.nn.ParameterDict, dict)
            ) and "wte" in text_mod:
                wte = text_mod["wte"]
            if wte is not None:
                if isinstance(wte, torch.Tensor):
                    return torch.nn.functional.embedding(input_ids, wte)
                if callable(wte):
                    return wte(input_ids)
        if hasattr(self.model, "get_input_embeddings"):
            return self.model.get_input_embeddings()(input_ids)
        raise AttributeError("Could not locate Moondream2 text embedding layer")

    def prune_visual_embeddings(
        self,
        image_embeds: torch.Tensor,
        query_embeds: torch.Tensor,
        spatial_shape: Optional[Tuple[int, int]] = None,
        pruning_ratio: Optional[float] = None,
    ) -> torch.Tensor:
        """Prune Moondream2 visual embeddings (B, N_v, d) or (N_v, d)."""
        squeezed = image_embeds.ndim == 2
        x_v = image_embeds.unsqueeze(0) if squeezed else image_embeds
        x_t = query_embeds.unsqueeze(0) if query_embeds.ndim == 2 else query_embeds

        if x_t.shape[0] == 1 and x_v.shape[0] > 1:
            x_t = x_t.expand(x_v.shape[0], -1, -1)

        self._sync_pruner_to(x_v)
        if self.sync_for_timing:
            _sync_if_cuda(x_v.device)
        t0 = time.perf_counter()
        result = self.pruner(
            visual_tokens=x_v,
            text_tokens=x_t,
            spatial_shape=spatial_shape,
            pruning_ratio=pruning_ratio,
        )
        if self.sync_for_timing:
            _sync_if_cuda(x_v.device)
        pruner_ms = (time.perf_counter() - t0) * 1000.0

        self.last_telemetry = PruningTelemetry(
            num_visual_tokens_before=int(x_v.shape[1]),
            num_visual_tokens_after=int(result.pruned_visual_tokens.shape[1]),
            num_text_tokens=int(x_t.shape[1]),
            seq_len_before=int(x_v.shape[1] + x_t.shape[1]),
            seq_len_after=int(result.pruned_visual_tokens.shape[1] + x_t.shape[1]),
            pruner_latency_ms=pruner_ms,
            kept_indices=result.kept_indices,
            saliency_scores=result.saliency_scores,
        )

        return (
            result.pruned_visual_tokens.squeeze(0)
            if squeezed
            else result.pruned_visual_tokens
        )

    @torch.no_grad()
    def generate(
        self,
        image: Any,
        prompt: str,
        query_text: Optional[str] = None,
        spatial_shape: Optional[Tuple[int, int]] = None,
        pruning_ratio: Optional[float] = None,
        max_new_tokens: Optional[int] = None,
        **generate_kwargs: Any,
    ) -> Any:
        """Encode image, prune visual tokens using the prompt query, and decode."""
        scoring_prompt = query_text or prompt

        if self.backend == "classic":
            image_embeds = (
                self.model.encode_image(image)
                if hasattr(self.model, "encode_image")
                else self.model.vision_encoder(image)
            )
            query_embeds = self._encode_query_embeddings(
                scoring_prompt, image_embeds.device
            )
            pruned_image_embeds = self.prune_visual_embeddings(
                image_embeds=image_embeds,
                query_embeds=query_embeds,
                spatial_shape=spatial_shape,
                pruning_ratio=pruning_ratio,
            )
            formatted_prompt = (
                prompt
                if "Answer:" in prompt
                else f"Question: {prompt}\n\nAnswer:"
            )
            inputs_embeds = self.model.input_embeds(
                formatted_prompt, pruned_image_embeds, self.tokenizer
            )
            attention_mask = torch.ones(
                inputs_embeds.shape[:2],
                dtype=torch.long,
                device=inputs_embeds.device,
            )
            gen_kwargs = dict(generate_kwargs)
            if max_new_tokens is not None:
                gen_kwargs["max_new_tokens"] = max_new_tokens
            return self.model.text_model.generate(
                inputs_embeds=inputs_embeds,
                attention_mask=attention_mask,
                **gen_kwargs,
            )

        # Modular 2025+ backend: intercept _run_vision_encoder before KV prefill.
        inner = getattr(self.model, "model", self.model)
        first_param = next(inner.parameters())
        self._pending_query_embeds = self._encode_query_embeddings(
            scoring_prompt, first_param.device
        )
        self._pending_spatial_shape = spatial_shape
        self._pending_pruning_ratio = pruning_ratio

        was_hooked = self.is_hooked
        if not was_hooked:
            self.attach_hooks()
        try:
            encoded = self.model.encode_image(image)
            settings = dict(generate_kwargs.pop("settings", {}) or {})
            if max_new_tokens is not None:
                settings["max_tokens"] = max_new_tokens
            if settings:
                return self.model.query(
                    encoded, question=prompt, settings=settings, **generate_kwargs
                )
            return self.model.query(encoded, question=prompt, **generate_kwargs)
        finally:
            self._pending_query_embeds = None
            self._pending_spatial_shape = None
            self._pending_pruning_ratio = None
            if not was_hooked:
                self.detach_hooks()

    def attach_hooks(self) -> None:
        """Attach hook on Moondream2's visual encoder projection output."""
        if self.is_hooked:
            return

        if self.backend == "classic":
            def _vis_post_hook(_module: Any, _args: Any, output: torch.Tensor) -> torch.Tensor:
                if self._pending_query_embeds is None:
                    return output
                return self.prune_visual_embeddings(
                    image_embeds=output,
                    query_embeds=self._pending_query_embeds,
                    spatial_shape=self._pending_spatial_shape,
                    pruning_ratio=self._pending_pruning_ratio,
                )

            self._hook_handles.append(
                self.model.vision_encoder.register_forward_hook(_vis_post_hook)
            )
            return

        inner = getattr(self.model, "model", self.model)
        if hasattr(inner, "_run_vision_encoder"):
            orig_fn = inner._run_vision_encoder
            self._orig_run_vision_encoder = orig_fn

            @functools.wraps(orig_fn)
            def _wrapped_run_vision_encoder(image: Any) -> torch.Tensor:
                img_emb = orig_fn(image)
                if self._pending_query_embeds is None:
                    return img_emb
                return self.prune_visual_embeddings(
                    image_embeds=img_emb,
                    query_embeds=self._pending_query_embeds,
                    spatial_shape=self._pending_spatial_shape,
                    pruning_ratio=self._pending_pruning_ratio,
                )

            inner._run_vision_encoder = _wrapped_run_vision_encoder
        elif isinstance(getattr(inner, "_vis_enc", None), torch.nn.Module):
            def _mod_vis_hook(_module: Any, _args: Any, output: torch.Tensor) -> torch.Tensor:
                if self._pending_query_embeds is None:
                    return output
                return self.prune_visual_embeddings(
                    image_embeds=output,
                    query_embeds=self._pending_query_embeds,
                    spatial_shape=self._pending_spatial_shape,
                    pruning_ratio=self._pending_pruning_ratio,
                )

            self._hook_handles.append(
                inner._vis_enc.register_forward_hook(_mod_vis_hook)
            )
