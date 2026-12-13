"""Moondream2 integration with QueryGuidedTokenPruner.

Supports both Hugging Face ``vikhyatk/moondream2`` revisions:
  - Classic interface (e.g. 2024-08-26): ``vision_encoder`` -> ``input_embeds``
    -> ``text_model``.
  - Modular KV-prefill interface (2025+): ``model._vis_enc`` -> ``model._prefill``
    -> ``query``.
"""

from __future__ import annotations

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
    ) -> None:
        super().__init__(model=model, pruner=pruner, processor=tokenizer)
        self.tokenizer = tokenizer
        self.backend = self._detect_backend()
        self._pending_query_embeds: Optional[torch.Tensor] = None

    def _detect_backend(self) -> str:
        if hasattr(self.model, "vision_encoder") and hasattr(
            self.model, "input_embeds"
        ):
            return "classic"
        inner = getattr(self.model, "model", self.model)
        if hasattr(inner, "_vis_enc") and hasattr(inner, "_prefill"):
            return "modular"
        raise AttributeError(
            "Unsupported Moondream2 interface: expected either "
            "(vision_encoder, input_embeds) or (model._vis_enc, model._prefill)."
        )

    def _encode_query_embeddings(self, prompt: str, device: torch.device) -> torch.Tensor:
        if self.tokenizer is None:
            raise ValueError(
                "tokenizer must be provided to compute query embeddings in Moondream2"
            )
        encoded = self.tokenizer(prompt, return_tensors="pt")
        input_ids = encoded["input_ids"].to(device)

        if self.backend == "classic":
            embed_fn = self.model.text_model.get_input_embeddings()
            return embed_fn(input_ids)

        inner = getattr(self.model, "model", self.model)
        if hasattr(inner, "_embed"):
            return inner._embed(input_ids)
        if hasattr(inner, "text") and hasattr(inner.text, "wte"):
            return inner.text.wte(input_ids)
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
        _sync_if_cuda(x_v.device)
        t0 = time.perf_counter()
        result = self.pruner(
            visual_tokens=x_v,
            text_tokens=x_t,
            spatial_shape=spatial_shape,
            pruning_ratio=pruning_ratio,
        )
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
        spatial_shape: Optional[Tuple[int, int]] = None,
        pruning_ratio: Optional[float] = None,
        **generate_kwargs: Any,
    ) -> Any:
        """Encode image, prune visual tokens using the prompt query, and decode."""
        if self.backend == "classic":
            image_embeds = (
                self.model.encode_image(image)
                if hasattr(self.model, "encode_image")
                else self.model.vision_encoder(image)
            )
            query_embeds = self._encode_query_embeddings(prompt, image_embeds.device)
            pruned_image_embeds = self.prune_visual_embeddings(
                image_embeds=image_embeds,
                query_embeds=query_embeds,
                spatial_shape=spatial_shape,
                pruning_ratio=pruning_ratio,
            )
            inputs_embeds = self.model.input_embeds(
                prompt, pruned_image_embeds, self.tokenizer
            )
            attention_mask = torch.ones(
                inputs_embeds.shape[:2],
                dtype=torch.long,
                device=inputs_embeds.device,
            )
            return self.model.text_model.generate(
                inputs_embeds=inputs_embeds,
                attention_mask=attention_mask,
                **generate_kwargs,
            )

        # Modular 2025+ backend: hook _vis_enc so encode_image prefills only k tokens.
        inner = getattr(self.model, "model", self.model)
        first_param = next(inner.parameters())
        self._pending_query_embeds = self._encode_query_embeddings(
            prompt, first_param.device
        )
        was_hooked = self.is_hooked
        if not was_hooked:
            self.attach_hooks()
        try:
            encoded = self.model.encode_image(image)
            return self.model.query(encoded, prompt, **generate_kwargs)
        finally:
            self._pending_query_embeds = None
            if not was_hooked:
                self.detach_hooks()

    def attach_hooks(self) -> None:
        """Attach forward hook on Moondream2's visual encoder projection output."""
        if self.is_hooked:
            return

        target_module = (
            self.model.vision_encoder
            if self.backend == "classic"
            else getattr(self.model, "model", self.model)._vis_enc
        )

        def _vis_post_hook(_module: Any, _args: Any, output: torch.Tensor) -> torch.Tensor:
            if self._pending_query_embeds is None:
                return output
            return self.prune_visual_embeddings(
                image_embeds=output,
                query_embeds=self._pending_query_embeds,
            )

        self._hook_handles.append(target_module.register_forward_hook(_vis_post_hook))
