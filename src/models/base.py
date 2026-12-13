"""Base wrapper utilities and telemetry structures for QTSM-VLM."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Optional

import torch

from src.pruner.qtsm_pruner import QueryGuidedTokenPruner


@dataclass
class PruningTelemetry:
    """Telemetry recorded from the most recent pre-prefill pruning step.

    Attributes:
        num_visual_tokens_before: Total visual tokens N_v before pruning.
        num_visual_tokens_after: Retained visual tokens k after pruning.
        num_text_tokens: Number of query/text tokens N_t used for scoring.
        seq_len_before: Full decoder prefill sequence length before pruning.
        seq_len_after: Full decoder prefill sequence length after pruning.
        pruner_latency_ms: Execution time of QueryGuidedTokenPruner in ms.
        kept_indices: Retained visual token indices tensor of shape (B, k).
        saliency_scores: Saliency scores tensor of shape (B, N_v).
    """

    num_visual_tokens_before: int
    num_visual_tokens_after: int
    num_text_tokens: int
    seq_len_before: int
    seq_len_after: int
    pruner_latency_ms: float
    kept_indices: torch.Tensor
    saliency_scores: torch.Tensor

    @property
    def actual_pruning_ratio(self) -> float:
        """Actual fraction of visual tokens removed."""
        if self.num_visual_tokens_before <= 0:
            return 0.0
        return 1.0 - (self.num_visual_tokens_after / self.num_visual_tokens_before)


class BaseQTSMWrapper:
    """Shared base class for edge-VLM QTSM-VLM integrations."""

    def __init__(
        self,
        model: Any,
        pruner: QueryGuidedTokenPruner,
        processor: Optional[Any] = None,
    ) -> None:
        self.model = model
        self.pruner = pruner
        self.processor = processor
        self.last_telemetry: Optional[PruningTelemetry] = None
        self._hook_handles: list[Any] = []

    @property
    def is_hooked(self) -> bool:
        """Return True if forward hooks are currently attached."""
        return len(self._hook_handles) > 0

    def _sync_pruner_to(self, tensor: torch.Tensor) -> None:
        """Align trainable pruner weights (if any) to target tensor device/dtype."""
        first_param = next(self.pruner.parameters(), None)
        if first_param is not None and (
            first_param.device != tensor.device or first_param.dtype != tensor.dtype
        ):
            self.pruner.to(device=tensor.device, dtype=tensor.dtype)

    def detach_hooks(self) -> None:
        """Remove all registered PyTorch forward/pre-forward hooks."""
        for handle in self._hook_handles:
            handle.remove()
        self._hook_handles.clear()

    def __del__(self) -> None:
        try:
            self.detach_hooks()
        except Exception:
            pass
