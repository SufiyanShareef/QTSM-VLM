"""Ablation baseline token pruners and pruner factory for QTSM-VLM.

Implements query-blind and random pruning baselines sharing the exact
``PruningResult`` interface of ``QueryGuidedTokenPruner`` so every ablation
runs through the identical VLM wrapper and profiling pipeline:
  - ``RandomTokenPruner``: uniform random selection of k visual tokens.
  - ``VisualOnlyTokenPruner``: query-blind visual-only saliency using L2
    feature norm (||x_v||_2), optionally with 2D spatial smoothing.
"""

from __future__ import annotations

import math
from typing import Literal, Optional, Tuple

import torch
import torch.nn as nn

from src.pruner import QueryGuidedTokenPruner
from src.pruner.qtsm_pruner import PruningResult


class RandomTokenPruner(nn.Module):
    """Query-blind uniform random visual token pruning baseline."""

    def __init__(
        self,
        pruning_ratio: float = 0.5,
        preserve_order: bool = True,
        seed: Optional[int] = 42,
    ) -> None:
        super().__init__()
        if not (0.0 <= pruning_ratio < 1.0):
            raise ValueError(
                f"pruning_ratio must be in [0, 1), got {pruning_ratio}"
            )
        self.pruning_ratio = float(pruning_ratio)
        self.preserve_order = bool(preserve_order)
        self.seed = seed
        self.training_free = True
        self._generator: Optional[torch.Generator] = None

    def compute_keep_count(
        self, num_visual_tokens: int, pruning_ratio: Optional[float] = None
    ) -> int:
        if num_visual_tokens <= 0:
            raise ValueError(
                f"num_visual_tokens must be positive, got {num_visual_tokens}"
            )
        rho = self.pruning_ratio if pruning_ratio is None else float(pruning_ratio)
        if not (0.0 <= rho < 1.0):
            raise ValueError(f"pruning_ratio must be in [0, 1), got {rho}")
        kept = math.floor(round((1.0 - rho) * num_visual_tokens, 9))
        return max(1, min(num_visual_tokens, kept))

    def forward(
        self,
        visual_tokens: torch.Tensor,
        text_tokens: torch.Tensor,
        text_mask: Optional[torch.Tensor] = None,
        spatial_shape: Optional[Tuple[int, int]] = None,
        tile_shape: Optional[Tuple[int, int]] = None,
        pruning_ratio: Optional[float] = None,
        return_concat: bool = False,
        precomputed_saliency: Optional[torch.Tensor] = None,
    ) -> PruningResult:
        del text_mask, spatial_shape, tile_shape, precomputed_saliency
        bsz, num_vis, hidden_dim = visual_tokens.shape
        k = self.compute_keep_count(num_vis, pruning_ratio=pruning_ratio)

        if self.seed is not None and (
            self._generator is None
            or self._generator.device != visual_tokens.device
        ):
            self._generator = torch.Generator(device=visual_tokens.device)
            self._generator.manual_seed(self.seed)

        saliency = torch.rand(
            (bsz, num_vis),
            device=visual_tokens.device,
            dtype=torch.float32,
            generator=self._generator,
        )

        if k == num_vis:
            kept_indices = (
                torch.arange(num_vis, device=visual_tokens.device, dtype=torch.long)
                .unsqueeze(0)
                .expand(bsz, -1)
            )
            pruned_visual = visual_tokens
        else:
            _, kept_indices = torch.topk(
                saliency, k=k, dim=1, largest=True, sorted=False
            )
            if self.preserve_order:
                kept_indices, _ = torch.sort(kept_indices, dim=1)
            gather_idx = kept_indices.unsqueeze(-1).expand(-1, -1, hidden_dim)
            pruned_visual = torch.gather(visual_tokens, dim=1, index=gather_idx)

        concatenated = (
            torch.cat([pruned_visual, text_tokens], dim=1) if return_concat else None
        )
        return PruningResult(
            pruned_visual_tokens=pruned_visual,
            kept_indices=kept_indices,
            saliency_scores=saliency,
            concatenated_tokens=concatenated,
        )


class VisualOnlyTokenPruner(QueryGuidedTokenPruner):
    """Query-blind visual-only pruning baseline using visual token L2 norm."""

    def compute_saliency(
        self,
        visual_tokens: torch.Tensor,
        text_tokens: torch.Tensor,
        text_mask: Optional[torch.Tensor] = None,
        spatial_shape: Optional[Tuple[int, int]] = None,
        tile_shape: Optional[Tuple[int, int]] = None,
    ) -> torch.Tensor:
        del text_tokens, text_mask
        if visual_tokens.ndim != 3:
            raise ValueError(
                f"visual_tokens must be 3D (B, N_v, d), got {visual_tokens.shape}"
            )
        saliency = torch.linalg.vector_norm(visual_tokens.float(), ord=2, dim=-1)
        if self.use_spatial_smoothing and self.spatial_alpha < 1.0:
            saliency = self._apply_spatial_smoothing(
                saliency, spatial_shape=spatial_shape, tile_shape=tile_shape
            )
        return saliency


PrunerMethod = Literal["qtsm", "qtsm_calibrated", "random", "visual_only"]


def build_pruner(
    method: PrunerMethod = "qtsm",
    pruning_ratio: float = 0.5,
    hidden_dim: Optional[int] = None,
    training_free: bool = True,
    scoring_mode: Literal["attention", "cosine", "norm_guided"] = "norm_guided",
    use_spatial_smoothing: bool = True,
    spatial_alpha: float = 0.85,
    preserve_order: bool = True,
    seed: Optional[int] = 42,
    norm_weight: float = 0.5,
) -> nn.Module:
    """Instantiate a pruner for QTSM-VLM or its ablation baselines."""
    if method == "qtsm":
        return QueryGuidedTokenPruner(
            hidden_dim=hidden_dim,
            pruning_ratio=pruning_ratio,
            training_free=training_free,
            scoring_mode=scoring_mode,
            use_spatial_smoothing=use_spatial_smoothing,
            spatial_alpha=spatial_alpha,
            preserve_order=preserve_order,
            norm_weight=norm_weight,
        )
    if method == "random":
        return RandomTokenPruner(
            pruning_ratio=pruning_ratio,
            preserve_order=preserve_order,
            seed=seed,
        )
    if method == "visual_only":
        return VisualOnlyTokenPruner(
            hidden_dim=hidden_dim,
            pruning_ratio=pruning_ratio,
            training_free=True,
            use_spatial_smoothing=use_spatial_smoothing,
            spatial_alpha=spatial_alpha,
            preserve_order=preserve_order,
        )
    raise ValueError(
        f"Unknown pruning method {method!r}; expected 'qtsm', 'random', or 'visual_only'"
    )
