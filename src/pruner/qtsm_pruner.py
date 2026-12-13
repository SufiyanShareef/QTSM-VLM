"""Core Query-Guided Visual Token Pruning module (QTSM-VLM).

Implements pre-prefill cross-modal saliency scoring between projected visual
tokens (X_v) and textual query embeddings (X_t), optional 8-connected 2D
spatial context regularization, and top-k gather-based sequence pruning.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Literal, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F


@dataclass
class PruningResult:
    """Container for QTSM-VLM token pruning outputs.

    Attributes:
        pruned_visual_tokens: Retained visual embeddings of shape (B, k, d).
        kept_indices: Retained visual token indices of shape (B, k).
        saliency_scores: Final visual saliency scores of shape (B, N_v).
        concatenated_tokens: Optional [X_v_selected || X_t] tensor of shape
            (B, k + N_t, d) when ``return_concat=True``.
    """

    pruned_visual_tokens: torch.Tensor
    kept_indices: torch.Tensor
    saliency_scores: torch.Tensor
    concatenated_tokens: Optional[torch.Tensor] = None


class QueryGuidedTokenPruner(nn.Module):
    """Lightweight query-guided visual token pruner for edge VLMs.

    Supports both:
      1. Training-free identity projection mode (W_Q = I, W_K = I).
      2. Lightweight trainable linear projection mode (W_Q, W_K in R^{d x d_k}).

    Cross-modal saliency (attention mode):
        S = Softmax((X_v W_Q)(X_t W_K)^T / sqrt(d_k), dim=visual) @ 1_{N_t}

    Optional 8-connected 2D spatial context regularization:
        S_hat_j = alpha * S_j + (1 - alpha) * mean_{m in N(j)}(S_m)
    """

    def __init__(
        self,
        hidden_dim: Optional[int] = None,
        pruning_ratio: float = 0.5,
        proj_dim: Optional[int] = None,
        training_free: bool = True,
        scoring_mode: Literal["attention", "cosine", "norm_guided"] = "attention",
        use_spatial_smoothing: bool = True,
        spatial_alpha: float = 0.85,
        preserve_order: bool = True,
        tile_shape: Optional[Tuple[int, int]] = None,
        norm_weight: float = 0.75,
    ) -> None:
        """Initialize QueryGuidedTokenPruner.

        Args:
            hidden_dim: Embedding dimension ``d`` of visual and text tokens.
                Required when ``training_free=False``.
            pruning_ratio: Fraction ``rho`` in [0, 1) of visual tokens to prune.
                Kept tokens ``k = floor((1 - rho) * N_v)``.
            proj_dim: Projection dimension ``d_k`` when ``training_free=False``.
                Defaults to ``hidden_dim`` if omitted.
            training_free: If True, uses identity projections with zero
                trainable parameters.
            scoring_mode: ``"attention"`` for scaled dot-product softmax summed
                over text tokens, ``"cosine"`` for pooled query cosine
                similarity, or ``"norm_guided"`` for norm-preserving visual
                energy fused with max-pooled question-token cosine alignment.
            use_spatial_smoothing: If True, applies 8-connected 2D spatial
                context smoothing over saliency scores.
            spatial_alpha: Weight ``alpha`` in [0, 1] balancing raw saliency
                against 8-connected neighbor mean.
            preserve_order: If True, sorts top-k indices ascending to preserve
                original raster/positional ordering of kept visual tokens.
            tile_shape: Optional per-tile (H_t, W_t) grid for multi-tile VLMs.
            norm_weight: Weight ``gamma`` in [0, 1] balancing normalized visual
                token L2-norm against cross-modal query alignment when
                ``scoring_mode="norm_guided"``.
        """
        super().__init__()

        if not (0.0 <= pruning_ratio < 1.0):
            raise ValueError(
                f"pruning_ratio must be in [0, 1), got {pruning_ratio}"
            )
        if not (0.0 <= spatial_alpha <= 1.0):
            raise ValueError(
                f"spatial_alpha must be in [0, 1], got {spatial_alpha}"
            )
        if not (0.0 <= norm_weight <= 1.0):
            raise ValueError(
                f"norm_weight must be in [0, 1], got {norm_weight}"
            )
        if scoring_mode not in ("attention", "cosine", "norm_guided"):
            raise ValueError(
                "scoring_mode must be 'attention', 'cosine', or 'norm_guided', "
                f"got {scoring_mode!r}"
            )
        if not training_free and hidden_dim is None:
            raise ValueError(
                "hidden_dim must be provided when training_free=False"
            )

        self.hidden_dim = hidden_dim
        self.pruning_ratio = float(pruning_ratio)
        self.training_free = bool(training_free)
        self.scoring_mode = scoring_mode
        self.use_spatial_smoothing = bool(use_spatial_smoothing)
        self.spatial_alpha = float(spatial_alpha)
        self.preserve_order = bool(preserve_order)
        self.tile_shape = tile_shape
        self.norm_weight = float(norm_weight)

        if self.training_free:
            self.proj_dim = hidden_dim
            self.w_q = nn.Identity()
            self.w_k = nn.Identity()
        else:
            assert hidden_dim is not None
            self.proj_dim = proj_dim if proj_dim is not None else hidden_dim
            self.w_q = nn.Linear(hidden_dim, self.proj_dim, bias=False)
            self.w_k = nn.Linear(hidden_dim, self.proj_dim, bias=False)

        # 8-connected 2D neighborhood kernel (center weight = 0, 8 neighbors = 1).
        spatial_kernel = torch.tensor(
            [[1.0, 1.0, 1.0], [1.0, 0.0, 1.0], [1.0, 1.0, 1.0]],
            dtype=torch.float32,
        ).view(1, 1, 3, 3)
        self.register_buffer("spatial_kernel", spatial_kernel, persistent=False)

    def compute_keep_count(
        self, num_visual_tokens: int, pruning_ratio: Optional[float] = None
    ) -> int:
        """Compute target kept token count k = max(1, floor((1 - rho) * N_v))."""
        if num_visual_tokens <= 0:
            raise ValueError(
                f"num_visual_tokens must be positive, got {num_visual_tokens}"
            )
        rho = self.pruning_ratio if pruning_ratio is None else float(pruning_ratio)
        if not (0.0 <= rho < 1.0):
            raise ValueError(f"pruning_ratio must be in [0, 1), got {rho}")
        # Round to 9 decimals before floor to avoid IEEE-754 drift (e.g. 44.99999999999999).
        kept = math.floor(round((1.0 - rho) * num_visual_tokens, 9))
        return max(1, min(num_visual_tokens, kept))

    def compute_saliency(
        self,
        visual_tokens: torch.Tensor,
        text_tokens: torch.Tensor,
        text_mask: Optional[torch.Tensor] = None,
        spatial_shape: Optional[Tuple[int, int]] = None,
        tile_shape: Optional[Tuple[int, int]] = None,
    ) -> torch.Tensor:
        """Compute (and optionally spatially smooth) visual saliency scores.

        Args:
            visual_tokens: Visual embeddings X_v of shape (B, N_v, d).
            text_tokens: Text query embeddings X_t of shape (B, N_t, d).
            text_mask: Optional boolean/binary mask of shape (B, N_t) where 1/True
                indicates valid query tokens and 0/False indicates padding.
            spatial_shape: Optional (H, W) grid dimensions with H * W == N_v.

        Returns:
            Saliency tensor S_hat of shape (B, N_v).
        """
        if visual_tokens.ndim != 3 or text_tokens.ndim != 3:
            raise ValueError(
                "visual_tokens and text_tokens must be 3D tensors (B, N, d), "
                f"got {visual_tokens.shape} and {text_tokens.shape}"
            )
        if visual_tokens.shape[0] != text_tokens.shape[0]:
            raise ValueError(
                f"Batch size mismatch: {visual_tokens.shape[0]} vs {text_tokens.shape[0]}"
            )
        if visual_tokens.shape[2] != text_tokens.shape[2]:
            raise ValueError(
                f"Hidden dim mismatch: {visual_tokens.shape[2]} vs {text_tokens.shape[2]}"
            )

        q_vis = self.w_q(visual_tokens)  # (B, N_v, d_k)
        k_txt = self.w_k(text_tokens)    # (B, N_t, d_k)
        d_k = q_vis.shape[-1]

        if self.scoring_mode == "attention":
            # Pairwise cross-modal logits: (B, N_v, N_t)
            logits = torch.bmm(q_vis, k_txt.transpose(1, 2)) / math.sqrt(d_k)
            # Softmax across visual tokens (dim=1) per query token, then sum over N_t.
            attn_weights = F.softmax(logits, dim=1)
            if text_mask is not None:
                mask = text_mask.to(dtype=attn_weights.dtype, device=attn_weights.device)
                attn_weights = attn_weights * mask.unsqueeze(1)
            saliency = attn_weights.sum(dim=2)  # (B, N_v)
        elif self.scoring_mode == "cosine":
            # Pooled query cosine similarity variant.
            if text_mask is not None:
                mask = text_mask.to(dtype=k_txt.dtype, device=k_txt.device).unsqueeze(-1)
                denom = mask.sum(dim=1, keepdim=True).clamp(min=1.0)
                pooled_txt = (k_txt * mask).sum(dim=1, keepdim=True) / denom
            else:
                pooled_txt = k_txt.mean(dim=1, keepdim=True)  # (B, 1, d_k)

            vis_norm = F.normalize(q_vis, p=2, dim=-1)
            txt_norm = F.normalize(pooled_txt, p=2, dim=-1)
            saliency = torch.bmm(vis_norm, txt_norm.transpose(1, 2)).squeeze(-1)  # (B, N_v)
        else:
            # Norm-guided query saliency: preserves visual foreground L2-norm
            # while breaking ties via max-over-question-tokens cosine relevance.
            vis_norm = F.normalize(q_vis.float(), p=2, dim=-1)
            txt_norm = F.normalize(k_txt.float(), p=2, dim=-1)
            sim_matrix = torch.bmm(vis_norm, txt_norm.transpose(1, 2))  # (B, N_v, N_t)
            if text_mask is not None:
                valid = text_mask.to(dtype=torch.bool, device=sim_matrix.device)
                sim_matrix = sim_matrix.masked_fill(~valid.unsqueeze(1), -1e4)
                has_valid = valid.any(dim=1, keepdim=True)
                query_score = sim_matrix.max(dim=-1).values
                query_score = torch.where(has_valid, query_score, torch.zeros_like(query_score))
            else:
                query_score = sim_matrix.max(dim=-1).values  # (B, N_v)

            vis_energy = torch.linalg.vector_norm(visual_tokens.float(), ord=2, dim=-1)
            q_min = query_score.amin(dim=-1, keepdim=True)
            q_span = (query_score.amax(dim=-1, keepdim=True) - q_min).clamp(min=1e-6)
            query_scaled = (query_score - q_min) / q_span

            e_min = vis_energy.amin(dim=-1, keepdim=True)
            e_span = (vis_energy.amax(dim=-1, keepdim=True) - e_min).clamp(min=1e-6)
            energy_scaled = (vis_energy - e_min) / e_span

            saliency = (
                (1.0 - self.norm_weight) * query_scaled
                + self.norm_weight * energy_scaled
            ).to(dtype=visual_tokens.dtype)

        if self.use_spatial_smoothing and self.spatial_alpha < 1.0:
            saliency = self._apply_spatial_smoothing(
                saliency, spatial_shape=spatial_shape, tile_shape=tile_shape
            )

        return saliency

    def compute_saliency_from_qk(
        self,
        visual_keys: torch.Tensor,
        text_queries: torch.Tensor,
        text_mask: Optional[torch.Tensor] = None,
        spatial_shape: Optional[Tuple[int, int]] = None,
        tile_shape: Optional[Tuple[int, int]] = None,
    ) -> torch.Tensor:
        """Compute cross-modal saliency from pre-projected Q/K tensors.

        Supports 3D (B, N, d_k) or 4D multi-head (B, H, N, d_h) inputs, e.g.
        extracted from an LLM's frozen Layer-0 ``k_proj`` and ``q_proj``.
        """
        if visual_keys.ndim == 3 and text_queries.ndim == 3:
            d_k = visual_keys.shape[-1]
            logits = torch.bmm(visual_keys, text_queries.transpose(1, 2)) / math.sqrt(d_k)
            attn = F.softmax(logits.float(), dim=1).to(dtype=visual_keys.dtype)
            if text_mask is not None:
                mask = text_mask.to(dtype=attn.dtype, device=attn.device)
                attn = attn * mask.unsqueeze(1)
            saliency = attn.sum(dim=2)
        elif visual_keys.ndim == 4 and text_queries.ndim == 4:
            d_h = visual_keys.shape[-1]
            # (B, H, N_v, d_h) @ (B, H, d_h, N_t) -> (B, H, N_v, N_t)
            logits = torch.matmul(visual_keys, text_queries.transpose(-1, -2)) / math.sqrt(d_h)
            attn = F.softmax(logits.float(), dim=-2).to(dtype=visual_keys.dtype)
            if text_mask is not None:
                mask = text_mask.to(dtype=attn.dtype, device=attn.device).view(
                    attn.shape[0], 1, 1, attn.shape[-1]
                )
                attn = attn * mask
            # Sum relevance across query tokens, average across attention heads.
            saliency = attn.sum(dim=-1).mean(dim=1)
        else:
            raise ValueError(
                "visual_keys and text_queries must both be 3D (B, N, d) or 4D (B, H, N, d_h), "
                f"got {visual_keys.shape} and {text_queries.shape}"
            )

        if self.use_spatial_smoothing and self.spatial_alpha < 1.0:
            saliency = self._apply_spatial_smoothing(
                saliency, spatial_shape=spatial_shape, tile_shape=tile_shape
            )
        return saliency

    def _apply_spatial_smoothing(
        self,
        saliency: torch.Tensor,
        spatial_shape: Optional[Tuple[int, int]] = None,
        tile_shape: Optional[Tuple[int, int]] = None,
    ) -> torch.Tensor:
        """Apply 8-connected 2D spatial context regularization (single grid or multi-tile)."""
        bsz, num_vis = saliency.shape
        if num_vis <= 1:
            return saliency

        eff_tile = tile_shape if tile_shape is not None else self.tile_shape
        num_tiles = 1

        if spatial_shape is not None:
            height, width = spatial_shape
            if height * width != num_vis:
                raise ValueError(
                    f"spatial_shape {spatial_shape} does not match N_v={num_vis}"
                )
        elif eff_tile is not None and eff_tile[0] * eff_tile[1] > 1:
            t_h, t_w = eff_tile
            if num_vis % (t_h * t_w) == 0:
                num_tiles = num_vis // (t_h * t_w)
                height, width = t_h, t_w
            else:
                side = math.isqrt(num_vis)
                if side * side != num_vis:
                    return saliency
                height, width = side, side
        else:
            side = math.isqrt(num_vis)
            if side * side != num_vis:
                # Non-square sequence without explicit grid metadata: skip smoothing safely.
                return saliency
            height, width = side, side

        kernel = self.spatial_kernel.to(dtype=saliency.dtype, device=saliency.device)
        s_grid = saliency.view(bsz * num_tiles, 1, height, width)

        neighbor_sum = F.conv2d(s_grid, kernel, padding=1)
        ones_grid = torch.ones(
            (1, 1, height, width), dtype=saliency.dtype, device=saliency.device
        )
        neighbor_count = F.conv2d(ones_grid, kernel, padding=1).clamp(min=1.0)
        neighbor_mean = (neighbor_sum / neighbor_count).view(bsz, num_vis)

        return self.spatial_alpha * saliency + (1.0 - self.spatial_alpha) * neighbor_mean

    @staticmethod
    def reconstruct_sequence(
        pruned_visual_tokens: torch.Tensor,
        text_tokens: torch.Tensor,
    ) -> torch.Tensor:
        """Concatenate retained visual tokens with text tokens: Z = [X_v_sel || X_t]."""
        return torch.cat([pruned_visual_tokens, text_tokens], dim=1)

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
        """Prune visual tokens guided by textual query saliency.

        Args:
            visual_tokens: Projected visual tokens X_v of shape (B, N_v, d).
            text_tokens: Text query embeddings X_t of shape (B, N_t, d).
            text_mask: Optional valid-token mask for text_tokens of shape (B, N_t).
            spatial_shape: Optional (H, W) 2D grid dimensions for visual_tokens.
            tile_shape: Optional per-tile (H_t, W_t) grid for multi-tile VLMs.
            pruning_ratio: Optional runtime override for pruning ratio rho.
            return_concat: If True, populates ``concatenated_tokens`` with
                [X_v_selected || X_t] of shape (B, k + N_t, d).
            precomputed_saliency: Optional saliency tensor (B, N_v), e.g. from
                ``compute_saliency_from_qk``.

        Returns:
            PruningResult containing pruned tokens, kept indices, saliency scores,
            and optionally the reconstructed multimodal sequence.
        """
        bsz, num_vis, hidden_dim = visual_tokens.shape
        k = self.compute_keep_count(num_vis, pruning_ratio=pruning_ratio)

        if precomputed_saliency is not None:
            saliency = precomputed_saliency
        else:
            saliency = self.compute_saliency(
                visual_tokens=visual_tokens,
                text_tokens=text_tokens,
                text_mask=text_mask,
                spatial_shape=spatial_shape,
                tile_shape=tile_shape,
            )

        if k == num_vis:
            kept_indices = (
                torch.arange(num_vis, device=visual_tokens.device, dtype=torch.long)
                .unsqueeze(0)
                .expand(bsz, -1)
            )
            pruned_visual = visual_tokens
        else:
            _, kept_indices = torch.topk(saliency, k=k, dim=1, largest=True, sorted=False)
            if self.preserve_order:
                kept_indices, _ = torch.sort(kept_indices, dim=1)
            gather_idx = kept_indices.unsqueeze(-1).expand(-1, -1, hidden_dim)
            pruned_visual = torch.gather(visual_tokens, dim=1, index=gather_idx)

        concatenated = (
            self.reconstruct_sequence(pruned_visual, text_tokens)
            if return_concat
            else None
        )

        return PruningResult(
            pruned_visual_tokens=pruned_visual,
            kept_indices=kept_indices,
            saliency_scores=saliency,
            concatenated_tokens=concatenated,
        )
