"""Unit tests and zero-gradient latency check for QueryGuidedTokenPruner."""

from __future__ import annotations

import math
import sys
import time
import unittest
from pathlib import Path

import torch

# Ensure workspace root is importable when running script directly.
PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.pruner import QueryGuidedTokenPruner


class TestQueryGuidedTokenPruner(unittest.TestCase):
    """Tests shapes, pruning ratios, math invariants, and speed."""

    def setUp(self) -> None:
        torch.manual_seed(42)

    def test_shapes_and_pruning_ratios(self) -> None:
        bsz, num_vis, num_txt, dim = 2, 576, 24, 512
        x_v = torch.randn(bsz, num_vis, dim)
        x_t = torch.randn(bsz, num_txt, dim)

        for rho in (0.0, 0.50, 0.70, 0.85):
            expected_k = max(1, math.floor(round((1.0 - rho) * num_vis, 9)))
            for training_free in (True, False):
                for scoring_mode in ("attention", "cosine"):
                    pruner = QueryGuidedTokenPruner(
                        hidden_dim=dim,
                        pruning_ratio=rho,
                        proj_dim=128 if not training_free else None,
                        training_free=training_free,
                        scoring_mode=scoring_mode,
                        use_spatial_smoothing=True,
                        spatial_alpha=0.85,
                    )
                    with torch.inference_mode():
                        out = pruner(x_v, x_t, return_concat=True)

                    self.assertEqual(
                        out.pruned_visual_tokens.shape, (bsz, expected_k, dim)
                    )
                    self.assertEqual(out.kept_indices.shape, (bsz, expected_k))
                    self.assertEqual(out.kept_indices.dtype, torch.long)
                    self.assertEqual(out.saliency_scores.shape, (bsz, num_vis))
                    self.assertIsNotNone(out.concatenated_tokens)
                    self.assertEqual(
                        out.concatenated_tokens.shape, (bsz, expected_k + num_txt, dim)
                    )

                    # Verify indices are unique, in-bounds, and sorted when preserve_order=True.
                    for b in range(bsz):
                        row = out.kept_indices[b]
                        self.assertEqual(row.unique().numel(), expected_k)
                        self.assertTrue(torch.all((row >= 0) & (row < num_vis)))
                        self.assertTrue(torch.all(row[1:] > row[:-1]))

    def test_training_free_has_zero_parameters(self) -> None:
        pruner = QueryGuidedTokenPruner(pruning_ratio=0.5, training_free=True)
        self.assertEqual(sum(p.numel() for p in pruner.parameters()), 0)

        trainable_pruner = QueryGuidedTokenPruner(
            hidden_dim=512, proj_dim=128, pruning_ratio=0.5, training_free=False
        )
        self.assertEqual(
            sum(p.numel() for p in trainable_pruner.parameters()), 2 * 512 * 128
        )

    def test_attention_saliency_mass_and_text_mask(self) -> None:
        bsz, num_vis, num_txt, dim = 2, 64, 10, 128
        x_v = torch.randn(bsz, num_vis, dim)
        x_t = torch.randn(bsz, num_txt, dim)
        text_mask = torch.tensor(
            [[1, 1, 1, 1, 1, 0, 0, 0, 0, 0], [1, 1, 1, 0, 0, 0, 0, 0, 0, 0]],
            dtype=torch.bool,
        )

        pruner = QueryGuidedTokenPruner(
            pruning_ratio=0.5,
            training_free=True,
            scoring_mode="attention",
            use_spatial_smoothing=False,
        )
        with torch.inference_mode():
            out_unmasked = pruner(x_v, x_t)
            out_masked = pruner(x_v, x_t, text_mask=text_mask)

        self.assertTrue(
            torch.allclose(
                out_unmasked.saliency_scores.sum(dim=-1),
                torch.full((bsz,), float(num_txt)),
                atol=1e-4,
            )
        )
        self.assertTrue(
            torch.allclose(
                out_masked.saliency_scores.sum(dim=-1),
                torch.tensor([5.0, 3.0]),
                atol=1e-4,
            )
        )

    def test_query_guided_retention_of_matching_token(self) -> None:
        bsz, num_vis, num_txt, dim = 1, 100, 4, 64
        x_v = torch.zeros(bsz, num_vis, dim)
        x_t = torch.zeros(bsz, num_txt, dim)

        # Make visual patch #37 strongly aligned with query vector.
        target_idx = 37
        x_v[0, target_idx, 0] = 10.0
        x_t[0, :, 0] = 10.0

        pruner = QueryGuidedTokenPruner(
            pruning_ratio=0.90,
            training_free=True,
            scoring_mode="attention",
            use_spatial_smoothing=True,
            spatial_alpha=0.85,
        )
        with torch.inference_mode():
            out = pruner(x_v, x_t)

        self.assertIn(target_idx, out.kept_indices[0].tolist())
        # Verify gathered value matches original embedding.
        sel_pos = (out.kept_indices[0] == target_idx).nonzero(as_tuple=True)[0].item()
        self.assertTrue(torch.allclose(out.pruned_visual_tokens[0, sel_pos], x_v[0, target_idx]))

    def test_spatial_smoothing_exact_neighbor_counts(self) -> None:
        pruner = QueryGuidedTokenPruner(
            pruning_ratio=0.5,
            use_spatial_smoothing=True,
            spatial_alpha=0.5,
        )
        # 3x3 grid where only the center pixel (index 4) has saliency 1.0, others 0.0.
        raw = torch.zeros(1, 9)
        raw[0, 4] = 1.0
        smoothed = pruner._apply_spatial_smoothing(raw, spatial_shape=(3, 3))

        # Center (4): 8 neighbors all 0 -> 0.5*1 + 0.5*0 = 0.5
        self.assertAlmostEqual(smoothed[0, 4].item(), 0.5, places=6)
        # Corner (0): 3 neighbors (1, 3, 4), only index 4 is 1 -> 0.5*0 + 0.5*(1/3) = 1/6
        self.assertAlmostEqual(smoothed[0, 0].item(), 1.0 / 6.0, places=6)
        # Edge (1): 5 neighbors (0, 2, 3, 4, 5), only index 4 is 1 -> 0.5*0 + 0.5*(1/5) = 0.1
        self.assertAlmostEqual(smoothed[0, 1].item(), 0.1, places=6)

    def test_non_square_spatial_shape_and_invalid_inputs(self) -> None:
        pruner = QueryGuidedTokenPruner(pruning_ratio=0.5, use_spatial_smoothing=True)
        x_v = torch.randn(1, 24, 32)
        x_t = torch.randn(1, 6, 32)

        with torch.inference_mode():
            # Explicit 4x6 grid works.
            out_grid = pruner(x_v, x_t, spatial_shape=(4, 6))
            self.assertEqual(out_grid.pruned_visual_tokens.shape, (1, 12, 32))

            # Omitting spatial_shape on non-square N_v falls back safely.
            out_fallback = pruner(x_v, x_t)
            self.assertEqual(out_fallback.pruned_visual_tokens.shape, (1, 12, 32))

        with self.assertRaises(ValueError):
            pruner(x_v, x_t, spatial_shape=(5, 5))

        with self.assertRaises(ValueError):
            QueryGuidedTokenPruner(pruning_ratio=1.0)

        with self.assertRaises(ValueError):
            QueryGuidedTokenPruner(training_free=False, hidden_dim=None)

    def test_zero_gradient_execution_speed(self) -> None:
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        bsz, num_vis, num_txt, dim = 1, 576, 32, 960  # SmolVLM-500M scale
        x_v = torch.randn(bsz, num_vis, dim, device=device)
        x_t = torch.randn(bsz, num_txt, dim, device=device)

        pruner = QueryGuidedTokenPruner(
            hidden_dim=dim,
            pruning_ratio=0.70,
            training_free=True,
            scoring_mode="attention",
            use_spatial_smoothing=True,
            spatial_alpha=0.85,
        ).to(device)
        pruner.eval()

        warmup_iters = 10
        bench_iters = 50

        with torch.inference_mode():
            for _ in range(warmup_iters):
                _ = pruner(x_v, x_t, return_concat=True)
            if device.type == "cuda":
                torch.cuda.synchronize()

            latencies_ms = []
            for _ in range(bench_iters):
                t0 = time.perf_counter()
                out = pruner(x_v, x_t, return_concat=True)
                if device.type == "cuda":
                    torch.cuda.synchronize()
                latencies_ms.append((time.perf_counter() - t0) * 1000.0)

        mean_ms = sum(latencies_ms) / len(latencies_ms)
        sorted_ms = sorted(latencies_ms)
        p50_ms = sorted_ms[len(sorted_ms) // 2]
        p95_ms = sorted_ms[int(0.95 * len(sorted_ms))]

        print(
            f"\n[QTSM-VLM Pruner Benchmark | device={device.type} | "
            f"N_v={num_vis} -> k={out.pruned_visual_tokens.shape[1]}, N_t={num_txt}, d={dim}] "
            f"mean={mean_ms:.3f} ms, p50={p50_ms:.3f} ms, p95={p95_ms:.3f} ms"
        )
        self.assertFalse(out.pruned_visual_tokens.requires_grad)
        self.assertGreater(mean_ms, 0.0)

    def test_multi_tile_smoothing_and_4d_qk_saliency(self) -> None:
        # Multi-tile 13 * (8x8) = 832 tokens (matching SmolVLM-500M)
        pruner = QueryGuidedTokenPruner(
            pruning_ratio=0.50,
            use_spatial_smoothing=True,
            spatial_alpha=0.5,
            tile_shape=(8, 8),
        )
        raw = torch.zeros(1, 832)
        raw[0, 63] = 1.0  # Bottom-right corner of tile 0
        smoothed = pruner._apply_spatial_smoothing(raw)
        # Tile boundary must not bleed into index 64 (top-left of tile 1)
        self.assertEqual(smoothed[0, 64].item(), 0.0)
        # Neighbor index 62 inside tile 0 receives smoothed weight
        self.assertGreater(smoothed[0, 62].item(), 0.0)

        # 4D multi-head Q/K saliency
        x_v = torch.randn(1, 832, 64)
        x_t = torch.randn(1, 10, 64)
        k_4d = torch.randn(1, 4, 832, 16)
        q_4d = torch.randn(1, 4, 10, 16)
        saliency = pruner.compute_saliency_from_qk(k_4d, q_4d, tile_shape=(8, 8))
        self.assertEqual(saliency.shape, (1, 832))
        out = pruner(x_v, x_t, precomputed_saliency=saliency)
        self.assertEqual(out.pruned_visual_tokens.shape, (1, 416, 64))

    def test_norm_guided_scoring_preserves_foreground_and_query_match(self) -> None:
        # 16 visual tokens:
        #   - tokens 0..13: low-norm background (norm ~0.01)
        #   - token 14: high-norm foreground orthogonal to query
        #   - token 15: high-norm foreground aligned with query
        x_v = torch.full((1, 16, 32), 0.001)
        x_v[0, 14, 1] = 10.0
        x_v[0, 15, 0] = 10.0
        x_t = torch.zeros(1, 3, 32)
        x_t[0, 1, 0] = 5.0  # Query keyword on dim 0

        pruner = QueryGuidedTokenPruner(
            pruning_ratio=0.90,  # Keeps 1 token out of 16
            training_free=True,
            scoring_mode="norm_guided",
            norm_weight=0.50,
            use_spatial_smoothing=False,
        )
        out = pruner(x_v, x_t)
        self.assertEqual(out.kept_indices[0].tolist(), [15])


if __name__ == "__main__":
    unittest.main(verbosity=2)
