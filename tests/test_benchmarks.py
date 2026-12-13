"""Unit tests for QTSM-VLM Step 3 benchmarking, ablations, and metrics."""

from __future__ import annotations

import json
import sys
import tempfile
import unittest
from pathlib import Path
from typing import Any, Dict

import torch

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.benchmarks import (
    RandomTokenPruner,
    VQASample,
    VisualOnlyTokenPruner,
    build_pruner,
    compute_gqa_accuracy,
    compute_pope_metrics,
    compute_vqa_accuracy,
    format_latex_table,
    format_markdown_table,
    measure_ttft_and_vram,
    normalize_vqa_answer,
    run_benchmark_suite,
)
from src.models import PruningTelemetry


class _MockWrapper:
    def __init__(self, pruner: Any) -> None:
        self.pruner = pruner
        self.last_telemetry: PruningTelemetry | None = None


class _MockVLMBackend:
    """In-memory mock backend exercising the full benchmark runner pipeline."""

    def __init__(self) -> None:
        self.model_id = "mock/smolvlm-500m"
        self.device = torch.device("cpu")

    def prepare_inputs(self, sample: VQASample) -> Dict[str, Any]:
        return {
            "sample": sample,
            "visual_tokens": torch.randn(1, 64, 32),
            "text_tokens": torch.randn(1, 8, 32),
        }

    def generate_baseline(
        self,
        prepared: Dict[str, Any],
        max_new_tokens: int,
        min_new_tokens: int | None = None,
    ) -> str:
        del max_new_tokens, min_new_tokens
        return prepared["sample"].answers[0]

    def make_wrapper(self, pruner: Any) -> _MockWrapper:
        return _MockWrapper(pruner)

    def generate_with_wrapper(
        self,
        wrapper: _MockWrapper,
        prepared: Dict[str, Any],
        max_new_tokens: int,
        min_new_tokens: int | None = None,
    ) -> str:
        del max_new_tokens, min_new_tokens
        res = wrapper.pruner(prepared["visual_tokens"], prepared["text_tokens"])
        wrapper.last_telemetry = PruningTelemetry(
            num_visual_tokens_before=64,
            num_visual_tokens_after=res.pruned_visual_tokens.shape[1],
            num_text_tokens=8,
            seq_len_before=72,
            seq_len_after=res.pruned_visual_tokens.shape[1] + 8,
            pruner_latency_ms=0.25,
            kept_indices=res.kept_indices,
            saliency_scores=res.saliency_scores,
        )
        return prepared["sample"].answers[0]


class TestBenchmarks(unittest.TestCase):
    def setUp(self) -> None:
        torch.manual_seed(123)

    def test_ablation_pruners_and_factory(self) -> None:
        x_v = torch.randn(2, 100, 64)
        x_t = torch.randn(2, 12, 64)

        # Make token 17 have largest L2 norm for VisualOnlyTokenPruner
        x_v[:, 17, :] = 10.0

        for method in ("qtsm", "random", "visual_only"):
            pruner = build_pruner(method=method, pruning_ratio=0.70)
            out = pruner(x_v, x_t, return_concat=True)
            self.assertEqual(out.pruned_visual_tokens.shape, (2, 30, 64))
            self.assertEqual(out.kept_indices.shape, (2, 30))
            self.assertEqual(out.concatenated_tokens.shape, (2, 42, 64))

        vis_pruner = VisualOnlyTokenPruner(
            pruning_ratio=0.90, use_spatial_smoothing=False
        )
        vis_out = vis_pruner(x_v, x_t)
        self.assertIn(17, vis_out.kept_indices[0].tolist())

        rand1 = RandomTokenPruner(pruning_ratio=0.5, seed=99)
        rand2 = RandomTokenPruner(pruning_ratio=0.5, seed=99)
        self.assertTrue(
            torch.equal(rand1(x_v, x_t).kept_indices, rand2(x_v, x_t).kept_indices)
        )

    def test_vqa_gqa_pope_metrics(self) -> None:
        self.assertEqual(normalize_vqa_answer("The Red Apple!"), "red apple")
        self.assertEqual(
            compute_vqa_accuracy("stop sign", ["stop sign", "stop sign", "stop sign", "sign"]),
            1.0,
        )
        self.assertAlmostEqual(
            compute_vqa_accuracy("cat", ["cat", "cat", "dog", "bird"]),
            2.0 / 3.0,
            places=4,
        )
        self.assertEqual(compute_gqa_accuracy("Yes, it is a bus.", ["bus"]), 1.0)
        self.assertEqual(compute_gqa_accuracy("train", ["bus"]), 0.0)

        pope = compute_pope_metrics(
            predictions=["Yes, there is a dog.", "No, none.", "Yes.", "No."],
            ground_truths=["yes", "no", "no", "no"],
        )
        self.assertEqual(pope["accuracy"], 75.0)
        self.assertEqual(pope["precision"], 50.0)
        self.assertEqual(pope["recall"], 100.0)
        self.assertAlmostEqual(pope["f1"], 66.67, places=2)
        self.assertEqual(pope["yes_ratio"], 50.0)

    def test_profiler_and_end_to_end_runner_exports(self) -> None:
        backend = _MockVLMBackend()
        datasets_map = {
            "textvqa": [
                VQASample("1", "textvqa", None, "q1", ["open"]),
                VQASample("2", "textvqa", None, "q2", ["exit"]),
            ],
            "pope": [
                VQASample("3", "pope", None, "q3", ["yes"]),
                VQASample("4", "pope", None, "q4", ["no"]),
            ],
        }

        with tempfile.TemporaryDirectory() as tmp_dir:
            records = run_benchmark_suite(
                backend=backend,
                datasets_map=datasets_map,
                pruning_ratios=(0.0, 0.50, 0.70),
                methods=("qtsm", "random", "visual_only"),
                warmup_runs=1,
                measure_runs=3,
                output_dir=tmp_dir,
            )

            # Per dataset: 1 baseline + 2 ratios * 3 methods = 7 -> 14 total
            self.assertEqual(len(records), 14)
            md = format_markdown_table(records)
            tex = format_latex_table(records)
            self.assertIn("| Dataset | Method |", md)
            self.assertIn("| textvqa | qtsm | 0.70 | 64->19 |", md)
            self.assertIn("\\begin{tabular}", tex)

            out_path = Path(tmp_dir)
            self.assertTrue((out_path / "benchmark_results.json").exists())
            self.assertTrue((out_path / "benchmark_results.csv").exists())
            self.assertTrue((out_path / "tables.md").exists())
            loaded = json.loads((out_path / "benchmark_results.json").read_text())
            self.assertEqual(len(loaded), 14)

        stats = measure_ttft_and_vram(
            generate_fn=lambda: torch.randn(8, 8).sum(),
            device=torch.device("cpu"),
            warmup_runs=1,
            measure_runs=3,
            decoder_prefill_fn=lambda: torch.randn(4, 4).sum(),
            e2e_fn=lambda: torch.randn(16, 16).sum(),
            e2e_runs=2,
        )
        self.assertGreater(stats.ttft_mean_ms, 0.0)
        self.assertGreater(stats.decoder_prefill_ms, 0.0)
        self.assertGreater(stats.e2e_mean_ms, 0.0)

    def test_calibration_and_calibrated_benchmark_integration(self) -> None:
        from src.pruner import (
            CalibrationExample,
            calibrate_qtsm_pruner,
            load_calibrated_pruner,
            save_calibrated_pruner,
        )

        # Synthetic teacher distribution peaking strongly at visual patch 9
        examples = []
        for _ in range(4):
            x_v = torch.randn(1, 64, 32)
            x_t = torch.randn(1, 4, 32)
            x_v[0, 9, :4] = 3.0
            x_t[0, :, :4] = 3.0
            teacher = torch.full((1, 64), 1e-4)
            teacher[0, 9] = 1.0
            teacher = teacher / teacher.sum()
            examples.append(CalibrationExample(x_v, x_t, teacher))

        cal_pruner = calibrate_qtsm_pruner(
            examples=examples,
            hidden_dim=32,
            proj_dim=16,
            pruning_ratio=0.70,
            tile_shape=(8, 8),
            epochs=15,
            lr=1e-2,
            device=torch.device("cpu"),
        )
        self.assertFalse(cal_pruner.training_free)
        self.assertGreater(sum(p.numel() for p in cal_pruner.parameters()), 0)

        with tempfile.TemporaryDirectory() as tmp_dir:
            ckpt = Path(tmp_dir) / "cal.pt"
            save_calibrated_pruner(cal_pruner, ckpt)
            loaded_pruner = load_calibrated_pruner(ckpt, device=torch.device("cpu"))

            backend = _MockVLMBackend()
            backend.device = torch.device("cpu")
            datasets_map = {
                "textvqa": [VQASample("1", "textvqa", None, "q1", ["open"])],
            }
            records = run_benchmark_suite(
                backend=backend,
                datasets_map=datasets_map,
                pruning_ratios=(0.0, 0.70),
                methods=("qtsm", "qtsm_calibrated"),
                calibrated_pruner=loaded_pruner,
                warmup_runs=1,
                measure_runs=2,
            )
            # 1 baseline + 2 methods at 0.70 = 3
            self.assertEqual(len(records), 3)
            self.assertEqual(records[2].method, "qtsm_calibrated")


if __name__ == "__main__":
    unittest.main(verbosity=2)
