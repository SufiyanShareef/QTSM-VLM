"""Latency, memory, and accuracy benchmarking utilities for QTSM-VLM."""

from .baselines import PrunerMethod, RandomTokenPruner, VisualOnlyTokenPruner, build_pruner
from .datasets import (
    VQASample,
    compute_gqa_accuracy,
    compute_pope_metrics,
    compute_vqa_accuracy,
    load_benchmark_samples,
    normalize_vqa_answer,
)
from .profiler import LatencyMemoryStats, measure_ttft_and_vram
from .runner import (
    BenchmarkRecord,
    Moondream2Backend,
    SmolVLMBackend,
    export_results,
    format_latex_table,
    format_markdown_table,
    run_benchmark_suite,
)

__all__ = [
    "BenchmarkRecord",
    "LatencyMemoryStats",
    "Moondream2Backend",
    "PrunerMethod",
    "RandomTokenPruner",
    "SmolVLMBackend",
    "VQASample",
    "VisualOnlyTokenPruner",
    "build_pruner",
    "compute_gqa_accuracy",
    "compute_pope_metrics",
    "compute_vqa_accuracy",
    "export_results",
    "format_latex_table",
    "format_markdown_table",
    "load_benchmark_samples",
    "measure_ttft_and_vram",
    "normalize_vqa_answer",
    "run_benchmark_suite",
]
