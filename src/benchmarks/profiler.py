"""TTFT, end-to-end latency, and peak VRAM profiling utilities for QTSM-VLM."""

from __future__ import annotations

import gc
import time
from dataclasses import asdict, dataclass
from typing import Any, Callable, Dict, Optional

import torch


@dataclass
class LatencyMemoryStats:
    """Aggregated latency and GPU memory statistics for one configuration."""

    ttft_mean_ms: float
    ttft_p50_ms: float
    ttft_p95_ms: float
    pruner_mean_ms: float
    peak_vram_mb: float
    static_vram_mb: float
    dynamic_vram_mb: float
    tokens_before: int
    tokens_after: int
    exceeds_4gb_budget: bool
    decoder_prefill_ms: float = 0.0
    e2e_mean_ms: float = 0.0

    @property
    def token_reduction_pct(self) -> float:
        if self.tokens_before <= 0:
            return 0.0
        return 100.0 * (1.0 - self.tokens_after / self.tokens_before)

    def to_dict(self) -> Dict[str, Any]:
        data = asdict(self)
        data["token_reduction_pct"] = round(self.token_reduction_pct, 2)
        return data


def _sync_cuda(device: torch.device) -> None:
    if device.type == "cuda" and torch.cuda.is_available():
        torch.cuda.synchronize(device)


def _clear_cuda_stats(device: torch.device) -> float:
    """Run GC, empty CUDA cache, reset peak memory stats, and return current MB."""
    gc.collect()
    if device.type == "cuda" and torch.cuda.is_available():
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats(device)
        return torch.cuda.memory_allocated(device) / (1024.0 ** 2)
    return 0.0


def _percentile(sorted_vals: list[float], pct: float) -> float:
    if not sorted_vals:
        return 0.0
    idx = min(len(sorted_vals) - 1, int(pct * len(sorted_vals)))
    return sorted_vals[idx]


@torch.no_grad()
def measure_ttft_and_vram(
    generate_fn: Callable[[], Any],
    device: torch.device,
    get_telemetry_fn: Optional[Callable[[], Any]] = None,
    warmup_runs: int = 3,
    measure_runs: int = 10,
    vram_budget_mb: float = 4096.0,
    decoder_prefill_fn: Optional[Callable[[], Any]] = None,
    e2e_fn: Optional[Callable[[], Any]] = None,
    e2e_runs: int = 5,
) -> LatencyMemoryStats:
    """Measure steady-state TTFT (ms) and peak VRAM (MB) after CUDA warmup.

    Args:
        generate_fn: Zero-argument callable running a single forward/generate
            step (typically ``max_new_tokens=1`` for TTFT).
        device: Execution device (``cuda`` or ``cpu``).
        get_telemetry_fn: Optional callable returning ``PruningTelemetry`` after
            each call.
        warmup_runs: Number of unmeasured warmup invocations before timing.
        measure_runs: Number of timed invocations.
        vram_budget_mb: Target edge GPU memory ceiling (default 4096 MB / 4 GB).
    """
    if measure_runs <= 0:
        raise ValueError(f"measure_runs must be positive, got {measure_runs}")

    for _ in range(max(0, warmup_runs)):
        _ = generate_fn()
    _sync_cuda(device)

    static_vram_mb = _clear_cuda_stats(device)

    ttft_samples: list[float] = []
    pruner_samples: list[float] = []
    tokens_before = 0
    tokens_after = 0

    for _ in range(measure_runs):
        _sync_cuda(device)
        t0 = time.perf_counter()
        _ = generate_fn()
        _sync_cuda(device)
        ttft_samples.append((time.perf_counter() - t0) * 1000.0)

        if get_telemetry_fn is not None:
            tel = get_telemetry_fn()
            if tel is not None:
                pruner_samples.append(float(tel.pruner_latency_ms))
                tokens_before = int(tel.num_visual_tokens_before)
                tokens_after = int(tel.num_visual_tokens_after)

    if device.type == "cuda" and torch.cuda.is_available():
        peak_vram_mb = torch.cuda.max_memory_allocated(device) / (1024.0 ** 2)
    else:
        peak_vram_mb = 0.0

    sorted_ttft = sorted(ttft_samples)
    ttft_mean = sum(ttft_samples) / len(ttft_samples)
    pruner_mean = (
        sum(pruner_samples) / len(pruner_samples) if pruner_samples else 0.0
    )

    decoder_prefill_ms = 0.0
    if decoder_prefill_fn is not None:
        for _ in range(max(1, min(warmup_runs, 2))):
            _ = decoder_prefill_fn()
        _sync_cuda(device)
        dec_samples: list[float] = []
        for _ in range(measure_runs):
            _sync_cuda(device)
            t0 = time.perf_counter()
            _ = decoder_prefill_fn()
            _sync_cuda(device)
            dec_samples.append((time.perf_counter() - t0) * 1000.0)
        decoder_prefill_ms = sum(dec_samples) / len(dec_samples)

    e2e_mean_ms = 0.0
    if e2e_fn is not None and e2e_runs > 0:
        _ = e2e_fn()
        _sync_cuda(device)
        e2e_samples: list[float] = []
        for _ in range(e2e_runs):
            _sync_cuda(device)
            t0 = time.perf_counter()
            _ = e2e_fn()
            _sync_cuda(device)
            e2e_samples.append((time.perf_counter() - t0) * 1000.0)
        e2e_mean_ms = sum(e2e_samples) / len(e2e_samples)

    return LatencyMemoryStats(
        ttft_mean_ms=round(ttft_mean, 3),
        ttft_p50_ms=round(_percentile(sorted_ttft, 0.50), 3),
        ttft_p95_ms=round(_percentile(sorted_ttft, 0.95), 3),
        pruner_mean_ms=round(pruner_mean, 3),
        peak_vram_mb=round(peak_vram_mb, 2),
        static_vram_mb=round(static_vram_mb, 2),
        dynamic_vram_mb=round(max(0.0, peak_vram_mb - static_vram_mb), 2),
        tokens_before=tokens_before,
        tokens_after=tokens_after,
        exceeds_4gb_budget=peak_vram_mb > vram_budget_mb,
        decoder_prefill_ms=round(decoder_prefill_ms, 3),
        e2e_mean_ms=round(e2e_mean_ms, 3),
    )
