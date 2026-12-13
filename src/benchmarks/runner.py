"""End-to-end edge benchmarking and ablation runner for QTSM-VLM."""

from __future__ import annotations

import argparse
import csv
import json
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Protocol, Sequence

import torch

from src.models import QTSMMoondream2Wrapper, QTSMSmolVLMWrapper
from src.models.smolvlm_wrapper import _unpack_image_features
from src.pruner.calibrate import clone_pruner_with_ratio
from .baselines import PrunerMethod, build_pruner
from .datasets import (
    VQASample,
    compute_gqa_accuracy,
    compute_pope_metrics,
    compute_vqa_accuracy,
    load_benchmark_samples,
)
from .profiler import LatencyMemoryStats, measure_ttft_and_vram


@dataclass
class BenchmarkRecord:
    """Single row in the QTSM-VLM benchmark and ablation table."""

    model_id: str
    dataset: str
    method: str
    pruning_ratio: float
    num_samples: int
    accuracy: float
    retention_pct: float
    ttft_mean_ms: float
    ttft_p50_ms: float
    ttft_p95_ms: float
    ttft_speedup: float
    pruner_mean_ms: float
    peak_vram_mb: float
    dynamic_vram_mb: float
    tokens_before: int
    tokens_after: int
    token_reduction_pct: float
    extra_metrics: Dict[str, float]
    decoder_prefill_ms: float = 0.0
    decoder_speedup: float = 1.0
    e2e_mean_ms: float = 0.0
    e2e_speedup: float = 1.0


class VLMBackend(Protocol):
    """Protocol implemented by model backends for benchmarking."""

    model_id: str
    device: torch.device

    def prepare_inputs(self, sample: VQASample) -> Dict[str, Any]:
        ...

    def generate_baseline(
        self, prepared: Dict[str, Any], max_new_tokens: int
    ) -> str:
        ...

    def make_wrapper(self, pruner: Any) -> Any:
        ...

    def generate_with_wrapper(
        self, wrapper: Any, prepared: Dict[str, Any], max_new_tokens: int
    ) -> str:
        ...


class SmolVLMBackend:
    """Hugging Face SmolVLM backend (SmolVLM-256M / 500M-Instruct)."""

    def __init__(
        self,
        model_id: str,
        model: Any,
        processor: Any,
        device: torch.device,
    ) -> None:
        self.model_id = model_id
        self.model = model
        self.processor = processor
        self.device = device

    @classmethod
    def from_pretrained(
        cls,
        model_id: str = "HuggingFaceTB/SmolVLM-500M-Instruct",
        device: Optional[torch.device] = None,
        dtype: Optional[torch.dtype] = None,
        hf_token: Any = False,
    ) -> "SmolVLMBackend":
        from transformers import AutoModelForImageTextToText, AutoProcessor

        dev = device or torch.device("cuda" if torch.cuda.is_available() else "cpu")
        dt = dtype or (torch.float16 if dev.type == "cuda" else torch.float32)

        processor = AutoProcessor.from_pretrained(model_id, token=hf_token)
        model = (
            AutoModelForImageTextToText.from_pretrained(
                model_id, dtype=dt, token=hf_token
            )
            .to(dev)
            .eval()
        )
        return cls(model_id=model_id, model=model, processor=processor, device=dev)

    def prepare_inputs(self, sample: VQASample) -> Dict[str, Any]:
        """Tokenize & preprocess on CPU to avoid staging all samples in VRAM."""
        messages = [
            {
                "role": "user",
                "content": [
                    {"type": "image"},
                    {"type": "text", "text": sample.question},
                ],
            }
        ]
        prompt = self.processor.apply_chat_template(
            messages, add_generation_prompt=True
        )
        inputs = self.processor(
            text=prompt, images=[sample.image], return_tensors="pt"
        )
        prepared: Dict[str, Any] = dict(inputs)
        prepared["_query_text"] = sample.raw_question or sample.question
        return prepared

    def to_device(self, prepared: Dict[str, Any]) -> Dict[str, Any]:
        """Move tensor inputs of a single sample onto ``self.device``."""
        model_dtype = getattr(self.model, "dtype", None)
        moved: Dict[str, Any] = {}
        for k, v in prepared.items():
            if k.startswith("_"):
                continue
            if isinstance(v, torch.Tensor):
                if v.is_floating_point() and model_dtype is not None:
                    moved[k] = v.to(device=self.device, dtype=model_dtype)
                else:
                    moved[k] = v.to(device=self.device)
            else:
                moved[k] = v
        return moved

    @torch.inference_mode()
    def make_decoder_prefill_fn(
        self, prepared: Dict[str, Any], wrapper: Optional[QTSMSmolVLMWrapper] = None
    ) -> Optional[Callable[[], Any]]:
        """Build a zero-arg callable isolating LLM decoder prefill latency."""
        core = getattr(self.model, "model", None)
        if core is None or not hasattr(core, "text_model"):
            return None
        batch = self.to_device(prepared)
        if wrapper is not None:
            pruned = wrapper.prepare_pruned_inputs(
                **batch, query_text=prepared.get("_query_text")
            )
            emb = pruned["inputs_embeds"]
            msk = pruned["attention_mask"]
        else:
            txt_emb = core.text_model.get_input_embeddings()(batch["input_ids"])
            img_out = core.get_image_features(
                pixel_values=batch["pixel_values"],
                pixel_attention_mask=batch.get("pixel_attention_mask"),
            )
            img_feats = _unpack_image_features(img_out)
            emb = core.inputs_merger(
                input_ids=batch["input_ids"],
                inputs_embeds=txt_emb,
                image_hidden_states=img_feats,
            )
            msk = batch["attention_mask"]
        return lambda: core.text_model(
            inputs_embeds=emb, attention_mask=msk, use_cache=False
        )

    @torch.inference_mode()
    def generate_baseline(
        self,
        prepared: Dict[str, Any],
        max_new_tokens: int,
        min_new_tokens: Optional[int] = None,
    ) -> str:
        batch = self.to_device(prepared)
        gen_kwargs: Dict[str, Any] = {"max_new_tokens": max_new_tokens}
        if min_new_tokens is not None:
            gen_kwargs["min_new_tokens"] = min_new_tokens
        out_ids = self.model.generate(**batch, **gen_kwargs)
        prompt_len = batch["input_ids"].shape[1]
        return self.processor.batch_decode(
            out_ids[:, prompt_len:], skip_special_tokens=True
        )[0].strip()

    def make_wrapper(self, pruner: Any) -> QTSMSmolVLMWrapper:
        return QTSMSmolVLMWrapper(
            model=self.model, pruner=pruner, processor=self.processor
        )

    @torch.inference_mode()
    def generate_with_wrapper(
        self,
        wrapper: QTSMSmolVLMWrapper,
        prepared: Dict[str, Any],
        max_new_tokens: int,
        min_new_tokens: Optional[int] = None,
    ) -> str:
        batch = self.to_device(prepared)
        gen_kwargs: Dict[str, Any] = {"max_new_tokens": max_new_tokens}
        if min_new_tokens is not None:
            gen_kwargs["min_new_tokens"] = min_new_tokens
        out_ids = wrapper.generate(
            **batch,
            query_text=prepared.get("_query_text"),
            **gen_kwargs,
        )
        return self.processor.batch_decode(out_ids, skip_special_tokens=True)[0].strip()


class Moondream2Backend:
    """Hugging Face Moondream2 backend (vikhyatk/moondream2)."""

    def __init__(
        self,
        model_id: str,
        model: Any,
        tokenizer: Any,
        device: torch.device,
    ) -> None:
        self.model_id = model_id
        self.model = model
        self.tokenizer = tokenizer
        self.device = device

    @classmethod
    def from_pretrained(
        cls,
        model_id: str = "vikhyatk/moondream2",
        revision: Optional[str] = None,
        device: Optional[torch.device] = None,
        dtype: Optional[torch.dtype] = None,
        hf_token: Any = False,
    ) -> "Moondream2Backend":
        from transformers import AutoModelForCausalLM, AutoTokenizer

        dev = device or torch.device("cuda" if torch.cuda.is_available() else "cpu")
        dt = dtype or (torch.float16 if dev.type == "cuda" else torch.float32)

        kwargs: Dict[str, Any] = {
            "trust_remote_code": True,
            "dtype": dt,
            "token": hf_token,
        }
        if revision is not None:
            kwargs["revision"] = revision

        tokenizer = AutoTokenizer.from_pretrained(
            model_id, trust_remote_code=True, token=hf_token
        )
        model = AutoModelForCausalLM.from_pretrained(model_id, **kwargs).to(dev).eval()
        return cls(model_id=model_id, model=model, tokenizer=tokenizer, device=dev)

    def prepare_inputs(self, sample: VQASample) -> Dict[str, Any]:
        return {
            "image": sample.image,
            "prompt": sample.question,
            "_query_text": sample.raw_question or sample.question,
        }

    @torch.inference_mode()
    def generate_baseline(
        self,
        prepared: Dict[str, Any],
        max_new_tokens: int,
        min_new_tokens: Optional[int] = None,
    ) -> str:
        del min_new_tokens
        if hasattr(self.model, "answer_question"):
            enc = self.model.encode_image(prepared["image"])
            return str(
                self.model.answer_question(
                    enc, prepared["prompt"], self.tokenizer
                )
            ).strip()
        enc = self.model.encode_image(prepared["image"])
        res = self.model.query(
            enc,
            question=prepared["prompt"],
            settings={"max_tokens": max_new_tokens},
        )
        return str(res.get("answer", res) if isinstance(res, dict) else res).strip()

    def make_wrapper(self, pruner: Any) -> QTSMMoondream2Wrapper:
        return QTSMMoondream2Wrapper(
            model=self.model, pruner=pruner, tokenizer=self.tokenizer
        )

    @torch.inference_mode()
    def generate_with_wrapper(
        self,
        wrapper: QTSMMoondream2Wrapper,
        prepared: Dict[str, Any],
        max_new_tokens: int,
        min_new_tokens: Optional[int] = None,
    ) -> str:
        del min_new_tokens
        out = wrapper.generate(
            image=prepared["image"],
            prompt=prepared["prompt"],
            query_text=prepared.get("_query_text"),
            max_new_tokens=max_new_tokens,
        )
        if isinstance(out, dict):
            return str(out.get("answer", out)).strip()
        if isinstance(out, torch.Tensor):
            return self.tokenizer.batch_decode(out, skip_special_tokens=True)[0].strip()
        return str(out).strip()


def evaluate_predictions(
    dataset_name: str,
    predictions: Sequence[str],
    samples: Sequence[VQASample],
) -> tuple[float, Dict[str, float]]:
    """Compute primary accuracy (0-100%) and dataset-specific extra metrics."""
    ds = dataset_name.strip().lower()
    if ds == "pope":
        gts = [s.answers[0] if s.answers else "" for s in samples]
        metrics = compute_pope_metrics(predictions, gts)
        return metrics["accuracy"], metrics

    if ds == "textvqa":
        scores = [
            compute_vqa_accuracy(pred, s.answers)
            for pred, s in zip(predictions, samples)
        ]
        acc = round(100.0 * sum(scores) / max(1, len(scores)), 2)
        return acc, {"vqa_accuracy": acc}

    # GQA or generic VQA
    scores = [
        compute_gqa_accuracy(pred, s.answers)
        for pred, s in zip(predictions, samples)
    ]
    acc = round(100.0 * sum(scores) / max(1, len(scores)), 2)
    return acc, {"gqa_accuracy": acc}


def run_benchmark_suite(
    backend: VLMBackend,
    datasets_map: Dict[str, List[VQASample]],
    pruning_ratios: Sequence[float] = (0.0, 0.50, 0.70, 0.85),
    methods: Sequence[PrunerMethod] = ("qtsm", "random", "visual_only"),
    scoring_mode: str = "norm_guided",
    norm_weight: float = 0.75,
    use_spatial_smoothing: bool = True,
    spatial_alpha: float = 0.85,
    warmup_runs: int = 3,
    measure_runs: int = 10,
    max_new_tokens_eval: int = 16,
    e2e_new_tokens: int = 32,
    e2e_runs: int = 5,
    calibrated_pruner: Optional[Any] = None,
    output_dir: Optional[str | Path] = None,
    verbose: bool = True,
) -> List[BenchmarkRecord]:
    """Run baseline + QTSM + ablation benchmarks across ratios and datasets."""
    records: List[BenchmarkRecord] = []

    for dataset_name, samples in datasets_map.items():
        if not samples:
            continue

        prepared_samples = [backend.prepare_inputs(s) for s in samples]
        to_dev = getattr(backend, "to_device", lambda x: x)
        first_on_device = to_dev(prepared_samples[0])
        if "_query_text" in prepared_samples[0]:
            first_on_device["_query_text"] = prepared_samples[0]["_query_text"]
        make_dec_fn = getattr(backend, "make_decoder_prefill_fn", None)

        # 1. Always evaluate unpruned baseline (rho = 0.0) once per dataset.
        t_cfg = time.perf_counter()
        base_dec_fn = make_dec_fn(first_on_device) if make_dec_fn else None
        base_stats: LatencyMemoryStats = measure_ttft_and_vram(
            generate_fn=lambda: backend.generate_baseline(
                first_on_device, max_new_tokens=1
            ),
            device=backend.device,
            warmup_runs=warmup_runs,
            measure_runs=measure_runs,
            decoder_prefill_fn=base_dec_fn,
            e2e_fn=lambda: backend.generate_baseline(  # type: ignore[call-arg]
                first_on_device,
                max_new_tokens=e2e_new_tokens,
                min_new_tokens=e2e_new_tokens,
            ),
            e2e_runs=e2e_runs,
        )
        del base_dec_fn
        base_preds = [
            backend.generate_baseline(prep, max_new_tokens=max_new_tokens_eval)
            for prep in prepared_samples
        ]
        base_acc, base_extra = evaluate_predictions(dataset_name, base_preds, samples)

        records.append(
            BenchmarkRecord(
                model_id=backend.model_id,
                dataset=dataset_name,
                method="baseline",
                pruning_ratio=0.0,
                num_samples=len(samples),
                accuracy=base_acc,
                retention_pct=100.0 if base_acc > 0 else 0.0,
                ttft_mean_ms=base_stats.ttft_mean_ms,
                ttft_p50_ms=base_stats.ttft_p50_ms,
                ttft_p95_ms=base_stats.ttft_p95_ms,
                ttft_speedup=1.0,
                pruner_mean_ms=0.0,
                peak_vram_mb=base_stats.peak_vram_mb,
                dynamic_vram_mb=base_stats.dynamic_vram_mb,
                tokens_before=base_stats.tokens_before,
                tokens_after=base_stats.tokens_after,
                token_reduction_pct=0.0,
                extra_metrics=base_extra,
                decoder_prefill_ms=base_stats.decoder_prefill_ms,
                decoder_speedup=1.0,
                e2e_mean_ms=base_stats.e2e_mean_ms,
                e2e_speedup=1.0,
            )
        )
        if output_dir is not None:
            export_results(records, output_dir)
        if verbose:
            print(
                f"[{dataset_name}] baseline rho=0.00 | acc={base_acc:.2f}% | "
                f"ttft={base_stats.ttft_mean_ms:.1f}ms | vram={base_stats.peak_vram_mb:.1f}MB "
                f"({time.perf_counter() - t_cfg:.1f}s)",
                flush=True,
            )

        # 2. Evaluate each non-zero pruning ratio and method.
        for rho in pruning_ratios:
            if rho <= 0.0:
                continue
            for method in methods:
                t_cfg = time.perf_counter()
                if method == "qtsm_calibrated":
                    if calibrated_pruner is None:
                        raise ValueError(
                            "calibrated_pruner must be provided when method='qtsm_calibrated'"
                        )
                    pruner = clone_pruner_with_ratio(calibrated_pruner, rho)
                else:
                    pruner = build_pruner(
                        method=method,
                        pruning_ratio=rho,
                        training_free=True,
                        scoring_mode=scoring_mode,  # type: ignore[arg-type]
                        use_spatial_smoothing=use_spatial_smoothing,
                        spatial_alpha=spatial_alpha,
                        norm_weight=norm_weight,
                    )
                wrapper = backend.make_wrapper(pruner)
                if hasattr(wrapper, "sync_for_timing"):
                    wrapper.sync_for_timing = True

                w_dec_fn = make_dec_fn(first_on_device, wrapper) if make_dec_fn else None
                stats = measure_ttft_and_vram(
                    generate_fn=lambda w=wrapper: backend.generate_with_wrapper(
                        w, first_on_device, max_new_tokens=1
                    ),
                    device=backend.device,
                    get_telemetry_fn=lambda w=wrapper: w.last_telemetry,
                    warmup_runs=warmup_runs,
                    measure_runs=measure_runs,
                    decoder_prefill_fn=w_dec_fn,
                    e2e_fn=lambda w=wrapper: backend.generate_with_wrapper(  # type: ignore[call-arg]
                        w,
                        first_on_device,
                        max_new_tokens=e2e_new_tokens,
                        min_new_tokens=e2e_new_tokens,
                    ),
                    e2e_runs=e2e_runs,
                )
                del w_dec_fn

                if hasattr(wrapper, "sync_for_timing"):
                    wrapper.sync_for_timing = False

                preds = [
                    backend.generate_with_wrapper(
                        wrapper, prep, max_new_tokens=max_new_tokens_eval
                    )
                    for prep in prepared_samples
                ]
                acc, extra = evaluate_predictions(dataset_name, preds, samples)
                retention = (
                    round(100.0 * acc / base_acc, 2) if base_acc > 0 else 0.0
                )
                speedup = (
                    round(base_stats.ttft_mean_ms / stats.ttft_mean_ms, 2)
                    if stats.ttft_mean_ms > 0
                    else 1.0
                )
                dec_speedup = (
                    round(base_stats.decoder_prefill_ms / stats.decoder_prefill_ms, 2)
                    if stats.decoder_prefill_ms > 0 and base_stats.decoder_prefill_ms > 0
                    else 1.0
                )
                e2e_speedup = (
                    round(base_stats.e2e_mean_ms / stats.e2e_mean_ms, 2)
                    if stats.e2e_mean_ms > 0 and base_stats.e2e_mean_ms > 0
                    else 1.0
                )

                records.append(
                    BenchmarkRecord(
                        model_id=backend.model_id,
                        dataset=dataset_name,
                        method=method,
                        pruning_ratio=float(rho),
                        num_samples=len(samples),
                        accuracy=acc,
                        retention_pct=retention,
                        ttft_mean_ms=stats.ttft_mean_ms,
                        ttft_p50_ms=stats.ttft_p50_ms,
                        ttft_p95_ms=stats.ttft_p95_ms,
                        ttft_speedup=speedup,
                        pruner_mean_ms=stats.pruner_mean_ms,
                        peak_vram_mb=stats.peak_vram_mb,
                        dynamic_vram_mb=stats.dynamic_vram_mb,
                        tokens_before=stats.tokens_before,
                        tokens_after=stats.tokens_after,
                        token_reduction_pct=round(stats.token_reduction_pct, 2),
                        extra_metrics=extra,
                        decoder_prefill_ms=stats.decoder_prefill_ms,
                        decoder_speedup=dec_speedup,
                        e2e_mean_ms=stats.e2e_mean_ms,
                        e2e_speedup=e2e_speedup,
                    )
                )
                if output_dir is not None:
                    export_results(records, output_dir)
                if verbose:
                    print(
                        f"[{dataset_name}] {method} rho={rho:.2f} ({stats.tokens_before}->{stats.tokens_after}) | "
                        f"acc={acc:.2f}% ({retention:.1f}%) | ttft={stats.ttft_mean_ms:.1f}ms | "
                        f"vram={stats.peak_vram_mb:.1f}MB ({time.perf_counter() - t_cfg:.1f}s)",
                        flush=True,
                    )

        del first_on_device

    if output_dir is not None:
        export_results(records, output_dir)

    return records


def format_markdown_table(records: Sequence[BenchmarkRecord]) -> str:
    """Format benchmark records as a Markdown table."""
    lines = [
        "| Dataset | Method | $\\rho$ | Tokens | Acc (%) | Ret. (%) | Dec. Prefill (ms) | E2E (ms) | TTFT (ms) | Pruner (ms) | Peak VRAM (MB) |",
        "| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |",
    ]
    for r in records:
        tok_str = (
            f"{r.tokens_before}->{r.tokens_after}"
            if r.tokens_before > 0
            else "-"
        )
        dec_str = f"{r.decoder_prefill_ms:.1f} ({r.decoder_speedup:.2f}x)" if r.decoder_prefill_ms > 0 else "-"
        e2e_str = f"{r.e2e_mean_ms:.1f} ({r.e2e_speedup:.2f}x)" if r.e2e_mean_ms > 0 else "-"
        lines.append(
            f"| {r.dataset} | {r.method} | {r.pruning_ratio:.2f} | {tok_str} | "
            f"{r.accuracy:.2f} | {r.retention_pct:.1f} | {dec_str} | {e2e_str} | "
            f"{r.ttft_mean_ms:.1f} | {r.pruner_mean_ms:.2f} | {r.peak_vram_mb:.1f} |"
        )
    return "\n".join(lines)


def format_latex_table(records: Sequence[BenchmarkRecord]) -> str:
    """Format benchmark records as a LaTeX tabular block for manuscript Section 5."""
    lines = [
        "\\begin{table}[t]",
        "\\centering",
        "\\caption{QTSM-VLM Edge Latency, VRAM, and Accuracy Retention}",
        "\\begin{tabular}{llccccccc}",
        "\\hline",
        "Dataset & Method & $\\rho$ & Acc (\\%) & Ret. (\\%) & Dec. (ms) & E2E (ms) & TTFT (ms) & Peak VRAM (MB) \\\\",
        "\\hline",
    ]
    for r in records:
        method_tex = r.method.replace("_", "\\_")
        lines.append(
            f"{r.dataset} & {method_tex} & {r.pruning_ratio:.2f} & "
            f"{r.accuracy:.2f} & {r.retention_pct:.1f} & "
            f"{r.decoder_prefill_ms:.1f} ({r.decoder_speedup:.2f}$\\times$) & "
            f"{r.e2e_mean_ms:.1f} ({r.e2e_speedup:.2f}$\\times$) & "
            f"{r.ttft_mean_ms:.1f} & {r.peak_vram_mb:.1f} \\\\"
        )
    lines.extend(["\\hline", "\\end{tabular}", "\\end{table}"])
    return "\n".join(lines)


def export_results(records: Sequence[BenchmarkRecord], output_dir: str | Path) -> None:
    """Write JSON, CSV, and Markdown/LaTeX summary tables to ``output_dir``."""
    out_path = Path(output_dir)
    out_path.mkdir(parents=True, exist_ok=True)

    json_path = out_path / "benchmark_results.json"
    with open(json_path, "w", encoding="utf-8") as f:
        json.dump([asdict(r) for r in records], f, indent=2)

    csv_path = out_path / "benchmark_results.csv"
    fieldnames = [
        "model_id",
        "dataset",
        "method",
        "pruning_ratio",
        "num_samples",
        "accuracy",
        "retention_pct",
        "ttft_mean_ms",
        "ttft_p50_ms",
        "ttft_p95_ms",
        "ttft_speedup",
        "decoder_prefill_ms",
        "decoder_speedup",
        "e2e_mean_ms",
        "e2e_speedup",
        "pruner_mean_ms",
        "peak_vram_mb",
        "dynamic_vram_mb",
        "tokens_before",
        "tokens_after",
        "token_reduction_pct",
    ]
    with open(csv_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        for r in records:
            row = {k: getattr(r, k) for k in fieldnames}
            writer.writerow(row)

    tables_path = out_path / "tables.md"
    md_table = format_markdown_table(records)
    tex_table = format_latex_table(records)
    tables_path.write_text(
        f"# QTSM-VLM Benchmark Results\n\n{md_table}\n\n## LaTeX\n\n```latex\n{tex_table}\n```\n",
        encoding="utf-8",
    )


def main(argv: Optional[Sequence[str]] = None) -> None:
    parser = argparse.ArgumentParser(description="Run QTSM-VLM edge benchmarks.")
    parser.add_argument(
        "--model",
        default="HuggingFaceTB/SmolVLM-500M-Instruct",
        help="Hugging Face model ID (SmolVLM or vikhyatk/moondream2).",
    )
    parser.add_argument(
        "--datasets",
        nargs="+",
        default=["textvqa", "pope"],
        choices=["textvqa", "gqa", "pope"],
    )
    parser.add_argument(
        "--ratios",
        nargs="+",
        type=float,
        default=[0.0, 0.50, 0.70, 0.85],
    )
    parser.add_argument(
        "--methods",
        nargs="+",
        default=["qtsm", "random", "visual_only"],
        choices=["qtsm", "random", "visual_only"],
    )
    parser.add_argument("--max-samples", type=int, default=100)
    parser.add_argument("--warmup-runs", type=int, default=3)
    parser.add_argument("--measure-runs", type=int, default=10)
    parser.add_argument("--output-dir", default="results")
    args = parser.parse_args(argv)

    if "moondream" in args.model.lower():
        backend: VLMBackend = Moondream2Backend.from_pretrained(args.model)
    else:
        backend = SmolVLMBackend.from_pretrained(args.model)

    datasets_map = {
        name: load_benchmark_samples(name, max_samples=args.max_samples)
        for name in args.datasets
    }

    records = run_benchmark_suite(
        backend=backend,
        datasets_map=datasets_map,
        pruning_ratios=args.ratios,
        methods=args.methods,
        warmup_runs=args.warmup_runs,
        measure_runs=args.measure_runs,
        output_dir=args.output_dir,
    )
    print(format_markdown_table(records))


if __name__ == "__main__":
    main()
