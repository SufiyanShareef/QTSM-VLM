"""Lightweight cross-modal projection (W_Q, W_K) calibration for QTSM-VLM.

Extracts middle-layer LLM cross-modal attention targets from a frozen VLM
and distills them into QueryGuidedTokenPruner's lightweight linear projections
(W_Q, W_K in R^{d x d_k}) in ~30 seconds without modifying VLM weights.
"""

from __future__ import annotations

import copy
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple

import torch
import torch.nn.functional as F

from .qtsm_pruner import QueryGuidedTokenPruner


@dataclass
class CalibrationExample:
    """Cached teacher distillation sample for lightweight W_Q/W_K training."""

    visual_tokens: torch.Tensor   # (1, N_v, d)
    text_tokens: torch.Tensor     # (1, N_t, d)
    teacher_probs: torch.Tensor   # (1, N_v)


def _get_hidden_dim(model: Any) -> int:
    cfg = getattr(model, "config", None)
    if cfg is not None:
        text_cfg = getattr(cfg, "text_config", cfg)
        if hasattr(text_cfg, "hidden_size"):
            return int(text_cfg.hidden_size)
    core = getattr(model, "model", model)
    return int(core.text_model.get_input_embeddings().weight.shape[1])


@torch.no_grad()
def extract_smolvlm_teacher_targets(
    model: Any,
    processor: Any,
    samples: Sequence[Any],
    device: torch.device,
    teacher_layer_idx: Optional[int] = None,
    tail_query_tokens: int = 4,
) -> List[CalibrationExample]:
    """Extract visual/query embeddings and middle-layer attention targets.

    Temporarily switches attention implementation to ``"eager"`` if needed so
    ``output_attentions=True`` returns attention maps cleanly, then restores
    the previous backend (e.g., ``"sdpa"``).
    """
    from src.models.smolvlm_wrapper import _unpack_image_features

    core = getattr(model, "model", model)
    image_token_id = int(
        getattr(core, "image_token_id", getattr(model.config, "image_token_id"))
    )
    num_layers = len(getattr(core.text_model, "layers", []))
    if teacher_layer_idx is None:
        layer_idx = num_layers // 2 if num_layers > 0 else -1
    else:
        layer_idx = teacher_layer_idx

    prev_attn_impl = getattr(
        getattr(core.text_model, "config", model.config),
        "_attn_implementation",
        None,
    )
    switched_model = False
    switched_text = False
    if prev_attn_impl != "eager":
        if hasattr(model, "set_attn_implementation"):
            model.set_attn_implementation("eager")
            switched_model = True
        if hasattr(core.text_model, "set_attn_implementation"):
            core.text_model.set_attn_implementation("eager")
            switched_text = True

    examples: List[CalibrationExample] = []
    model_dtype = getattr(model, "dtype", None)
    tok = getattr(processor, "tokenizer", processor)

    try:
        for sample in samples:
            messages = [
                {
                    "role": "user",
                    "content": [
                        {"type": "image"},
                        {"type": "text", "text": sample.question},
                    ],
                }
            ]
            prompt = processor.apply_chat_template(
                messages, add_generation_prompt=True
            )
            inputs = processor(
                text=prompt, images=[sample.image], return_tensors="pt"
            )
            batch: Dict[str, Any] = {}
            for k, v in inputs.items():
                if isinstance(v, torch.Tensor):
                    if v.is_floating_point() and model_dtype is not None:
                        batch[k] = v.to(device=device, dtype=model_dtype)
                    else:
                        batch[k] = v.to(device=device)

            input_ids = batch["input_ids"]
            attention_mask = batch["attention_mask"]

            txt_embeds = core.text_model.get_input_embeddings()(input_ids)
            img_feats = _unpack_image_features(
                core.get_image_features(
                    pixel_values=batch["pixel_values"],
                    pixel_attention_mask=batch.get("pixel_attention_mask"),
                )
            )
            merged_embeds = core.inputs_merger(
                input_ids=input_ids,
                inputs_embeds=txt_embeds,
                image_hidden_states=img_feats,
            )

            out = core.text_model(
                inputs_embeds=merged_embeds,
                attention_mask=attention_mask,
                output_attentions=True,
                use_cache=False,
            )
            attentions = getattr(out, "attentions", None)
            if not attentions:
                raise RuntimeError(
                    "Model did not return attentions during calibration extraction"
                )

            attn_layer = attentions[layer_idx]  # (1, H, L, L)
            vis_mask = input_ids[0] == image_token_id
            vis_positions = vis_mask.nonzero(as_tuple=True)[0]
            if vis_positions.numel() == 0:
                continue

            # Extract attention from the trailing query/assistant-trigger tokens
            # onto all visual patch positions, averaged across heads & tail tokens.
            seq_len = int(input_ids.shape[1])
            start_row = max(int(vis_positions[-1].item()) + 1, seq_len - tail_query_tokens)
            if start_row >= seq_len:
                start_row = seq_len - 1
            teacher_raw = attn_layer[0, :, start_row:, vis_positions].float().mean(dim=(0, 1))
            teacher_probs = (teacher_raw / teacher_raw.sum().clamp(min=1e-8)).unsqueeze(0)

            # Build clean question-only text embeddings for student scoring.
            raw_q = getattr(sample, "raw_question", "") or sample.question
            q_ids = tok(raw_q, add_special_tokens=False, return_tensors="pt")["input_ids"]
            if q_ids.numel() == 0:
                non_vis = (~vis_mask) & attention_mask[0].bool()
                x_t = merged_embeds[:, non_vis, :]
            else:
                x_t = core.text_model.get_input_embeddings()(q_ids.to(device=device))

            x_v = merged_embeds[:, vis_positions, :]

            examples.append(
                CalibrationExample(
                    visual_tokens=x_v.detach().cpu(),
                    text_tokens=x_t.detach().cpu(),
                    teacher_probs=teacher_probs.detach().cpu(),
                )
            )
            del out, attentions, attn_layer
    finally:
        if prev_attn_impl is not None:
            if switched_model and hasattr(model, "set_attn_implementation"):
                model.set_attn_implementation(prev_attn_impl)
            if switched_text and hasattr(core.text_model, "set_attn_implementation"):
                core.text_model.set_attn_implementation(prev_attn_impl)

    return examples


def calibrate_qtsm_pruner(
    examples: Sequence[CalibrationExample],
    hidden_dim: int,
    proj_dim: int = 128,
    pruning_ratio: float = 0.50,
    scoring_mode: str = "attention",
    use_spatial_smoothing: bool = True,
    spatial_alpha: float = 0.85,
    tile_shape: Optional[Tuple[int, int]] = (8, 8),
    epochs: int = 20,
    lr: float = 1e-3,
    weight_decay: float = 1e-4,
    temperature: float = 1.0,
    device: Optional[torch.device] = None,
) -> QueryGuidedTokenPruner:
    """Train QueryGuidedTokenPruner's (W_Q, W_K) on cached teacher targets."""
    if not examples:
        raise ValueError("examples must be non-empty for calibration")

    dev = device or torch.device("cuda" if torch.cuda.is_available() else "cpu")
    pruner = QueryGuidedTokenPruner(
        hidden_dim=hidden_dim,
        proj_dim=proj_dim,
        pruning_ratio=pruning_ratio,
        training_free=False,
        scoring_mode=scoring_mode,  # type: ignore[arg-type]
        use_spatial_smoothing=use_spatial_smoothing,
        spatial_alpha=spatial_alpha,
        tile_shape=tile_shape,
    ).to(dev)
    pruner.train()

    optimizer = torch.optim.AdamW(
        pruner.parameters(), lr=lr, weight_decay=weight_decay
    )

    cached = [
        (
            ex.visual_tokens.to(device=dev, dtype=torch.float32),
            ex.text_tokens.to(device=dev, dtype=torch.float32),
            ex.teacher_probs.to(device=dev, dtype=torch.float32),
        )
        for ex in examples
    ]

    for _ in range(epochs):
        for x_v, x_t, target_p in cached:
            optimizer.zero_grad(set_to_none=True)
            student_s = pruner.compute_saliency(
                visual_tokens=x_v,
                text_tokens=x_t,
                tile_shape=tile_shape,
            ).float()

            if scoring_mode == "attention":
                # Convert positive attention sums to probability distribution.
                student_log_p = torch.log(
                    (student_s / student_s.sum(dim=-1, keepdim=True).clamp(min=1e-8))
                    .clamp(min=1e-8)
                )
            else:
                student_log_p = F.log_softmax(student_s / max(temperature, 1e-4), dim=-1)

            loss = F.kl_div(student_log_p, target_p, reduction="batchmean")
            loss.backward()
            optimizer.step()

    pruner.eval()
    return pruner


def clone_pruner_with_ratio(
    pruner: QueryGuidedTokenPruner, pruning_ratio: float
) -> QueryGuidedTokenPruner:
    """Create a lightweight copy of a calibrated pruner with an updated ratio."""
    cloned = copy.deepcopy(pruner)
    cloned.pruning_ratio = float(pruning_ratio)
    cloned.eval()
    return cloned


def save_calibrated_pruner(
    pruner: QueryGuidedTokenPruner, path: str | Path
) -> Path:
    """Persist calibrated pruner weights and config to disk."""
    out = Path(path)
    out.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "state_dict": pruner.state_dict(),
        "config": {
            "hidden_dim": pruner.hidden_dim,
            "proj_dim": pruner.proj_dim,
            "pruning_ratio": pruner.pruning_ratio,
            "training_free": pruner.training_free,
            "scoring_mode": pruner.scoring_mode,
            "use_spatial_smoothing": pruner.use_spatial_smoothing,
            "spatial_alpha": pruner.spatial_alpha,
            "preserve_order": pruner.preserve_order,
            "tile_shape": list(pruner.tile_shape) if pruner.tile_shape is not None else None,
            "norm_weight": pruner.norm_weight,
        },
    }
    torch.save(payload, out)
    return out


def load_calibrated_pruner(
    path: str | Path, device: Optional[torch.device] = None
) -> QueryGuidedTokenPruner:
    """Load a calibrated QueryGuidedTokenPruner checkpoint."""
    dev = device or torch.device("cuda" if torch.cuda.is_available() else "cpu")
    payload = torch.load(path, map_location=dev, weights_only=True)
    cfg = dict(payload["config"])
    if cfg.get("tile_shape") is not None:
        cfg["tile_shape"] = tuple(cfg["tile_shape"])
    pruner = QueryGuidedTokenPruner(**cfg).to(dev)
    pruner.load_state_dict(payload["state_dict"])
    pruner.eval()
    return pruner
