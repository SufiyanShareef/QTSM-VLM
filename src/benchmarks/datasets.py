"""Dataset loaders and accuracy metrics for TextVQA, GQA, and POPE."""

from __future__ import annotations

import itertools
import re
import string
from dataclasses import dataclass
from typing import Any, Dict, Iterable, List, Optional, Sequence


@dataclass
class VQASample:
    """Normalized evaluation sample across TextVQA, GQA, and POPE."""

    sample_id: str
    dataset: str
    image: Any
    question: str
    answers: List[str]
    category: str = ""
    raw_question: str = ""


_ARTICLES = {"a", "an", "the"}
_CONTRACTION_MAP = {
    "aint": "ain't",
    "arent": "aren't",
    "cant": "can't",
    "couldnt": "couldn't",
    "didnt": "didn't",
    "doesnt": "doesn't",
    "dont": "don't",
    "hadnt": "hadn't",
    "hasnt": "hasn't",
    "havent": "haven't",
    "hed": "he'd",
    "hell": "he'll",
    "hes": "he's",
    "howd": "how'd",
    "howll": "how'll",
    "hows": "how's",
    "id": "i'd",
    "ill": "i'll",
    "im": "i'm",
    "ive": "i've",
    "isnt": "isn't",
    "itd": "it'd",
    "itll": "it'll",
    "its": "it's",
    "shed": "she'd",
    "shell": "she'll",
    "shes": "she's",
    "shouldnt": "shouldn't",
    "thats": "that's",
    "theres": "there's",
    "theyd": "they'd",
    "theyll": "they'll",
    "theyre": "they're",
    "theyve": "they've",
    "wasnt": "wasn't",
    "wed": "we'd",
    "well": "we'll",
    "were": "we're",
    "weve": "we've",
    "werent": "weren't",
    "whatll": "what'll",
    "whatre": "what're",
    "whats": "what's",
    "whatve": "what've",
    "whered": "where'd",
    "wheres": "where's",
    "whod": "who'd",
    "wholl": "who'll",
    "whos": "who's",
    "wont": "won't",
    "wouldnt": "wouldn't",
    "yall": "y'all",
    "youd": "you'd",
    "youll": "you'll",
    "youre": "you're",
    "youve": "you've",
}
_PUNCT_REGEX = re.compile(r"[{}]".format(re.escape(string.punctuation)))


def normalize_vqa_answer(text: str) -> str:
    """Normalize prediction or ground-truth answer per standard VQA eval rules."""
    cleaned = text.strip().lower().replace("\n", " ").replace("\t", " ")
    # Remove punctuation (preserve decimal numbers like 3.5 -> keep simple)
    cleaned = _PUNCT_REGEX.sub(" ", cleaned)
    tokens = []
    for tok in cleaned.split():
        if tok in _ARTICLES:
            continue
        tok = _CONTRACTION_MAP.get(tok, tok)
        tokens.append(tok)
    return " ".join(tokens)


def compute_vqa_accuracy(prediction: str, ground_truths: Sequence[str]) -> float:
    """Compute standard VQA soft accuracy: min(matches / 3, 1.0).

    Falls back to exact/substring check when only 1 ground truth is available.
    """
    pred_norm = normalize_vqa_answer(prediction)
    if not ground_truths:
        return 0.0

    gt_norms = [normalize_vqa_answer(ans) for ans in ground_truths if ans is not None]
    if not gt_norms:
        return 0.0

    if len(gt_norms) == 1:
        gt = gt_norms[0]
        if not gt:
            return 0.0
        if pred_norm == gt or f" {gt} " in f" {pred_norm} ":
            return 1.0
        return 0.0

    matches = sum(
        1
        for gt in gt_norms
        if gt and (pred_norm == gt or f" {gt} " in f" {pred_norm} ")
    )
    return min(matches / 3.0, 1.0)


def compute_gqa_accuracy(prediction: str, ground_truths: Sequence[str]) -> float:
    """Compute GQA normalized exact/phrase match accuracy."""
    pred_norm = normalize_vqa_answer(prediction)
    for gt in ground_truths:
        gt_norm = normalize_vqa_answer(gt)
        if gt_norm and (pred_norm == gt_norm or f" {gt_norm} " in f" {pred_norm} "):
            return 1.0
    return 0.0


def extract_yes_no(prediction: str) -> Optional[str]:
    """Extract binary 'yes' or 'no' label from a VLM response for POPE."""
    norm = normalize_vqa_answer(prediction)
    words = norm.split()
    if not words:
        return None
    if words[0] in ("yes", "no"):
        return words[0]
    has_yes = "yes" in words
    has_no = "no" in words
    if has_yes and not has_no:
        return "yes"
    if has_no and not has_yes:
        return "no"
    return None


def compute_pope_metrics(
    predictions: Sequence[str], ground_truths: Sequence[str]
) -> Dict[str, float]:
    """Compute POPE Accuracy, Precision, Recall, F1, and Yes-ratio (%)."""
    tp = fp = tn = fn = 0
    yes_preds = 0
    total = len(ground_truths)

    for pred, gt in zip(predictions, ground_truths):
        gt_label = normalize_vqa_answer(gt)
        pred_label = extract_yes_no(pred)
        if pred_label == "yes":
            yes_preds += 1

        if gt_label == "yes":
            if pred_label == "yes":
                tp += 1
            else:
                fn += 1
        elif gt_label == "no":
            if pred_label == "no":
                tn += 1
            else:
                fp += 1

    accuracy = (tp + tn) / total if total > 0 else 0.0
    precision = tp / (tp + fp) if (tp + fp) > 0 else 0.0
    recall = tp / (tp + fn) if (tp + fn) > 0 else 0.0
    f1 = (
        2.0 * precision * recall / (precision + recall)
        if (precision + recall) > 0
        else 0.0
    )
    yes_ratio = yes_preds / total if total > 0 else 0.0

    return {
        "accuracy": round(accuracy * 100.0, 2),
        "precision": round(precision * 100.0, 2),
        "recall": round(recall * 100.0, 2),
        "f1": round(f1 * 100.0, 2),
        "yes_ratio": round(yes_ratio * 100.0, 2),
    }


def load_benchmark_samples(
    dataset_name: str,
    max_samples: Optional[int] = 100,
    streaming: bool = True,
    hf_token: Optional[Any] = False,
    split: Optional[str] = None,
) -> List[VQASample]:
    """Load a subset of TextVQA, GQA, or POPE from Hugging Face Datasets."""
    name = dataset_name.strip().lower()
    if name == "textvqa":
        return _load_textvqa(
            max_samples=max_samples,
            streaming=streaming,
            token=hf_token,
            split=split or "validation",
        )
    if name == "pope":
        return _load_pope(
            max_samples=max_samples,
            streaming=streaming,
            token=hf_token,
            split=split or "test",
        )
    if name == "gqa":
        return _load_gqa(max_samples=max_samples, streaming=streaming, token=hf_token)
    raise ValueError(
        f"Unsupported dataset {dataset_name!r}; expected 'textvqa', 'gqa', or 'pope'"
    )


def _iter_rows(ds: Iterable[Dict[str, Any]], max_samples: Optional[int]) -> Iterable[Dict[str, Any]]:
    if max_samples is None:
        return ds
    return itertools.islice(ds, max_samples)


def _load_textvqa(
    max_samples: Optional[int],
    streaming: bool,
    token: Any,
    split: str = "validation",
) -> List[VQASample]:
    from datasets import load_dataset

    ds = load_dataset(
        "lmms-lab/textvqa",
        split=split,
        streaming=streaming,
        token=token,
    )
    samples: List[VQASample] = []
    for idx, row in enumerate(_iter_rows(ds, max_samples)):
        answers = row.get("answers") or ([row["answer"]] if "answer" in row else [])
        samples.append(
            VQASample(
                sample_id=str(row.get("question_id", idx)),
                dataset="textvqa",
                image=row["image"].convert("RGB"),
                question=f"{row['question']} Answer concisely with a word or short phrase.",
                answers=list(answers),
                raw_question=str(row["question"]),
            )
        )
    return samples


def _load_pope(
    max_samples: Optional[int],
    streaming: bool,
    token: Any,
    split: str = "test",
) -> List[VQASample]:
    from datasets import load_dataset

    try:
        ds = load_dataset(
            "lmms-lab/POPE",
            split=split,
            streaming=streaming,
            token=token,
        )
    except Exception:
        ds = load_dataset(
            "lmms-lab-encoder/POPE",
            split=split,
            streaming=streaming,
            token=token,
        )
    samples: List[VQASample] = []
    for idx, row in enumerate(_iter_rows(ds, max_samples)):
        samples.append(
            VQASample(
                sample_id=str(row.get("question_id", row.get("id", idx))),
                dataset="pope",
                image=row["image"].convert("RGB"),
                question=f"{row['question']} Answer with yes or no.",
                answers=[str(row["answer"])],
                category=str(row.get("category", "")),
                raw_question=str(row["question"]),
            )
        )
    return samples


def _load_gqa(
    max_samples: Optional[int], streaming: bool, token: Any
) -> List[VQASample]:
    from datasets import load_dataset

    # lmms-lab/GQA separates testdev_balanced_instructions and testdev_balanced_images.
    q_ds = load_dataset(
        "lmms-lab/GQA",
        name="testdev_balanced_instructions",
        split="testdev",
        streaming=streaming,
        token=token,
    )
    rows = list(_iter_rows(q_ds, max_samples))
    needed_ids = {str(r["imageId"]) for r in rows}

    img_ds = load_dataset(
        "lmms-lab/GQA",
        name="testdev_balanced_images",
        split="testdev",
        streaming=streaming,
        token=token,
    )
    image_map: Dict[str, Any] = {}
    for img_row in img_ds:
        img_id = str(img_row.get("id", img_row.get("imageId", "")))
        if img_id in needed_ids:
            image_map[img_id] = img_row["image"].convert("RGB")
            if len(image_map) == len(needed_ids):
                break

    samples: List[VQASample] = []
    for idx, row in enumerate(rows):
        img_id = str(row["imageId"])
        if img_id not in image_map:
            continue
        samples.append(
            VQASample(
                sample_id=str(row.get("id", idx)),
                dataset="gqa",
                image=image_map[img_id],
                question=f"{row['question']} Answer with a single word or short phrase.",
                answers=[str(row["answer"])],
                raw_question=str(row["question"]),
            )
        )
    return samples
