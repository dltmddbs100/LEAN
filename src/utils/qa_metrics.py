"""QA evaluation metrics (EM / F1) adapted from facebookresearch/FiD.

Reference: https://github.com/facebookresearch/FiD/blob/main/src/evaluation.py
The SQuAD-style ``normalize_answer`` and the EM/F1 scorers below are reproduced
verbatim from that file so that our RL reward and end-to-end eval report numbers
directly comparable to the FiD line of work. The only addition is ``_as_list``,
which lets callers pass either a single gold string or a list of accepted
answers (golds) — ``ems``/``f1_scores`` always reduce with ``max`` over the list.
"""
from __future__ import annotations

import string
from collections import Counter
from typing import List, Sequence, Tuple, Union

import regex

Golds = Union[str, Sequence[str]]


def _as_list(ground_truths: Golds) -> List[str]:
    """Accept a single gold string or an iterable of golds; return a list."""
    if isinstance(ground_truths, str):
        return [ground_truths]
    return list(ground_truths)


# Normalization from the SQuAD evaluation script (via FiD/DPR).
def normalize_answer(s: str) -> str:
    def remove_articles(text):
        return regex.sub(r"\b(a|an|the)\b", " ", text)

    def white_space_fix(text):
        return " ".join(text.split())

    def remove_punc(text):
        exclude = set(string.punctuation)
        return "".join(ch for ch in text if ch not in exclude)

    def lower(text):
        return text.lower()

    return white_space_fix(remove_articles(remove_punc(lower(s))))


def exact_match_score(prediction: str, ground_truth: str) -> bool:
    return normalize_answer(prediction) == normalize_answer(ground_truth)


def ems(prediction: str, ground_truths: Golds) -> bool:
    """Max exact-match over the accepted golds (FiD: cast with float() to score)."""
    golds = _as_list(ground_truths)
    return max(exact_match_score(prediction, gt) for gt in golds)


def f1_score(prediction: str, ground_truth: str) -> Tuple[float, float, float, float]:
    normalized_prediction = normalize_answer(prediction)
    normalized_ground_truth = normalize_answer(ground_truth)

    ZERO_METRIC = (0.0, 0.0, 0.0, 0.0)

    if normalized_prediction in ["yes", "no", "noanswer"] and normalized_prediction != normalized_ground_truth:
        return ZERO_METRIC
    if normalized_ground_truth in ["yes", "no", "noanswer"] and normalized_prediction != normalized_ground_truth:
        return ZERO_METRIC

    accuracy = 1.0 if normalized_ground_truth in normalized_prediction else 0.0

    prediction_tokens = normalized_prediction.split()
    ground_truth_tokens = normalized_ground_truth.split()
    common = Counter(prediction_tokens) & Counter(ground_truth_tokens)
    num_same = sum(common.values())
    if num_same == 0:
        return ZERO_METRIC
    precision = 1.0 * num_same / len(prediction_tokens)
    recall = 1.0 * num_same / len(ground_truth_tokens)
    f1 = (2 * precision * recall) / (precision + recall)
    return (f1, precision, recall, accuracy)


def f1_scores(prediction: str, ground_truths: Golds) -> Tuple[float, float, float, float]:
    """Max (f1, precision, recall, accuracy) over the accepted golds."""
    max_f1 = max_precision = max_recall = max_acc = 0.0

    for gt in _as_list(ground_truths):
        f1, precision, recall, acc = f1_score(prediction, gt)
        max_f1 = max(max_f1, f1)
        max_precision = max(max_precision, precision)
        max_recall = max(max_recall, recall)
        max_acc = max(max_acc, acc)

    return max_f1, max_precision, max_recall, max_acc
