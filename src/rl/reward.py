from __future__ import annotations

from src.utils.qa_metrics import Golds, ems, f1_scores


def token_f1(prediction: str, gold: Golds) -> float:
    """FiD-style max token-F1 of the prediction against the accepted gold(s)."""
    return f1_scores(prediction, gold)[0]


def compute_reward_components(
    prediction: str,
    gold: Golds,
    selected_sents: int,
    total_sents: int,
    lambda_compression: float = 0.1,
    em_coef: float = 0.0,
    gate_metric: str = "none",
) -> dict[str, float]:
    """Return the reward together with its components.

    ``em`` is the FiD-style exact match (0/1, max over the gold list) — a sharper
    bonus on top of the dense f1 that drives credit assignment. It is binary, so it
    adds no within-group RLOO signal when a group shares the same em; keep em_coef
    modest.

    ``gate_metric`` gates the compression term on answer quality, so compressing is
    only rewarded while the answer stays correct:
      "none" → 1.0        "f1" → token-f1 (dense, partial credit)
      "em"   → exact match (sparse)
      "f1sq" → token-f1², steeper: ~0.16 at f1=0.4, so the penalty is ~6x weaker
               than ungated — scale lambda_compression up to match.
    No clipping is needed (f1 ∈ [0,1], em ∈ {0,1}); at quality 0 the penalty
    vanishes, so breaking the answer to compress pays nothing.

    f1, em and compression_ratio are returned separately so training can log them
    as distinct curves — the way to spot the policy raising reward by selecting
    fewer sentences rather than by answering better.
    """
    f1 = token_f1(prediction, gold)
    em = float(ems(prediction, gold))
    compression_ratio = selected_sents / total_sents if total_sents > 0 else 0.0
    if gate_metric == "f1":
        gate = f1
    elif gate_metric == "f1sq":
        gate = f1 * f1
    elif gate_metric == "em":
        gate = em
    elif gate_metric == "none":
        gate = 1.0
    else:
        raise ValueError(f"unknown gate_metric {gate_metric!r} (expected none|f1|f1sq|em)")
    reward = f1 + em_coef * em - lambda_compression * compression_ratio * gate
    return {"reward": reward, "f1": f1, "em": em, "compression_ratio": compression_ratio}
