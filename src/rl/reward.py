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

        reward = f1 + em_coef * em - lambda_compression * compression_ratio * gate

    ``em`` is the FiD-style exact match (0/1, max over the gold list). It is an
    optional, configurable bonus on top of the dense f1 signal (em_coef=0 → an
    f1-only reward): f1 stays the primary, dense term that drives credit
    assignment while em adds a sharper reward for a fully correct answer. Note em
    is binary, so it contributes no within-group RLOO signal on groups where all
    rollouts share the same em — keep em_coef modest and lean on f1.

    ``gate_metric`` softly gates the compression term on answer quality so the
    policy is only rewarded for compressing *when it keeps the answer right*,
    turning the linear f1↔ratio trade-off into a quality-conditioned one (no more
    "drop everything once f1 saturates"):
      "none" → gate = 1.0 (ungated penalty)
      "f1"   → gate = token-f1   (dense; partial credit retains some incentive)
      "f1sq" → gate = token-f1²  (steeper than f1: forgiving at mid f1, only bites
               near f1→1 — concentrates the compression penalty on rollouts that
               already answer well. Note gate≈0.16 at f1=0.4, so the effective
               penalty is ~6× weaker than ungated → scale lambda_compression up
               accordingly, e.g. λ≈2.5–3.0 vs the ungated λ≈0.5.)
      "em"   → gate = exact match (sparse; only fully-correct rollouts get it)
    No clipping is applied (f1 ∈ [0,1], em ∈ {0,1} already); when quality is 0 the
    compression penalty vanishes, so breaking the answer to compress pays nothing.

    Exposing f1, em and compression_ratio separately lets training log them as
    distinct curves — essential for spotting reward hacking, where the policy
    drives the reward up by selecting fewer sentences (shrinking the penalty)
    rather than by producing a better-grounded answer (raising f1).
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
