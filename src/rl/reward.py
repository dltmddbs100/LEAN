from __future__ import annotations

import math

from src.utils.qa_metrics import Golds, ems, f1_scores


def anneal_budget_ratio(
    global_step: int,
    max_steps: int,
    budget_start: float,
    budget_end: float,
    anneal_end_ratio: float = 1.0,
    shape: str = "linear",
) -> float:
    """Annealed keep-ratio ceiling τ(t) for budget reward mode.

    Returns the budget (τ) at ``global_step``, interpolating from ``budget_start``
    down to ``budget_end`` over the first ``anneal_end_ratio`` fraction of the
    ``max_steps`` run, then holding at ``budget_end`` for the remainder.

    The schedule starts *snug* (budget_start ≈ the SFT keep-ratio) so τ is pinned
    just above the current operating point at step 0, and tightens gradually — the
    only thing forcing compression is the shrinking ceiling, so the keep-ratio
    tracks τ(t) while quality is optimized freely inside the budget. Finish the
    anneal while the LR is still alive (anneal_end_ratio ≲ 0.5 under cosine LR).

    shape:
      "linear" — τ falls linearly with step progress.
      "cosine" — τ eases out via (1 - cos(π·progress))/2 (slow start, slow finish).

    ``anneal_end_ratio`` is the fraction of the total run over which the anneal
    completes (1.0 = span the whole run; the caller-facing knob). A non-positive
    window degenerates to an immediate jump to ``budget_end``.
    """
    if shape not in ("linear", "cosine"):
        raise ValueError(f"unknown anneal shape {shape!r} (expected linear|cosine)")
    anneal_end_step = anneal_end_ratio * max_steps
    if anneal_end_step <= 0:
        return budget_end
    progress = global_step / anneal_end_step
    if progress >= 1.0:
        return budget_end
    if progress <= 0.0:
        return budget_start
    factor = progress if shape == "linear" else (1 - math.cos(math.pi * progress)) / 2
    return budget_start + (budget_end - budget_start) * factor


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
    reward_mode: str = "legacy",
    quality_penalty: float = 1.0,
    f1_ref: float = 0.0,
    em_ref: float = 0.0,
    budget_ratio: float = 1.0,
    r_0: float = -0.1,
    penalty_slope: float = 0.0,
    compress_bonus: float = 0.0,
) -> dict[str, float]:
    """Return the reward together with its components.

    Two reward modes (``reward_mode``), selectable from config:

    "legacy" (default) — the original gated reward, unchanged:
        reward = f1 + em_coef * em - lambda_compression * compression_ratio * gate

    "floor" — SFT-reference quality floor. Quality is treated as a *constraint*
    (stay at/above the SFT compressor's per-example f1/em), not a thing to
    maximize, so the only reward-increasing direction is "shrink ratio while
    keeping quality >= ref":
        reward = quality_penalty * min(f1 - f1_ref, 0)
               + quality_penalty * em_coef * min(em - em_ref, 0)
               - lambda_compression * compression_ratio
    The quality terms are one-sided (``min(.,0)``): exceeding the reference earns
    no bonus (clamped to 0), so un-compressing to raise f1/em above ref never pays
    — it only grows the -lambda*ratio term, making keep-all the worst option. When
    quality drops below ref the compression penalty stays ON (no gate), so breaking
    the answer can't escape it; the quality drop is penalized by ``quality_penalty``
    (β). ``gate_metric`` is ignored in this mode. ``f1_ref``/``em_ref`` are the
    per-example SFT-compressor references (default 0.0 → quality floor inactive).
    Rewards are <= 0 here, which is fine for RLOO: the group baseline subtraction
    makes the policy gradient invariant to a constant reward shift, so only the
    within-group spread matters.

    ``em`` is the FiD-style exact match (0/1, max over the gold list). It is an
    optional, configurable bonus on top of the dense f1 signal (em_coef=0 → the
    original f1-only reward): f1 stays the primary, dense term that drives credit
    assignment while em adds a sharper reward for a fully correct answer. Note em
    is binary, so it contributes no within-group RLOO signal on groups where all
    rollouts share the same em — keep em_coef modest and lean on f1.

    ``gate_metric`` softly gates the compression term on answer quality so the
    policy is only rewarded for compressing *when it keeps the answer right*,
    turning the linear f1↔ratio trade-off into a quality-conditioned one (no more
    "drop everything once f1 saturates"):
      "none" → gate = 1.0 (original ungated penalty)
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
    if reward_mode == "budget":
        # B: a hard keep-ratio ceiling (budget_ratio = τ). Quality M is optimized
        # FREELY inside the budget (two-sided, unlike floor), while length is the
        # constraint — the dual of floor mode. Both gross hacks are blocked:
        #   - un-compression: keeping past τ drops to the penalty branch (always < M),
        #     a hard ceiling no quality gain can buy back.
        #   - over-compression "for its own sake": absent — there is NO -λ·ratio term,
        #     so shrinking ratio never pays by itself; M falling is the only effect.
        #
        # Optional adaptive compression (compress_bonus = λ > 0): a quality-GATED bonus
        # for compressing BELOW the budget, so per example the policy is driven to the
        # smallest subset that still preserves quality (cut until quality drops, then
        # stop). The gate makes the bonus vanish the moment compression breaks the
        # answer, so over-compressing useful evidence is doubly punished (gate→0 AND
        # M↓) — adaptive compression without reviving the over-compression hack.
        #   reward = M + compress_bonus * (budget_ratio - ratio) * gate ,   ratio <= τ
        #   reward = r_0 - penalty_slope * (ratio - budget_ratio)       ,   ratio >  τ
        # with M = f1 + em_coef*em. compress_bonus=0 → pure B (no adaptive term).
        # penalty_slope=0 → the original flat r_0; penalty_slope>0 adds a directional
        # pull back into the budget (avoids the dead-gradient region where every
        # over-budget rollout shares the same flat r_0 → no RLOO signal).
        # gate_metric selects the bonus gate (only consulted when compress_bonus>0):
        #   "none" → 1.0 (ungated bonus — risks soft over-compression; use with care)
        #   "f1"   → token-f1 (dense)         "f1sq" → token-f1² (steeper)
        #   "em"   → exact match (sparse)
        #   "ref"  → 1.0 if f1 >= f1_ref else 0.0 (per-example SFT-quality indicator;
        #            "earn compression credit only while you match the SFT compressor's
        #            quality on this example" — the most hack-resistant gate. Needs the
        #            per-example f1_ref from build_reference_map; f1_ref=0 → always on.)
        if compression_ratio > budget_ratio:
            reward = r_0 - penalty_slope * (compression_ratio - budget_ratio)
        else:
            if gate_metric == "none":
                gate = 1.0
            elif gate_metric == "f1":
                gate = f1
            elif gate_metric == "f1sq":
                gate = f1 * f1
            elif gate_metric == "em":
                gate = em
            elif gate_metric == "ref":
                gate = 1.0 if f1 >= f1_ref else 0.0
            else:
                raise ValueError(
                    f"unknown gate_metric {gate_metric!r} for budget mode "
                    "(expected none|f1|f1sq|em|ref)"
                )
            reward = (f1 + em_coef * em) + compress_bonus * (budget_ratio - compression_ratio) * gate
    elif reward_mode == "floor":
        # Quality as a one-sided floor (no bonus for exceeding ref); compression
        # penalty always on so dropping below ref never escapes it.
        reward = (
            quality_penalty * min(f1 - f1_ref, 0.0)
            + quality_penalty * em_coef * min(em - em_ref, 0.0)
            - lambda_compression * compression_ratio
        )
    elif reward_mode == "legacy":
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
    else:
        raise ValueError(f"unknown reward_mode {reward_mode!r} (expected legacy|floor|budget)")
    return {"reward": reward, "f1": f1, "em": em, "compression_ratio": compression_ratio}


def build_reference_map(
    queries: list[str],
    answers: list[Golds],
    predictions: list[str],
) -> dict[str, tuple[float, float]]:
    """Map each query to its SFT-reference ``(f1, em)`` from a baseline pass.

    Used by reward_mode="floor": run once at step 0 (policy == SFT) over the train
    set to record, per example, the quality the SFT compressor achieves. Those
    become the per-example ``f1_ref``/``em_ref`` floors the reward defends.

    Keyed by query string; on the rare duplicate query the last one wins.
    """
    refs: dict[str, tuple[float, float]] = {}
    for q, a, p in zip(queries, answers, predictions):
        refs[q] = (token_f1(p, a), float(ems(p, a)))
    return refs


def compute_reward(
    prediction: str,
    gold: Golds,
    selected_sents: int,
    total_sents: int,
    lambda_compression: float = 0.1,
    em_coef: float = 0.0,
    gate_metric: str = "none",
    reward_mode: str = "legacy",
    quality_penalty: float = 1.0,
    f1_ref: float = 0.0,
    em_ref: float = 0.0,
    budget_ratio: float = 1.0,
    r_0: float = -0.1,
    penalty_slope: float = 0.0,
    compress_bonus: float = 0.0,
) -> float:
    return compute_reward_components(
        prediction, gold, selected_sents, total_sents, lambda_compression, em_coef,
        gate_metric, reward_mode, quality_penalty, f1_ref, em_ref,
        budget_ratio, r_0, penalty_slope, compress_bonus,
    )["reward"]
