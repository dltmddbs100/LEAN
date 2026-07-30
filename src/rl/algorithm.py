"""
REINFORCE and REINFORCE++ policy gradient for encoder-only binary classifier.
Reference: OpenRLHF openrlhf/models/loss.py and experience_maker.py
"""
from __future__ import annotations
from typing import List

import torch


def compute_kl_penalty(
    log_probs: torch.Tensor,
    ref_log_probs: torch.Tensor,
    estimator: str = "k1",
) -> torch.Tensor:
    """OpenRLHF compute_approx_kl adapted for sentence-level log probs."""
    log_ratio = log_probs - ref_log_probs
    if estimator == "k1":
        return log_ratio
    elif estimator == "k2":
        return log_ratio ** 2 / 2.0
    elif estimator == "k3":
        return (-log_ratio).exp() - 1 + log_ratio
    raise ValueError(f"Unknown KL estimator: {estimator}")


def masked_mean(tensor: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
    return (tensor * mask).sum() / (mask.sum() + 1e-8)


def compute_advantages(rewards: torch.Tensor, normalize: bool = False) -> torch.Tensor:
    """Global-batch baseline.

    `rewards` MUST be the full rollout batch gathered across all ranks, so every
    rank subtracts the *same* baseline (the global mean) — this makes the update
    identical to single-GPU REINFORCE and removes the per-rank baseline drift.

    REINFORCE      → advantage = r - mean(r)           (normalize=False)
    REINFORCE++    → advantage = (r - mean(r)) / std(r) (normalize=True)
    """
    advantages = rewards - rewards.mean()
    if normalize:
        advantages = advantages / (rewards.std() + 1e-8)
    return advantages


def compute_rloo_advantages(rewards: torch.Tensor, group_size: int) -> torch.Tensor:
    """REINFORCE Leave-One-Out (RLOO) advantages — a per-query baseline.

    `rewards` is the full rollout batch laid out as contiguous groups of
    `group_size`, where each group is `group_size` independent rollouts of the
    SAME query. Each sample's baseline is the mean reward of the OTHER samples
    in its group:

        A_i = r_i - mean_{j != i in group}(r_j)
            = r_i - (group_sum - r_i) / (group_size - 1)

    Leaving sample i out keeps the baseline independent of the action taken in
    sample i, so the estimator stays unbiased while cancelling question-difficulty
    variance — the key win over the global-batch baseline in `compute_advantages`,
    which compares rewards across *different* questions. By construction the
    advantages sum to zero within each group.
    """
    if group_size < 2:
        raise ValueError(f"RLOO needs group_size >= 2, got {group_size}")
    if rewards.numel() % group_size != 0:
        raise ValueError(
            f"rewards length {rewards.numel()} not divisible by group_size {group_size}"
        )
    grouped = rewards.view(-1, group_size)
    group_sum = grouped.sum(dim=1, keepdim=True)
    loo_baseline = (group_sum - grouped) / (group_size - 1)
    advantages = grouped - loo_baseline
    return advantages.reshape(-1)


class ReinforceAlgorithm:
    """
    Vanilla REINFORCE with a global-batch mean baseline.

    Advantages are precomputed by the caller (see compute_advantages) over the
    full rollout batch, so this class is stateless — no per-rank EMA baseline.

    `entropy_coef` adds a per-sentence entropy *bonus* to the objective
    (loss -= entropy_coef * H[π]) to counter the post-SFT logit saturation that
    collapses policy entropy → kills the within-group reward variance RLOO learns
    from. 0.0 (default) disables it, recovering the original behaviour.
    """
    def __init__(self, entropy_coef: float = 0.0):
        self.entropy_coef = entropy_coef

    def compute_loss(
        self,
        log_probs: torch.Tensor,      # (B, num_sents)
        advantages: torch.Tensor,     # (B,) — already baseline-subtracted
        sentence_mask: torch.Tensor,  # (B, num_sents)
        ref_log_probs: torch.Tensor | None = None,
        entropy: torch.Tensor | None = None,  # (B, num_sents) — H[π(·|s)]
    ) -> torch.Tensor:
        per_ep = []
        for i in range(log_probs.size(0)):
            ep_lp = masked_mean(log_probs[i], sentence_mask[i])
            loss_i = -advantages[i] * ep_lp
            if entropy is not None and self.entropy_coef > 0:
                loss_i = loss_i - self.entropy_coef * masked_mean(entropy[i], sentence_mask[i])
            per_ep.append(loss_i)
        return torch.stack(per_ep).mean()


class RLOOAlgorithm(ReinforceAlgorithm):
    """REINFORCE with a per-query leave-one-out baseline (RLOO).

    The update is identical to vanilla REINFORCE — a single on-policy epoch,
    plain ``-advantage * log_prob``, no KL or importance-sampling clip — so the
    loss is inherited unchanged from ReinforceAlgorithm. RLOO differs only in the
    *advantage estimator*: the caller computes advantages with
    ``compute_rloo_advantages(rewards, group_size)`` over groups of `group_size`
    rollouts per query. `group_size` is stored here so the training loop can read
    it back when expanding the rollout buffer and grouping rewards.
    """
    def __init__(self, group_size: int, entropy_coef: float = 0.0):
        super().__init__(entropy_coef=entropy_coef)
        if group_size < 2:
            raise ValueError(f"RLOO needs group_size >= 2, got {group_size}")
        self.group_size = group_size


class ReinforcePlusAlgorithm:
    """
    REINFORCE++ with KL penalty and mini-batch epochs.

    Advantages (global-batch normalized) are precomputed by the caller via
    compute_advantages(rewards, normalize=True); this class stays stateless.
    """
    def __init__(self, epochs_per_rollout: int = 4, kl_coeff: float = 0.01,
                 entropy_coef: float = 0.0):
        self.epochs_per_rollout = epochs_per_rollout
        self.kl_coeff = kl_coeff
        self.entropy_coef = entropy_coef

    def compute_loss(
        self,
        log_probs: torch.Tensor,
        advantages: torch.Tensor,
        sentence_mask: torch.Tensor,
        ref_log_probs: torch.Tensor | None = None,
        entropy: torch.Tensor | None = None,
    ) -> torch.Tensor:
        per_ep = []
        for i in range(log_probs.size(0)):
            ep_lp = masked_mean(log_probs[i], sentence_mask[i])
            loss_i = -advantages[i] * ep_lp
            if ref_log_probs is not None:
                kl = masked_mean(
                    compute_kl_penalty(log_probs[i], ref_log_probs[i]),
                    sentence_mask[i],
                )
                loss_i = loss_i + self.kl_coeff * kl
            if entropy is not None and self.entropy_coef > 0:
                loss_i = loss_i - self.entropy_coef * masked_mean(entropy[i], sentence_mask[i])
            per_ep.append(loss_i)
        return torch.stack(per_ep).mean()
