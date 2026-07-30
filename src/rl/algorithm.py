"""RLOO policy gradient for the encoder-only keep/drop policy.

Reference: OpenRLHF openrlhf/models/loss.py and experience_maker.py
"""
from __future__ import annotations

import torch


def masked_mean(tensor: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
    return (tensor * mask).sum() / (mask.sum() + 1e-8)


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
    variance — the key win over a global-batch baseline, which compares rewards
    across *different* questions. By construction the advantages sum to zero
    within each group.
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


class RLOOAlgorithm:
    """REINFORCE with a per-query leave-one-out baseline (RLOO).

    The update itself is vanilla REINFORCE — a single on-policy epoch, plain
    ``-advantage * log_prob``, no KL and no importance-sampling clip. RLOO lives
    entirely in the *advantage estimator*: the caller computes advantages with
    ``compute_rloo_advantages(rewards, group_size)`` over groups of `group_size`
    rollouts per query. `group_size` is stored here so the training loop can read
    it back when expanding the rollout buffer and grouping rewards.

    `entropy_coef` adds a per-sentence entropy *bonus* to the objective
    (loss -= entropy_coef * H[π]) to counter the post-SFT logit saturation that
    collapses policy entropy and kills the within-group reward variance RLOO
    learns from. 0.0 (default) disables it.
    """

    def __init__(self, group_size: int, entropy_coef: float = 0.0):
        if group_size < 2:
            raise ValueError(f"RLOO needs group_size >= 2, got {group_size}")
        self.group_size = group_size
        self.entropy_coef = entropy_coef

    def compute_loss(
        self,
        log_probs: torch.Tensor,      # (B, num_sents)
        advantages: torch.Tensor,     # (B,) — already baseline-subtracted
        sentence_mask: torch.Tensor,  # (B, num_sents)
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
