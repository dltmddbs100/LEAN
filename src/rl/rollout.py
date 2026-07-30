from __future__ import annotations
from dataclasses import dataclass, field
from typing import List, Dict, Any

import torch
import torch.nn.functional as F
from tqdm import tqdm
from transformers import PreTrainedTokenizer

from src.sft.dataset import tokenize_passage


@dataclass
class Episode:
    query: str
    answer: str
    passages: List[List[str]]
    all_actions: List[torch.Tensor]      # per passage: (num_sents,)
    all_log_probs: List[torch.Tensor]    # per passage: (num_sents,)
    all_sentence_masks: List[torch.Tensor]
    compressed_text: str
    total_selected: int
    total_sentences: int
    entropy_sum: float = 0.0      # sum of per-sentence policy entropy over this episode
    reward: float = 0.0


def sample_actions(
    logits: torch.Tensor, greedy: bool = False, temperature: float = 1.0
) -> torch.Tensor:
    """Per-sentence binary action selection.

    logits: (B, S, 2). Returns (B, S) of {0, 1}.

    Training rollouts sample from the policy π(a|s) (Categorical over the 2
    classes) so REINFORCE gets an unbiased gradient and the SFT-warm-started
    policy explores locally. `temperature` > 1 flattens the SFT-saturated logits
    to re-inject exploration; the SAME temperature must be used when recomputing
    log-probs for the loss (see ``SentenceCompressor.get_log_probs``) so the
    estimator stays on-policy. Evaluation passes greedy=True for a deterministic
    argmax decode — argmax(logits / T) == argmax(logits), so temperature is a
    no-op there.
    """
    if greedy:
        return logits.argmax(-1)
    return torch.distributions.Categorical(logits=logits / temperature).sample()


def policy_entropy(logits: torch.Tensor, temperature: float = 1.0) -> torch.Tensor:
    """Per-sentence Categorical entropy of the keep/drop policy.

    logits: (..., 2). Returns (...,) in nats (natural log). Computed under the
    same `temperature` used for sampling, so the logged value reflects the actual
    behaviour policy's exploration. After SFT the classifier logits saturate on
    its training inputs, driving this toward 0 — exactly the low-exploration
    regime that starves RLOO of within-group reward variance. Logging the masked
    mean over rollout sentences makes that visible.
    """
    return torch.distributions.Categorical(logits=logits / temperature).entropy()


def build_compressed_text(sentences: List[str], actions: torch.Tensor) -> str:
    return " ".join(s for s, a in zip(sentences, actions.tolist()) if a == 1)


def rollout_episode(
    compressor: torch.nn.Module,
    tokenizer: PreTrainedTokenizer,
    episode: Dict[str, Any],
    max_seq_len: int,
    device: torch.device,
    greedy: bool = False,
    temperature: float = 1.0,
) -> Episode:
    all_actions, all_log_probs, all_masks = [], [], []
    compressed_parts = []
    total_selected = total_sentences = 0
    entropy_sum = 0.0

    compressor.eval()
    with torch.no_grad():
        for sentences in episode["passages"]:
            if not sentences:
                continue
            tok = tokenize_passage(tokenizer, episode["query"], sentences, max_seq_len)
            iids = tok["input_ids"].unsqueeze(0).to(device)
            amsk = tok["attention_mask"].unsqueeze(0).to(device)
            sids = tok["sentence_ids"].unsqueeze(0).to(device)
            num_sents = len(sentences)

            logits = compressor(iids, amsk, sids, num_sents)         # (1, S, 2)
            actions = sample_actions(logits, greedy=greedy, temperature=temperature).squeeze(0)  # (S,)
            log_probs = (
                F.log_softmax(logits / temperature, dim=-1)
                .squeeze(0)
                .gather(-1, actions.unsqueeze(-1))
                .squeeze(-1)
            )                                                         # (S,) — log π of the *taken* action

            all_actions.append(actions)
            all_log_probs.append(log_probs)
            all_masks.append(torch.ones(num_sents, device=device))
            compressed_parts.append(build_compressed_text(sentences, actions))
            total_selected += int(actions.sum().item())
            total_sentences += num_sents
            # Entropy of the *policy* (not the taken action) per sentence, under the
            # sampling temperature; summed here and divided by total_sentences
            # downstream for a per-sentence mean.
            entropy_sum += float(policy_entropy(logits, temperature=temperature).squeeze(0).sum().item())

    return Episode(
        query=episode["query"],
        answer=episode["answer"],
        passages=[s for s in episode["passages"] if s],
        all_actions=all_actions,
        all_log_probs=all_log_probs,
        all_sentence_masks=all_masks,
        compressed_text=" ".join(p for p in compressed_parts if p),
        total_selected=total_selected,
        total_sentences=total_sentences,
        entropy_sum=entropy_sum,
    )


def collect_rollouts(
    compressor: torch.nn.Module,
    tokenizer: PreTrainedTokenizer,
    episodes: List[Dict[str, Any]],
    max_seq_len: int,
    device: torch.device,
    greedy: bool = False,
    temperature: float = 1.0,
) -> List[Episode]:
    return [
        rollout_episode(compressor, tokenizer, ep, max_seq_len, device, greedy, temperature)
        for ep in episodes
    ]


def batched_greedy_rollout(
    compressor: torch.nn.Module,
    tokenizer: PreTrainedTokenizer,
    episodes: List[Dict[str, Any]],
    max_seq_len: int,
    device: torch.device,
    passage_batch_size: int = 32,
    show_progress: bool = False,
) -> List[Episode]:
    """Greedy (argmax) rollout that batches passages across episodes — eval only.

    ``rollout_episode`` forwards one passage at a time (batch=1). For a large
    held-out eval set that is the dominant cost, so here every ``passage_batch_size``
    passages are tokenized and forwarded together. This is the same batching idea as
    ``_recompute_log_probs`` (the "Bug 6" update path), but no-grad + argmax instead
    of grad + log-prob-of-taken-action.

    Correctness: the encoder forward is independent per row (no cross-passage
    attention) and ``_mean_pool_sentences`` pools each real sentence the same way
    regardless of ``max_sents``, so batching does NOT change the logits of the real
    sentences. Padded sentence slots (indices ``>= num_sents`` of shorter passages)
    pool to zero vectors and are sliced off before use. Only the fields the eval
    metric reads (compressed_text / total_selected / total_sentences) are populated;
    per-step tensors are left empty since eval needs no gradient.
    """
    compressor.eval()

    # Flatten passage references (skip empty passages, mirroring rollout_episode).
    # Tokenization is deferred to per-batch so the full eval set isn't held in memory.
    flat: List[tuple] = []  # (ep_idx, sentences)
    for ep_idx, ep in enumerate(episodes):
        for sentences in ep["passages"]:
            if sentences:
                flat.append((ep_idx, sentences))

    # passage_batch_size <= 0 (e.g. -1 in config) → all passages in one forward.
    # max(.., 1) keeps range()'s step valid when this rank's shard has no passages.
    if passage_batch_size <= 0:
        passage_batch_size = max(len(flat), 1)

    n_eps = len(episodes)
    comp_parts: List[List[str]] = [[] for _ in range(n_eps)]
    selected = [0] * n_eps
    totals = [0] * n_eps

    with torch.no_grad():
        for i in tqdm(
            range(0, len(flat), passage_batch_size),
            desc="eval/rollout", unit="batch", disable=not show_progress,
        ):
            batch = flat[i:i + passage_batch_size]
            toks = [
                tokenize_passage(tokenizer, episodes[ep_idx]["query"], sents, max_seq_len)
                for ep_idx, sents in batch
            ]
            num_sents_list = [len(sents) for _, sents in batch]
            max_sents = max(num_sents_list)

            iids_b = torch.stack([t["input_ids"] for t in toks]).to(device)
            amsk_b = torch.stack([t["attention_mask"] for t in toks]).to(device)
            sids_b = torch.stack([t["sentence_ids"] for t in toks]).to(device)

            logits = compressor(iids_b, amsk_b, sids_b, max_sents)   # (bs, max_sents, 2)
            actions = logits.argmax(-1)                              # (bs, max_sents)

            for j, (ep_idx, sents) in enumerate(batch):
                ns = num_sents_list[j]
                a = actions[j, :ns]
                comp_parts[ep_idx].append(build_compressed_text(sents, a))
                selected[ep_idx] += int(a.sum().item())
                totals[ep_idx] += ns

    return [
        Episode(
            query=ep["query"],
            answer=ep["answer"],
            passages=[s for s in ep["passages"] if s],
            all_actions=[],
            all_log_probs=[],
            all_sentence_masks=[],
            compressed_text=" ".join(p for p in comp_parts[ep_idx] if p),
            total_selected=selected[ep_idx],
            total_sentences=totals[ep_idx],
        )
        for ep_idx, ep in enumerate(episodes)
    ]
