from __future__ import annotations
import json
from typing import Dict, List, Any
from torch.utils.data import Dataset

from src.utils.sentence_split import prepend_title


class HotpotQARLDataset(Dataset):
    """Episode-level: one episode = one question + all context passages."""
    def __init__(self, split: str = "train"):
        from datasets import load_dataset
        raw = load_dataset("hotpotqa/hotpot_qa", "fullwiki", split=split)
        self.episodes = [
            {
                "query": item["question"],
                "answer": item["answer"],
                "passages": [
                    prepend_title(sents, title)
                    for sents, title in zip(
                        item["context"]["sentences"], item["context"]["title"]
                    )
                ],
            }
            for item in raw
        ]

    def __len__(self) -> int:
        return len(self.episodes)

    def __getitem__(self, idx: int) -> Dict[str, Any]:
        return self.episodes[idx]


class RetrievedRLEvalDataset(Dataset):
    """Episode-level eval set built from a pre-retrieved JSONL file.

    Each line is one example with a ``ctxs`` list of retrieved passages already
    sorted by retriever score (descending). The top ``top_k`` ctx ``text``s are
    taken, each split into sentences, and exposed as one episode's ``passages`` —
    the same ``{query, answer, passages}`` shape the rollout consumes for
    HotpotQARLDataset. Unlike that gold-context dataset, this measures the policy
    on the *retrieval distribution it actually sees at inference time*, and the
    ``top_k`` knob lets eval mirror different retrieval budgets (the metrics are
    tagged ``top{k}_...`` accordingly by the training loop).

    ``num_samples`` (-1 = all) limits how many lines are parsed; slicing happens
    BEFORE sentence-splitting so a small eval pass doesn't pay to split the whole
    file through spaCy.
    """

    def __init__(self, path: str, top_k: int, num_samples: int = -1):
        from src.utils.sentence_split import split_sentences

        self.episodes: List[Dict[str, Any]] = []
        with open(path) as f:
            for line in f:
                if num_samples >= 0 and len(self.episodes) >= num_samples:
                    break
                line = line.strip()
                if not line:
                    continue
                item = json.loads(line)
                ctxs = item["ctxs"][:top_k]
                passages = [
                    prepend_title(split_sentences(c["text"]), c.get("title", ""))
                    for c in ctxs
                ]
                passages = [p for p in passages if p]
                self.episodes.append(
                    {
                        "query": item["question"],
                        # Use the list of accepted golds when present (ems/token_f1
                        # reduce with max over the list); fall back to the single
                        # answer string otherwise.
                        "answer": item.get("answers") or item["answer"],
                        "passages": passages,
                    }
                )

    def __len__(self) -> int:
        return len(self.episodes)

    def __getitem__(self, idx: int) -> Dict[str, Any]:
        return self.episodes[idx]


def load_presplit_episodes(path: str, num_samples: int = -1) -> List[Dict[str, Any]]:
    """Fast, spaCy-free loader for a pre-split eval JSONL.

    Each line is already in the final ``{query, answer, passages}`` episode shape
    produced offline (see ``data/README.md``), where ``passages`` is a list of
    sentence-lists with the title already folded into each passage's first
    sentence. This is a drop-in replacement for
    ``RetrievedRLEvalDataset(path, top_k=k).episodes``: the expensive per-ctx
    sentence splitting (the init bottleneck) was done once ahead of time and the
    top-k slice baked into the file, so eval init here is just a JSON parse —
    no spaCy, no ``top_k`` knob (it's implicit in which ``dev_presplit_top{k}``
    file you point at).

    ``num_samples`` (-1 = all) caps how many lines are read, stopping early so a
    small eval pass doesn't read the whole file.
    """
    episodes: List[Dict[str, Any]] = []
    with open(path) as f:
        for line in f:
            if num_samples >= 0 and len(episodes) >= num_samples:
                break
            line = line.strip()
            if not line:
                continue
            item = json.loads(line)
            episodes.append(
                {
                    "query": item["query"],
                    "answer": item["answer"],
                    "passages": item["passages"],
                }
            )
    return episodes
