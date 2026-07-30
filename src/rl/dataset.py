from __future__ import annotations
import json
from typing import Dict, List, Any
from torch.utils.data import Dataset

from src.utils.text import prepend_title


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


def load_presplit_episodes(path: str, num_samples: int = -1) -> List[Dict[str, Any]]:
    """Loader for a pre-split episode JSONL.

    Each line is already in the final ``{query, answer, passages}`` episode shape
    produced offline (see ``data/README.md``), where ``passages`` is a list of
    sentence-lists with the title already folded into each passage's first
    sentence. Sentence-splitting every passage at load time is the init bottleneck
    at this corpus size, so it is done once ahead of time and the top-k retrieval
    slice baked into the file; loading here is just a JSON parse. The retrieval
    budget k is implicit in which file you point at.

    ``num_samples`` (-1 = all) caps how many lines are read, stopping early so a
    small pass doesn't read the whole file.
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
