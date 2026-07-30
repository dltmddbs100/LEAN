from __future__ import annotations
import json
from typing import Dict, List, Any

import torch
import torch.nn.functional as F
from torch.utils.data import Dataset
from transformers import PreTrainedTokenizer

from src.utils.sentence_split import prepend_title


def tokenize_passage(
    tokenizer: PreTrainedTokenizer,
    query: str,
    sentences: List[str],
    max_seq_len: int = 512,
) -> Dict[str, torch.Tensor]:
    """
    Tokenizes (query, sentences) into input_ids / attention_mask / sentence_ids.
    sentence_ids[i] = j means token i belongs to sentence j; -1 = special/query token.
    Layout: [CLS] query [SEP] sent_0 tokens [SEP] sent_1 tokens [SEP] ...
    """
    cls_id = tokenizer.cls_token_id
    sep_id = tokenizer.sep_token_id
    pad_id = tokenizer.pad_token_id if tokenizer.pad_token_id is not None else 0

    query_ids = tokenizer.encode(query, add_special_tokens=False)
    input_ids = [cls_id] + query_ids + [sep_id]
    sentence_ids = [-1] * len(input_ids)

    for sent_idx, sent in enumerate(sentences):
        sent_ids = tokenizer.encode(sent, add_special_tokens=False)
        needed = len(sent_ids) + 1  # +1 for trailing [SEP]
        remaining = max_seq_len - len(input_ids) - needed
        if remaining < 0:
            sent_ids = sent_ids[:max(1, len(sent_ids) + remaining)]
        if not sent_ids:
            break
        input_ids += sent_ids + [sep_id]
        sentence_ids += [sent_idx] * len(sent_ids) + [-1]
        if len(input_ids) >= max_seq_len:
            break

    input_ids = input_ids[:max_seq_len]
    sentence_ids = sentence_ids[:max_seq_len]
    attention_mask = [1] * len(input_ids)

    pad_len = max_seq_len - len(input_ids)
    input_ids += [pad_id] * pad_len
    sentence_ids += [-1] * pad_len
    attention_mask += [0] * pad_len

    return {
        "input_ids": torch.tensor(input_ids, dtype=torch.long),
        "attention_mask": torch.tensor(attention_mask, dtype=torch.long),
        "sentence_ids": torch.tensor(sentence_ids, dtype=torch.long),
    }


def collate_fn(batch: List[Dict[str, Any]]) -> Dict[str, Any]:
    max_sents = max(item["num_sentences"] for item in batch)

    input_ids = torch.stack([item["input_ids"] for item in batch])
    attention_mask = torch.stack([item["attention_mask"] for item in batch])
    sentence_ids = torch.stack([item["sentence_ids"] for item in batch])

    labels = torch.stack([
        F.pad(item["labels"], (0, max_sents - len(item["labels"])), value=-100)
        for item in batch
    ])
    sentence_mask = torch.stack([
        F.pad(item["sentence_mask"], (0, max_sents - len(item["sentence_mask"])), value=0.0)
        for item in batch
    ])

    return {
        "input_ids": input_ids,
        "attention_mask": attention_mask,
        "sentence_ids": sentence_ids,
        "labels": labels,
        "sentence_mask": sentence_mask,
        "num_sentences": max_sents,
    }


class HotpotQASFTDataset(Dataset):
    def __init__(
        self,
        tokenizer: PreTrainedTokenizer,
        split: str = "train",
        max_seq_len: int = 512,
        data_path: str | None = None,
    ):
        self.tokenizer = tokenizer
        self.max_seq_len = max_seq_len
        if data_path is not None:
            # Pre-processed jsonl (e.g. the class-balanced train set; see data/README.md).
            # One line = one sample with the SAME schema _build_samples produces:
            # {"query": str, "sentences": List[str] (title already prepended),
            #  "labels": List[int]}. Loaded as-is, so no HF download / rebalancing.
            self.samples = self._load_samples(data_path)
        else:
            from datasets import load_dataset
            raw = load_dataset("hotpotqa/hotpot_qa", "fullwiki", split=split)
            self.samples = self._build_samples(raw)

    @staticmethod
    def _load_samples(data_path: str) -> List[Dict]:
        samples = []
        with open(data_path) as f:
            for line in f:
                line = line.strip()
                if line:
                    samples.append(json.loads(line))
        return samples

    def _build_samples(self, raw) -> List[Dict]:
        samples = []
        for item in raw:
            query = item["question"]
            supporting = set(
                zip(item["supporting_facts"]["title"], item["supporting_facts"]["sent_id"])
            )
            for title, sentences in zip(
                item["context"]["title"], item["context"]["sentences"]
            ):
                labels = [
                    1 if (title, i) in supporting else 0
                    for i in range(len(sentences))
                ]
                samples.append({
                    "query": query,
                    "sentences": prepend_title(sentences, title),
                    "labels": labels,
                })
        return samples

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, idx: int) -> Dict[str, Any]:
        s = self.samples[idx]
        tokenized = tokenize_passage(self.tokenizer, s["query"], s["sentences"], self.max_seq_len)
        labels = torch.tensor(s["labels"], dtype=torch.long)
        sentence_mask = torch.ones(len(s["labels"]), dtype=torch.float)
        return {
            **tokenized,
            "labels": labels,
            "sentence_mask": sentence_mask,
            "num_sentences": len(s["labels"]),
        }
