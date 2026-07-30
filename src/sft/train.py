#!/usr/bin/env python3
"""SFT warm-start training for SentenceCompressor via HuggingFace Trainer."""
from __future__ import annotations
import argparse
import os
from pathlib import Path
from tqdm import tqdm
from setproctitle import setproctitle

# Fast tokenizers use rayon internally; forked DataLoader workers cannot
# reinitialize the rayon thread pool, causing a panic. Disable parallelism.
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")

import torch
import torch.nn.functional as F
import yaml
from torch.utils.data import DataLoader
from transformers import AutoTokenizer, Trainer, TrainingArguments

from src.models.compressor import SentenceCompressor
from src.sft.dataset import HotpotQASFTDataset, collate_fn


def compute_class_weights(dataset: HotpotQASFTDataset) -> torch.Tensor:
    """Sentence-level inverse-frequency weights from the ACTUAL train samples.

    The loss is per-sentence (see compute_loss), so weights are computed over
    sentences — NOT passages. Because they are derived from `dataset.samples`
    (which may already be the passage-balanced jsonl), they reflect that set's
    *residual* sentence-level imbalance and do not double-correct: a 1:1
    passage-balanced set still leaves ~5-6:1 negative:positive at the sentence
    level, and these weights neutralize exactly that remainder.
    """
    n_pos = sum(sum(s["labels"]) for s in dataset.samples)
    n_total = sum(len(s["labels"]) for s in dataset.samples)
    n_neg = n_total - n_pos
    w_neg = n_total / (2 * n_neg) if n_neg > 0 else 1.0
    w_pos = n_total / (2 * n_pos) if n_pos > 0 else 1.0
    return torch.tensor([w_neg, w_pos], dtype=torch.float)


class SFTTrainer(Trainer):
    """Trainer subclass for SentenceCompressor with custom loss and evaluation."""

    def __init__(self, class_weights: torch.Tensor, label_smoothing: float = 0.0, **kwargs):
        super().__init__(**kwargs)
        self.class_weights = class_weights
        self.label_smoothing = label_smoothing
        self._best_f1 = 0.0
        self.tokenizer = self.processing_class

    def _save(self, output_dir: str | None = None, state_dict=None):
        """Write every checkpoint in the RL/eval-compatible split format.

        HF Trainer's default `_save` bundles the whole module into a single
        `model.safetensors` (encoder.* + classifier.* + attn_query/out_proj),
        with no `config.json` or split head files — which `from_checkpoint`
        cannot load. We instead mirror the best-save path so any periodic
        `checkpoint-{step}` is loadable exactly like `best/`: encoder dir +
        classifier.pt + pooling_head.pt + pooling_config.json + tokenizer.
        """
        output_dir = output_dir if output_dir is not None else self.args.output_dir
        Path(output_dir).mkdir(parents=True, exist_ok=True)
        m = self.model.module if hasattr(self.model, "module") else self.model
        m.encoder.save_pretrained(output_dir)
        m.save_head(output_dir)  # classifier + pooling (attn_query/out_proj) + pooling_config.json
        if self.tokenizer is not None:
            self.tokenizer.save_pretrained(output_dir)
        torch.save(self.args, os.path.join(output_dir, "training_args.bin"))

    def compute_loss(self, model, inputs, return_outputs=False, **kwargs):
        labels = inputs.pop("labels")
        inputs.pop("sentence_mask", None)
        num_sentences = inputs.pop("num_sentences")

        logits = model(
            inputs["input_ids"],
            inputs["attention_mask"],
            inputs["sentence_ids"],
            num_sentences,
        )

        # Per-sentence weighted CE. `class_weights` are computed on the actual
        # train set (balanced or not), handling the residual sentence-level
        # imbalance that passage-level balancing leaves behind. label_smoothing
        # caps the target confidence (optimal keep/drop prob ~1-eps/2 for 2
        # classes), bounding logit saturation so the SFT-warm-started policy keeps
        # residual entropy for RL exploration. Train-only; eval CE stays hard.
        weights = self.class_weights.to(logits.device)
        loss = F.cross_entropy(
            logits.view(-1, 2), labels.view(-1),
            ignore_index=-100, weight=weights,
            label_smoothing=self.label_smoothing,
        )
        return (loss, logits) if return_outputs else loss

    def evaluate(self, eval_dataset=None, ignore_keys=None, metric_key_prefix="eval"):
        dataset = eval_dataset if eval_dataset is not None else self.eval_dataset
        loader = DataLoader(
            dataset,
            batch_size=self.args.per_device_eval_batch_size * 2,
            collate_fn=self.data_collator,
            num_workers=4,
        )

        model = self.model
        model.eval()
        device = self.args.device

        total_loss = 0.0
        tp = fp = fn = 0

        with torch.no_grad():
            for batch in tqdm(loader, desc="Evaluating", disable=self.args.process_index != 0):
                batch = {
                    k: v.to(device) if isinstance(v, torch.Tensor) else v
                    for k, v in batch.items()
                }
                logits = model(
                    batch["input_ids"], batch["attention_mask"],
                    batch["sentence_ids"], batch["num_sentences"],
                )
                loss = F.cross_entropy(
                    logits.view(-1, 2), batch["labels"].view(-1), ignore_index=-100
                )
                total_loss += loss.item()

                preds = logits.argmax(-1)
                valid = batch["labels"] != -100
                labels = batch["labels"]
                tp += ((preds == 1) & (labels == 1) & valid).sum().item()
                fp += ((preds == 1) & (labels == 0) & valid).sum().item()
                fn += ((preds == 0) & (labels == 1) & valid).sum().item()

        precision = tp / (tp + fp + 1e-8)
        recall = tp / (tp + fn + 1e-8)
        f1 = 2 * precision * recall / (precision + recall + 1e-8)

        metrics = {
            f"{metric_key_prefix}_loss": total_loss / max(len(loader), 1),
            f"{metric_key_prefix}_precision": precision,
            f"{metric_key_prefix}_recall": recall,
            f"{metric_key_prefix}_f1": f1,
        }

        self.log(metrics)
        self.control = self.callback_handler.on_evaluate(
            self.args, self.state, self.control, metrics=metrics
        )

        # Save best model in RL-compatible format (main process only). Reuses
        # _save, so best/ and the periodic checkpoint-{step} dirs share one
        # writer (no format drift).
        if self.args.process_index == 0 and f1 > self._best_f1:
            self._best_f1 = f1
            self._save(str(Path(self.args.output_dir) / "best"))

        return metrics


def train(config: dict):
    tokenizer = AutoTokenizer.from_pretrained(config["model_name"])
    model = SentenceCompressor(
        config["model_name"],
        pooling=config.get("pooling", "mean"),
        num_heads=config.get("pooling_num_heads", 1),
    )

    train_dataset = HotpotQASFTDataset(
        tokenizer, split="train", max_seq_len=config["max_seq_len"],
        data_path=config.get("train_data_path"),
    )
    # Held-out eval is opt-in: eval_steps=0 (the shipped default) skips building the
    # validation set entirely, so SFT runs on the train jsonl alone with no HuggingFace
    # download. Set eval_steps>0 to evaluate against hotpot_qa fullwiki `validation`
    # every N steps; that path also writes the best-F1 checkpoint to `best/`.
    eval_steps = config.get("eval_steps", 0)
    val_dataset = (
        HotpotQASFTDataset(
            tokenizer, split="validation", max_seq_len=config["max_seq_len"]
        )
        if eval_steps > 0
        else None
    )

    # Computed on the loaded train set, so a balanced jsonl yields milder weights
    # (its residual sentence-level imbalance) rather than the raw 16.2:1.
    class_weights = compute_class_weights(train_dataset)

    output_dir = Path(config["output_dir"])
    output_dir.mkdir(parents=True, exist_ok=True)

    mixed = config.get("mixed_precision", "bf16")
    training_args = TrainingArguments(
        output_dir=str(output_dir),
        num_train_epochs=config["epochs"],
        per_device_train_batch_size=config["batch_size"],
        per_device_eval_batch_size=config["batch_size"],
        learning_rate=config["learning_rate"],
        weight_decay=config.get("weight_decay", 0.01),
        warmup_ratio=config.get("warmup_ratio", 0.1),  # noqa: deprecated but still functional until v5.2
        lr_scheduler_type="cosine",
        bf16=(mixed == "bf16"),
        fp16=(mixed == "fp16"),
        eval_strategy="steps" if eval_steps > 0 else "no",
        eval_steps=eval_steps if eval_steps > 0 else None,
        save_strategy="steps",
        save_steps=config.get("save_steps", 500),
        save_total_limit=config.get("save_total_limit", 3),
        save_only_model=config.get("save_only_model", True),
        dataloader_num_workers=16,
        seed=config.get("seed", 42),
        max_grad_norm=config.get("gradient_clip", 1.0),
        logging_steps=config.get("logging_steps", 10),
        report_to=config.get("report_to", "wandb"),
        run_name=config.get("run_name", f"sft-{Path(config['model_name']).name}"),
        remove_unused_columns=False,
    )

    trainer = SFTTrainer(
        class_weights=class_weights,
        label_smoothing=config.get("label_smoothing", 0.0),
        model=model,
        args=training_args,
        train_dataset=train_dataset,
        eval_dataset=val_dataset,
        data_collator=collate_fn,
        processing_class=tokenizer,
    )

    trainer.train()

    if training_args.process_index == 0:
        if eval_steps > 0:
            print(f"SFT done. Best val F1: {trainer._best_f1:.4f}")
        else:
            print(f"SFT done (eval disabled). Checkpoints in {output_dir}")


if __name__ == "__main__":
    setproctitle("lean-sft")
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", required=True)
    args = parser.parse_args()
    with open(args.config) as f:
        config = yaml.safe_load(f)
    train(config)
