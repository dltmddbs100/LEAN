from __future__ import annotations
import json
from pathlib import Path
import torch
import torch.nn as nn
import torch.nn.functional as F
from transformers import AutoModel


class SentenceCompressor(nn.Module):
    """ModernBERT encoder + per-sentence keep/drop head.

    Each sentence's token hidden states are reduced to a single vector by
    **multi-head attention pooling** before the classifier: the hidden state is
    split into ``num_heads`` contiguous slices of ``hidden_size // num_heads``,
    each head has its own query scoring the tokens in its slice, a per-sentence
    softmax over those scores gives the weights, and the per-head summaries are
    concatenated and passed through a learned output projection ``out_proj``
    (Linear H→H, bias-free to match ModernBERT).

    Mean pooling is the special case where every token scores equally, so the
    queries are zero-initialized and ``out_proj`` is identity-initialized: at step
    0 the pooling is *exactly* mean pooling, and training can only specialize it.
    Adds ``num_heads`` query rows + ``H*H`` projection params (~0.59M for H=768).
    Same primitive as LooComp's multi-head attention pooling, but applied
    per-sentence in one pass (no leave-one-out).

    ``num_heads`` is a property of the trained checkpoint: it is saved by
    ``save_head`` and read back by ``from_checkpoint``, so RL never has to be told
    how the SFT checkpoint was configured.
    """

    def __init__(
        self,
        model_name: str = "answerdotai/ModernBERT-base",
        num_heads: int = 8,
    ):
        super().__init__()
        self.encoder = AutoModel.from_pretrained(model_name)
        hidden_size = self.encoder.config.hidden_size
        self.num_heads = num_heads
        self.classifier = nn.Linear(hidden_size, 2)
        self._init_pooling(hidden_size)

    def _init_pooling(self, hidden_size: int) -> None:
        h = self.num_heads
        if h < 1:
            raise ValueError(f"num_heads must be >= 1 (got {h})")
        if hidden_size % h != 0:
            raise ValueError(f"num_heads={h} must divide hidden_size={hidden_size}")
        # Per-head query over a contiguous H/h slice. Zero-init → uniform softmax →
        # each head = slice mean; the concat of slices is the full mean vector.
        self.attn_query = nn.Parameter(torch.zeros(h, hidden_size // h))
        # bias-free to match ModernBERT (all linear biases disabled); identity
        # weight init → with zero queries the concat of slice-means passes through
        # unchanged, so step 0 is exactly mean pooling.
        self.out_proj = nn.Linear(hidden_size, hidden_size, bias=False)
        nn.init.eye_(self.out_proj.weight)

    # ---- checkpoint I/O (RL-compatible head format, pooling-aware) ----
    def save_head(self, path) -> None:
        """Save the task head next to the encoder (which is saved separately).

        The classifier goes to ``classifier.pt``, the pooling parameters to
        ``pooling_head.pt``, and the head count to ``pooling_config.json`` so a
        checkpoint is self-describing and ``from_checkpoint`` needs no arguments.
        """
        path = Path(path)
        torch.save(self.classifier.state_dict(), path / "classifier.pt")
        (path / "pooling_config.json").write_text(
            json.dumps({"pooling": "attention", "num_heads": self.num_heads})
        )
        torch.save(
            {
                "attn_query": self.attn_query.detach().cpu(),
                "out_proj.weight": self.out_proj.weight.detach().cpu(),
            },
            path / "pooling_head.pt",
        )

    @classmethod
    def from_checkpoint(cls, path, **encoder_kwargs) -> "SentenceCompressor":
        """Reconstruct from a saved checkpoint (encoder dir + head files).

        The head count is read from ``pooling_config.json``, so RL never has to be
        told how the SFT checkpoint was configured. ``encoder_kwargs`` (e.g.
        ``torch_dtype``, ``attn_implementation``) are forwarded to
        ``AutoModel.from_pretrained``.
        """
        path = Path(path)
        model = cls.__new__(cls)
        nn.Module.__init__(model)
        model.encoder = AutoModel.from_pretrained(path, **encoder_kwargs)
        hidden_size = model.encoder.config.hidden_size
        cfg_path = path / "pooling_config.json"
        cfg = json.loads(cfg_path.read_text()) if cfg_path.exists() else {}
        model.num_heads = cfg.get("num_heads", 1)
        model.classifier = nn.Linear(hidden_size, 2)
        clf = path / "classifier.pt"
        if clf.exists():
            model.classifier.load_state_dict(torch.load(clf, map_location="cpu"))
        model._init_pooling(hidden_size)
        ph = path / "pooling_head.pt"
        if ph.exists():
            sd = torch.load(ph, map_location="cpu")
            model.attn_query.data.copy_(sd["attn_query"])
            model.out_proj.weight.data.copy_(sd["out_proj.weight"])
        return model

    def _attention_pool_sentences(
        self,
        hidden_states: torch.Tensor,    # (B, L, H)
        sentence_ids: torch.Tensor,      # (B, L)
        num_sentences: int,
    ) -> torch.Tensor:                   # (B, num_sentences, H)
        # Multi-head: split H into `num_heads` contiguous slices, score each head
        # over its own slice, per-sentence softmax over tokens, concat the head
        # summaries, then a learned output projection. Same fp32-softmax contract
        # as the single-head path. q=0 + identity out_proj ⇒ exactly mean at init.
        B, L, H = hidden_states.shape
        h = self.num_heads
        hd = H // h
        hs_heads = hidden_states.view(B, L, h, hd)                       # (B, L, h, hd)
        q = self.attn_query.to(hidden_states.dtype)                      # (h, hd)
        scores_all = (hs_heads * q).sum(-1).float() / (hd ** 0.5)        # (B, L, h)
        sent_reprs = []
        for sent_idx in range(num_sentences):
            mask = (sentence_ids == sent_idx).unsqueeze(-1)             # (B, L, 1)
            scores = scores_all.masked_fill(~mask, float("-inf"))       # (B, L, h)
            weights = scores.softmax(dim=1)                             # (B, L, h)
            weights = torch.nan_to_num(weights, nan=0.0)
            pooled = (weights.unsqueeze(-1) * hs_heads).sum(dim=1)      # (B, h, hd)
            sent_reprs.append(pooled.reshape(B, H))                     # concat heads
        sent = torch.stack(sent_reprs, dim=1)                           # (B, num_sents, H)
        return self.out_proj(sent.to(self.out_proj.weight.dtype))

    def forward(
        self,
        input_ids: torch.Tensor,        # (B, L)
        attention_mask: torch.Tensor,   # (B, L)
        sentence_ids: torch.Tensor,     # (B, L)
        num_sentences: int,
    ) -> torch.Tensor:                  # (B, num_sentences, 2)
        hidden_states = self.encoder(
            input_ids=input_ids,
            attention_mask=attention_mask,
        ).last_hidden_state              # (B, L, H)
        sent_reprs = self._attention_pool_sentences(hidden_states, sentence_ids, num_sentences)
        return self.classifier(sent_reprs)  # (B, num_sents, 2)

    def get_log_probs_and_entropy(
        self,
        input_ids: torch.Tensor,
        attention_mask: torch.Tensor,
        sentence_ids: torch.Tensor,
        num_sentences: int,
        actions: torch.Tensor,          # (B, num_sents) — 0 or 1
        temperature: float = 1.0,
    ) -> tuple[torch.Tensor, torch.Tensor]:  # log π(a|s), H[π(·|s)] — both (B, num_sents)
        """Single forward → both the taken-action log-prob and the policy entropy.

        Entropy is needed (with gradient) for the entropy-bonus regularizer. It's
        the Categorical(2) entropy of the keep/drop policy, computed under the SAME
        `temperature` used at sampling — identical to ``rollout.policy_entropy`` —
        so the bonus regularizes the very distribution actions are drawn from. Both
        outputs share one encoder forward to avoid a second pass.
        """
        logits = self.forward(input_ids, attention_mask, sentence_ids, num_sentences)
        log_probs_all = F.log_softmax(logits / temperature, dim=-1)  # (B, num_sents, 2)
        log_probs = log_probs_all.gather(-1, actions.unsqueeze(-1)).squeeze(-1)
        entropy = -(log_probs_all.exp() * log_probs_all).sum(dim=-1)  # (B, num_sents)
        return log_probs, entropy
