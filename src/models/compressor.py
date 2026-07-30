from __future__ import annotations
import json
from pathlib import Path
import torch
import torch.nn as nn
import torch.nn.functional as F
from transformers import AutoModel


class SentenceCompressor(nn.Module):
    """ModernBERT encoder + per-sentence keep/drop head.

    ``pooling`` selects how each sentence's token hidden states are reduced to a
    single vector before the classifier:
      - ``"mean"`` (default): uniform average over the sentence's content tokens.
      - ``"attention"``: learned, saliency-weighted average. ``num_heads`` query
        heads score each token; per-head softmax over the sentence's tokens gives
        the weights. Mean is the special case where every score is equal, so the
        query is zero-initialized → at step 0 attention pooling is *identical* to
        mean, and training can only specialize it (downside ≈ 0 vs mean).
          * ``num_heads == 1`` (default): a single query vector over the full
            hidden state, no output projection. Adds ``hidden_size`` params
            (~768 for ModernBERT-base). Byte-identical to the legacy format.
          * ``num_heads > 1``: multi-head pooling. The hidden state is split into
            ``num_heads`` contiguous slices of ``hidden_size // num_heads``; each
            head has its own query over its slice; per-head summaries are
            concatenated and passed through a learned output projection
            ``out_proj`` (Linear H→H, identity-initialized so that with zero
            queries the concat of slice-means equals the full mean vector and
            ``out_proj`` is identity → step 0 is *still* exactly mean pooling).
            Adds ``num_heads`` query rows + ``H*H + H`` projection params
            (~0.59M for H=768). Same primitive as LooComp's multi-head attention
            pooling, but applied per-sentence in one pass (no leave-one-out).

    Pooling (type + ``num_heads``) is a property of the trained checkpoint: it is
    saved by ``save_head`` and auto-detected by ``from_checkpoint``, so downstream
    (RL/eval) need not be told which pooling a checkpoint used.
    """

    def __init__(
        self,
        model_name: str = "answerdotai/ModernBERT-base",
        pooling: str = "mean",
        num_heads: int = 1,
    ):
        super().__init__()
        self.encoder = AutoModel.from_pretrained(model_name)
        hidden_size = self.encoder.config.hidden_size
        self.pooling = pooling
        self.num_heads = num_heads
        self.classifier = nn.Linear(hidden_size, 2)
        self._init_pooling(hidden_size)

    def _init_pooling(self, hidden_size: int) -> None:
        if self.pooling not in ("mean", "attention"):
            raise ValueError(f"Unknown pooling '{self.pooling}' (use 'mean' or 'attention')")
        if self.pooling != "attention":
            return
        h = getattr(self, "num_heads", 1)
        if h < 1:
            raise ValueError(f"num_heads must be >= 1 (got {h})")
        if hidden_size % h != 0:
            raise ValueError(f"num_heads={h} must divide hidden_size={hidden_size}")
        self.num_heads = h
        if h == 1:
            # Zero-init so softmax starts uniform → pooling == mean at step 0.
            self.attn_query = nn.Parameter(torch.zeros(hidden_size))
        else:
            # Per-head query over a contiguous H/h slice. Zero-init → uniform
            # softmax → each head = slice mean; concat of slices = full mean
            # vector. out_proj identity-init → step 0 is exactly mean pooling.
            self.attn_query = nn.Parameter(torch.zeros(h, hidden_size // h))
            # bias-free to match ModernBERT (all linear biases disabled); identity
            # weight init → with zero queries the concat of slice-means passes
            # through unchanged, so step 0 is exactly mean pooling.
            self.out_proj = nn.Linear(hidden_size, hidden_size, bias=False)
            nn.init.eye_(self.out_proj.weight)

    # ---- checkpoint I/O (RL-compatible head format, pooling-aware) ----
    def save_head(self, path) -> None:
        """Save the task head next to the encoder (which is saved separately).

        ``classifier.pt`` keeps its standalone format for backward compat; the
        pooling type goes in ``pooling_config.json`` and any pooling params in
        ``pooling_head.pt``. For mean pooling no ``pooling_head.pt`` is written,
        so mean checkpoints are byte-identical to the old format aside from a
        harmless ``pooling_config.json``.
        """
        path = Path(path)
        torch.save(self.classifier.state_dict(), path / "classifier.pt")
        cfg = {"pooling": self.pooling}
        if self.pooling == "attention":
            cfg["num_heads"] = getattr(self, "num_heads", 1)
        (path / "pooling_config.json").write_text(json.dumps(cfg))
        if self.pooling == "attention":
            head = {"attn_query": self.attn_query.detach().cpu()}
            if getattr(self, "num_heads", 1) > 1:
                head["out_proj.weight"] = self.out_proj.weight.detach().cpu()
            torch.save(head, path / "pooling_head.pt")

    @classmethod
    def from_checkpoint(cls, path, pooling: str | None = None, **encoder_kwargs) -> "SentenceCompressor":
        """Reconstruct from a saved checkpoint (encoder dir + head files).

        ``pooling`` is read from ``pooling_config.json`` when present (default
        ``"mean"`` for legacy checkpoints), or can be forced via the argument.
        ``encoder_kwargs`` (e.g. ``torch_dtype``, ``attn_implementation``) are
        forwarded to ``AutoModel.from_pretrained``.
        """
        path = Path(path)
        model = cls.__new__(cls)
        nn.Module.__init__(model)
        model.encoder = AutoModel.from_pretrained(path, **encoder_kwargs)
        hidden_size = model.encoder.config.hidden_size
        cfg_path = path / "pooling_config.json"
        cfg = json.loads(cfg_path.read_text()) if cfg_path.exists() else {}
        if pooling is None:
            pooling = cfg.get("pooling", "mean")
        model.pooling = pooling
        # num_heads is a property of the checkpoint (legacy attention ckpts and
        # mean ckpts have no key → 1); ignored for mean pooling.
        model.num_heads = cfg.get("num_heads", 1)
        model.classifier = nn.Linear(hidden_size, 2)
        clf = path / "classifier.pt"
        if clf.exists():
            model.classifier.load_state_dict(torch.load(clf, map_location="cpu"))
        model._init_pooling(hidden_size)
        if model.pooling == "attention":
            ph = path / "pooling_head.pt"
            if ph.exists():
                sd = torch.load(ph, map_location="cpu")
                model.attn_query.data.copy_(sd["attn_query"])
                if getattr(model, "num_heads", 1) > 1:
                    model.out_proj.weight.data.copy_(sd["out_proj.weight"])
        return model

    def _mean_pool_sentences(
        self,
        hidden_states: torch.Tensor,    # (B, L, H)
        sentence_ids: torch.Tensor,      # (B, L) — -1 for non-sentence tokens
        num_sentences: int,
    ) -> torch.Tensor:                   # (B, num_sentences, H)
        sent_reprs = []
        for sent_idx in range(num_sentences):
            mask = (sentence_ids == sent_idx).unsqueeze(-1).float()  # (B, L, 1)
            pooled = (hidden_states * mask).sum(dim=1) / (mask.sum(dim=1) + 1e-8)  # (B, H)
            sent_reprs.append(pooled)
        return torch.stack(sent_reprs, dim=1)  # (B, num_sents, H)

    def _attention_pool_sentences(
        self,
        hidden_states: torch.Tensor,    # (B, L, H)
        sentence_ids: torch.Tensor,      # (B, L) — -1 for non-sentence tokens
        num_sentences: int,
    ) -> torch.Tensor:                   # (B, num_sentences, H)
        if getattr(self, "num_heads", 1) > 1:
            return self._mh_attention_pool_sentences(hidden_states, sentence_ids, num_sentences)
        # Token scores q·h_i / sqrt(H); softmax is taken per sentence (over its
        # own tokens only) via masking. q=0 ⇒ uniform softmax ⇒ exactly the mean.
        q = self.attn_query.to(hidden_states.dtype)
        # Score in the hidden dtype (avoids a bf16×fp32 matmul), but take softmax
        # in fp32 so the fp32 weights promote the pooled vector to fp32 — same
        # contract as _mean_pool_sentences' fp32 mask, which an fp32 classifier
        # relies on under the eval harness's bf16 encoder.
        scores_all = (hidden_states * q).sum(-1).float() / (hidden_states.size(-1) ** 0.5)  # (B, L)
        sent_reprs = []
        for sent_idx in range(num_sentences):
            mask = sentence_ids == sent_idx                              # (B, L)
            scores = scores_all.masked_fill(~mask, float("-inf"))        # (B, L)
            weights = scores.softmax(dim=1).unsqueeze(-1)                # (B, L, 1)
            # Rows whose sentence is absent (padded) are all -inf → softmax NaN;
            # zero them so the pooled vector is 0, matching mean pooling's empty
            # case. These slots are masked out downstream (labels == -100).
            weights = torch.nan_to_num(weights, nan=0.0)
            pooled = (hidden_states * weights).sum(dim=1)                # (B, H)
            sent_reprs.append(pooled)
        return torch.stack(sent_reprs, dim=1)  # (B, num_sents, H)

    def _mh_attention_pool_sentences(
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
        if getattr(self, "pooling", "mean") == "attention":
            sent_reprs = self._attention_pool_sentences(hidden_states, sentence_ids, num_sentences)
        else:
            sent_reprs = self._mean_pool_sentences(hidden_states, sentence_ids, num_sentences)
        return self.classifier(sent_reprs)  # (B, num_sents, 2)

    def get_log_probs(
        self,
        input_ids: torch.Tensor,
        attention_mask: torch.Tensor,
        sentence_ids: torch.Tensor,
        num_sentences: int,
        actions: torch.Tensor,          # (B, num_sents) — 0 or 1
        temperature: float = 1.0,
    ) -> torch.Tensor:                  # (B, num_sents) — log π(a|s)
        # Temper with the SAME factor used at sampling time so the loss is the
        # log-prob of the action under the policy it was actually drawn from —
        # keeps the REINFORCE/RLOO gradient on-policy. temperature=1.0 is a no-op.
        logits = self.forward(input_ids, attention_mask, sentence_ids, num_sentences)
        log_probs = F.log_softmax(logits / temperature, dim=-1)   # (B, num_sents, 2)
        return log_probs.gather(-1, actions.unsqueeze(-1)).squeeze(-1)  # (B, num_sents)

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
