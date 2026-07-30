# LEAN — Query-Aware Extractive Context Compression

Training code for a sentence-level extractive context compressor for
retrieval-augmented generation. Given a question and its retrieved passages, the model
makes an independent keep/drop decision per sentence; the kept sentences, concatenated
in their original order, become the context handed to a frozen reader LLM.

Training has two stages:

1. **SFT** — a ModernBERT encoder with a per-sentence keep/drop head is trained on
   HotpotQA supporting-fact labels (binary cross-entropy per sentence).
2. **RL** — the SFT policy is fine-tuned with RLOO against a frozen
   Llama-3.1-8B-Instruct reader, optimizing answer quality against compression rate
   directly. Supporting-fact labels are not used here; the only signal is what the
   reader can still answer from the compressed context.

Each stage runs from a single shell script.

---

## Requirements

- Python 3.11, CUDA 12.4
- **4 GPUs.** SFT uses all 4. RL uses 3 for the policy and 1 for the reader server.
- ~20 GB disk for checkpoints; the reader weights are pulled from HuggingFace.

Two environments are needed because vLLM pins `numpy<2.3`, which conflicts with the
SFT environment.

```bash
# --- SFT environment ---
conda create -n lean-sft python=3.11 -y && conda activate lean-sft
pip install torch==2.6.0 --index-url https://download.pytorch.org/whl/cu124
pip install -r requirements-sft.txt
python -m spacy download en_core_web_sm

# --- RL environment ---
conda create -n lean-rl python=3.11 -y && conda activate lean-rl
pip install torch==2.6.0 --index-url https://download.pytorch.org/whl/cu124
pip install -r requirements-rl.txt
python -m spacy download en_core_web_sm
```

`environment-sft.yml` / `environment-rl.yml` are conda equivalents.

The reader is a gated model, so authenticate before running RL:

```bash
huggingface-cli login   # needs access to meta-llama/Llama-3.1-8B-Instruct
```

Logging goes to Weights & Biases by default (project `LEAN`). Set `report_to: none` in
either config to disable it.

---

## Running

### Stage 1 — SFT

```bash
conda activate lean-sft
bash scripts/run_sft.sh                        # configs/sft_config.yaml
```

Writes `outputs/checkpoints/lean-base-sft/checkpoint-{N}/`. On the full train set
(361,788 passages, 4 GPUs × per-device batch 128 = effective 512), one epoch is **707
steps**, so the final checkpoint is `checkpoint-707`.

Held-out evaluation is off by default (`eval_steps: 0`) since no validation split is
bundled. Set `eval_steps > 0` to evaluate against HuggingFace `hotpot_qa` (fullwiki)
`validation` every N steps; that path also writes a best-F1 checkpoint to `best/`.

### Stage 2 — RL

Point `model_path` in `configs/rl_config.yaml` at the checkpoint stage 1 produced (it
ships pointing at `checkpoint-707`, the full-data reference run — with the bundled data
sample the step count differs), then:

```bash
conda activate lean-rl
bash scripts/run_rl.sh                         # configs/rl_config.yaml
```

`run_rl.sh` owns the whole run: it starts the vLLM reader server on `reader_gpu`, polls
`/health` until the model is loaded, launches distributed training across
`TRAIN_DEVICE`, and tears the server down on exit. The reader deliberately runs as a
separate HTTP service rather than in-process — it then carries no `torch.distributed`
state and cannot deadlock against the accelerate process group.

The final policy is written to `outputs/checkpoints/lean-base-rl/last/`.

### GPU layout

Defaults assume GPUs 0–3. Override per stage:

```bash
DEVICE=0,1 bash scripts/run_sft.sh             # SFT on 2 GPUs
TRAIN_DEVICE=0,1 bash scripts/run_rl.sh        # RL policy on 2 GPUs
```

The reader's GPU comes from `reader_gpu` in `configs/rl_config.yaml`, not from an
environment variable. Note that changing the SFT GPU count changes the effective batch
and hence the step count; scale `batch_size` to keep the effective batch at 512.

---

## Method

### Model

`SentenceCompressor` (`src/models/compressor.py`) is a ModernBERT encoder plus a
per-sentence binary head. A `(query, sentences)` pair is packed into one sequence as
`[CLS] query [SEP] sent_0 [SEP] sent_1 [SEP] ...`, so every sentence is scored **in the
context of the query and of its neighbours** in a single forward pass. A parallel
`sentence_ids` tensor records which sentence each token belongs to.

Token states are reduced per sentence by **multi-head attention pooling** (8 heads):
the hidden state is split into contiguous per-head slices, each head has a learned query
scoring its slice's tokens, and per-head softmax-weighted summaries are concatenated and
passed through an output projection. Both the queries (zero-init) and the projection
(identity-init) are initialized so that **at step 0 the pooling is exactly mean pooling**
— it can only specialize from there. Pooling type and head count are saved with the
checkpoint and auto-detected on load, so RL never needs to be told which pooling the SFT
checkpoint used.

### Stage 1: SFT

Per-sentence cross-entropy against HotpotQA supporting-fact labels, with
inverse-frequency class weights computed on the loaded train set and label smoothing
0.1. The smoothing is not cosmetic: it caps logit saturation, and a saturated policy
enters RL with collapsed entropy and no exploration.

### Stage 2: RL

Each **episode** is one question plus its retrieved passages. The policy samples a
keep/drop action per sentence at temperature 3.0 (softening post-SFT logits for
exploration); kept sentences are joined into the compressed context, which the reader
answers from. The reward is

```
reward = f1 + em_coef · em − λ · (kept / total) · gate,        gate = f1²
```

with `em_coef = 1.0` and `λ = 1.0`. The `gate` term is the key detail. Ungated, the
trade-off between quality and length is linear, and once F1 saturates the policy's best
move is to drop everything. Multiplying the compression penalty by `f1²` means
compression is only rewarded to the extent the answer survives — forgiving at mid F1,
and it only bites once quality is genuinely high.

Advantages come from **RLOO**: 8 independent rollouts per query, each scored against the
mean reward of the *other* 7. That per-query baseline cancels question difficulty, which
otherwise dominates the variance since some questions are simply unanswerable from the
retrieved context. With `rollout_batch_size: 16`, a step is 16 × 8 = 128 rollouts.

Learning rate follows a cosine schedule with 5% warmup. Under a constant LR the policy
peaks mid-training and then degrades as entropy and within-group reward std collapse;
decaying the LR lets it settle at that optimum instead.

Training data is the **retrieved** distribution, not gold context — the answer is present
in only ~50–60% of episodes, matching inference. Episodes the reader can already answer
with no context at all are filtered out, since their reward is flat with respect to
compression and they bias the policy toward over-compression. See `data/README.md`.

---

## Layout

```
configs/           sft_config.yaml, rl_config.yaml — every hyperparameter, commented
scripts/           run_sft.sh, run_rl.sh — one script per stage
src/models/        SentenceCompressor: encoder + pooling + keep/drop head
src/sft/           SFT dataset, tokenization/packing, HF Trainer subclass
src/rl/            episodes, rollout, reward, RLOO/REINFORCE, training loop
src/utils/         sentence splitting, vLLM reader client, SQuAD-style EM/F1
data/              samples of both training files (see data/README.md)
```

`src/utils/qa_metrics.py` reproduces the SQuAD-style `normalize_answer` and EM/F1
scorers from [FiD](https://github.com/facebookresearch/FiD) verbatim, so reported
numbers are directly comparable to that line of work.

## Scope

This repository contains the **training** pipeline only. Retrieval and index
construction, the offline context-dependence filtering, and end-to-end evaluation
against baseline compressors are separate and not included; the bundled data files are
the output of those preprocessing steps.

## License

MIT — see `LICENSE`.
