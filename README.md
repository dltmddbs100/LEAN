# LEAN — Query-Aware Extractive Context Compression

Training code for a sentence-level extractive context compressor for
retrieval-augmented generation. Given a question and its retrieved passages, the model
makes a keep/drop decision per sentence; the kept sentences, in their original order,
become the context handed to a frozen reader LLM.

Two stages, one shell script each:

1. **SFT** — a ModernBERT encoder with a per-sentence keep/drop head, trained on
   HotpotQA supporting-fact labels.
2. **RL** — the SFT policy fine-tuned with RLOO against a frozen Llama-3.1-8B-Instruct
   reader, trading answer quality against compression rate directly. Supporting-fact
   labels are unused here; the only signal is what the reader can still answer.

## Requirements

- Python 3.11, CUDA 12.4
- 4 GPUs. SFT uses all 4; RL uses 3 for the policy and 1 for the reader.
- ~20 GB disk for checkpoints. Reader weights are pulled from HuggingFace.

Two environments, because vLLM pins `numpy<2.3`:

```bash
# SFT
conda create -n lean-sft python=3.11 -y && conda activate lean-sft
pip install torch==2.6.0 --index-url https://download.pytorch.org/whl/cu124
pip install -r requirements-sft.txt

# RL
conda create -n lean-rl python=3.11 -y && conda activate lean-rl
pip install torch==2.6.0 --index-url https://download.pytorch.org/whl/cu124
pip install -r requirements-rl.txt
```

`environment-sft.yml` / `environment-rl.yml` are conda equivalents. The reader is a
gated model, so run `huggingface-cli login` before stage 2. Logging goes to Weights &
Biases (project `LEAN`); set `report_to: none` in either config to disable it.

## Running

### Stage 1 — SFT

```bash
conda activate lean-sft
bash scripts/run_sft.sh
```

Writes `outputs/checkpoints/lean-base-sft/checkpoint-{N}/`. On the full train set
(361,788 passages, 4 GPUs x per-device batch 128 = effective 512) one epoch is 707
steps, so the final checkpoint is `checkpoint-707`.

Held-out eval is off (`eval_steps: 0`) since no validation split is bundled. Set
`eval_steps > 0` to evaluate against HuggingFace `hotpot_qa` (fullwiki) `validation`;
that path also writes a best-F1 checkpoint to `best/`.

### Stage 2 — RL

Point `model_path` in `configs/rl_config.yaml` at the checkpoint stage 1 produced — it
ships pointing at `checkpoint-707`, which assumes the full train set — then:

```bash
conda activate lean-rl
bash scripts/run_rl.sh
```

`run_rl.sh` starts the vLLM reader on `reader_gpu`, waits for it to load, runs training
across `TRAIN_DEVICE`, and tears the server down on exit. The final policy is written to
`outputs/checkpoints/lean-base-rl/last/`.

### GPU layout

Defaults assume GPUs 0–3. Override per stage:

```bash
DEVICE=0,1 bash scripts/run_sft.sh          # SFT on 2 GPUs
TRAIN_DEVICE=0,1 bash scripts/run_rl.sh     # RL policy on 2 GPUs
```

The reader's GPU comes from `reader_gpu` in the config, not from the environment.
Changing the SFT GPU count changes the effective batch and hence the step count; scale
`batch_size` to hold it at 512.

## Method

### Model

`SentenceCompressor` is a ModernBERT encoder plus a per-sentence binary head. A
`(query, sentences)` pair is packed into one sequence as
`[CLS] query [SEP] sent_0 [SEP] sent_1 [SEP] ...`, so each sentence is scored in the
context of the query and its neighbours in a single forward pass; a parallel
`sentence_ids` tensor records which sentence each token belongs to.

Token states are pooled per sentence by 8-head attention pooling: the hidden state is
split into per-head slices, each head has a learned query over its slice, and the
softmax-weighted summaries are concatenated and projected. Queries are zero-initialized
and the projection identity-initialized, so at step 0 the pooling equals mean pooling.

### Stage 1: SFT

Per-sentence cross-entropy against supporting-fact labels, with inverse-frequency class
weights and label smoothing 0.1. The smoothing caps logit saturation; a saturated policy
enters RL with collapsed entropy and no exploration.

### Stage 2: RL

An episode is one question plus its retrieved passages. The policy samples a keep/drop
action per sentence at temperature 3.0; kept sentences form the compressed context the
reader answers from. The reward is

```
reward = f1 + em_coef · em − λ · (kept / total) · gate,   gate = f1²
```

with `em_coef = 1.0`, `λ = 1.0`. Ungated, the quality/length trade-off is linear and the
policy's best move once F1 saturates is to drop everything. Gating on `f1²` means
compression only pays to the extent the answer survives: forgiving at mid F1, biting
only once quality is high.

Advantages come from RLOO — 8 rollouts per query, each scored against the mean of the
other 7. The per-query baseline cancels question difficulty, which otherwise dominates
the variance since many questions are unanswerable from the retrieved context. At
`rollout_batch_size: 16` a step is 128 rollouts.

The LR follows a cosine schedule with 5% warmup; under a constant LR the policy peaks
mid-training and then degrades as entropy and within-group reward std collapse.

Training uses the retrieved distribution rather than gold context (the answer is present
in ~50–60% of episodes, matching inference), with episodes the reader can already answer
from no context filtered out. See `data/README.md`.

## Layout

```
configs/      sft_config.yaml, rl_config.yaml
scripts/      run_sft.sh, run_rl.sh
src/models/   SentenceCompressor: encoder + pooling + keep/drop head
src/sft/      SFT dataset, tokenization/packing, HF Trainer subclass
src/rl/       episodes, rollout, reward, RLOO, training loop
src/utils/    title folding, vLLM reader client, SQuAD-style EM/F1
data/         samples of both training files (see data/README.md)
```

`src/utils/qa_metrics.py` reproduces the SQuAD-style `normalize_answer` and EM/F1
scorers from [FiD](https://github.com/facebookresearch/FiD), so numbers are comparable
to that line of work.

## Scope

Training only. Retrieval and index construction, the offline context-dependence
filtering, and end-to-end evaluation against baseline compressors are not included; the
bundled data files are the output of those preprocessing steps.

## License

MIT — see `LICENSE`.
