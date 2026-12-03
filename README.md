<div align="center">

# ✂️ LEAN: Lightweight Evidence Extraction for<br>Advanced Context Compression through Goal-aligned Training


[![Conference](https://img.shields.io/badge/%F0%9F%87%A8%F0%9F%87%A6%20AAAI_2027-grey.svg?style=flat)](https://aaai.org/conference/aaai/aaai-27/)
[![arXiv](https://img.shields.io/badge/arXiv-2612.03679-B31B1B.svg)](https://arxiv.org/abs/2612.03679)
[![License: MIT](https://img.shields.io/badge/Code-MIT-green.svg)](LICENSE)
[![LEAN-base](https://img.shields.io/badge/%F0%9F%A4%97%20Model-LEAN--base-yellow.svg)](https://huggingface.co/nlpai-lab/LEAN-base)
[![LEAN-large](https://img.shields.io/badge/%F0%9F%A4%97%20Model-LEAN--large-yellow.svg)](https://huggingface.co/nlpai-lab/LEAN-large)

<img src="asset/2wiki_topk.png" alt="EM, compression rate and compression latency of LEAN and seven baselines on 2WikiMultihopQA as the number of retrieved passages grows from 5 to 20" width="100%">

<sub>2WikiMultihopQA, Llama-3.3-70B-Instruct reader, top-5 to top-20 retrieved passages.</sub>

**[📄 Paper](https://arxiv.org/abs/2612.03679) · [✨ Overview](#overview) · [🤗 Models](#models) · [⚙️ Installation](#installation) · [🚀 Usage](#usage) · [📊 Key Results](#key-results) · [📌 Citation](#citation)**

</div>

---

*This repository contains the training code for our paper [**LEAN**](https://arxiv.org/abs/2612.03679), a 0.1B-parameter
extractive context compressor for retrieval-augmented generation. LEAN makes a keep/drop
decision for every retrieved sentence in a single encoder pass, and is trained with
reinforcement learning on the reader's own answers, so that it learns how much context
can go before the answer is lost.*

## Overview

Context compression for RAG has to balance three objectives at once: keep the evidence
the reader needs, remove as much of the rest as possible, and add little latency of its
own. Compressors trained on heuristic signals (relevance, token importance,
supporting-fact labels) tend to keep too much, while LLM-based compressors pay for their
quality in latency.

LEAN treats compression as a query-aware sentence-selection policy
$\pi_\theta(q, D) = c$ over the retrieved passages $D$, and optimizes it directly for what
a frozen reader can still answer from $c$.

**Model.** A ModernBERT-base encoder reads each passage as
`[CLS] q [SEP] s_1 [SEP] s_2 [SEP] ...`, so every sentence is scored in the context of the
question and its neighbours in one forward pass. Token states are pooled per sentence by
8-head attention pooling, and a linear head gives the keep probability
$p_{ij} = \sigma(\mathrm{Linear}(\mathbf{z}_{ij}))$.

**Stage 1: warm-up SFT.** Weighted binary cross-entropy against HotpotQA supporting-fact
labels, augmented with sentences that contain the gold answer span. Label smoothing 0.1
caps logit saturation, so the policy enters RL with entropy left to explore.

**Stage 2: goal-aligned RL.** The policy samples a keep/drop mask $a$ over all sentences
$\mathcal{S}(D)$, the kept sentences go to a frozen Llama-3.1-8B-Instruct reader, and the
reader's answer is scored:

$$r = r_{\text{EM}} + r_{\text{F1}} - r_{\text{CP}}, \qquad r_{\text{CP}} = r_{\text{F1}}^{2} \cdot \frac{\sum_{s_{ij} \in \mathcal{S}(D)} \mathbb{I}(a_{ij} = \text{keep})}{|\mathcal{S}(D)|}$$

The compression penalty is gated by $r_{\text{F1}}^2$. A fixed penalty dominates the
reward while the answer is still wrong and pushes the policy to prune before it has kept
enough evidence; the gate keeps the pressure low until the reader approaches the gold
answer. Advantages come from RLOO: 8 rollouts per query, each scored against the mean
reward of the other 7, which cancels question difficulty.

## Models

| Model | Encoder | Parameters |
|-------|---------|------------|
| [nlpai-lab/LEAN-base](https://huggingface.co/nlpai-lab/LEAN-base) | ModernBERT-base | 149M |
| [nlpai-lab/LEAN-large](https://huggingface.co/nlpai-lab/LEAN-large) | ModernBERT-large | 395M |

LEAN-base is the model evaluated in the paper; LEAN-large follows the same recipe with a
ModernBERT-large encoder. Both load with the model class in this repository:

```python
from huggingface_hub import snapshot_download
from src.models.compressor import SentenceCompressor

model = SentenceCompressor.from_checkpoint(snapshot_download("nlpai-lab/LEAN-base")).eval()
```

See the model cards for a complete compression example.

## Installation

### Requirements

- Python 3.11, CUDA 12.4
- 4 GPUs: SFT uses all four; RL uses three for the policy and one for the vLLM reader
- ~20 GB disk for checkpoints (reader weights are pulled from HuggingFace)

### Setup

1. Clone the repository:
```bash
git clone https://github.com/dltmddbs100/LEAN.git
cd LEAN
```

2. Create the two environments. They are separate because vLLM pins `numpy<2.3`:
```bash
# Stage 1: SFT
conda create -n lean-sft python=3.11 -y && conda activate lean-sft
pip install torch==2.6.0 --index-url https://download.pytorch.org/whl/cu124
pip install -r requirements-sft.txt

# Stage 2: RL
conda create -n lean-rl python=3.11 -y && conda activate lean-rl
pip install torch==2.6.0 --index-url https://download.pytorch.org/whl/cu124
pip install -r requirements-rl.txt
```

This installs:
- PyTorch 2.6.0
- Transformers 4.57.6
- Accelerate 1.13.0
- Datasets 5.0.0
- vLLM 0.8.5 (RL environment only, serves the reader)
- WandB (for logging)

`environment-sft.yml` / `environment-rl.yml` are the conda equivalents. FlashAttention
2.8.3 is optional and speeds up the encoder forward roughly 2x. The reader is a gated
model, so run `huggingface-cli login` before stage 2. Logging goes to Weights & Biases
(project `LEAN`); set `report_to: none` in either config to disable it.

## Dataset

Random samples (seed 42) of both training files are included under [`data/`](data/),
enough to run the full pipeline:

| File | Stage | Bundled | Full run |
|------|-------|---------|----------|
| `sft/hotpotqa_train.jsonl` | SFT | 500 passages | 361,788 passages |
| `rl/hotpotqa_nq_train.jsonl` | RL | 200 episodes | 118,153 episodes |

The SFT file holds HotpotQA passages with one keep label per sentence (supporting fact or
answer-span sentence):

```json
{"query": "Among Gogea Mitu and Gheorghe Mureșan, who is the tallest man in Romania?",
 "sentences": ["Manute Bol\nManute Bol (; October 16, 1962 – June 19, 2010) was ...", " Listed at 7 ft tall, he was ...", " ..."],
 "labels": [0, 1, 0]}
```

The RL file holds HotpotQA (70,601) and Natural Questions (47,552) questions with their
Contriever top-5 Wikipedia passages, pre-split into sentences:

```json
{"query": "Robert Michael Manne is a Vice-Chancellor's Fellow at a universtiy that was established in what year?",
 "answer": ["1964"],
 "passages": [["Robert Manne\nRobert Manne Robert Michael Manne (born 31 October 1947) is ...", "He is a leading Australian public intellectual.", "..."], ["..."]]}
```

RL trains on **retrieved, not gold, context**, so the answer is present in only ~50–60% of
episodes, as at inference. Questions the reader already answers with no context are
removed: their reward does not depend on compression, so they carry no learning signal.

See [`data/README.md`](data/README.md) for the full format specification and for
training on your own data.

## Usage

### Stage 1: SFT

```bash
conda activate lean-sft
bash scripts/run_sft.sh
```

Checkpoints are written to `outputs/checkpoints/lean-base-sft/checkpoint-{N}/`. On the full
train set (4 GPUs x per-device batch 128 = effective 512), one epoch is 707 steps, so the
final checkpoint is `checkpoint-707`.

### Stage 2: RL

Point `model_path` in `configs/rl_config.yaml` at the checkpoint stage 1 produced. It ships
pointing at `checkpoint-707`, which assumes the full train set.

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

The reader's GPU comes from `reader_gpu` in the config, not from the environment. Changing
the SFT GPU count changes the effective batch and hence the step count; scale
`batch_size` to hold it at 512.

### RL configuration

The main keys of `configs/rl_config.yaml`, set to the values used in the paper:

| Key | Default | Description |
|-----|---------|-------------|
| `rloo.group_size` | `8` | Rollouts per query; each is scored against the mean of the other 7 |
| `rollout_batch_size` | `16` | Queries per step. x `group_size` = 128 rollouts, the effective RLOO batch (one gradient update per step) |
| `update_batch_size` | `64` | Passages per forward during the update. Memory only; not the RLOO batch |
| `rollout_temperature` | `3.0` | Softens the saturated post-SFT logits. Applied at sampling and in the loss; inference is greedy |
| `reward.gate_metric` | `f1sq` | Gate on the compression penalty: `none`, `f1`, `f1sq`, `em` |
| `learning_rate`, `lr_scheduler` | `5e-6`, `cosine` | 5% warmup over 10k steps. Under a constant LR the policy peaks mid-training and then degrades as entropy collapses |

An episode's log-probability is averaged over its sentences.

## Key Results

LEAN (0.1B) is compared with seven compressors (CompAct, Refiner, LongLLMLingua, EXIT,
RECOMP-Abs, RECOMP-Ext, Provence) on NQ, TriviaQA, HotpotQA, 2WikiMultihopQA and MuSiQue,
with Llama-3.1-8B and Llama-3.3-70B readers at top-5 and top-20. See the paper for the
full tables.

+ **Fastest compressor, and faster end to end.** LEAN compresses top-5 and top-20 contexts
in 5 ms and 20 ms per query: about 5x faster than the next-fastest baseline (RECOMP-Ext)
and 84x to over 1,000x faster than the 2B–7B LLM-based compressors at top-20. Counting the
reader as well, its amortized end-to-end latency with a Llama-3.3-70B reader at top-20 is
133 ms per query, 11.2x faster than reading the uncompressed context and 3.9x faster than
Provence.

+ **Best balance of quality, compression and latency.** LEAN has the highest Compression
Efficiency Score (CES) at both depths (0.941/0.946 EM/F1 at top-5, 0.968/0.967 at top-20;
p < 0.05). The margin widens with depth: at top-20 the strongest baseline stays below
0.894.

+ **Scales with retrieval depth.** On 2WikiMultihopQA with the 70B reader, LEAN's EM rises
from 27.6 to 28.5 as top-k grows from 5 to 20, while its compression rate stays among the
highest. RECOMP-Ext (18.7 → 17.5) and RECOMP-Abs (20.1 → 19.2) degrade over the same range.

+ **Keeps evidence, drops distractors.** On QuoteSum, which annotates the evidence spans
behind each answer, LEAN has the highest semantic recall (79.60), short-answer recall
(71.47) and evidence-to-noise gap (SNR 59.75) among the compressors compared. The RL stage
adds 9.8 points of compression rate at top-5 and 7.5 at top-20 over the warm-up model,
with nearly unchanged answer quality.

> This repository ships the LEAN training code only. Retrieval, data construction, the
> evaluation harness and the baselines are not included.

## Repository Structure

```
LEAN/
├── configs/
│   ├── sft_config.yaml       # Stage 1 hyperparameters
│   └── rl_config.yaml        # Stage 2 hyperparameters, reader and reward
├── scripts/
│   ├── run_sft.sh            # Stage 1 launcher
│   └── run_rl.sh             # Starts the vLLM reader, then runs stage 2
├── src/
│   ├── models/compressor.py  # SentenceCompressor: encoder + attention pooling + keep/drop head
│   ├── sft/                  # SFT dataset, tokenization/packing, Trainer subclass
│   ├── rl/                   # Episodes, rollout, reward, RLOO, training loop
│   └── utils/                # Title folding, vLLM reader client, SQuAD-style EM/F1
├── data/                     # Sample training data (see data/README.md)
├── requirements-{sft,rl}.txt # Python dependencies per stage
├── environment-{sft,rl}.yml  # Conda equivalents
└── asset/                    # Figures used in this README
```

## Citation

If you find this work useful, please cite:
```bibtex
@inproceedings{lean2027,
      title={LEAN: Lightweight Evidence Extraction for Advanced Context Compression through Goal-aligned Training},
      author={Seungyoon Lee and Seongtae Hong and Sungbin Han and Jungseob Lee and Chanjun Park and Heuiseok Lim},
      booktitle={Proceedings of the AAAI Conference on Artificial Intelligence},
      year={2027},
      eprint={2612.03679},
      archivePrefix={arXiv},
      primaryClass={cs.CL},
}
```

## License

This project is licensed under the MIT License. See [LICENSE](LICENSE).

`src/utils/qa_metrics.py` reproduces the SQuAD-style `normalize_answer` and EM/F1 scorers
from [FiD](https://github.com/facebookresearch/FiD), so numbers are comparable to that line
of work.