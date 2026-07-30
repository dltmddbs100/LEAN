#!/usr/bin/env python3
"""RL training: Two-Stage Rollout→Update with REINFORCE or REINFORCE++."""
from __future__ import annotations
import argparse
import json
import os
import re
from pathlib import Path
from typing import List

import setproctitle
import torch
import torch.distributed as dist
import torch.nn.functional as F
import wandb
import yaml
from accelerate import Accelerator
from accelerate.utils import set_seed, broadcast_object_list
from torch.optim import AdamW
from torch.utils.data import DataLoader
from tqdm import tqdm
from transformers import AutoModel, AutoTokenizer

from src.models.compressor import SentenceCompressor
from src.rl.dataset import HotpotQARLDataset, load_presplit_episodes
from src.rl.rollout import collect_rollouts, batched_greedy_rollout, Episode
from src.rl.reward import compute_reward_components, build_reference_map, anneal_budget_ratio
from src.rl.algorithm import (
    ReinforceAlgorithm,
    ReinforcePlusAlgorithm,
    RLOOAlgorithm,
    compute_advantages,
    compute_rloo_advantages,
)
from src.sft.dataset import tokenize_passage


def load_compressor(model_path: str) -> SentenceCompressor:
    """Load compressor from SFT checkpoint (encoder + head; pooling auto-detected)."""
    return SentenceCompressor.from_checkpoint(model_path)


def _recompute_log_probs(
    compressor,
    tokenizer,
    episodes: List[Episode],
    max_seq_len: int,
    device,
    passage_batch_size: int = 32,
    temperature: float = 1.0,
):
    """Recompute log_probs with gradient, batching passages for GPU efficiency.

    Bug 6 fix: passages are batched (passage_batch_size at a time) instead of
    processed one-by-one at batch_size=1.

    `temperature` must match the value used at rollout sampling time so the loss
    is the log-prob under the same policy the action was drawn from (on-policy).
    """
    # Flatten all passages across episodes into a single list
    all_data = []
    for ep_idx, ep in enumerate(episodes):
        for sentences, actions, ref_lp, smask in zip(
            ep.passages, ep.all_actions, ep.all_log_probs, ep.all_sentence_masks
        ):
            tok = tokenize_passage(tokenizer, ep.query, sentences, max_seq_len)
            all_data.append({
                "ep_idx": ep_idx,
                "iids": tok["input_ids"],
                "amsk": tok["attention_mask"],
                "sids": tok["sentence_ids"],
                "actions": actions,
                "ref_lp": ref_lp.to(device),
                "mask": smask.to(device),
                "num_sents": len(sentences),
            })

    lp_per_passage, ref_per_passage, mask_per_passage, ep_idx_list = [], [], [], []
    ent_per_passage = []  # per-sentence policy entropy (with grad) for the entropy bonus

    for i in range(0, len(all_data), passage_batch_size):
        batch = all_data[i:i + passage_batch_size]
        max_sents = max(d["num_sents"] for d in batch)

        iids_b = torch.stack([d["iids"] for d in batch]).to(device)
        amsk_b = torch.stack([d["amsk"] for d in batch]).to(device)
        sids_b = torch.stack([d["sids"] for d in batch]).to(device)
        acts_b = torch.stack([
            F.pad(d["actions"], (0, max_sents - d["num_sents"])) for d in batch
        ]).to(device)

        # One forward → action log-probs AND policy entropy (same temperature as
        # rollout sampling), so the entropy bonus regularizes the on-policy dist.
        lp_b, ent_b = compressor.get_log_probs_and_entropy(
            iids_b, amsk_b, sids_b, max_sents, acts_b, temperature=temperature
        )  # both (bs, max_sents)

        for j, d in enumerate(batch):
            ns = d["num_sents"]
            lp_per_passage.append(lp_b[j, :ns])
            ent_per_passage.append(ent_b[j, :ns])
            ref_per_passage.append(d["ref_lp"])
            mask_per_passage.append(d["mask"])
            ep_idx_list.append(d["ep_idx"])

    # Group passages back by episode, then flatten into one vector per episode
    n_eps = len(episodes)
    ep_lp: list[list] = [[] for _ in range(n_eps)]
    ep_ent: list[list] = [[] for _ in range(n_eps)]
    ep_ref: list[list] = [[] for _ in range(n_eps)]
    ep_mask: list[list] = [[] for _ in range(n_eps)]
    for lp, ent, ref, msk, ep_idx in zip(
        lp_per_passage, ent_per_passage, ref_per_passage, mask_per_passage, ep_idx_list
    ):
        ep_lp[ep_idx].append(lp)
        ep_ent[ep_idx].append(ent)
        ep_ref[ep_idx].append(ref)
        ep_mask[ep_idx].append(msk)

    ep_lp_flat = [torch.cat(parts) for parts in ep_lp if parts]
    ep_ent_flat = [torch.cat(parts) for parts in ep_ent if parts]
    ep_ref_flat = [torch.cat(parts) for parts in ep_ref if parts]
    ep_mask_flat = [torch.cat(parts) for parts in ep_mask if parts]

    max_len = max(len(l) for l in ep_lp_flat)
    lp_batch = torch.stack([F.pad(l, (0, max_len - len(l))) for l in ep_lp_flat])
    ent_batch = torch.stack([F.pad(e, (0, max_len - len(e))) for e in ep_ent_flat])
    ref_batch = torch.stack([F.pad(l, (0, max_len - len(l))) for l in ep_ref_flat])
    mask_batch = torch.stack([F.pad(m, (0, max_len - len(m))) for m in ep_mask_flat])

    return lp_batch, ref_batch, mask_batch, ent_batch


def run_eval(
    compressor,
    tokenizer,
    reader,
    episodes: List[dict],
    max_seq_len: int,
    device,
    lambda_c: float,
    accelerator,
    passage_batch_size: int = 32,
    reader_chunk: int = 64,
    ctxdep_keys: set | None = None,
) -> tuple:
    """Distributed held-out eval; no gradient.

    The greedy rollout (compressor inference) is sharded across all ranks exactly
    like the training rollout — each rank decodes its own slice of `episodes`, and
    within a rank passages are batched (`passage_batch_size`) for GPU efficiency.
    The lightweight per-episode results (query/context/answer/counts) are then
    gathered to the main process, which queries the reader (the reader server
    lives on main only) and computes the metrics. Decoding is greedy (argmax) for
    a deterministic measurement.

    Returns mean token-F1, mean exact-match, and mean retention ratio (selected /
    total sentences — the same quantity logged as ``reward/compression_ratio``
    during training, so the curves are comparable) on the main process, and
    ``(None, None, None)`` on the others. All ranks must call this so the gather
    collective is balanced.
    """
    num_procs = accelerator.num_processes
    rank = accelerator.process_index

    # Shard episodes across ranks (same even-split policy as the training rollout).
    base = len(episodes) // num_procs
    rem = len(episodes) % num_procs
    shard_sizes = [base + (1 if i < rem else 0) for i in range(num_procs)]
    start = sum(shard_sizes[:rank])
    my_eps = episodes[start:start + shard_sizes[rank]]

    # ---- Each rank greedily rolls out its shard (batched compressor inference) ----
    # Progress bar on main only; its shard is representative of the others'.
    local_eps = batched_greedy_rollout(
        compressor, tokenizer, my_eps, max_seq_len, device,
        passage_batch_size=passage_batch_size,
        show_progress=accelerator.is_main_process,
    )
    local_info = [
        {
            "query": ep.query,
            # Empty context passed through as "" (no "[empty]" placeholder) to match
            # the downstream evaluation protocol — the reader sees what the
            # compressor produced.
            "context": ep.compressed_text or "",
            "answer": ep.answer,
            "selected": ep.total_selected,
            "total": ep.total_sentences,
        }
        for ep in local_eps
    ]

    # ---- Gather lightweight eval info to the main process ----
    # Only Python objects (strings, ints) cross process boundaries; the episode
    # tensors stay local. Concatenation is in rank order, but metrics are
    # order-independent means so that doesn't matter.
    if num_procs > 1:
        gathered: list = [None] * num_procs
        dist.all_gather_object(gathered, local_info)
        flat_info = [item for rank_data in gathered for item in rank_data]
    else:
        flat_info = local_info

    # ---- Reader + metrics on the main process only (reader server lives there) ----
    if not accelerator.is_main_process:
        return None, None, None, None

    queries = [d["query"] for d in flat_info]
    contexts = [d["context"] for d in flat_info]
    # Chunk the reader requests so a large eval set doesn't become one huge HTTP body.
    preds: List[str] = []
    for i in tqdm(
        range(0, len(queries), reader_chunk),
        desc="eval/reader",
        unit="chunk",
        total=(len(queries) + reader_chunk - 1) // reader_chunk,
    ):
        preds.extend(reader.batch_generate(queries[i:i + reader_chunk], contexts[i:i + reader_chunk]))

    comps = [
        compute_reward_components(p, d["answer"], d["selected"], d["total"], lambda_c)
        for p, d in zip(preds, flat_info)
    ]
    n = max(len(comps), 1)
    avg_f1 = sum(c["f1"] for c in comps) / n
    avg_compression = sum(c["compression_ratio"] for c in comps) / n
    # EM is reported independently of em_coef: compute_reward_components always
    # returns the FiD-style exact match in c["em"] (em_coef only scales its
    # contribution to the reward, which eval doesn't consume). Eval here passes no
    # em_coef, so the reported metric is the raw EM regardless of the train setting.
    avg_em = sum(c["em"] for c in comps) / n

    # ---- Context-dependent subset metrics (one reader pass, two aggregations) ----
    # `ctxdep_keys` marks the full-set examples whose answer the reader CANNOT
    # produce from parametric knowledge alone (no-context em == 0). Re-aggregating
    # the same per-example `comps` over just those examples isolates the metric
    # the compressor can actually move — no extra reader calls.
    ctx = None
    if ctxdep_keys is not None:
        mask = [
            (d["query"], json.dumps(d["answer"], ensure_ascii=False)) in ctxdep_keys
            for d in flat_info
        ]
        m = sum(mask)
        if m > 0:
            ctx = {
                "f1": sum(c["f1"] for c, k in zip(comps, mask) if k) / m,
                "em": sum(c["em"] for c, k in zip(comps, mask) if k) / m,
                "comp": sum(c["compression_ratio"] for c, k in zip(comps, mask) if k) / m,
                "n": m,
            }
    return avg_f1, avg_em, avg_compression, ctx


def compute_train_references(
    compressor,
    tokenizer,
    reader,
    episodes: List[dict],
    max_seq_len: int,
    device,
    accelerator,
    passage_batch_size: int = 32,
    reader_chunk: int = 64,
) -> dict | None:
    """Per-example SFT-reference (f1, em) over the train set for reward_mode=floor.

    Run ONCE at step 0 while the policy is still SFT-warm-started: greedily roll
    out the compressor (same sharded path as ``run_eval``), let the reader answer
    each example's SFT-compressed context, and record the resulting token-f1/em
    keyed by query. These become the per-example floors the floor reward defends
    (the model may not drop any example below its own SFT quality). Returns the
    ``{query: (f1, em)}`` map on the main process (reward is computed there only),
    ``None`` on the others. All ranks must call this so the gather stays balanced.
    """
    num_procs = accelerator.num_processes
    rank = accelerator.process_index

    base = len(episodes) // num_procs
    rem = len(episodes) % num_procs
    shard_sizes = [base + (1 if i < rem else 0) for i in range(num_procs)]
    start = sum(shard_sizes[:rank])
    my_eps = episodes[start:start + shard_sizes[rank]]

    local_eps = batched_greedy_rollout(
        compressor, tokenizer, my_eps, max_seq_len, device,
        passage_batch_size=passage_batch_size,
        show_progress=accelerator.is_main_process,
    )
    local_info = [
        {
            "query": ep.query,
            # Empty context (compressor kept nothing) is passed through as "" — no
            # "[empty]" placeholder — to match the downstream evaluation protocol,
            # so the reference quality is measured exactly as the reader sees it at eval.
            "context": ep.compressed_text or "",
            "answer": ep.answer,
        }
        for ep in local_eps
    ]

    if num_procs > 1:
        gathered: list = [None] * num_procs
        dist.all_gather_object(gathered, local_info)
        flat_info = [item for rank_data in gathered for item in rank_data]
    else:
        flat_info = local_info

    if not accelerator.is_main_process:
        return None

    queries = [d["query"] for d in flat_info]
    contexts = [d["context"] for d in flat_info]
    preds: List[str] = []
    for i in tqdm(
        range(0, len(queries), reader_chunk),
        desc="train-ref/reader",
        unit="chunk",
        total=(len(queries) + reader_chunk - 1) // reader_chunk,
    ):
        preds.extend(reader.batch_generate(queries[i:i + reader_chunk], contexts[i:i + reader_chunk]))

    return build_reference_map(queries, [d["answer"] for d in flat_info], preds)


def _log_eval(
    step: int,
    top_k: int,
    eval_f1: float,
    eval_em: float,
    eval_comp: float,
    use_wandb: bool,
    tag: str = "",
    ctx: dict | None = None,
    name: str = "",
):
    """Print + wandb-log held-out eval metrics, tagged by the retrieval budget.

    Metrics are keyed ``top{k}_...`` (e.g. ``eval/top5_f1``) so runs evaluated at
    different retrieval budgets (different ``dev_presplit_top{k}`` files) are
    directly comparable on the same dashboard. When ``name`` is set (multi-dataset
    eval, e.g. hotpotqa vs nq), the wandb key is namespaced ``eval/{name}/top{k}_...``
    and the printed line is prefixed with the dataset name, so each dev set logs an
    independent curve on the same dashboard.
    """
    prefix = f"eval/{name}/" if name else "eval/"
    label_parts = [p for p in (name, tag) if p]
    label = f" ({', '.join(label_parts)})" if label_parts else ""
    print(
        f"  [eval] step {step}{label} | top{top_k}_f1={eval_f1:.4f} | "
        f"top{top_k}_em={eval_em:.4f} | top{top_k}_compression={eval_comp:.4f}"
    )
    if use_wandb:
        wandb.log(
            {
                f"{prefix}top{top_k}_f1": eval_f1,
                f"{prefix}top{top_k}_em": eval_em,
                f"{prefix}top{top_k}_compression_ratio": eval_comp,
            },
            step=step,
        )
    # Context-dependent subset (questions the reader can't answer parametrically) —
    # the metric the compressor's selection can actually move.
    if ctx is not None:
        print(
            f"  [eval] step {step}{label} | top{top_k}_ctxdep_f1={ctx['f1']:.4f} | "
            f"top{top_k}_ctxdep_em={ctx['em']:.4f} | "
            f"top{top_k}_ctxdep_compression={ctx['comp']:.4f} (n={ctx['n']})"
        )
        if use_wandb:
            wandb.log(
                {
                    f"{prefix}top{top_k}_ctxdep_f1": ctx["f1"],
                    f"{prefix}top{top_k}_ctxdep_em": ctx["em"],
                    f"{prefix}top{top_k}_ctxdep_compression_ratio": ctx["comp"],
                },
                step=step,
            )


def _select_metric(name: str, eval_f1: float, eval_em: float, ctx: dict | None) -> float:
    """Scalar that `best/` selection maximizes, chosen by config ``best_metric``.

    Supported: ``f1``/``em`` (full eval set) and ``ctxdep_f1``/``ctxdep_em``
    (context-dependent subset). A ctxdep_* choice falls back to its full-set
    counterpart when no ctxdep subset is configured (ctx is None).
    """
    table = {"f1": eval_f1, "em": eval_em}
    if ctx is not None:
        table["ctxdep_f1"] = ctx["f1"]
        table["ctxdep_em"] = ctx["em"]
    if name in table:
        return table[name]
    return table.get(name.replace("ctxdep_", ""), eval_f1)


def _evaluate_all(
    eval_sets: list,
    compressor,
    tokenizer,
    reader,
    max_seq_len: int,
    device,
    lambda_c: float,
    accelerator,
    eval_bs: int,
    step: int,
    use_wandb: bool,
    best_metric: str,
    tag: str = "",
):
    """Eval over EVERY dev set in ``eval_sets``, each measured + wandb-logged
    independently (namespaced ``eval/{name}/...``), returning the aggregate
    selection scalar (mean of ``best_metric`` across sets) on the main process and
    ``None`` elsewhere.

    All ranks MUST call this: every per-dataset ``run_eval`` is a sharded collective
    (rollout split across ranks, gathered to main), so the loop is balanced.
    """
    sel_values = []
    for es in eval_sets:
        f1, em, comp, ctx = run_eval(
            compressor, tokenizer, reader, es["episodes"], max_seq_len, device,
            lambda_c, accelerator, passage_batch_size=eval_bs,
            ctxdep_keys=es["ctxdep_keys"],
        )
        if accelerator.is_main_process:
            _log_eval(step, es["top_k"], f1, em, comp, use_wandb,
                      tag=tag, ctx=ctx, name=es["name"])
            sel_values.append(_select_metric(best_metric, f1, em, ctx))
    if not accelerator.is_main_process:
        return None
    agg = sum(sel_values) / len(sel_values) if sel_values else -1.0
    # With >1 dev set, also log the aggregate best/ maximizes so the dashboard shows
    # the exact selection signal (single-set runs already log it as eval/{...}).
    if use_wandb and len(eval_sets) > 1:
        wandb.log({f"eval/mean_{best_metric}": agg}, step=step)
    return agg


def train(config: dict):
    accelerator = Accelerator(mixed_precision=config.get("mixed_precision", "bf16"))
    set_seed(config.get("seed", 42))

    algo_name = config.get("algorithm", "reinforce_plus")
    run_name = config.get("run_name", f"rl-{algo_name}")

    # wandb on/off toggle, mirroring SFT's `report_to` config key.
    # Set report_to to anything other than "wandb" (e.g. "none") to disable logging.
    use_wandb = config.get("report_to", "wandb") == "wandb"

    if use_wandb and accelerator.is_main_process:
        wandb.init(
            project=os.environ.get("WANDB_PROJECT", "Compress"),
            name=run_name,
            config=config,
        )

    tokenizer = AutoTokenizer.from_pretrained(config["model_path"])
    compressor = load_compressor(config["model_path"])

    # Training distribution. By default, train on the SAME retrieved + pre-split
    # distribution the held-out eval uses (`train_data_path` -> a
    # `train_presplit_top{k}.jsonl`), so the policy sees the realistic case where the
    # answer is present in the context only ~50-60% of the time — matching eval —
    # instead of HotpotQA gold context (answer ~always present). Falls back to the
    # gold-context dataset when `train_data_path` is unset. Either source yields the
    # same {query, answer, passages} episode shape the rollout consumes, and a plain
    # list works as a map-style dataset for the shuffled DataLoader below.
    train_data_path = config.get("train_data_path")
    train_num_samples = config.get("train_num_samples", -1)
    if train_data_path:
        dataset = load_presplit_episodes(train_data_path, num_samples=train_num_samples)
        if accelerator.is_main_process:
            print(f"[train] {len(dataset)} retrieved presplit episodes from {train_data_path}")
    else:
        dataset = HotpotQARLDataset(split="train")
        if accelerator.is_main_process:
            print(f"[train] {len(dataset)} gold-context HotpotQA episodes (train split)")
    # Dedicated, seed-stable generator for the shuffle so it is (a) identical across
    # ranks — the loop below shards each batch manually by rank, which requires every
    # rank to see the same episode order — and (b) independent of the global torch RNG,
    # which rollout sampling desyncs across ranks. Without this, the epoch-2+ reshuffles
    # (we cycle the loader to run the full max_steps past one epoch) would diverge per
    # rank and break the manual sharding.
    loader_generator = torch.Generator()
    loader_generator.manual_seed(config.get("seed", 42))
    loader = DataLoader(
        dataset, batch_size=None, shuffle=True, collate_fn=lambda x: x,
        generator=loader_generator,
    )
    dataset_size = len(dataset)   # for epoch = consumed distinct queries / dataset size

    # Held-out eval set — loaded on EVERY rank now that eval rollouts are sharded
    # across ranks (the compressor inference runs distributed, like training). The
    # validation split is loaded deterministically with no shuffle, so all ranks
    # see identical ordering and the per-rank shards in run_eval are disjoint.
    eval_steps = config.get("eval_steps", 0)
    eval_num_samples = config.get("eval_num_samples", 200)
    # Whether to run the step-0 baseline eval before any training (the in-loop eval
    # at every eval_steps is unaffected by this).
    eval_before_train = config.get("eval_before_train", True)

    # Held-out eval datasets. Each dev set reads a *pre-split* JSONL
    # (``dev_presplit_top{k}.jsonl``) whose ctxs are already top-k sliced and
    # sentence-split offline, so init is a plain JSON parse (no spaCy). The budget k
    # is recovered from the ``top{k}`` in the filename purely to tag metrics.
    #
    # New-style multi-dataset: a list under ``eval_datasets``, each
    # ``{name, path, ctxdep_path}`` — every set is evaluated and wandb-logged
    # INDEPENDENTLY (namespaced ``eval/{name}/...``), and best/ selects on the mean
    # of ``best_metric`` across sets. Back-compat: if ``eval_datasets`` is unset,
    # fall back to the single ``eval_data_path`` / ``eval_ctxdep_path`` as one
    # unnamed set (keys stay ``eval/top{k}_...``, identical to the old behaviour).
    eval_dataset_cfgs = config.get("eval_datasets")
    if not eval_dataset_cfgs:
        eval_dataset_cfgs = [{
            "name": "",
            "path": config.get(
                "eval_data_path", "data/rl/dev/hotpotqa_dev_top5.jsonl"
            ),
            "ctxdep_path": config.get("eval_ctxdep_path", ""),
        }]

    # Optional context-dependent subset per dev set: a JSONL (subset of that dev
    # set) whose questions the reader cannot answer from parametric knowledge alone.
    # When set, the full-set eval pass additionally aggregates metrics over just
    # those examples (``eval/{name}/top{k}_ctxdep_*``) — no extra reader calls.
    # Membership is matched on (query, answer); building it on all ranks is cheap.
    eval_sets = []
    if eval_steps > 0:
        for dc in eval_dataset_cfgs:
            path = dc["path"]
            _m = re.search(r"top(\d+)", os.path.basename(path))
            top_k = int(_m.group(1)) if _m else 0
            # eval_num_samples = -1 → use every example in the file.
            episodes = load_presplit_episodes(path, num_samples=eval_num_samples)
            ctxdep_keys = None
            cpath = dc.get("ctxdep_path", "")
            if cpath:
                with open(cpath) as f:
                    ctxdep_keys = {
                        (r["query"], json.dumps(r["answer"], ensure_ascii=False))
                        for r in (json.loads(l) for l in f if l.strip())
                    }
            eval_sets.append({
                "name": dc.get("name", ""),
                "top_k": top_k,
                "episodes": episodes,
                "ctxdep_keys": ctxdep_keys,
            })
            if accelerator.is_main_process:
                label = dc.get("name") or os.path.basename(path)
                nck = len(ctxdep_keys) if ctxdep_keys is not None else 0
                print(f"[eval] dev set '{label}': {len(episodes)} episodes, "
                      f"top{top_k}, ctxdep_keys={nck}")

    optimizer = AdamW(compressor.parameters(), lr=config["learning_rate"])
    compressor, optimizer = accelerator.prepare(compressor, optimizer)

    # Connect to the standalone vLLM reader server (launched by run_rl.sh) on the
    # main process only. The reader is a separate process — NOT in-process — so it
    # carries no torch.distributed state and can't deadlock against the accelerate
    # process group. wait_for_everyone() keeps non-main ranks from racing ahead to
    # the first dist.all_gather_object() barrier in the training loop.
    reader = None
    if accelerator.is_main_process:
        from src.utils.vllm_client import VLLMReader
        host = config.get("reader_host", "127.0.0.1")
        port = config.get("reader_port", 8000)
        reader = VLLMReader(
            config["reader_model"],
            base_url=f"http://{host}:{port}",
        )
    accelerator.wait_for_everyone()

    # Entropy-bonus coefficient (loss -= entropy_coef * H[π]); 0 disables it.
    # Counters post-SFT entropy collapse that starves RLOO's within-group signal.
    entropy_coef = config.get("entropy_coef", 0.0)
    if algo_name == "reinforce":
        algo = ReinforceAlgorithm(entropy_coef=entropy_coef)
    elif algo_name == "rloo":
        algo = RLOOAlgorithm(group_size=config["rloo"]["group_size"], entropy_coef=entropy_coef)
    else:
        algo = ReinforcePlusAlgorithm(
            epochs_per_rollout=config["reinforce_plus"]["epochs_per_rollout"],
            entropy_coef=entropy_coef,
        )

    # RLOO draws `group_size` independent rollouts per query so each query gets a
    # leave-one-out baseline; every other algorithm draws a single sample.
    group_size = algo.group_size if algo_name == "rloo" else 1

    output_dir = Path(config["output_dir"])
    output_dir.mkdir(parents=True, exist_ok=True)

    lambda_c = config["reward"]["lambda_compression"]
    # Optional exact-match bonus on top of the dense f1 reward (0 = f1-only).
    em_coef = config["reward"].get("em_coef", 0.0)
    # Soft quality gate on the compression penalty: none|f1|em (see reward.py).
    # "none" keeps the original ungated penalty; f1/em only reward compression
    # when the answer is (partially) correct, preventing the f1-saturated collapse.
    gate_metric = config["reward"].get("gate_metric", "none")
    # Reward mode: "legacy" (gated f1+em-λratio) or "floor" (SFT-reference quality
    # floor; see reward.py). Default reproduces the original reward. In floor mode
    # gate_metric is ignored and the per-example f1_ref/em_ref (from the dataset)
    # drive the floor; quality_penalty (β) scales the below-ref drop.
    reward_mode = config["reward"].get("reward_mode", "legacy")
    quality_penalty = config["reward"].get("quality_penalty", 1.0)
    # budget mode (B): hard keep-ratio ceiling τ; reward = M inside, r_0-slope*(ratio-τ)
    # over. compress_bonus=0 → pure B (no adaptive term); >0 + gate_metric enables the
    # quality-gated adaptive compression bonus (gate_metric="ref" reuses f1_ref).
    budget_ratio = config["reward"].get("budget_ratio", 1.0)
    r_0 = config["reward"].get("r_0", -0.1)
    penalty_slope = config["reward"].get("penalty_slope", 0.0)
    compress_bonus = config["reward"].get("compress_bonus", 0.0)
    # Optional budget (τ) annealing (budget mode only): tighten the keep-ratio ceiling
    # from a *snug* start (budget_start ≈ the SFT keep-ratio) down to budget_end over
    # the first `budget_anneal_end_ratio` fraction of the run, then hold. The shrinking
    # ceiling is what drives compression — keep-ratio tracks τ(t) while quality is
    # optimized freely inside the budget → "preserve f1, compress gradually" by
    # construction (no early bulk-drop dip). Off by default → the static budget_ratio
    # above is used unchanged (backward compatible). Finish the anneal while the LR is
    # still alive (budget_anneal_end_ratio ≲ 0.5 under cosine LR).
    budget_anneal = config["reward"].get("budget_anneal", False)
    budget_start = config["reward"].get("budget_start", budget_ratio)
    budget_end = config["reward"].get("budget_end", budget_ratio)
    budget_anneal_end_ratio = config["reward"].get("budget_anneal_end_ratio", 1.0)
    budget_anneal_shape = config["reward"].get("budget_anneal_shape", "linear")
    max_steps_cfg = config.get("max_steps", 5000)
    if reward_mode == "floor" and accelerator.is_main_process:
        print(
            f"[train] reward_mode=floor (quality_penalty={quality_penalty}, "
            f"lambda_compression={lambda_c}); needs per-example f1_ref/em_ref on the "
            "train set — examples without them leave the quality floor inactive."
        )
    if reward_mode == "budget" and accelerator.is_main_process:
        budget_desc = (
            f"budget_ratio τ: {budget_start}→{budget_end} ({budget_anneal_shape} anneal "
            f"over first {budget_anneal_end_ratio:.0%} of {max_steps_cfg} steps)"
            if budget_anneal else f"budget_ratio={budget_ratio} (static)"
        )
        print(
            f"[train] reward_mode=budget ({budget_desc}, r_0={r_0}, "
            f"penalty_slope={penalty_slope}, compress_bonus={compress_bonus}, "
            f"gate_metric={gate_metric}); compress_bonus=0 → pure B. "
            + ("gate_metric=ref → per-example f1_ref from the step-0 train pass."
               if compress_bonus > 0 and gate_metric == "ref" else "")
        )
    rollout_bs = config.get("rollout_batch_size", 64)
    passage_bs = config.get("update_batch_size", 32)
    # Sampling temperature for training rollouts (>1 flattens SFT-saturated logits
    # to re-inject exploration). Applied identically at sampling and at the loss's
    # log-prob recompute so the gradient stays on-policy; eval stays greedy (no-op).
    rollout_temperature = config.get("rollout_temperature", 1.0)
    # Passages-per-forward during eval rollout. Defaults to update_batch_size, but
    # eval is no-grad so it can usually go larger than the (grad-holding) update.
    eval_bs = config.get("eval_batch_size", passage_bs)
    max_seq_len = 512

    # ---- Optional LR schedule (config-toggleable; default reproduces the original
    # constant-LR runs) ----
    # The earlier constant-LR runs (ungated and gatef1) both peaked mid-training
    # (~step 2400 ≈ baseline ctxdep_f1) then degraded over the back half: once
    # entropy/group_std collapsed, the fixed 5e-6 LR kept lurching the policy off the
    # good region (occasional grad_norm 2-4 jolts on the few non-degenerate groups).
    # A warmup→cosine decay to ~0 lets it settle near that mid-training optimum.
    # lr_scheduler=constant → scheduler is None → byte-for-byte the old behaviour, so
    # the pre-schedule runs stay reproducible.
    lr_scheduler_type = config.get("lr_scheduler", "constant")
    warmup_ratio = config.get("warmup_ratio", 0.0)
    # The training loop runs for the full max_steps, cycling the (reshuffled) dataset
    # across as many epochs as needed — each step consumes rollout_bs distinct queries,
    # so one epoch is floor(dataset/rollout_bs) steps and max_steps may exceed it. Size
    # the cosine over max_steps so the LR reaches ~0 exactly at the final step. Falls
    # back to one epoch when max_steps is unset.
    steps_per_epoch = dataset_size // rollout_bs
    total_train_steps = config.get("max_steps", steps_per_epoch)
    scheduler = None
    if lr_scheduler_type == "cosine":
        from transformers import get_cosine_schedule_with_warmup
        warmup_steps = int(warmup_ratio * total_train_steps)
        scheduler = get_cosine_schedule_with_warmup(
            optimizer, num_warmup_steps=warmup_steps, num_training_steps=total_train_steps
        )
        if accelerator.is_main_process:
            print(f"[train] cosine LR: peak={config['learning_rate']:.2e} "
                  f"warmup={warmup_steps} total={total_train_steps}")
    elif lr_scheduler_type != "constant":
        raise ValueError(f"unknown lr_scheduler {lr_scheduler_type!r} (expected constant|cosine)")

    global_step = 0
    best_eval_f1 = -1.0   # main-process only; tracks the best value of best_metric
    # Which eval metric `best/` is selected on (see _select_metric). Default to the
    # context-dependent f1 — the signal compression actually moves — falling back to
    # full-set f1 when no ctxdep subset is configured.
    best_metric = config.get("best_metric", "ctxdep_f1")
    if accelerator.is_main_process:
        if eval_steps > 0:
            sel_scope = "mean over dev sets" if len(eval_sets) > 1 else "single dev set"
            print(f"[eval] best/ checkpoint selected by: {best_metric} ({sel_scope})")
        else:
            print("[eval] held-out eval disabled (eval_steps=0); best/ will mirror last/")

    def _maybe_save_best(agg: float | None, step: int):
        """Main-process best/ checkpoint write (agg is None on non-main → no-op)."""
        nonlocal best_eval_f1
        if agg is None or agg <= best_eval_f1:
            return
        best_eval_f1 = agg
        best_path = output_dir / "best"
        best_path.mkdir(exist_ok=True)
        m = accelerator.unwrap_model(compressor)
        m.encoder.save_pretrained(best_path)
        m.save_head(best_path)  # classifier + pooling (attn_query) + pooling_config.json
        tokenizer.save_pretrained(best_path)
        print(f"  [eval] new best ({best_metric}={best_eval_f1:.4f}) -> {best_path}")

    episode_buffer = []

    num_procs = accelerator.num_processes
    rank = accelerator.process_index

    # Per-rank shard sizes: distribute the rollouts as evenly as possible. With
    # RLOO each of the rollout_bs queries is expanded into `group_size` rollouts,
    # so the batch actually sharded across ranks has rollout_bs * group_size items
    # (group_size == 1 for the single-sample algorithms → unchanged behaviour).
    total_rollouts = rollout_bs * group_size
    base = total_rollouts // num_procs
    rem = total_rollouts % num_procs
    shard_sizes = [base + (1 if i < rem else 0) for i in range(num_procs)]
    rank_start = sum(shard_sizes[:rank])

    # ---- Baseline eval before any training (step 0) ----
    # Measures the SFT-warm-started policy for reference only — no checkpoint is
    # written here; `best/` is owned by the in-loop eval. ALL ranks call run_eval
    # (the rollout is sharded + gathered); only main has the metrics afterward.
    # Skippable via eval_before_train (the in-loop eval still runs regardless).
    if eval_steps > 0 and eval_before_train:
        accelerator.wait_for_everyone()
        _evaluate_all(
            eval_sets, accelerator.unwrap_model(compressor), tokenizer, reader,
            max_seq_len, accelerator.device, lambda_c, accelerator, eval_bs,
            0, use_wandb, best_metric, tag="baseline",
        )
        accelerator.wait_for_everyone()

    # ---- Per-example SFT references for reward_mode="floor" (step 0) ----
    # The floor reward defends each example's own SFT quality, so it needs the
    # quality the SFT-warm-started compressor reaches per example — measured once
    # here, before any update, keyed by query. Computed only in floor mode (legacy
    # leaves train_refs empty → no extra pass). Independent of eval_before_train,
    # which only covers the dev sets, not the train set the floor is keyed on.
    # Computed for floor mode, and for budget mode only when its adaptive bonus is
    # ref-gated (compress_bonus>0 and gate_metric="ref"). Otherwise skipped (empty map).
    need_refs = reward_mode == "floor" or (
        reward_mode == "budget" and compress_bonus > 0 and gate_metric == "ref"
    )
    train_refs: dict = {}
    if need_refs:
        accelerator.wait_for_everyone()
        refs = compute_train_references(
            accelerator.unwrap_model(compressor), tokenizer, reader, dataset,
            max_seq_len, accelerator.device, accelerator, passage_batch_size=eval_bs,
        )
        if accelerator.is_main_process:
            train_refs = refs or {}
            print(f"[train] {reward_mode} reward: SFT references computed for {len(train_refs)} train examples")
        accelerator.wait_for_everyone()

    # Cycle the dataset so training runs for the full max_steps even when it exceeds
    # one epoch (steps_per_epoch). Each pass re-iterates the loader, reshuffling via its
    # dedicated generator (seeded identically on every rank → per-rank sharding stays
    # consistent across epochs). The global_step >= max_steps break below stops it.
    def _cycle_episodes(dl):
        while True:
            for item in dl:
                yield item

    for episode_dict in _cycle_episodes(loader):
        episode_buffer.append(episode_dict)
        if len(episode_buffer) < rollout_bs:
            continue

        # ---- Stage 1: Rollout — each rank processes its own shard (no gradient) ----
        # Bug 3 fix: episode_buffer is manually sharded across ranks so each GPU
        # processes a distinct subset instead of all ranks duplicating the full batch.
        #
        # RLOO: expand each query into `group_size` contiguous rollouts BEFORE
        # sharding. The same episode dict is repeated group_size times; rollout
        # sampling is stochastic (no-grad Categorical.sample), so the repeats become
        # independent samples of the same query. Contiguous grouping means the
        # rewards gathered later (in rank order, each rank's slice contiguous) line
        # back up as groups of group_size — exactly what compute_rloo_advantages
        # expects. group_size == 1 leaves the buffer untouched.
        expanded = (
            [ep for ep in episode_buffer for _ in range(group_size)]
            if group_size > 1 else list(episode_buffer)
        )
        my_buffer = expanded[rank_start:rank_start + shard_sizes[rank]]
        episode_buffer.clear()

        unwrapped = accelerator.unwrap_model(compressor)
        local_episodes = collect_rollouts(
            unwrapped, tokenizer, my_buffer, max_seq_len, accelerator.device,
            temperature=rollout_temperature,
        )

        # ---- Gather reward-relevant data; compute rewards on main process ----
        # Only lightweight Python objects (strings, ints) cross process boundaries —
        # episode tensors stay local for the update step.
        local_reward_info = [
            {
                "query": ep.query,
                # Empty context passed through as "" (no "[empty]" placeholder) to
                # match the eval harness + the step-0 floor references, so reward-time
                # quality is measured exactly as eval/reference measure it.
                "context": ep.compressed_text or "",
                "answer": ep.answer,
                "selected": ep.total_selected,
                "total": ep.total_sentences,
                "entropy_sum": ep.entropy_sum,
            }
            for ep in local_episodes
        ]
        if num_procs > 1:
            all_reward_info: list = [None] * num_procs
            dist.all_gather_object(all_reward_info, local_reward_info)
            flat_reward_info = [item for rank_data in all_reward_info for item in rank_data]
        else:
            flat_reward_info = local_reward_info

        # Per-step keep-ratio ceiling. global_step here is the pre-increment value
        # (incremented after the update below), so the first step uses τ=budget_start.
        # Identical on every rank (global_step is rank-synchronized).
        budget_ratio_step = (
            anneal_budget_ratio(
                global_step, max_steps_cfg, budget_start, budget_end,
                budget_anneal_end_ratio, budget_anneal_shape,
            )
            if (reward_mode == "budget" and budget_anneal)
            else budget_ratio
        )

        rewards_list = None
        reward_components = None  # main-process only; used for per-component logging
        if accelerator.is_main_process:
            predictions = reader.batch_generate(
                [d["query"] for d in flat_reward_info],
                [d["context"] for d in flat_reward_info],
            )
            reward_components = [
                compute_reward_components(
                    pred, d["answer"], d["selected"], d["total"], lambda_c, em_coef,
                    gate_metric, reward_mode, quality_penalty,
                    # floor / budget(ref-gate) mode: per-example SFT references from the
                    # step-0 pass, keyed by query (else empty map → (0.0, 0.0), unused).
                    *train_refs.get(d["query"], (0.0, 0.0)),
                    # budget mode params (ignored by legacy/floor). budget_ratio_step
                    # is the (optionally annealed) per-step τ ceiling.
                    budget_ratio=budget_ratio_step, r_0=r_0,
                    penalty_slope=penalty_slope, compress_bonus=compress_bonus,
                )
                for pred, d in zip(predictions, flat_reward_info)
            ]
            rewards_list = [c["reward"] for c in reward_components]
        container = [rewards_list]
        broadcast_object_list(container, from_process=0)
        rewards_list = container[0]

        # ---- Global-batch baseline ----
        # Advantages are computed once over the FULL rollout batch (all 64 rewards,
        # available on every rank after the broadcast above), then sliced per rank.
        # This is the key fix: the baseline is shared across ranks instead of each
        # rank drifting with its own local-shard statistics.
        full_rewards = torch.tensor(rewards_list, device=accelerator.device)
        if algo_name == "rloo":
            # Per-query leave-one-out baseline over each contiguous group_size block.
            full_advantages = compute_rloo_advantages(full_rewards, group_size)
        else:
            full_advantages = compute_advantages(
                full_rewards, normalize=(algo_name == "reinforce_plus")
            )
        my_advantages = full_advantages[rank_start:rank_start + shard_sizes[rank]]

        # ---- Stage 2: Update (with gradient) — each rank on its local episodes ----
        # Only REINFORCE++ reuses a rollout for multiple (off-policy) epochs; vanilla
        # REINFORCE and RLOO are single on-policy updates.
        epochs = algo.epochs_per_rollout if algo_name == "reinforce_plus" else 1
        last_loss = torch.tensor(0.0)
        grad_norm = torch.tensor(0.0)
        for _ in range(epochs):
            compressor.train()
            optimizer.zero_grad()
            lp_batch, ref_lp_batch, mask_batch, ent_batch = _recompute_log_probs(
                accelerator.unwrap_model(compressor), tokenizer, local_episodes,
                max_seq_len, accelerator.device, passage_bs,
                temperature=rollout_temperature,
            )
            ref = ref_lp_batch if algo_name == "reinforce_plus" else None
            last_loss = algo.compute_loss(
                lp_batch, my_advantages, mask_batch, ref_log_probs=ref, entropy=ent_batch
            )
            accelerator.backward(last_loss)
            # Gradients now differ across ranks (different local episodes) →
            # all_reduce correctly averages them into a full-batch gradient.
            if num_procs > 1:
                for p in accelerator.unwrap_model(compressor).parameters():
                    if p.grad is not None:
                        dist.all_reduce(p.grad, op=dist.ReduceOp.AVG)
            grad_norm = accelerator.clip_grad_norm_(compressor.parameters(), config.get("gradient_clip", 1.0))
            optimizer.step()

        global_step += 1
        if scheduler is not None:
            scheduler.step()
        if accelerator.is_main_process:
            n = len(reward_components)
            avg_r = sum(rewards_list) / len(rewards_list)
            avg_f1 = sum(c["f1"] for c in reward_components) / n
            avg_em = sum(c["em"] for c in reward_components) / n
            avg_compression = sum(c["compression_ratio"] for c in reward_components) / n
            # Per-sentence mean policy entropy over the full rollout batch. After an
            # SFT warm-start on the SAME documents the logits saturate, pushing this
            # toward 0 — i.e. near-deterministic sampling, so the group_size rollouts
            # barely differ and RLOO loses its within-group signal. Watching it
            # against group_std tells collapse (both →0) from healthy convergence.
            total_sents = sum(d["total"] for d in flat_reward_info)
            avg_entropy = (
                sum(d["entropy_sum"] for d in flat_reward_info) / total_sents
                if total_sents > 0 else 0.0
            )
            grad_norm_val = grad_norm.item() if torch.is_tensor(grad_norm) else float(grad_norm)
            # RLOO learns only from reward variance WITHIN a query's group — if the
            # group_size samples collapse to the same reward, the leave-one-out
            # advantage is ~0 and there is no gradient. Logging the mean within-group
            # std makes that failure mode visible (≈0 → policy not exploring).
            group_std = None
            if algo_name == "rloo":
                group_std = full_rewards.view(-1, group_size).std(dim=1).mean().item()
            group_std_str = f" | group_std={group_std:.4f}" if group_std is not None else ""
            # Continuous epoch: distinct queries consumed (global_step * rollout_bs)
            # over the dataset size — each step pulls exactly rollout_bs episodes.
            epoch = global_step * rollout_bs / max(dataset_size, 1)
            print(
                f"Step {global_step} (epoch {epoch:.3f}) | avg_reward={avg_r:.4f} | f1={avg_f1:.4f} | "
                f"em={avg_em:.4f} | compression={avg_compression:.4f} | "
                f"loss={last_loss.item():.4f} | grad_norm={grad_norm_val:.4f} | "
                f"entropy={avg_entropy:.4f}{group_std_str}"
            )
            if use_wandb:
                log_dict = {
                    "reward/total": avg_r,
                    "reward/f1": avg_f1,
                    "reward/em": avg_em,
                    "reward/compression_ratio": avg_compression,
                    "loss": last_loss.item(),
                    "grad_norm": grad_norm_val,
                    "policy/entropy": avg_entropy,
                    "advantage/mean": full_advantages.mean().item(),
                    "advantage/std": full_advantages.std().item(),
                    "lr": optimizer.param_groups[0]["lr"],
                    "train/epoch": epoch,
                    "train/global_step": global_step,
                }
                if group_std is not None:
                    log_dict["reward/group_std"] = group_std
                if reward_mode == "budget":
                    log_dict["reward/budget_ratio"] = budget_ratio_step
                wandb.log(
                    log_dict,
                    step=global_step,
                )

        if global_step % config.get("save_steps", 500) == 0 and accelerator.is_main_process:
            save_path = output_dir / f"step_{global_step}"
            save_path.mkdir(exist_ok=True)
            m = accelerator.unwrap_model(compressor)
            m.encoder.save_pretrained(save_path)
            m.save_head(save_path)  # classifier + pooling (attn_query) + pooling_config.json
            tokenizer.save_pretrained(save_path)

        # ---- Held-out eval + best-checkpoint selection ----
        # The condition is evaluated identically on every rank (global_step and
        # eval_steps are replicated), so all ranks reach the barriers together.
        # ALL ranks call run_eval (rollout is sharded + gathered); only main holds
        # the metrics afterward and owns checkpoint selection.
        if eval_steps > 0 and global_step % eval_steps == 0:
            accelerator.wait_for_everyone()
            agg = _evaluate_all(
                eval_sets, accelerator.unwrap_model(compressor), tokenizer, reader,
                max_seq_len, accelerator.device, lambda_c, accelerator, eval_bs,
                global_step, use_wandb, best_metric,
            )
            if accelerator.is_main_process:
                _maybe_save_best(agg, global_step)
            accelerator.wait_for_everyone()

        if global_step >= config.get("max_steps", 5000):
            break

    # ---- Final-step eval ----
    # The in-loop eval only fires on multiples of eval_steps, so when training stops
    # on a step that isn't such a multiple (max_steps not divisible by eval_steps, or
    # the dataset is exhausted first) the final policy is never measured. Run one more
    # eval here so the last step is logged too, mirroring the in-loop eval (including
    # best-checkpoint selection). Skip it when the last step already hit the in-loop
    # eval to avoid double-evaluating. ALL ranks call run_eval (rollout is sharded +
    # gathered); only main holds the metrics and owns checkpoint selection.
    if eval_steps > 0 and global_step > 0 and global_step % eval_steps != 0:
        accelerator.wait_for_everyone()
        agg = _evaluate_all(
            eval_sets, accelerator.unwrap_model(compressor), tokenizer, reader,
            max_seq_len, accelerator.device, lambda_c, accelerator, eval_bs,
            global_step, use_wandb, best_metric, tag="final",
        )
        if accelerator.is_main_process:
            _maybe_save_best(agg, global_step)
        accelerator.wait_for_everyone()

    # Save final checkpoint as `last/`. `best/` is owned by the eval loop above
    # (the eval-selected checkpoint) — don't overwrite it with the last model.
    if accelerator.is_main_process:
        m = accelerator.unwrap_model(compressor)
        last_path = output_dir / "last"
        last_path.mkdir(exist_ok=True)
        m.encoder.save_pretrained(last_path)
        m.save_head(last_path)  # classifier + pooling (attn_query) + pooling_config.json
        tokenizer.save_pretrained(last_path)
        # Fallback: if eval was disabled or never improved, `best/` may not exist —
        # save the final model there so downstream paths still resolve.
        if best_eval_f1 < 0:
            best_path = output_dir / "best"
            best_path.mkdir(exist_ok=True)
            m.encoder.save_pretrained(best_path)
            m.save_head(best_path)  # classifier + pooling (attn_query) + pooling_config.json
            tokenizer.save_pretrained(best_path)
        print("RL training complete.")
        if use_wandb:
            wandb.finish()


if __name__ == "__main__":
    setproctitle.setproctitle("lean-rl")
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", required=True)
    parser.add_argument("--algorithm", choices=["reinforce", "reinforce_plus"], default=None,
                        help="Override algorithm from config")
    args = parser.parse_args()
    with open(args.config) as f:
        config = yaml.safe_load(f)
    if args.algorithm:
        config["algorithm"] = args.algorithm
    train(config)
