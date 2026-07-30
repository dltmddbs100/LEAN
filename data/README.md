# Data

This repository ships **small random samples** of the two training files, enough to
exercise the full pipeline end to end. The complete corpora are not distributed here.

| File | Bundled | Full run |
|---|---|---|
| `sft/hotpotqa_train.jsonl` | 500 passages | 361,788 passages |
| `rl/hotpotqa_nq_train.jsonl` | 200 episodes | 118,153 episodes |

Both samples were drawn uniformly at random with seed 42, not sliced from the head,
so their label / dataset mix reflects the full files.

To train on your own data, point `train_data_path` in `configs/sft_config.yaml` or
`configs/rl_config.yaml` at a file in the corresponding schema below. Nothing else
needs to change.

---

## `sft/hotpotqa_train.jsonl` — sentence-level supervision

One line per passage:

```json
{
  "query": "Among Gogea Mitu and Gheorghe Mureșan, who is the tallest man in Romania?",
  "sentences": [
    "Manute Bol\nManute Bol (; October 16, 1962 – June 19, 2010) was a Sudanese-born American basketball player and political activist.",
    " Listed at 7 ft tall, he was the tallest player in the history of the National Basketball Association, along with Gheorghe Mureșan.",
    " ..."
  ],
  "labels": [0, 1, 0]
}
```

- `sentences[0]` carries the passage title folded in as `"{title}\n{first sentence}"`.
  This is what `src/utils/text.py:prepend_title` produces, and the RL data
  uses the same convention — keep it consistent or the two stages see different inputs.
- `labels[i] = 1` iff sentence `i` is a supporting fact for `query`. `len(labels)` must
  equal `len(sentences)`.

**Provenance.** HotpotQA (fullwiki, train split) with supporting-fact annotations, then
(a) balanced at the passage level so positive and negative passages appear in roughly
equal numbers, and (b) answer-augmented. Positive rate over sentences in the bundled
sample is ~17%.

Leaving `train_data_path` unset instead builds the train set directly from HuggingFace
`hotpotqa/hotpot_qa` (`fullwiki`) with no balancing — see
`src/sft/dataset.py:HotpotQASFTDataset._build_samples`.

---

## `rl/hotpotqa_nq_train.jsonl` — RL episodes

One line per episode:

```json
{
  "query": "Robert Michael Manne is a Vice-Chancellor's Fellow at a universtiy that was established in what year?",
  "answer": ["1964"],
  "passages": [
    ["Robert Manne\nRobert Manne Robert Michael Manne (born 31 October 1947) is an Emeritus Professor ...",
     "He is a leading Australian public intellectual.",
     "..."],
    ["...", "..."]
  ]
}
```

- `passages` is a list of passages, each already **sentence-split offline** — the loader
  (`src/rl/dataset.py:load_presplit_episodes`) is a plain JSON parse, which matters
  because splitting 118k episodes at startup is otherwise the init bottleneck. The
  reference files were split with spaCy `en_core_web_sm` using only the `senter` pipe
  (`ner`/`tagger`/`parser`/`lemmatizer` disabled), then title-folded with
  `src/utils/text.py:prepend_title`. Any sentence splitter works as long as it is
  applied consistently across both training stages.
- `answer` is the list of accepted gold strings; EM/F1 reduce with `max` over the list.
- The bundled file has 5 passages per episode (top-5 retrieval).

**Provenance.** HotpotQA (70,601) + Natural Questions (47,552), concatenated and shuffled
with seed 42. For each question, Contriever retrieved the top-5 Wikipedia passages, which
were then sentence-split and cached in the shape above.

Two properties are deliberate:

1. **Retrieved, not gold, context.** The answer is present in the context in only ~50–60%
   of episodes. Training on gold context (where the answer is almost always present) makes
   the compression/quality trade-off easier than what the policy faces at inference time.
2. **Context-dependent subset (`ctxdep`).** Episodes the reader answers correctly with *no
   context at all* (no-context EM = 1) were removed. On those episodes the reward is flat
   with respect to compression — the reader answers from parametric knowledge either way —
   so they contribute no gradient signal and bias the policy toward over-compression.

Retrieval and the ctxdep filtering are preprocessing steps and are not part of this
repository; the files above are their output. Reproducing them requires a Wikipedia
passage index, which is not distributed here.

Leaving `train_data_path` unset falls back to `HotpotQARLDataset`, which builds
gold-context episodes from HuggingFace `hotpotqa/hotpot_qa` (`fullwiki`).
