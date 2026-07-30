# Data

Small random samples of the two training files, enough to run the full pipeline. The
complete corpora are not distributed here.

| File | Bundled | Full run |
|---|---|---|
| `sft/hotpotqa_train.jsonl` | 500 passages | 361,788 passages |
| `rl/hotpotqa_nq_train.jsonl` | 200 episodes | 118,153 episodes |

Both were drawn uniformly at random with seed 42 rather than sliced from the head, so
the label and dataset mix reflects the full files.

To use your own data, point `train_data_path` in the corresponding config at a file in
the schema below.

## `sft/hotpotqa_train.jsonl`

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

`sentences[0]` carries the title folded in as `"{title}\n{first sentence}"` — what
`src/utils/text.py:prepend_title` produces, and the same convention the RL data uses.
`labels[i] = 1` iff sentence `i` is a supporting fact; `len(labels) == len(sentences)`.

HotpotQA (fullwiki, train) with supporting-fact annotations, balanced at the passage
level and answer-augmented. Positive rate over sentences in the sample is ~17%.

Leaving `train_data_path` unset builds the train set from HuggingFace
`hotpotqa/hotpot_qa` (`fullwiki`) with no balancing — see
`src/sft/dataset.py:HotpotQASFTDataset._build_samples`.

## `rl/hotpotqa_nq_train.jsonl`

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

`passages` is sentence-split offline so the loader is a plain JSON parse — splitting
118k episodes at startup is otherwise the init bottleneck. The reference files were
split with spaCy `en_core_web_sm` using only the `senter` pipe, then title-folded with
`prepend_title`; any splitter works if applied consistently across both stages.
`answer` is the list of accepted golds, over which EM/F1 reduce with `max`. The bundled
file has 5 passages per episode.

HotpotQA (70,601) + Natural Questions (47,552), concatenated and shuffled with seed 42.
Contriever retrieved the top-5 Wikipedia passages per question.

Two properties are deliberate:

1. **Retrieved, not gold, context.** The answer appears in only ~50–60% of episodes.
   Gold context makes the compression/quality trade-off easier than what the policy
   faces at inference time.
2. **Context-dependent subset (`ctxdep`).** Episodes the reader answers correctly with
   no context at all were removed. Their reward is flat with respect to compression, so
   they give no gradient signal and bias the policy toward over-compression.

Retrieval and the ctxdep filtering are preprocessing steps, not part of this repository;
reproducing them needs a Wikipedia passage index, which is not distributed here.

Leaving `train_data_path` unset falls back to `HotpotQARLDataset`, which builds
gold-context episodes from HuggingFace `hotpotqa/hotpot_qa` (`fullwiki`).
