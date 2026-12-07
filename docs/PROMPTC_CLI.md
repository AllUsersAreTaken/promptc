# promptc — compile a prompt into a 4 MB adapter

`harness/promptc.py` compiles an invariant prompt (a system prompt, a JSON
schema, worked examples) into one rank-8 LoRA that reproduces the contract from a
10-token instruction. One adapter per **task**, reused on every request and every
document; it is not the per-document internalisation line.

```
promptc build-squad --out data/promptc          # or bring your own *.jsonl
promptc compile --task task.json --data train.jsonl --out adapter/
promptc eval    --task task.json --data test.jsonl --adapter adapter/ \
                --system minimal --budget 400 --select bm25   # or dense, bge, lex
promptc bench   --task task.json --data test.jsonl --adapter adapter/
promptc bench   --task task.json --data test.jsonl --adapter adapter/ --merge
```

## Input: `task.json`

```json
{
  "system":  "<the invariant prompt you send today>",
  "short":   "<optional: same rules, no worked examples>",
  "minimal": "<the 10-token instruction that replaces it>",
  "schema":  {"a": "verbatim span", "e": "1-based sentence index, 0 if absent"},
  "examples": [{"input": "...", "output": {"a": "...", "e": 2}}]
}
```

Records are JSON lines. Either a plain input, or numbered units for budgeted
selection:

```json
{"text": "input text", "answer": {...}}
{"units": ["sentence one", "sentence two"], "query": "...", "answer": {...}}
```

`compile` trains on `--system` (use `minimal` for the product shape: the contract
is being moved into the weights, so it must not also be in the training prompt).
`eval --system {contract|short|minimal}` sets what is actually sent, which is how
the budget arms are built.

## Output of `compile`

| file | contents |
|---|---|
| `adapter.pt` | LoRA A/B in bf16, **2.18M params, 4.42 MB** for rank 8 on q/k/v/o of every layer |
| `manifest.json` | model, rank, alpha, params, bytes, steps, seconds, seed, the minimal instruction |

Model-agnostic: it patches `q/k/v/o` under `model.layers` and uses the model's own
chat template, so a different family only needs `--model`.

## What it reports

- `json_ok`: reply parses and contains every schema key.
- `per_key`: field-level exact match (case/punctuation/article-normalised).
- `joint`: every field right.
- `mean_prompt_tokens`, `gold_in_window` (when units are supplied).
- `bench`: prefill ms (median of 5) and KV bytes for contract / short / minimal
  prompts, with and without the adapter loaded.

## Measured at the 200-pair bar

A nested-schema task it was not built for (Python source -> API card, gold from
`ast`), 200 training files, 200 held out, rank 8, 300 steps, 5.4 min:
**`json_ok` 0.975, joint 0.500**. The same model carrying the contract itself:
`json_ok` 0.705, **joint 0.000**. The residual is `imports` classification
(0.540) - a fact about the world, not a format.

## Merge (zero adapter overhead)

`--merge` on `eval`/`bench` bakes the LoRA into the base weights
(`W += (alpha/r) BA`) and restores plain linears: prefill overhead goes from
**+4.3 ms to +0.6 ms**, outputs stay 39/40 identical, and the adapter file is
still the thing you ship. Use it for single-task edge deployments; keep the
unmerged path when one process must swap adapters per request.

## Retrieval

`--select bm25` uses `rank_bm25`; `--select dense` uses
`sentence-transformers/all-MiniLM-L6-v2` (mean-pooled, cosine); `--select bge`
uses `BAAI/bge-small-en-v1.5`. On SQuAD at budget 400 the base scores 0.320
(BM25) / 0.330 (dense) and the adapter 0.607 / 0.653: the contract gain does not
depend on which retriever fills the window.

## Rank

`--rank` 2/4/8/16 measured 0.610 / 0.563 / 0.627 / 0.570 on SQuAD and 0.490 /
0.490 / 0.510 / 0.460 nested: **no resolved difference**. Sizes are 1.15 / 2.24 /
4.42 / 8.78 MB. Prefill overhead is +3.4 ms at rank 2 and +4.3 ms at rank 8, so
rank is a memory knob. Default **4**; use **2** at 1.15 MB where size matters.

## Abstention under real retrieval noise

With one MiniLM index over 20,958 SQuAD paragraphs, the same question answered
from the global top-1 paragraph (gold present 54% of the time):

| | base + rules | adapter |
|---|---|---|
| joint when gold retrieved | 0.405 | **0.650** |
| abstains (`NOT_STATED`) on a miss | 0.241 | **0.818** |
| contract joint (answer if present, else abstain) | 0.330 | **0.727** |

This is the deployment-shaped number: the base answers from a paragraph that
does not contain the answer 76% of the time, the adapter refuses 82%. A wrong
citation is worse than a refusal, and 200-1,200 pairs are enough to compile that
behaviour.

## Honest limits

- `eval --max-new` must exceed the length of your JSON answer (default 192). A
  cap shorter than the answer truncates every object and reports 0% - the bug
  that hid the nested result until it was fixed.
- It compiles the **contract**, not knowledge or reasoning. Expect fields that
  need world knowledge (is `scipy` stdlib? is this city in France?) to stay weak
  at a few hundred pairs; that is a data question, not a rank question. The earlier gate
  (`RESULTS_LATENT_BANDWIDTH.md`) is the evidence that adapters buy marginal
  information and lose joint exactness, so a body of facts is the wrong thing to
  put here; a format and a set of rules is the right thing.
- It needs input/output pairs, not only examples. A handful of examples defines
  the contract; generalisation comes from the pairs. With fewer than ~100 pairs
  the adapter memorises them and `eval` on those same pairs measures memorisation.
- One model, one rank, one learning rate are exposed as flags, not tuned
  automatically.
- Adapters do not compose: loading two replaces the last.

## Measured on this card

RTX 4060 8 GB, 1,200 records, batch 8:

| model | adapter | steps | compile | per request vs a 259-token contract |
|---|---|---|---|---|
| Qwen2.5-1.5B | 4.42 MB (2.18M) | 400 | **17.6 min** | prefill -44.0 ms (-37.9%), KV -7.43 MB (-39%), 259 tokens freed |
| SmolLM2-1.7B | 6.35 MB (3.15M) | 300 | **20.6 min** | prefill -29.2 ms (-30.1%), KV -55.25 MB (-40%), 281 tokens freed |

Training loss is at 0.03 by step 200 (token accuracy 0.985), so the CLI default of
300 steps is converged. The adapter costs **+4.8 ms** of prefill on the same
prompt (+7.1% at 1.5B), so the prefill saving is a net 38% only because the
contract tokens are gone. Full tables, both seeds, both families and the
retrieval arm: [`RESULTS_PROMPTC_CLI.md`](RESULTS_PROMPTC_CLI.md).
