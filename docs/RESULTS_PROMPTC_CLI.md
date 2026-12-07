# Results: the prompt compiler, a second seed, a second family, and the retrieval arm

Follows `RESULTS_PROMPT_REALESTATE.md` (frozen gate
`PREREGISTRATION_PROMPT_REALESTATE.md`, amendment 1).
Tool: `harness/promptc.py` — `compile`, `eval`, `bench`, `build-squad`.
Runs: `scripts/run_promptc_experiments.sh`, `scripts/run_promptc_fix.sh`.
Raw: `results/promptc/*.json`, adapters in `results/promptc/<run>/`.
One RTX 4060 8 GB. SQuAD 1.1, 1,200 train / 300 held-out, split by article title,
same construction and same 400-token budget as the frozen gate.

## The compiler

`promptc compile --task task.json --data train.jsonl --out adapter/` returns a
LoRA plus a manifest. It patches `q/k/v/o` under `model.layers` and uses the
model's own chat template, so a new family only needs `--model`.

| model | params | adapter | steps | wall clock | train peak |
|---|---|---|---|---|---|
| Qwen2.5-1.5B | 2.18M | **4.42 MB** | 400 | **17.6 min** | 3.64 GiB |
| SmolLM2-1.7B | 3.15M | **6.35 MB** | 300 | **20.6 min** | 3.7 GiB |

"~4 MB" is model-dependent: it is the LoRA of q/k/v/o at rank 8, so it scales with
hidden size (4.4 MB at 1.5B, 6.4 MB at 1.7B with 24 layers and 2,048 hidden).

## Experiment 1 — second seed (Qwen2.5-1.5B, seed 2025)

| arm | contract | `json_ok` | answer EM | evidence acc | **joint** | gold in window |
|---|---|---|---|---|---|---|
| `adapt@B` (head) | weights | 0.983 | 0.523 | 0.597 | **0.507** | 0.733 |
| `adapt@B` (lex) | weights | 0.973 | 0.640 | 0.797 | **0.613** | 0.993 |
| `base_short@B` (head) | prompt | 0.840 | 0.307 | 0.277 | **0.217** | 0.587 |
| `base_short@B` (lex) | prompt | 0.797 | 0.427 | 0.527 | **0.340** | 0.977 |
| `base_contract@B` (head) | prompt | 0.973 | 0.207 | 0.340 | **0.197** | 0.360 |
| `adapt+contract@B` (head) | both | 0.997 | 0.303 | 0.347 | **0.303** | 0.360 |
| `base`, no contract (head) | none | **0.000** | 0.000 | 0.000 | **0.000** | 0.733 |

Seed 2025 reproduces seed 1234: head `adapt@B` **0.507** against the frozen
**0.540** (-3.3 pp), with `gold_in_window` identical at 0.733 and the
contract-in-prompt arm at 0.197 against the frozen 0.187. The budget effect is
unchanged: at the same 400 tokens, `adapt+contract@B` 0.303 vs `adapt@B` 0.507.

## Experiment 2 — second model family (SmolLM2-1.7B, seed 2025)

| arm | contract | `json_ok` | answer EM | evidence acc | **joint** | gold in window |
|---|---|---|---|---|---|---|
| `adapt@B` (head) | weights | **0.993** | 0.480 | 0.583 | **0.463** | 0.717 |
| `adapt@B` (lex) | weights | 0.987 | 0.590 | 0.793 | **0.567** | 0.990 |
| `base_short@B` (head) | prompt | 0.937 | 0.180 | 0.170 | **0.070** | 0.560 |
| `base_short@B` (lex) | prompt | 0.950 | 0.357 | 0.303 | **0.147** | 0.977 |
| `base_contract@B` (head) | prompt | 0.947 | 0.093 | 0.213 | **0.053** | 0.310 |

A different architecture, tokenizer (atomic digits, 32 KV heads) and chat
template compiles on the first attempt with no code change: **0.463 joint with a
10-token instruction**, against **0.070** for the same model carrying its own
prompt. The effect is larger here (+39.3 pp) because the base is weaker at the
copy-and-cite procedure, not because its JSON is worse (0.937 already).

## Experiment 3 — the retrieval arm (which pitch)

Lexical sentence selection replaces head truncation at the same total budget, so
the gold sentence is in the window for **both** arms and token volume stops being
the obvious explanation.

| | gold in window | joint | gap |
|---|---|---|---|
| Qwen: `adapt@B` lex | 0.993 | **0.613** | |
| Qwen: `base_short@B` lex | 0.977 | **0.340** | **+27.3 pp** |
| Qwen: `base_short@B` lex, budget 510 | 0.993 | **0.337** | **+27.6 pp** |

(The 510 arm is the budget control: 485 total prompt tokens vs the adapter's 375,
of which only ~14 are extra evidence because the rules block is still there.)
| Smol: `adapt@B` lex | 0.990 | **0.567** | |
| Smol: `base_short@B` lex | 0.977 | **0.147** | **+42.0 pp** |

The control that settles it: the base at a **24% larger total budget** (485 tokens
against the adapter's 375; ~14 more *evidence* tokens, since it still carries its
rules) and at the same gold availability (0.993) moves from 0.340 to **0.337** -
no change. The adapter wins with fewer total tokens,
and it wins on the two fields that need a procedure rather than a summary:
answer exactness **0.467 -> 0.640** and cited-sentence accuracy **0.500 ->
0.797**.

**So the retrieval arm does not demote the pitch to latency.** It removes the
"more evidence" explanation and leaves the stronger one: the compiler teaches
verbatim copying, citation indexing and the abstain rule, which chunking cannot
supply. Retrieval shrinks the *budget* argument (+24.7 pp at frozen head
truncation) but the *contract* argument grows under the realistic setting.

## Latency and KV, measured

`promptc bench`, first held-out document, prefill median of five, no KV reuse:

| model | prompt | tokens | prefill | KV per request |
|---|---|---|---|---|
| Qwen2.5-1.5B | minimal (adapter) | 405 | **72.1 ms** | **11.61 MB** |
| Qwen2.5-1.5B | rules only | 514 | 95.3 ms | 14.74 MB |
| Qwen2.5-1.5B | contract | 664 | **116.2 ms** | **19.04 MB** |
| SmolLM2-1.7B | minimal (adapter) | 427 | **67.9 ms** | **83.95 MB** |
| SmolLM2-1.7B | rules only | 543 | 81.9 ms | 106.76 MB |
| SmolLM2-1.7B | contract | 708 | **97.1 ms** | **139.20 MB** |

Per request against the contract-in-prompt baseline:

| model | tokens freed | prefill | KV |
|---|---|---|---|
| Qwen2.5-1.5B | **259** | 116.2 → 72.1 ms (**-44.0 ms, -37.9%**) | 19.04 → 11.61 MB (**-7.43 MB, -39%**) |
| SmolLM2-1.7B | **281** | 97.1 → 67.9 ms (**-29.2 ms, -30.1%**) | 139.20 → 83.95 MB (**-55.25 MB, -40%**) |

The adapter is not free at inference: the same 405-token prompt costs 67.3 ms
without it and 72.1 ms with it (**+4.8 ms, +7.1%** at 1.5B; +3.8 ms, +5.9% at
1.7B). It is a net prefill saving of 38% only because it removes 259 tokens.

## Verdict on the two pitches

**Accuracy/contract reliability is the primary pitch; latency and KV are a
second, unconditional one.** They are not alternatives - the same adapter
delivers both - but if one has to lead, it is the contract: at equal retrieval
quality and equal-or-more evidence, the base model is 27 to 42 points behind, and
with no contract in the prompt at all it produces valid JSON on **0.000** of
items. The latency/KV claim is hardware- and prompt-length-dependent and would
vanish for a 10-token system prompt; the contract claim would not.

Recommended framing for the tool: *"compile your output contract once, get exact
spans and citations at zero prompt cost"*, with prefill/KV as the measured
secondary. Selling it as a context-budget trick undersells it and invites the
retrieval objection that the data above answers.

## Harness bug found and fixed during this run

`render_system` appended a generic schema-and-rules block on top of a task whose
`system` already was the whole contract, inflating the frozen 240-token prompt to
**353 tokens**. The first contract-arm numbers (gold-in-window 0.23 instead of
0.36) were wrong for that reason and were re-run after adding `append_schema:
false` to the task. The minimal-prompt arms were never affected: their overhead
is 34 tokens, and their gold-in-window (0.733) matched the frozen gate exactly,
which is how the bug was localised. Pre-fix numbers are not used anywhere above.

## Experiment 4 — nested schema at the 200-pair bar

The usability question: does the compiler work when a developer supplies **200
pairs**, not 1,200, on a task it was not built for? Task: Python source -> nested
API card, unrelated to SQuAD, with gold computed by `ast` from exactly the
prefix the model is shown (no annotation, no substring heuristics):

```json
{"module": {"name": "<file stem>", "kind": "module"},
 "imports": {"stdlib": [], "third_party": [], "local": []},
 "functions": [{"name": "", "params": [], "is_async": false,
                "returns": null}]}
```

200 training files, 200 held-out files, rank 8, 300 steps, batch 4, 5.4 min.
The contract is the generic `schema` + two worked examples path (362 tokens),
not the SQuAD shortcut.

| arm | `json_ok` | module | imports | functions | **joint** |
|---|---|---|---|---|---|
| `base`, contract in prompt | 0.705 | 0.620 | 0.045 | 0.135 | **0.000** |
| `base`, minimal prompt | 0.000 | 0.000 | 0.000 | 0.000 | **0.000** |
| `adapter`, minimal prompt | **0.975** | 0.965 | 0.540 | 0.780 | **0.500** |
| `adapter` + contract in prompt | 0.990 | 0.985 | 0.460 | 0.535 | **0.285** |

- **It compiles at 200 pairs.** 97.5% of held-out files produce a schema-valid
  nested object and **50% are exactly right**, against **0%** for the same model
  carrying its own contract - which formats 70% of the time and still gets no
  object right.
- **The residual is world knowledge, not format.** `imports` is the weak field
  (0.540): deciding whether `scipy` is stdlib, third-party or a sibling file is a
  fact about the world, and 200 pairs do not teach it. `module` (0.965) and
  `functions` (0.780) are copies and are learned.
- **Adding the contract back on top hurts** (0.500 -> 0.285 joint), the same
  zero-sum effect as SQuAD, now on a task that never had a budget arm.

## Experiment 5 — rank sweep (2 / 4 / 8 / 16)

150 steps, batch 4, seed 2025, all arms identical within a task. SQuAD is the
lexical-retrieval arm (rules in the prompt, gold-in-window 0.99); nested is the
minimal-prompt arm on 200 held-out files.

| rank | adapter | params | SQuAD joint (lex) | nested joint | prefill overhead |
|---|---|---|---|---|---|
| 2 | **1.15 MB** | 544,768 | **0.610** | **0.490** | **+3.4 ms** |
| 4 | 2.24 MB | 1,089,536 | 0.563 | 0.490 | - |
| 8 | 4.42 MB | 2,179,072 | 0.627 | 0.510 | +4.3 ms |
| 16 | 8.78 MB | 4,358,144 | 0.570 | 0.460 | - |

**Rank 2 holds.** No arm is separated by more than 0.07, the order is not
monotonic, and at n=300 the standard error on a 0.55 joint rate is 2.9 pp, so
nothing here is resolved beyond noise. On this evidence the capacity of a rank-8
adapter is **not** the binding constraint for a format/rules contract.

**The overhead does shrink, but not four-fold.** Rank 2 costs **+3.4 ms** and
rank 8 **+4.3 ms** on the same 405-token prompt: an 8x parameter difference buys
**0.9 ms**, because the cost is dominated by the per-layer launch of the extra
matmuls, not their size. Dropping rank is a **memory** decision (-3.3 MB), not a
latency one.

Default recommendation: **rank 4 (2.24 MB)** as the robust middle, **rank 2
(1.15 MB)** where size matters; there is no measured reason to pay for rank 8.

## Experiment 6 — off-the-shelf retrievers (the last unmeasured pitch claim)

The earlier lexical selector was hand-rolled. These are standard components:
**`rank_bm25` Okapi BM25** and **`sentence-transformers/all-MiniLM-L6-v2`** with
the documented recipe (mean pooling under the attention mask, L2 normalise,
cosine). Same items, same 400-token budget, same arms.

| retriever | gold in window: base / adapter | base joint | **adapter joint** | gap |
|---|---|---|---|---|
| hand-rolled IDF overlap | 0.977 / 0.993 | 0.340 | 0.613 | **+27.3 pp** |
| **BM25 (rank_bm25)** | 0.980 / 0.993 | 0.320 | **0.607** | **+28.7 pp** |
| **MiniLM dense (cosine)** | 0.993 / 0.997 | 0.330 | **0.653** | **+32.3 pp** |

Three independent retrievers, and the gap moves by 5 pp around 0.30 with no
overlap in the arms' ranges. Retrieval at this granularity is essentially solved
for both arms (gold in window >= 0.977 everywhere), which is exactly what makes
the comparison diagnostic: **the advantage is not retrieval, it is what the model
does once the evidence is there.** The dense arm is the strongest measured
configuration so far at **0.653** joint.

## Merge: zero adapter overhead, adapter still the artifact

`eval`/`bench --merge` bakes each LoRA into its base weight
(`W <- W + (alpha/r) B A`, float32) and puts plain `nn.Linear` back, over 112
layer-projections.

| | prefill, 405-token prompt | vs base |
|---|---|---|
| base | 67.0 ms | - |
| adapter, LoRA modules | 71.5 ms | **+4.3 ms** |
| adapter, merged | 67.6 ms | **+0.6 ms** |

Outputs are **39/40 identical** to the unmerged arm; the single difference is a
near-tie the adapter resolves differently under float rounding (`"northwest"`
vs `"north northeast"`), and joint is unchanged at 0.600 on that 40-item check.
So the launch-bound +4.3 ms is entirely removable for a single-task deployment:
compile once, ship 1.15-2.24 MB, merge at load, pay nothing per request. The
trade is that a merged model cannot swap adapters at runtime - which is the right
trade for an edge deployment and the wrong one for a multi-tenant server.

## Experiment 7 — corpus-scale retrieval noise

Within-article selection is tidy: the gold sentence is nearly always in the
window. Real retrieval is not. Here **all 20,958 unique SQuAD paragraphs**
(train + validation) go into a single MiniLM index, each held-out question
retrieves globally, and the model is handed only the top-k paragraphs - so a
miss now means a whole paragraph of somebody else's text, not a shuffled
distractor sentence. 300 questions, one seed, same adapter throughout.

| | k=1 (hit 54.3%) | | k=3 (hit 72.0%) | |
|---|---|---|---|---|
| arm | base | **adapter** | base | **adapter** |
| `json_ok` | 0.993 | **1.000** | 1.000 | **1.000** |
| joint, all items | 0.220 | **0.353** | 0.270 | **0.437** |
| **joint, gold retrieved** | 0.405 | **0.650** | 0.375 | **0.606** |
| **abstains on a miss** | 0.241 | **0.818** | 0.214 | **0.738** |
| answers anyway on a miss | 0.759 | **0.182** | 0.786 | **0.262** |
| **contract joint** (answer when present, abstain when not) | 0.330 | **0.727** | 0.330 | **0.643** |

**The accuracy gap survives retrieval noise.** On items where retrieval did find
the paragraph, the adapter is **+24.5 pp** (k=1) and **+23.1 pp** (k=3) over the
same model carrying the rules - the same order as the +32.3 pp measured within
an article, so the pitch is not an artefact of clean windows.

**Abstention is the larger effect, and it only appears here.** Told to say
`NOT_STATED` when the text does not answer the question, the base model does so
on **24%** of genuine misses: it answers three times out of four from a paragraph
that does not contain the answer. The adapter abstains **82%** of the time. That
is the difference between a JSON formatter and something you can put in front of
a retrieval pipeline - a wrong citation is worse than a refusal, and the
within-article test could not see this at all because gold was always present.

**More retrieved paragraphs are not better.** k=3 raises hit rate from 54% to
72% but *lowers* per-hit accuracy (adapter 0.650 -> 0.606, base 0.405 -> 0.375):
two distractor paragraphs in a 600-token window cost about as much as the extra
recall gains. Both arms degrade together, so this is context noise, not an
adapter weakness.

Caveat on the metric: `gold_in_window` in the eval JSON reports ~1.0 here because
it checks the citation index is in range, not that the text is present; the hit
rates in the table come from the retriever and are the ones to use.

## Harness bugs found while running these

1. **Generation cap.** `eval` capped generation at 24 tokens, enough for SQuAD's
   ~15-token answer and far too short for an ~80-token nested object, so every
   nested arm - including an adopter at training loss 0.0002 - scored
   `json_ok 0.000`. Now `--max-new`, default 192. This is exactly the failure the
   200-pair test was for: the SQuAD task could not have exposed it.
2. **Long-target memory.** A nested answer makes the head output ~5x larger than
   a copy, which returned the training step to the VRAM cliff (7.7 GiB, 5x
   slower). Fixed by keeping the head output in bf16 and training at batch 4:
   **1.1 s/step, ~2.8 GiB**.
3. **Nested grading.** `per_key` compared `str(dict)`, so key order alone failed a
   correct object; replaced by a recursive structural compare with float
   tolerance.
4. `module.name` would have been unlearnable by construction - the file stem is
   not in the source - so the input now carries a `# path:` header.

## Non-claims

- One card, one dataset, two models, two seeds for one of them. No generality
  claim beyond "the mechanism is not Qwen-specific".
- Lexical selection is a stand-in for a retriever, not a retriever: no embeddings,
  no reranker, no chunking of a long corpus. It equalises gold availability, which
  is all the argument needs.
- Both base and adapter arms see the same items; the adapter saw 1,200 *other*
  items from other articles. This is "one compile replaces a per-request prompt",
  not "the same model without training".
- The contract is a format-and-procedure task. A knowledge or reasoning prompt is
  the wrong thing to compile (`RESULTS_LATENT_BANDWIDTH.md`).
