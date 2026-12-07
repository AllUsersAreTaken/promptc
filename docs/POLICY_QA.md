# promptc, end to end: local support-ticket triage with policy grounding

A compiled prompt replaces a support contract: **one 2.24 MB adapter** for a 1.5B
model, trained on 264 pairs, in 116 seconds on one RTX 4060. Every number below
comes from `build/policy_qa_v1/gate.json`, `bench.json` and `eval_merged.json` on
this machine.

## 1. The contract

`data/promptc/task_policy.json` holds the developer's existing prompt: category
taxonomy, "copy the policy sentence word for word", the `NOT_STATED / -1`
abstention rule, and two worked examples (448 tokens with the schema and rules).

## 2. Real tickets, authored policy

Tickets are real: the Bitext customer-support set (26,872 rows, each with a
category, an intent and a customer instruction). Policy text is authored here,
one sentence per intent, so the gold answer is exact rather than model-generated.
Each record shows the 8 policy sentences a dense retriever ranks highest for the
ticket and asks for `{category, answer, sentence_idx}`.

- 314 pairs: 202 answerable, **112 negatives (35.7%)** built by retrieving the
  window from a *different* category - the wrong-chunk case in production.
- Dense retrieval put the gold sentence in the top 8 for **314 of 320** tickets;
  6 were dropped (1.9%).

## 3. `promptc synth`

Two sources, both measured:

| source | pairs | valid JSON | agreement with gold |
|---|---|---|---|
| existing logs (`--source labels`) | 314 / 314 | 1.00 | 1.00 (they are the labels) |
| teacher = base model + full contract, 50 items | 50 / 50 | **1.00** | **0.30** |

The teacher path is honest about its ceiling: the 1.5B model asked with the full
contract gets **30%** of answers exactly right, so distilling *itself* teaches
nothing beyond its own accuracy. `synth` is only worth running with a stronger
teacher or real logs - which is exactly what the flag design says.

## 4. `promptc compile`

264 train / 50 held-out, rank 4, 300 steps, batch 4, **116 s**:

```
Eval (n=50 held-out, 9 misses):
  metric           base + prompt  compiled (minimal)
  json_ok                   1.00                1.00  (+0.00)
  hit_joint                 0.29                0.93  (+0.63)
  miss_abstain              0.44                0.89  (+0.44)
  contract_joint            0.32                0.92  (+0.60)
PASS - wrote build/policy_qa_v1/adapter.pt (2.24 MB)
```

The base model with its own 448-token contract gets **29%** of answerable tickets
exactly right (category + sentence + index) and abstains on only **44%** of the
unanswerable ones. The adapter, given four words, gets **93%** and **89%**.

The gate earned its place immediately: an earlier run trained on the full
contract but evaluated with the minimal instruction and scored **`json_ok` 0.00
despite training loss 0.0005** - the adapter had learned "contract -> JSON", not
"short instruction -> JSON". `compile` now defaults to training on the minimal
prompt, because the adapter is meant to *replace* the contract, not require it.

## 5. Merge and cost

`eval --merge` reproduces the gate exactly (**joint 0.92**), and on the same
request:

| | prompt tokens | prefill | KV cache |
|---|---|---|---|
| base + contract | 448 | 79.1 ms | 12.85 MB |
| adapter + minimal, merged | **194** | **42.1 ms** | **5.56 MB** |

**-254 tokens (-57%), -37 ms prefill (-47%), -7.3 MB KV (-57%)** per request,
with better answers. These are prefill-only numbers for one 194/448-token prompt.

## 6. `promptc export`

- `--format adapter` -> PEFT layout (`adapter_config.json` +
  `adapter_model.safetensors`), **2.21 MB**, bf16, drop-in for a runtime that
  hot-swaps adapters.
- `--format gguf` -> merged fp16 GGUF, **3.09 GB**, 338 tensors, architecture
  `qwen2`, written by llama.cpp's own converter.

The GGUF was validated structurally (`GGUFReader`: 338 tensors, correct arch,
`token_embd` present) **and run**: imported into Ollama
(`ollama create promptc-policy-v1 -f Modelfile`) and sent 10 held-out tickets at
temperature 0 (`scripts/smoke_gguf.py`). Result: **10/10 answers byte-identical**
to the merged PyTorch model, `json_ok` 1.00, `hit_joint` 0.889,
`miss_abstain` 1.00, `contract_joint` **0.90** - the same score PyTorch gives on
those 10 items. The exported file is the compiled contract, not a lookalike.

## 7. Limitations

- One seed, one model (Qwen2.5-1.5B), 314 pairs, 50 held out. 9 misses put the
  abstention rate's standard error near 0.10.
- The policy sentences and their intent mapping are authored, so "gold" measures
  conformance to a written policy, not to a human adjudication of the tickets.
- `synth` in teacher mode was measured on 50 items only; the labels path is what
  the gate above used.
- Prefill and KV numbers are hardware-specific to this 4060 and must not be
  extrapolated.
- The GGUF check is 10 tickets, not a throughput benchmark; it proves equivalence
  on those requests, not speed in llama.cpp.
