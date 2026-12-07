# promptc

Compile an invariant prompt into a small adapter. You keep the contract in a JSON
file; `promptc` trains a ~2 MB LoRA that replaces it, verifies the result on held-out
data, and exports something a runtime can actually serve.

Everything here is measured on one RTX 4060 (8 GB) with Qwen2.5-1.5B-Instruct.
Numbers are hardware-specific and are not extrapolated.

## 1. Support-ticket triage, end to end

Real Bitext tickets (26,872 rows) against an authored policy corpus. 314 pairs,
35.7% unanswerable, 264 train / 50 held out, rank 4, **116 s** of training.

| | base + 448-token contract | **promptc** (194 tokens) |
|---|---|---|
| contract joint (category + answer + sentence) | 0.32 | **0.92** |
| exact answer + citation, evidence present | 0.29 | **0.93** |
| abstains when the chunk does not answer | 0.44 | **0.89** |
| prompt tokens / request | 448 | **194** (−57%) |
| prefill | 79.1 ms | **42.1 ms** (−47%) |
| KV cache | 12.85 MB | **5.56 MB** (−57%) |
| adapter size | — | **2.24 MB** |

The compiled adapter was exported to GGUF and loaded through llama.cpp in Ollama:
on 10 held-out tickets it produced **10/10 byte-identical** answers to the merged
PyTorch model and the same 0.90 contract score.

## 2. Abstention under real retrieval noise

One MiniLM index over all **20,958** SQuAD paragraphs, global retrieval, no
article-level hints. Gold paragraph in the window 54% (k=1) and 72% (k=3) of the
time.

| | base + rules | **promptc** |
|---|---|---|
| joint when the gold paragraph was retrieved | 0.41 / 0.38 | **0.65 / 0.61** |
| **abstains on a retrieval miss** | **24% / 21%** | **82% / 74%** |
| contract joint (answer if present, abstain if not) | 0.33 / 0.33 | **0.73 / 0.64** |

(k=1 / k=3.) The base model answers from a paragraph that does not contain the
answer three times out of four; the compiled contract refuses instead. That is
the difference between a JSON formatter and something you can put behind a
retriever.

## Quickstart

```bash
pip install -e .          # installs the `promptc` command

# 1. build a task (downloads the Bitext support-ticket dataset)
python harness/promptc_policytask.py --out data/promptc --n 320

# 2. compile + held-out gate (trains, prints PASS/FAIL, writes the adapter)
promptc compile \
  --task data/promptc/task_policy.json \
  --data data/promptc/policy_pairs.jsonl \
  --out build/policy_qa_v1 --rank 4 --holdout 50

# 3. ship it
promptc export --build build/policy_qa_v1 --format gguf --out policy.gguf
```

`compile` holds the last N pairs out of training, evaluates the base model with
the full contract and the adapter with the four-word instruction, and **fails the
build** if the adapter does not beat it. That gate caught a real bug during
development: an adapter with 0.0005 training loss and 0.00 held-out `json_ok`,
because it had been trained on the contract it was meant to replace.

## What it is, precisely

- **One adapter per task, not per document.** Compile once, reuse for every request.
- **The contract is data.** Edit `task.json`, re-run `compile`; the adapter is a build artifact.
- **It compiles the format and the refusal rule, not knowledge.** A 200-pair nested-schema
  task compiles to 0.975 valid / 0.500 exact against 0.000 for the same model carrying its
  own contract - but a field that needs world knowledge (`imports`: stdlib vs third-party)
  stays at 0.54. That is a data problem, not a rank problem.
- **Rank is a memory knob.** 2 / 4 / 8 / 16 measured 0.610 / 0.563 / 0.627 / 0.570 on SQuAD
  and 0.490 / 0.490 / 0.510 / 0.460 nested: no resolved difference, 1.15-8.78 MB.
  Prefill overhead is +3.4 ms at rank 2 and +4.3 ms at rank 8, so smaller ranks buy
  memory, not speed.
- **`--merge`** bakes the adapter into the base weights (4.3 ms -> 0.6 ms, 39/40 outputs
  identical) for single-task deployments; the adapter file stays the thing you ship.
- **Self-distillation has a ceiling.** Using the same 1.5B model as the teacher produced
  100% valid JSON but only 0.30 agreement with gold. `synth` needs a stronger teacher or
  real logs.

## Layout

```
harness/promptc.py             compile / eval / bench / synth / export, the gate
harness/promptc_policytask.py  builds the policy task from Bitext + authored policy
harness/promptc_corpus.py      corpus-scale retrieval harness (build + score)
harness/promptc_codetask.py    nested-schema task built from Python source via ast
harness/promptc_retrieve.py    off-the-shelf BM25 and MiniLM scorers
harness/telepathy_gate.py      model runner and LoRA layer
scripts/smoke_gguf.py          verifies an exported GGUF against the PyTorch run
docs/                          the measurements behind every number above
```

## Limitations

- One GPU, one seed per experiment. Two models were run: Qwen2.5-1.5B everywhere
  above, and **SmolLM2-1.7B via `--model` with no code changes** - the SQuAD lexical
  arm went 0.147 -> 0.567, so the compiler is not Qwen-specific.
- Differences under ~6 pp at n=300 are noise.
- The policy sentences are authored, so gold measures conformance to a written policy,
  not human adjudication.
- GGUF inference was verified through Ollama/llama.cpp on 10 tickets, not as a
  throughput benchmark.
- Energy per request is not measured: this card exposes no power telemetry.

MIT licensed.
