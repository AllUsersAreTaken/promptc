"""Corpus-scale retrieval stress test: does the compiled contract survive noise?

Every unique SQuAD paragraph (train + validation) goes into one MiniLM index.
For each held-out question we retrieve globally and hand the model the top-k
paragraphs, so the context contains real distractors that a within-article
selector never produces. Two things are measured:

  * on items where the gold paragraph was retrieved: joint answer + citation
    accuracy, against the same model carrying the rules in its prompt;
  * on items where it was not: whether the model abstains (`NOT_STATED`, which
    is what the contract asks for) or answers anyway.

    python harness/promptc_corpus.py build --k 1 --budget 400 --out data/promptc/corpus_k1.jsonl
    python harness/promptc_corpus.py score --data ... --dump ... --arm ...
"""

from __future__ import annotations

import argparse
import json
import os
import random
import statistics
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from prompt_realestate import load_squad, split_sentences  # noqa: E402
import promptc_retrieve as pr  # noqa: E402


def unique_paragraphs(rows) -> dict:
    out = {}
    for r in rows:
        out.setdefault((r["title"], r["context"]), r["context"])
    return out


def build(args) -> None:
    tr, va = load_squad("train"), load_squad("validation")
    corpus = unique_paragraphs(tr)
    corpus.update(unique_paragraphs(va))
    keys = sorted(corpus)
    texts = [corpus[k] for k in keys]
    print(f"corpus: {len(texts)} unique paragraphs", flush=True)

    emb = pr._embed(texts, "dense")            # [N, 384], L2-normalised
    print("index built", flush=True)

    # held-out questions: validation rows, deterministic sample, one per paragraph
    rng = random.Random(args.seed)
    rows = list(va)
    rng.shuffle(rows)
    picked, seen = [], set()
    for r in rows:
        key = (r["title"], r["context"])
        if key in seen:
            continue
        seen.add(key)
        picked.append(r)
        if len(picked) >= args.n:
            break

    q = pr._embed([r["question"] for r in picked], "dense")
    sim = q @ emb.T                            # [n, N]
    order = np.argsort(-sim, axis=1)[:, :args.k]
    key_index = {k: i for i, k in enumerate(keys)}

    recs = []
    for j, r in enumerate(picked):
        gold_para = (r["title"], r["context"])
        gi = key_index[gold_para]
        retrieved = [int(x) for x in order[j]]
        units, gold_idx = [], 0
        for rank, pi in enumerate(retrieved):
            sents = [s for _, s in split_sentences(texts[pi])]
            if pi == gi:
                start = r["answers"]["answer_start"][0]
                off, acc = 0, 0
                for si, (o, s) in enumerate(split_sentences(texts[pi])):
                    if o <= start < o + len(s) + 1:
                        acc = len(units) + si + 1
                        break
                gold_idx = acc
            units.extend(sents)
        recs.append({"units": units, "query": r["question"].strip(),
                     "answer": {"a": r["answers"]["text"][0].strip(), "e": gold_idx},
                     "absent": False, "gold_retrieved": int(gi in retrieved),
                     "rank_of_gold": (retrieved.index(gi) + 1) if gi in retrieved else 0})

    hit = statistics.mean(r_["gold_retrieved"] for r_ in recs)
    ranks = [r_["rank_of_gold"] for r_ in recs if r_["rank_of_gold"]]
    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
    with open(args.out, "w", encoding="utf-8") as f:
        for r_ in recs:
            f.write(json.dumps(r_, ensure_ascii=False) + "\n")
    print(json.dumps({"n": len(recs), "k": args.k, "hit_rate": hit,
                      "mean_rank_when_hit": statistics.mean(ranks) if ranks else None,
                      "corpus": len(texts), "out": args.out}, indent=2))


def score(args) -> None:
    recs = [json.loads(l) for l in open(args.data, encoding="utf-8") if l.strip()]
    outs = [json.loads(l) for l in open(args.dump, encoding="utf-8") if l.strip()]
    arm = json.load(open(args.arm, encoding="utf-8")) if args.arm else {}
    assert len(recs) == len(outs), (len(recs), len(outs))

    def parsed(o):
        t = o.strip()
        i, j = t.find("{"), t.rfind("}")
        if i < 0 or j <= i:
            return None
        try:
            d = json.loads(t[i:j + 1])
        except Exception:
            return None
        return d if isinstance(d, dict) else None

    def norm(s):
        import re
        s = str(s).lower()
        s = re.sub(r"[^a-z0-9 ]+", " ", s)
        return " ".join(w for w in s.split() if w not in {"a", "an", "the"})

    hit = [i for i, r in enumerate(recs) if r["gold_retrieved"]]
    miss = [i for i, r in enumerate(recs) if not r["gold_retrieved"]]

    def joint(i):
        d = parsed(outs[i])
        if d is None:
            return 0
        return int(norm(d.get("a")) == norm(recs[i]["answer"]["a"])
                   and d.get("e") == recs[i]["answer"]["e"])

    def abstain(i):
        d = parsed(outs[i])
        return int(d is not None and norm(d.get("a")) == norm("NOT_STATED"))

    def json_ok(i):
        return int(parsed(outs[i]) is not None)

    res = {
        "n": len(recs),
        "hit_rate": len(hit) / len(recs),
        "json_ok": statistics.mean(json_ok(i) for i in range(len(recs))),
        "joint_all": statistics.mean(joint(i) for i in range(len(recs))),
        "joint_on_hits": statistics.mean(joint(i) for i in hit) if hit else None,
        "abstain_on_misses": statistics.mean(abstain(i) for i in miss) if miss else None,
        "answered_on_misses": (1 - statistics.mean(abstain(i) for i in miss)) if miss else None,
        # contract-consistent: right answer+index when the evidence is there,
        # correct abstention when it is not
        "contract_joint": statistics.mean(
            [joint(i) for i in hit] + [abstain(i) for i in miss]) if recs else None,
        "n_hit": len(hit), "n_miss": len(miss),
        "arm": arm.get("adapter", None), "system": arm.get("system", None),
        "select": arm.get("select", None),
    }
    print(json.dumps(res, indent=2))
    if args.out:
        json.dump(res, open(args.out, "w"), indent=2)


def main() -> None:
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    b = sub.add_parser("build")
    b.add_argument("--k", type=int, default=3)
    b.add_argument("--n", type=int, default=300)
    b.add_argument("--seed", type=int, default=17)
    b.add_argument("--budget", type=int, default=400)
    b.add_argument("--out", required=True)
    b.set_defaults(fn=build)
    s = sub.add_parser("score")
    s.add_argument("--data", required=True)
    s.add_argument("--dump", required=True)
    s.add_argument("--arm", default="")
    s.add_argument("--out", default="")
    s.set_defaults(fn=score)
    args = ap.parse_args()
    args.fn(args)


if __name__ == "__main__":
    main()
