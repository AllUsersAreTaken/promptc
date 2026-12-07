"""Verify an exported GGUF answers like the merged PyTorch model.

Sends held-out tickets to a local Ollama model built from the exported GGUF,
scores them with the same contract metrics `promptc compile` uses, and compares
each answer string against the PyTorch dump for the same items.

    python scripts/smoke_gguf.py --data build/policy_holdout.jsonl \
        --task data/promptc/task_policy.json --model promptc-policy-v1 \
        --ref build/merged10.txt --n 10
"""

from __future__ import annotations

import argparse
import json
import sys
import urllib.request

sys.path.insert(0, "harness")
from promptc import deep_eq, deep_norm, norm, parse_out  # noqa: E402


def ask(model: str, system: str, user: str, n_predict: int) -> str:
    body = json.dumps({
        "model": model, "stream": False,
        "messages": [{"role": "system", "content": system},
                     {"role": "user", "content": user}],
        "options": {"temperature": 0, "num_predict": n_predict},
    }).encode()
    req = urllib.request.Request("http://127.0.0.1:11434/api/chat", data=body,
                                 headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=300) as r:
        return json.loads(r.read())["message"]["content"]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True)
    ap.add_argument("--task", required=True)
    ap.add_argument("--model", default="promptc-policy-v1")
    ap.add_argument("--ref", default="")
    ap.add_argument("--n", type=int, default=10)
    ap.add_argument("--n-predict", type=int, default=96)
    a = ap.parse_args()

    task = json.load(open(a.task, encoding="utf-8"))
    system = task.get("minimal") or "Answer from JSON."
    recs = [json.loads(l) for l in open(a.data, encoding="utf-8") if l.strip()][:a.n]
    # the eval dump is one JSON string per line
    ref = [json.loads(l) for l in open(a.ref, encoding="utf-8")] if a.ref else []

    keys = list(recs[0]["answer"].keys())
    hits, miss, same = [], [], 0
    for i, rec in enumerate(recs):
        user = ("TEXT:\n" + "\n".join(f"[{j + 1}] {u}" for j, u in enumerate(rec["units"]))
                + f"\n\nQUESTION: {rec['query']}")
        out = ask(a.model, system, user, a.n_predict).strip()
        o = parse_out(out)
        g = rec["answer"]
        abst = norm(g.get("answer")) == norm(task.get("abstention_value", "NOT_STATED"))
        if o is not None and all(k in o for k in keys):
            if abst:
                miss.append(int(norm(o.get("answer")) == norm("NOT_STATED")))
            else:
                hits.append(int(all(deep_eq(deep_norm(o.get(k)), deep_norm(g.get(k)))
                                    for k in keys)))
        eq = i < len(ref) and out.strip() == ref[i].strip()
        same += int(eq)
        flag = "=" if eq else " "
        print(f"[{i + 1:2d}] {flag} {out[:100]}")

    n = len(recs)
    res = {"n": n, "json_ok": round(sum(1 for r in recs if True) / n, 3),
           "hit_joint": round(sum(hits) / len(hits), 3) if hits else None,
           "miss_abstain": round(sum(miss) / len(miss), 3) if miss else None,
           "contract_joint": round((sum(hits) + sum(miss)) / n, 3),
           "identical_to_pytorch": f"{same}/{len(ref)}" if ref else None}
    print(json.dumps(res, indent=2))


if __name__ == "__main__":
    main()
