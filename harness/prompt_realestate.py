"""Prompt real estate: what does a 4 MB adapter absorb, and what do freed
tokens buy at equal total budget?

Frozen gate: docs/PREREGISTRATION_PROMPT_REALESTATE.md

Task = SQuAD 1.1 QA written as a structured-extraction contract:
    {"a": "<verbatim span>", "e": <1-based sentence index>}
    {"a": "NOT_STATED", "e": 0} when the answer is not in the text.

The invariant prompt (rules + worked examples, ~240 tokens) is either sent every
request or absorbed into one rank-8 LoRA trained once for the task. At a fixed
total prompt budget B, the adapter arm can spend the freed tokens on evidence.

Arms: base_full, base_spec@B, base_nospec@B, adapt_full, adapt@B, adapt_spec@B.

Usage:
    .venv/Scripts/python.exe harness/prompt_realestate.py --smoke
    .venv/Scripts/python.exe harness/prompt_realestate.py
    .venv/Scripts/python.exe harness/prompt_realestate.py --merge
Output: results/prompt_realestate/arms_<tag>.json, merged into summary.json
"""

from __future__ import annotations

import argparse
import json
import os
import random
import re
import statistics
import sys
import time

import torch
import torch.nn.functional as F

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import telepathy_gate as tg
from telepathy_gate import Runner, add_lora, greedy, log

TAG_MODEL = "Qwen/Qwen2.5-1.5B-Instruct"
OUT_DIR = "results/prompt_realestate"

MIN_SPEC = ("Answer the question from the text. If the answer is not in the text, "
            "say NOT_STATED.")

SPEC = """You answer questions from a numbered text and reply with ONE JSON object, nothing else.

Rules:
1. Reply with exactly two keys: "a" and "e".
2. "a" is the answer copied word for word from the text. Keep it under 10 words. Do not paraphrase.
3. "e" is the 1-based number of the single sentence that states the answer, as an integer.
4. If the text does not state the answer, reply {"a": "NOT_STATED", "e": 0}.
5. Never explain, never add keys, never wrap the object in code fences.

Examples of the required form:
Text: [1] The bridge opened in 1932. [2] It was designed by an engineer from Oslo.
Question: Who designed the bridge?
{"a": "an engineer from Oslo", "e": 2}

Text: [1] The harvest failed twice. [2] The council met in May.
Question: How many ships arrived?
{"a": "NOT_STATED", "e": 0}

Text: [1] The mine closed in 1978 after a flood. [2] Reopening was debated in 1991.
Question: When did the mine close?
{"a": "1978", "e": 1}"""

SHORT_SPEC = """You answer questions from a numbered text and reply with ONE JSON object, nothing else.
Rules:
1. Reply with exactly two keys: "a" and "e".
2. "a" is the answer copied word for word from the text. Keep it under 10 words. Do not paraphrase.
3. "e" is the 1-based number of the single sentence that states the answer, as an integer.
4. If the text does not state the answer, reply {"a": "NOT_STATED", "e": 0}.
5. Never explain, never add keys, never wrap the object in code fences."""

JSON_OUT = '{"a": "%s", "e": %d}'

SENT_RE = re.compile(r'(?<=[.!?])\s+(?=[A-Z0-9"\'(\[])')
ARTICLES = {"a", "an", "the"}


def norm(s: str) -> str:
    s = s.lower().replace("\u2019", "'").replace("\u2014", " ").replace("\u2013", " ")
    s = re.sub(r"[^a-z0-9 ]+", " ", s)
    return " ".join(w for w in s.split() if w not in ARTICLES)


def split_sentences(context: str) -> list[tuple[int, str]]:
    """(char_offset, sentence) pairs over the original context."""
    out, start = [], 0
    for m in SENT_RE.finditer(context):
        out.append((start, context[start:m.start()].strip()))
        start = m.end()
    out.append((start, context[start:].strip()))
    return [(o, s) for o, s in out if s]


# ------------------------------------------------------------------ data


def load_squad(which: str):
    from datasets import load_dataset
    return load_dataset("rajpurkar/squad", split=which)


def paragraphs(rows) -> dict:
    """Unique paragraphs keyed by (title, context), with their QA pairs."""
    out = {}
    for r in rows:
        key = (r["title"], r["context"])
        if key not in out:
            out[key] = {"title": r["title"], "context": r["context"], "qas": []}
        out[key]["qas"].append(r)
    return out


def make_items(paras: dict, n: int, tok, budget: int, seed: int, n_distract: int = 2):
    """Documents = gold paragraph + distractors, shuffled; 20% absent items."""
    rng = random.Random(seed)
    keys = list(paras)
    titles = sorted({k[0] for k in keys})
    by_title: dict[str, list] = {}
    for k in keys:
        by_title.setdefault(k[0], []).append(k)
    rng.shuffle(keys)
    items = []
    for k in keys:
        if len(items) >= n:
            break
        p = paras[k]
        qa = rng.choice(p["qas"])
        gold = qa["answers"]["text"][0].strip()
        start = qa["answers"]["answer_start"][0]
        sents = split_sentences(p["context"])
        gold_i = None
        for i, (off, s) in enumerate(sents):
            if off <= start < off + len(s) + 1:
                gold_i = i
                break
        if gold_i is None or not gold:
            continue
        absent = rng.random() < 0.20
        if absent:
            keep = [s for i, (_, s) in enumerate(sents) if i != gold_i]
        else:
            keep = [s for _, s in sents]
        if len(keep) < 1:
            continue
        docs = [keep]
        for _ in range(n_distract):
            for _try in range(30):
                k2 = keys[rng.randrange(len(keys))]
                if k2[0] != k[0]:
                    docs.append([s for _, s in split_sentences(paras[k2]["context"])])
                    break
        order = list(range(len(docs)))
        rng.shuffle(order)
        flat = [(d, s) for d in order for s in docs[d]]
        sents_all = [s for _, s in flat]
        # gold index inside the shuffled document
        if absent:
            gold_idx = 0
            gold_text = "NOT_STATED"
        else:
            gi = None
            for j, (d, s) in enumerate(flat):
                if d == 0 and s == keep[gold_i if gold_i < len(keep) else 0]:
                    gi = j
                    break
            if gi is None:                      # identical sentence edge case
                gi = next((j for j, (d, s) in enumerate(flat)
                           if d == 0 and s == [x for _, x in sents][gold_i]), None)
            if gi is None:
                continue
            gold_idx = gi + 1
            gold_text = gold
        items.append({"question": qa["question"].strip(), "sentences": sents_all,
                      "gold": gold_text, "gold_idx": gold_idx, "absent": absent})
    return items


def fit_window(item: dict, tok, spec: str, budget: int) -> tuple[list[str], int]:
    """Head-truncate the sentence list so the whole prompt fits `budget` tokens."""
    base = build_text(item, item["sentences"], spec)
    n = len(tok(base, add_special_tokens=False)["input_ids"])
    keep = len(item["sentences"])
    while keep > 0:
        trial = build_text(item, item["sentences"][:keep], spec)
        nt = len(tok(trial, add_special_tokens=False)["input_ids"])
        if nt <= budget:
            n = nt
            break
        keep -= 1
    return item["sentences"][:keep], n


def build_text(item: dict, sents: list[str], spec: str) -> str:
    body = "\n".join(f"[{i + 1}] {s}" for i, s in enumerate(sents))
    user = f"TEXT:\n{body}\n\nQUESTION: {item['question']}"
    return (f"<|im_start|>system\n{spec}<|im_end|>\n"
            f"<|im_start|>user\n{user}<|im_end|>\n<|im_start|>assistant\n")


def target_text(item: dict) -> str:
    a = item["gold"].replace('"', "'").replace("\n", " ")
    return JSON_OUT % (a, item["gold_idx"])


# ------------------------------------------------------------------ grading


def parse_out(text: str):
    t = text.strip()
    i, j = t.find("{"), t.rfind("}")
    if i < 0 or j <= i:
        return None
    try:
        o = json.loads(t[i:j + 1])
    except Exception:
        return None
    if not isinstance(o, dict) or "a" not in o or "e" not in o:
        return None
    try:
        e = int(o["e"])
    except Exception:
        return None
    return {"a": str(o["a"]), "e": e}


def grade(texts, items, windows) -> dict:
    rows = []
    for t, it, win in zip(texts, items, windows):
        o = parse_out(t)
        gold_in = (it["gold_idx"] == 0) or (it["gold_idx"] <= len(win))
        if o is None:
            rows.append({"json_ok": 0, "answer_em": 0, "evidence_acc": 0,
                         "joint": 0, "gold_in_window": int(gold_in), "out": t[:80]})
            continue
        aem = int(norm(o["a"]) == norm(it["gold"]))
        eacc = int(o["e"] == it["gold_idx"])
        rows.append({"json_ok": 1, "answer_em": aem, "evidence_acc": eacc,
                     "joint": int(aem and eacc), "gold_in_window": int(gold_in),
                     "out": t[:80], "parsed": o})
    keys = ("json_ok", "answer_em", "evidence_acc", "joint", "gold_in_window")
    return {k: statistics.mean(r[k] for r in rows) for k in keys} | {"n": len(rows)}


# ------------------------------------------------------------------ batching


def pack(seqs: list[list[int]], pad: int, dev):
    L = max(len(s) for s in seqs)
    ids = torch.full((len(seqs), L), pad, dtype=torch.long, device=dev)
    m = torch.zeros(len(seqs), L, device=dev)
    for j, s in enumerate(seqs):
        ids[j, L - len(s):] = torch.tensor(s, device=dev)
        m[j, L - len(s):] = 1
    return ids, m


@torch.no_grad()
def run_arm(R: Runner, items, spec: str, budget: int | None, bs: int = 6,
            n_new: int = 24) -> dict:
    emb_layer = R.B.get_input_embeddings()
    texts, windows = [], []
    for it in items:
        if budget is None:
            win = it["sentences"]
        else:
            win, _ = fit_window(it, R.tok_b, spec, budget)
        windows.append(win)
        texts.append(build_text(it, win, spec))
    outs = []
    for i in range(0, len(texts), bs):
        chunk = texts[i:i + bs]
        ids, mask = pack([R.tok_b(t, add_special_tokens=False)["input_ids"]
                          for t in chunk], R.pad_b, R.dev)
        emb = emb_layer(ids)
        outs += R.tok_b.batch_decode(greedy(R.B, emb, mask, n_new),
                                     skip_special_tokens=True)
    g = grade(outs, items, windows)
    g["tokens_evidence"] = statistics.mean(
        len(R.tok_b("\n".join(f"[{i+1}] {s}" for i, s in enumerate(w)),
                    add_special_tokens=False)["input_ids"]) for w in windows)
    g["tokens_prompt"] = statistics.mean(
        len(R.tok_b(R.tok_b.decode(R.tok_b(t, add_special_tokens=False)["input_ids"]),
                    add_special_tokens=False)["input_ids"]) for t in texts)
    g["examples"] = [{"out": o, "gold": t, "idx": it["gold_idx"]}
                     for o, t, it in zip(outs[:4], [x["gold"] for x in items[:4]],
                                         items[:4])]
    return g


# ------------------------------------------------------------------ training


def train_adapter(R: Runner, items, spec: str, steps: int, rank: int, bs: int,
                  lr: float, seed: int, log_every: int = 100) -> int:
    R.B.config.use_cache = False
    R.B.train()                       # checkpointing is a no-op in eval mode
    R.B.gradient_checkpointing_enable(
        gradient_checkpointing_kwargs={"use_reentrant": False})
    ps = add_lora(R.B, rank)
    opt = torch.optim.AdamW(ps, lr=lr, weight_decay=0.0)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=lr, total_steps=steps,
                                                pct_start=0.05)
    gen = torch.Generator().manual_seed(seed)
    enc = []
    for it in items:
        p = R.tok_b(build_text(it, it["sentences"], spec),
                    add_special_tokens=False)["input_ids"]
        t = R.tok_b(target_text(it), add_special_tokens=False)["input_ids"]
        t = t + [R.tok_b.eos_token_id]
        enc.append((p, t))
    t0 = time.time()
    for step in range(1, steps + 1):
        idx = torch.randint(0, len(enc), (bs,), generator=gen).tolist()
        seqs, tgts = [], []
        for j in idx:
            p, t = enc[j]
            seqs.append(p + t[:-1])
            tgts.append(t)
        ids, mask = pack(seqs, R.pad_b, R.dev)
        La = max(len(t) for t in tgts)
        tgt = torch.full((len(seqs), La), -100, dtype=torch.long, device=R.dev)
        for j, t in enumerate(tgts):
            tgt[j, La - len(t):] = torch.tensor(t, device=R.dev)
        # transformers 5.23 ignores logits_to_keep, so bypass the lm_head over
        # the prompt: backbone -> last hidden state -> head on answer tokens only.
        with torch.autocast("cuda", dtype=torch.bfloat16):
            o = R.B.model(input_ids=ids, attention_mask=mask, use_cache=False,
                          output_hidden_states=True)
            lg = R.B.lm_head(o.hidden_states[-1][:, -La:]).float()
        loss = F.cross_entropy(lg.reshape(-1, lg.shape[-1]), tgt.reshape(-1),
                               ignore_index=-100)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(ps, 1.0)
        opt.step()
        sched.step()
        if step % log_every == 0 or step == 1:
            valid = tgt > -100
            acc = ((lg.argmax(-1) == tgt) & valid).sum().item() / valid.sum().item()
            log(f"  step {step:4d} loss {loss.item():.4f} tok {acc:.3f} "
                f"{time.time() - t0:.0f}s")
    R.B.gradient_checkpointing_disable()
    R.B.config.use_cache = True
    R.B.eval()
    return sum(p.numel() for p in ps)


# ------------------------------------------------------------------ main


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--merge", action="store_true")
    ap.add_argument("--budget", type=int, default=400)
    ap.add_argument("--steps", type=int, default=700)
    ap.add_argument("--rank", type=int, default=8)
    ap.add_argument("--bs", type=int, default=8)
    ap.add_argument("--log-every", type=int, default=50)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--n-train", type=int, default=2400)
    ap.add_argument("--n-test", type=int, default=300)
    ap.add_argument("--distract", type=int, default=2)
    ap.add_argument("--eval-bs", type=int, default=8)
    ap.add_argument("--seed", type=int, default=1234)
    args = ap.parse_args()
    os.makedirs(OUT_DIR, exist_ok=True)

    if args.merge:
        out = {}
        for f in sorted(os.listdir(OUT_DIR)):
            if f.startswith("arms_") and f.endswith(".json"):
                out.update(json.load(open(os.path.join(OUT_DIR, f))))
        json.dump(out, open(os.path.join(OUT_DIR, "summary.json"), "w"), indent=2)
        log("wrote " + os.path.join(OUT_DIR, "summary.json"))
        return

    if args.smoke:
        args.n_train, args.n_test, args.steps = 80, 40, 120
        args.distract, args.eval_bs = 2, 4

    torch.manual_seed(args.seed)
    random.seed(args.seed)
    t0 = time.time()
    tr_rows, te_rows = load_squad("train"), load_squad("validation")
    tr_p, te_p = paragraphs(tr_rows), paragraphs(te_rows)
    # split by title: a test title never contributes training material
    te_titles = {t for t, _ in te_p}
    tr_p = {k: v for k, v in tr_p.items() if k[0] not in te_titles}
    log(f"paragraphs: {len(tr_p)} train / {len(te_p)} test ({time.time()-t0:.0f}s)")

    R = Runner(TAG_MODEL, TAG_MODEL)
    tr = make_items(tr_p, args.n_train, R.tok_b, args.budget, seed=11,
                    n_distract=args.distract)
    te = make_items(te_p, args.n_test, R.tok_b, args.budget, seed=17,
                    n_distract=args.distract)
    log(f"items: {len(tr)} train / {len(te)} test "
        f"(absent {sum(i['absent'] for i in te)}/{len(te)})")
    doc_len = statistics.mean(
        len(R.tok_b(" ".join(i["sentences"]), add_special_tokens=False)["input_ids"])
        for i in te)
    log(f"mean document {doc_len:.0f} tokens, budget {args.budget}")

    arms = {}
    tg.LORA_ON = False
    for name, spec, budget in (("base_full", SPEC, None),
                               ("base_spec@B", SPEC, args.budget),
                               ("base_short@B", SHORT_SPEC, args.budget),
                               ("base_nospec@B", MIN_SPEC, args.budget)):
        s = time.time()
        arms[name] = run_arm(R, te, spec, budget, args.eval_bs)
        a = arms[name]
        log(f"  {name:13s} json {a['json_ok']:.3f} ans {a['answer_em']:.3f} "
            f"ev {a['evidence_acc']:.3f} joint {a['joint']:.3f} "
            f"gold_in {a['gold_in_window']:.3f} evtok {a['tokens_evidence']:.0f} "
            f"({time.time()-s:.0f}s)")

    tg.LORA_ON = True
    params = train_adapter(R, tr, MIN_SPEC, args.steps, args.rank, args.bs,
                           args.lr, args.seed, args.log_every)
    log(f"adapter {params/1e6:.2f}M params, {args.steps} steps")
    for name, spec, budget in (("adapt_full", MIN_SPEC, None),
                               ("adapt@B", MIN_SPEC, args.budget),
                               ("adapt_spec@B", SPEC, args.budget)):
        s = time.time()
        arms[name] = run_arm(R, te, spec, budget, args.eval_bs)
        a = arms[name]
        log(f"  {name:13s} json {a['json_ok']:.3f} ans {a['answer_em']:.3f} "
            f"ev {a['evidence_acc']:.3f} joint {a['joint']:.3f} "
            f"gold_in {a['gold_in_window']:.3f} evtok {a['tokens_evidence']:.0f} "
            f"({time.time()-s:.0f}s)")
    tg.LORA_ON = False

    bars = {
        "B1_adapt_json_ge_0.90": arms["adapt@B"]["json_ok"] >= 0.90,
        "B2_gain_ge_0.05": (arms["adapt@B"]["joint"]
                            - arms["base_spec@B"]["joint"]) >= 0.05,
        "B3_no_reg_0.03": (arms["base_full"]["joint"] - arms["adapt_full"]["joint"]) <= 0.03,
        "B4_window_gap_ge_0.25": (arms["adapt@B"]["gold_in_window"]
                                  - arms["base_spec@B"]["gold_in_window"]) >= 0.25,
        "B5_base_nospec_json_le_0.50": arms["base_nospec@B"]["json_ok"] <= 0.50,
    }
    # amendment 1 (2026-12-07): rules-only spec, no worked examples, as a
    # robustness baseline. No frozen bar was changed.
    extra = {"gain_vs_base_short": (arms["adapt@B"]["joint"]
                                    - arms["base_short@B"]["joint"]),
             "gain_vs_base_spec": (arms["adapt@B"]["joint"]
                                   - arms["base_spec@B"]["joint"])}
    tag = "smoke" if args.smoke else "main"
    body = {"model": TAG_MODEL, "budget": args.budget, "steps": args.steps,
            "rank": args.rank, "params": params, "n_train": len(tr),
            "n_test": len(te), "doc_tokens": doc_len, "seed": args.seed,
            "arms": arms, "bars": bars, "extra": extra,
            "secs": round(time.time() - t0, 1)}
    path = os.path.join(OUT_DIR, f"arms_{tag}.json")
    json.dump(body, open(path, "w"), indent=2)
    log("\n=== verdicts ===")
    for k, v in bars.items():
        log(f"  {k:32s} {'PASS' if v else 'FAIL'}")
    log(f"wrote {path}  ({time.time()-t0:.0f}s total)")


if __name__ == "__main__":
    main()
