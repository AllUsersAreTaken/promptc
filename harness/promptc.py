"""promptc — compile an invariant prompt into a small adapter.

A developer hands the compiler an invariant prompt (a system prompt, a JSON
schema, worked examples) and a file of input -> JSON output pairs. The compiler
trains one rank-8 LoRA that reproduces the contract with a 10-token instruction
in place of the prompt, and reports what it saved: prompt tokens freed, prefill
milliseconds, KV bytes, schema validity.

    promptc compile  --task task.json --data train.jsonl --out dir/
    promptc eval     --task task.json --data test.jsonl --adapter dir/ \
                     --system minimal --budget 400 --select lex
    promptc bench    --task task.json --adapter dir/
    promptc build-squad --out data/promptc

`task.json`:
    {"system": "<the invariant prompt>", "short": "<optional, no examples>",
     "minimal": "<the 10-token replacement>", "schema": {...},
     "examples": [{"input": "...", "output": {...}}]}

`*.jsonl` records:
    {"text": "<input>"}                     plain input
    {"units": ["s1", "s2"], "query": "..."} numbered-unit input (budget/selection)
    plus "answer": {"a": ..., "e": ...} and optionally "absent"

The adapter is one per task, not per document: it is trained once and reused for
every request, which is the cost model of a deployed prompt.

Everything is measured on one RTX 4060 8 GB; numbers are hardware-specific.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import random
import re
import statistics
import subprocess
import sys
import tempfile
import time

import torch
import torch.nn.functional as F

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import telepathy_gate as tg
from telepathy_gate import Runner, greedy, log

RULES = ("Use only the keys above. Copy string values word for word from the input. "
         "If the input does not state a value, use null. Never explain and never "
         "add keys.")
DEFAULT_MINIMAL = "Answer from the input and reply with only the JSON object."


# ------------------------------------------------------------------ io


def load_jsonl(path: str) -> list[dict]:
    out = []
    with open(path, encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                out.append(json.loads(line))
    return out


def norm(s) -> str:
    s = str(s).lower().replace("\u2019", "'")
    s = re.sub(r"[^a-z0-9 ]+", " ", s)
    return " ".join(w for w in s.split() if w not in {"a", "an", "the"})


def deep_norm(x):
    """Structural normalisation for nested answers (dict order must not matter)."""
    if isinstance(x, dict):
        return {k: deep_norm(v) for k, v in x.items()}
    if isinstance(x, (list, tuple)):
        return [deep_norm(v) for v in x]
    if isinstance(x, bool):
        return x
    if isinstance(x, (int, float)):
        return float(x)
    return norm(x)


def deep_eq(a, b) -> bool:
    if isinstance(a, dict) and isinstance(b, dict):
        return a.keys() == b.keys() and all(deep_eq(a[k], b[k]) for k in a)
    if isinstance(a, list) and isinstance(b, list):
        return len(a) == len(b) and all(deep_eq(x, y) for x, y in zip(a, b))
    if isinstance(a, float) and isinstance(b, float):
        return abs(a - b) <= 1e-6
    return a == b


def record_user(rec: dict) -> str:
    if "units" in rec:
        body = "\n".join(f"[{i + 1}] {u}" for i, u in enumerate(rec["units"]))
        return f"TEXT:\n{body}\n\nQUESTION: {rec.get('query', '')}"
    return rec.get("text", "")


def render_system(task: dict, mode: str) -> str:
    if mode == "minimal":
        return task.get("minimal") or DEFAULT_MINIMAL
    if mode == "short" and task.get("short"):
        return task["short"]
    base = (task.get("system") or "").strip()
    if not task.get("append_schema", True):
        # the task's `system` already is the whole contract (frozen-gate tasks)
        return base
    bits = [base]
    if task.get("schema"):
        bits.append("Reply with ONE JSON object and nothing else, matching this schema:\n"
                    + json.dumps(task["schema"], ensure_ascii=False))
        bits.append(RULES)
    for ex in task.get("examples") or []:
        bits.append(f"Input: {ex['input']}\nOutput: "
                    + json.dumps(ex["output"], ensure_ascii=False))
    return "\n\n".join(b for b in bits if b)


def build_prompt(tok, system: str, user: str) -> str:
    if getattr(tok, "chat_template", None):
        return tok.apply_chat_template(
            [{"role": "system", "content": system},
             {"role": "user", "content": user}],
            tokenize=False, add_generation_prompt=True)
    return f"{system}\n\n{user}\n\n"


def target_text(rec: dict) -> str:
    return json.dumps(rec["answer"], ensure_ascii=False)


def prompt_len(tok, system: str, user: str) -> int:
    return len(tok(build_prompt(tok, system, user), add_special_tokens=False)["input_ids"])


# ------------------------------------------------------------------ adapter


def patch_lora(model, rank: int, alpha: int = 16):
    mods = {}
    for i, layer in enumerate(model.model.layers):
        for name in ("q_proj", "k_proj", "v_proj", "o_proj"):
            lin = getattr(layer.self_attn, name)
            mod = tg.LoRALinear(lin, rank, alpha).to(device=lin.weight.device)
            setattr(layer.self_attn, name, mod)
            mods[f"{i}.{name}"] = mod
    return mods


def save_adapter(path: str, mods: dict, meta: dict) -> int:
    state = {}
    for k, m in mods.items():
        state[f"{k}.A"] = m.A.detach().to(torch.bfloat16).cpu()
        state[f"{k}.Bp"] = m.Bp.detach().to(torch.bfloat16).cpu()
    torch.save({"state": state, **meta}, path)
    return os.path.getsize(path)


@torch.no_grad()
def merge_and_unpatch(R: Runner) -> int:
    """Bake every LoRA into its base weight and restore plain nn.Linear.

    W <- W + (alpha/r) * B A, in float32, then the adapter modules are gone. This
    removes the per-layer extra matmuls (and their launch cost) entirely; the
    adapter file stays the distribution format.
    """
    n = 0
    for layer in R.B.model.layers:
        for name in ("q_proj", "k_proj", "v_proj", "o_proj"):
            m = getattr(layer.self_attn, name)
            if isinstance(m, tg.LoRALinear):
                delta = (m.Bp.float() @ m.A.float()) * m.scale
                m.base.weight.data += delta.to(m.base.weight.dtype)
                setattr(layer.self_attn, name, m.base)
                n += 1
    tg.LORA_ON = False
    return n


def load_adapter(R: Runner, path: str, merge: bool = False) -> dict:
    blob = torch.load(path, map_location="cpu", weights_only=False)
    mods = patch_lora(R.B, blob["rank"], blob["alpha"])
    for k, m in mods.items():
        m.A.data.copy_(blob["state"][f"{k}.A"].to(m.A.device).float())
        m.Bp.data.copy_(blob["state"][f"{k}.Bp"].to(m.Bp.device).float())
    tg.LORA_ON = True
    if merge:
        log(f"merged {merge_and_unpatch(R)} layers into the base weights")
    return blob


# ------------------------------------------------------------------ windowing


def lex_scores(units: list[str], query: str) -> list[float]:
    tok = [set(re.findall(r"[a-z0-9]+", u.lower())) for u in units]
    qt = set(re.findall(r"[a-z0-9]+", query.lower()))
    n = len(units)
    df: dict[str, int] = {}
    for t in tok:
        for w in t:
            df[w] = df.get(w, 0) + 1
    out = []
    for t in tok:
        out.append(sum(math.log((n + 1) / (df.get(w, 0) + 0.5)) for w in qt & t))
    return out


def select_units(rec: dict, tok, system: str, budget: int | None, how: str):
    """Return (unit indices kept, prompt token count, gold e remapped or None)."""
    units = rec.get("units")
    if not units or budget is None:
        sel = list(range(len(units) if units else 0))
    elif how in ("lex", "bm25", "dense", "bge"):
        if how == "lex":
            sc = lex_scores(units, rec.get("query", ""))
        else:
            import promptc_retrieve as pr
            sc = (pr.bm25_scores(units, rec.get("query", "")) if how == "bm25"
                  else pr.dense_scores(units, rec.get("query", ""), how))
        order = sorted(range(len(units)), key=lambda i: -sc[i])
        sel = []
        for i in order:
            keep = sorted(sel + [i])
            probe = {"units": [units[j] for j in keep], "query": rec.get("query", "")}
            if prompt_len(tok, system, record_user(probe)) > budget:
                break
            sel = keep
    else:
        sel = []
        for i in range(len(units)):
            keep = list(range(i + 1))
            probe = {"units": [units[j] for j in keep], "query": rec.get("query", "")}
            if prompt_len(tok, system, record_user(probe)) > budget:
                break
            sel = keep
    text = record_user({"units": [units[j] for j in sel], "query": rec.get("query", "")}
                       ) if units else record_user(rec)
    n = prompt_len(tok, system, text)
    gold = rec.get("answer", {}).get("e")
    gold_new = None
    if gold is None:
        gold_new = None
    elif gold == 0:
        gold_new = 0
    elif (gold - 1) in sel:
        gold_new = sel.index(gold - 1) + 1
    return sel, n, gold_new


# ------------------------------------------------------------------ train / eval


def train(R: Runner, records: list[dict], system: str, steps: int, rank: int,
          bs: int, lr: float, seed: int, log_every: int = 50):
    R.B.config.use_cache = False
    R.B.train()                        # checkpointing is a no-op in eval mode
    R.B.gradient_checkpointing_enable(
        gradient_checkpointing_kwargs={"use_reentrant": False})
    mods = patch_lora(R.B, rank)
    ps = [p for m in mods.values() for p in (m.A, m.Bp)]
    opt = torch.optim.AdamW(ps, lr=lr, weight_decay=0.0)
    # OneCycle needs a few steps to initialise; short smoke runs use a flat LR.
    sched = None
    if steps >= 100:
        sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=lr,
                                                    total_steps=steps, pct_start=0.05)
    gen = torch.Generator().manual_seed(seed)
    enc = []
    for rec in records:
        p = R.tok_b(build_prompt(R.tok_b, system, record_user(rec)),
                    add_special_tokens=False)["input_ids"]
        t = R.tok_b(target_text(rec), add_special_tokens=False)["input_ids"]
        enc.append((p, t + [R.tok_b.eos_token_id]))
    t0 = time.time()
    for step in range(1, steps + 1):
        idx = torch.randint(0, len(enc), (bs,), generator=gen).tolist()
        seqs, tgts = [], []
        for j in idx:
            p, t = enc[j]
            seqs.append(p + t[:-1])
            tgts.append(t)
        L = max(len(s) for s in seqs)
        ids = torch.full((len(seqs), L), R.pad_b, dtype=torch.long, device=R.dev)
        mask = torch.zeros(len(seqs), L, device=R.dev)
        for j, s in enumerate(seqs):
            ids[j, L - len(s):] = torch.tensor(s, device=R.dev)
            mask[j, L - len(s):] = 1
        La = max(len(t) for t in tgts)
        tgt = torch.full((len(seqs), La), -100, dtype=torch.long, device=R.dev)
        for j, t in enumerate(tgts):
            tgt[j, La - len(t):] = torch.tensor(t, device=R.dev)
        # transformers 5.23 ignores logits_to_keep: run the backbone, then the
        # head on the answer positions only.
        with torch.autocast("cuda", dtype=torch.bfloat16):
            o = R.B.model(input_ids=ids, attention_mask=mask, use_cache=False,
                          output_hidden_states=True)
            lg = R.B.lm_head(o.hidden_states[-1][:, -La:])
        # cross_entropy upcasts internally; keeping the head output in bf16
        # matters here because a nested-JSON target is ~5x longer than a copy.
        loss = F.cross_entropy(lg.reshape(-1, lg.shape[-1]).float(),
                               tgt.reshape(-1), ignore_index=-100)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(ps, 1.0)
        opt.step()
        if sched is not None:
            sched.step()
        if step % log_every == 0 or step == 1:
            valid = tgt > -100
            acc = ((lg.argmax(-1) == tgt) & valid).sum().item() / valid.sum().item()
            log(f"  step {step:4d} loss {loss.item():.4f} tok {acc:.3f} "
                f"{time.time() - t0:.0f}s")
    R.B.gradient_checkpointing_disable()
    R.B.config.use_cache = True
    R.B.eval()
    return mods, time.time() - t0


def parse_out(text: str):
    t = text.strip()
    i, j = t.find("{"), t.rfind("}")
    if i < 0 or j <= i:
        return None
    try:
        o = json.loads(t[i:j + 1])
    except Exception:
        return None
    return o if isinstance(o, dict) else None


@torch.no_grad()
def evaluate(R: Runner, records: list[dict], task: dict, system: str,
             budget: int | None = None, select: str = "head", bs: int = 8,
             n_new: int = 24) -> dict:
    keys = list((records[0].get("answer") or {}).keys())
    prompts, golds, gold_in, evtok = [], [], [], []
    for rec in records:
        sel, n, gold_new = select_units(rec, R.tok_b, system, budget, select) \
            if "units" in rec else (None, prompt_len(R.tok_b, system, record_user(rec)), None)
        if "units" in rec:
            user = record_user({"units": [rec["units"][j] for j in sel],
                                "query": rec.get("query", "")})
        else:
            user = record_user(rec)
        prompts.append(build_prompt(R.tok_b, system, user))
        ans = dict(rec["answer"])
        if "units" in rec and rec["answer"].get("e") not in (None, 0):
            # gold unit not in this window: no index in the window can be right
            ans["e"] = gold_new if gold_new is not None else -1
        elif gold_new is not None:
            ans["e"] = gold_new
        golds.append(ans)
        if "units" in rec and "e" in ans:
            gold_in.append(int(gold_new is not None))
        evtok.append(prompt_len(R.tok_b, system, user))

    outs = []
    emb_layer = R.B.get_input_embeddings()
    for i in range(0, len(prompts), bs):
        chunk = prompts[i:i + bs]
        L = max(len(R.tok_b(t, add_special_tokens=False)["input_ids"]) for t in chunk)
        ids = torch.full((len(chunk), L), R.pad_b, dtype=torch.long, device=R.dev)
        mask = torch.zeros(len(chunk), L, device=R.dev)
        for j, t in enumerate(chunk):
            s = R.tok_b(t, add_special_tokens=False)["input_ids"]
            ids[j, L - len(s):] = torch.tensor(s, device=R.dev)
            mask[j, L - len(s):] = 1
        enc = emb_layer(ids)
        outs += R.tok_b.batch_decode(greedy(R.B, enc, mask, n_new),
                                     skip_special_tokens=True)

    json_ok = field_ok = joint = 0
    per_key = {k: 0 for k in keys}
    for out, gold in zip(outs, golds):
        o = parse_out(out)
        if o is None or any(k not in o for k in keys):
            continue
        json_ok += 1
        good = {k: int(deep_eq(deep_norm(o.get(k)), deep_norm(gold.get(k))))
                for k in keys}
        for k in keys:
            per_key[k] += good[k]
        if all(good.values()):
            joint += 1
            field_ok += 1
    n = len(records)
    row = {"n": n, "json_ok": json_ok / n, "joint": joint / n,
           "per_key": {k: v / n for k, v in per_key.items()},
           "mean_prompt_tokens": statistics.mean(evtok)}
    if gold_in:
        row["gold_in_window"] = statistics.mean(gold_in)
    row["examples"] = [{"out": o[:90], "gold": json.dumps(g)[:90]}
                       for o, g in zip(outs[:3], golds[:3])]
    row["_outs"] = outs
    return row


# ------------------------------------------------------------------ bench


@torch.no_grad()
def bench(R: Runner, task: dict, system: str, user: str, reps: int = 5) -> dict:
    text = build_prompt(R.tok_b, system, user)
    ids = torch.tensor(R.tok_b(text, add_special_tokens=False)["input_ids"],
                       device=R.dev)[None]
    mask = torch.ones_like(ids)
    emb = R.B.get_input_embeddings()(ids)
    for _ in range(2):
        R.B(inputs_embeds=emb, attention_mask=mask, use_cache=False)
    torch.cuda.synchronize()
    ts = []
    for _ in range(reps):
        t0 = time.time()
        R.B(inputs_embeds=emb, attention_mask=mask, use_cache=False)
        torch.cuda.synchronize()
        ts.append((time.time() - t0) * 1000)
    cfg = R.B.config
    kv = (2 * cfg.num_hidden_layers * getattr(cfg, "num_key_value_heads", cfg.num_attention_heads)
          * getattr(cfg, "head_dim", cfg.hidden_size // cfg.num_attention_heads)
          * ids.shape[1] * 2)          # bf16
    return {"tokens": int(ids.shape[1]), "prefill_ms_median": statistics.median(ts),
            "kv_bytes": int(kv)}


# ------------------------------------------------------------------ commands


def cmd_build_squad(args) -> None:
    from prompt_realestate import (SPEC, SHORT_SPEC, MIN_SPEC, load_squad,
                                   make_items, paragraphs)
    os.makedirs(args.out, exist_ok=True)
    tr_p, te_p = paragraphs(load_squad("train")), paragraphs(load_squad("validation"))
    te_titles = {t for t, _ in te_p}
    tr_p = {k: v for k, v in tr_p.items() if k[0] not in te_titles}
    tr = make_items(tr_p, args.n_train, None, 0, seed=11, n_distract=args.distract)
    te = make_items(te_p, args.n_test, None, 0, seed=17, n_distract=args.distract)

    def dump(items, path):
        with open(path, "w", encoding="utf-8") as f:
            for it in items:
                f.write(json.dumps({"units": it["sentences"], "query": it["question"],
                                    "answer": {"a": it["gold"], "e": it["gold_idx"]},
                                    "absent": it["absent"]}, ensure_ascii=False) + "\n")

    dump(tr, os.path.join(args.out, "squad_train.jsonl"))
    dump(te, os.path.join(args.out, "squad_test.jsonl"))
    task = {"name": "squad-json", "system": SPEC, "short": SHORT_SPEC,
            "minimal": MIN_SPEC, "schema": {"a": "string", "e": "integer"},
            "examples": [], "append_schema": False}
    json.dump(task, open(os.path.join(args.out, "task_squad.json"), "w"), indent=2)
    log(f"wrote {args.out}: {len(tr)} train / {len(te)} test records")


def contract_metrics(recs: list[dict], outs: list[str], task: dict) -> dict:
    """Answer accuracy when the evidence is there, abstention when it is not."""
    abst = task.get("abstention_value") or "NOT_STATED"
    keys = list((recs[0].get("answer") or {}).keys())

    def parsed(i):
        o = parse_out(outs[i])
        return o if o is not None and all(k in o for k in keys) else None

    def hit_ok(i):
        o = parsed(i)
        if o is None:
            return 0
        g = recs[i]["answer"]
        return int(all(deep_eq(deep_norm(o.get(k)), deep_norm(g.get(k))) for k in keys))

    def abstains(i):
        o = parsed(i)
        return int(o is not None and norm(o.get("answer")) == norm(abst))

    hits = [i for i, r in enumerate(recs) if norm(r["answer"].get("answer")) != norm(abst)]
    miss = [i for i, r in enumerate(recs) if norm(r["answer"].get("answer")) == norm(abst)]
    h = [hit_ok(i) for i in hits]
    m = [abstains(i) for i in miss]
    return {"n": len(recs),
            "json_ok": sum(parsed(i) is not None for i in range(len(recs))) / len(recs),
            "hit_joint": (sum(h) / len(h)) if h else None,
            "miss_abstain": (sum(m) / len(m)) if m else None,
            "contract_joint": ((sum(h) + sum(m)) / len(recs)) if recs else None,
            "n_hit": len(hits), "n_miss": len(miss)}


def _fmt(v) -> str:
    return "  -  " if v is None else f"{v:.2f}"


def cmd_compile(args) -> None:
    task = json.load(open(args.task, encoding="utf-8"))
    recs = load_jsonl(args.data)
    if args.limit:
        recs = recs[:args.limit]
    hold = recs[:args.holdout] if args.holdout else []
    train_recs = recs[args.holdout:] if args.holdout else recs
    if not train_recs:
        raise SystemExit("no training records left after the holdout split")
    torch.manual_seed(args.seed)
    random.seed(args.seed)
    R = Runner(args.model, args.model)
    base_row = adapt_row = None
    if hold:
        base_row = evaluate(R, hold, task, render_system(task, args.base_system),
                            None, "head", args.bs, args.max_new)
        base_m = contract_metrics(hold, base_row["_outs"], task)
    system = render_system(task, args.system)
    log(f"promptc: {args.model} | rank {args.rank} | {len(train_recs)} records | "
        f"{args.steps} steps at batch {args.bs}")
    mods, secs = train(R, train_recs, system, args.steps, args.rank, args.bs,
                       args.lr, args.seed, args.log_every)
    os.makedirs(args.out, exist_ok=True)
    n_params = sum(m.A.numel() + m.Bp.numel() for m in mods.values())
    path = os.path.join(args.out, "adapter.pt")
    size = save_adapter(path, mods, {"rank": args.rank, "alpha": 16})
    gate = None
    if hold:
        adapt_row = evaluate(R, hold, task, render_system(task, "minimal"),
                             None, "head", args.bs, args.max_new)
        adapt_m = contract_metrics(hold, adapt_row["_outs"], task)
        gate = {"n": len(hold), "n_miss": base_m["n_miss"],
                "base": base_m, "compiled": adapt_m,
                "examples": adapt_row.get("examples"),
                "min_hit": args.min_hit, "min_abstain": args.min_abstain,
                "min_gain": args.min_gain}
        gate["pass"] = bool(
            adapt_m["contract_joint"] >= base_m["contract_joint"] + args.min_gain
            and (adapt_m["hit_joint"] or 0) >= args.min_hit
            and (adapt_m["miss_abstain"] or 0) >= args.min_abstain)
        log(f"\nEval (n={len(hold)} held-out, {adapt_m['n_miss']} misses):")
        log(f"  {'metric':16s}{'base + prompt':>14s}{'compiled (minimal)':>20s}")
        for k in ("json_ok", "hit_joint", "miss_abstain", "contract_joint"):
            b, a = base_m.get(k), adapt_m.get(k)
            delta = "" if (b is None or a is None) else f"  ({a - b:+.2f})"
            log(f"  {k:16s}{_fmt(b):>14s}{_fmt(a):>20s}{delta}")
        log(("PASS" if gate["pass"] else "FAIL")
            + f" - wrote {path} ({size/1e6:.2f} MB)")
        json.dump(gate, open(os.path.join(args.out, "gate.json"), "w"), indent=2)
    manifest = {"model": args.model, "rank": args.rank, "alpha": 16,
                "params": n_params, "bytes": size, "steps": args.steps,
                "batch": args.bs, "lr": args.lr, "seed": args.seed,
                "seconds": round(secs, 1), "records": len(train_recs),
                "holdout": len(hold), "system_mode": args.system,
                "minimal": render_system(task, "minimal"),
                "contract": render_system(task, args.base_system)}
    json.dump(manifest, open(os.path.join(args.out, "manifest.json"), "w"), indent=2)
    log(f"wrote {path} ({size/1e6:.2f} MB, {n_params/1e6:.2f}M params) in {secs:.0f}s")


def cmd_synth(args) -> None:
    """Turn unlabeled requests into verified pairs: teacher or existing logs."""
    task = json.load(open(args.task, encoding="utf-8"))
    inputs = load_jsonl(args.inputs)
    if args.limit:
        inputs = inputs[:args.limit]
    labels = load_jsonl(args.labels) if args.labels else None
    rng = random.Random(args.seed)
    required = list(json.loads(args.required)) if args.required else \
        list((task.get("schema") or {"a": "", "e": ""}).keys())

    if args.source == "labels":
        if labels is None or len(labels) < len(inputs):
            raise SystemExit("--source labels needs --labels with one answer per input")
        pairs = [{**r, "answer": lab["answer"]} for r, lab in zip(inputs, labels)]
        report = {"source": "labels", "n_in": len(inputs), "valid_rate": 1.0}
    else:
        R = Runner(args.model, args.model)
        probe = [{**r, "answer": {}} for r in inputs]
        row = evaluate(R, probe, task, render_system(task, args.teacher_system),
                       None, "head", args.bs, args.max_new)
        pairs, agree = [], 0
        for i, (rec, out) in enumerate(zip(inputs, row["_outs"])):
            o = parse_out(out)
            if o is None or any(k not in o for k in required):
                continue
            pairs.append({**rec, "answer": o})
            if labels and i < len(labels):
                g = labels[i]["answer"]
                agree += int(all(deep_eq(deep_norm(o.get(k)), deep_norm(g.get(k)))
                                 for k in g))
        report = {"source": f"teacher:{args.model}", "n_in": len(inputs),
                  "valid_rate": round(len(pairs) / len(inputs), 4),
                  "teacher_agreement": (round(agree / len(inputs), 4)
                                        if labels else None)}

    n_neg = 0
    if args.negatives > 0:
        pools: dict = {}
        for r in pairs:
            pools.setdefault(r.get("category"), []).append(r)
        extra = []
        for r in pairs:
            if rng.random() >= args.negatives:
                continue
            cat = r.get("category")
            donors = [p for c, ps in pools.items() if c and c != cat for p in ps]
            if donors and r.get("units"):
                d = rng.choice(donors)
                neg = dict(r.get("answer") or {})
                neg[task.get("abstention_field") or "answer"] = \
                    task.get("abstention_value") or "NOT_STATED"
                for k in ("sentence_idx", "e"):
                    if k in neg:
                        neg[k] = -1
                extra.append({**r, "units": d["units"], "absent": True,
                              "answer": neg})
                n_neg += 1
        pairs = pairs + extra

    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
    with open(args.out, "w", encoding="utf-8") as f:
        for r in pairs:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    report.update({"n_out": len(pairs), "negatives_added": n_neg, "out": args.out})
    log(json.dumps(report, indent=2))


def cmd_export(args) -> None:
    """Ship the compiled contract: merged weights (GGUF or HF) or a PEFT adapter."""
    adir = args.build
    blob = torch.load(os.path.join(adir, "adapter.pt"), map_location="cpu",
                      weights_only=False)
    if args.format == "adapter":
        cfg = {"base_model_name_or_path": args.model, "r": blob["rank"],
               "lora_alpha": blob["alpha"], "lora_dropout": 0.0, "bias": "none",
               "task_type": "CAUSAL_LM",
               "target_modules": ["q_proj", "k_proj", "v_proj", "o_proj"]}
        os.makedirs(args.out, exist_ok=True)
        json.dump(cfg, open(os.path.join(args.out, "adapter_config.json"), "w"), indent=2)
        sd = {}
        for k, v in blob["state"].items():
            i, name, ab = k.split(".")
            proj = f"base_model.model.model.layers.{i}.self_attn.{name}"
            sd[f"{proj}.lora_{'A' if ab == 'A' else 'B'}.weight"] = v
        from safetensors.torch import save_file
        save_file(sd, os.path.join(args.out, "adapter_model.safetensors"))
        log(f"wrote PEFT adapter ({os.path.getsize(os.path.join(args.out, 'adapter_model.safetensors'))/1e6:.2f} MB) to {args.out}")
        return

    R = Runner(args.model, args.model)
    tg.LORA_ON = False
    load_adapter(R, os.path.join(adir, "adapter.pt"), merge=True)
    tmp = tempfile.mkdtemp(prefix="promptc_merged_")
    R.B.save_pretrained(tmp, safe_serialization=True)
    R.tok_b.save_pretrained(tmp)
    if args.format == "hf":
        import shutil
        shutil.copytree(tmp, args.out, dirs_exist_ok=True)
        log(f"wrote merged HF model to {args.out}")
        return
    conv = os.path.join("vendor", "llama.cpp", "convert_hf_to_gguf.py")
    if not os.path.isfile(conv):
        raise SystemExit(f"GGUF converter not found at {conv}")
    for mod in ("gguf", "sentencepiece"):
        try:
            __import__(mod)
        except ModuleNotFoundError:
            log(f"installing {mod} (needed by the llama.cpp converter)")
            subprocess.run([sys.executable, "-m", "pip", "install", "--quiet", mod],
                           check=True)
    cmd = [sys.executable, conv, tmp, "--outfile", args.out, "--outtype", args.outtype]
    log(" ".join(cmd))
    subprocess.run(cmd, check=True)
    log(f"wrote {args.out} ({os.path.getsize(args.out)/1e6:.1f} MB)")





def cmd_eval(args) -> None:
    task = json.load(open(args.task, encoding="utf-8"))
    recs = load_jsonl(args.data)
    if args.limit:
        recs = recs[:args.limit]
    R = Runner(args.model, args.model)
    tg.LORA_ON = False
    if args.adapter:
        load_adapter(R, os.path.join(args.adapter, "adapter.pt"), args.merge)
    system = render_system(task, args.system)
    row = evaluate(R, recs, task, system, args.budget, args.select, args.bs,
                   args.max_new)
    outs = row.pop("_outs", None)
    if args.dump and outs is not None:
        with open(args.dump, "w", encoding="utf-8") as f:
            for o in outs:
                f.write(json.dumps(o, ensure_ascii=False) + "\n")
        log(f"wrote {len(outs)} outputs to {args.dump}")
    row.update({"model": args.model, "system": args.system, "adapter": bool(args.adapter),
                "budget": args.budget, "select": args.select})
    log(json.dumps({k: v for k, v in row.items() if k != "examples"}, indent=2))
    if args.out:
        os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
        json.dump(row, open(args.out, "w"), indent=2)
        log(f"wrote {args.out}")


def cmd_bench(args) -> None:
    task = json.load(open(args.task, encoding="utf-8"))
    recs = load_jsonl(args.data)
    rec = recs[0]
    user = record_user(rec)
    R = Runner(args.model, args.model)
    out = {}
    tg.LORA_ON = False
    for mode in ("minimal", "short", "contract"):
        out[f"base_{mode}"] = bench(R, task, render_system(task, mode), user)
        out["base_minimal"] = bench(R, task, render_system(task, "minimal"), user)
    if args.adapter:
        load_adapter(R, os.path.join(args.adapter, "adapter.pt"), args.merge)
        out["adapt_minimal"] = bench(R, task, render_system(task, "minimal"), user)
    for k, v in out.items():
        log(f"  {k:16s} {v['tokens']:5d} tok  {v['prefill_ms_median']:7.1f} ms  "
            f"KV {v['kv_bytes']/1e6:6.2f} MB")
    if args.out:
        json.dump(out, open(args.out, "w"), indent=2)
        log(f"wrote {args.out}")


def main() -> None:
    ap = argparse.ArgumentParser(prog="promptc")
    sub = ap.add_subparsers(dest="cmd", required=True)

    b = sub.add_parser("build-squad")
    b.add_argument("--out", default="data/promptc")
    b.add_argument("--n-train", type=int, default=1200)
    b.add_argument("--n-test", type=int, default=300)
    b.add_argument("--distract", type=int, default=2)
    b.set_defaults(fn=cmd_build_squad)

    c = sub.add_parser("compile")
    c.add_argument("--task", required=True)
    c.add_argument("--data", required=True)
    c.add_argument("--out", required=True)
    c.add_argument("--model", default="Qwen/Qwen2.5-1.5B-Instruct")
    c.add_argument("--rank", type=int, default=8)
    c.add_argument("--steps", type=int, default=300)
    c.add_argument("--bs", type=int, default=8)
    c.add_argument("--lr", type=float, default=1e-3)
    c.add_argument("--seed", type=int, default=1234)
    c.add_argument("--system", default="minimal",
                   choices=["contract", "short", "minimal"],
                   help="prompt used while training; the adapter replaces the contract, "
                        "so train on the minimal instruction and eval the same way")
    c.add_argument("--limit", type=int, default=0)
    c.add_argument("--holdout", type=int, default=0,
                   help="hold out the first N pairs and print the pass/fail gate")
    c.add_argument("--base-system", default="contract",
                   choices=["contract", "short", "minimal"])
    c.add_argument("--max-new", type=int, default=192)
    c.add_argument("--min-hit", type=float, default=0.40)
    c.add_argument("--min-abstain", type=float, default=0.60)
    c.add_argument("--min-gain", type=float, default=0.10)
    c.add_argument("--log-every", type=int, default=50)
    c.set_defaults(fn=cmd_compile)

    s = sub.add_parser("synth")
    s.add_argument("--task", required=True)
    s.add_argument("--inputs", required=True)
    s.add_argument("--out", required=True)
    s.add_argument("--source", default="teacher", choices=["teacher", "labels"])
    s.add_argument("--labels", default="")
    s.add_argument("--teacher-system", default="contract",
                   choices=["contract", "short", "minimal"])
    s.add_argument("--required", default="", help='JSON list of required keys')
    s.add_argument("--negatives", type=float, default=0.0,
                   help="fraction of pairs to pair with a mismatched chunk")
    s.add_argument("--model", default="Qwen/Qwen2.5-1.5B-Instruct")
    s.add_argument("--bs", type=int, default=8)
    s.add_argument("--max-new", type=int, default=192)
    s.add_argument("--seed", type=int, default=7)
    s.add_argument("--limit", type=int, default=0)
    s.set_defaults(fn=cmd_synth)

    x = sub.add_parser("export")
    x.add_argument("--build", required=True)
    x.add_argument("--out", required=True)
    x.add_argument("--format", default="gguf", choices=["gguf", "hf", "adapter"])
    x.add_argument("--outtype", default="f16")
    x.add_argument("--model", default="Qwen/Qwen2.5-1.5B-Instruct")
    x.set_defaults(fn=cmd_export)

    e = sub.add_parser("eval")
    e.add_argument("--task", required=True)
    e.add_argument("--data", required=True)
    e.add_argument("--adapter", default="")
    e.add_argument("--model", default="Qwen/Qwen2.5-1.5B-Instruct")
    e.add_argument("--system", default="minimal", choices=["contract", "short", "minimal"])
    e.add_argument("--budget", type=int, default=0)
    e.add_argument("--select", default="head",
                   choices=["head", "lex", "bm25", "dense", "bge"])
    e.add_argument("--merge", action="store_true",
                   help="bake the adapter into the weights (0 ms adapter overhead)")
    e.add_argument("--bs", type=int, default=8)
    e.add_argument("--max-new", type=int, default=192,
                   help="generation cap; a nested JSON answer is ~80 tokens")
    e.add_argument("--limit", type=int, default=0)
    e.add_argument("--out", default="")
    e.add_argument("--dump", default="", help="write one generated output per line")
    e.set_defaults(fn=cmd_eval)

    n = sub.add_parser("bench")
    n.add_argument("--task", required=True)
    n.add_argument("--data", required=True)
    n.add_argument("--adapter", default="")
    n.add_argument("--merge", action="store_true")
    n.add_argument("--model", default="Qwen/Qwen2.5-1.5B-Instruct")
    n.add_argument("--out", default="")
    n.set_defaults(fn=cmd_bench)

    args = ap.parse_args()
    if getattr(args, "budget", 0) == 0:
        args.budget = None
    args.fn(args)


if __name__ == "__main__":
    main()
