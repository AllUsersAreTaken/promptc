"""Alien latent telepathy: a trained continuous channel through a frozen receiver.

Sender A reads a ledger of 6 records (pseudo-name -> 4-digit number) plus the
question. Receiver B sees only the question. The only thing that crosses the
channel is K continuous vectors written into B's input embedding layer. A and B
are frozen; the channel (K queries cross-attending over A's last-layer states,
then a linear map into B's embedding space) is trained by backpropagating B's
answer cross-entropy straight through the frozen receiver.

Arms
  none     : B answers from the question alone (floor)
  soft-K   : K trained latent vectors, K in {1,2,4}
  words-T  : A prompted to transmit in at most T English tokens (no training)
  shuffled : K=4 latents taken from a different item (control)
  oracle   : the whole ledger in text (ceiling)

A number is one token per digit in Qwen2.5 (asserted at run time), so a 4-digit
number costs 4 English tokens and the compression ratio is exact.

Usage
  .venv/Scripts/python.exe harness/telepathy_gate.py --K 4 --Q 2 --steps 1500
  .venv/Scripts/python.exe harness/telepathy_gate.py --K 4 --Q 2 --cross
Env: MODE=smoke cuts the run down. Output: results/telepathy/*.json
"""

from __future__ import annotations

import argparse
import json
import math
import os
import random
import re
import time

import torch
import torch.nn as nn
import torch.nn.functional as F
from transformers import AutoModelForCausalLM, AutoTokenizer

CONS = "bdfgklmnprstvz"
VOW = "aeiou"
SYS_RECV = ("You are a receiver. Answer with only the requested ledger numbers, "
            "separated by commas.")
SYS_SEND = ("You are the sender. The receiver will answer the question and only sees "
            "a short code you produce. Read the ledger carefully.")


def log(msg: str) -> None:
    print(msg, flush=True)


# ---------------------------------------------------------------- task


def make_names(n: int, seed: int = 7) -> list[str]:
    rng = random.Random(seed)
    out: set[str] = set()
    while len(out) < n:
        s = "".join(rng.choice(CONS if i % 2 == 0 else VOW)
                    for i in range(rng.choice([4, 5, 6])))
        out.add(s.capitalize())
    return sorted(out)


def name_pools(n_train: int, n_val: int, n_test: int) -> tuple[list[str], ...]:
    names = make_names(n_train + n_val + n_test)
    return (names[:n_train], names[n_train:n_train + n_val],
            names[n_train + n_val:])


def make_items(n: int, ents: list[str], q_n: int, seed: int,
               n_rec: int = 6) -> list[dict]:
    rng = random.Random(seed)
    items = []
    for _ in range(n):
        recs = rng.sample(ents, n_rec)
        nums = [rng.randrange(1000, 10000) for _ in recs]
        asked = sorted(rng.sample(range(n_rec), q_n))
        ledger = "\n".join(f"{recs[i]}: {nums[i]}" for i in range(n_rec))
        qents = [recs[i] for i in asked]
        if q_n == 1:
            q = f"What is the ledger number for {qents[0]}?"
        else:
            q = ("What are the ledger numbers for " + ", ".join(qents[:-1]) +
                 f" and {qents[-1]}?")
        items.append({"ledger": ledger, "question": q,
                      "answer": [nums[i] for i in asked]})
    return items


def answer_text(item: dict) -> str:
    return ", ".join(str(x) for x in item["answer"])


def grade(text: str, gold: list[int]) -> tuple[bool, int]:
    """Exact ordered match + number of positions correct.

    Thousands separators are joined first ("4,689" is one number, not two), the
    list separator is still a comma, so joining is done only on the 3-digit tail.
    """
    t = re.sub(r"(\d),(\d{3})\b", r"\1\2", text)
    nums = [int(x) for x in re.findall(r"\d+", t.replace(",", " ")) if len(x) >= 3]
    if nums[:len(gold)] == list(gold):
        return True, len(gold)
    # an unseparated digit string ("57894896") is still a correct transmission
    if re.sub(r"\D", "", t).startswith("".join(str(g) for g in gold)):
        return True, len(gold)
    hit = sum(1 for a, b in zip(nums, gold) if a == b)
    return False, hit


LORA_ON = True


class LoRALinear(nn.Module):
    """Zero-initialised low-rank adapter on a frozen linear layer."""

    def __init__(self, base: nn.Linear, r: int = 8, alpha: int = 16):
        super().__init__()
        self.base = base
        for p in self.base.parameters():
            p.requires_grad_(False)
        self.A = nn.Parameter(torch.empty(r, base.in_features))
        self.Bp = nn.Parameter(torch.zeros(base.out_features, r))
        nn.init.kaiming_uniform_(self.A, a=math.sqrt(5))
        self.scale = alpha / r

    def forward(self, x):
        out = self.base(x)
        if not LORA_ON:
            return out
        A = self.A.to(x.dtype)
        Bp = self.Bp.to(x.dtype)
        d = F.linear(F.linear(x, A), Bp) * self.scale
        return out + d.to(out.dtype)


def add_lora(model, r: int = 8, alpha: int = 16) -> list[nn.Parameter]:
    ps = []
    for layer in model.model.layers:
        att = layer.self_attn
        for name in ("q_proj", "k_proj", "v_proj", "o_proj"):
            lin = getattr(att, name)
            mod = LoRALinear(lin, r, alpha).to(device=lin.weight.device)
            setattr(att, name, mod)
            ps += [mod.A, mod.Bp]
    return ps


# ---------------------------------------------------------------- channel


class Channel(nn.Module):
    """K queries cross-attend over A's states, then write into B's embedding layer.

    mode="linear": the head writes K free vectors (fails to train at this budget).
    mode="chord" : the head writes K *distributions over B's vocabulary* and the
    vector handed to B is the mixture z_k = softmax(logits_k / tau) @ E_B. Each
    latent is therefore a continuous superposition of English tokens (a chord),
    which keeps it on the manifold B's frozen copy circuit was trained on while
    still carrying more than one token of information per slot.
    """

    def __init__(self, d_in: int, d_b: int, K: int, init_emb: torch.Tensor,
                 norm_target: float, mode: str = "linear", tau_init: float = 1.0,
                 heads: int = 4):
        super().__init__()
        self.K, self.d_in, self.mode, self.H = K, d_in, mode, heads
        self.dh = d_b // heads
        assert self.dh * heads == d_b, "d_b must divide into heads"
        self.register_buffer("E", init_emb.detach().clone(), persistent=False)
        # queries are conditioned on A's state at the last prompt token, so a slot can
        # ask "where is the record this question names?" instead of a fixed question.
        self.qctx = nn.Linear(d_in, self.H * self.dh)
        self.slot = nn.Parameter(torch.randn(K, self.H * self.dh) * 0.02)
        self.wk = nn.Linear(d_in, self.H * self.dh, bias=False)
        self.wv = nn.Linear(d_in, d_b, bias=False)
        self.mlp = nn.Sequential(nn.Linear(d_b, d_b), nn.GELU(),
                                 nn.Linear(d_b, d_b))
        self.out = nn.Linear(d_b, d_b, bias=False)
        idx = torch.randint(0, init_emb.shape[0], (K,))
        self.bias = nn.Parameter(init_emb[idx].float().clone())
        self.gain = nn.Parameter(torch.ones(K))
        self.log_tau = nn.Parameter(torch.full((K,), math.log(tau_init)))
        self.norm_target = norm_target
        self.last_p = None
        nn.init.xavier_uniform_(self.wk.weight)
        nn.init.xavier_uniform_(self.wv.weight)
        nn.init.zeros_(self.mlp[2].weight)
        nn.init.zeros_(self.mlp[2].bias)
        nn.init.xavier_uniform_(self.out.weight, gain=0.5)

    def forward(self, h: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        B, T, _ = h.shape
        last = mask.sum(-1).long().clamp_min(1) - 1
        hl = h[torch.arange(B, device=h.device), last]              # [B,d_in]
        q = (self.qctx(hl)[:, None, :] + self.slot[None]).view(B, self.K, self.H, self.dh)
        k = self.wk(h).view(B, T, self.H, self.dh).transpose(1, 2)
        v = self.wv(h).view(B, T, self.H, self.dh).transpose(1, 2)
        s = (q.transpose(1, 2) @ k.transpose(-1, -2)) / math.sqrt(self.dh)
        s = s.masked_fill(~mask[:, None, None, :].bool(), -1e9)
        c = (s.softmax(-1) @ v).transpose(1, 2).reshape(B, self.K, -1)
        c = c + self.mlp(c)
        if self.mode == "chord":
            tau = self.log_tau.clamp(math.log(0.05), math.log(20.0)).exp()[None, :, None]
            logits = (self.out(c) @ self.E.T) / tau                 # [B,K,V]
            p = logits.float().softmax(-1).to(self.E.dtype)
            self.last_p = p.detach().float()
            z = p @ self.E
        else:
            z = c
        z = z + self.bias
        z = F.normalize(z, dim=-1) * (self.norm_target * self.gain[None, :, None])
        return z


# ---------------------------------------------------------------- generation


@torch.no_grad()
def greedy(model, emb: torch.Tensor, mask: torch.Tensor, n_new: int) -> torch.Tensor:
    B = emb.shape[0]
    past = None
    cur, cur_mask = emb, mask
    ids = torch.zeros(B, n_new, dtype=torch.long, device=emb.device)
    emb_layer = model.get_input_embeddings()
    done = torch.zeros(B, dtype=torch.bool, device=emb.device)
    for t in range(n_new):
        o = model(inputs_embeds=cur, attention_mask=cur_mask,
                  past_key_values=past, use_cache=True)
        past = o.past_key_values
        nxt = o.logits[:, -1].float().argmax(-1)
        eos = int(getattr(model.config, "eos_token_id", 0) or 0)
        nxt = torch.where(done, torch.full_like(nxt, eos), nxt)
        ids[:, t] = nxt
        done |= nxt == eos
        if bool(done.all()):
            ids[:, t + 1:] = nxt[:, None]
            break
        cur = emb_layer(nxt[:, None]).to(emb.dtype)
        cur_mask = torch.cat([cur_mask, torch.ones(B, 1, device=emb.device)], 1)
    return ids


class Runner:
    def __init__(self, sender: str, receiver: str):
        self.dev = "cuda" if torch.cuda.is_available() else "cpu"
        self.dtype = torch.bfloat16 if self.dev == "cuda" else torch.float32
        self.tok_a = AutoTokenizer.from_pretrained(sender)
        self.tok_b = AutoTokenizer.from_pretrained(receiver)
        self.A = AutoModelForCausalLM.from_pretrained(sender, dtype=self.dtype).to(self.dev).eval()
        self.B = (self.A if receiver == sender else
                  AutoModelForCausalLM.from_pretrained(receiver, dtype=self.dtype).to(self.dev).eval())
        for p in self.A.parameters():
            p.requires_grad_(False)
        for p in self.B.parameters():
            p.requires_grad_(False)
        self.emb_b = self.B.get_input_embeddings()
        self.d_a = self.A.config.hidden_size
        self.d_b = self.B.config.hidden_size
        self.d_in = 2 * self.d_a          # two depths of A, concatenated
        self.l_mid = int(round(0.75 * (self.A.config.num_hidden_layers - 1)))
        with torch.no_grad():
            w = self.emb_b.weight.float()
            self.norm_target = float(w.norm(dim=-1).mean())
        self.pad_b = self.tok_b.pad_token_id or self.tok_b.eos_token_id
        self.eos_b = self.tok_b.eos_token_id

    # -- text -> ids
    def _chat(self, tok, system: str, user: str) -> str:
        if getattr(tok, "chat_template", None):
            return tok.apply_chat_template(
                [{"role": "system", "content": system},
                 {"role": "user", "content": user}],
                tokenize=False, add_generation_prompt=True)
        return f"{system}\n\n{user}\n"

    def sender_ids(self, item: dict, answer_pass: bool = False) -> list[int]:
        txt = self._chat(self.tok_a, SYS_SEND,
                         f"Ledger:\n{item['ledger']}\n\n{item['question']}")
        ids = self.tok_a(txt, add_special_tokens=False)["input_ids"]
        if answer_pass:   # sender works the answer out in its own forward pass
            ids = ids + self.tok_a(answer_text(item), add_special_tokens=False)["input_ids"]
        return ids[:224]

    def recv_ids(self, question: str, extra: str | None = None) -> list[int]:
        user = (f"Ledger:\n{extra}\n\n{question}" if extra and extra.startswith("Ledger")
                else (f"Sender's message: {extra}\n\n{question}" if extra else question))
        txt = self._chat(self.tok_b, SYS_RECV, user)
        return self.tok_b(txt, add_special_tokens=False)["input_ids"]

    # -- A states, cached on CPU
    @torch.no_grad()
    def sender_states(self, items: list[dict], bs: int = 32,
                      answer_pass: bool = False) -> tuple[list[torch.Tensor], list[torch.Tensor]]:
        states, masks = [], []
        for i in range(0, len(items), bs):
            chunk = items[i:i + bs]
            seqs = [self.sender_ids(it, answer_pass) for it in chunk]
            L = max(len(s) for s in seqs)
            ids = torch.full((len(chunk), L), self.tok_a.pad_token_id or 0,
                             dtype=torch.long, device=self.dev)
            for j, s in enumerate(seqs):
                ids[j, L - len(s):] = torch.tensor(s, device=self.dev)
            m = torch.zeros(len(chunk), L, device=self.dev)
            for j, s in enumerate(seqs):
                m[j, L - len(s):] = 1
            o = self.A(input_ids=ids, attention_mask=m, output_hidden_states=True,
                       use_cache=False, logits_to_keep=1)
            h = torch.cat([o.hidden_states[self.l_mid], o.hidden_states[-1]], -1).float()
            for j, s in enumerate(seqs):
                states.append(h[j, L - len(s):].half().cpu())
                masks.append(torch.ones(len(s)))
        return states, masks

    # -- precomputed B token ids (question prompts and answer targets)
    def prep(self, items: list[dict]) -> dict:
        return {
            "q": [torch.tensor(self.recv_ids(it["question"])) for it in items],
            "a": [torch.tensor(self.tok_b(answer_text(it), add_special_tokens=False)["input_ids"])
                  for it in items],
        }

    def q_batch(self, qids: list[torch.Tensor], z: torch.Tensor | None = None,
                zpos: str = "suffix"):
        """Question prompt, with the K latent vectors prepended or appended."""
        K = 0 if z is None else z.shape[1]
        L = max(len(x) for x in qids)
        pad = K if zpos == "prefix" else 0
        seq = torch.full((len(qids), pad + L), self.pad_b, dtype=torch.long, device=self.dev)
        mask = torch.zeros(len(qids), pad + L, device=self.dev)
        for j, x in enumerate(qids):
            x = x.to(self.dev)
            seq[j, pad + L - len(x):] = x
            mask[j, pad + L - len(x):] = 1
        emb = self.emb_b(seq)
        if z is None:
            return emb, mask
        zz = z.to(device=emb.device, dtype=emb.dtype)
        if zpos == "prefix":
            emb = torch.cat([zz, emb[:, K:]], 1)
            mask[:, :K] = 1
        else:
            emb = torch.cat([emb, zz], 1)
            mask = torch.cat([mask, torch.ones(len(qids), K, device=self.dev)], 1)
        return emb, mask

    # -- B inputs with optional soft prefix
    def recv_batch(self, items: list[dict], z: torch.Tensor | None = None,
                   extra: list[str | None] | None = None, qids=None,
                   zpos: str = "suffix"):
        ids = (qids if qids is not None else
               [torch.tensor(self.recv_ids(it["question"],
                                           None if extra is None else extra[j]))
                for j, it in enumerate(items)])
        return self.q_batch(ids, z, zpos)

    def answer_ids(self, items: list[dict], ans=None) -> torch.Tensor:
        out = (ans if ans is not None else
               [self.tok_b(answer_text(it), add_special_tokens=False)["input_ids"]
                for it in items])
        L = max(len(x) for x in out)
        ids = torch.full((len(out), L), -100, dtype=torch.long, device=self.dev)
        for j, x in enumerate(out):
            ids[j, :len(x)] = x.to(self.dev)
        return ids

    @torch.no_grad()
    def say(self, items: list[dict], z=None, extra=None, n_new: int = 16,
            zpos: str = "suffix") -> list[str]:
        emb, mask = self.recv_batch(items, z=z, extra=extra, zpos=zpos)
        ids = greedy(self.B, emb, mask, n_new)
        return self.tok_b.batch_decode(ids, skip_special_tokens=True)


def collate(states, masks, idx):
    ss = [states[i] for i in idx]
    L = max(len(s) for s in ss)
    h = torch.zeros(len(idx), L, ss[0].shape[-1])
    m = torch.zeros(len(idx), L)
    for j, s in enumerate(ss):
        h[j, :len(s)] = s.float()
        m[j, :len(s)] = 1
    return h, m


# ---------------------------------------------------------------- training


def answer_step(R: Runner, chan: Channel, states, masks, prep, idx, zpos="suffix"):
    """One teacher-forced pass: logits only over the answer region (cheap)."""
    h, m = collate(states, masks, idx)
    ans = R.answer_ids(None, ans=[prep["a"][i] for i in idx])
    with torch.autocast("cuda", dtype=R.dtype, enabled=R.dev == "cuda"):
        z = chan(h.to(R.dev), m.to(R.dev))
        qids = [prep["q"][i] for i in idx]
        a_in = ans[:, :-1].masked_fill(ans[:, :-1] < 0, R.pad_b)
        a_mask = (ans[:, :-1] > -100).float()
        if zpos == "suffix":
            qemb, qmask = R.q_batch(qids, None, zpos)
            inp = torch.cat([qemb, z.to(qemb.dtype), R.emb_b(a_in)], 1)
            mask = torch.cat([qmask, torch.ones(len(idx), z.shape[1], device=R.dev),
                              a_mask], 1)
        else:
            qemb, qmask = R.q_batch(qids, z, zpos)
            inp = torch.cat([qemb, R.emb_b(a_in)], 1)
            mask = torch.cat([qmask, a_mask], 1)
        o = R.B(inputs_embeds=inp, attention_mask=mask, use_cache=False,
                logits_to_keep=ans.shape[1])
    return o.logits.float(), ans


def train_channel(R: Runner, items, states, masks, K, args, prep, val_bundle=None,
                  extra_params=None):
    chan = Channel(R.d_in, R.d_b, K, R.emb_b.weight.detach(), R.norm_target,
                   mode=args.chan, tau_init=args.tau, heads=args.heads).to(R.dev)
    extra_params = list(extra_params or [])
    params = [p for p in chan.parameters() if p.requires_grad] + extra_params
    log(f"channel: {sum(p.numel() for p in chan.parameters() if p.requires_grad)/1e6:.2f}M "
        f"trainable params, heads={args.heads}, mode={args.chan}, "
        f"answer_pass={args.answer_pass}, lora_r={args.lora} "
        f"(+{sum(p.numel() for p in extra_params)/1e6:.2f}M adapter)")
    opt = torch.optim.AdamW(params, lr=args.lr, weight_decay=0.0)
    sched = torch.optim.lr_scheduler.OneCycleLR(
        opt, max_lr=args.lr, total_steps=args.steps, pct_start=0.1)
    gen = torch.Generator().manual_seed(args.seed)
    t0 = time.time()
    best = {"val_tok": -1.0, "step": -1, "state": None, "traj": []}
    for step in range(1, args.steps + 1):
        idx = torch.randint(0, len(items), (args.batch,), generator=gen).tolist()
        lg, ans = answer_step(R, chan, states, masks, prep, idx, args.zpos)
        loss = F.cross_entropy(lg.reshape(-1, lg.shape[-1]), ans.reshape(-1),
                               ignore_index=-100)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(params, 1.0)
        opt.step()
        sched.step()
        if step % args.log_every == 0 or step == 1:
            valid = ans > -100
            acc = ((lg.argmax(-1) == ans) & valid).sum().item() / max(1, valid.sum().item())
            log(f"  step {step:4d}  loss {loss.item():.4f}  tok_acc {acc:.3f}  "
                f"{time.time() - t0:.0f}s")
        if val_bundle is not None and (step % args.eval_every == 0 or step == args.steps):
            vt = eval_tok(R, chan, *val_bundle, zpos=args.zpos)
            best["traj"].append({"step": step, "val_tok": vt, "loss": float(loss.item())})
            if vt > best["val_tok"]:
                best.update({"val_tok": vt, "step": step,
                             "state": {k: v.detach().clone()
                                       for k, v in chan.state_dict().items()}})
            log(f"  step {step:4d}  val tok_acc {vt:.3f}  best {best['val_tok']:.3f} "
                f"@{best['step']}")
    if best["state"] is not None:
        chan.load_state_dict(best["state"])
    log(f"trained K={K} in {time.time() - t0:.0f}s (best val tok {best['val_tok']:.3f})")
    return chan, best["traj"]


@torch.no_grad()
def eval_tok(R: Runner, chan: Channel, items, states, masks, prep, bs: int = 32,
             zpos: str = "suffix") -> float:
    hit = tot = 0
    for i in range(0, len(items), bs):
        idx = list(range(i, min(i + bs, len(items))))
        lg, ans = answer_step(R, chan, states, masks, prep, idx, zpos)
        valid = ans > -100
        hit += ((lg.argmax(-1) == ans) & valid).sum().item()
        tot += valid.sum().item()
    return hit / max(1, tot)


# ---------------------------------------------------------------- geometry


@torch.no_grad()
def geometry(R: Runner, chan: Channel, items, states, masks) -> dict:
    h, m = collate(states, masks, list(range(len(items))))
    z = chan(h.to(R.dev), m.to(R.dev))
    w = F.normalize(R.emb_b.weight.detach().float(), dim=-1)
    cos = F.normalize(z.float(), dim=-1) @ w.T           # [N,K,V]
    ctop = cos.topk(20, dim=-1)
    p = getattr(chan, "last_p", None)
    rows = []
    for i, it in enumerate(items):
        digits = [t for n in it["answer"] for t in str(n)]
        best_hits, tops, probs = 0, [], []
        for k in range(z.shape[1]):
            idx = (p[i, k].topk(20).indices if p is not None else ctop.indices[i, k])
            toks = [R.tok_b.decode([t]) for t in idx.tolist()]
            tops.append(toks)
            if p is not None:
                pr = p[i, k].topk(20).values.tolist()
                probs.append([round(x, 4) for x in pr[:5]])
            best_hits = max(best_hits, sum(1 for t in toks if t.strip() in digits))
        rows.append({"top1_cos": ctop.values[i, :, 0].tolist(), "digit_hits": best_hits,
                     "top_tokens": tops, "top_probs": probs})
    import statistics
    flat = [c for r in rows for c in r["top1_cos"]]
    out = {"mean_top1_cos": statistics.mean(flat),
           "mean_best_digit_hits": statistics.mean([r["digit_hits"] for r in rows]),
           "frac_items_ge2_digits": sum(1 for r in rows if r["digit_hits"] >= 2) / len(rows),
           "examples": rows[:8],
           "latent_norm": float(z.float().norm(dim=-1).mean())}
    if p is not None:
        ent = -(p.clamp_min(1e-12).log() * p).sum(-1)          # [N,K]
        top1p = p.max(-1).values
        out["chord_tokens_eff"] = float(ent.exp().mean())
        out["chord_top1_prob"] = float(top1p.mean())
        out["tau"] = chan.log_tau.clamp(math.log(0.05), math.log(20.0)).exp().tolist()
        out["mean_top1_cos_chord"] = out["mean_top1_cos"]
    return out


# ---------------------------------------------------------------- main


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--K", type=int, default=4)
    ap.add_argument("--Q", type=int, default=2)
    ap.add_argument("--steps", type=int, default=1500)
    ap.add_argument("--batch", type=int, default=24)
    ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--train-items", type=int, default=4000)
    ap.add_argument("--test-items", type=int, default=200)
    ap.add_argument("--sender", default="Qwen/Qwen2.5-1.5B-Instruct")
    ap.add_argument("--receiver", default=None)
    ap.add_argument("--cross", action="store_true")
    ap.add_argument("--words", default="4,8,16,32")
    ap.add_argument("--log-every", type=int, default=100)
    ap.add_argument("--eval-every", type=int, default=250)
    ap.add_argument("--seed", type=int, default=1234)
    ap.add_argument("--zpos", default="suffix", choices=["suffix", "prefix"])
    ap.add_argument("--chan", default="linear", choices=["chord", "linear"])
    ap.add_argument("--tau", type=float, default=1.0)
    ap.add_argument("--heads", type=int, default=4)
    ap.add_argument("--answer-pass", action="store_true")
    ap.add_argument("--lora", type=int, default=0)
    ap.add_argument("--tag", default="")
    ap.add_argument("--no-train", action="store_true")
    args = ap.parse_args()
    global LORA_ON
    recv = args.receiver or ("HuggingFaceTB/SmolLM2-360M-Instruct"
                             if args.cross else args.sender)

    torch.manual_seed(args.seed)
    random.seed(args.seed)
    R = Runner(args.sender, recv)
    tag = args.tag or (f"{args.sender.split('/')[-1]}__{recv.split('/')[-1]}"
                       f"_K{args.K}_Q{args.Q}")
    log(f"sender={args.sender} receiver={recv} d={R.d_a}->{R.d_b} K={args.K} Q={args.Q} "
        f"dev={R.dev}")

    tr, va, te = name_pools(args.train_items, 200, 200)
    train = make_items(args.train_items, tr, args.Q, seed=11)
    val = make_items(200, va, args.Q, seed=12)
    test = make_items(args.test_items, te, args.Q, seed=13)

    digit_cost = len(R.tok_a("1846", add_special_tokens=False)["input_ids"])
    log(f"digits per 4-digit number in A's tokenizer: {digit_cost} "
        f"(English cost of one answer: {digit_cost * args.Q} tokens)")

    t0 = time.time()
    log("caching sender states ...")
    s_tr, m_tr = R.sender_states(train, answer_pass=args.answer_pass)
    s_va, m_va = R.sender_states(val, answer_pass=args.answer_pass)
    s_te, m_te = R.sender_states(test, answer_pass=args.answer_pass)
    prep_tr, prep_va, prep_te = R.prep(train), R.prep(val), R.prep(test)
    lens = {len(x) for x in prep_tr["a"]}
    log(f"states cached ({time.time() - t0:.0f}s); answer lengths {sorted(lens)}")

    lora_params = []
    if args.lora:
        lora_params = add_lora(R.B, args.lora)
        log(f"LoRA r={args.lora} on q/k/v/o of every layer: "
            f"{sum(p.numel() for p in lora_params)/1e6:.2f}M params")

    chan, traj = None, []
    if not args.no_train:
        chan, traj = train_channel(R, train, s_tr, m_tr, args.K, args, prep_tr,
                                   val_bundle=(val, s_va, m_va, prep_va),
                                   extra_params=lora_params)

    # ---- arms
    def run_arm(name, subset, z, extra=None, n_new=16):
        texts = R.say(subset, z=z, extra=extra, n_new=n_new, zpos=args.zpos)
        exact = [grade(t, it["answer"])[0] for t, it in zip(texts, subset)]
        nums = sum(grade(t, it["answer"])[1] for t, it in zip(texts, subset)) / \
               (len(subset) * args.Q)
        acc = sum(exact) / len(subset)
        log(f"  {name:12s} exact {acc:.3f}  per-number {nums:.3f}   "
            f"e.g. {texts[0][:48]!r} -> {subset[0]['answer']}")
        return {"exact": acc, "per_number": nums, "n": len(subset),
                "examples": [{"out": t, "gold": it["answer"]}
                             for t, it in zip(texts[:5], subset[:5])]}

    arms = {}
    log("arms on test:")
    LORA_ON = False                       # text arms use the pristine network
    arms["none"] = run_arm("none", test, None)
    arms["oracle"] = run_arm("oracle", test, None,
                             extra=[it["ledger"] for it in test])
    if chan is not None:
        LORA_ON = bool(args.lora)
        with torch.no_grad():
            h, m = collate(s_te, m_te, list(range(len(test))))
            z_te = chan(h.to(R.dev), m.to(R.dev))
        arms["soft"] = run_arm(f"soft-K{args.K}", test, z_te)
        perm = torch.randperm(len(test), generator=torch.Generator().manual_seed(5))
        arms["shuffled"] = run_arm("shuffled", test, z_te[perm])
        arms["geometry"] = geometry(R, chan, test, s_te, m_te)
        log(f"  geometry: top1 cos {arms['geometry']['mean_top1_cos']:.3f}, "
            f"digit hits {arms['geometry']['mean_best_digit_hits']:.2f}/20, "
            f"frac>=2 {arms['geometry']['frac_items_ge2_digits']:.3f}")
        LORA_ON = False

    R.tok_a.padding_side = "left"
    for T in [int(x) for x in args.words.split(",") if x]:
        msgs = []
        budget_sys = (f"You are the sender. The receiver needs the answer to the question. "
                      f"Transmit it in at most {T} tokens and nothing else: no explanation, "
                      f"no names, no punctuation beyond what the numbers need. "
                      f"Each digit costs one token.")
        for i in range(0, len(test), 16):
            chunk = test[i:i + 16]
            texts = [R._chat(R.tok_a, budget_sys,
                             f"Ledger:\n{it['ledger']}\n\n{it['question']}")
                     for it in chunk]
            enc = R.tok_a(texts, return_tensors="pt", padding=True,
                          truncation=True, max_length=256).to(R.dev)
            with torch.no_grad():
                gen = R.A.generate(**enc, max_new_tokens=T, do_sample=False,
                                   pad_token_id=R.tok_a.pad_token_id or R.tok_a.eos_token_id)
            cut = enc["input_ids"].shape[1]
            msgs += R.tok_a.batch_decode(gen[:, cut:], skip_special_tokens=True)
        msgs = [m.strip() for m in msgs]
        arms[f"words{T}"] = run_arm(f"words-{T}", test, None, extra=msgs)
        arms[f"words{T}"]["example_msg"] = msgs[0][:80]

    body = {"sender": args.sender, "receiver": recv, "K": args.K, "Q": args.Q,
            "steps": args.steps, "lr": args.lr, "batch": args.batch,
            "n_train": len(train), "n_test": len(test), "traj": traj,
            "lora": args.lora, "zpos": args.zpos, "answer_pass": args.answer_pass,
            "chan": args.chan, "heads": args.heads,
            "digits_per_number": digit_cost, "secs": round(time.time() - t0, 1),
            "arms": arms, "bars": {"B1": 0.60, "B2": 0.05, "B3": 0.30,
                                   "B5_top1_cos": 0.60, "B5_digit_frac": 0.50}}
    os.makedirs("results/telepathy", exist_ok=True)
    path = f"results/telepathy/{tag}.json"
    with open(path, "w") as f:
        json.dump(body, f, indent=2)
    log(f"\nwrote {path}")

    log("\n=== headline ===")
    for k in ("none", "soft", "shuffled", "oracle"):
        if k in arms:
            log(f"{k:9s} exact {arms[k]['exact']:.3f}")
    for T in [int(x) for x in args.words.split(",") if x]:
        log(f"words-{T:<3d} exact {arms[f'words{T}']['exact']:.3f}")
    if "geometry" in arms:
        g = arms["geometry"]
        log(f"geometry  top1 cos {g['mean_top1_cos']:.3f}  "
            f"digit-hits {g['mean_best_digit_hits']:.2f}/20  "
            f"items with >=2 digits {g['frac_items_ge2_digits']:.2f}")


if __name__ == "__main__":
    main()
