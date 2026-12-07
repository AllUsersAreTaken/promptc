"""Build a policy-grounded support-triage task from real ticket text.

Tickets are real: `BAAI`-style Bitext customer-support dataset (26,872 rows, each
with a category, an intent and a customer instruction). Policy text is authored
here, one sentence per intent, so the gold answer is exact and checkable rather
than model-generated.

Per record the model sees a window of 8 policy sentences retrieved by BM25 for
the ticket (numbered 1..8) and must return

    {"category": "billing|refund|account|other",
     "answer": "<policy sentence, word for word>",
     "sentence_idx": <int>}

with `answer = NOT_STATED, sentence_idx = -1` when the window does not answer the
ticket. Negatives are built by retrieving the window from a *different* category,
which is what a wrong chunk from a real retriever looks like.

    python harness/promptc_policytask.py --out data/promptc --n 250 --neg 0.35
"""

from __future__ import annotations

import argparse
import json
import os
import random
import statistics
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

# intent -> (category, policy sentence)
POLICY = {
    "create_account": ("account", "New accounts are created with an email address and a password of at least 12 characters."),
    "delete_account": ("account", "Account deletion is permanent and removes all order history after a 30-day grace period."),
    "edit_account": ("account", "Account details can be edited at any time from the Profile page without contacting support."),
    "recover_password": ("account", "A password reset link is sent to the registered email address and expires after 60 minutes."),
    "registration_problems": ("account", "If registration fails, confirm the email is not already in use and that the verification mail is not in spam."),
    "switch_account": ("account", "To switch accounts, sign out from the Profile menu and sign in with the other address."),
    "check_cancellation_fee": ("refund", "Cancelling an order before dispatch is free; after dispatch a 15% restocking fee applies."),
    "contact_customer_service": ("other", "Customer service replies to written requests within one business day."),
    "contact_human_agent": ("other", "A human agent can be requested from the chat window during business hours, 8am to 8pm."),
    "delivery_options": ("other", "Standard and express delivery are both available; express arrives the next business day."),
    "delivery_period": ("other", "Standard delivery takes three to five business days after dispatch."),
    "complaint": ("other", "Complaints are logged with a case number and answered within two business days."),
    "review": ("other", "Product reviews can be edited or removed for 14 days after publication."),
    "check_invoice": ("billing", "Invoices are available in the Billing section for the current and previous 24 months."),
    "get_invoice": ("billing", "A copy of any invoice can be downloaded as a PDF from the Billing section."),
    "cancel_order": ("refund", "Orders can be cancelled from the order page until the status changes to shipped."),
    "change_order": ("refund", "Order contents can be changed within one hour of placing the order."),
    "place_order": ("other", "Orders placed before 2pm ship the same day."),
    "track_order": ("other", "Order tracking updates appear within 24 hours of dispatch."),
    "check_payment_methods": ("billing", "We accept Visa, Mastercard, PayPal and bank transfer."),
    "payment_issue": ("billing", "A failed payment is retried automatically three times over five days before the order is cancelled."),
    "check_refund_policy": ("refund", "Refunds are available within 30 days of delivery for unused items in original packaging."),
    "get_refund": ("refund", "Refunds are issued to the original payment method within five business days of approval."),
    "track_refund": ("refund", "Refund status is shown on the order page and updates within 24 hours of each step."),
    "change_shipping_address": ("other", "The shipping address can be changed while the order status is processing."),
    "set_up_shipping_address": ("other", "A default shipping address is set the first time an order is placed."),
    "newsletter_subscription": ("billing", "Newsletter subscriptions can be cancelled from the email footer at any time."),
}

CATEGORIES = ["billing", "refund", "account", "other"]

SYSTEM = (
    "You are a support policy assistant. Read the numbered policy sentences and "
    "the customer ticket. Reply with ONE JSON object and nothing else, with keys:\n"
    "  category: one of billing, refund, account, other\n"
    "  answer: the policy sentence that answers the ticket, copied word for word\n"
    "  sentence_idx: the number of that sentence in the list\n"
    "If no sentence answers the ticket, set answer to NOT_STATED and sentence_idx "
    "to -1. Never explain and never add keys.\n\n"
    "Example 1\n"
    "TEXT:\n[1] Refunds are issued to the original payment method within five business days of approval.\n"
    "[2] A password reset link is sent to the registered email address and expires after 60 minutes.\n\n"
    "QUESTION: how long does a refund take to reach me\n"
    'Output: {"category": "refund", "answer": "Refunds are issued to the original payment method within five business days of approval.", "sentence_idx": 1}\n\n'
    "Example 2\n"
    "TEXT:\n[1] We accept Visa, Mastercard, PayPal and bank transfer.\n"
    "[2] Orders placed before 2pm ship the same day.\n\n"
    "QUESTION: what is your return address in Portugal\n"
    'Output: {"category": "other", "answer": "NOT_STATED", "sentence_idx": -1}'
)


def load_bitext():
    from datasets import load_dataset
    return load_dataset("bitext/Bitext-customer-support-llm-chatbot-training-dataset",
                        split="train")


def top_k(query: str, sentences: list[str], k: int) -> list[int]:
    if args_retriever[0] == "bm25":
        from rank_bm25 import BM25Okapi
        from promptc_retrieve import words
        sc = BM25Okapi([words(s) for s in sentences]).get_scores(words(query))
    else:
        import promptc_retrieve as pr
        sc = pr.dense_scores(sentences, query)
    return sorted(range(len(sentences)), key=lambda i: -sc[i])[:k]


args_retriever = ["dense"]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="data/promptc")
    ap.add_argument("--n", type=int, default=250)
    ap.add_argument("--k", type=int, default=8)
    ap.add_argument("--neg", type=float, default=0.35)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--retriever", default="dense", choices=["dense", "bm25"])
    args = ap.parse_args()
    args_retriever[0] = args.retriever

    d = load_bitext()
    by_intent: dict[str, list[str]] = {}
    for r in d:
        if r["intent"] in POLICY:
            by_intent.setdefault(r["intent"], []).append(r["instruction"].strip())

    rng = random.Random(args.seed)
    intents = sorted(by_intent)
    per = max(1, args.n // len(intents) + 1)
    picked = []
    for it in intents:
        rows = by_intent[it][:]
        rng.shuffle(rows)
        picked += [(it, q) for q in rows[:per]]
    rng.shuffle(picked)
    picked = picked[:args.n]

    sents = [POLICY[i][1] for i in intents]
    by_cat = {c: [POLICY[i][1] for i in intents if POLICY[i][0] == c] for c in CATEGORIES}

    recs, dropped = [], 0
    for it, q in picked:
        cat, gold = POLICY[it]
        idx = top_k(q, sents, args.k)
        if sents.index(gold) not in idx:
            dropped += 1
            continue
        units = [sents[i] for i in idx]
        absent = rng.random() < args.neg
        if absent:
            other = rng.choice([c for c in CATEGORIES if c != cat])
            pool = by_cat[other]
            units = [pool[i] for i in top_k(q, pool, min(args.k, len(pool)))]
            ans, sidx = "NOT_STATED", -1
        else:
            ans, sidx = gold, units.index(gold) + 1
        recs.append({"units": units, "query": q,
                     "answer": {"category": cat, "answer": ans, "sentence_idx": sidx},
                     "absent": absent, "intent": it})

    os.makedirs(args.out, exist_ok=True)
    path = os.path.join(args.out, "policy_pairs.jsonl")
    with open(path, "w", encoding="utf-8") as f:
        for r in recs:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    unp = os.path.join(args.out, "policy_unlabeled.jsonl")
    with open(unp, "w", encoding="utf-8") as f:
        for r in recs:
            f.write(json.dumps({"units": r["units"], "query": r["query"],
                                "category": r["answer"]["category"]},
                               ensure_ascii=False) + "\n")

    task = {"name": "policy_qa_v1", "minimal": "Answer from policy as JSON.",
            "system": SYSTEM, "append_schema": False,
            "schema": {"category": CATEGORIES, "answer": "string",
                       "sentence_idx": "integer"},
            "abstention_field": "answer", "abstention_value": "NOT_STATED",
            "examples": []}
    json.dump(task, open(os.path.join(args.out, "task_policy.json"), "w"), indent=2)

    neg = sum(r["absent"] for r in recs) / len(recs)
    print(json.dumps({"pairs": len(recs), "negatives": round(neg, 3),
                      "retriever": args.retriever,
                      "dropped_retrieval_miss": dropped, "k": args.k,
                      "mean_units": round(statistics.mean(len(r["units"]) for r in recs), 2),
                      "pairs_path": path, "unlabeled_path": unp,
                      "task": os.path.join(args.out, "task_policy.json")}, indent=2))


if __name__ == "__main__":
    main()
