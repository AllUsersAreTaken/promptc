"""A nested-schema task with exact labels: Python source -> API card.

Input: one Python file. Output: a 3-level JSON object describing it.

    {"module": {"name": "<file stem>", "kind": "module"},
     "imports": {"stdlib": [...], "third_party": [...], "local": [...]},
     "functions": [{"name": ..., "params": [...], "is_async": bool,
                    "returns": "<annotation>" | null}]}

Gold is computed by `ast`, so there is no annotation budget and the labels are
exact. This is the task used to test the generic `schema` + `examples` path of
`promptc.py` at 200 training pairs, and it is unrelated to SQuAD.

Usage:
    .venv/Scripts/python.exe harness/promptc_codetask.py --out data/promptc \
        --n-train 200 --n-test 200 --max-chars 4000 --max-funcs 6
"""

from __future__ import annotations

import argparse
import ast
import json
import os
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
SRC_DIRS = ["harness", "scripts", "third_party", "tools", "parallel",
            "vendor", "app", "application", "models"]

SCHEMA = {
    "module": {"name": "file stem, no extension", "kind": "module"},
    "imports": {"stdlib": ["module names"], "third_party": ["module names"],
                "local": ["module names"]},
    "functions": [{"name": "function name", "params": ["parameter names"],
                   "is_async": "true or false",
                   "returns": "return annotation as written, or null"}],
}
RULES = ("Copy names exactly as they appear. Use the root module of each import "
         "(the part before the first dot). A file next to the source counts as "
         "local. List at most 6 functions, in source order. Use [] when empty and "
         "null when there is no return annotation.")
MINIMAL = "Return only the JSON object the schema describes."


def classify(mod: str, folder: str) -> str:
    root = mod.split(".")[0]
    if root in sys.stdlib_module_names or root in {"__future__"}:
        return "stdlib"
    if (Path(folder) / f"{root}.py").exists() or mod.startswith("."):
        return "local"
    return "third_party"


def parse_prefix(text: str, max_chars: int):
    """Largest parseable prefix of `text` no longer than max_chars.

    The gold is computed from exactly the program the model is shown, so a cut
    never desynchronises the labels.
    """
    lines = text.splitlines(True)
    cut = len(lines)
    while cut > 0:
        prog = "".join(lines[:cut])
        if len(prog) <= max_chars:
            try:
                return prog, ast.parse(prog)
            except SyntaxError:
                pass
        cut -= 1
    return None, None


def card(path: Path, source: str, tree, max_funcs: int) -> dict | None:
    imp = {"stdlib": set(), "third_party": set(), "local": set()}
    for node in tree.body:
        if isinstance(node, ast.Import):
            for a in node.names:
                imp[classify(a.name, str(path.parent))].add(a.name.split(".")[0])
        elif isinstance(node, ast.ImportFrom):
            if node.module and node.level == 0:
                imp[classify(node.module, str(path.parent))].add(
                    node.module.split(".")[0])
    funcs = []
    for node in tree.body:
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
            a = node.args
            params = [x.arg for x in (a.posonlyargs + a.args + a.kwonlyargs)]
            funcs.append({"name": node.name, "params": params,
                          "is_async": isinstance(node, ast.AsyncFunctionDef),
                          "returns": ast.unparse(node.returns) if node.returns else None})
            if len(funcs) >= max_funcs:
                break
    return {"module": {"name": path.stem, "kind": "module"},
            "imports": {k: sorted(v) for k, v in imp.items()},
            "functions": funcs}


def collect(max_chars: int) -> list[Path]:
    out = []
    for d in SRC_DIRS:
        base = ROOT / d
        if not base.exists():
            continue
        for p in sorted(base.rglob("*.py")):
            if "__pycache__" in p.parts:
                continue
            try:
                n = len(p.read_text(encoding="utf-8", errors="ignore"))
            except OSError:
                continue
            if n >= 120:
                out.append(p)
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="data/promptc")
    ap.add_argument("--n-train", type=int, default=200)
    ap.add_argument("--n-test", type=int, default=200)
    ap.add_argument("--max-chars", type=int, default=4000)
    ap.add_argument("--max-funcs", type=int, default=6)
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)

    paths = collect(args.max_chars)
    rows, seen = [], set()
    for p in paths:
        text = p.read_text(encoding="utf-8", errors="ignore")
        prog, tree = parse_prefix(text, args.max_chars)
        if tree is None:
            continue
        g = card(p, prog, tree, args.max_funcs)
        if g is None:
            continue
        key = "".join(prog.split())
        if key in seen:                    # near-identical copies
            continue
        seen.add(key)
        rel = str(p.relative_to(ROOT)).replace("\\", "/")
        # the developer passes a path with the source; without it the file stem
        # in the schema would be unlearnable by construction
        rows.append({"text": f"# path: {rel}\n" + prog, "answer": g, "path": rel})
    # deterministic split: every 4th record is held out
    train = [r for i, r in enumerate(rows) if i % 4 != 3][:args.n_train]
    test = [r for i, r in enumerate(rows) if i % 4 == 3][:args.n_test]
    if len(train) < args.n_train or len(test) < args.n_test:
        print(f"warning: only {len(train)} train / {len(test)} test available")

    for name, part in (("code_train", train), ("code_test", test)):
        with open(os.path.join(args.out, f"{name}.jsonl"), "w", encoding="utf-8") as f:
            for r in part:
                f.write(json.dumps({"text": r["text"], "answer": r["answer"],
                                    "path": r["path"]}, ensure_ascii=False) + "\n")
    short = sorted(train, key=lambda r: len(r["text"]))[:2]
    examples = [{"input": r["text"], "output": r["answer"]} for r in short]
    task = {"name": "code-api-card", "system": "", "schema": SCHEMA,
            "examples": examples, "minimal": MINIMAL,
            "rules": RULES, "append_schema": True}
    json.dump(task, open(os.path.join(args.out, "task_code.json"), "w"), indent=2)
    print(f"wrote {args.out}: {len(train)} train / {len(test)} test")
    print("example gold:", json.dumps(test[0]["answer"])[:300])
    print("mean answer chars:", sum(len(json.dumps(r["answer"])) for r in test)
          // max(1, len(test)))


if __name__ == "__main__":
    main()
