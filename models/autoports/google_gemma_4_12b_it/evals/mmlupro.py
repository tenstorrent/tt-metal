#!/usr/bin/env python3
"""MMLU-Pro (TIGER-Lab/MMLU-Pro test split, up to 10 options A-J), card sampling, thinking on.

  python mmlupro.py --endpoint http://127.0.0.1:8000/v1 --out DIR [--n 420 | --n 0 (all 12032)] [--shots 0|5]

Data: TIGER-Lab/MMLU-Pro @ b189ec76, converted by prep_data.py to $EVALS_WORK/data/mmlu_pro_b189ec76/{test,validation}.jsonl.
Subset: --n items stratified by the 14 categories (n/14 each, remainder to the first categories alphabetically),
drawn with a fixed seed per category, so a given --n --seed always gives the same questions; --n 0 runs all 12032.
Prompt: the official evaluate_from_api.py format (instruction, 'Question: ... Options: A. ...', 'Answer: Let's think
step by step.'), zero-shot by default, --shots 5 adds the official 5 CoT examples of the category from the
validation split. Answer: last 'answer is (X)' in the visible answer, then 'Answer: X', \\boxed{X}, a bare letter
on the last line; no answer = wrong. Score: mean over items (micro-average) with a Wilson interval, per category,
and the subset's per-category accuracies weighted by the full test set's category sizes.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import random
import re
import sys
import time
from collections import Counter, defaultdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import common  # noqa: E402
import gpqa  # noqa: E402
import qa_runner  # noqa: E402

DATA_DIR = common.WORK / "data" / "mmlu_pro_b189ec76"
LETTERS = "ABCDEFGHIJ"
# TIGER-AI-Lab/MMLU-Pro evaluate_from_api.py (main): single user message = instruction + CoT examples + question.
INSTRUCTION = (
    "The following are multiple choice questions (with answers) about {}. Think step by step and then output the "
    'answer in the format of "The answer is (X)" at the end.\n\n'
)


def load(split: str, data_dir: Path = DATA_DIR) -> list[dict]:
    return [json.loads(l) for l in (data_dir / f"{split}.jsonl").read_text(encoding="utf-8").split("\n") if l.strip()]


def format_example(question: str, options: list[str], cot_content: str = "") -> str:
    """Verbatim port of the official format_example."""
    if cot_content == "":
        cot_content = "Let's think step by step."
    if cot_content.startswith("A: "):
        cot_content = cot_content[3:]
    example = "Question: {}\nOptions: ".format(question)
    for i, opt in enumerate(options):
        example += "{}. {}\n".format(LETTERS[i], opt)
    example += "Answer: " + cot_content + "\n\n"
    return example


def make_prompt(row: dict, shots: list[dict]) -> str:
    p = INSTRUCTION.format(row["category"])
    for s in shots:
        p += format_example(s["question"], s["options"], s["cot_content"])
    return p + format_example(row["question"], row["options"])


def _rng(seed: int, key: str) -> random.Random:
    return random.Random(int.from_bytes(hashlib.sha256(f"{seed}:{key}".encode()).digest()[:8], "big"))


def select(rows: list[dict], n: int, seed: int) -> list[dict]:
    """n items stratified by category (equal allocation); n == 0 or n >= len(rows): all rows."""
    if n <= 0 or n >= len(rows):
        return sorted(rows, key=lambda r: r["question_id"])
    by = defaultdict(list)
    for r in rows:
        by[r["category"]].append(r)
    cats = sorted(by)
    per, rem = divmod(n, len(cats))
    out = []
    for i, c in enumerate(cats):
        pool = sorted(by[c], key=lambda r: r["question_id"])
        out += _rng(seed, c).sample(pool, min(len(pool), per + (i < rem)))
    return out


# --------------------------------------------------------------------------------------------- extraction
_PATS = [
    re.compile(r"(?i:answer\s+is)\s*[:：]?\s*\(?\s*(?:\\boxed\{|\\text\{|\\textbf\{)?\s*\(?([A-J])\)?(?![A-Za-z])"),
    re.compile(r"(?i:answer)\s*[:：]\s*\(?\s*(?:\\boxed\{|\\text\{|\\textbf\{)?\s*\(?([A-J])\)?(?![A-Za-z])"),
    re.compile(r"\\boxed\{\s*(?:\\text\{|\\textbf\{)?\s*\(?([A-J])\)?"),
]


def extract_answer(content: str, n_options: int = 10) -> str | None:
    """Letter of the final answer in the visible text; None when absent, out of range, or thinking never closed."""
    text, unterminated = gpqa.strip_thinking(content or "")
    if unterminated or not text.strip():
        return None
    text = text.replace("**", "").replace("$", "")
    valid = LETTERS[:n_options]
    for pat in _PATS:
        ms = [m for m in pat.findall(text) if m in valid]
        if ms:
            return ms[-1]
    tail = text.strip().splitlines()[-1].strip().strip("*_ .():\\")
    return tail if len(tail) == 1 and tail in valid else None


def grade(pred, gold) -> bool:
    return pred is not None and pred == gold


# --------------------------------------------------------------------------------------------- summary
def summarize(recs: list[dict], full_counts: dict) -> dict:
    n, k = len(recs), sum(int(r["correct"]) for r in recs)
    lo, hi = common.wilson(k, n)
    by_cat = qa_runner.group_wilson(recs, "category")
    # post-stratified estimate of the full-set micro-average: per-category accuracy x full-set category share
    tot = sum(full_counts[c] for c in by_cat)
    w = {c: full_counts[c] / tot for c in by_cat} if tot else {}
    est = sum(w[c] * v["acc"] for c, v in by_cat.items()) if w else None
    se = math.sqrt(sum(w[c] ** 2 * v["acc"] * (1 - v["acc"]) / v["n"] for c, v in by_cat.items())) if w else None
    return {
        "score": k / n if n else None,
        "ci95": [lo, hi],
        "ci_method": "Wilson, mean over items (micro-average)",
        "text": common.fmt_ci(k, n),
        "n": n,
        "k": k,
        "by_category": by_cat,
        "macro_over_categories": sum(v["acc"] for v in by_cat.values()) / len(by_cat) if by_cat else None,
        "weighted_to_full_test_set": {
            "score": est,
            "ci95": [est - 1.96 * se, est + 1.96 * se] if est is not None else None,
            "note": "per-category accuracy weighted by the 12032-row test set's category sizes (normal CI)",
        },
    }


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    qa_runner.add_common_args(ap)
    ap.add_argument("--n", type=int, default=420, help="items, stratified by category (0 = all 12032)")
    ap.add_argument("--seed", type=int, default=20261219)
    ap.add_argument("--shots", type=int, default=0, choices=[0, 5], help="official CoT examples per prompt")
    ap.add_argument("--data-dir", default=str(DATA_DIR))
    args = ap.parse_args(argv)
    test = load("test", Path(args.data_dir))
    full_counts = Counter(r["category"] for r in test)
    shots = defaultdict(list)
    if args.shots:
        for r in load("validation", Path(args.data_dir)):
            shots[r["category"]].append(r)
    rows = select(test, args.n, args.seed)
    if args.limit:
        rows = rows[: args.limit]
    items = [
        {
            "id": f"q{r['question_id']}",
            "prompt": make_prompt(r, shots[r["category"]][: args.shots]),
            "gold": r["answer"],
            "category": r["category"],
            "src": r["src"],
            "n_options": len(r["options"]),
        }
        for r in rows
    ]
    t0 = time.time()
    recs = qa_runner.run(
        args,
        items,
        lambda c, it: extract_answer(c, it["n_options"]),  # a letter past the item's last option is no answer
        grade,
        meta_keys=("category", "src", "n_options"),
    )
    res = {"eval": "mmlupro" if args.n else "mmlupro-full", "card": {"score": 0.772, "name": "MMLU Pro"}}
    res.update(summarize(recs, full_counts))
    res.update(qa_runner.base_summary(recs, args, time.time() - t0))
    res["dataset"] = {"repo": "TIGER-Lab/MMLU-Pro", "revision": "b189ec765aa7ed75c8acfea42df31fdae71f97be"}
    res["subset"] = {"n": args.n, "seed": args.seed, "ids": [it["id"] for it in items]}
    qa_runner.write_result(args, res)
    for name, v in res["by_category"].items():
        print(f"  {name:18s} {v['text']}")
    return 1 if args._errors else 0


if __name__ == "__main__":
    sys.exit(main())
