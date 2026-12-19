#!/usr/bin/env python3
"""AIME 2026 (I + II, 30 problems, integer answers 0-999) x K samples, card sampling, thinking on.

  python aime.py --endpoint http://127.0.0.1:8000/v1 --out DIR [--k 4] [--concurrency 16]

Data: MathArena/aime_2026 @ d61f4868 converted by prep_data.py to $EVALS_WORK/data/aime_2026_d61f4868/aime_2026.jsonl.
Prompt: MathArena's AIME instruction followed by the problem (configs/competitions/aime/aime_2026.yaml). Score: mean
over all problem x sample replies (MathArena reports the mean over 4 runs), 95% interval clustered by problem
(cluster-robust standard error of the mean, normal quantile), plus pass@K, maj@K and the per-run spread.
No answer, a non-integer answer or a capped reply counts as wrong.
"""

from __future__ import annotations

import argparse
import json
import math
import re
import sys
import time
from collections import Counter, defaultdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import common  # noqa: E402
import gpqa  # noqa: E402
import qa_runner  # noqa: E402

DATA = common.WORK / "data" / "aime_2026_d61f4868" / "aime_2026.jsonl"
# MathArena aime_2026.yaml: instruction "Put your final answer within \\boxed{{}}.\nThe answer is an integer between
# 0 and 999 inclusive." (python-format escaped), problem appended after a blank line (runner.py).
PROMPT = "Put your final answer within \\boxed{{}}.\nThe answer is an integer between 0 and 999 inclusive.\n\n{problem}"


def load_items(path: Path = DATA) -> list[dict]:
    rows = [json.loads(l) for l in path.read_text(encoding="utf-8").split("\n") if l.strip()]
    items = []
    for r in sorted(rows, key=lambda r: r["problem_idx"]):
        i = r["problem_idx"]
        items.append(
            {
                "id": f"aime26_p{i:02d}",
                "prompt": PROMPT.format(problem=r["problem"]),
                "gold": int(r["answer"]),
                "contest": "AIME I" if i <= 15 else "AIME II",
            }
        )
    return items


# --------------------------------------------------------------------------------------------- extraction
_BOX = re.compile(r"\\(?:boxed|fbox)\s*\{")
_NUM = re.compile(r"-?\d+(?:,\d{3})*(?:\.\d+)?")
_ANSWER = re.compile(
    r"(?i)(?:final\s+answer|answer)\s*(?:is|=|:|：)?\s*(?:\*\*|\$|\\\(|\\\[|\\text\{|\\mathbf\{|\s|:)*"
    r"(-?\d+(?:,\d{3})*(?:\.\d+)?)"
)


def boxed_contents(text: str) -> list[str]:
    """Contents of every \\boxed{...} / \\fbox{...}, with nested braces balanced (unclosed boxes are skipped)."""
    out = []
    for m in _BOX.finditer(text):
        depth, i = 1, m.end()
        while i < len(text) and depth:
            depth += {"{": 1, "}": -1}.get(text[i], 0)
            i += 1
        if depth == 0:
            out.append(text[m.end() : i - 1])
    return out


def _clean(s: str) -> str:
    s = re.sub(r"\\(?:text|textbf|mathbf|mathrm|mbox)\s*\{([^{}]*)\}", r"\1", s)
    s = s.replace("{,}", "").replace("\\,", "").replace("\\!", "").replace("\\ ", "").replace("$", "")
    s = re.sub(r"\^\s*\{?\\circ\}?|\\%|%|\\degree", "", s)
    return s.strip().strip(".").strip()


def to_int(s: str) -> int | None:
    """Integer value of a number string ('042' -> 42, '1,000' -> 1000, '12.0' -> 12); None if not an integer."""
    s = s.replace(",", "")
    try:
        v = float(s)
    except ValueError:
        return None
    return int(v) if v == int(v) and abs(v) < 1e12 else None


def parse_box(content: str) -> int | None:
    c = _clean(content)
    if "=" in c:  # "x = 25" -> right-hand side
        c = c.rsplit("=", 1)[1].strip()
    if re.fullmatch(r"-?\d+(?:,\d{3})*(?:\.\d+)?", c):
        return to_int(c)
    nums = _NUM.findall(c)
    # only a single number inside other markup counts ("\\textbf{277}" was cleaned; "277 \\text{ ways}" -> 277)
    if len(nums) == 1 and not re.search(r"\\frac|\\sqrt|/|\^|\\pi", c):
        return to_int(nums[0])
    return None


def extract_answer(content: str) -> int | None:
    """Final integer: last \\boxed{} in the visible answer; else last 'answer is N' / 'Answer: N'; else the last
    integer on the last non-empty line. Thinking that never closed gives None."""
    text, unterminated = gpqa.strip_thinking(content or "")
    if unterminated or not text.strip():
        return None
    boxes = boxed_contents(text)
    if boxes:
        return parse_box(boxes[-1])
    ms = _ANSWER.findall(text.replace("**", ""))
    if ms:
        return to_int(ms[-1])
    last = text.strip().splitlines()[-1]
    nums = _NUM.findall(_clean(last.replace("**", "")))
    return to_int(nums[-1]) if nums else None


def grade(pred, gold) -> bool:
    return pred is not None and pred == gold


# --------------------------------------------------------------------------------------------- summary
def clustered_ci(recs: list[dict], z: float = 1.96) -> dict:
    """Mean over all samples and a cluster-robust (by problem) 95% interval."""
    by = defaultdict(list)
    for r in recs:
        by[r["task_id"]].append(int(r["correct"]))
    n_c, N = len(by), sum(len(v) for v in by.values())
    if N == 0:
        return {"mean": None, "ci95": [None, None], "se": None, "n_problems": 0, "n_samples": 0}
    p = sum(sum(v) for v in by.values()) / N
    if n_c > 1:
        se = math.sqrt(n_c / (n_c - 1) * sum((sum(v) - p * len(v)) ** 2 for v in by.values())) / N
    else:
        se = float("nan")
    return {
        "mean": p,
        "se": se,
        "ci95": [max(0.0, p - z * se), min(1.0, p + z * se)],
        "n_problems": n_c,
        "n_samples": N,
    }


def summarize(recs: list[dict], k: int) -> dict:
    ci = clustered_ci(recs)
    by = defaultdict(list)
    for r in recs:
        by[r["task_id"]].append(r)
    per_problem = {}
    pass_k = maj_k = 0
    for tid, rs in sorted(by.items()):
        preds = [r["pred"] for r in rs if r["pred"] is not None]
        maj = Counter(preds).most_common(1)[0][0] if preds else None  # ties: the answer seen first
        ok = sum(r["correct"] for r in rs)
        pass_k += ok > 0
        maj_k += maj is not None and maj == rs[0]["gold"]
        per_problem[tid] = {"gold": rs[0]["gold"], "correct": ok, "samples": len(rs), "preds": [r["pred"] for r in rs]}
    per_run = {}
    for rep in range(k):
        rr = [r for r in recs if r["repeat"] == rep]
        if rr:
            per_run[rep] = {
                "k": sum(r["correct"] for r in rr),
                "n": len(rr),
                "acc": sum(r["correct"] for r in rr) / len(rr),
            }
    by_contest = {}
    for c in ("AIME I", "AIME II"):
        cc = clustered_ci([r for r in recs if r.get("contest") == c])
        by_contest[c] = cc
    m = ci["mean"]
    text = (
        f"{100 * m:.1f}% [{100 * ci['ci95'][0]:.1f}, {100 * ci['ci95'][1]:.1f}] "
        f"(mean over {ci['n_samples']} replies, {ci['n_problems']} problems, CI clustered by problem)"
        if m is not None
        else "n=0"
    )
    return {
        "score": m,
        "ci95": ci["ci95"],
        "ci_method": "cluster-robust SE by problem, mean +- 1.96 SE",
        "se": ci["se"],
        "text": text,
        "n": ci["n_samples"],
        "n_problems": ci["n_problems"],
        "k_correct": sum(int(r["correct"]) for r in recs),
        "pass_at_k": pass_k / len(by) if by else None,
        "maj_at_k": maj_k / len(by) if by else None,
        "per_run": per_run,
        "by_contest": by_contest,
        "per_problem": per_problem,
    }


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    qa_runner.add_common_args(ap)
    ap.add_argument("--k", type=int, default=4, help="samples per problem (MathArena and the card's 77.5 = 93/120: 4)")
    ap.add_argument("--data", default=str(DATA))
    args = ap.parse_args(argv)
    items = load_items(Path(args.data))
    assert len(items) == 30, len(items)
    if args.limit:
        items = items[: args.limit]
    t0 = time.time()
    recs = qa_runner.run(args, items, lambda c, it: extract_answer(c), grade, meta_keys=("contest",), repeats=args.k)
    res = {"eval": "aime30", "card": {"score": 0.775, "name": "AIME 2026 no tools"}}
    res.update(summarize(recs, args.k))
    res.update(qa_runner.base_summary(recs, args, time.time() - t0))
    res["dataset"] = {"repo": "MathArena/aime_2026", "revision": "d61f486805306e6e6b5913504c07763a99e1b112"}
    qa_runner.write_result(args, res)
    print(
        f"  pass@{args.k} {res['pass_at_k']}  maj@{args.k} {res['maj_at_k']}  per run "
        + " ".join(f"{v['acc']:.3f}" for v in res["per_run"].values())
    )
    return 1 if args._errors else 0


if __name__ == "__main__":
    sys.exit(main())
