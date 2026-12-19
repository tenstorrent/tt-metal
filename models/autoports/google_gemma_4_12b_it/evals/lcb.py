#!/usr/bin/env python3
"""LiveCodeBench v6 code generation, card sampling, thinking on; generation, then grading in a Docker sandbox.

  python lcb.py --endpoint http://127.0.0.1:8000/v1 --out DIR [--n 100 | --n 0] [--k 1] [--concurrency 16]
  python lcb.py --grade-only --out DIR [--workers 4]          # (re)grade DIR/replies.jsonl, no server needed

Data: livecodebench/code_generation_lite @ 0fe84c39 (release_v6 = test.jsonl..test6.jsonl, 1055 problems), indexed
and decoded by prep_data.py --only lcb into $EVALS_WORK/data/lcb_code_generation_lite_0fe84c39/ (index.jsonl,
tests/<question_id>.json). Window: contest_date in [2025-02-01, 2025-05-01] (the "LiveCodeBench v6 (25.02-25.05)"
window of comparable model cards; the Gemma 4 card and report give no window), 131 problems; the official date
filter (start <= contest_date <= end, end at 00:00).
Subset: --n problems stratified by difficulty in proportion to the window (largest remainder), seeded per
difficulty; --n 0 runs the whole window. --ids picks problems by question_id.
Prompt: the official lcb_runner OpenAIChat format (LiveCodeBench @ 28fef95e, prompts/code_generation.py): system
SYSTEM_MESSAGE_GENERIC, user '### Question: ... ### Format: ... ```python <starter code or # YOUR CODE HERE>```
### Answer: (use the provided format with backticks)'. No stop string (the official '###' stop would cut thinking).
Code: the official extract_code on the visible answer: the text between the last two lines that contain ```; no
such pair (or an unclosed thought channel) = no code = fail.
Grading (lcb_grade.py, lcb_sandbox.py): official testing_util semantics (all public + private tests, 6 s per test,
global timeout (6+1) x tests + 5 s, stdin/stdout compared line by line after strip, then as Decimals; functional
calls Solution().fn(*json args) == json output, tuples as lists), each sample in its own network-less, read-only,
memory/CPU/pids-limited, non-root container. Score: pass@1 = mean over all problem x sample replies, 95% interval
clustered by problem, per difficulty, plus the subset's difficulty accuracies weighted to the full window.
"""

from __future__ import annotations

import argparse
import base64
import hashlib
import io
import json
import math
import pickle
import pickletools
import random
import sys
import time
import zlib
from collections import Counter, defaultdict
from datetime import datetime
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import common  # noqa: E402

REPO = "livecodebench/code_generation_lite"
REVISION = "0fe84c3912ea0c4d4a78037083943e8f0c4dd505"
DATA_DIR = common.WORK / "data" / "lcb_code_generation_lite_0fe84c39"
RELEASE_V6_FILES = ["test.jsonl", "test2.jsonl", "test3.jsonl", "test4.jsonl", "test5.jsonl", "test6.jsonl"]
WINDOW = ("2025-02-01", "2025-05-01")
DIFFS = ("easy", "medium", "hard")
LCB_RUNNER_COMMIT = "28fef95ea8c9f7a547c8329f2cd3d32b92c1fa24"

# lcb_runner/prompts/code_generation.py (PromptConstants, get_generic_question_template_answer), verbatim
SYSTEM_MESSAGE_GENERIC = (
    "You are an expert Python programmer. You will be given a question (problem specification) and will generate a "
    "correct Python program that matches the specification and passes all tests."
)
FORMATTING_MESSAGE_WITH_STARTER_CODE = (
    "You will use the following starter code to write the solution to the problem and enclose your code within "
    "delimiters."
)
FORMATTING_WITHOUT_STARTER_CODE = (
    "Read the inputs from stdin solve the problem and write the answer to stdout (do not directly test on the sample "
    "inputs). Enclose your code within delimiters as follows. Ensure that when the python program runs, it reads the "
    "inputs, runs the algorithm and writes output to STDOUT."
)


def question_prompt(question_content: str, starter_code: str) -> str:
    prompt = f"### Question:\n{question_content}\n\n"
    if starter_code:
        prompt += f"### Format: {FORMATTING_MESSAGE_WITH_STARTER_CODE}\n"
        prompt += f"```python\n{starter_code}\n```\n\n"
    else:
        prompt += f"### Format: {FORMATTING_WITHOUT_STARTER_CODE}\n"
        prompt += "```python\n# YOUR CODE HERE\n```\n\n"
    prompt += "### Answer: (use the provided format with backticks)\n\n"
    return prompt


def messages_for(p: dict) -> list[dict]:
    """LMStyle.OpenAIChat: system message + user question template."""
    return [
        {"role": "system", "content": SYSTEM_MESSAGE_GENERIC},
        {"role": "user", "content": question_prompt(p["question_content"], p["starter_code"])},
    ]


# --------------------------------------------------------------------------------------------- data (data only)
_PICKLE_OPS = {  # a str and memo bookkeeping, nothing else (no GLOBAL / STACK_GLOBAL / REDUCE / BUILD / INST / OBJ)
    "PROTO",
    "FRAME",
    "UNICODE",
    "BINUNICODE",
    "SHORT_BINUNICODE",
    "BINUNICODE8",
    "MEMOIZE",
    "PUT",
    "BINPUT",
    "LONG_BINPUT",
    "STOP",
}


class _NoGlobals(pickle.Unpickler):
    def find_class(self, module, name):  # a pickled str needs no globals: refuse any
        raise pickle.UnpicklingError(f"global {module}.{name} refused")


def safe_unpickle_str(raw: bytes) -> str:
    """Unpickle a pickle that holds exactly one str. Every opcode is checked against a string-only allowlist first,
    and the unpickler refuses globals, so nothing in the data can run code."""
    ops = {op.name for op, _, _ in pickletools.genops(raw)}
    bad = ops - _PICKLE_OPS
    if bad:
        raise ValueError(f"pickle opcodes outside the str-only allowlist: {sorted(bad)}")
    v = _NoGlobals(io.BytesIO(raw)).load()
    if not isinstance(v, str):
        raise ValueError(f"pickle holds {type(v).__name__}, not str")
    return v


def decode_private(s: str) -> list[dict]:
    """private_test_cases: plain JSON, else base64(zlib(pickle(json str))) (benchmarks/code_generation.py)."""
    try:
        return json.loads(s)
    except json.JSONDecodeError:
        return json.loads(safe_unpickle_str(zlib.decompress(base64.b64decode(s.encode("utf-8")))))


def decode_tests(row: dict) -> dict:
    """{fn_name, testtype, inputs, outputs, n_public}: public then private, as get_evaluation_sample orders them."""
    pub = json.loads(row["public_test_cases"])
    priv = decode_private(row["private_test_cases"])
    meta = json.loads(row["metadata"])
    tests = pub + priv
    types = {t["testtype"] for t in tests}
    assert len(types) == 1 and types <= {"stdin", "functional"}, (row["question_id"], types)
    for t in tests:
        assert isinstance(t["input"], str) and isinstance(t["output"], str), row["question_id"]
    fn = meta.get("func_name")
    assert (fn is not None) == (types == {"functional"}), (row["question_id"], fn, types)
    return {
        "question_id": row["question_id"],
        "fn_name": fn,
        "testtype": types.pop(),
        "n_public": len(pub),
        "inputs": [t["input"] for t in tests],
        "outputs": [t["output"] for t in tests],
    }


def contest_dt(s: str) -> datetime:
    return datetime.fromisoformat(s)


def in_window(p: dict, start: str | None, end: str | None) -> bool:
    d = contest_dt(p["contest_date"])
    if start and d < datetime.strptime(start, "%Y-%m-%d"):
        return False
    if end and d > datetime.strptime(end, "%Y-%m-%d"):
        return False
    return True


def load_index(data_dir: Path = DATA_DIR) -> list[dict]:
    return [json.loads(l) for l in (data_dir / "index.jsonl").read_text(encoding="utf-8").split("\n") if l.strip()]


def load_tests(qid: str, data_dir: Path = DATA_DIR) -> dict:
    return json.loads((data_dir / "tests" / f"{qid}.json").read_text(encoding="utf-8"))


def window_problems(start=WINDOW[0], end=WINDOW[1], data_dir: Path = DATA_DIR) -> list[dict]:
    rows = [p for p in load_index(data_dir) if in_window(p, start, end)]
    return sorted(rows, key=lambda p: (p["contest_date"], p["question_id"]))


def _rng(seed: int, key: str) -> random.Random:
    return random.Random(int.from_bytes(hashlib.sha256(f"{seed}:{key}".encode()).digest()[:8], "big"))


def allocation(counts: dict, n: int) -> dict:
    """Proportional allocation of n over the strata (largest remainder, ties by stratum order)."""
    tot = sum(counts.values())
    exact = {d: n * c / tot for d, c in counts.items()}
    alloc = {d: int(math.floor(v)) for d, v in exact.items()}
    rest = n - sum(alloc.values())
    for d in sorted(counts, key=lambda d: (-(exact[d] - alloc[d]), DIFFS.index(d) if d in DIFFS else 9))[:rest]:
        alloc[d] += 1
    return {d: min(a, counts[d]) for d, a in alloc.items()}


def select(problems: list[dict], n: int, seed: int) -> list[dict]:
    """n problems stratified by difficulty in proportion to the window; n == 0 or n >= len: all."""
    if n <= 0 or n >= len(problems):
        return list(problems)
    by = defaultdict(list)
    for p in problems:
        by[p["difficulty"]].append(p)
    alloc = allocation({d: len(v) for d, v in by.items()}, n)
    out = []
    for d in sorted(by, key=lambda d: DIFFS.index(d)):
        pool = sorted(by[d], key=lambda p: p["question_id"])
        out += _rng(seed, d).sample(pool, alloc[d])
    return sorted(out, key=lambda p: (p["contest_date"], p["question_id"]))


def items_for(problems: list[dict]) -> list[dict]:
    items = []
    for p in problems:
        msgs = messages_for(p)
        items.append(
            {
                "id": f"lcb_{p['question_id']}",
                "question_id": p["question_id"],
                "prompt": msgs[1]["content"],
                "messages": msgs,
                "gold": f"{p['n_tests']} tests",
                "difficulty": p["difficulty"],
                "platform": p["platform"],
                "testtype": p["testtype"],
                "contest_date": p["contest_date"],
            }
        )
    return items


# --------------------------------------------------------------------------------------------- extraction
def extract_code(content: str) -> str | None:
    """lcb_runner/utils/extraction_utils.extract_code (non-CodeLLaMa chat styles) on the visible answer: the lines
    between the last two lines containing ```. None when there is no such pair or the thought channel never closed."""
    import gpqa  # strip_thinking: raw Gemma 4 thought channels if the reasoning parser is off

    text, unterminated = gpqa.strip_thinking(content or "")
    if unterminated:
        return None
    lines = text.split("\n")
    idx = [i for i, line in enumerate(lines) if "```" in line]
    if len(idx) < 2:
        return None
    return "\n".join(lines[idx[-2] + 1 : idx[-1]])


# --------------------------------------------------------------------------------------------- statistics
def clustered_ci(recs: list[dict], key: str = "passed", z: float = 1.96) -> dict:
    """Mean over all samples and a cluster-robust (by problem) 95% interval (same estimator as aime.py)."""
    by = defaultdict(list)
    for r in recs:
        by[r["task_id"]].append(int(bool(r[key])))
    n_c, N = len(by), sum(len(v) for v in by.values())
    if N == 0:
        return {"mean": None, "ci95": [None, None], "se": None, "n_problems": 0, "n_samples": 0}
    p = sum(sum(v) for v in by.values()) / N
    se = math.sqrt(n_c / (n_c - 1) * sum((sum(v) - p * len(v)) ** 2 for v in by.values())) / N if n_c > 1 else 0.0
    return {
        "mean": p,
        "se": se,
        "ci95": [max(0.0, p - z * se), min(1.0, p + z * se)],
        "n_problems": n_c,
        "n_samples": N,
        "k_passed": sum(sum(v) for v in by.values()),
    }


def _txt(ci: dict) -> str:
    if ci["mean"] is None:
        return "n=0"
    return (
        f"{100 * ci['mean']:.1f}% [{100 * ci['ci95'][0]:.1f}, {100 * ci['ci95'][1]:.1f}] "
        f"({ci['k_passed']}/{ci['n_samples']} replies, {ci['n_problems']} problems, CI clustered by problem)"
    )


def summarize(graded: list[dict], window_counts: dict) -> dict:
    """graded: reply records with 'passed' (bool) and 'grade' (grader output)."""
    ci = clustered_ci(graded)
    by_diff = {d: clustered_ci([r for r in graded if r["difficulty"] == d]) for d in DIFFS}
    for v in by_diff.values():
        v["text"] = _txt(v)
    tot = sum(window_counts.values())
    w = {d: window_counts.get(d, 0) / tot for d in DIFFS} if tot else {}
    have = [d for d in DIFFS if by_diff[d]["mean"] is not None and w.get(d)]
    weighted = None
    if have and abs(sum(w[d] for d in have) - 1) < 1e-9:
        weighted = {
            "score": sum(w[d] * by_diff[d]["mean"] for d in have),
            "se": math.sqrt(sum((w[d] * by_diff[d]["se"]) ** 2 for d in have)),
            "weights": w,
            "note": "per-difficulty pass@1 weighted by the full window's difficulty shares (equals the plain mean "
            "for a proportional subset up to rounding)",
        }
    by_platform = {
        pl: clustered_ci([r for r in graded if r["platform"] == pl]) for pl in sorted({r["platform"] for r in graded})
    }
    by_type = {
        t: clustered_ci([r for r in graded if r["testtype"] == t]) for t in sorted({r["testtype"] for r in graded})
    }
    outcome = Counter(r["grade"]["outcome"] for r in graded)
    per_problem = defaultdict(list)
    for r in graded:
        per_problem[r["task_id"]].append(r)
    pass_k = sum(any(x["passed"] for x in rs) for rs in per_problem.values())
    return {
        "score": ci["mean"],
        "ci95": ci["ci95"],
        "se": ci["se"],
        "ci_method": "cluster-robust SE by problem, mean +- 1.96 SE",
        "text": _txt(ci),
        "n": ci["n_samples"],
        "n_problems": ci["n_problems"],
        "k_correct": ci.get("k_passed", 0),
        "pass_at_k": pass_k / len(per_problem) if per_problem else None,
        "by_difficulty": by_diff,
        "weighted_to_window": weighted,
        "by_platform": by_platform,
        "by_testtype": by_type,
        "outcomes": dict(outcome),
        "per_problem": {
            t: {
                "difficulty": rs[0]["difficulty"],
                "passed": sum(x["passed"] for x in rs),
                "samples": len(rs),
                "outcomes": [x["grade"]["outcome"] for x in rs],
            }
            for t, rs in sorted(per_problem.items())
        },
    }


# --------------------------------------------------------------------------------------------- main
def grade_and_write(args, items: list[dict] | None, gen_summary: dict | None) -> dict:
    import lcb_grade

    out = Path(args.out)
    graded, gstats = lcb_grade.grade_dir(out, args, Path(args.data))
    prev = json.loads((out / "result.json").read_text()) if (out / "result.json").exists() else {}
    if items is not None:  # keep only this run's selection
        ids, k = {it["id"] for it in items}, args.k
    elif prev.get("selection"):  # --grade-only: the selection the generation run recorded
        ids, k = {f"lcb_{q}" for q in prev["selection"]["ids"]}, prev["selection"]["k"]
    else:
        ids, k = {r["task_id"] for r in graded}, 1 << 30
    graded = [r for r in graded if r["task_id"] in ids and r["repeat"] < k]
    counts = Counter(p["difficulty"] for p in window_problems(args.start_date, args.end_date, Path(args.data)))
    res = {**prev, **(gen_summary or {})}
    res.update(summarize(graded, counts))
    res["graded"] = True
    res["grading"] = gstats
    res["window"] = {"start": args.start_date, "end": args.end_date, "n_problems": sum(counts.values()), **counts}
    (out / "result.json").write_text(json.dumps(res, indent=1, ensure_ascii=False))
    show = {k: res.get(k) for k in ("eval", "text", "n", "outcomes", "capped", "unparsed")}
    show["by_difficulty"] = {d: v["text"] for d, v in res["by_difficulty"].items()}
    print(json.dumps(show, indent=1, ensure_ascii=False))
    return res


def main(argv=None):
    import lcb_grade
    import qa_runner

    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    qa_runner.add_common_args(ap)
    ap.add_argument("--n", type=int, default=100, help="problems, difficulty-stratified (0: the whole window, 131)")
    ap.add_argument("--k", type=int, default=1, help="samples per problem")
    ap.add_argument("--seed", type=int, default=20261219)
    ap.add_argument("--ids", help="comma-separated question_ids (overrides --n)")
    ap.add_argument("--start-date", default=WINDOW[0])
    ap.add_argument("--end-date", default=WINDOW[1])
    ap.add_argument("--data", default=str(DATA_DIR))
    ap.add_argument("--no-grade", action="store_true", help="generate only; grade later with --grade-only")
    ap.add_argument("--grade-only", action="store_true", help="grade OUT/replies.jsonl; no requests")
    lcb_grade.add_grade_args(ap)
    if argv is None:
        argv = sys.argv[1:]
    if "--grade-only" in argv and "--endpoint" not in argv:
        argv = [*argv, "--endpoint", "http://unused/v1"]
    args = ap.parse_args(argv)
    problems = window_problems(args.start_date, args.end_date, Path(args.data))
    if args.ids:
        want = args.ids.split(",")
        by = {p["question_id"]: p for p in load_index(Path(args.data))}
        problems = [by[q] for q in want]
    else:
        problems = select(problems, args.n, args.seed)
    if args.limit:
        problems = problems[: args.limit]
    items = items_for(problems)
    if args.grade_only:
        res = grade_and_write(args, None, None)
        return 0 if res["n"] else 1
    t0 = time.time()
    meta = ("question_id", "difficulty", "platform", "testtype", "contest_date")
    recs = qa_runner.run(args, items, lambda c, it: extract_code(c), None, meta_keys=meta, repeats=args.k)
    res = {
        "eval": "lcb_v6",
        "card": {"score": 0.72, "name": "LiveCodeBench v6"},
        "dataset": {"repo": REPO, "revision": REVISION, "window": [args.start_date, args.end_date]},
        "prompt": {"style": "lcb_runner OpenAIChat", "lcb_runner_commit": LCB_RUNNER_COMMIT},
        "selection": {
            "n_problems": len(items),
            "k": args.k,
            "seed": args.seed,
            "by_difficulty": dict(Counter(it["difficulty"] for it in items)),
            "ids": [it["question_id"] for it in items],
        },
        "no_code": sum(1 for r in recs if r["pred"] is None),
        "graded": False,
    }
    res.update(qa_runner.base_summary(recs, args, time.time() - t0))
    (Path(args.out) / "result.json").write_text(json.dumps(res, indent=1, ensure_ascii=False))
    print(f"generation done: {len(recs)} replies, {res['no_code']} without a code block, capped {res['capped']}")
    if args._errors:
        print(f"{args._errors} request errors; rerun the same command to retry them", flush=True)
    if not args.no_grade:
        grade_and_write(args, items, None)
    return 1 if args._errors else 0


if __name__ == "__main__":
    sys.exit(main())
