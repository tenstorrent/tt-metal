#!/usr/bin/env python3
"""BIG-Bench Extra Hard (BBEH, 23 tasks, 4520 examples), official suffix and grader, card sampling, thinking on.

  python bbeh.py --endpoint http://127.0.0.1:8000/v1 --out DIR [--per-task 20 | --per-task 0 (all 4520) | --mini]

Data: google-deepmind/bbeh @ 80d12ca9 (GitHub), converted by prep_data.py to $EVALS_WORK/data/bbeh_80d12ca9/
{bbeh,mini}.jsonl. Subset: --per-task N examples of every task (default 20 -> 460), drawn with a fixed seed per task,
so a given --per-task --seed always gives the same examples; --per-task 0 runs all 4520; --mini runs the official
BBEH Mini (460, 20 per task, bbeh/mini/data.json).
Prompt: the example's input, a blank line, then the paper's suffix (arXiv 2502.19187 Appendix C) verbatim.
Grading: a verbatim port of the official bbeh/evaluate.py (extract_answer, strip_latex, preprocess_sample,
preprocess_reference, fuzzy_match) applied to the visible answer (thinking removed by the server's reasoning parser);
a thought channel that never closed, an empty answer or a capped reply counts as wrong.
Score: micro average over replies with a Wilson interval (the card's 53.0 is the micro average: the technical
report's Table 5 row reads "Big Bench Extra Hard micro avg"), the same weighted to the full set's task sizes
(disambiguation_qa has 120 examples, the rest 200), per-task accuracy, and the official adjusted harmonic mean
over tasks (23 / sum 1/(acc% + 1)) with a bootstrap interval resampled within tasks.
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
from collections import defaultdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import common  # noqa: E402
import gpqa  # noqa: E402
import qa_runner  # noqa: E402

DATA_DIR = common.WORK / "data" / "bbeh_80d12ca9"
REVISION = "80d12ca916b7158f22293fcf3144f4d3d854d4be"
TASKS = [
    "bbeh_boardgame_qa",
    "bbeh_boolean_expressions",
    "bbeh_buggy_tables",
    "bbeh_causal_understanding",
    "bbeh_disambiguation_qa",
    "bbeh_dyck_languages",
    "bbeh_geometric_shapes",
    "bbeh_hyperbaton",
    "bbeh_linguini",
    "bbeh_movie_recommendation",
    "bbeh_multistep_arithmetic",
    "bbeh_nycc",
    "bbeh_object_counting",
    "bbeh_object_properties",
    "bbeh_sarc_triples",
    "bbeh_shuffled_objects",
    "bbeh_spatial_reasoning",
    "bbeh_sportqa",
    "bbeh_temporal_sequence",
    "bbeh_time_arithmetic",
    "bbeh_web_of_lies",
    "bbeh_word_sorting",
    "bbeh_zebra_puzzles",
]
FULL_COUNTS = {t: 120 if t == "bbeh_disambiguation_qa" else 200 for t in TASKS}  # 4520
# arXiv 2502.19187v2 Appendix C: "For all of our problems, we added the following suffix to the text of the question
# to encourage the model to produce the final answer in a format that we can easily extract it:" (verbatim). The
# separator between question and suffix is not given; we use a blank line.
SUFFIX = (
    'Think step by step, and when you provide the final answer, please use the prefix "The answer is:" without any '
    "modification, and provide the answer directly, with no formatting, no bolding, and no markup. For instance: "
    '"The answer is: 42" or "The answer is: yes". If the question is multiple choice with a single correct answer, '
    'the final answer must only be the letter corresponding to the correct answer. For example, "The answer is: (a)".'
)
SEP = "\n\n"
CARD = {"score": 0.530, "name": "BigBench Extra Hard", "metric": "micro average (report Table 5: 'micro avg')"}


def make_prompt(question: str) -> str:
    return question + SEP + SUFFIX


def load(name: str = "bbeh", data_dir: Path = DATA_DIR) -> list[dict]:
    return [json.loads(l) for l in (data_dir / f"{name}.jsonl").read_text(encoding="utf-8").split("\n") if l.strip()]


def _rng(seed: int, key: str) -> random.Random:
    return random.Random(int.from_bytes(hashlib.sha256(f"{seed}:{key}".encode()).digest()[:8], "big"))


def select(rows: list[dict], per_task: int, seed: int) -> list[dict]:
    """per_task examples of every task (seeded per task); per_task <= 0: all rows. Order: task, then draw."""
    by = defaultdict(list)
    for r in rows:
        by[r["task"]].append(r)
    out = []
    for t in TASKS:
        pool = sorted(by[t], key=lambda r: r["idx"])
        out += pool if per_task <= 0 or per_task >= len(pool) else _rng(seed, t).sample(pool, per_task)
    return out


def first_per_task(rows: list[dict], n: int) -> list[dict]:
    """The first n rows of every task, in the given order (a stratified cut of the Mini that a time budget allows)."""
    seen = defaultdict(int)
    out = []
    for r in rows:
        seen[r["task"]] += 1
        if seen[r["task"]] <= n:
            out.append(r)
    return out


# --------------------------------------------------------------------------------------------- official grader
# Verbatim port of google-deepmind/bbeh @ 80d12ca9 bbeh/evaluate.py (2-space indent -> 4; the syntax tree of each
# function equals the official one: tests/test_bbeh.py). The module-level example prints are the unit tests' cases.
def strip_latex(response: str) -> str:
    if response.startswith("$") and response.endswith("$"):
        response = response[1:-1]
    if "boxed{" in response and response.endswith("}"):
        response = response[0:-1].split("boxed{")[1]
    if "text{" in response and response.endswith("}"):
        response = response[0:-1].split("text{")[1]
    if "texttt{" in response and response.endswith("}"):
        response = response[0:-1].split("texttt{")[1]
    return response


def extract_answer(sample: str) -> str:
    """Extracts the final answer from the sample."""
    answer_prefixes = ["The answer is:", "The final answer is ", "The final answer is: ", "The answer is "]
    answer = sample
    for answer_prefix in answer_prefixes:
        if answer_prefix in answer:
            answer = answer.split(answer_prefix)[-1].strip()
    if answer.endswith("."):
        answer = answer[:-1]
    return strip_latex(answer)


def fuzzy_match(prediction: str, reference: str) -> bool:
    """Fuzzy match function for BigBench Extra Hard."""
    if prediction == reference:
        return True

    # (a) vs a
    if len(prediction) == 3 and prediction[0] == "(" and prediction[-1] == ")":
        return prediction[1] == reference
    if len(reference) == 3 and reference[0] == "(" and reference[-1] == ")":
        return reference[1] == prediction

    # Numbers
    try:
        if float(prediction) == float(reference):
            return True
    except ValueError:
        pass

    # quote issues
    if prediction.replace("'", "") == reference.replace("'", ""):
        return True

    # Bracket issues
    if f"[{reference}]" == prediction or f"[{prediction}]" == reference:
        return True

    # Question mark issues
    if prediction.endswith("?") and prediction[:-1] == reference:
        return True

    return False


def preprocess_sample(sample: str) -> str:
    prediction = extract_answer(sample.strip()).lower()
    prediction = prediction.replace(", ", ",").replace("**", "")
    prediction = prediction.split("\n")[0]
    prediction = prediction[0:-1] if prediction.endswith(".") else prediction
    return prediction


def preprocess_reference(reference: str) -> str:
    reference = reference.strip().lower()
    reference = reference.replace(", ", ",")
    return reference


def evaluate_correctness(sample: str, reference: str) -> bool:
    prediction = preprocess_sample(sample)
    reference = preprocess_reference(reference)
    return fuzzy_match(prediction, reference)


# --------------------------------------------------------------------------------------------- harness glue
ANSWER_PREFIXES = ["The answer is:", "The final answer is ", "The final answer is: ", "The answer is "]  # as above


def visible(content: str) -> str | None:
    """The answer text the official grader sees; None when thinking never closed or nothing is left."""
    text, unterminated = gpqa.strip_thinking(content or "")
    return None if unterminated or not text.strip() else text


def extract_pred(content: str) -> str | None:
    """Official preprocessed prediction of the visible answer (the whole answer's first line when no prefix is
    found, exactly as the official grader does); None for no visible answer."""
    text = visible(content)
    return None if text is None else preprocess_sample(text)


def grade(pred, gold) -> bool:
    return pred is not None and fuzzy_match(pred, preprocess_reference(gold))


def has_prefix(content: str) -> bool:
    text = visible(content)
    return text is not None and any(p in text for p in ANSWER_PREFIXES)


_LENIENT = re.compile(r"(?i)\banswer\s*(?:is\s*[:：]?|[:：])")


def lenient_correct(content: str, gold: str) -> bool:
    """Diagnostic only (not the score): official grade, or a match after a case-insensitive 'answer is' prefix
    with markdown (** ` $), surrounding whitespace and a trailing period removed (from the reference too: the
    official grader strips a final '.' from the prediction only, so 11 linguini golds ending in '.' never match)."""
    text = visible(content)
    if text is None:
        return False
    if evaluate_correctness(text, gold):
        return True
    ms = list(_LENIENT.finditer(text))
    if not ms:
        return False
    a = text[ms[-1].end() :].replace("**", "").replace("`", "").strip().split("\n")[0].strip()
    a = strip_latex(a.rstrip(".").strip()).strip().strip("$").strip().lower().replace(", ", ",")
    ref = preprocess_reference(gold)
    return fuzzy_match(a, ref) or fuzzy_match(a, ref.rstrip("."))


def official_unmatchable(gold: str) -> bool:
    """True for a gold the official grader rejects even when the answer is the gold verbatim (a trailing '.')."""
    return not evaluate_correctness("The answer is: " + gold, gold)


# --------------------------------------------------------------------------------------------- summary
def harmonic_mean(accs: list[float]) -> float:
    """Official BBEH aggregate in percent: accuracies in percent + 1 (paper footnote 2: 'To deal with zero values,
    we add a value of 1 to all accuracy numbers'), harmonic mean, not shifted back (reproduces the paper's Table 2:
    o3-mini (high) 44.8, DeepSeek R1 6.8, random 2.4)."""
    return len(accs) / sum(1.0 / (100.0 * a + 1.0) for a in accs) if accs else float("nan")


def bootstrap_hm(by_task: dict[str, list[int]], reps: int, seed: int) -> list[float]:
    """Percentile 95% interval of the harmonic mean, resampling replies with replacement within each task."""
    rng = random.Random(seed)
    vals = []
    for _ in range(reps):
        accs = []
        for v in by_task.values():
            n = len(v)
            accs.append(sum(v[rng.randrange(n)] for _ in range(n)) / n)
        vals.append(harmonic_mean(accs))
    vals.sort()
    return [vals[int(0.025 * (reps - 1))], vals[int(round(0.975 * (reps - 1)))]] if vals else [None, None]


def summarize(recs: list[dict], boot_reps: int = 2000, seed: int = 0) -> dict:
    n, k = len(recs), sum(int(r["correct"]) for r in recs)
    lo, hi = common.wilson(k, n)
    per_task = qa_runner.group_wilson(recs, "task")
    by_task = defaultdict(list)  # in a fixed order (replies arrive in any order) so the bootstrap is reproducible
    for r in sorted(recs, key=lambda r: (r["task"], r["task_id"], r.get("repeat", 0))):
        by_task[r["task"]].append(int(r["correct"]))
    tot = sum(FULL_COUNTS[t] for t in per_task)
    w = {t: FULL_COUNTS[t] / tot for t in per_task}
    wm = sum(w[t] * v["acc"] for t, v in per_task.items()) if per_task else None
    wse = math.sqrt(sum(w[t] ** 2 * v["acc"] * (1 - v["acc"]) / v["n"] for t, v in per_task.items())) if per_task else 0
    hm = harmonic_mean([v["acc"] for v in per_task.values()])
    hm_ci = bootstrap_hm(by_task, boot_reps, seed) if per_task and boot_reps else [None, None]
    lenient = sum(lenient_correct(r.get("content") or "", r["gold"]) for r in recs)
    for t, v in per_task.items():
        rs = [r for r in recs if r["task"] == t]
        v["no_prefix"] = sum(1 for r in rs if not has_prefix(r.get("content") or ""))
        v["capped"] = sum(1 for r in rs if r.get("finish_reason") == "length")
    return {
        "score": k / n if n else None,
        "ci95": [lo, hi],
        "ci_method": "Wilson, mean over replies (micro average, the card's metric)",
        "text": common.fmt_ci(k, n) + " micro avg",
        "n": n,
        "k": k,
        "complete_23_tasks": len(per_task) == 23,
        "micro_weighted_to_full_set": {
            "score": wm,
            "ci95": [wm - 1.96 * wse, wm + 1.96 * wse] if wm is not None else None,
            "note": "per-task accuracy weighted by the full set's task sizes (4520; disambiguation_qa 120), normal CI;"
            " the full-set micro average this subset estimates",
        },
        "harmonic_mean": {
            "score_pct": hm,
            "ci95_pct": hm_ci,
            "ci_method": f"percentile bootstrap, {boot_reps} resamples within tasks, seed {seed}",
            "note": "official BBEH primary metric: n_tasks / sum 1/(acc% + 1); only comparable with all 23 tasks",
        },
        "macro_over_tasks": sum(v["acc"] for v in per_task.values()) / len(per_task) if per_task else None,
        "gold_unmatchable_by_official_grader": sum(official_unmatchable(r["gold"]) for r in recs),
        "no_answer_prefix": sum(1 for r in recs if not has_prefix(r.get("content") or "")),
        "lenient_diagnostic": {
            "k": lenient,
            "score": lenient / n if n else None,
            "note": "not the score: official grade OR a case-insensitive 'answer is' match with markdown stripped; "
            "the gap to k is answers the official grader rejects for format alone",
        },
        "per_task": per_task,
    }


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    qa_runner.add_common_args(ap)
    ap.add_argument("--per-task", type=int, default=20, help="examples per task (0 = all 4520); default 20 = 460")
    ap.add_argument("--mini", action="store_true", help="the official BBEH Mini (460) instead of a seeded subset")
    ap.add_argument(
        "--mini-per-task", type=int, default=0, help="with --mini: only the first N of each task (Mini order, by idx)"
    )
    ap.add_argument("--seed", type=int, default=20261219)
    ap.add_argument("--bootstrap", type=int, default=2000, help="resamples for the harmonic-mean interval")
    ap.add_argument("--data-dir", default=str(DATA_DIR))
    args = ap.parse_args(argv)
    if args.mini:
        rows = load("mini", Path(args.data_dir))
        order = {t: i for i, t in enumerate(TASKS)}
        rows = sorted(rows, key=lambda r: (order[r["task"]], r["idx"]))
        if args.mini_per_task > 0:
            rows = first_per_task(rows, args.mini_per_task)
    else:
        rows = select(load("bbeh", Path(args.data_dir)), args.per_task, args.seed)
    if args.limit:
        rows = rows[: args.limit]
    items = [
        {
            "id": f"{r['task'][5:]}_{r['idx']:03d}",
            "prompt": make_prompt(r["input"]),
            "gold": r["target"],
            "task": r["task"],
        }
        for r in rows
    ]
    t0 = time.time()
    recs = qa_runner.run(args, items, lambda c, it: extract_pred(c), grade, meta_keys=("task",))
    name = "bbeh-mini" if args.mini else ("bbeh-full" if args.per_task <= 0 else "bbeh")
    res = {"eval": name, "card": CARD}
    res.update(summarize(recs, args.bootstrap, args.seed))
    res.update(qa_runner.base_summary(recs, args, time.time() - t0))
    res["dataset"] = {"repo": "https://github.com/google-deepmind/bbeh", "revision": REVISION}
    res["subset"] = {
        "mini": args.mini,
        "per_task": (args.mini_per_task or None) if args.mini else args.per_task,
        "seed": args.seed,
        "ids": [it["id"] for it in items],
    }
    res["prompt"] = {"separator": SEP, "suffix": SUFFIX}
    qa_runner.write_result(args, res)
    for t, v in res["per_task"].items():
        print(f"  {t[5:]:22s} {v['text']}  no_prefix={v['no_prefix']} capped={v['capped']}")
    hm = res["harmonic_mean"]
    if hm["score_pct"] == hm["score_pct"]:
        print(
            f"  harmonic mean {hm['score_pct']:.1f} {hm['ci95_pct']}  micro weighted to full set "
            f"{100 * res['micro_weighted_to_full_set']['score']:.1f}  lenient {res['lenient_diagnostic']['score']}"
        )
    return 1 if args._errors else 0


if __name__ == "__main__":
    sys.exit(main())
