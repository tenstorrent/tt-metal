#!/usr/bin/env python
"""BBEH runner (BIG-Bench Extra Hard, google-deepmind/bbeh, 23 tasks) against an OpenAI-compatible chat endpoint.
python bbeh.py --base-url http://host:8000/v1 --model NAME [--subset mini|full] [--tasks a,b] [--limit-per-task N]
Data = the official repo at a pinned commit (git clone into data/bbeh/repo): --subset mini (default) = the repo's
BBEH Mini (bbeh/mini/data.json, 460 = 20 per task), --subset full = bbeh/benchmark_tasks/*/task.json (4520).
Prompt = the question + the paper's answer-format suffix (arXiv:2502.19187 Appendix, "The answer is: ..."), one user
turn. Grading = bbeh/evaluate.py of the pinned commit, ported verbatim (extract after the answer prefixes, strip
\\boxed/\\text/**, lower-case, fuzzy match) on the content with the thinking block split off.
Scores: micro accuracy over samples (Wilson CI; the paper's metric for BBEH Mini), per-task accuracy, the adjusted
harmonic mean over tasks (paper's headline metric for full BBEH: 23 / sum(1/(acc%+1)), checked against Table 2) and the
per-task mean; both with a stratified bootstrap CI. Card "BBEH" 53.0 (setup not stated; see README).
Card setup: t=1.0 top_p=0.95 top_k=64, thinking on.
python bbeh.py --selftest   checks the ported grader on the repo's own examples and hand-written replies per task.
"""
import argparse
import random
import subprocess
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor

from common import *
from openai import OpenAI

REPO_URL, REV = "https://github.com/google-deepmind/bbeh", "80d12ca916b7158f22293fcf3144f4d3d854d4be"  # 2025-05-06
ROOT = f"{DATA}/data/bbeh"
REPO = f"{ROOT}/repo"
CARD = 53.0
# arXiv:2502.19187 (BBEH paper) appendix "Suffix", verbatim; joined to the question with a blank line (the paper only
# says it is added to the text of the question).
SUFFIX = (
    'Think step by step, and when you provide the final answer, please use the prefix "The answer is:" without any '
    "modification, and provide the answer directly, with no formatting, no bolding, and no markup. For instance: "
    '"The answer is: 42" or "The answer is: yes". If the question is multiple choice with a single correct answer, '
    'the final answer must only be the letter corresponding to the correct answer. For example, "The answer is: (a)".'
)


# ---- grading: verbatim port of bbeh/evaluate.py at REV (Apache 2.0, Copyright 2025 Google LLC); only re-indented ----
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


ANSWER_PREFIXES = ["The answer is:", "The final answer is ", "The final answer is: ", "The answer is "]


def extract_answer(sample: str) -> str:
    """Extracts the final answer from the sample."""
    answer = sample
    for answer_prefix in ANSWER_PREFIXES:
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


# ---- end of port ----


def has_prefix(content):
    return bool(content) and any(p in content for p in ANSWER_PREFIXES)


def fetch():
    if not os.path.exists(f"{REPO}/.git"):
        os.makedirs(ROOT, exist_ok=True)
        subprocess.run(["git", "clone", "-q", REPO_URL, REPO], check=True)
        subprocess.run(["git", "-C", REPO, "checkout", "-q", REV], check=True)
    head = subprocess.run(["git", "-C", REPO, "rev-parse", "HEAD"], capture_output=True, text=True).stdout.strip()
    if head != REV:
        sys.exit(f"{REPO} is at {head}, expected {REV}: git -C {REPO} checkout {REV}")


def task_names():
    return sorted(os.listdir(f"{REPO}/bbeh/benchmark_tasks"))


def full_set():
    out = []
    for t in task_names():
        for i, e in enumerate(json.load(open(f"{REPO}/bbeh/benchmark_tasks/{t}/task.json"))["examples"]):
            out.append(dict(id=f"{t}:{i}", task=t, full_idx=i, input=e["input"], gold=e["target"]))
    return out


def mini_list():
    """BBEH Mini rows with their task: mini/data.json has no task field, so each row is matched to the full set by its
    input text (every row matches exactly one task; 2 Linguini rows match 2 full-set duplicates, the mini target is
    kept). Written once to data/bbeh/tasks_mini.json."""
    path = f"{ROOT}/tasks_mini.json"
    if os.path.exists(path):
        return json.load(open(path))["rows"], path
    by_input = {}
    for q in full_set():
        by_input.setdefault(q["input"], []).append(q)
    rows = []
    for i, e in enumerate(json.load(open(f"{REPO}/bbeh/mini/data.json"))["examples"]):
        hits = by_input[e["input"]]
        assert len({h["task"] for h in hits}) == 1, i
        rows.append(dict(mini_idx=i, task=hits[0]["task"], full_idx=[h["full_idx"] for h in hits], gold=e["target"]))
    json.dump(dict(repo=REPO_URL, revision=REV, file="bbeh/mini/data.json", rows=rows), open(path, "w"), indent=1)
    print("wrote task list", path)
    return rows, path


def load(subset, tasks, limit_per_task):
    fetch()
    if subset == "full":
        qs, path = full_set(), f"{REPO}/bbeh/benchmark_tasks"
    else:
        rows, path = mini_list()
        mini = json.load(open(f"{REPO}/bbeh/mini/data.json"))["examples"]
        qs = [
            dict(
                id=f"mini:{r['mini_idx']}",
                task=r["task"],
                full_idx=r["full_idx"],
                input=mini[r["mini_idx"]]["input"],
                gold=r["gold"],
            )
            for r in rows
        ]
    if tasks:
        qs = [q for q in qs if q["task"] in tasks]
    if limit_per_task:
        seen = {}
        qs = [q for q in qs if seen.setdefault(q["task"], []).append(q) or len(seen[q["task"]]) <= limit_per_task]
    for q in qs:
        q["prompt"] = q["input"].rstrip() + "\n\n" + SUFFIX
    return qs, path


def harmonic(accs):
    """The paper's adjusted harmonic mean (footnote 2: add 1 to all accuracy numbers): n / sum(1/(acc%+1))."""
    return len(accs) / sum(1 / (a + 1) for a in accs) if accs else 0.0


def task_scores(recs):
    by = {}
    for r in recs:
        by.setdefault(r["task"], []).append(int(r["correct"]))
    return by


def strat_bootstrap(by, reps=4000, seed=0):
    """95% percentile CIs of the harmonic and the per-task mean, resampling samples within each task."""
    rng = random.Random(seed)
    hs, ms = [], []
    for _ in range(reps):
        accs = [100 * sum(rng.choice(v) for _ in v) / len(v) for v in by.values()]
        hs.append(harmonic(accs))
        ms.append(sum(accs) / len(accs))
    hs.sort()
    ms.sort()
    lo, hi = int(0.025 * reps), int(0.975 * reps) - 1
    return [hs[lo], hs[hi]], [ms[lo], ms[hi]]


def selftest():
    """The 8 examples at the end of evaluate.py, then per task (first BBEH Mini row of each) hand-written replies in the
    formats models produce: plain, bold, boxed, trailing text, '(A)' vs 'A', ', ' lists without spaces, a wrong one."""
    ex = [
        ("Ok The final answer is: \\boxed{4}.", "4", True),
        ("[Reasoning] The final answer is: \\boxed{4}.", "3", False),
        ("Alright! The final answer is: 2, 3, 4", "2,3,4", True),
        ("blah blah The final answer is: 2, 3, 4", "2,3,5", False),
        ("Ok The answer is: (A)", "a", True),
        ("Ok The answer is: (A)", "b", False),
        ("Ok The answer is: **25**\nHere's why.", "25.0", True),
        ("Ok The answer is: **25**\nHere's why.", "26.0", False),
    ]
    fails = [(s, g) for s, g, want in ex if evaluate_correctness(s, g) != want]
    qs, _ = load("mini", None, 1)
    n = len(ex)
    for q in qs:
        g = q["gold"]
        cases = [
            (f"Let me work through it.\n\nThe answer is: {g}", True),
            (f"Step 1 ... so it is settled.\nThe final answer is: **{g}**.\nThat completes the reasoning.", True),
            (f"So the result follows.\n\nThe answer is: $\\boxed{{{g}}}$", True),
            (f"The answer is {g}.", True),
            (f"I computed several candidates. The answer is: zz-not-{g}", False),
            ("I ran out of time before deciding", False),
        ]
        if len(g) == 3 and g[0] == "(" and g[2] == ")":
            cases += [(f"The answer is: {g[1]}", True), (f"The answer is: {g.lower()}", True)]
        if ", " in g:
            cases += [(f"The answer is: {g.replace(', ', ',')}", True)]
        if g.replace(".", "").lstrip("-").isdigit():
            cases += [(f"The answer is: {float(g):.1f}", True)]
        for s, want in cases:
            n += 1
            if evaluate_correctness(s, g) != want:
                fails.append((q["task"], s, g, preprocess_sample(s)))
        print(f"{q['task']:28s} gold={g!r:32s} {len(cases)} replies ok")
    print(f"{n} checks, {len(fails)} failures")
    for f in fails:
        print("FAIL", f)
    return not fails


def main():
    if len(sys.argv) == 2 and sys.argv[1] == "--selftest":
        sys.exit(0 if selftest() else 1)
    ap = argparse.ArgumentParser()
    sampling_args(ap, max_tokens=32768, concurrency=16)
    ap.add_argument("--subset", default="mini", choices=["mini", "full"])
    ap.add_argument("--tasks", default=None, help="comma list of task dirs (bbeh_*) to run (default all 23)")
    ap.add_argument("--limit-per-task", type=int, default=0, help="first N rows per task (smoke runs)")
    ap.add_argument("--eval-name", default=None)
    a = ap.parse_args()
    tasks = a.tasks.split(",") if a.tasks else None
    name = a.eval_name or f"bbeh_{a.subset}" + (f"_l{a.limit_per_task}" if a.limit_per_task else "")
    qs, task_path = load(a.subset, tasks, a.limit_per_task)
    tag = a.out or f"{DATA}/results/{name}_{time.strftime('%Y%m%dT%H%M%S')}"
    os.makedirs(os.path.dirname(tag), exist_ok=True)
    done = done_replies(tag + ".replies.jsonl", lambda d: d["id"]) if a.resume else {}
    log = open(tag + ".replies.jsonl", "a")
    lock = threading.Lock()
    cl = OpenAI(base_url=a.base_url, api_key=os.environ.get("OPENAI_API_KEY", "x"), timeout=a.timeout, max_retries=0)

    def one(q):
        if q["id"] in done:
            return done[q["id"]]
        t0 = time.time()
        rec = dict(id=q["id"], task=q["task"], full_idx=q["full_idx"], gold=q["gold"])
        rec.update(chat_call(cl, a, [{"role": "user", "content": q["prompt"]}]))
        rec["wall"] = time.time() - t0
        content = rec["content"] or ""
        rec["pred"] = preprocess_sample(content)
        rec["has_prefix"] = has_prefix(content)
        rec["correct"] = evaluate_correctness(content, q["gold"])
        with lock:
            log.write(json.dumps(rec) + "\n")
            log.flush()
            print(
                f"{rec['id']} {q['task']} pred={rec['pred'][:40]!r} gold={q['gold'][:40]!r} ok={rec['correct']} "
                f"fin={rec['finish']} tok={rec['completion_tokens']} {rec['wall']:.0f}s",
                flush=True,
            )
        return rec

    random.Random(0).shuffle(qs)  # mix tasks over the run
    t0 = time.time()
    with ThreadPoolExecutor(a.concurrency) as ex:
        recs = list(ex.map(one, qs))
    wall = time.time() - t0
    k = sum(r["correct"] for r in recs)
    n = len(recs)
    by = task_scores(recs)
    accs = {t: 100 * sum(v) / len(v) for t, v in sorted(by.items())}
    hm, mean = harmonic(list(accs.values())), sum(accs.values()) / len(accs)
    hm_ci, mean_ci = strat_bootstrap(by)
    by_task = {}
    for t, v in sorted(by.items()):
        rs = [r for r in recs if r["task"] == t]
        by_task[t] = dict(
            correct=sum(v),
            n=len(v),
            score=accs[t],
            ci95=list(wilson(sum(v), len(v))),
            hit_cap=sum(r["finish"] == "length" for r in rs),
            no_prefix=sum(not r["has_prefix"] for r in rs),
            tokens_mean=sum(r["completion_tokens"] for r in rs) / len(rs),
        )
    res = dict(
        eval=name,
        score=100 * k / n,
        score_metric="micro accuracy over samples (paper's metric for BBEH Mini)",
        correct=k,
        n=n,
        ci95=list(wilson(k, n)),
        ci_method="wilson",
        harmonic_mean=hm,
        harmonic_mean_ci95=hm_ci,
        harmonic_note="paper's headline metric for full BBEH: 23 / sum(1/(acc%+1)) over tasks; with 20 rows per task "
        "(mini) it is noisy, see the CI (stratified bootstrap)",
        per_task_mean=mean,
        per_task_mean_ci95=mean_ci,
        card_reference=CARD,
        card_note="card 'BBEH 53.0' states no subset or metric; most likely micro accuracy on full BBEH (a harmonic of 53 would beat o3-mini high's 44.8; "
        "Gemma 3 12B on the leaderboard: 16.3 micro full, 14.3 micro mini, 4.5 harmonic); compare with score (micro)",
        wall_seconds=wall,
        **token_stats(recs),
        no_answer=sum(not r["has_prefix"] for r in recs),
        by_group={f"task:{t}": v for t, v in by_task.items()},
        setup=dict(
            base_url=a.base_url,
            model=a.model,
            thinking=a.thinking,
            max_tokens=a.max_tokens,
            sampling=dict(temperature=a.temperature, top_p=a.top_p, top_k=a.top_k),
            concurrency=a.concurrency,
            dataset=dict(repo=REPO_URL, revision=REV, tasks=len(by), full_size=4520, mini_size=460),
            subset=dict(
                subset=a.subset,
                tasks=tasks,
                limit_per_task=a.limit_per_task,
                source="bbeh/mini/data.json (official BBEH Mini, 20 per task)"
                if a.subset == "mini"
                else "bbeh/benchmark_tasks/*/task.json",
                task_list=task_path,
            ),
            prompt="question + '\\n\\n' + the BBEH paper's suffix (arXiv:2502.19187 appendix, 'The answer is: ...'), "
            "0-shot, one user turn",
            suffix=SUFFIX,
            grading="bbeh/evaluate.py at the pinned revision, ported verbatim (evaluate_correctness), on the content "
            "with the thinking block split off",
            replies=tag + ".replies.jsonl",
            resumed=len(done),
        ),
    )
    write_result(tag + ".json", res)
    print(
        json.dumps(
            {
                k_: res[k_]
                for k_ in (
                    "score",
                    "ci95",
                    "n",
                    "harmonic_mean",
                    "per_task_mean",
                    "wall_seconds",
                    "hit_cap",
                    "no_answer",
                )
            }
        )
    )


if __name__ == "__main__":
    main()
