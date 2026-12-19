#!/usr/bin/env python
"""AIME 2026 runner (MathArena/aime_2026, 30 problems, integer answers 0-999) against an OpenAI-compatible chat endpoint.
python aime26.py --base-url http://host:8000/v1 --model NAME [--samples 4] [--concurrency 16]
Score = mean accuracy over all samples (pass@1 averaged over --samples per problem). CI: Wilson over all samples and a
problem-level (cluster) bootstrap; per-problem solve rates are listed. Card setup: t=1.0 top_p=0.95 top_k=64, thinking on.
"""
import argparse
import re
import threading
import time
from concurrent.futures import ThreadPoolExecutor

from common import *
from openai import OpenAI

REPO, REV = "MathArena/aime_2026", "d61f486805306e6e6b5913504c07763a99e1b112"
PARQUET = f"{DATA}/data/aime26/data/train-00000-of-00001.parquet"
# MathArena's instruction for final-answer competitions, plus the AIME answer range.
PROMPT = (
    "{q}\n\nPlease reason step by step, and put your final answer within \\boxed{{}}. "
    "The answer is an integer between 0 and 999 inclusive."
)


def load():
    import pandas as pd

    if not os.path.exists(PARQUET):
        from huggingface_hub import hf_hub_download

        hf_hub_download(
            REPO,
            "data/train-00000-of-00001.parquet",
            repo_type="dataset",
            revision=REV,
            local_dir=f"{DATA}/data/aime26",
        )
    df = pd.read_parquet(PARQUET)
    return [
        dict(
            id=int(r.problem_idx),
            part="I" if r.problem_idx <= 15 else "II",
            gold=int(r.answer),
            prompt=PROMPT.format(q=r.problem.strip()),
        )
        for r in df.itertuples()
    ]


def boxed(text):
    """Contents of every \\boxed{...} (nested braces allowed)."""
    out = []
    for m in re.finditer(r"\\boxed\s*\{", text):
        i, d = m.end(), 1
        j = i
        while j < len(text) and d:
            d += {"{": 1, "}": -1}.get(text[j], 0)
            j += 1
        if d == 0:
            out.append(text[i : j - 1])
    return out


def to_int(s):
    """Integer in a boxed answer: unwrap \\text{}/\\textbf{}/\\mathrm{}, drop thousands separators, degrees and $;
    accept the answer if exactly one integer is left (e.g. '12 \\text{ cm}'), else None (e.g. a fraction)."""
    s = re.sub(r"\\(?:text|textbf|mathrm|mathbf|boxed)\s*\{([^{}]*)\}", r"\1", s)
    s = re.sub(r"(?<=\d)(?:,|\\,|\{,\})(?=\d{3}\b)", "", s)
    s = re.sub(r"\^\{?\\circ\}?|\$|\\%|\\[,!;: ]", " ", s)
    nums = re.findall(r"-?\d+(?:\.\d+)?", s)
    if len(nums) != 1 or not re.fullmatch(r"\d+(?:\.0+)?", nums[0]):
        return None
    return int(float(nums[0]))


def extract(text):
    if not text:
        return None
    b = boxed(text)
    if b:
        return to_int(b[-1])
    m = re.findall(r"answer\s*(?:is)?\s*[:：]?\s*\**\s*\$?(\d{1,3})\b", text, re.I)
    return int(m[-1]) if m else None


def main():
    ap = argparse.ArgumentParser()
    sampling_args(ap, max_tokens=32768, concurrency=16)
    ap.add_argument("--samples", type=int, default=4, help="samples per problem (pass@1 averaged over them)")
    ap.add_argument("--limit", type=int, default=None, help="first N problems only (dry runs)")
    ap.add_argument("--eval-name", default="aime26")
    a = ap.parse_args()
    probs = load()[: a.limit]
    jobs = [(p, s) for s in range(a.samples) for p in probs]  # sample-major: every problem gets sample 0 first
    tag = a.out or f"{DATA}/results/{a.eval_name}_{time.strftime('%Y%m%dT%H%M%S')}"
    os.makedirs(os.path.dirname(tag), exist_ok=True)
    done = done_replies(tag + ".replies.jsonl", lambda d: (d["problem"], d["sample"])) if a.resume else {}
    log = open(tag + ".replies.jsonl", "a")
    lock = threading.Lock()
    cl = OpenAI(base_url=a.base_url, api_key=os.environ.get("OPENAI_API_KEY", "x"), timeout=a.timeout, max_retries=0)

    def one(job):
        p, s = job
        if (p["id"], s) in done:
            return done[(p["id"], s)]
        t0 = time.time()
        rec = dict(id=f"{p['id']}#{s}", problem=p["id"], sample=s, part=p["part"], gold=p["gold"])
        rec.update(chat_call(cl, a, [{"role": "user", "content": p["prompt"]}]))
        rec["wall"] = time.time() - t0
        rec["pred"] = extract(rec["content"])
        rec["correct"] = rec["pred"] == p["gold"]
        with lock:
            log.write(json.dumps(rec) + "\n")
            log.flush()
            print(
                f"P{p['id']}#{s} pred={rec['pred']} gold={p['gold']} fin={rec['finish']} "
                f"tok={rec['completion_tokens']} {rec['wall']:.0f}s",
                flush=True,
            )
        return rec

    t0 = time.time()
    with ThreadPoolExecutor(a.concurrency) as ex:
        recs = list(ex.map(one, jobs))
    wall = time.time() - t0
    k = sum(r["correct"] for r in recs)
    n = len(recs)
    lo, hi = wilson(k, n)
    per = {}
    for r in recs:
        per.setdefault(r["problem"], []).append(int(r["correct"]))
    groups = [per[p] for p in sorted(per)]
    blo, bhi = bootstrap_ci(None, groups=groups)
    hist = {f"{j}/{a.samples}": sum(sum(g) == j for g in groups) for j in range(a.samples + 1)}
    by = {}
    for r in recs:
        b = by.setdefault(f"part:{r['part']}", [0, 0])
        b[0] += r["correct"]
        b[1] += 1
    res = dict(
        eval=a.eval_name,
        score=100 * k / n,
        correct=k,
        n=n,
        ci95=[lo, hi],
        ci_method="wilson over all samples (treats samples as independent: too narrow, see ci95_problem_bootstrap)",
        ci95_problem_bootstrap=[blo, bhi],
        card_reference=77.5,
        wall_seconds=wall,
        problems=len(groups),
        samples_per_problem=a.samples,
        pass_at_k_any=100 * sum(max(g) for g in groups) / len(groups),
        solve_rate_histogram=hist,
        per_problem={str(p): f"{sum(per[p])}/{len(per[p])}" for p in sorted(per)},
        **token_stats(recs),
        no_answer=sum(r["pred"] is None for r in recs),
        no_answer_capped=sum(r["pred"] is None and r["finish"] == "length" for r in recs),
        by_group={k_: dict(correct=v[0], n=v[1], score=100 * v[0] / v[1]) for k_, v in sorted(by.items())},
        setup=dict(
            base_url=a.base_url,
            model=a.model,
            thinking=a.thinking,
            max_tokens=a.max_tokens,
            sampling=dict(temperature=a.temperature, top_p=a.top_p, top_k=a.top_k),
            concurrency=a.concurrency,
            dataset=dict(id=REPO, revision=REV, split="train", problems=30),
            prompt="problem + 'Please reason step by step, and put your final answer within \\boxed{}. The answer "
            "is an integer between 0 and 999 inclusive.' (MathArena instruction); extraction = last \\boxed{} in "
            "the content (thinking split off) parsed as an integer, fallback last 'answer: N'",
            replies=tag + ".replies.jsonl",
            resumed=len(done),
        ),
    )
    write_result(tag + ".json", res)
    print(
        json.dumps({k_: res[k_] for k_ in ("score", "ci95", "ci95_problem_bootstrap", "n", "wall_seconds", "hit_cap")})
    )


if __name__ == "__main__":
    main()
