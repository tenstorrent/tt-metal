#!/usr/bin/env python
"""MMLU-Pro runner (TIGER-Lab/MMLU-Pro test split) against an OpenAI-compatible chat endpoint.
python mmlupro.py --base-url http://host:8000/v1 --model NAME [--n 800] [--seed 2026] [--concurrency 16]
A fixed stratified random subset (proportional to category, largest-remainder rounding, seeded sample inside each
category) is written once to data/mmlupro/tasks_n<N>_seed<S>.json and reused by every rerun. 0-shot CoT prompt ending
'Answer: $LETTER'; extraction = last 'Answer: X' after the thinking block. Card setup: t=1.0 top_p=0.95 top_k=64, thinking on.
"""
import argparse
import random
import re
import threading
import time
from concurrent.futures import ThreadPoolExecutor

from common import *
from openai import OpenAI

REPO, REV = "TIGER-Lab/MMLU-Pro", "b189ec765aa7ed75c8acfea42df31fdae71f97be"
PARQUET = f"{DATA}/data/mmlupro/data/test-00000-of-00001.parquet"
LETTERS = "ABCDEFGHIJ"
PROMPT = (
    "Answer the following multiple choice question. The last line of your response should be of the "
    "following format: 'Answer: $LETTER' (without quotes) where LETTER is one of {letters}. Think step by step "
    "before answering.\n\n{q}\n\n{opts}"
)


def fetch():
    if not os.path.exists(PARQUET):
        from huggingface_hub import hf_hub_download

        hf_hub_download(
            REPO,
            "data/test-00000-of-00001.parquet",
            repo_type="dataset",
            revision=REV,
            local_dir=f"{DATA}/data/mmlupro",
        )


def task_list(n, seed):
    """Question ids of the fixed subset (created once, then read back)."""
    path = f"{DATA}/data/mmlupro/tasks_n{n}_seed{seed}.json"
    if os.path.exists(path):
        return json.load(open(path))["question_ids"], path
    import pandas as pd

    df = pd.read_parquet(PARQUET)
    cats = sorted(df.category.unique())
    sizes = {c: int((df.category == c).sum()) for c in cats}
    tot = len(df)
    quota = {c: n * sizes[c] // tot for c in cats}
    rem = sorted(cats, key=lambda c: (-(n * sizes[c] % tot), c))
    for c in rem[: n - sum(quota.values())]:
        quota[c] += 1
    ids = []
    for c in cats:
        pool = sorted(df.question_id[df.category == c].tolist())
        ids += sorted(random.Random(f"{seed}-{c}").sample(pool, quota[c]))
    json.dump(
        dict(dataset=REPO, revision=REV, split="test", n=n, seed=seed, quota=quota, question_ids=ids),
        open(path, "w"),
        indent=1,
    )
    print("wrote task list", path)
    return ids, path


def load(n, seed):
    import pandas as pd

    fetch()
    ids, path = task_list(n, seed)
    df = pd.read_parquet(PARQUET).set_index("question_id")
    out = []
    for qid in ids:
        r = df.loc[qid]
        opts = list(r["options"])
        letters = LETTERS[: len(opts)]
        out.append(
            dict(
                id=int(qid),
                category=r["category"],
                src=r["src"],
                gold=r["answer"],
                letters=letters,
                prompt=PROMPT.format(
                    letters=letters,
                    q=r["question"].strip(),
                    opts="\n".join(f"{l}) {str(o).strip()}" for l, o in zip(letters, opts)),
                ),
            )
        )
    return out, path


def extract(text, letters=LETTERS):
    if not text:
        return None
    L = f"[{letters}]"
    m = re.findall(rf"answer\s*[:：]\s*\**\s*\(?\\?(?:boxed\{{)?(?:\\text\{{)?({L})\b", text, re.I)
    if m:
        return m[-1].upper()
    m = re.findall(rf"answer is\s*\**\s*\(?({L})\b", text)
    if m:
        return m[-1]
    m = re.findall(rf"\\boxed\{{\(?({L})\)?\}}", text)
    return m[-1] if m else None


def main():
    ap = argparse.ArgumentParser()
    sampling_args(ap, max_tokens=32768, concurrency=16)
    ap.add_argument("--n", type=int, default=800, help="subset size (stratified by category); 12032 = full test split")
    ap.add_argument("--seed", type=int, default=2026)
    ap.add_argument("--eval-name", default=None)
    a = ap.parse_args()
    name = a.eval_name or f"mmlupro{a.n}"
    qs, task_path = load(a.n, a.seed)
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
        rec = dict(id=q["id"], category=q["category"], src=q["src"], gold=q["gold"])
        rec.update(chat_call(cl, a, [{"role": "user", "content": q["prompt"]}]))
        rec["wall"] = time.time() - t0
        rec["pred"] = extract(rec["content"], q["letters"])
        rec["correct"] = rec["pred"] == q["gold"]
        with lock:
            log.write(json.dumps(rec) + "\n")
            log.flush()
            print(
                f"{rec['id']} {rec['category'][:12]} pred={rec['pred']} gold={q['gold']} fin={rec['finish']} "
                f"tok={rec['completion_tokens']} {rec['wall']:.0f}s",
                flush=True,
            )
        return rec

    t0 = time.time()
    with ThreadPoolExecutor(a.concurrency) as ex:
        recs = list(ex.map(one, qs))
    wall = time.time() - t0
    k = sum(r["correct"] for r in recs)
    n = len(recs)
    lo, hi = wilson(k, n)
    by = {}
    for r in recs:
        b = by.setdefault(f"category:{r['category']}", [0, 0])
        b[0] += r["correct"]
        b[1] += 1
    res = dict(
        eval=name,
        score=100 * k / n,
        correct=k,
        n=n,
        ci95=[lo, hi],
        ci_method="wilson",
        card_reference=77.2,
        wall_seconds=wall,
        **token_stats(recs),
        no_answer=sum(r["pred"] is None for r in recs),
        by_group={
            k_: dict(correct=v[0], n=v[1], score=100 * v[0] / v[1], ci95=list(wilson(v[0], v[1])))
            for k_, v in sorted(by.items())
        },
        setup=dict(
            base_url=a.base_url,
            model=a.model,
            thinking=a.thinking,
            max_tokens=a.max_tokens,
            sampling=dict(temperature=a.temperature, top_p=a.top_p, top_k=a.top_k),
            concurrency=a.concurrency,
            dataset=dict(id=REPO, revision=REV, split="test", full_size=12032),
            subset=dict(n=a.n, seed=a.seed, method="stratified by category, proportional", task_list=task_path),
            prompt="0-shot CoT, options as 'X) text' with the question's own letters (3-10 options), last line "
            "'Answer: $LETTER'; extraction = last 'Answer: X' in the content (thinking split off), "
            "fallbacks 'answer is X' and \\boxed{X}",
            replies=tag + ".replies.jsonl",
            resumed=len(done),
        ),
    )
    write_result(tag + ".json", res)
    print(json.dumps({k_: res[k_] for k_ in ("score", "ci95", "n", "wall_seconds", "hit_cap", "no_answer")}))


if __name__ == "__main__":
    main()
