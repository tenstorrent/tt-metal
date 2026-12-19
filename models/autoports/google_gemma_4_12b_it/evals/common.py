import json
import math
import os

TASKS = "/home/ttuser/bringup-gemma4-12b-p300/runs/gemma4-12b-p300/kit/skills/evals/tasks.json"
DATA = "/home/ttuser/bringup-gemma4-12b-p300/evals"
CARD_SAMPLING = dict(temperature=1.0, top_p=0.95, top_k=64)


def wilson(k, n, z=1.96):
    if n == 0:
        return (0.0, 0.0)
    p = k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return (100 * (c - h), 100 * (c + h))


def write_result(path, d):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    json.dump(d, open(path, "w"), indent=2)
    print("wrote", path)


def chat_call(cl, a, messages, retries=3):
    """One chat completion in the card setup (sampling and thinking from the runner args a). Returns the reply record
    fields shared by the runners: resp_id, finish, content (final answer, thinking split off), reasoning, token counts,
    or error after `retries` failed attempts."""
    import time

    extra = dict(top_k=a.top_k, chat_template_kwargs={"enable_thinking": a.thinking == "on"})
    err = None
    for _ in range(retries):
        try:
            r = cl.chat.completions.create(
                model=a.model,
                messages=messages,
                temperature=a.temperature,
                top_p=a.top_p,
                max_tokens=a.max_tokens,
                extra_body=extra,
            )
            break
        except Exception as e:
            err = repr(e)
            time.sleep(5)
    else:
        return dict(error=err, finish=None, completion_tokens=0, prompt_tokens=0, content=None, reasoning=None)
    m = r.choices[0].message
    content = m.content or ""
    if "<channel|>" in content:  # no reasoning parser on the server: drop the thought block ourselves
        content = content.split("<channel|>")[-1]
    reasoning = (
        getattr(m, "reasoning_content", None)
        or getattr(m, "reasoning", None)
        or (m.model_extra or {}).get("reasoning_content")
        or (m.model_extra or {}).get("reasoning")
    )
    return dict(
        resp_id=r.id,
        finish=r.choices[0].finish_reason,
        completion_tokens=r.usage.completion_tokens if r.usage else 0,
        prompt_tokens=r.usage.prompt_tokens if r.usage else 0,
        content=content,
        reasoning=reasoning,
    )


def sampling_args(ap, max_tokens=32768, concurrency=16):
    """The card setup flags shared by the runners (same names and defaults as gpqa.py)."""
    ap.add_argument("--base-url", required=True)
    ap.add_argument("--model", required=True)
    ap.add_argument("--concurrency", type=int, default=concurrency)
    ap.add_argument("--max-tokens", type=int, default=max_tokens)
    ap.add_argument("--thinking", default="on", choices=["on", "off"])
    ap.add_argument("--temperature", type=float, default=CARD_SAMPLING["temperature"])
    ap.add_argument("--top-p", type=float, default=CARD_SAMPLING["top_p"])
    ap.add_argument("--top-k", type=int, default=CARD_SAMPLING["top_k"])
    ap.add_argument("--out", default=None, help="result path without extension (default results/<eval>_<ts>)")
    ap.add_argument("--resume", action="store_true", help="with --out: keep the replies already in <out>.replies.jsonl")
    ap.add_argument("--timeout", type=float, default=7200)


def done_replies(path, key):
    """Replies already logged without error (for --resume), keyed by key(rec)."""
    if not os.path.exists(path):
        return {}
    out = {}
    for line in open(path):
        d = json.loads(line)
        if "error" not in d:
            out[key(d)] = d
    return out


def token_stats(recs):
    toks = sorted(r["completion_tokens"] for r in recs)
    n = len(toks)
    return dict(
        completion_tokens=sum(toks),
        prompt_tokens=sum(r["prompt_tokens"] for r in recs),
        tokens_mean=sum(toks) / n if n else 0,
        tokens_median=toks[n // 2] if n else 0,
        tokens_p90=toks[int(n * 0.9) - 1 if n > 1 else 0] if n else 0,
        tokens_max=toks[-1] if n else 0,
        hit_cap=sum(r["finish"] == "length" for r in recs),
        errors=sum("error" in r for r in recs),
    )


def bootstrap_ci(values, groups=None, reps=10000, seed=0):
    """95% percentile bootstrap of the mean (x100). With groups, resample whole groups (problem-level clusters)."""
    import random

    rng = random.Random(seed)
    if groups is None:
        groups = [[v] for v in values]
    k = len(groups)
    if k == 0:
        return (0.0, 0.0)
    ms = []
    for _ in range(reps):
        s = c = 0
        for _ in range(k):
            g = groups[rng.randrange(k)]
            s += sum(g)
            c += len(g)
        ms.append(100 * s / c)
    ms.sort()
    return (ms[int(0.025 * reps)], ms[int(0.975 * reps) - 1])
