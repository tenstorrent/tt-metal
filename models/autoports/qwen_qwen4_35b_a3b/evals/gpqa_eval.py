#!/usr/bin/env python3
"""GPQA Diamond against an OpenAI-compatible endpoint (streaming chat completions).

Task list: --tasks gpqa10 (tasks.json) | gpqa198 (all 198 rows).
Defaults follow the Qwen4 card: thinking mode, reasoning_effort=high, preserve_thinking, temperature 1.0,
top_p 0.95, top_k 20, min_p 0, presence_penalty 0, repetition_penalty 1; max new tokens 262144 reasoning +
131072 final = 393216 (clamped to the server's max_model_len minus prompt). The card gives no GPQA prompt or
harness; the prompt is the common simple-evals style multiple-choice prompt (see PROMPT), options shuffled with a
fixed per-question seed. Every reply is saved (full text, reasoning, response id, usage, finish reason, TTFT,
tokens/s). Flags are pinned in <out>/flags.json.
"""
import argparse
import asyncio
import collections
import csv
import json
import os
import random
import re
import statistics
import sys
import time

import httpx

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from tasks_util import load_tasks, pin, wilson

CSV = "/home/ubuntu/bringup/evals/data/gpqa_diamond.csv"
PROMPT = (
    "Answer the following multiple choice question. The last line of your response should be of the "
    "following format: 'Answer: $LETTER' (without quotes) where LETTER is one of ABCD. Think step by step "
    "before answering.\n\n{question}\n\nA) {A}\nB) {B}\nC) {C}\nD) {D}"
)
LEVELS = [
    "Easy undergraduate level",
    "Hard undergraduate level",
    "Hard graduate level",
    "Post-graduate level or harder",
]


def level_of(row):
    r = []
    for k in ("Question Difficulty_EV_1", "Question Difficulty_EV_2"):
        v = row.get(k) or ""
        for i, name in enumerate(LEVELS):
            if v.startswith(name.split(" level")[0]):
                r.append(i)
    if not r:
        return "unrated"
    return LEVELS[round(sum(r) / len(r))]  # python round(): half to even, reproduces tasks.json levels


def load_rows(tasks):
    with open(CSV, newline="", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    sel = range(len(rows))
    if tasks == "gpqa10":
        sel = [x["row"] for x in load_tasks()["gpqa"]["gpqa10"]]
        for x, i in zip(load_tasks()["gpqa"]["gpqa10"], sel):
            assert rows[i]["Record ID"] == x["record_id"], "dataset rows differ from tasks.json"
    out = []
    for i in sel:
        r = rows[i]
        rng = random.Random("gpqa-%s" % r["Record ID"])
        opts = [(r["Correct Answer"], True)] + [(r["Incorrect Answer %d" % k], False) for k in (1, 2, 3)]
        rng.shuffle(opts)
        gold = "ABCD"[[o[1] for o in opts].index(True)]
        out.append(
            dict(
                row=i,
                record_id=r["Record ID"],
                domain=r["High-level domain"],
                level=level_of(r),
                gold=gold,
                options=[o[0] for o in opts],
                prompt=PROMPT.format(question=r["Question"].strip(), **dict(zip("ABCD", [o[0].strip() for o in opts]))),
            )
        )
    return out


_PATS = [
    r"\\boxed\{\s*\(?([ABCD])\)?\s*\}",
    r"(?i:\banswer)\s*(?:(?i:is)|:)?\s*[:\-]?\s*\**\s*\(?\\?(?:text\{)?(?:(?i:option|choice)\s+)?([ABCD])\b",
    r"(?i:(?:final|correct)\s+(?:answer|choice|option))\s*(?:(?i:is)|:)?\s*\**\s*\(?([ABCD])\b",
    r"(?i:\boption)\s+\(?([ABCD])\)?\s+(?i:is\s+(?:correct|the answer))",
]


def extract(text, options=None):
    """Return (letter|None, how). Looks at the final answer text only; last match wins."""
    if not text:
        return None, "empty"
    tail = text.strip()
    for n, p in enumerate(_PATS):
        m = re.findall(p, tail)
        if m:
            return m[-1].upper(), "pat%d" % n
    m = re.findall(r"(?m)^\W*\(?([ABCD])\)?[\.\):]?\W*$", tail)  # a line that is only a letter
    if m:
        return m[-1], "lone_letter"
    if options:  # a reply that ends by quoting one option's text
        last = tail[-300:].lower()
        hits = [("ABCD"[i], last.rfind(o.strip().lower())) for i, o in enumerate(options) if len(o.strip()) > 3]
        hits = [h for h in hits if h[1] >= 0]
        if hits:
            return max(hits, key=lambda h: h[1])[0], "option_text"
    return None, "none"


async def one(client, a, t, sem, outf, models_len):
    async with sem:
        body = {
            "model": a.model,
            "messages": [{"role": "user", "content": t["prompt"]}],
            "stream": True,
            "stream_options": {"include_usage": True, "continuous_usage_stats": False},
            "temperature": a.temperature,
            "top_p": a.top_p,
            "top_k": a.top_k,
            "min_p": a.min_p,
            "presence_penalty": a.presence_penalty,
            "repetition_penalty": a.repetition_penalty,
            "max_tokens": a.max_tokens,
            "chat_template_kwargs": {"reasoning_effort": a.reasoning_effort, "preserve_thinking": a.preserve_thinking},
        }
        if a.seed is not None:
            body["seed"] = a.seed
        body.update(json.loads(a.extra_body or "{}"))
        for attempt in range(a.retries + 1):
            t0 = time.time()
            ttft = None
            txt = []
            rsn = []
            usage = None
            fin = None
            rid = None
            err = None
            nchunks = 0
            try:
                async with client.stream(
                    "POST",
                    a.base_url.rstrip("/") + "/chat/completions",
                    json=body,
                    headers={"Authorization": "Bearer " + a.api_key},
                ) as r:
                    if r.status_code != 200:
                        raise RuntimeError(
                            "HTTP %d %s" % (r.status_code, (await r.aread())[:500].decode("utf8", "replace"))
                        )
                    async for line in r.aiter_lines():
                        if not line.startswith("data:"):
                            continue
                        d = line[5:].strip()
                        if d == "[DONE]":
                            break
                        j = json.loads(d)
                        rid = j.get("id", rid)
                        if j.get("usage"):
                            usage = j["usage"]
                        for c in j.get("choices", []):
                            dl = c.get("delta", {})
                            rc = dl.get("reasoning_content") or dl.get("reasoning")
                            if rc:
                                rsn.append(rc)
                            if dl.get("content"):
                                txt.append(dl["content"])
                            if (rc or dl.get("content")) and ttft is None:
                                ttft = time.time() - t0
                            nchunks += 1
                            if c.get("finish_reason"):
                                fin = c["finish_reason"]
                if fin is None:
                    raise RuntimeError("stream ended without finish_reason")
                break
            except Exception as e:  # noqa
                err = repr(e)
                if attempt < a.retries:
                    await asyncio.sleep(min(60, 5 * (attempt + 1)))
        dt = time.time() - t0
        content = "".join(txt)
        reasoning = "".join(rsn)
        letter, how = extract(content, t["options"])
        if letter is None and fin == "stop" and not content and reasoning:
            letter, how = extract(reasoning[-2000:], t["options"])
            how = "reasoning_only:" + how
        ct = (usage or {}).get("completion_tokens")
        rec = dict(
            record_id=t["record_id"],
            row=t["row"],
            level=t["level"],
            domain=t["domain"],
            gold=t["gold"],
            pred=letter,
            how=how,
            correct=(letter == t["gold"]),
            response_id=rid,
            finish_reason=fin,
            error=err,
            usage=usage,
            ttft_s=ttft,
            total_s=dt,
            decode_tok_s=(ct / (dt - ttft)) if ct and ttft and dt > ttft else None,
            content=content,
            reasoning=reasoning,
            prompt=t["prompt"],
            options=t["options"],
        )
        outf.write(json.dumps(rec) + "\n")
        outf.flush()
        print(
            "[%s] gold=%s pred=%s fin=%s toks=%s %.0fs" % (t["record_id"], t["gold"], letter, fin, ct, dt), flush=True
        )
        return rec


def summarize(recs, out):
    def block(rs):
        k = sum(r["correct"] for r in rs)
        n = len(rs)
        lo, hi = wilson(k, n)
        return dict(n=n, correct=k, acc=100 * k / n if n else None, ci95=[100 * lo, 100 * hi])

    s = dict(overall=block(recs))
    for key in ("level", "domain"):
        g = collections.defaultdict(list)
        for r in recs:
            g[r[key]].append(r)
        s["by_" + key] = {k: block(v) for k, v in sorted(g.items())}
    s["finish_reasons"] = dict(collections.Counter(r["finish_reason"] for r in recs))
    s["no_answer_extracted"] = sum(r["pred"] is None for r in recs)
    s["errors"] = sum(bool(r["error"]) for r in recs)
    ct = [r["usage"]["completion_tokens"] for r in recs if r.get("usage")]
    if ct:
        s["completion_tokens"] = dict(total=sum(ct), median=statistics.median(ct), max=max(ct))
    tt = [r["ttft_s"] for r in recs if r["ttft_s"] is not None]
    ts = [r["decode_tok_s"] for r in recs if r["decode_tok_s"]]
    if tt:
        s["ttft_s_median"] = statistics.median(tt)
    if ts:
        s["per_request_decode_tok_s_median"] = statistics.median(ts)
    s["wall_s"] = max(r["total_s"] for r in recs) if recs else 0
    json.dump(s, open(os.path.join(out, "summary.json"), "w"), indent=2)
    print(json.dumps(s, indent=2))
    return s


async def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tasks", choices=["gpqa10", "gpqa198"], required=True)
    ap.add_argument("--base-url", default="http://127.0.0.1:8000/v1")
    ap.add_argument("--model", required=True)
    ap.add_argument("--api-key", default="EMPTY")
    ap.add_argument("--out", required=True, help="result dir, e.g. /home/ubuntu/bringup/evals/results/gpqa10_<tag>")
    ap.add_argument("--concurrency", type=int, default=8)
    ap.add_argument("--max-tokens", type=int, default=262144 + 131072)
    ap.add_argument("--temperature", type=float, default=1.0)
    ap.add_argument("--top-p", type=float, default=0.95)
    ap.add_argument("--top-k", type=int, default=20)
    ap.add_argument("--min-p", type=float, default=0.0)
    ap.add_argument("--presence-penalty", type=float, default=0.0)
    ap.add_argument("--repetition-penalty", type=float, default=1.0)
    ap.add_argument("--reasoning-effort", default="high")
    ap.add_argument("--preserve-thinking", type=lambda s: s.lower() != "false", default=True)
    ap.add_argument("--seed", type=int, default=None)
    ap.add_argument("--repeats", type=int, default=1, help="samples per question (each scored separately)")
    ap.add_argument("--retries", type=int, default=2)
    ap.add_argument("--timeout", type=float, default=6 * 3600)
    ap.add_argument("--extra-body", default="", help="JSON merged into the request body")
    ap.add_argument("--resume", action="store_true")
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument(
        "--records", default="", help="comma-separated Record IDs: run only these (e.g. rerun of answers cut at a cap)"
    )
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    tasks = load_rows(a.tasks)
    if a.limit:
        tasks = tasks[: a.limit]
    if a.records:
        want = [x for x in a.records.split(",") if x]
        tasks = [t for t in tasks if t["record_id"] in want]
        missing = set(want) - {t["record_id"] for t in tasks}
        assert not missing, f"--records not in {a.tasks}: {sorted(missing)}"
    # clamp max_tokens to the server's context
    mlen = None
    try:
        r = httpx.get(
            a.base_url.rstrip("/") + "/models", headers={"Authorization": "Bearer " + a.api_key}, timeout=30
        ).json()
        mlen = r["data"][0].get("max_model_len")
    except Exception:
        pass
    eff_max = a.max_tokens
    if mlen:
        eff_max = min(a.max_tokens, mlen - 1000)  # prompts are about 300-600 tokens
    a.max_tokens = eff_max
    pin(
        os.path.join(a.out, "flags.json"),
        vars(a),
        dict(
            server_max_model_len=mlen,
            prompt_template=PROMPT,
            dataset=CSV,
            dataset_sha256=__import__("hashlib").sha256(open(CSV, "rb").read()).hexdigest(),
            dataset_source="HF Wanfq/gpqa gpqa_diamond.csv (public copy of Idavidrein/gpqa; Record IDs verified against tasks.json)",
        ),
    )
    path = os.path.join(a.out, "replies.jsonl")
    done = collections.Counter()
    recs = []
    if a.resume and os.path.exists(path):
        for l in open(path):
            r = json.loads(l)
            if not r["error"]:
                done[r["record_id"]] += 1
                recs.append(r)
    work = [t for t in tasks for _ in range(a.repeats - done[t["record_id"]])]
    sem = asyncio.Semaphore(a.concurrency)
    t0 = time.time()
    async with httpx.AsyncClient(
        timeout=httpx.Timeout(a.timeout, connect=60), limits=httpx.Limits(max_connections=a.concurrency + 4)
    ) as c:
        with open(path, "a") as f:
            recs += await asyncio.gather(*[one(c, a, t, sem, f, mlen) for t in work])
    recs = [r for r in recs]
    s = summarize(recs, a.out)
    s["eval_wall_s"] = time.time() - t0
    json.dump(s, open(os.path.join(a.out, "summary.json"), "w"), indent=2)


if __name__ == "__main__":
    asyncio.run(main())
