#!/usr/bin/env python
"""GPQA Diamond runner against an OpenAI-compatible chat endpoint.
python gpqa.py --base-url http://host:8000/v1 --model NAME --set gpqa10|gpqa198 [--concurrency 16]
Choices are shuffled with a fixed per-question seed (same order for every run). Thinking on by default
(chat_template_kwargs enable_thinking=true), card sampling t=1.0 top_p=0.95 top_k=64.
"""
import argparse
import csv
import json
import os
import random
import re
import threading
import time
from concurrent.futures import ThreadPoolExecutor

from common import *
from openai import OpenAI

PROMPT = (
    "Answer the following multiple choice question. The last line of your response should be of the "
    "following format: 'Answer: $LETTER' (without quotes) where LETTER is one of ABCD. Think step by step "
    "before answering.\n\n{q}\n\nA) {A}\nB) {B}\nC) {C}\nD) {D}"
)


def load(which):
    rows = list(csv.DictReader(open(f"{DATA}/data/gpqa/gpqa_diamond.csv", encoding="utf-8")))
    if which == "gpqa198":
        idx = list(range(len(rows)))
    else:
        t = json.load(open(TASKS))["gpqa"]["gpqa10"]
        idx = [x["row"] for x in t]
        for x in t:
            assert rows[x["row"]]["Record ID"] == x["record_id"], x
    out = []
    for i in idx:
        r = rows[i]
        opts = [r["Correct Answer"], r["Incorrect Answer 1"], r["Incorrect Answer 2"], r["Incorrect Answer 3"]]
        order = list(range(4))
        random.Random(1000 + i).shuffle(order)
        ch = [opts[j] for j in order]
        gold = "ABCD"[order.index(0)]
        lvl = r["Question Difficulty_EV_1"] or "?"
        out.append(
            dict(
                row=i,
                id=r["Record ID"],
                domain=r["High-level domain"],
                level=lvl,
                gold=gold,
                prompt=PROMPT.format(q=r["Question"].strip(), A=ch[0], B=ch[1], C=ch[2], D=ch[3]),
            )
        )
    return out


def extract(text):
    if text is None:
        return None
    if "<channel|>" in text:
        text = text.split("<channel|>")[-1]
    m = re.findall(r"answer\s*[:：]\s*\**\s*\(?\\?(?:boxed\{)?([ABCD])\b", text, re.I)
    if m:
        return m[-1].upper()
    m = re.findall(r"\\boxed\{\(?([ABCD])\)?\}", text)
    return m[-1] if m else None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--base-url", required=True)
    ap.add_argument("--model", required=True)
    ap.add_argument("--set", default="gpqa10", choices=["gpqa10", "gpqa198"])
    ap.add_argument("--concurrency", type=int, default=16)
    ap.add_argument("--max-tokens", type=int, default=32768)
    ap.add_argument("--thinking", default="on", choices=["on", "off"])
    ap.add_argument("--temperature", type=float, default=1.0)
    ap.add_argument("--top-p", type=float, default=0.95)
    ap.add_argument("--top-k", type=int, default=64)
    ap.add_argument("--out", default=None)
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--timeout", type=float, default=7200)
    a = ap.parse_args()
    qs = load(a.set)[: a.limit]
    tag = a.out or f"{DATA}/results/{a.set}_{time.strftime('%Y%m%dT%H%M%S')}"
    os.makedirs(os.path.dirname(tag), exist_ok=True)
    log = open(tag + ".replies.jsonl", "a")
    lock = threading.Lock()
    cl = OpenAI(base_url=a.base_url, api_key=os.environ.get("OPENAI_API_KEY", "x"), timeout=a.timeout, max_retries=0)
    extra = dict(top_k=a.top_k)
    extra["chat_template_kwargs"] = {"enable_thinking": a.thinking == "on"}

    def one(q):
        t0 = time.time()
        err = None
        r = None
        for att in range(3):
            try:
                r = cl.chat.completions.create(
                    model=a.model,
                    messages=[{"role": "user", "content": q["prompt"]}],
                    temperature=a.temperature,
                    top_p=a.top_p,
                    max_tokens=a.max_tokens,
                    extra_body=extra,
                )
                break
            except Exception as e:
                err = repr(e)
                time.sleep(5)
        rec = dict(
            id=q["id"], row=q["row"], gold=q["gold"], domain=q["domain"], level=q["level"], wall=time.time() - t0
        )
        if r is None:
            rec.update(error=err, pred=None, finish=None, completion_tokens=0, prompt_tokens=0)
        else:
            m = r.choices[0].message
            content = m.content or ""
            reasoning = (
                getattr(m, "reasoning_content", None)
                or getattr(m, "reasoning", None)
                or (m.model_extra or {}).get("reasoning_content")
                or (m.model_extra or {}).get("reasoning")
            )
            rec.update(
                resp_id=r.id,
                finish=r.choices[0].finish_reason,
                pred=extract(content),
                completion_tokens=r.usage.completion_tokens,
                prompt_tokens=r.usage.prompt_tokens,
                content=content,
                reasoning=reasoning,
            )
        rec["correct"] = rec["pred"] == q["gold"]
        with lock:
            log.write(json.dumps(rec) + "\n")
            log.flush()
            print(
                f"{rec['id']} {rec['level'][:12]} pred={rec['pred']} gold={q['gold']} fin={rec['finish']} tok={rec['completion_tokens']} {rec['wall']:.0f}s",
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
    for key in ("level", "domain"):
        for r in recs:
            b = by.setdefault(f"{key}:{r[key]}", [0, 0])
            b[0] += r["correct"]
            b[1] += 1
    toks = sorted(r["completion_tokens"] for r in recs)
    res = dict(
        eval=a.set,
        score=100 * k / n,
        correct=k,
        n=n,
        ci95=[lo, hi],
        ci_method="wilson",
        card_reference=78.8 if a.set == "gpqa198" else None,
        wall_seconds=wall,
        completion_tokens=sum(toks),
        prompt_tokens=sum(r["prompt_tokens"] for r in recs),
        tokens_median=toks[n // 2],
        tokens_p90=toks[int(n * 0.9) - 1 if n > 1 else 0],
        tokens_max=toks[-1],
        no_answer=sum(r["pred"] is None for r in recs),
        hit_cap=sum(r["finish"] == "length" for r in recs),
        errors=sum("error" in r for r in recs),
        by_group={k_: dict(correct=v[0], n=v[1], score=100 * v[0] / v[1]) for k_, v in by.items()},
        setup=dict(
            base_url=a.base_url,
            model=a.model,
            thinking=a.thinking,
            max_tokens=a.max_tokens,
            sampling=dict(temperature=a.temperature, top_p=a.top_p, top_k=a.top_k),
            concurrency=a.concurrency,
            prompt="GPQA 0-shot CoT 'Answer: X' (simple-evals style), choices shuffled seed 1000+row",
            replies=tag + ".replies.jsonl",
        ),
    )
    write_result(tag + ".json", res)
    print(json.dumps({k_: res[k_] for k_ in ("score", "ci95", "n", "wall_seconds", "hit_cap", "no_answer")}))


if __name__ == "__main__":
    main()
