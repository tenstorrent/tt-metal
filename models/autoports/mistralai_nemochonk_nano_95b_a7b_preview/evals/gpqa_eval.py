#!/usr/bin/env python3
"""GPQA Diamond against an OpenAI-compatible endpoint, in the card's setup.

  python gpqa_eval.py --base-url http://localhost:8000/v1 --model mistralai/NemoChonk-Nano-95B-A7B-Preview \
      --set gpqa10 --effort max --concurrency 10 --out /home/ttuser/bringup-nemochonk-claude/evaldata/runs/gpqa10-a

Every reply (reasoning, content, usage, finish_reason, timings) goes to <out>/replies.jsonl as it arrives;
<out>/result.json holds the score with a 95% Wilson interval, per level and domain, token totals and wall time.
Prompt: Artificial Analysis style (answer on the last line as "Answer: X"), options shuffled with a fixed seed.
"""
import argparse, asyncio, csv, json, random, re, sys, time
from collections import defaultdict
from pathlib import Path

from openai import AsyncOpenAI

sys.path.insert(0, str(Path(__file__).parent))
from common import CARD_SAMPLING, DATA, fmt_score, git_info, tasks, utc, wilson

PROMPT = ("Answer the following multiple choice question. The last line of your response should be in the "
          "following format: 'Answer: A/B/C/D' (e.g. 'Answer: A').\n\n{q}\n\nA) {a}\nB) {b}\nC) {c}\nD) {d}")
ANS_RE = re.compile(r"(?i)\banswer\s*[:：]\s*\**\s*\$?\\?\(?\s*\\?(?:text\{)?\s*([ABCD])\b")
BOXED_RE = re.compile(r"\\boxed\{\s*(?:\\text\{)?\s*\(?([ABCD])\)?")


def load_questions(which):
    rows = list(csv.DictReader(open(DATA / "gpqa_diamond.csv", newline="", encoding="utf-8")))
    assert len(rows) == 198
    t = tasks()["gpqa"]
    if which == "gpqa198":
        sel = list(range(198))
    elif which == "gpqa10":
        sel = [x["row"] for x in t["gpqa10"]]
        for x in t["gpqa10"]:
            assert rows[x["row"]]["Record ID"] == x["record_id"], "gpqa_diamond.csv differs from tasks.json"
    else:
        sel = [int(x) for x in which.split(",")]
    return rows, sel


def build(row, rownum, seed):
    opts = [row["Correct Answer"], row["Incorrect Answer 1"], row["Incorrect Answer 2"], row["Incorrect Answer 3"]]
    order = list(range(4))
    random.Random(f"{seed}-{rownum}").shuffle(order)
    shuffled = [opts[i] for i in order]
    gold = "ABCD"[order.index(0)]
    prompt = PROMPT.format(q=row["Question"].strip(), a=shuffled[0].strip(), b=shuffled[1].strip(),
                           c=shuffled[2].strip(), d=shuffled[3].strip())
    return prompt, gold


def extract(text):
    if not text:
        return None
    m = ANS_RE.findall(text)
    if m:
        return m[-1].upper()
    m = BOXED_RE.findall(text)
    if m:
        return m[-1].upper()
    m = re.findall(r"(?i)answer is\s*\**\s*\(?([ABCD])\b", text)
    return m[-1].upper() if m else None


async def one(client, args, row, rownum, sem, logf, lock):
    prompt, gold = build(row, rownum, args.seed)
    kw = dict(model=args.model, messages=[{"role": "user", "content": prompt}], stream=True,
              stream_options={"include_usage": True}, temperature=args.temperature, top_p=args.top_p,
              extra_body={"min_p": args.min_p})
    if args.max_tokens:
        kw["max_tokens"] = args.max_tokens
    if args.effort != "none":
        kw["reasoning_effort"] = args.effort
    if args.seed_sampling is not None:
        kw["seed"] = args.seed_sampling + rownum
    rec = dict(row=rownum, record_id=row["Record ID"], domain=row["High-level domain"], gold=gold, prompt=prompt)
    rec["ev_levels"] = [row.get("Question Difficulty_EV_1", ""), row.get("Question Difficulty_EV_2", "")]
    reasoning, content, usage, finish, rid = [], [], None, None, None
    err = None
    t0 = time.time(); ttft = None; nchunk = 0
    async with sem:
        t0 = time.time()
        for attempt in range(args.retries + 1):
            reasoning, content, usage, finish, rid, err, nchunk, ttft = [], [], None, None, None, None, 0, None
            try:
                stream = await client.chat.completions.create(**kw)
                async for ch in stream:
                    rid = ch.id
                    if ch.usage:
                        usage = ch.usage.model_dump()
                    if not ch.choices:
                        continue
                    d = ch.choices[0].delta
                    r = getattr(d, "reasoning", None) or getattr(d, "reasoning_content", None) or \
                        (d.model_extra or {}).get("reasoning") or (d.model_extra or {}).get("reasoning_content")
                    if r:
                        reasoning.append(r)
                    if d.content:
                        content.append(d.content)
                    if (r or d.content) and ttft is None:
                        ttft = time.time() - t0
                    nchunk += 1
                    if ch.choices[0].finish_reason:
                        finish = ch.choices[0].finish_reason
                break
            except Exception as e:  # noqa
                err = f"{type(e).__name__}: {e}"
                await asyncio.sleep(min(30, 2 ** attempt))
    content, reasoning = "".join(content), "".join(reasoning)
    pred = extract(content)
    src = "content"
    if pred is None and not content and reasoning and finish == "stop" and args.fallback_reasoning:
        pred, src = extract(reasoning[-2000:]), "reasoning_fallback"   # reasoning parser swallowed the answer
    rec.update(response_id=rid, reasoning=reasoning, content=content, usage=usage, finish_reason=finish,
               pred=pred, pred_source=src, correct=(pred == gold), error=err, chunks=nchunk, ttft_s=ttft,
               elapsed_s=time.time() - t0, finished_utc=utc())
    async with lock:
        logf.write(json.dumps(rec) + "\n"); logf.flush()
    print(f"[{rec['finished_utc']}] row {rownum} gold={gold} pred={pred} finish={finish} "
          f"out_tokens={(usage or {}).get('completion_tokens')} {rec['elapsed_s']:.0f}s {err or ''}", flush=True)
    return rec


async def main_async(args):
    rows, sel = load_questions(args.set)
    out = Path(args.out); out.mkdir(parents=True, exist_ok=True)
    cfg = dict(vars(args)); cfg.update(started_utc=utc(), eval_scripts_commit=git_info(), n_questions=len(sel))
    json.dump(cfg, open(out / "config.json", "w"), indent=2)
    done = {}
    rp = out / "replies.jsonl"
    if args.resume and rp.exists():
        for l in open(rp):
            r = json.loads(l)
            if not r["error"]:
                done[r["row"]] = r
    client = AsyncOpenAI(base_url=args.base_url, api_key=args.api_key, timeout=None, max_retries=0)
    sem, lock = asyncio.Semaphore(args.concurrency), asyncio.Lock()
    t0 = time.time()
    with open(rp, "a") as logf:
        todo = [i for i in sel if i not in done]
        res = await asyncio.gather(*[one(client, args, rows[i], i, sem, logf, lock) for i in todo])
    wall = time.time() - t0
    recs = list(done.values()) + list(res)
    return summarize(recs, args, wall, out)


def short_level(x):
    x = x.lower()
    for k, v in (("easy", "easy-ug"), ("hard undergrad", "hard-ug"), ("hard graduate", "hard-grad"), ("post", "post-grad")):
        if x.startswith(k):
            return v
    return "unrated"


def summarize(recs, args, wall, out):
    n = len(recs); k = sum(r["correct"] for r in recs)
    by = defaultdict(lambda: [0, 0]); dom = defaultdict(lambda: [0, 0])
    for r in recs:
        lv = [short_level(x) for x in r["ev_levels"]]
        lvl = lv[0] if len(set(lv)) == 1 else "mixed " + "+".join(sorted(lv))
        for d, key in ((by, lvl), (dom, r["domain"])):
            d[key][0] += r["correct"]; d[key][1] += 1
    toks = [(r["usage"] or {}).get("completion_tokens") or 0 for r in recs]
    res = dict(set=args.set, effort=args.effort, n=n, correct=k, accuracy=k / max(n, 1),
               ci95=wilson(k, n), summary=fmt_score(k, n),
               by_level={a: fmt_score(*b) for a, b in by.items()}, by_domain={a: fmt_score(*b) for a, b in dom.items()},
               no_answer=sum(r["pred"] is None for r in recs),
               finish_reasons={f: sum(r["finish_reason"] == f for r in recs) for f in {r["finish_reason"] for r in recs}},
               errors=sum(bool(r["error"]) for r in recs),
               completion_tokens_total=sum(toks), completion_tokens_median=sorted(toks)[len(toks) // 2] if toks else 0,
               completion_tokens_max=max(toks) if toks else 0,
               prompt_tokens_total=sum((r["usage"] or {}).get("prompt_tokens") or 0 for r in recs),
               wall_s=wall, wall_h=wall / 3600, aggregate_tok_per_s=sum(toks) / wall if wall else 0,
               finished_utc=utc())
    json.dump(res, open(out / "result.json", "w"), indent=2)
    print(json.dumps(res, indent=2))
    return res


def parse():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--base-url", required=True); p.add_argument("--model", required=True)
    p.add_argument("--api-key", default="EMPTY")
    p.add_argument("--set", default="gpqa10", help="gpqa10 | gpqa198 | comma list of 0-based rows")
    p.add_argument("--effort", default="max", choices=["low", "high", "max", "none"],
                   help="reasoning_effort; AA's card numbers are at max (card default is high)")
    p.add_argument("--temperature", type=float, default=CARD_SAMPLING["temperature"])
    p.add_argument("--top-p", type=float, default=CARD_SAMPLING["top_p"])
    p.add_argument("--min-p", type=float, default=CARD_SAMPLING["min_p"])
    p.add_argument("--max-tokens", type=int, default=131072,
                   help="output cap; the card names none, AA-style runs use ~128K. 0 = server default")
    p.add_argument("--concurrency", type=int, default=16)
    p.add_argument("--seed", default="gpqa-20261202", help="option-shuffle seed (fixed for all runs)")
    p.add_argument("--seed-sampling", type=int, default=None, help="per-request sampling seed base (off by default)")
    p.add_argument("--retries", type=int, default=2)
    p.add_argument("--fallback-reasoning", action="store_true")
    p.add_argument("--resume", action="store_true", help="skip rows already answered in <out>/replies.jsonl")
    p.add_argument("--out", required=True)
    return p.parse_args()


if __name__ == "__main__":
    asyncio.run(main_async(parse()))
