#!/usr/bin/env python3
"""GPQA runner (gpqa10 = tasks.json list, gpqa198 = GPQA Diamond in full) against an OpenAI-compatible server.

Card setup: thinking mode (reasoning_effort high, preserve_thinking), temperature 1.0, top_p 0.95, top_k 20,
min_p 0, presence_penalty 0. Every request/response goes to <out>/replies.jsonl; results are resumable.
"""
import argparse
import collections
import concurrent.futures as cf
import hashlib
import json
import random
import re
import time
from datetime import datetime, timezone
from pathlib import Path

import common as C

LEVELS = {"easy": 1, "hard undergraduate": 2, "hard graduate": 3, "post-graduate": 4}
LEVEL_NAMES = {
    1: "Easy undergraduate level",
    2: "Hard undergraduate level",
    3: "Hard graduate level",
    4: "Post-graduate level",
}

PROMPT = (
    "Answer the following multiple choice question. The last line of your response should be of the "
    "following format: 'Answer: $LETTER' (without quotes) where LETTER is one of ABCD. "
    "Think step by step before answering.\n\n{question}\n\nA) {A}\nB) {B}\nC) {C}\nD) {D}"
)


def rating(s):
    if not isinstance(s, str):
        return None
    s = s.lower()
    for k, v in LEVELS.items():
        if (
            s.startswith(k)
            or (k == "easy" and "easy undergraduate" in s[:30])
            or (k == "post-graduate" and "post-graduate" in s[:30])
        ):
            return v
    return None


def load_questions(which):
    import pandas as pd
    from huggingface_hub import hf_hub_download

    C.setup_env()
    tasks = json.load(open(C.EVALS_DIR / "tasks.json"))["gpqa"]
    path = hf_hub_download("Idavidrein/gpqa", "gpqa_diamond.csv", repo_type="dataset", revision=tasks["revision"])
    df = pd.read_csv(path)
    rows = []
    for i, r in df.iterrows():
        a, b = rating(r["Question Difficulty_EV_1"]), rating(r["Question Difficulty_EV_2"])
        vals = [x for x in (a, b) if x]
        # mean of the available validator ratings on a 0-based scale, Python round() (half to even): reproduces the
        # kit's counts easy 52 / hard undergraduate 62 / hard graduate 82 / post-graduate 1 / unrated 1
        lvl = None if not vals else round(sum(v - 1 for v in vals) / len(vals)) + 1
        rows.append(
            dict(
                row=i,
                record_id=r["Record ID"],
                question=r["Question"].strip(),
                correct=str(r["Correct Answer"]).strip(),
                wrong=[str(r[f"Incorrect Answer {j}"]).strip() for j in (1, 2, 3)],
                level=LEVEL_NAMES.get(lvl, "unrated"),
                domain=r["High-level domain"],
            )
        )
    if which == "gpqa198":
        return rows
    ids = [t["record_id"] for t in tasks["gpqa10"]]
    by = {r["record_id"]: r for r in rows}
    out = []
    for t in tasks["gpqa10"]:
        r = by[t["record_id"]]
        assert r["row"] == t["row"], (r["row"], t)
        r["level"] = t["level"].strip()  # tasks.json label wins
        out.append(r)
    return out


def make_prompt(q):
    """Choices shuffled deterministically per question (same prompt on every run and resume)."""
    rnd = random.Random(int(hashlib.sha256(q["record_id"].encode()).hexdigest(), 16))
    opts = [q["correct"]] + q["wrong"]
    rnd.shuffle(opts)
    letter = "ABCD"[opts.index(q["correct"])]
    return PROMPT.format(question=q["question"], A=opts[0], B=opts[1], C=opts[2], D=opts[3]), letter


_PATTERNS = [
    re.compile(r"(?im)^[\s*_#>\-]*\**answer\**\s*[:：]\s*\**\s*\$?\\?\(?\\?(?:text\{|boxed\{)?\(?([ABCD])\b"),
    re.compile(r"(?i)answer\s*(?:is|:)\s*\**\s*\(?([ABCD])\)?\b"),
    re.compile(r"\\boxed\{\s*(?:\\text\{)?\(?([ABCD])\)?"),
]


def extract(text):
    """Letter from the final answer text (the reply content, not the thinking). The last match of the first
    pattern that matches wins; None if no answer line."""
    if not text:
        return None
    for p in _PATTERNS:
        m = p.findall(text)
        if m:
            return m[-1].upper()
    return None


def one(args, q, attempt, log):
    prompt, gold = make_prompt(q)
    body = C.build_body(
        args.model,
        [{"role": "user", "content": prompt}],
        args.max_tokens,
        args.temperature,
        args.top_p,
        args.presence_penalty,
        args.top_k,
        args.min_p,
        args.repetition_penalty,
        dict(
            C.CARD_CHAT_TEMPLATE_KWARGS,
            reasoning_effort=args.reasoning_effort,
            preserve_thinking=not args.no_preserve_thinking,
        ),
        extra_body=json.loads(args.extra_body) if args.extra_body else None,
    )
    if args.seed is not None:
        body["seed"] = args.seed + attempt
    t0 = time.time()
    rec = dict(
        record_id=q["record_id"],
        row=q["row"],
        attempt=attempt,
        level=q["level"],
        domain=q["domain"],
        gold=gold,
        started=datetime.now(timezone.utc).isoformat(),
        request=body,
    )
    try:
        resp, info = C.post_chat(args.base_url, body, args.api_key, timeout=args.timeout)
    except Exception as e:  # ChatError or anything unexpected: recorded, run goes on, --retry-errors reruns it
        rec.update(error=f"{type(e).__name__}: {e}", pred=None, correct=False, finish_reason="error")
        log.write(rec)
        return rec
    ch = resp["choices"][0]
    msg = ch["message"]
    content = msg.get("content") or ""
    _, reasoning = C.msg_reasoning(msg)
    pred = extract(content)
    u = resp.get("usage") or {}
    rec.update(
        response_id=resp.get("id"),
        response=resp,
        finish_reason=ch.get("finish_reason"),
        pred=pred,
        correct=pred == gold,
        seconds=round(time.time() - t0, 1),
        completion_tokens=u.get("completion_tokens"),
        prompt_tokens=u.get("prompt_tokens"),
        content_chars=len(content),
        reasoning_chars=len(reasoning),
        attempts=info["attempts"],
        clamped_max_tokens=info["clamped_max_tokens"],
    )
    log.write(rec)
    return rec


def summarize(recs, args, started, qs):
    by_q = {}
    for r in recs:
        by_q.setdefault(r["record_id"], []).append(r)
    n_att = len(recs)
    k = sum(r["correct"] for r in recs)
    lines = []
    lines.append(f"GPQA {args.eval} | model {args.model} | {args.base_url}")
    lines.append(f"score (all attempts pooled): {C.fmt_score(k, n_att)}")
    if args.n_attempts > 1:
        per_att = [
            sum(r["correct"] for r in recs if r["attempt"] == a) / max(1, sum(1 for r in recs if r["attempt"] == a))
            for a in range(args.n_attempts)
        ]
        lines.append("per-attempt accuracy: " + ", ".join(f"{100*x:.1f}%" for x in per_att))
        lines.append("note: pooled interval treats attempts as independent; the per-question interval is wider")
    for key in ("level", "domain"):
        d = collections.defaultdict(lambda: [0, 0])
        for r in recs:
            d[r[key]][0] += r["correct"]
            d[r[key]][1] += 1
        lines.append(f"by {key}: " + "; ".join(f"{n}: {C.fmt_score(a, b)}" for n, (a, b) in sorted(d.items())))
    fr = collections.Counter(r["finish_reason"] for r in recs)
    lines.append(
        f"finish reasons: {dict(fr)}; no parsable answer: {sum(r['pred'] is None for r in recs)}; request errors: {sum(1 for r in recs if r.get('error'))}"
    )
    toks = sorted(r["completion_tokens"] for r in recs if r.get("completion_tokens"))
    if toks:
        lines.append(
            f"completion tokens: median {toks[len(toks)//2]}, p90 {toks[int(len(toks)*0.9)]}, max {toks[-1]}, total {sum(toks)}"
        )
    secs = sorted(r["seconds"] for r in recs if r.get("seconds"))
    if secs:
        lines.append(f"per-request seconds: median {secs[len(secs)//2]}, max {secs[-1]}")
    lines.append(
        f"questions in list: {len(qs)}; attempts done: {n_att}/{len(qs)*args.n_attempts}; wall (this invocation): {time.time()-started:.0f}s"
    )
    return "\n".join(lines)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--eval", choices=["gpqa10", "gpqa198"], required=True)
    ap.add_argument("--base-url", required=True, help="e.g. http://127.0.0.1:8000/v1")
    ap.add_argument("--model", default=C.EXPECTED_MODEL, help="served model name that /v1/models must list")
    ap.add_argument("--out", required=True, help="output dir (resumable: rerun the same command)")
    ap.add_argument("--api-key", default=None)
    ap.add_argument("--concurrency", type=int, default=10)
    ap.add_argument("--n-attempts", type=int, default=1, help="samples per question (card: not stated)")
    ap.add_argument("--max-tokens", type=int, default=C.DEFAULT_MAX_TOKENS, help="0 = omit (server fills the context)")
    ap.add_argument("--temperature", type=float, default=C.CARD_SAMPLING["temperature"])
    ap.add_argument("--top-p", type=float, default=C.CARD_SAMPLING["top_p"])
    ap.add_argument("--presence-penalty", type=float, default=C.CARD_SAMPLING["presence_penalty"])
    ap.add_argument("--top-k", type=int, default=C.CARD_EXTRA_BODY["top_k"])
    ap.add_argument("--min-p", type=float, default=C.CARD_EXTRA_BODY["min_p"])
    ap.add_argument("--repetition-penalty", type=float, default=C.CARD_EXTRA_BODY["repetition_penalty"])
    ap.add_argument("--reasoning-effort", default="high", choices=["xhigh", "high", "low", "off"])
    ap.add_argument("--no-preserve-thinking", action="store_true")
    ap.add_argument(
        "--seed", type=int, default=None, help="sampling seed base (attempt added); default unseeded as the card"
    )
    ap.add_argument("--extra-body", default=None, help="JSON merged into every request body")
    ap.add_argument("--timeout", type=int, default=4 * 3600, help="per-request HTTP timeout, seconds")
    ap.add_argument("--limit", type=int, default=None, help="first N questions only (debug; not a recorded list)")
    ap.add_argument("--retry-errors", action="store_true", help="rerun attempts whose request failed")
    args = ap.parse_args()

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    C.check_server(args.base_url, args.model, args.api_key)
    qs = load_questions(args.eval)
    if args.limit:
        qs = qs[: args.limit]
    cfg = {k: v for k, v in vars(args).items() if k != "api_key"}
    cfg["started_utc"] = datetime.now(timezone.utc).isoformat()
    (out / f"config.{int(time.time())}.json").write_text(json.dumps(cfg, indent=1))

    log = C.JsonlLog(out / "replies.jsonl")
    done = {}
    for r in log.read():
        if r.get("error") and args.retry_errors:
            continue
        done[(r["record_id"], r["attempt"])] = r
    todo = [(q, a) for a in range(args.n_attempts) for q in qs if (q["record_id"], a) not in done]
    print(
        f"{len(qs)} questions x {args.n_attempts} attempts; {len(done)} done, {len(todo)} to run, concurrency {args.concurrency}",
        flush=True,
    )
    started = time.time()
    if todo:
        with cf.ThreadPoolExecutor(args.concurrency) as ex:
            futs = {ex.submit(one, args, q, a, log): (q, a) for q, a in todo}
            n = 0
            for f in cf.as_completed(futs):
                r = f.result()
                n += 1
                done[(r["record_id"], r["attempt"])] = r
                ok = sum(x["correct"] for x in done.values())
                print(
                    f"[{n}/{len(todo)}] {r['record_id']} a{r['attempt']} gold={r['gold']} pred={r['pred']} "
                    f"fin={r['finish_reason']} toks={r.get('completion_tokens')} s={r.get('seconds')} | running {ok}/{len(done)}",
                    flush=True,
                )
    keep = {(q["record_id"], a) for q in qs for a in range(args.n_attempts)}
    recs = [r for k, r in done.items() if k in keep]
    summ = summarize(recs, args, started, qs)
    slim = [{k: v for k, v in r.items() if k not in ("request", "response")} for r in recs]
    (out / "results.json").write_text(json.dumps(slim, indent=1))
    (out / "summary.txt").write_text(summ + "\n")
    print("\n" + summ)


if __name__ == "__main__":
    main()
