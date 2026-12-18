#!/usr/bin/env python3
"""GPQA Diamond runner for an OpenAI-compatible chat endpoint.

  python gpqa.py --endpoint http://127.0.0.1:8000/v1 --task gpqa10 --out DIR [--concurrency 16]

Tasks: gpqa10 (the 10 rows of tasks.json), gpqa198 (all rows of gpqa_diamond.csv), or --rows 1,2,3.
The CSV is Idavidrein/gpqa gpqa_diamond.csv at revision 83022cef... (gated: needs an HF token with access, or
pass --csv). Choice order is shuffled with a fixed seed per question (independent of the task list), the card's
sampling is sent, streaming is off, and every full reply is appended to DIR/replies.jsonl as it arrives (the
run resumes from it). DIR/summary.json holds the score with a 95% Wilson interval, per level and per domain.
"""

from __future__ import annotations

import argparse
import concurrent.futures as cf
import csv
import hashlib
import json
import os
import random
import re
import sys
import threading
import time
from collections import Counter, defaultdict
from pathlib import Path

import requests

sys.path.insert(0, str(Path(__file__).resolve().parent))
import common  # noqa: E402

GPQA_REVISION = "83022cefff930aea54f654c0b282e74b9eeda5c6"
LETTERS = "ABCD"
# Zero-shot prompt in the style of OpenAI simple-evals (the card does not publish its prompt).
PROMPT = (
    "Answer the following multiple choice question. The last line of your response should be of the following "
    "format: 'Answer: $LETTER' (without quotes) where LETTER is one of ABCD. Think step by step before "
    "answering.\n\n{question}\n\nA) {a}\nB) {b}\nC) {c}\nD) {d}"
)
LEVELS = {
    "easy undergraduate level": 1,
    "hard undergraduate level": 2,
    "hard graduate level": 3,
    "post-graduate level or harder": 4,
}
LEVEL_NAMES = {
    1: "Easy undergraduate level",
    2: "Hard undergraduate level",
    3: "Hard graduate level",
    4: "Post-graduate level",
}


# --------------------------------------------------------------------------------------------- dataset
def find_csv(path: str | None) -> Path:
    cands = [path] if path else []
    cands += [os.environ.get("GPQA_CSV"), str(common.WORK / "data" / "gpqa_diamond.csv")]
    for c in cands:
        if c and Path(c).is_file():
            return Path(c)
    try:  # gated dataset: needs a token with access
        from huggingface_hub import hf_hub_download

        return Path(hf_hub_download("Idavidrein/gpqa", "gpqa_diamond.csv", repo_type="dataset", revision=GPQA_REVISION))
    except Exception as e:  # noqa: BLE001
        raise SystemExit(
            "gpqa_diamond.csv not found and the gated download failed "
            f"({type(e).__name__}: {str(e)[:160]}). Put the file at {common.WORK / 'data' / 'gpqa_diamond.csv'} "
            "(dataset Idavidrein/gpqa, revision " + GPQA_REVISION + ") or pass --csv."
        )


def _col(row: dict, *names: str) -> str:
    for n in names:
        for k in row:
            if k.strip().lower() == n.lower():
                return row[k]
    raise KeyError(names)


def load_rows(csv_path: Path) -> list[dict]:
    out = []
    with open(csv_path, newline="", encoding="utf-8") as f:
        for i, r in enumerate(csv.DictReader(f)):
            ev = []
            for k, v in r.items():
                if k.strip().lower().replace(" ", "").startswith("questiondifficulty_ev") and v:
                    ev.append(
                        next(
                            (n for k2, n in LEVELS.items() if v.strip().lower().startswith(k2.split(" level")[0])), None
                        )
                    )
            ev = [e for e in ev if e]
            lvl = None
            if ev:
                m = sum(ev) / len(ev)
                # mean of the two expert ratings; the .5 ties go to the odd level (1.5 -> easy, 2.5 and 3.5 -> hard
                # graduate): the only rule that reproduces the published 52/62/82/1/1 counts and tasks.json labels.
                lo = int(m)
                if m == lo:
                    n = lo
                elif m - lo == 0.5:
                    n = lo if lo % 2 else lo + 1
                else:
                    n = round(m)
                lvl = LEVEL_NAMES[n]
            out.append(
                {
                    "row": i,
                    "id": _col(r, "Record ID"),
                    "question": _col(r, "Question").strip(),
                    "correct": _col(r, "Correct Answer").strip(),
                    "incorrect": [_col(r, f"Incorrect Answer {j}").strip() for j in (1, 2, 3)],
                    "domain": _col(r, "High-level domain"),
                    "subdomain": _col(r, "Subdomain") if any(k.strip() == "Subdomain" for k in r) else "",
                    "level": lvl or "unrated",
                }
            )
    return out


def select_rows(rows: list[dict], task: str, explicit: str | None) -> list[dict]:
    if explicit:
        want = [int(x) for x in explicit.split(",")]
        return [rows[i] for i in want]
    if task == "gpqa198":
        return rows
    if task == "gpqa10":
        t = common.load_tasks_json()["gpqa"]["gpqa10"]
        sel = []
        for g in t:
            r = rows[g["row"]]
            if r["id"] != g["record_id"]:
                raise SystemExit(
                    f"row {g['row']} is {r['id']}, tasks.json says {g['record_id']}: wrong CSV order/revision"
                )
            r = dict(r)
            r["level"] = g["level"]  # tasks.json label
            sel.append(r)
        return sel
    raise SystemExit(f"unknown task {task}")


def make_question(r: dict, seed: int) -> dict:
    h = hashlib.sha256(f"{seed}:{r['id']}".encode()).digest()
    rng = random.Random(int.from_bytes(h[:8], "big"))
    choices = [r["correct"]] + list(r["incorrect"])
    order = list(range(4))
    rng.shuffle(order)
    shuffled = [choices[i] for i in order]
    gold = LETTERS[order.index(0)]
    prompt = PROMPT.format(question=r["question"], a=shuffled[0], b=shuffled[1], c=shuffled[2], d=shuffled[3])
    return {"prompt": prompt, "gold": gold, "order": order}


# --------------------------------------------------------------------------------------------- extraction
_THINK_END = "<channel|>"


def strip_thinking(text: str) -> tuple[str, bool]:
    """Return (visible answer text, thinking_unterminated). Handles raw Gemma 4 thought channels in content."""
    if "<|channel>" in text or _THINK_END in text:
        if _THINK_END in text:
            return text.rsplit(_THINK_END, 1)[1], False
        return "", True  # opened a thought channel, never closed
    return text, False


_PATTERNS = [
    re.compile(r"(?im)^\W{0,6}answer\s*[:：]\s*\**\s*\(?\\?(?:boxed\{|text\{)?\s*([ABCD])\b"),
    re.compile(r"(?i)\banswer\s*[:：]\s*\**\s*\(?\s*([ABCD])\s*\)?\b"),
    re.compile(r"\\boxed\{\s*(?:\\text\{)?\s*\(?([ABCD])\)?"),
    re.compile(r"(?i)\b(?:final answer|correct answer|answer)\s+is\s*[:：]?\s*\**\s*\(?([ABCD])\)?\b"),
    re.compile(r"(?i)\b(?:option|choice)\s+\(?([ABCD])\)?\s+is\s+(?:the\s+)?correct"),
]


def extract_answer(content: str) -> str | None:
    """Last 'Answer: X' in the visible text; falls back to boxed / 'answer is X' / a last-line bare letter."""
    text, unterminated = strip_thinking(content or "")
    if unterminated or not text.strip():
        return None
    for pat in _PATTERNS:
        ms = pat.findall(text)
        if ms:
            return ms[-1].upper()
    tail = text.strip().splitlines()[-1].strip().strip("*_ .()$\\")
    if tail in tuple(LETTERS):
        return tail
    return None


# --------------------------------------------------------------------------------------------- request
def post_chat(sess: requests.Session, base: str, body: dict, timeout: float, retries: int = 3) -> dict:
    last = None
    for a in range(retries + 1):
        try:
            r = sess.post(
                f"{base}/chat/completions",
                json=body,
                headers={"Authorization": f"Bearer {common.api_key()}"},
                timeout=timeout,
            )
            if r.status_code >= 500 or r.status_code == 429:
                last = f"HTTP {r.status_code}: {r.text[:300]}"
                time.sleep(min(60, 5 * (a + 1)))
                continue
            r.raise_for_status()
            return r.json()
        except (requests.ConnectionError, requests.Timeout) as e:
            last = f"{type(e).__name__}: {e}"
            time.sleep(min(60, 5 * (a + 1)))
    raise RuntimeError(f"request failed after retries: {last}")


def build_body(args, prompt: str) -> dict:
    s = {"temperature": args.temperature, "top_p": args.top_p, "top_k": args.top_k}
    body = {
        "model": args.model,
        "messages": [{"role": "user", "content": prompt}],
        "max_tokens": args.max_tokens,
        "stream": False,
        **s,
        "chat_template_kwargs": common.THINKING_ON if args.thinking else common.THINKING_OFF,
    }
    return body


def run_one(args, base, sess_local, r, q, rep) -> dict:
    sess = getattr(sess_local, "s", None)
    if sess is None:
        sess = sess_local.s = requests.Session()
    body = build_body(args, q["prompt"])
    t0 = time.time()
    rec = {
        "task_id": r["id"],
        "row": r["row"],
        "repeat": rep,
        "level": r["level"],
        "domain": r["domain"],
        "gold": q["gold"],
        "order": q["order"],
        "request": {k: v for k, v in body.items() if k != "messages"},
        "started_at": common.now_utc(),
    }
    try:
        j = post_chat(sess, base, body, args.timeout)
        ch = j["choices"][0]
        msg = ch["message"]
        content = msg.get("content") or ""
        reasoning = msg.get("reasoning") or msg.get("reasoning_content") or ""
        pred = extract_answer(content)
        rec.update(
            {
                "response_id": j.get("id"),
                "model": j.get("model"),
                "finish_reason": ch.get("finish_reason"),
                "usage": j.get("usage"),
                "content": content,
                "reasoning": reasoning,
                "pred": pred,
                "correct": pred == q["gold"],
                "error": None,
            }
        )
    except Exception as e:  # noqa: BLE001
        rec.update({"error": f"{type(e).__name__}: {e}", "pred": None, "correct": False})
    rec["elapsed_s"] = round(time.time() - t0, 2)
    return rec


# --------------------------------------------------------------------------------------------- summary
def summarize(recs: list[dict]) -> dict:
    ok = [r for r in recs if not r.get("error")]
    n, k = len(ok), sum(1 for r in ok if r["correct"])
    lo, hi = common.wilson(k, n)

    def grp(key):
        d = defaultdict(lambda: [0, 0])
        for r in ok:
            d[r[key]][1] += 1
            d[r[key]][0] += int(r["correct"])
        return {g: {"k": a, "n": b, "acc": a / b, "ci95": common.wilson(a, b)} for g, (a, b) in sorted(d.items())}

    toks = [r["usage"]["completion_tokens"] for r in ok if r.get("usage")]
    toks_s = sorted(toks)
    q = lambda p: toks_s[min(len(toks_s) - 1, int(p * len(toks_s)))] if toks_s else None  # noqa: E731
    return {
        "n": n,
        "k": k,
        "accuracy": k / n if n else None,
        "ci95_wilson": [lo, hi],
        "text": common.fmt_ci(k, n),
        "errors": len(recs) - n,
        "unparsed": sum(1 for r in ok if r["pred"] is None),
        "finish_reasons": dict(Counter(r["finish_reason"] for r in ok)),
        "by_level": grp("level"),
        "by_domain": grp("domain"),
        "completion_tokens": {
            "total": sum(toks),
            "mean": sum(toks) / len(toks) if toks else None,
            "median": q(0.5),
            "p90": q(0.9),
            "max": max(toks) if toks else None,
        },
        "elapsed_s_total_request_time": sum(r["elapsed_s"] for r in recs),
    }


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--endpoint", required=True, help="OpenAI base URL, e.g. http://127.0.0.1:8000/v1")
    ap.add_argument("--model", default=common.SERVED_MODEL_NAME)
    ap.add_argument("--task", default="gpqa10", choices=["gpqa10", "gpqa198"])
    ap.add_argument("--rows", help="comma-separated 0-based CSV rows (overrides --task)")
    ap.add_argument("--csv", help="gpqa_diamond.csv")
    ap.add_argument("--out", required=True)
    ap.add_argument("--concurrency", type=int, default=16)
    ap.add_argument("--repeats", type=int, default=1, help="independent samples per question")
    ap.add_argument("--seed", type=int, default=20261202, help="answer-choice shuffle seed")
    ap.add_argument("--temperature", type=float, default=common.CARD_SAMPLING["temperature"])
    ap.add_argument("--top-p", type=float, default=common.CARD_SAMPLING["top_p"])
    ap.add_argument("--top-k", type=int, default=common.CARD_SAMPLING["top_k"])
    ap.add_argument("--max-tokens", type=int, default=65536, help="output cap (the card states none)")
    ap.add_argument("--thinking", type=int, default=1, help="1: chat_template_kwargs enable_thinking=true (card setup)")
    ap.add_argument("--timeout", type=float, default=4 * 3600, help="per request seconds")
    ap.add_argument("--limit", type=int, help="only the first N questions (smoke tests)")
    args = ap.parse_args(argv)

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    base = common.endpoint_base(args.endpoint)
    rows = select_rows(load_rows(find_csv(args.csv)), args.task, args.rows)
    if args.limit:
        rows = rows[: args.limit]
    qs = {r["id"]: make_question(r, args.seed) for r in rows}
    log = out / "replies.jsonl"
    done = Counter()
    recs: list[dict] = []
    if log.exists():
        for line in log.read_text().splitlines():
            if line.strip():
                rec = json.loads(line)
                if not rec.get("error"):
                    recs.append(rec)
                    done[(rec["task_id"], rec["repeat"])] += 1
    todo = [(r, rep) for rep in range(args.repeats) for r in rows if not done[(r["id"], rep)]]
    print(
        f"{len(rows)} questions x {args.repeats}, {len(recs)} done, {len(todo)} to run at concurrency {args.concurrency}",
        flush=True,
    )
    lock = threading.Lock()
    local = threading.local()
    t0 = time.time()
    with cf.ThreadPoolExecutor(args.concurrency) as ex, open(log, "a") as fh:
        futs = [ex.submit(run_one, args, base, local, r, qs[r["id"]], rep) for r, rep in todo]
        for i, f in enumerate(cf.as_completed(futs), 1):
            rec = f.result()
            with lock:
                fh.write(json.dumps(rec) + "\n")
                fh.flush()
            if not rec.get("error"):
                recs.append(rec)
            print(
                f"[{i}/{len(todo)}] {rec['task_id']} gold={rec['gold']} pred={rec['pred']} fin={rec.get('finish_reason')} "
                f"tok={(rec.get('usage') or {}).get('completion_tokens')} {rec['elapsed_s']}s {rec.get('error') or ''}",
                flush=True,
            )
    summ = summarize(recs)
    summ["wall_s"] = time.time() - t0
    summ["args"] = vars(args)
    (out / "summary.json").write_text(json.dumps(summ, indent=1))
    print(
        json.dumps(
            {k: summ[k] for k in ("text", "errors", "unparsed", "finish_reasons", "completion_tokens")}, indent=1
        )
    )
    for g in ("by_level", "by_domain"):
        for name, v in summ[g].items():
            print(f"  {g[3:]:7s} {name:32s} {common.fmt_ci(v['k'], v['n'])}")
    return 1 if summ["errors"] else 0


if __name__ == "__main__":
    sys.exit(main())
