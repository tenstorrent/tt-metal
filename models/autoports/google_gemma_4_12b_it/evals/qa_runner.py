"""Shared request loop, reply log and summary for the single-turn evals (aime.py, mmlupro.py, mmmlu.py).

Same contract as gpqa.py: one chat request per (item, repeat), card sampling sent as body fields, streaming off,
every reply appended to OUT/replies.jsonl as it arrives (the run resumes from it; errored records are retried),
connection errors / 5xx / 429 retried by gpqa.post_chat. OUT/result.json holds the score and the run statistics.
Each item is a dict with at least id, prompt, gold; the eval's extract(content, item) gives pred, and grade(pred, gold)
the 0/1 score. scan.py reads the replies.jsonl these write (--kind aime|mmlupro|mmmlu).
"""

from __future__ import annotations

import argparse
import concurrent.futures as cf
import json
import sys
import threading
import time
from collections import Counter, defaultdict
from pathlib import Path
from typing import Callable

import requests

sys.path.insert(0, str(Path(__file__).resolve().parent))
import common  # noqa: E402
import gpqa  # noqa: E402  (post_chat, build_body, strip_thinking)


def add_common_args(ap: argparse.ArgumentParser, concurrency: int = 16, max_tokens: int = 65536):
    ap.add_argument("--endpoint", required=True, help="OpenAI base URL, e.g. http://127.0.0.1:8000/v1")
    ap.add_argument("--model", default=common.SERVED_MODEL_NAME)
    ap.add_argument("--out", required=True)
    ap.add_argument("--concurrency", type=int, default=concurrency)
    ap.add_argument("--temperature", type=float, default=common.CARD_SAMPLING["temperature"])
    ap.add_argument("--top-p", type=float, default=common.CARD_SAMPLING["top_p"])
    ap.add_argument("--top-k", type=int, default=common.CARD_SAMPLING["top_k"])
    ap.add_argument("--max-tokens", type=int, default=max_tokens, help="output cap (the card states none)")
    ap.add_argument("--thinking", type=int, default=1, help="1: chat_template_kwargs enable_thinking=true (card setup)")
    ap.add_argument("--timeout", type=float, default=4 * 3600, help="per request seconds")
    ap.add_argument("--limit", type=int, help="only the first N selected items (smoke tests)")


def run_one(args, base, local, item: dict, rep: int, extract: Callable, grade: Callable, meta_keys) -> dict:
    sess = getattr(local, "s", None)
    if sess is None:
        sess = local.s = requests.Session()
    body = gpqa.build_body(args, item["prompt"])
    if item.get("messages"):  # an eval with a system turn (lcb.py)
        body["messages"] = item["messages"]
    t0 = time.time()
    rec = {
        "task_id": item["id"],
        "repeat": rep,
        **{k: item.get(k) for k in meta_keys},
        "gold": item["gold"],
        "request": {k: v for k, v in body.items() if k != "messages"},
        "prompt": item["prompt"],
        "started_at": common.now_utc(),
    }
    try:
        j = gpqa.post_chat(sess, base, body, args.timeout)
        ch = j["choices"][0]
        msg = ch["message"]
        content = msg.get("content") or ""
        pred = extract(content, item)
        rec.update(
            {
                "response_id": j.get("id"),
                "model": j.get("model"),
                "finish_reason": ch.get("finish_reason"),
                "usage": j.get("usage"),
                "content": content,
                "reasoning": msg.get("reasoning") or msg.get("reasoning_content") or "",
                "pred": pred,
                "correct": bool(grade(pred, item["gold"])) if grade else None,  # None: graded later (lcb.py)
                "error": None,
            }
        )
    except Exception as e:  # noqa: BLE001
        rec.update({"error": f"{type(e).__name__}: {e}", "pred": None, "correct": False})
    rec["elapsed_s"] = round(time.time() - t0, 2)
    return rec


def run(args, items: list[dict], extract: Callable, grade: Callable, meta_keys=(), repeats: int = 1) -> list[dict]:
    """Run every (item, repeat) not already in OUT/replies.jsonl; return all successful records of the selection."""
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    base = common.endpoint_base(args.endpoint)
    log = out / "replies.jsonl"
    ids = {it["id"] for it in items}
    done = set()
    recs: list[dict] = []
    if log.exists():
        for line in log.read_text(encoding="utf-8").split("\n"):
            if line.strip():
                rec = json.loads(line)
                if not rec.get("error") and rec["task_id"] in ids and rec["repeat"] < repeats:
                    if (rec["task_id"], rec["repeat"]) not in done:
                        recs.append(rec)
                        done.add((rec["task_id"], rec["repeat"]))
    todo = [(it, rep) for rep in range(repeats) for it in items if (it["id"], rep) not in done]
    print(
        f"{len(items)} items x {repeats}, {len(recs)} done, {len(todo)} to run at concurrency {args.concurrency}",
        flush=True,
    )
    lock = threading.Lock()
    local = threading.local()
    errors = 0
    with cf.ThreadPoolExecutor(args.concurrency) as ex, open(log, "a") as fh:
        futs = [ex.submit(run_one, args, base, local, it, rep, extract, grade, meta_keys) for it, rep in todo]
        for i, f in enumerate(cf.as_completed(futs), 1):
            rec = f.result()
            with lock:
                fh.write(json.dumps(rec) + "\n")  # ASCII: no raw U+2028 for splitlines() readers
                fh.flush()
            if rec.get("error"):
                errors += 1
            else:
                recs.append(rec)
            print(
                f"[{i}/{len(todo)}] {rec['task_id']}#{rec['repeat']} gold={rec['gold']} pred={_short(rec['pred'])} "
                f"fin={rec.get('finish_reason')} tok={(rec.get('usage') or {}).get('completion_tokens')} "
                f"{rec['elapsed_s']}s {rec.get('error') or ''}",
                flush=True,
            )
    args._errors = errors
    return recs


def _short(pred, n: int = 40):
    """Progress-line form of a prediction (a code answer is shown by its size)."""
    if isinstance(pred, str) and (len(pred) > n or "\n" in pred):
        return f"<{len(pred.splitlines())} lines>"
    return pred


def token_stats(recs: list[dict]) -> dict:
    toks = sorted((r.get("usage") or {}).get("completion_tokens") or 0 for r in recs if r.get("usage"))
    q = lambda p: toks[min(len(toks) - 1, int(p * len(toks)))] if toks else None  # noqa: E731
    return {
        "total": sum(toks),
        "mean": sum(toks) / len(toks) if toks else None,
        "median": q(0.5),
        "p90": q(0.9),
        "max": toks[-1] if toks else None,
        "prompt_total": sum((r.get("usage") or {}).get("prompt_tokens") or 0 for r in recs),
    }


def group_wilson(recs: list[dict], key: str) -> dict:
    d = defaultdict(lambda: [0, 0])
    for r in recs:
        d[r[key]][1] += 1
        d[r[key]][0] += int(r["correct"])
    return {
        g: {"k": a, "n": b, "acc": a / b, "ci95": common.wilson(a, b), "text": common.fmt_ci(a, b)}
        for g, (a, b) in sorted(d.items())
    }


def base_summary(recs: list[dict], args, wall_s: float) -> dict:
    return {
        "n_replies": len(recs),
        "errors_this_run": getattr(args, "_errors", 0),
        "unparsed": sum(1 for r in recs if r["pred"] is None),
        "capped": sum(1 for r in recs if r.get("finish_reason") == "length"),
        "finish_reasons": dict(Counter(r.get("finish_reason") for r in recs)),
        "completion_tokens": token_stats(recs),
        "wall_s": round(wall_s, 1),
        "elapsed_s_total_request_time": round(sum(r["elapsed_s"] for r in recs), 1),
        "sampling": {
            "temperature": args.temperature,
            "top_p": args.top_p,
            "top_k": args.top_k,
            "max_tokens": args.max_tokens,
            "chat_template_kwargs": common.THINKING_ON if args.thinking else common.THINKING_OFF,
        },
        "args": {k: v for k, v in vars(args).items() if not k.startswith("_")},
    }


def write_result(args, res: dict):
    p = Path(args.out) / "result.json"
    p.write_text(json.dumps(res, indent=1, ensure_ascii=False))
    show = {k: res[k] for k in ("eval", "text", "n_replies", "unparsed", "capped", "finish_reasons") if k in res}
    show["completion_tokens"] = res["completion_tokens"]
    print(json.dumps(show, indent=1, ensure_ascii=False))
