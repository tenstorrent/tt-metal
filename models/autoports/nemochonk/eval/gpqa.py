"""Run the fixed GPQA Diamond task sets against an OpenAI-compatible server."""

import argparse
import csv
import hashlib
import http.client
import json
import os
import random
import re
import time
import urllib.request
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

if __package__:
    from .common import (
        SAMPLING,
        TASKS,
        anomaly_flags,
        collect_metrics,
        counter_delta,
        dump,
        score,
        snapshot,
        token_counts,
    )
else:
    from common import (
        SAMPLING,
        TASKS,
        anomaly_flags,
        collect_metrics,
        counter_delta,
        dump,
        score,
        snapshot,
        token_counts,
    )

GENERATION_CAP = 65536
CONVERSATION_CAP = 122880
OPTION_SEED = 20261202

LEVELS = ("Easy undergraduate level", "Hard undergraduate level", "Hard graduate level", "Post-graduate level")
LETTERS = "ABCD"
ANSWER = re.compile(r"(?im)^\s*(?:\*\*)?Answer:\s*(?:\*\*)?\(?([A-D])\)?(?:\*\*)?\.?\s*$")


def difficulty(row):
    ratings = [
        i for j in (1, 2) for i, level in enumerate(LEVELS) if row[f"Question Difficulty_EV_{j}"].startswith(level)
    ]
    return LEVELS[round(sum(ratings) / len(ratings))] if ratings else "Unrated"


def selection(csv_path, task_set, seed):
    with csv_path.open(encoding="utf-8", newline="") as handle:
        rows = list(csv.DictReader(handle))
    if len(rows) != 198 or len({row["Record ID"] for row in rows}) != 198:
        raise ValueError("Expected 198 unique GPQA Diamond rows")

    picked = TASKS["gpqa"]["gpqa10"] if task_set == "gpqa10" else [{"row": i} for i in range(198)]
    cases = []
    for ref in picked:
        row = rows[ref["row"]]
        record_id = row["Record ID"]
        level = difficulty(row)
        if "record_id" in ref and (record_id, level) != (ref["record_id"], ref["level"]):
            raise ValueError(f"GPQA row {ref['row']} differs from the pinned selection")
        options = [row["Correct Answer"], *(row[f"Incorrect Answer {i}"] for i in range(1, 4))]
        order = list(range(4))
        random.Random(f"{seed}/{record_id}").shuffle(order)
        choices = "\n".join(f"{letter}. {options[i]}" for letter, i in zip(LETTERS, order, strict=True))
        prompt = f"{row['Question']}\n\n{choices}\n\nReason through the problem. End with a line of the form Answer: A, using the letter of your choice."
        cases.append(
            {
                "id": record_id,
                "level": level,
                "domain": row["High-level domain"],
                "gold": LETTERS[order.index(0)],
                "prompt": prompt,
            }
        )
    return cases


def request(args, case):
    started = time.monotonic()
    payload = {
        "model": args.model,
        "messages": [{"role": "user", "content": case["prompt"]}],
        "max_tokens": args.max_tokens,
        "stream": True,
        "stream_options": {"include_usage": True},
        **SAMPLING,
    }
    headers = {"Content-Type": "application/json", "Authorization": f"Bearer {os.getenv('OPENAI_API_KEY', 'EMPTY')}"}
    req = urllib.request.Request(f"{args.api_base.rstrip('/')}/chat/completions", json.dumps(payload).encode(), headers)
    content, reasoning = [], []
    response_id = finish = usage = first = last = error = None
    done = False
    try:
        with (args.out / f"{case['id']}.sse").open("wb") as reply:
            with urllib.request.urlopen(req, timeout=args.timeout) as stream:
                for line in stream:
                    reply.write(line)
                    reply.flush()
                    if not line.startswith(b"data:"):
                        continue
                    event = line.removeprefix(b"data:").strip()
                    if event == b"[DONE]":
                        done = True
                        break
                    chunk = json.loads(event)
                    if "error" in chunk:
                        raise ValueError(chunk["error"])
                    response_id = chunk.get("id") or response_id
                    usage = chunk.get("usage") or usage
                    for choice in chunk.get("choices", []):
                        finish = choice.get("finish_reason") or finish
                        delta = choice.get("delta", {})
                        text = delta.get("content") or ""
                        thought = delta.get("reasoning") or delta.get("reasoning_content") or ""
                        content.append(text)
                        reasoning.append(thought)
                        if text or thought:
                            last = time.monotonic()
                            if first is None:
                                first = last
    except (OSError, ValueError, http.client.HTTPException) as exc:
        error = str(exc)
    if error is None and (not done or finish is None or usage is None):
        error = "Incomplete stream, finish reason or token usage"
    answer = "".join(content)
    thoughts = "".join(reasoning)
    matches = ANSWER.findall(answer)
    prediction = matches[-1].upper() if matches else None
    flags = anomaly_flags(answer) + anomaly_flags(thoughts)
    if finish == "length":
        flags.append("output_cap")
    if prediction is None:
        flags.append("missing_answer")
    total_out = (usage or {}).get("completion_tokens") or 0
    return {
        **case,
        "id_response": response_id,
        "content": answer,
        "reasoning": thoughts,
        "prediction": prediction,
        "correct": prediction == case["gold"] and error is None,
        "finish_reason": finish,
        "usage": usage,
        "error": error,
        "flags": sorted(set(flags)),
        "elapsed_s": time.monotonic() - started,
        "ttft_s": first - started if first is not None else None,
        "tokens_per_s_after_first": (total_out - 1) / (last - first) if first is not None and last > first else None,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("task_set", choices=("gpqa10", "gpqa198"))
    parser.add_argument("--csv", type=Path, default=snapshot("gpqa", "Idavidrein/gpqa", "gpqa_diamond.csv"))
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--api-base", default="http://127.0.0.1:8000/v1")
    parser.add_argument("--model", default="mistralai/NemoChonk-Nano-95B-A7B-Preview")
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--max-tokens", type=int, default=GENERATION_CAP)
    parser.add_argument("--timeout", type=float, default=120, help="Socket inactivity timeout in seconds")
    parser.add_argument("--option-seed", type=int, default=OPTION_SEED)
    parser.add_argument("--server-config", type=Path, help="Server flags/commit manifest to preserve")
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()
    if min(args.workers, args.max_tokens, args.timeout) <= 0:
        parser.error("Workers, output cap and timeout must be positive")
    cases = selection(args.csv, args.task_set, args.option_seed)
    server_config = args.server_config.read_text() if args.server_config else None
    args.out.mkdir(parents=True, exist_ok=False)
    dump(
        args.out / "manifest.json",
        {
            **vars(args),
            "csv": str(args.csv),
            "out": str(args.out),
            "server_config": server_config,
            "csv_sha256": hashlib.sha256(args.csv.read_bytes()).hexdigest(),
            "dataset_revision": TASKS["gpqa"]["revision"],
            "sampling": SAMPLING,
            "task_ids": [case["id"] for case in cases],
        },
    )
    if args.dry_run:
        dump(args.out / "selection.json", [{k: v for k, v in case.items() if k != "prompt"} for case in cases])
        return 0
    before = collect_metrics(args.api_base, args.out / "metrics.before.txt")
    started = time.monotonic()
    rows = []
    with (
        ThreadPoolExecutor(max_workers=args.workers) as pool,
        (args.out / "tasks.jsonl").open("w", encoding="utf-8") as log,
    ):
        for result in as_completed(pool.submit(request, args, case) for case in cases):
            row = result.result()
            rows.append(row)
            log.write(json.dumps(row, ensure_ascii=False) + "\n")
            log.flush()
    elapsed = time.monotonic() - started
    after = collect_metrics(args.api_base, args.out / "metrics.after.txt")
    usages = [row["usage"] for row in rows if row["usage"] is not None]
    tokens = token_counts(usages)
    ttfts = [row["ttft_s"] for row in rows if row["ttft_s"] is not None]
    rates = [row["tokens_per_s_after_first"] for row in rows if row["tokens_per_s_after_first"] is not None]
    summary = {
        **score(rows),
        "card_reference": None,
        "wall_s": elapsed,
        **tokens,
        "preemptions": counter_delta(before, after, "vllm:num_preemptions_total"),
        "aggregate_output_tokens_per_s": tokens["output_tokens"] / elapsed,
        "mean_ttft_s": sum(ttfts) / len(ttfts) if ttfts else None,
        "mean_user_output_tokens_per_s_after_first": sum(rates) / len(rates) if rates else None,
        "request_errors": sum(row["error"] is not None for row in rows),
    }
    dump(args.out / "summary.json", summary)
    print(json.dumps(summary, indent=2))
    return int(summary["request_errors"] > 0)


if __name__ == "__main__":
    raise SystemExit(main())
