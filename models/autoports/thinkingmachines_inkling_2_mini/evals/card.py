# SPDX-License-Identifier: Apache-2.0
"""One streamed request per task, with grading and counters over identical request sets."""

import argparse
import concurrent.futures
import hashlib
import importlib
import json
import random
import statistics
import time
from datetime import datetime, timezone
from pathlib import Path

from reply_log import log_line, proxy
from report import iter_rows, read_json, scan_reply, score, server_accounting, write_json

SOURCE = "https://thinkingmachines.ai/model-card/inkling-2-mini/"
# module, count, card percent, response limit, concurrent users, binary score
SUITES = {
    "arc_agi_1": ("arc", 24, 84.5, 32768, 12, True),
    "arc_agi_2": ("arc", 24, 49.3, 32768, 12, True),
    "graphwalks": ("graphwalks", 12, 69.7, 32768, 1, False),
    "mrcr": ("mrcr", 8, 46.4, 8192, 1, False),
}


def interval(values, binary):
    if not values or not all(0 <= x <= 1 for x in values):
        raise ValueError("Expected one bounded score per task")
    if binary:
        if any(v not in (0, 1) for v in values):
            raise ValueError("Expected binary scores")
        return score(int(sum(values)), len(values))
    generator = random.Random(20261218)
    draws = sorted(statistics.fmean(generator.choices(values, k=len(values))) for _ in range(20000))
    return {
        "total": len(values),
        "percent": 100 * statistics.fmean(values),
        "bootstrap_95_percent": [100 * draws[499], 100 * draws[19499]],
    }


def digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(",", ":")).encode()).hexdigest()


def grade(tasks, rows, scorer):
    expected = {task["id"]: task for task in tasks}
    if not tasks or len(expected) != len(tasks):
        raise ValueError("Missing or duplicate task")
    results = {}
    for row in rows:
        task_id = row["task_id"]
        if task_id not in expected or task_id in results:
            raise ValueError("Unknown or repeated reply")
        flags = scan_reply(row)
        if not (row.get("stream") and row.get("stream_done") and row.get("response_id")):
            raise ValueError("Incomplete reply")
        if row.get("finish_reason") not in ("stop", "length") or row.get("error") or row.get("status") != 200:
            raise ValueError("Unsuccessful request")
        usage = row["usage"]
        if not usage or min(usage["prompt_tokens"], usage["completion_tokens"]) < 1:
            raise ValueError("Missing usage")
        # Never pass reasoning, usage or transport metadata to the grader.
        value = float(scorer(expected[task_id], row["content"]))
        results[task_id] = dict(
            score=value, usage=usage, flags=flags, elapsed_s=row["elapsed_s"], first_token_s=row["first_token_s"]
        )
    if results.keys() != expected.keys():
        raise ValueError("Missing replies")
    return {key: results[key] for key in expected}


def summarize(path, tasks, scorer, binary, seconds):
    rows = []

    def read():
        for row in iter_rows(path / "replies.jsonl"):
            rows.append({k: row[k] for k in ("usage", "elapsed_s", "first_token_s")})
            yield row

    results = grade(tasks, read(), scorer)
    service = server_accounting(path, rows, seconds)
    return {
        "results": results,
        "overall": interval([r["score"] for r in results.values()], binary),
        "service": service,
        "elapsed_hours": seconds / 3600,
    }


def main(argv):
    from run import HERE, capture_metrics, preflight, request_chat

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("suite", choices=SUITES)
    controls = parser.add_mutually_exclusive_group()
    controls.add_argument(
        "--arc-low", action="store_true", help="Run the ARC completion control with low effort and an 8,192-token cap."
    )
    controls.add_argument(
        "--arc-direct", action="store_true", help="Use direct visible text with a 2,048-token budget on ARC."
    )
    parser.add_argument("--dataset-path", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--upstream", required=True)
    parser.add_argument("--model", required=True)
    parser.add_argument("--sampling-counts", type=Path, required=True)
    parser.add_argument("--server-config", type=Path, required=True)
    parser.set_defaults(docker_storage=None, timeout_s=5400)
    args = parser.parse_args(argv)
    module, count, percent, cap, concurrency, binary = SUITES[args.suite]
    if (args.arc_low or args.arc_direct) and module != "arc":
        parser.error("Completion controls require an ARC suite")
    benchmark = importlib.import_module(module)
    tasks = [task for task in benchmark.prepare(args.dataset_path) if task["suite"] == args.suite]
    if len(tasks) != count or len({t["id"] for t in tasks}) != count:
        raise ValueError("Unexpected task set")
    sampling = read_json(HERE / "recipe.json")["sampling"]
    if args.arc_low:
        sampling = {**sampling, "reasoning_effort": "low"}
        cap = 8192
    elif args.arc_direct:
        sampling = {**sampling, "reasoning_effort": "none", "chat_template_kwargs": {"enable_thinking": False}}
        cap = 2048
    plan = {
        "suite": args.suite,
        "tasks": [dict(id=t["id"], sha256=digest(t)) for t in tasks],
        "reference_percent": percent,
        "reference_source": SOURCE,
        "server": read_json(args.server_config),
        "max_new_tokens": cap,
        "concurrency": concurrency,
        "sampling": sampling,
    }
    path = args.output
    path.mkdir(parents=True, exist_ok=False)
    write_json(path / "plan.json", plan)
    print("Card suite", args.suite, count, cap, concurrency, flush=True)
    with proxy(args.upstream, ("127.0.0.1", 0), args.model, sampling, cap, path, args.timeout_s, None) as (
        address,
        key,
    ):
        write_json(path / "preflight.json", preflight(args, plan, address, key))
        plan["started_at"] = datetime.now(timezone.utc).isoformat()
        write_json(path / "plan.json", plan)
        capture_metrics(args, "before")
        start = time.monotonic()
        try:

            def submit(task):
                response = request_chat(address, key, task["id"], task["messages"], cap, args.timeout_s)
                if not response.done or not response.usage:
                    raise RuntimeError("Missing stream completion or usage")
                return {
                    "id": task["id"],
                    "tokens": response.usage["completion_tokens"],
                    "finish": response.finish_reason,
                }

            with concurrent.futures.ThreadPoolExecutor(max_workers=concurrency) as workers:
                futures = [workers.submit(submit, task) for task in tasks]
                for i, future in enumerate(concurrent.futures.as_completed(futures), 1):
                    result = future.result()
                    log_line(path / "completed.jsonl", result)
                    print("Card progress", args.suite, i, count, result["tokens"], result["finish"], flush=True)
        finally:
            seconds = time.monotonic() - start
            capture_metrics(args, "after")
            plan["elapsed_hours"] = seconds / 3600
            write_json(path / "plan.json", plan)
    summary = summarize(path, tasks, benchmark.score, binary, seconds)
    write_json(path / "summary.json", summary)
    service = summary["service"]
    print("Card result", args.suite, summary["overall"], service["sampling"], round(seconds, 2), flush=True)
    if not service["engine_timing_matches_usage"] or not service["sampling"]:
        raise RuntimeError("Check engine accounting against streamed usage")
