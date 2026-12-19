# SPDX-License-Identifier: Apache-2.0

import argparse
import concurrent.futures
import csv
import hashlib
import json
import math
import os
import random
import re
import shutil
import subprocess
import sys
import time
import tomllib
from datetime import datetime, timezone
from pathlib import Path
from urllib.parse import urlsplit
from urllib.request import Request, urlopen

from reply_log import Reply, log_line, proxy
from report import generate, harbor_trials, read_json, summarize, write_json

HERE = Path(__file__).resolve().parent
SUITES = (
    "gpqa10",
    "gpqa198",
    "swe-short",
    "swe10",
    "swe100",
    "terminal-bench-2.1-subset",
    "terminal-bench-2.1",
)
GPQA_LEVELS = (
    "Easy undergraduate level",
    "Hard undergraduate level",
    "Hard graduate level",
    "Post-graduate level",
)
ANSWER = re.compile(
    r"(?im)^\s*(?:\*{1,2})?(?:final\s+answer\s*[:=]|(?:the\s+)?answer\s*(?:is|:))"
    r"\s*(?:\*{1,2})?\(?([A-D])\)?(?=[.\s*]|$)"
)


def parse_args():
    parser = argparse.ArgumentParser(description="Plan and run Inkling-2-Mini served eval attempts.")
    parser.add_argument("mode", choices=("plan", "preflight", "run"))
    parser.add_argument("suite", choices=SUITES)
    parser.add_argument("--output", type=Path, help="New directory for one attempt.")
    parser.add_argument("--dataset-path", type=Path, help="Authorized GPQA CSV or pinned local Harbor task directory.")
    parser.add_argument("--upstream", default="http://127.0.0.1:8000/v1")
    parser.add_argument("--sampling-counts", type=Path, help="Sampling counter mmap for this dedicated engine.")
    parser.add_argument("--model", default="thinkingmachines/Inkling-2-Mini")
    parser.add_argument("--server-config", type=Path, help="JSON launch manifest with no credentials.")
    parser.add_argument("--context-window", type=int, default=131072, help="Actual served context, used by Pi.")
    parser.add_argument("--parallel", type=int, default=1)
    parser.add_argument(
        "--swe10-workers",
        type=int,
        help="Start SWE-100 at this concurrency. Use --parallel for the last 90 if projected time exceeds --budget-hours.",
    )
    parser.add_argument("--decode-tps", type=float, default=90, help="Aggregate served output tokens/s.")
    parser.add_argument("--prefill-tps", type=float, default=1000, help="Aggregate new prefill tokens/s.")
    parser.add_argument("--budget-hours", type=float)
    parser.add_argument("--top-k", type=int, help="Finite device sampler cap when required.")
    parser.add_argument("--max-new-tokens", type=int, help="Override the pinned per-reply cap.")
    parser.add_argument("--reasoning-effort", choices=("minimal", "low", "medium", "high", "xhigh"))
    parser.add_argument("--timeout-s", type=float, default=3600, help="Socket timeout per inference call.")
    parser.add_argument("--proxy-bind", default="127.0.0.1", help="IP to bind the transient reply logger.")
    parser.add_argument("--proxy-host", help="IP/name reachable from the task Docker network.")
    parser.add_argument("--harbor", default="harbor", help="Harbor 0.29.0 executable.")
    parser.add_argument("--docker-storage", type=Path, help="Docker data-root for free-space accounting.")
    args = parser.parse_args()
    upstream = urlsplit(args.upstream)
    if (
        upstream.scheme not in ("http", "https")
        or not upstream.hostname
        or upstream.path.rstrip("/") != "/v1"
        or upstream.username
        or upstream.password
        or upstream.query
        or upstream.fragment
    ):
        parser.error("--upstream must be an HTTP(S) URL ending in /v1 without credentials, query or fragment.")
    if min(args.parallel, args.decode_tps, args.prefill_tps, args.timeout_s, args.context_window) <= 0:
        parser.error("Rates, concurrency, timeout and context must be positive.")
    if args.top_k is not None and args.top_k < 0:
        parser.error("--top-k must be zero or greater.")
    if args.max_new_tokens is not None and args.max_new_tokens < 1:
        parser.error("--max-new-tokens must be positive.")
    if args.mode != "plan" and args.output is None:
        parser.error("--output is required for an attempt.")
    if args.suite == "terminal-bench-2.1" and args.mode != "plan":
        parser.error("Use terminal-bench-2.1-subset for development agent runs.")
    if args.mode == "run" and not args.suite.startswith("gpqa") and not args.proxy_host:
        parser.error("Pass the transient proxy's Docker-reachable interface with --proxy-host.")
    if args.mode == "run" and not args.suite.startswith("gpqa") and args.proxy_bind.startswith("127."):
        parser.error("Bind the reply logger to a Docker-reachable host interface for agent jobs.")
    if args.swe10_workers is not None and (
        args.suite != "swe100"
        or not 1 <= args.swe10_workers <= min(args.parallel, 10)
        or args.budget_hours is None
        or not math.isfinite(args.budget_hours)
        or args.budget_hours <= 0
    ):
        parser.error(
            "--swe10-workers needs SWE-100, positive --budget-hours and 1 to min(10, --parallel) initial workers"
        )
    if args.suite == "swe-short" and args.parallel != 1:
        parser.error("The easy and hard SWE smoke tasks run serially.")
    return args


def gpqa_level(row):
    indices = [
        GPQA_LEVELS.index(level)
        for suffix in ("EV_1", "EV_2")
        if (level := row.get(f"Question Difficulty_{suffix}", "").strip()) in GPQA_LEVELS
    ]
    if not indices:
        return "Unrated"
    return GPQA_LEVELS[round(sum(indices) / len(indices))]


def gpqa_tasks(path, short, source):
    if path is None:
        if short:
            return [{"id": task["record_id"], "difficulty": task["level"]} for task in source["gpqa10"]]
        return []
    with path.open(newline="", encoding="utf-8-sig") as handle:
        dataset = list(csv.DictReader(handle))
    required = {
        "Record ID",
        "Question",
        "Correct Answer",
        "Incorrect Answer 1",
        "Incorrect Answer 2",
        "Incorrect Answer 3",
        "Question Difficulty_EV_1",
        "Question Difficulty_EV_2",
    }
    if len(dataset) != 198 or required.difference(dataset[0]):
        raise ValueError("Expected the original 198-row GPQA Diamond CSV with validator difficulty columns.")
    if len({row["Record ID"] for row in dataset}) != 198:
        raise ValueError("GPQA Diamond record IDs must be unique.")
    known = {}
    for task in source["gpqa10"]:
        if dataset[task["row"]]["Record ID"] != task["record_id"]:
            raise ValueError(f"GPQA Diamond revision/order mismatch at row {task['row']}.")
        known[task["record_id"]] = task["level"]
    rows = [dataset[task["row"]] for task in source["gpqa10"]] if short else dataset
    return [
        {
            "id": row["Record ID"],
            "difficulty": known.get(row["Record ID"]) or gpqa_level(row),
            "domain": row.get("High-level domain"),
            **gpqa_question(row),
        }
        for row in rows
    ]


def gpqa_question(row):
    keys = ["Correct Answer", "Incorrect Answer 1", "Incorrect Answer 2", "Incorrect Answer 3"]
    letters = "ABCD"
    random.Random(f"20261202:{row['Record ID']}").shuffle(keys)
    choices = "\n".join(f"({letter}) {row[key].strip()}" for letter, key in zip(letters, keys))
    prompt = (
        f"What is the correct answer to this question?\n\n{row['Question'].strip()}\n\n"
        f"Choices\n{choices}\n\nEnd your response with a line of the form 'Final answer: X', "
        "where X is one of A, B, C or D."
    )
    return {"prompt": prompt, "expected": letters[keys.index("Correct Answer")]}


def plan_for(args):
    recipe = read_json(HERE / "recipe.json")
    tasks = read_json(HERE / "tasks.json")
    sampling = dict(recipe["sampling"])
    if args.top_k is not None:
        sampling["top_k"] = args.top_k
    if args.reasoning_effort:
        sampling["reasoning_effort"] = args.reasoning_effort
    if args.suite.startswith("gpqa"):
        family = "gpqa"
        selected = gpqa_tasks(args.dataset_path, args.suite == "gpqa10", tasks["gpqa"])
        task_count = 10 if args.suite == "gpqa10" else 198
        dataset = tasks["gpqa"]["dataset"] + "@" + tasks["gpqa"]["revision"]
    elif args.suite.startswith("swe"):
        family = "swe"
        selected = list(tasks["swe"]["short" if args.suite == "swe-short" else "swe100"])
        if args.suite == "swe10":
            selected = selected[:10]
        task_count = len(selected)
        dataset = recipe["benchmarks"][family]["dataset"]
    else:
        family = "terminal"
        selected = recipe["benchmarks"][family]["subset"] if args.suite.endswith("-subset") else []
        task_count = len(selected) if selected else 89
        dataset = recipe["benchmarks"][family]["dataset"]
    benchmark = dict(recipe["benchmarks"][family])
    cap = args.max_new_tokens if args.max_new_tokens is not None else benchmark["max_new_tokens"]
    if cap >= args.context_window:
        raise ValueError("The served context must accommodate the output cap and input.")
    output = task_count * benchmark["output_tokens_per_task"]
    prefill = task_count * benchmark["new_prefill_tokens_per_task"]
    model_hours = (output / args.decode_tps + prefill / args.prefill_tps) / 3600
    baseline = {**recipe["sampling"], "max_new_tokens": benchmark["max_new_tokens"]}
    resolved = {**sampling, "max_new_tokens": cap}
    public_tasks = [{key: task[key] for key in ("id", "difficulty", "domain") if key in task} for task in selected]
    plan = {
        "suite": args.suite,
        "family": family,
        "dataset": dataset,
        "task_count": task_count,
        "tasks": public_tasks,
        "recipe": benchmark,
        "resolved_sampling": sampling,
        "max_new_tokens": cap,
        "recipe_overrides": {key: value for key, value in resolved.items() if baseline[key] != value},
        "context_window": args.context_window,
        "concurrency": min(args.parallel, task_count),
        "server": read_json(args.server_config) if args.server_config else None,
        "upstream": args.upstream,
        "served_model": args.model,
        "checkpoint_revision": recipe["model_revision"],
        "harbor_version": recipe["harbor_version"] if family != "gpqa" else None,
        "estimate": {
            "decode_tps": args.decode_tps,
            "prefill_tps": args.prefill_tps,
            "output_tokens": output,
            "new_prefill_tokens": prefill,
            "model_hours": model_hours,
            "budget_hours": args.budget_hours,
            "within_budget_before_harness_overhead": args.budget_hours is None or model_hours <= args.budget_hours,
        },
    }
    if args.swe10_workers is not None:
        plan["swe10_workers"] = args.swe10_workers
        plan["swe10_time_margin"] = 1.2
    if family == "gpqa" and args.dataset_path:
        plan["dataset_sha256"] = hashlib.sha256(args.dataset_path.read_bytes()).hexdigest()
    return plan, selected


def request_chat(address, token, task_id, messages, cap, timeout):
    payload = {"messages": messages, "max_tokens": cap, "stream": True}
    request = Request(
        f"http://{address[0]}:{address[1]}/v1/chat/completions",
        data=json.dumps(payload).encode(),
        headers={"Authorization": f"Bearer {token}", "Content-Type": "application/json", "X-Eval-Task": task_id},
    )
    reply = Reply()
    start = time.monotonic()
    with urlopen(request, timeout=timeout) as response:
        for line in response:
            if line.startswith(b"data:"):
                item = line[5:].strip()
                if item == b"[DONE]":
                    reply.done = True
                else:
                    reply.accept(json.loads(item), time.monotonic() - start)
    return reply


def gpqa_answer(reply, expected):
    chosen = ANSWER.findall("".join(reply.content))
    match = chosen[-1].upper() if chosen else None
    valid = reply.done and reply.finish_reason in {"stop", "length"}
    return {"selected": match, "expected": expected, "passed": valid and match == expected, "unscored": not valid}


def gpqa_run(args, plan, tasks, address, token):
    def evaluate(task):
        base = {"task_id": task["id"], "difficulty": task["difficulty"]}
        try:
            reply = request_chat(
                address,
                token,
                task["id"],
                [{"role": "user", "content": task["prompt"]}],
                plan["max_new_tokens"],
                args.timeout_s,
            )
            return {**base, "response_id": reply.id, **gpqa_answer(reply, task["expected"])}
        except (OSError, ValueError) as error:
            return {**base, "passed": False, "unscored": True, "exception": type(error).__name__}

    with concurrent.futures.ThreadPoolExecutor(max_workers=plan["concurrency"]) as pool:
        futures = [pool.submit(evaluate, task) for task in tasks]
        for job in concurrent.futures.as_completed(futures):
            log_line(args.output / "answers.jsonl", job.result())


def capture_metrics(args, timing):
    if args.sampling_counts is not None:
        if not args.sampling_counts.is_file():
            raise FileNotFoundError(args.sampling_counts)
        sys.path.insert(0, str(HERE.parent))
        try:
            from serving.counters import read_counts
        finally:
            sys.path.pop(0)
        write_json(args.output / f"sampling-{timing}.json", read_counts(args.sampling_counts))
    key = os.environ.get("OPENAI_API_KEY")
    headers = {"Authorization": f"Bearer {key}"} if key else {}
    url = args.upstream.rstrip("/").removesuffix("/v1") + "/metrics"
    try:
        with urlopen(Request(url, headers=headers), timeout=15) as response:
            (args.output / f"metrics-{timing}.txt").write_bytes(response.read())
    except OSError as error:
        log_line(args.output / "events.jsonl", {"metrics": timing, "error": type(error).__name__})


def available_ram():
    for line in Path("/proc/meminfo").read_text().splitlines():
        if line.startswith("MemAvailable:"):
            return int(line.split()[1]) * 1024
    return None


def dataset_images(root, tasks):
    images = {}
    if root is not None:
        for task in tasks:
            config_path = root / task["id"] / "task.toml"
            config = tomllib.loads(config_path.read_text())
            environment = config.get("environment", {})
            dockerfile = config_path.parent / "environment" / "Dockerfile"
            base_images = []
            if dockerfile.is_file():
                base_images = re.findall(r"(?im)^FROM\s+(?:--platform=\S+\s+)?(\S+)", dockerfile.read_text())
            images[task["id"]] = {
                "base_images": base_images,
                "task_toml_sha256": hashlib.sha256(config_path.read_bytes()).hexdigest(),
                "docker_image": environment.get("docker_image"),
                "task_agent_timeout_s": config.get("agent", {}).get("timeout_sec"),
                "task_network": environment.get("network_mode") or environment.get("allow_internet", "default"),
            }
    return images


def preflight(args, plan, address, token):
    reply = request_chat(
        address,
        token,
        "preflight",
        [{"role": "user", "content": "Reply with the word ready."}],
        16,
        min(args.timeout_s, 120),
    )
    if not reply.id or not reply.usage or not reply.done or not reply.finish_reason or reply.first_token_s is None:
        raise RuntimeError("Reply preflight requires streamed content, response ID, usage and finish reason.")
    if not reply.content and not reply.reasoning:
        raise RuntimeError("Reply preflight received no model-written content.")
    return {
        "response_id": reply.id,
        "finish_reason": reply.finish_reason,
        "usage": reply.usage,
        "first_token_s": reply.first_token_s,
        "available_ram_bytes": available_ram(),
        "output_filesystem_free_bytes": shutil.disk_usage(args.output).free,
        "docker_storage_free_bytes": shutil.disk_usage(args.docker_storage).free if args.docker_storage else None,
        "server_config_captured": plan["server"] is not None,
    }


def harbor_command(args, plan, address, tasks):
    benchmark = plan["recipe"]
    # The OpenAI provider prefix is Harbor/LiteLLM metadata. The proxy pins the actual served name.
    model = f"openai/{args.model}"
    command = [
        args.harbor,
        "run",
        "--agent",
        benchmark["agent"],
        "--model",
        model,
        "--base-url",
        f"http://{args.proxy_host}:{address[1]}/v1",
        "--api-format",
        "openai_chat_completions",
        "--api-key-name",
        "INKLING_EVAL_PROXY_KEY",
        "--env",
        "docker",
        "--n-concurrent",
        str(plan["concurrency"]),
        "--n-samples",
        "1",
        "--jobs-dir",
        str(args.output / "harbor"),
        "--ak",
        f"version={benchmark['agent_version']}",
    ]
    if args.dataset_path:
        command.extend(("--path", str(args.dataset_path.resolve())))
    else:
        command.extend(("--dataset", plan["dataset"]))
    if plan["family"] == "swe":
        config = args.output / "mini-swe.json"
        write_json(
            config,
            {
                "agent": {"step_limit": benchmark["max_turns"]},
                "model": {"model_kwargs": {"max_tokens": plan["max_new_tokens"]}},
            },
        )
        command.extend(("--ak", f"config_file={config.resolve()}"))
    else:
        command.extend(
            (
                "--effort",
                plan["resolved_sampling"]["reasoning_effort"],
                "--ak",
                f"max_output_tokens={plan['max_new_tokens']}",
                "--ak",
                f"context_window={plan['context_window']}",
            )
        )
    for task in tasks:
        command.extend(("--include-task-name", task["id"]))
    return command


def harbor_groups(suite, tasks):
    if suite == "swe-short":
        return [[task] for task in tasks]
    if suite == "swe100":
        if len(tasks) != 100 or len({task["id"] for task in tasks}) != 100:
            raise ValueError("Expected 100 distinct SWE tasks")
        return [tasks[:10], tasks[10:]]
    return [tasks]


def swe_checkpoint(root, tasks, elapsed):
    """Report preliminary raw results. All ten remain in the final audit."""
    results = harbor_trials(root, tasks, "swe")
    passed = {key for key, result in results.items() if result["passed"]}
    summary = {
        "raw": summarize(tasks, passed),
        "elapsed_hours": elapsed / 3600,
        "missing": [task["id"] for task in tasks if task["id"] not in results],
        "unscored": [key for key, result in results.items() if result["unscored"]],
    }
    write_json(root / "swe10-checkpoint.json", summary)
    print("SWE-10 before audit", json.dumps(summary), flush=True)


def group_concurrency(plan, first_ten_seconds=None):
    """Fix the remaining SWE concurrency once, based only on first-group wall time."""
    maximum = plan["concurrency"]
    if "swe10_workers" not in plan:
        return maximum
    initial = plan["swe10_workers"]
    if first_ten_seconds is None:
        return initial
    projected = first_ten_seconds * 10 * plan["swe10_time_margin"]
    return maximum if projected > plan["estimate"]["budget_hours"] * 3600 else initial


def harbor_run(args, plan, tasks, address, token):
    version = subprocess.check_output([args.harbor, "--version"], text=True).strip()
    if not re.search(rf"(?<!\d){re.escape(plan['harbor_version'])}(?![\d.])", version):
        raise ValueError(f"Pinned Harbor {plan['harbor_version']} required. Installed {version!r}.")
    groups = harbor_groups(args.suite, tasks)
    env = {
        key: os.environ[key]
        for key in (
            "HOME",
            "PATH",
            "LANG",
            "LC_ALL",
            "USER",
            "TERM",
            "XDG_RUNTIME_DIR",
            "DOCKER_CONFIG",
            "UV_CACHE_DIR",
        )
        if key in os.environ
    }
    env["INKLING_EVAL_PROXY_KEY"] = token
    env["PYTHONPATH"] = str(HERE) + os.pathsep + env.get("PYTHONPATH", "")
    started = time.monotonic()
    first_ten_seconds = None
    for part, group in enumerate(groups, 1):
        workers = group_concurrency(plan, first_ten_seconds)
        if "swe10_workers" in plan:
            plan.setdefault("group_workers", []).append(workers)
            write_json(args.output / "plan.json", plan)
        command = harbor_command(args, dict(plan, concurrency=workers), address, group)
        command.extend(("--job-name", f"{args.suite}-{part:02d}"))
        log_line(args.output / "events.jsonl", {"command": command})
        subprocess.run(command, env=env, check=True)
        if args.suite == "swe100" and part == 1:
            first_ten_seconds = time.monotonic() - started
            swe_checkpoint(args.output, group, first_ten_seconds)


def main():
    if sys.argv[1:3] == ["run", "card"]:
        from card import main as run_card

        return run_card(sys.argv[3:])

    args = parse_args()
    plan, tasks = plan_for(args)
    if args.mode == "plan":
        print(json.dumps(plan, ensure_ascii=False, indent=2))
        return
    if args.mode == "run" and len(tasks) != plan["task_count"]:
        raise ValueError("This run needs the pinned authorized GPQA Diamond CSV.")
    if args.mode == "run" and not plan["estimate"]["within_budget_before_harness_overhead"]:
        raise ValueError("The estimated model time exceeds the attempted budget.")
    args.output.mkdir(parents=True, exist_ok=False)
    args.output = args.output.resolve()
    plan["started_at"] = datetime.now(timezone.utc).isoformat()
    plan["mode"] = args.mode
    write_json(args.output / "plan.json", plan)
    start_time = time.monotonic()
    try:
        if plan["family"] != "gpqa":
            plan["task_images"] = dataset_images(args.dataset_path, tasks)
            if args.proxy_host:
                plan["task_endpoint_host"] = args.proxy_host
        with proxy(
            args.upstream,
            (args.proxy_bind, 0),
            args.model,
            plan["resolved_sampling"],
            plan["max_new_tokens"],
            args.output,
            args.timeout_s,
            os.environ.get("OPENAI_API_KEY"),
        ) as (bound_address, token):
            bench_address = ("127.0.0.1", bound_address[1]) if args.proxy_bind == "0.0.0.0" else bound_address
            details = preflight(args, plan, bench_address, token)
            write_json(args.output / "preflight.json", details)
            if args.mode == "run":
                capture_metrics(args, "before")
                try:
                    if plan["family"] == "gpqa":
                        gpqa_run(args, plan, tasks, bench_address, token)
                    else:
                        harbor_run(args, plan, tasks, bound_address, token)
                finally:
                    capture_metrics(args, "after")
        plan["status"] = "finished"
    except BaseException as error:
        plan["status"] = "failed"
        plan["error"] = type(error).__name__
        raise
    finally:
        plan["elapsed_hours"] = (time.monotonic() - start_time) / 3600
        write_json(args.output / "plan.json", plan)
        if args.mode == "run":
            summary = generate(args.output)
            if plan["status"] == "finished" and (summary["missing_results"] or summary["unscored_results"]):
                plan["status"] = "incomplete"
                write_json(args.output / "plan.json", plan)
                raise SystemExit("The attempt has missing or unscored tasks. See summary.json.")


if __name__ == "__main__":
    main()
