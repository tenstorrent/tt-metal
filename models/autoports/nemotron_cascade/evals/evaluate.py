# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0
"""Run exactly one pinned eval against a local Cascade vLLM server."""

import argparse
import csv
import hashlib
import json
import os
import random
import re
import shutil
import struct
import subprocess
import time
import traceback
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import httpx
from accounting import counters
from gpqa_protocol import MAX_TOKENS, PROTOCOL, USERS, validate_stream_ids
from prepare import HERE, TASKS
from relay import relay
from trials import jobs, trial


def diamond(path, short):
    spec = TASKS["gpqa"]
    if path is None:
        from datasets import load_dataset

        rows = load_dataset("Idavidrein/gpqa", "gpqa_diamond", split="train", revision=spec["revision"])
    else:
        with path.open(encoding="utf-8-sig", newline="") as f:
            rows = list(csv.DictReader(f))
    if len(rows) != 198 or any(rows[s["row"]]["Record ID"] != s["record_id"] for s in spec["short"]):
        raise ValueError("Wrong GPQA Diamond revision or row order")
    selected = [s["row"] for s in spec["short"]] if short else spec["long_rows"]
    levels = ["Easy undergraduate level", "Hard undergraduate level", "Hard graduate level", "Post-graduate level"]
    frozen = json.loads((HERE / "gpqa_ids.json").read_text())
    if frozen["revision"] != spec["revision"] or len(frozen["rows"]) != len(rows):
        raise ValueError("GPQA manifest revision mismatch")
    if sorted(spec["long_rows"]) != list(range(198)):
        raise ValueError("Expected all 198 GPQA Diamond rows once")
    tasks = []
    for i in selected:
        r = rows[i]
        options = [r["Correct Answer"]] + [r[f"Incorrect Answer {j}"] for j in (1, 2, 3)]
        indices = list(range(4))
        random.Random(f"options:{TASKS['seed']}:{i}").shuffle(indices)
        choices = "\n".join(f"{letter}. {options[j]}" for letter, j in zip("ABCD", indices, strict=True))
        prompt = f"Choose the single correct answer. End your reply with Answer: X where X is A, B, C or D.\n\n{r['Question']}\n\n{choices}"
        ratings = [(r.get(f"Question Difficulty_EV_{j}") or "").strip() for j in (1, 2)]
        valid = [k for v in ratings for k, name in enumerate(levels) if v.startswith(name)]
        level = levels[round(sum(valid) / len(valid))] if valid else "unrated"
        tasks.append(
            dict(
                kind="gpqa",
                id=r["Record ID"],
                prompt=prompt,
                answer="ABCD"[indices.index(0)],
                level=level,
                domain=r.get("High-level domain"),
            )
        )
        expected = frozen["rows"][i]
        if r["Record ID"] != expected["id"] or hashlib.sha256(prompt.encode()).hexdigest() != expected["prompt_sha256"]:
            raise ValueError(f"GPQA row or prompt changed at index {i}")
    if len({t["id"] for t in tasks}) != (10 if short else 198):
        raise ValueError("Duplicate or missing GPQA Record ID")
    return tasks


def ask(url, model, prompt, cap):
    data = dict(
        model=model,
        messages=[dict(role="user", content=prompt)],
        temperature=1.0,
        top_p=0.95,
        top_k=-1,
        max_tokens=cap,
        stream=True,
        stream_options={"include_usage": True},
    )
    answer = []
    done = False
    with httpx.stream("POST", url + "/chat/completions", json=data, trust_env=False, timeout=7200) as response:
        response.raise_for_status()
        for line in response.iter_lines():
            if line == "data: [DONE]":
                done = True
                continue
            if line.startswith("data: "):
                for c in json.loads(line[6:])["choices"]:
                    answer.append(c["delta"].get("content") or "")
    if not done:
        raise RuntimeError("Missing stream terminator")
    return "".join(answer)


def grade(text, answer):
    message = text.split("</think>")[-1].replace("*", "").strip()
    match = re.search(r"(?:^|\n)\s*(?:final\s+)?answer\s*:\s*\(?([A-D])\)?[.!]?\s*$", message, re.I)
    return bool(match and match[1].upper() == answer)


def snapshot(args, label):
    data = httpx.get(f"http://127.0.0.1:{args.port}/metrics", trust_env=False).raise_for_status().text
    (args.out / f"{label}.prom").write_text(data)
    return struct.unpack("<QQ", args.counts.read_bytes())


def run(args):
    if args.suite.startswith("gpqa"):
        if args.users != USERS:
            raise ValueError(f"GPQA {PROTOCOL} requires {USERS} concurrent clients")
        tasks = diamond(args.csv, args.suite == "gpqa10")
    else:
        tasks = jobs(args.suite)
    args.out.mkdir(parents=True, exist_ok=False)
    if shutil.disk_usage(args.out).free < (30 << 30):
        raise RuntimeError("Insufficient space for evaluation")
    with (args.counts.parent / "job.log").open() as log:
        server_git = log.readline().split()[0]
    if not re.fullmatch("[a-f0-9]{40}", server_git):
        raise ValueError("Unknown server commit")
    serve_script = args.counts.parent / "models/autoports/nemotron_cascade/serving/serve.sh"
    shutil.copy(serve_script, args.out / "serve.sh")
    config = dict(
        vars(args),
        server_git=server_git,
        server_switches={
            k: os.environ[k]
            for k in (
                "CASCADE_BULK",
                "CASCADE_FP32_RESIDUAL",
                "CASCADE_BFP8_HEAD",
                "CASCADE_EXPERT_PRECISION",
                "CASCADE_DEVICE_PREFILL",
                "CASCADE_TRACE_PROMPT_SAMPLER",
                "CASCADE_WEIGHT_CACHE",
                "CASCADE_DIAG_B16",
                "CASCADE_PROFILE_PREFILL",
                "CASCADE_PROFILE_PREFILL_EVENTS",
                "CASCADE_PROFILE_DECODE",
            )
            if k in os.environ
        },
        network="open" if args.suite in ("swe2", "swe30", "terminal") else "local",
        agent_steps=250 if args.suite in ("swe2", "swe30", "terminal") else (200 if args.suite == "tau" else 1),
        selection_sha256=hashlib.sha256((HERE / "tasks.json").read_bytes()).hexdigest(),
        temperature=1.0,
        top_p=0.95,
        top_k=-1,
        thinking="server default",
        max_tokens=65536,
        git=args.harness_git or subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=HERE, text=True).strip(),
        tasks=[t["id"] for t in tasks],
    )
    if args.suite.startswith("gpqa"):
        config.update(
            gpqa_protocol=PROTOCOL,
            max_tokens=MAX_TOKENS,
            dataset="Idavidrein/gpqa",
            split="gpqa_diamond/train",
            revision=TASKS["gpqa"]["revision"],
            prompt_manifest_sha256=hashlib.sha256((HERE / "gpqa_ids.json").read_bytes()).hexdigest(),
            prompt_hashes=[hashlib.sha256(t["prompt"].encode()).hexdigest() for t in tasks],
        )
    worker_seed = TASKS["seed"]
    replica = int(os.environ.get("CASCADE_TAU_REPLICATE", "0"))
    if replica not in (0, 1, 2):
        raise ValueError("Only the two predeclared Tau3 replications are supported")
    if replica:
        if args.suite != "tau" or len(tasks) != 20:
            raise ValueError("The independent replication requires the full 20-task Tau3 list")
        worker_seed += replica * len(tasks)
        config.update(tau_replication=replica, worker_seeds=list(range(worker_seed, worker_seed + len(tasks))))
    if args.suite == "tau":
        config.update(
            user_temperature=1.0,
            judge_temperature=0.0,
            history="retain matched reasoning for the same speaker and trial",
        )
    (args.out / "run.json").write_text(json.dumps(config, indent=2, default=str))
    with relay(
        args.port,
        args.model,
        args.out,
        capture_ids=args.suite in ("swe2", "tau"),
        stream_ids=args.suite.startswith("gpqa"),
        cancel_disconnected=args.suite == "terminal",
        tau_history=args.suite == "tau",
    ) as url:
        ask(url + "/probe/v1", args.model, "Say hello.", 8)
        probe = json.loads((args.out / "replies.jsonl").read_text())
        if not (
            probe["id"]
            and probe["usage"]["completion_tokens"]
            and probe["usage"]["prompt_tokens"]
            and probe["finish_reason"]
            and probe.get("ttft")
            and any(probe["message"].values())
        ):
            raise RuntimeError("Reply logging or streaming is incomplete")
        if args.suite.startswith("gpqa"):
            validate_stream_ids(probe)
        before = snapshot(args, "before")
        initial = counters(args.counts.parent)
        begin = time.perf_counter_ns()
        start = time.monotonic()

        def attempt(item):
            i, job = item
            dest = args.out / str(i)
            dest.mkdir()
            result = {k: job[k] for k in ("id", "level", "domain", "repo", "image", "timeout", "verify") if k in job}
            result["task"] = i
            then = time.monotonic()
            try:
                endpoint = f"{url}/{i}/v1"
                if job["kind"] == "gpqa":
                    answer = ask(endpoint, args.model, job["prompt"], MAX_TOKENS)
                    result["pass"] = grade(answer, job["answer"])
                else:
                    result["pass"] = trial(dict(job, model=args.model, url=endpoint, seed=worker_seed + i), dest)
            except Exception:
                result.update(error=traceback.format_exc())
            result["elapsed"] = time.monotonic() - then
            (dest / "outcome.json").write_text(json.dumps(result, indent=2))
            print(i, result["id"], result.get("pass", "ERROR"), round(result["elapsed"], 1), flush=True)
            return result

        with ThreadPoolExecutor(max_workers=args.users) as executor:
            results = list(executor.map(attempt, enumerate(tasks)))
        elapsed = time.monotonic() - start
        end = time.perf_counter_ns()
        final = counters(args.counts.parent)
        if initial.keys() != final.keys():
            raise RuntimeError("Counters changed during evaluation")
        delta = {k: final[k] - initial[k] for k in final}
        after = snapshot(args, "after")
    (args.out / "summary.json").write_text(
        json.dumps(
            dict(
                seconds=elapsed,
                period_ns=[begin, end],
                prefill_counters=delta,
                host_steps=after[0] - before[0],
                steps=after[1] - before[1],
                results=results,
            ),
            indent=2,
        )
    )
    if any("error" in r for r in results):
        raise RuntimeError("Incomplete trial set, inspect outcome.json")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("suite", choices=("gpqa10", "gpqa198", "swe2", "swe30", "terminal", "tau"))
    parser.add_argument("--port", type=int, default=8394)
    parser.add_argument("--model", default="nemotron-cascade-3")
    parser.add_argument("--harness-git", help="Pinned evaluator revision inside a job.py snapshot")
    parser.add_argument("--counts", type=Path, required=True)
    parser.add_argument("--csv", type=Path)
    parser.add_argument("--users", type=int, choices=range(1, 17))
    parser.add_argument("--out", type=lambda s: Path(s).resolve(), required=True)
    options = parser.parse_args()
    if options.users is None:
        options.users = USERS if options.suite.startswith("gpqa") else 1 if options.suite == "terminal" else 4
    run(options)
