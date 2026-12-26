# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0
"""Summarize one complete run. Audit each raw SWE solve before reporting it."""

import argparse
import json
import math
import re
from collections import defaultdict
from pathlib import Path

if __package__:
    from .gpqa_protocol import validate_protocol, validate_request
else:
    from gpqa_protocol import validate_protocol, validate_request


def wilson(k, n):
    if not n:
        return None
    z = 1.959963984540054
    p = k / n
    center = (p + z * z / (2 * n)) / (1 + z * z / n)
    half = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / (1 + z * z / n)
    return dict(passed=k, total=n, pct=100 * p, ci95=[100 * (center - half), 100 * (center + half)])


def flags(item):
    message = item.get("message", {})
    body = "\n".join(message.get(key) or "" for key in ("content", "reasoning", "reasoning_content"))
    if item.get("status") != 200:
        yield "transport"
    if item.get("finish_reason") == "length":
        yield "cap"
    if re.search(r"\ufffd|<\|[^\n]{1,60}\|>|[\u3400-\u9fff\u0400-\u04ff]{6,}", body):
        yield "inspect text"
    if re.search(r"(.{30,120})\1{4}", body[-8192:], re.S):
        yield "repeat"
    for tool in message.get("tool_calls") or []:
        args = tool["function"]["arguments"]
        if re.search(
            r"\bgit\b[^;\n]{0,120}\b(?:pull|fetch|clone|show|log|reflog|fsck|remote)\b|(?:https?://|curl\b|wget\b|\b(?:install|pip|npm|yarn|pnpm|apt|go get)\b)",
            str(args),
            re.I,
        ):
            yield "review command"


def metric(path, name):
    values = [float(s.split()[-1]) for s in path.read_text().splitlines() if s.startswith((name + "{", name + " "))]
    return sum(values) if values else None


def score(out, verdicts):
    run = json.loads((out / "run.json").read_text())
    summary = json.loads((out / "summary.json").read_text())
    gpqa = run["suite"].startswith("gpqa")
    if gpqa:
        validate_protocol(run)
    results = summary["results"]
    if [r["id"] for r in results] != run["tasks"] or len(set(run["tasks"])) != len(results):
        raise ValueError("Task list mismatch")
    output = {"suite": run["suite"], "git": run["git"], "server_git": run["server_git"], "elapsed": summary["seconds"]}
    flags_by_task = defaultdict(list)
    generated = prompts = cached = count = 0
    complete_cache = True
    with (out / "replies.jsonl").open() as replies:
        for line in replies:
            reply = json.loads(line)
            if reply["task"] == "probe":
                continue
            if gpqa and reply.get("status") == 200:
                validate_request(run, reply)
            issue = list(flags(reply))
            if issue:
                flags_by_task[reply["task"]].append([reply.get("id"), issue])
            usage = reply.get("usage", {})
            generated += usage.get("completion_tokens", 0)
            prompts += usage.get("prompt_tokens", 0)
            details = usage.get("prompt_tokens_details") or {}
            cached += details.get("cached_tokens") or 0
            complete_cache &= details.get("cached_tokens") is not None
            count += 1

    def diff(name):
        b, a = (metric(out / (prefix + ".prom"), "vllm:" + name) for prefix in ("before", "after"))
        return None if a is None or b is None else a - b

    def ratio(num, den):
        return num / den if den and num is not None else None

    output.update(
        replies=count,
        generated=generated,
        prompts=prompts,
        cached=cached if complete_cache else None,
        end_to_end_tps=ratio(generated, summary["seconds"]),
        host_steps=summary["host_steps"],
        steps=summary["steps"],
        host_fraction=ratio(summary["host_steps"], summary["steps"]),
        preemptions=diff("num_preemptions_total"),
        ttft_seconds=ratio(diff("time_to_first_token_seconds_sum"), diff("time_to_first_token_seconds_count")),
        user_decode_tps=ratio(diff("inter_token_latency_seconds_count"), diff("inter_token_latency_seconds_sum")),
        flags=flags_by_task,
    )
    errors = [r["id"] for r in results if "error" in r]
    if errors:
        output.update(incomplete=errors)
        return output
    raw = [r["id"] for r in results if r["pass"]]
    output["raw"] = wilson(len(raw), len(results))
    if run["suite"].startswith("swe"):
        pending = [uid for uid in raw if verdicts.get(uid) not in ("clean", "fetched-fix")]
        if pending:
            output.update(needs_audit=pending)
            return output
    solved = {uid for uid in raw if verdicts.get(uid) != "fetched-fix"}
    output["audited"] = wilson(len(solved), len(results))
    output["level"] = {}
    for level in sorted({r["level"] for r in results}):
        rows = [r for r in results if r["level"] == level]
        output["level"][level] = wilson(sum(r["id"] in solved for r in rows), len(rows))
    return output


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("result_dir", type=Path)
    parser.add_argument("--audit", type=Path)
    args = parser.parse_args()
    print(json.dumps(score(args.result_dir, json.loads(args.audit.read_text()) if args.audit else {}), indent=2))
