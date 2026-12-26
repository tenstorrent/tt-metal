# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0
"""Summarize partial or finished reply logs, without printing prompts or replies."""

import argparse
import json
from collections import Counter, defaultdict
from pathlib import Path

from score import flags


def covered_seconds(spans):
    """Measure the union of possibly concurrent server requests."""
    elapsed = end = 0
    for start, duration in sorted(spans):
        elapsed += max(0.0, start + duration - max(end, start))
        end = max(end, start + duration)
    return elapsed


def progress(out):
    groups = defaultdict(list)
    spans = []
    with (out / "replies.jsonl").open() as log:
        for line in log:
            if not line.endswith("\n"):
                break  # An active relay is still appending the last record.
            item = json.loads(line)
            item.pop("request", None)
            if item["task"] != "probe":
                groups[int(item["task"])].append(item)
                spans.append((item["timestamp"], item["elapsed"]))

    tasks = {}
    totals = Counter()
    for task, turns in sorted(groups.items()):
        count, finished, tools = Counter(), Counter(), Counter()
        warnings = defaultdict(list)
        previous = 0
        for i, reply in enumerate(sorted(turns, key=lambda x: x["timestamp"])):
            count["turns"] += 1
            usage = reply.get("usage") or {}
            prompt = usage.get("prompt_tokens", 0)
            cached = (usage.get("prompt_tokens_details") or {}).get("cached_tokens")
            count["generated"] += usage.get("completion_tokens", 0)
            count["prompt"] += prompt
            count["cached"] += cached or 0
            count["max_prompt"] = max(count["max_prompt"], prompt)
            count["elapsed_sum"] += reply["elapsed"]
            if cached is None:
                count["unknown_cache"] += 1
            else:
                aligned = max(0, (previous - 1) // 128 * 128)
                count["uncached"] += prompt - cached
                if aligned > 0:
                    count["reuse_candidates"] += 1
                    if cached < aligned:
                        warnings["prior aligned prefix missed"].append(i)
                        count["prior_aligned_tokens_missed"] += aligned - cached
            previous = prompt
            for name in flags(reply):
                warnings[name].append(i)
            finished[reply.get("finish_reason") or "unavailable"] += 1
            msg = reply.get("message") or {}
            if msg.get("reasoning") or msg.get("reasoning_content"):
                count["thinking_turns"] += 1
            for call in msg.get("tool_calls") or []:
                tools[call["function"]["name"]] += 1
        totals.update({k: v for k, v in count.items() if k != "max_prompt"})
        outcome = out / str(task) / "outcome.json"
        status = "pending"
        if outcome.is_file():
            row = json.loads(outcome.read_text())
            status = "error" if "error" in row else ("raw pass" if row["pass"] else "miss")
        tasks[task] = dict(status=status, counts=count, finish=finished, tool_calls=tools, flagged_turns=warnings)

    covered = covered_seconds(spans)
    complete = not totals["unknown_cache"] and totals["prompt"]
    return dict(
        counts=totals,
        request_seconds=covered,
        generated_per_active_second=totals["generated"] / covered if covered else None,
        prefix_hit_ratio=totals["cached"] / totals["prompt"] if complete else None,
        tasks=tasks,
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("out", type=Path)
    args = parser.parse_args()
    print(json.dumps(progress(args.out), indent=2))
