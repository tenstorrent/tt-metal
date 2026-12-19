# SPDX-License-Identifier: Apache-2.0
"""Index every tool call for manual SWE review. Never assigns a verdict."""
import argparse
import json
import re
from collections import Counter
from pathlib import Path

from .scan import RETRIEVAL

OPERATIONS = re.compile(
    r"\b(?:git|gh|hub|svn|hg|scp|sftp|rsync|ftp|ssh|nc|ncat|aria2c|fetch|download|"
    r"pip\d*|uv|conda|mamba|easy_install|poetry|npm|yarn|cargo|bundle|apk|apt(?:-get)?|"
    r"socket|urllib|urlretrieve|requests|httpx|aiohttp|http\.client|http_proxy|"
    r"subprocess|popen|os\.system|eval|base64|__import__|importlib)\b|/dev/tcp|://",
    re.I,
)
TRANSFER = re.compile(
    r"\b(?:cloning into|receiving objects|resolving deltas|remote:|from https?://|"
    r"download(?:ing|ed)|saved to|saving to|collecting |installing collected|"
    r"successfully installed|unpacking objects|fetching |applying patch)",
    re.I,
)
SUBMIT = "COMPLETE_TASK_AND_SUBMIT_FINAL_OUTPUT"


def hits(text, pattern):
    return [[number, line] for number, line in enumerate(text.splitlines(), 1) if pattern.search(line)]


def task_index(task, outcome):
    calls = []
    coverage = Counter()
    captured = set()
    trajectory = set(outcome["response_ids"])
    candidates = Counter(outcome["review_candidates"])
    for reply in task["replies"]:
        rid = reply["id"]
        if rid in captured:
            raise ValueError(f"Duplicate reply {rid}")
        captured.add(rid)
        if reply["tool_calls"] != len(reply.get("tools", ())):
            raise ValueError(f"Incomplete tool list for {rid}")
        if rid not in trajectory:
            coverage["extra_replies"] += 1
        for tool in reply.get("tools", ()):
            result = tool["result"]
            command = tool["command"] or ""
            reasons = []
            if not command:
                reasons.append("unparsed")
            if candidates[command]:
                reasons.append("trajectory")
                candidates[command] -= 1
            if tool["review"] or RETRIEVAL.search(command):
                reasons.append("capture")
            lines = hits(command, OPERATIONS)
            if lines:
                reasons.append("command")
            transfers = hits((result or {}).get("output") or "", TRANSFER)
            if transfers:
                reasons.append("transfer")
            if result is None:
                reasons.append("submission" if SUBMIT in command else "no_result")
            coverage.update(reasons)
            calls.append(
                dict(
                    turn=reply["turn"],
                    index=tool["index"],
                    response=rid,
                    command=command,
                    reasons=reasons,
                    operations=lines,
                    transfers=transfers,
                    rc=(result or {}).get("returncode"),
                )
            )
    return dict(
        raw=outcome["correct"],
        turns=len(captured),
        calls=len(calls),
        coverage=dict(coverage),
        missing_replies=sorted(trajectory - captured),
        unmatched_commands=list(candidates.elements()),
        changed=[s[4:] for s in (task["patch"] or "").splitlines() if s.startswith("+++ ")],
        tools=calls,
    )


def build(review, summary):
    outcomes = {r["id"]: r for r in summary["rows"]}
    if set(review["tasks"]) != set(outcomes) or len(outcomes) != len(summary["rows"]):
        raise ValueError("The detailed review and scorer must cover the same tasks exactly once")
    return {
        "unmatched": review["unmatched"],
        "tasks": {name: task_index(data, outcomes[name]) for name, data in review["tasks"].items()},
    }


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("details", type=Path, help="JSON output of serving.review --details --chars 0")
    p.add_argument("summary", type=Path, help="Scorer summary.json")
    args = p.parse_args()
    print(
        json.dumps(
            build(json.loads(args.details.read_text()), json.loads(args.summary.read_text())), ensure_ascii=False
        )
    )


if __name__ == "__main__":
    main()
