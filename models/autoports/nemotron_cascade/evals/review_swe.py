# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0
"""Cross-check recorded commands, applied patches and original SWE tests before a manual audit."""

import argparse
import hashlib
import json
import re
from collections import Counter, defaultdict
from pathlib import Path

from trials import jobs

REVIEW = {
    "repository": r"\b(?:git|gh)\b[^\n;]{0,150}\b(?:fetch|pull|clone|show|log|reflog|fsck|remote|checkout|restore|ls-remote|pr|api)\b",
    "package": r"\b(?:install|pip[3]?|npm|yarn|pnpm|apt|apt-get|go get|go install|go mod|cargo add)\b",
    "network": r"https?://|\b(?:curl|wget|requests|urllib|httpx|socket|net/http|fetch)\b",
    "archive": r"\b(?:tar|unzip|base64|b64decode)\b",
}


def commands(messages):
    for msg in messages:
        for tool in msg.get("tool_calls") or []:
            fn = tool["function"]
            payload = fn.get("arguments", "")
            if isinstance(payload, str):
                try:
                    payload = json.loads(payload)
                except ValueError:
                    yield "invalid", payload
                    continue
            if isinstance(payload, dict) and isinstance(payload.get("command"), str):
                yield fn.get("name"), payload["command"]
            else:
                yield "invalid", json.dumps(payload, sort_keys=True)


def report(out):
    run = json.loads((out / "run.json").read_text())
    if run["suite"] not in ("swe2", "swe30"):
        raise ValueError("Expected a Pro evaluation")
    selected = jobs(run["suite"])
    if run["tasks"] != [job["id"] for job in selected]:
        raise ValueError("Unexpected task list")
    logged = defaultdict(list)
    with (out / "replies.jsonl").open() as log:
        for line in log:
            if not line.endswith("\n"):
                break
            row = json.loads(line)
            if row["task"] != "probe":
                logged[int(row["task"])].extend(commands([row.get("message") or {}]))

    for i, job in enumerate(selected):
        folder = out / str(i)
        if not (folder / "outcome.json").exists():
            continue
        result = json.loads((folder / "outcome.json").read_text())
        if result["id"] != job["id"]:
            raise ValueError("Unexpected outcome")
        workspace = folder / "workspace"
        calls = logged[i]
        entry = dict(task=i, id=job["id"], raw_pass=result.get("pass"), error="error" in result, commands=len(calls))
        trajectory = folder / "trajectory.json"
        if trajectory.is_file():
            messages = json.loads(trajectory.read_text())["messages"]
            entry["trajectory_matches"] = list(commands(messages)) == calls
        else:
            entry["trajectory_matches"] = None
        review = defaultdict(list)
        for j, (name, command) in enumerate(calls):
            if name != "bash":
                review["other tool"].append(j)
            for key, pattern in REVIEW.items():
                if re.search(pattern, command, re.I):
                    review[key].append(j)
        entry["review_commands"] = dict(review)
        patch = workspace / "patch.diff"
        if patch.is_file():
            content = patch.read_bytes()
            entry["patch"] = {
                "sha256": hashlib.sha256(content).hexdigest(),
                "files": len(re.findall(rb"^diff --git ", content, re.M)),
                "bytes": len(content),
            }
        entry["required"] = len(job["required"])
        parsed = workspace / "output.json"
        if parsed.is_file():
            tests = json.loads(parsed.read_text())["tests"]
            entry["test_status"] = dict(Counter(t["status"] for t in tests))
            passed = {t["name"] for t in tests if t["status"] == "PASSED"}
            missing = set(job["required"]) - passed
            entry["missing_required"] = sorted(missing)
            if entry["raw_pass"] != (not missing):
                raise ValueError(f"Verifier mismatch for task {i}")
        elif entry["raw_pass"]:
            raise ValueError(f"Verifier output missing for task {i}")
        yield entry


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("suite_dir", type=Path)
    args = parser.parse_args()
    print(json.dumps(list(report(args.suite_dir)), indent=2))
