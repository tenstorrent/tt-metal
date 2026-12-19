# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0
"""Compare two passed HTTP control runs across a change of arithmetic."""

import argparse
import json
from dataclasses import asdict
from pathlib import Path

from ..tests.served import NAME, Request, controls, prompt, schedule


def read_run(directory):
    def load(label):
        return json.loads((directory / f"{label}.json").read_text())

    summary = load("summary")
    if (
        summary["model"] != NAME
        or summary["passed"] is not True
        or summary["failures"]
        or summary["peak_generating"] <= 4
    ):
        raise ValueError("Expected a passed HTTP run")
    profile = summary["profile"]
    if profile not in ("smoke", "full"):
        raise ValueError("Unknown request profile")
    replies = {}

    def get(req, file=None):
        row = load(file or req.name)
        ids = row["token_ids"]
        if row["request"] != asdict(req) or len(ids) != req.count or not all(type(i) is int and i >= 0 for i in ids):
            raise ValueError(f"Unexpected request or incomplete reply for {req.name}")
        return ids

    for req in controls(profile):
        replies[req.name] = get(req)
        if replies[req.name] != get(req, req.name + "-repeat"):
            raise ValueError("Repeat differs")
    batch = schedule(profile)
    for i, req in enumerate(batch):
        replies[req.name] = get(req)
        if i < 6 and replies[req.name] != get(req, "solo-" + req.name):
            raise ValueError("Solo differs")
    parent = batch[-1]
    follow = Request("continued", parent.prompt + replies[parent.name] + prompt(12, 17), parent.count)
    replies["continued"] = get(follow)
    if replies["continued"] != get(follow, "continued-cold"):
        raise ValueError("Cold and resumed replies differ")
    return profile, parent.name, replies


def compare(first, second):
    profile, parent, a = read_run(first)
    other, _, b = read_run(second)
    if profile != other:
        raise ValueError("Control profiles differ")
    for label, left in a.items():
        if label == "continued" and a[parent] != b[parent]:
            yield label, len(left), None
            continue
        common = next((i for i, pair in enumerate(zip(left, b[label], strict=True)) if pair[0] != pair[1]), len(left))
        yield label, len(left), common


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("accepted", type=Path)
    parser.add_argument("candidate", type=Path)
    args = parser.parse_args()
    print("| Request | Outputs | Identical leading token IDs |")
    print("|---|---:|---:|")
    for name, count, common in compare(args.accepted, args.candidate):
        result = "Different parent outputs" if common is None else str(common)
        print(f"| {name} | {count} | {result} |")


if __name__ == "__main__":
    main()
