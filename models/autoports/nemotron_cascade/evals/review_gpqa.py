# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0
"""Verify a completed GPQA capture against the frozen prompt hashes, answer order and grader."""

import argparse
import hashlib
import json
import random
from collections import Counter, defaultdict
from pathlib import Path

from evaluate import HERE, TASKS, grade
from score import flags, wilson


def audit(out):
    run = json.loads((out / "run.json").read_text())
    summary = json.loads((out / "summary.json").read_text())
    spec = TASKS["gpqa"]
    assert run["suite"] in ("gpqa10", "gpqa198")
    indices = [v["row"] for v in spec["short"]] if run["suite"] == "gpqa10" else spec["long_rows"]
    manifest = (HERE / "gpqa_ids.json").read_bytes()
    assert hashlib.sha256(manifest).hexdigest() == run["prompt_manifest_sha256"]
    frozen = json.loads(manifest)["rows"]
    rows = [frozen[i] for i in indices]
    assert run["tasks"] == [r["id"] for r in rows]
    assert run["prompt_hashes"] == [r["prompt_sha256"] for r in rows]
    assert run["selection_sha256"] == hashlib.sha256((HERE / "tasks.json").read_bytes()).hexdigest()
    records = {}
    with (out / "replies.jsonl").open() as stream:
        for reply in map(json.loads, stream):
            if reply["task"] != "probe":
                i = int(reply["task"])
                assert i not in records, f"Unexpected repeat of {i}"
                records[i] = reply
    results = summary["results"]
    assert len(results) == len(indices)
    counts = Counter()
    grouped = defaultdict(list)
    details = []
    for i, (index, row, result) in enumerate(zip(indices, rows, results, strict=True)):
        assert result["task"] == i and result["id"] == row["id"]
        if "error" in result:
            counts["error"] += 1
            details.append({"task": i, "issue": "error"})
            continue
        record = records[i]
        assert record["status"] == 200
        request, message = record["request"], record["message"]
        (prompt,) = request["messages"]
        assert prompt["role"] == "user"
        assert hashlib.sha256(prompt["content"].encode()).hexdigest() == row["prompt_sha256"]
        assert request["stream"] and request["stream_options"]["include_usage"]
        assert request["temperature"] == 1 and request["top_p"] == 0.95 and request["top_k"] == -1
        assert request["max_tokens"] == 65536 and not request.get("chat_template_kwargs")
        order = list(range(4))
        random.Random(f"options:{TASKS['seed']}:{index}").shuffle(order)
        gold = "ABCD"[order.index(0)]
        content = message.get("content") or ""
        selected = [choice for choice in "ABCD" if grade(content, choice)]
        assert len(selected) <= 1 and result["pass"] == (selected == [gold])
        generated = record["usage"]["completion_tokens"]
        issues = list(flags(record))
        if not selected:
            issues.append("nonmatching final line" if content else "empty content")
        if not message.get("reasoning"):
            issues.append("no reasoning text")
        counts["pass" if result["pass"] else "miss"] += 1
        counts["generated"] += generated
        counts["matching_final_line"] += bool(selected)
        counts.update(issues)
        for field in ("level", "domain"):
            grouped[result[field]].append(result["pass"])
        details.append(
            dict(task=i, correct=result["pass"], flags=issues, generated=generated, finish=record["finish_reason"])
        )
    return dict(
        complete=counts["error"] == 0,
        counts=counts,
        score=wilson(counts["pass"], len(indices)) if not counts["error"] else None,
        by_group={key: wilson(sum(values), len(values)) for key, values in grouped.items()},
        tasks=details,
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("out", type=Path)
    args = parser.parse_args()
    print(json.dumps(audit(args.out), indent=2))
