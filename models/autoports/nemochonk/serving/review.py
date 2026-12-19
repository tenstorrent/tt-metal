# SPDX-License-Identifier: Apache-2.0
"""Per-task timing and evidence from a completed SWE serving job. CPU only."""

import argparse
import json
from collections import Counter, defaultdict
from pathlib import Path

from .analyze import NS, http, lines, ratio, read, stats
from .scan import content, scan


def legacy_steps(root):
    """Index final prefills followed directly by a matching single-user decode."""
    intervals = defaultdict(list)
    pending = None
    path = root / "steps.jsonl"
    if path.exists():
        with path.open("rb") as f:
            for line in f:
                if pending is None and b'"prefill"' not in line:
                    continue
                step = json.loads(line)
                if pending is not None:
                    start, n = pending
                    if (
                        step["step"] == "decode"
                        and step.get("active") == 1
                        and step.get("reload")
                        and step.get("context_min") == step.get("context_max") == n
                    ):
                        intervals[n].append((start, step["start_ns"]))
                    pending = None
                if step["step"] == "prefill" and step["final"] == [True]:
                    pending = step["start_ns"], step["ends"][0]
    return intervals


def timings(root, rows):
    metrics = {}
    for item in lines(root / "request-metrics.jsonl"):
        rid = item["id"]
        metrics[rid] = None if rid in metrics else item
    legacy = legacy_steps(root) if not metrics else {}
    matches = Counter()
    for row in rows:
        stamp = read((root / "replies" / row["body"]).with_suffix(".timing"))
        if stamp:
            start, end = stamp["start_ns"], stamp["end_ns"]
            row.update(start_ns=start, end_ns=end, http_s=(end - start) / NS)
            candidates = [(s, t) for s, t in legacy.get(row["prompt"], []) if start <= s <= t <= end]
            matches.update(candidates)
            if len(candidates) == 1:
                row["legacy"] = candidates[0]
        else:
            row["flags"].append("missing_http_timing")
    for row in rows:
        candidate = row.pop("legacy", None)
        sample = metrics.get(row["id"])
        if sample and sample["ttft_s"] > 0 and sample["decode_s"] >= 0:
            if sample["corrupted"]:
                row["flags"].append("corrupted_logits")
            if sample["preemptions"]:
                row["flags"].append("preempted")
            row.update(sample)
            row["timing_source"] = "vllm"
        elif candidate and matches[candidate] == 1:
            # HTTP ingress through the enqueue of the first decode.
            # The tail includes request completion and HTTP handling.
            row.update(
                timing_source="estimated_http",
                ttft_s=(candidate[1] - row["start_ns"]) / NS,
                decode_s=(row["end_ns"] - candidate[1]) / NS,
            )
        else:
            row["timing_source"] = "unknown"
        if row.get("decode_s") and (row["output"] or 0) > 1:
            row["decode_tps"] = (row["output"] - 1) / row["decode_s"]


def excerpt(value, limit):
    if not value or limit == 0 or len(value) <= limit:
        return value
    n = limit // 2
    return value[:n] + "\n[…]\n" + value[-n:]


def evidence(root, folder, task, rows, limit):
    path = folder / "agent" / task / (task + ".traj.json")
    trajectory = read(path)
    outputs = {}
    rid = None
    for msg in trajectory.get("messages", []):
        extra = msg.get("extra") or {}
        if msg.get("role") == "assistant":
            rid = (extra.get("response") or {}).get("id")
        elif msg.get("role") == "tool" and rid and msg.get("tool_call_id"):
            outputs[rid, msg["tool_call_id"]] = dict(
                returncode=extra.get("returncode"),
                output=excerpt(extra.get("raw_output") or msg.get("content"), limit),
                exception=extra.get("exception_info"),
            )
    prior = None
    consecutive = 0
    for index, row in enumerate(rows, 1):
        row["turn"] = index
        try:
            _, _, _, message, _ = content(root / "replies" / row["body"])
        except (ValueError, UnicodeDecodeError):
            continue
        row["answer"] = excerpt(message.get("content"), limit)
        row["reasoning"] = excerpt(message.get("reasoning") or message.get("reasoning_content"), limit)
        row["tools"] = tools = []
        for i, call in enumerate(message.get("tool_calls") or []):
            raw = (call.get("function") or {}).get("arguments")
            try:
                command = (json.loads(raw) if isinstance(raw, str) else raw)["command"]
            except (KeyError, ValueError, TypeError):
                command = None
            result = outputs.get((row["id"], call.get("id")))
            tools.append(dict(index=i, command=command, review=i in row["review_tool_indices"], result=result))
        commands = [item["command"] for item in tools]
        consecutive = consecutive + 1 if commands and commands == prior else 1
        prior = commands
        if consecutive >= 3:
            row["flags"].append("repeated_tool_turn")
    info = trajectory.get("info", {})
    return dict(
        path=str(path.relative_to(root)), patch=excerpt(info.get("submission"), limit), exit=info.get("exit_status")
    )


def summary(rows):
    result = dict(
        turns=len(rows),
        flags=dict(Counter(f for row in rows for f in row["flags"])),
        finish=dict(Counter(row["finish"] for row in rows)),
        timing_sources=dict(Counter(row["timing_source"] for row in rows)),
        preemptions=(
            sum(row.get("preemptions", 0) for row in rows)
            if all("preemptions" in row for row in rows) and rows
            else None
        ),
        max_prompt=max((row["prompt"] or 0 for row in rows), default=0),
    )
    for key in ("prompt", "cached", "output", "http_s"):
        values = [r.get(key) for r in rows]
        result[key] = sum(values) if rows and None not in values else None
    if result["cached"] is not None and result["prompt"]:
        result["computed"] = result["prompt"] - result["cached"]
        result["hit_fraction"] = result["cached"] / result["prompt"]
    if result["output"] and result["http_s"]:
        result["http_tps"] = result["output"] / result["http_s"]
    for source in ("vllm", "estimated_http"):
        group = [row for row in rows if row["timing_source"] == source]
        if group:
            measured = [row for row in group if "decode_tps" in row]
            result[source] = dict(
                ttft_s=stats(row["ttft_s"] for row in group),
                decode_tps=stats(row["decode_tps"] for row in measured),
                weighted_decode_tps=ratio(
                    sum(row["output"] - 1 for row in measured), sum(row["decode_s"] for row in measured)
                ),
            )
    return result


def review(root, *, task=None, turn=None, chars=600, details=False):
    if task and details:
        raise ValueError("Use --details for all tasks or --task to select one")
    if chars < 0 or chars == 1 or (turn is not None and (not task or turn <= 0)):
        raise ValueError("Select --task with a positive --turn and --chars zero or at least two")
    report = scan(root)
    if not report["task_set"].startswith("swe"):
        raise ValueError("Select one completed SWE job")
    folder = root / report["task_set"]
    score = read(folder / "summary.json")
    outcomes = {r["id"]: r for r in score.get("rows", [])}
    rows = report.pop("rows")
    timings(root, rows)
    groups = defaultdict(list)
    for row in rows:
        groups[row["task"]].append(row)
    tasks = sorted((set(groups) - {None}) | set(report["missing_tasks"]) | set(outcomes))
    if task and task not in tasks:
        raise ValueError(f"Unknown task {task}")
    if task:
        tasks = [task]
    by_task = {}
    for name in tasks:
        items = groups[name]
        record = evidence(root, folder, name, items, chars)
        result = outcomes.get(name, {})
        entry = summary(items)
        entry.update(
            level=result.get("level"),
            raw=result.get("correct"),
            audited=result.get("audited_correct"),
            audit=result.get("audit"),
            harness_flags=result.get("flags"),
            review_candidates=result.get("review_candidates"),
            exit=result.get("exit_status") or record["exit"],
            flagged_turns=[r["turn"] for r in items if r["flags"]],
        )
        if items and entry["http_s"]:
            span = (max(r["end_ns"] for r in items) - min(r["start_ns"] for r in items)) / NS
            spans = [dict(start=r["start_ns"], end=r["end_ns"], sidecar=True, id=r["id"]) for r in items]
            entry["span_s"] = span
            busy = http(spans, {}, span, 1)["busy_s"]
            entry["between_calls_s"] = max(0, span - busy)
            entry["overlap_s"] = max(0, entry["http_s"] - busy)
        if task or details:
            if turn and turn > len(items):
                raise ValueError(f"Task {task} has only {len(items)} captured turns")
            entry.update(path=record["path"], patch=record["patch"])
            entry["replies"] = items if turn is None else [items[turn - 1]]
        else:
            for item in items:
                for key in ("reasoning", "answer", "tools"):
                    item.pop(key, None)
        by_task[name] = entry
    if task:
        return {task: by_task[task]}
    return dict(
        scan=report,
        unmatched=groups.get(None, []),
        raw=score.get("raw"),
        audited=score.get("audited"),
        awaiting_audit=score.get("awaiting_audit"),
        serving=score.get("serving") or read(folder / "serving.json"),
        aggregate=summary(rows),
        tasks=by_task,
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path, metavar="job")
    select = parser.add_mutually_exclusive_group()
    select.add_argument("--task")
    select.add_argument("--details", action="store_true", help="Keep patches and every reply for all tasks in one scan")
    parser.add_argument("--turn", type=int, help="One-based reply index including turns dropped by the agent")
    parser.add_argument("--chars", type=int, default=600, help="Excerpt length per field, zero keeps the full text")
    print(json.dumps(review(**vars(parser.parse_args())), indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
