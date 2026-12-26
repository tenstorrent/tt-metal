# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0
"""Compute per-eval rates and device activity proxies from the local serving snapshot."""

import argparse
import importlib.util
import json
import re
import struct
from collections import Counter, defaultdict
from pathlib import Path

from score import metric

COUNTERS = {
    "prefill_timing.bin": ("prompt_calls", "prompt_adapter_ns"),
    "prefill_counts.bin": (
        "host_final_rows",
        "device_final_rows",
        "intermediate_rows",
        "submitted_prompt_tokens",
        "replayed_generated_tokens",
        "restored_tokens",
    ),
}


def counters(directory):
    result = {}
    for name, keys in COUNTERS.items():
        path = directory / name
        if path.exists():
            result.update(zip(keys, struct.unpack(f"<{len(keys)}Q", path.read_bytes()), strict=True))
    return result


def ratio(a, b):
    return a / b if a is not None and b else None


def union(intervals):
    elapsed = tail = 0
    for begin, end in sorted(intervals):
        if end < begin:
            raise ValueError("Negative elapsed time")
        elapsed += max(0, end - max(begin, tail))
        tail = max(end, tail)
    return elapsed


def phases(steps, prefill, begin, end):
    decode = []
    pre = [(s, t) for s, t in prefill if begin <= s < end]
    gaps = overlaps = gap_count = rows = missing = host = 0
    bins = Counter()
    for i, s in steps.items():
        if not begin <= s["begin"] < end:
            continue
        bins[s["active"]] += 1
        host += s["host"]
        rows += s["active"]
        if "ready" not in s:
            missing += 1
            continue
        decode.append((s["begin"], s["ready"]))
        nxt = steps.get(i + 1)
        if nxt and not nxt["prefill"] and nxt["begin"] < end and nxt["host"] == s["host"]:
            delta = nxt["begin"] - s["ready"]
            gap_count += 1
            gaps += max(0, delta)
            overlaps += delta < 0
    p = union(pre)
    d = union(decode)
    active = union(pre + decode)
    return dict(
        decode_steps=sum(bins.values()),
        active_rows=rows,
        host_sampled=host,
        steps_by_active_rows=dict(sorted(bins.items())),
        missing_ready=missing,
        prefill_intervals=len(pre),
        prefill_seconds=p / 1e9,
        decode_seconds=d / 1e9,
        active_seconds=active / 1e9,
        phase_overlap_seconds=(p + d - active) / 1e9,
        prefill_share=ratio(p, p + d),
        host_gap_ms=ratio(gaps / 1e6, gap_count),
        gap_pairs=gap_count,
        overlapped_pairs=overlaps,
        decode_with_gaps_seconds=(d + gaps) / 1e9,
    )


def activity(root, period, counts):
    path = root / "step_timing.bin"
    if not period or not path.exists():
        return None
    source = root / "models/autoports/nemotron_cascade/serving/step_timing.py"
    spec = importlib.util.spec_from_file_location("step_timing", source)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    steps = module.read(path)
    if hasattr(module, "prefill_intervals"):
        return phases(steps, module.prefill_intervals(path), *period)
    # Older snapshots emitted the start of each prefill but no finish.
    # The cumulative prompt counter is sufficient for a phase share only.
    result = phases(steps, (), *period)
    p = ratio(counts.get("prompt_adapter_ns"), 1e9)
    result.update(
        prefill_seconds=p,
        prefill_share=ratio(p, p + result["decode_seconds"]) if p is not None else None,
        prefill_intervals=counts.get("prompt_calls"),
        phase_overlap_seconds=None,
        active_seconds=None,
    )
    return result


def chunks(out):
    """Count any repeated work inside logged multi-chunk prompts by request ID."""
    requests = {}
    with (out / "replies.jsonl").open() as stream:
        for line in stream:
            row = json.loads(line)
            if row["task"] == "probe" or "id" not in row:
                continue
            usage = row.get("usage") or {}
            cached = (usage.get("prompt_tokens_details") or {}).get("cached_tokens")
            if cached is not None:
                requests[row["id"]] = cached, usage["prompt_tokens"]
    pieces = defaultdict(list)
    pattern = re.compile(r"Prefill chunk for request (\S+): tokens \[(\d+), (\d+)\) of (\d+)")
    with (out.parent / "job.log").open(errors="replace") as server:
        for line in server:
            match = pattern.search(line)
            if match:
                rid, a, b, n = match.groups()
                key = rid if rid in requests else rid.rsplit("-", 1)[0]
                if key in requests:
                    pieces[key].append((int(a), int(b), int(n)))
    repeat = missing = total = 0
    for key, spans in pieces.items():
        cached, prompt = requests[key]
        total += sum(b - a for a, b, _ in spans)
        covered = union([(0, cached)] + [(a, b) for a, b, n in spans])
        repeat += cached + sum(b - a for a, b, n in spans) - covered
        missing += max(0, prompt - covered)
    return dict(
        requests=len(pieces),
        chunks=sum(map(len, pieces.values())),
        tokens=total,
        repeated_tokens=repeat,
        uncovered_tokens=missing,
    )


def report(out):
    data = json.loads((out / "score.json").read_text())
    run = json.loads((out / "run.json").read_text())
    summary = json.loads((out / "summary.json").read_text())
    counts = summary.get("prefill_counters", {})
    activity_log = activity(out.parent, summary.get("period_ns"), counts)

    def delta(key):
        a, b = [metric(out / (prefix + ".prom"), "vllm:" + key) for prefix in ("before", "after")]
        return b - a if a is not None and b is not None else None

    pref = delta("request_prefill_time_seconds_sum")
    dec = delta("request_decode_time_seconds_sum")
    computed = delta("request_prefill_kv_computed_tokens_sum")
    submitted = counts.get("submitted_prompt_tokens", computed)
    cached = data["cached"]
    excess = None if submitted is None or cached is None else submitted - (data["prompts"] - cached)
    slots = run["users"]
    total = data["end_to_end_tps"]
    active = data["user_decode_tps"] if slots == 1 else None
    if activity_log is not None:
        observed = activity_log["active_seconds"]
        activity_log["idle_seconds"] = summary["seconds"] - observed if observed is not None else None
        elapsed = activity_log["decode_with_gaps_seconds"]
        active = ratio(delta("inter_token_latency_seconds_count"), elapsed)
        activity_log["step_count_delta"] = activity_log["decode_steps"] - data["steps"]
        activity_log["host_count_delta"] = activity_log["host_sampled"] - data["host_steps"]
    return dict(
        users=slots,
        wall_seconds=data["elapsed"],
        wall_total_tps=total,
        wall_per_slot_tps=ratio(total, slots),
        active_user_tps=data["user_decode_tps"],
        active_total_tps=active,
        mean_ttft_seconds=data["ttft_seconds"],
        generation=data["generated"],
        prompts=data["prompts"],
        cached=cached,
        cached_fraction=ratio(cached, data["prompts"]),
        preemptions=data["preemptions"],
        host_steps=data["host_steps"],
        steps=data["steps"],
        host_fraction=data["host_fraction"],
        prefill_counters=counts,
        kv_computed_tokens=computed,
        submitted_prompt_tokens=submitted,
        excess_prompt_tokens=excess,
        logged_chunks=chunks(out),
        activity=activity_log,
        request_prefill_seconds=pref,
        request_decode_seconds=dec,
        request_prefill_share=ratio(pref, pref + dec) if pref is not None and dec is not None else None,
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("out", type=Path)
    args = parser.parse_args()
    print(json.dumps(report(args.out), indent=2))
