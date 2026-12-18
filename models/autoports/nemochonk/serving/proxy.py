# SPDX-License-Identifier: Apache-2.0
"""Offline comparison of aligned HTTP waves and provisional timing estimates.

Read an unmodified serving.sweep output directory. A comparison uses
only the second run's generator timings to predict its client timings.
No output here is used by serving.grading or the benchmark launcher.
"""

import argparse
import json
import math
from collections import Counter
from pathlib import Path
from statistics import fmean

from .sweep import summarize


def require(ok, message):
    if not ok:
        raise ValueError(message)


def server_metrics(stem, requests, intervals):
    """Bound the sample by the two Prometheus snapshots around the timed waves."""
    deltas = Counter()
    for suffix, sign in (("before", -1), ("after", 1)):
        seen = set()
        for line in stem.with_suffix(f".{suffix}.txt").read_text().splitlines():
            if line.startswith(("vllm:time_to_first_token_seconds_", "vllm:inter_token_latency_seconds_")):
                metric, value = line.rsplit(maxsplit=1)
                name = metric.partition("{")[0]
                if name.endswith(("_count", "_sum")):
                    deltas[name] += sign * float(value)
                    seen.add(name)
        require(len(seen) == 4, f"Missing latency counters in {suffix} snapshot")

    def mean(name, count):
        key = f"vllm:{name}_seconds"
        require(deltas[key + "_count"] == count, f"{name} observation count differs from timed wave")
        ms = 1000 * deltas[key + "_sum"] / count
        require(math.isfinite(ms) and ms > 0, f"Invalid {name} observations")
        return ms

    return dict(ttft_ms=mean("time_to_first_token", requests), step_ms=mean("inter_token_latency", intervals))


def wave(stream, replies, users, length, outputs):
    """Read one cold, full-occupancy wave. Gaps between repeats are outside this window."""
    require(len(replies) == users, "Incomplete wave")
    for r in replies:
        u = r["usage"]
        require((u["prompt_tokens"], u["completion_tokens"]) == (length, outputs), "Token count mismatch")
        require(not (u.get("prompt_tokens_details") or {}).get("cached_tokens"), "Unexpected prefix hit")
        require(r["start_s"] < r["first_s"] < r["last_s"] <= r["end_s"], "Invalid client timestamps")
        events = r["events"]
        require(
            events and events[0] == [1, r["first_s"]] and events[-1] == [outputs, r["last_s"]],
            "Missing stream endpoint",
        )
        require(all(0 < a[0] < b[0] and a[1] <= b[1] for a, b in zip(events, events[1:])), "Unordered stream events")

    def step(kind):
        row = json.loads(stream.readline())
        require(row["step"] == kind and row["end_ns"] >= row["start_ns"], "Interrupted or unordered step stream")
        return row

    # Distinct admissions change which requests can overlap. Avoid combining
    # their timings with a full batch's independent steady-state intervals.
    p = step("prefill")
    require(
        p["starts"] == [0] * users and p["ends"] == [length] * users and p["final"] == [True] * users,
        "Expected one simultaneous cold prompt per user",
    )
    require(p.get("device_first_tokens") == users and not p.get("host_first_tokens"), "Host prefill sampling")
    d = [step("decode") for _ in range(outputs - 1)]
    for i, r in enumerate(d):
        require(r["active"] == r["bucket"] == users and not r["host"], "Partial occupancy or host decode")
        require(r["context_min"] == r["context_max"] == length + i, "Context discontinuity")
    require(
        p["end_ns"] <= d[0]["start_ns"] and all(a["start_ns"] < b["start_ns"] for a, b in zip(d, d[1:])),
        "Nonmonotone submission times",
    )
    client = summarize(replies)
    return dict(
        prefill_ms=(p["end_ns"] - p["start_ns"]) / 1e6,
        submission_ms=(d[-1]["start_ns"] - d[0]["start_ns"]) / (outputs - 2) / 1e6,
        ttft_ms=client["mean_ttft_s"] * 1000,
        step_ms=client["mean_step_ms"],
        wall_ms=client["wall_s"] * 1000,
        wall_tokens_s=client["aggregate_wall_tokens_per_s"],
    )


def measure(folder, users=1, length=128, outputs=128):
    require(
        users >= 1 and length >= 1 and outputs >= 3,
        "Need a positive batch and prompt, and at least three output tokens",
    )
    stem = folder / f"b{users}-p{length}-o{outputs}"
    matches = [
        r
        for r in map(json.loads, (folder / "sweep.jsonl").read_text().splitlines())
        if (r["users"], r["length"], r["outputs"]) == (users, length, outputs)
    ]
    require(len(matches) == 1, f"Need exactly one timed sweep row for {stem}")
    r = matches[0]
    repeats = r["repeats"]
    require(
        repeats > 0 and r["prefill_steps"] == repeats and r["decode_steps"] == repeats * (outputs - 1),
        "Fragmented waves",
    )
    require(
        all(r[k] == 0 for k in ("preemptions", "recomputed_prompt_tokens", "host_steps", "host_first_tokens")),
        "Replay, preemption or fallback",
    )
    with (folder / "steps.jsonl").open() as log:
        log.seek(r["stats_offset"])
        waves = [
            wave(log, json.loads(stem.with_name(f"{stem.name}-r{i}.json").read_text()), users, length, outputs)
            for i in range(repeats)
        ]
    m = {k: fmean(w[k] for w in waves) for k in waves[0]}
    for k, source, scale in (
        ("ttft_ms", "mean_ttft_s", 1000),
        ("step_ms", "mean_step_ms", 1),
        ("wall_ms", "wall_s", 1000),
        ("wall_tokens_s", "aggregate_wall_tokens_per_s", 1),
    ):
        require(math.isclose(m[k], r[source] * scale), f"Raw timestamps disagree with {source}")
    engine = server_metrics(stem, repeats * users, repeats * users * (outputs - 1))
    return dict(
        source=str(folder),
        settings={
            k: r[k]
            for k in (
                "head_precision",
                "coalesce_ms",
                "dual",
                "shadow_v",
                "pack_gdp",
                "pack_mixed",
                "bfp8_w1",
                "batch_bfp8_w1",
                "bfp8_shared_layers",
            )
            if k in r
        },
        geometry={k: r[k] for k in ("users", "length", "outputs", "context", "capacity", "kv_tokens")},
        waves=waves,
        means=m,
        prometheus=engine,
        client_minus_engine_ms={k: m[k] - engine[k] for k in engine},
        client_minus_adapter_ms=dict(ttft=m["ttft_ms"] - m["prefill_ms"], step=m["step_ms"] - m["submission_ms"]),
        client_tail_ms=m["wall_ms"] - m["ttft_ms"] - (outputs - 1) * m["step_ms"],
    )


def project(control, *, prefill_ms=None, submission_ms=None):
    """Hold per-wave host and client overheads fixed, including response tails."""
    m = control["means"]
    prefill = m["prefill_ms"] if prefill_ms is None else prefill_ms
    interval = m["submission_ms"] if submission_ms is None else submission_ms
    require(all(math.isfinite(x) and x > 0 for x in (prefill, interval)), "Invalid proxy timing")
    g = control["geometry"]
    ttft = m["ttft_ms"] + prefill - m["prefill_ms"]
    step = m["step_ms"] + interval - m["submission_ms"]
    require(min(ttft, step) > 0, "Projected timing is not physical")
    wall = ttft + step * (g["outputs"] - 1) + control["client_tail_ms"]
    # Match sweep.summarize, averaging per-repeat rates. Preserve the
    # original spread under a fixed shift.
    times = [w["wall_ms"] + (wall - m["wall_ms"]) for w in control["waves"]]
    require(min(times) > 0, "Projected wave time is not physical")
    return dict(
        assumed_prefill_ms=prefill,
        assumed_submission_ms=interval,
        ttft_ms=ttft,
        step_ms=step,
        wall_ms=wall,
        wall_tokens_s=fmean(g["users"] * g["outputs"] * 1000 / t for t in times),
    )


def backtest(control, target):
    require(control["geometry"] == target["geometry"], "Geometry mismatch")
    actual = target["means"]
    estimate = project(control, prefill_ms=actual["prefill_ms"], submission_ms=actual["submission_ms"])
    return dict(
        estimated=estimate,
        measured=target,
        error_ms={k: estimate[k] - actual[k] for k in ("ttft_ms", "step_ms", "wall_ms")},
    )


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("folder", type=Path)
    p.add_argument("--users", type=int, default=1)
    p.add_argument("--length", type=int, default=128)
    p.add_argument("--outputs", type=int, default=128)
    p.add_argument("--prefill-ms", type=float, help="Assumed per-wave prompt time inside the adapter")
    p.add_argument("--submission-ms", type=float, help="Assumed start-to-start interval for full-occupancy decode")
    p.add_argument("--backtest", type=Path, help="Load another sweep and test the prediction against its HTTP times")
    a = p.parse_args()
    geometry = a.users, a.length, a.outputs
    m = measure(a.folder, *geometry)
    result = dict(measured=m)
    if a.prefill_ms is not None or a.submission_ms is not None:
        result["estimated"] = project(m, prefill_ms=a.prefill_ms, submission_ms=a.submission_ms)
    if a.backtest:
        result["backtest"] = backtest(m, measure(a.backtest, *geometry))
    print(json.dumps(result, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
