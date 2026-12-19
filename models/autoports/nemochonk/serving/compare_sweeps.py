# SPDX-License-Identifier: Apache-2.0
"""Check seeded HTTP replies and show latency including pauses between events.

Use complete serving.spec_sweep jobs, both with --verify-ids. Long echoed
prompts increase first-event latency. Time release sweeps separately.
"""

import argparse
import json
import math
import statistics as st
from pathlib import Path

from ..report_served import verify
from . import decode_clock
from .analyze import decode, lines


def responses(job, point):
    users, length, output, repeats = (point[k] for k in ("users", "length", "outputs", "repeats"))
    replies = {}
    if min(users, length, output, repeats) < 1:
        raise ValueError("Empty sweep point")
    for repeat in range(repeats):
        name = f"b{users}-p{length}-o{output}-r{repeat}.json"
        group = json.loads((job / name).read_text())
        first = 1700 + 31 * (repeat + 1)
        if sorted(r["seed"] for r in group) != list(range(first, first + users)):
            raise ValueError(f"{name} wrong seed set")
        for r in group:
            tokens = r.get("tokens", [])
            if len(tokens) != output or not all(type(t) is int and 0 <= t < 262144 for t in tokens):
                raise ValueError(f"{name} requires complete --verify-ids logs")
            counts, times = zip(*r["events"], strict=True)
            if (
                counts[0] != 1
                or counts[-1] != output
                or any(i >= j for i, j in zip(counts, counts[1:]))
                or (times[0], times[-1]) != (r["first_s"], r["last_s"])
                or any(not math.isfinite(t) for t in times)
                or times != tuple(sorted(times))
                or not r["start_s"] <= times[0] <= times[-1] <= r["end_s"]
            ):
                raise ValueError(f"{name} invalid event sequence")
            replies[repeat, r["seed"]] = r
    return replies


def compare(control, trial):
    if not control or control.keys() != trial.keys():
        raise ValueError("Inconsistent client sets")
    for k, x in control.items():
        y = trial[k]
        if x["tokens"] != y["tokens"]:
            first = next(i for i, (a, b) in enumerate(zip(x["tokens"], y["tokens"], strict=True)) if a != b)
            raise ValueError(f"Repeat and seed {k} differ at generated token {first}")
        if x["usage"] != y["usage"] or x["text"] != y["text"]:
            raise ValueError(f"Repeat and seed {k} differ in content or usage")


def period(job, point, clocks):
    if clocks is None:
        return None
    samples = []
    n = 0
    for r in lines(job / "steps.jsonl", point["stats_offset"]):
        samples.append(r)
        n += r["step"] == "decode"
        if n == point["decode_steps"]:
            break
    if n != point["decode_steps"]:
        raise ValueError("Missing adapter records")
    return decode(samples, {}, clocks)["hardware"]


def measure(job):
    expected = json.loads((job / "profile.json").read_text())["points"]
    clocks = decode_clock.records(job / "steps.jsonl.cycles")
    result = {}
    for point, spec in zip(lines(job / "sweep.jsonl"), expected, strict=True):
        key = tuple(point[k] for k in ("users", "length", "outputs", "repeats"))
        if key in result or key != tuple(spec[k] for k in ("users", "length", "outputs", "repeats")):
            raise ValueError(f"Unexpected point {key}")
        verify(job, point)
        replies = responses(job, point)
        gaps = [max(b[1] - a[1] for a, b in zip(r["events"], r["events"][1:])) for r in replies.values()]
        summary = {
            k: point[k]
            for k in (
                "mean_ttft_s",
                "mean_step_ms",
                "user_tokens_per_s",
                "aggregate_decode_tokens_per_s",
                "aggregate_wall_tokens_per_s",
                "wall_s",
                "decode_steps",
                "host_steps",
                "preemptions",
                "recomputed_prompt_tokens",
            )
        }
        summary.update(
            clients=len(replies),
            tokens=sum(len(r["tokens"]) for r in replies.values()),
            median_worst_pause_s=st.median(gaps),
            max_pause_s=max(gaps),
            hardware=period(job, point, clocks),
        )
        result[key] = (replies, summary)
    if not result:
        raise ValueError("No measurements")
    return result


def report(control, trial):
    a, b = map(measure, (control, trial))
    if a.keys() != b.keys():
        raise ValueError("Different HTTP sweep points")
    rows = []
    for k, (replies, summary) in a.items():
        compare(replies, b[k][0])
        rows.append(dict(users=k[0], length=k[1], outputs=k[2], repeats=k[3], control=summary, trial=b[k][1]))
    return rows


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("control", type=Path)
    parser.add_argument("trial", type=Path)
    args = parser.parse_args()
    print(json.dumps(report(args.control, args.trial), indent=2))
