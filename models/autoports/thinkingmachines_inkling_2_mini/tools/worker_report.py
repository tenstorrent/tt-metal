# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0
"""Measure local worker time within a sweep or one evaluation using absolute counter boundaries."""

import argparse
import json
from bisect import bisect_right
from collections import Counter
from pathlib import Path

from ..serving.timing import events
from .decode_report import parse


def counters(path):
    data = json.loads(path.read_text())
    return sum(data[k] for k in ("host", "filtered", "full")), data["prefill_tokens"]


def calibration(lines):
    times = {}
    for (bucket, n), data in parse(lines).items():
        if "point" in data:
            times.setdefault(bucket, {})[n] = data["point"][0]
    result = {}
    for bucket, points in times.items():
        positions = sorted(points)
        if positions[:3] != [128, 4096, 32768]:
            raise ValueError("Missing decode calibration points")
        result[bucket] = (positions, [points[p] for p in positions])
    return result


def estimate(curve, n):
    positions, durations = curve
    i = bisect_right(positions, n)
    if not i:
        return durations[0]
    i = min(i, len(positions) - 1)
    f = (n - positions[i - 1]) / (positions[i] - positions[i - 1])
    return durations[i - 1] + f * (durations[i] - durations[i - 1])


def report(records, curves, start=(0, 0), end=None):
    """Approximate device occupancy from blocking prefill and calibrated decode.

    A decode call can return before the device finishes. Use successive
    submission timestamps on an unchanged resident batch. Exclude changes
    of layout and any intervening prefills. Include the sampler and host
    scheduling in the residual and leave negative differences visible.
    """
    active = start == (0, 0)
    previous = None
    seen = (0, 0)
    counts = Counter()
    ranges = {}
    prefills = 0
    total_rows = 0
    intervals = 0
    decode = prefill = gaps = elapsed = model = 0.0
    extrapolated = 0
    first = last = None
    for event in records:
        seen = event.steps, event.tokens
        if not active:
            active = seen == start
            continue
        if first is None:
            first = event.begin
        last = event.end
        if event.bucket:
            counts[event.bucket] += 1
            lo, hi = ranges.get(event.bucket, (event.position, event.position))
            ranges[event.bucket] = min(lo, event.position), max(hi, event.position)
            total_rows += event.active
            extrapolated += event.position > curves[event.bucket][0][-1]
            duration = estimate(curves[event.bucket], event.position)
            decode += duration
            if previous is not None and not event.reload and previous.bucket == event.bucket:
                observed = (event.begin - previous.begin) / 1e6
                elapsed += observed
                model += prior_duration
                gaps += observed - prior_duration
                intervals += 1
            prior_duration = duration
        else:
            prefill += (event.end - event.begin) / 1e6
            prefills += 1
        previous = event
        if seen == end:
            break
    if first is None or (end is not None and seen != end) or seen[0] - start[0] != sum(counts.values()):
        raise ValueError("Incomplete timing interval")
    return {
        "worker_span_s": (last - first) / 1e9,
        "prefill_calls": prefills,
        "prefill_tokens": seen[1] - start[1],
        "prefill_forward_s": prefill / 1000,
        "calibrated_decode_s": decode / 1000,
        "prefill_share": prefill / (prefill + decode),
        "bucket_steps": dict(sorted(counts.items())),
        "bucket_position_ranges": dict(sorted(ranges.items())),
        "active_decode_rows": total_rows,
        "extrapolated_steps": extrapolated,
        "resident_intervals": intervals,
        "observed_ms": elapsed / intervals if intervals else None,
        "calibrated_ms": model / intervals if intervals else None,
        "gap_including_sampler_ms": gaps / intervals if intervals else None,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("timeline", type=Path)
    parser.add_argument("profile", type=Path, help="tests.real_history log with the same kernels")
    parser.add_argument("--eval", type=Path, help="Directory containing sampling-before and sampling-after")
    parser.add_argument("--start", type=int, nargs=2, metavar=("STEPS", "PREFILL_TOKENS"))
    parser.add_argument("--end", type=int, nargs=2, metavar=("STEPS", "PREFILL_TOKENS"))
    opts = parser.parse_args()
    if opts.eval:
        if opts.start or opts.end:
            parser.error("Pass a single source of interval boundaries")
        opts.start, opts.end = (counters(opts.eval / f"sampling-{key}.json") for key in ("before", "after"))
    with opts.profile.open() as stream:
        curves = calibration(stream)
    data = report(events(opts.timeline), curves, tuple(opts.start or (0, 0)), tuple(opts.end) if opts.end else None)
    print(json.dumps(data, indent=2))


if __name__ == "__main__":
    main()
