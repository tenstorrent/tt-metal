# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0
"""Attribute elapsed HTTP sweep time with no extra forwards or device markers."""

import argparse
from ast import literal_eval
from collections import Counter
from pathlib import Path

from ..serving.timing import events
from .served_report import audit
from .worker_report import calibration, estimate, report


def cohort(records, expected, curves):
    """Track requests from first decode submission through the 127th.

    Every reply has 128 tokens (including one sampled by prefill). Count
    blocking prefill calls weighted only by requests already decoding.
    A fresh cohort enters at its first decode, so packed prompts in a
    single forward pass cannot count as waiting for one another.
    """
    live = Counter()
    started = 0
    blocked = model = 0.0
    for r in records:
        if not r.bucket:
            blocked += (r.end - r.begin) / 1e9 * live.total()
            continue
        extra = r.active - live.total()
        if extra < 0 or started + extra > expected:
            raise ValueError("Incomplete or interrupted decode cohort")
        live[127] += extra
        started += extra
        model += estimate(curves[r.bucket], r.position) * r.active / 1000
        live = Counter({k - 1: v for k, v in live.items() if k > 1 and v})
    if live or started != expected:
        raise ValueError("Missing decode submissions")
    return blocked / expected, model / expected


def windows(lines, timeline, curves):
    points = audit(lines)
    (start,) = [literal_eval(s.removeprefix("TTI sampling ")) for s in lines if s.startswith("TTI sampling ")]
    before = (sum(start[k] for k in ("host", "full", "filtered")), start["prefill_tokens"])
    stream = iter(timeline)
    for r in stream:
        if (r.steps, r.tokens) == before:
            anchor = r
            break
    else:
        raise ValueError("Missing end of parameter suite")
    for (users, length), (client, engine, _, steps) in points.items():
        trials = 3 if (users, length) == (1, 128) else 1
        requests = users * trials
        after = before[0] + steps, before[1] + requests * length
        rows = []
        for r in stream:
            rows.append(r)
            if (r.steps, r.tokens) == after:
                break
        if not rows or (rows[-1].steps, rows[-1].tokens) != after:
            raise ValueError("Missing counters at end of speed point")
        blocked, model = cohort(rows, requests, curves)
        data = report([anchor, *rows], curves, before, after)
        anchor = rows[-1]
        observed = engine["tpot"] * 127
        yield users, length, 127 / client["user"], observed, blocked, model, data
        before = after


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("sweep", type=Path)
    parser.add_argument("timeline", type=Path)
    parser.add_argument("profile", type=Path)
    args = parser.parse_args()
    with args.profile.open() as f:
        curves = calibration(f)
    lines = args.sweep.read_text().splitlines()
    print(
        "| Users | Input | Client s | Engine s | Other prefills s | Decode estimate s | Remainder s | Resident ms | Gap ms |"
    )
    print("|---:|---:|---:|---:|---:|---:|---:|---:|---:|")
    for users, length, client, observed, blocked, model, data in windows(lines, events(args.timeline), curves):
        print(
            f"| {users} | {length} | {client:.4f} | {observed:.4f} | {blocked:.4f} | {model:.4f} | {observed - model - blocked:.4f} | "
            f'{data["observed_ms"]:.3f} | {data["gap_including_sampler_ms"]:.3f} |'
        )


if __name__ == "__main__":
    main()
