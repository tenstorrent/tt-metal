# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0
"""Opt-in timing of scheduled, submitted and completed decode rows.

The runtime already synchronizes the output event before handing over the
CPU tensor. Never synchronize from this probe. If the next submit begins
after the prior return, the positive difference is a lower bound on exposed
host work. An earlier submit may overlap the previous step. This measures
host-visible intervals, not device kernel boundaries.
"""

import argparse
import json
import statistics
import struct
from collections import defaultdict
from pathlib import Path
from time import perf_counter_ns

# Steady clock nanoseconds, next or current step, tag, bucket, active rows, reload.
EVENT = struct.Struct("<QIcBBB")


class Recorder:
    def __init__(self, path):
        self.file = Path(path).with_name("step_timing.bin").open("wb", buffering=65536)
        self.pending = {}

    def mark(self, step, tag, bucket=0, active=0, reload=False):
        self.file.write(EVENT.pack(perf_counter_ns(), step, tag, bucket, active, reload))

    def enqueue(self, step, tensor):
        self.pending[id(tensor)] = step
        self.mark(step, b"Q")

    def ready(self, tensor):
        self.mark(self.pending.pop(id(tensor)), b"R")

    def close(self):
        self.file.close()


def read(path):
    starts = {}
    prefill = set()
    for t, i, tag, batch, active, reload in EVENT.iter_unpack(path.read_bytes()):
        if tag == b"P":
            # All prompt calls identify the next submitted step, including
            # intermediate chunks for which no output tensor is needed.
            prefill.add(i)
        elif tag in (b"D", b"H"):
            if i in starts:
                raise ValueError(f"Duplicate start for step {i}")
            starts[i] = dict(begin=t, host=tag == b"H", batch=batch, active=active, reload=reload, prefill=i in prefill)
        else:
            starts[i][{b"S": "submitted", b"Q": "enqueued", b"R": "ready"}[tag]] = t
    return starts


def summarize(steps, start=0, end=float("inf")):
    groups = defaultdict(list)
    for i, s in steps.items():
        if not start <= s["begin"] <= end:
            continue
        mode = "host" if s["host"] else "device"
        g = groups[(mode, s["batch"], s["active"])]
        row = dict(reloaded=s["reload"], prefill=s["prefill"])
        g.append(row)
        if "submitted" in s:
            row["submit_ms"] = (s["submitted"] - s["begin"]) / 1e6
        if "ready" in s:
            row["elapsed_ms"] = (s["ready"] - s["begin"]) / 1e6
        n = steps.get(i + 1)
        if n is None or n["prefill"] or n["begin"] > end or n["host"] != s["host"]:
            continue
        row["period_ms"] = (n["begin"] - s["begin"]) / 1e6
        if "ready" in s:
            row["gap_ms"] = max(0, n["begin"] - s["ready"]) / 1e6
            row["overlapped"] = n["begin"] < s["ready"]
    for (mode, batch, active), rows in sorted(groups.items()):
        metrics = dict(mode=mode, bucket=batch, active=active, steps=len(rows))
        for field in ("reloaded", "prefill", "overlapped"):
            metrics[field] = sum(r.get(field, 0) for r in rows)
        for field in ("submit_ms", "elapsed_ms", "period_ms", "gap_ms"):
            samples = [r[field] for r in rows if field in r]
            if samples:
                metrics[field] = dict(n=len(samples), mean=statistics.mean(samples), median=statistics.median(samples))
        yield metrics


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("binary", type=Path)
    parser.add_argument("--requests", type=Path, help="Optional measure.py JSONL used to split the records")
    args = parser.parse_args()
    steps = read(args.binary)
    if args.requests:
        for line in args.requests.read_text().splitlines():
            request = json.loads(line)
            if "rows" not in request:
                continue
            begin = min(r["start"] for r in request["rows"])
            end = max(r["times"][-1] for r in request["rows"])
            groups = list(summarize(steps, begin * 1e9, end * 1e9))
            print(json.dumps(dict(name=request["name"], steps=request["steps"], groups=groups)))
    else:
        for group in summarize(steps):
            print(json.dumps(group))


if __name__ == "__main__":
    main()
