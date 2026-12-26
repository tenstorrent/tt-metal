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
from queue import SimpleQueue
from threading import Thread
from time import perf_counter_ns

# Steady clock nanoseconds, next or current step, tag, bucket, active rows, reload.
EVENT = struct.Struct("<QIcBBB")
UNION = struct.Struct("<II23B")


PREFILL_COUNTS = struct.Struct("<6Q")


class PrefillCounter:
    """Cumulative final draws, intermediate rows, processed and restored tokens."""

    def __init__(self, path):
        self.file = Path(path).with_name("prefill_counts.bin").open("wb", buffering=0)
        self.host = self.device = self.intermediate = self.prompt = self.replayed = 0
        self.file.write(PREFILL_COUNTS.pack(0, 0, 0, 0, 0, 0))

    def update(self, device, finals, starts, ends, originals, restored):
        if device:
            self.device += finals
        else:
            self.host += finals
        self.intermediate += len(starts) - finals
        for start, end, original in zip(starts, ends, originals, strict=True):
            end = int(end)
            prompt = max(0, min(end, int(original)) - start)
            self.prompt += prompt
            self.replayed += end - start - prompt
        self.file.seek(0)
        self.file.write(
            PREFILL_COUNTS.pack(self.host, self.device, self.intermediate, self.prompt, self.replayed, restored)
        )

    def close(self):
        self.file.close()


class Recorder:
    def __init__(self, path, event_api=None, *, unions=False):
        self.unions = Path(path).with_name("expert_unions.bin").open("wb", buffering=65536) if unions else None
        self.contexts = {}
        self.file = Path(path).with_name("step_timing.bin").open("wb", buffering=65536)
        self.pending = {}
        self.event_api = event_api
        self.error = None
        if event_api:
            self.events = SimpleQueue()
            self.worker = Thread(target=self._collect, daemon=True, name="CascadePrefillEvents")
            self.worker.start()

    def _collect(self):
        try:
            while (request := self.events.get()) is not None:
                step, event = request
                self.event_api.event_synchronize(event)
                self.mark(step, b"E")
        except Exception as error:
            self.error = error

    def finish_prefill(self, step, batch, finals, mesh=None, marker=None):
        # The last row can be an asynchronous intermediate prompt chunk.
        # Reuse the existing CQ0 window marker. Its observer runs separately
        # and releases the GIL during event_synchronize.
        watch = self.event_api is not None and mesh is not None
        self.mark(step, b"F", batch, finals, watch)
        if watch:
            if marker is None:
                marker = self.event_api.record_event(mesh, 0)
            self.events.put((step, marker))

    def mark(self, step, tag, bucket=0, active=0, reload=False):
        self.file.write(EVENT.pack(perf_counter_ns(), step, tag, bucket, active, reload))

    def enqueue(self, step, tensor):
        self.pending[id(tensor)] = step
        self.mark(step, b"Q")

    def record_union(self, step, values, batch):
        # Sum context over active slots. Different users at the same
        # step can have very different KV read lengths.
        counts = values[16::16].tolist() if batch > 1 else [6] * 23
        self.unions.write(UNION.pack(step, self.contexts.pop(step), *counts))

    def ready(self, tensor):
        self.mark(self.pending.pop(id(tensor)), b"R")

    def close(self):
        if self.event_api is not None:
            self.events.put(None)
            self.worker.join()
        self.file.close()
        if self.unions is not None:
            self.unions.close()
        if self.error:
            raise RuntimeError("Prefill event recorder failed") from self.error


def prefill_intervals(path):
    """Yield (host submission, observed completion) ns. Overlaps are allowed."""
    starts = []
    returns = []
    events = []
    for t, i, tag, _, _, watch in EVENT.iter_unpack(path.read_bytes()):
        if tag == b"P":
            starts.append((i, t))
        elif tag == b"F":
            returns.append((i, t, watch))
        elif tag == b"E":
            events.append((i, t))
    if starts and not returns:
        raise ValueError("This snapshot predates prefill completion logging")
    pending = iter(events)
    for (i, begin), (j, end, watch) in zip(starts, returns, strict=True):
        if watch:
            event = next(pending, None)
            if not event or event[0] != i:
                raise ValueError("Missing asynchronous prefill marker")
            end = event[1]
        if i != j or end < begin:
            raise ValueError("Out-of-order prefill timings")
        yield begin, end
    if next(pending, None) is not None:
        raise ValueError("Unmatched prefill completion")


def read(path):
    starts = {}
    prefill = set()
    for t, i, tag, batch, active, reload in EVENT.iter_unpack(path.read_bytes()):
        if tag == b"P":
            # All prompt calls identify the next submitted step, including
            # intermediate chunks for which no output tensor is needed.
            prefill.add(i)
        elif tag in (b"F", b"E"):
            continue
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
        with args.requests.open("rb") as stream:
            for request in map(json.loads, stream):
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
