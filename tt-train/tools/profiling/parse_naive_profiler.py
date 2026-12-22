# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.

# SPDX-License-Identifier: Apache-2.0

"""Parse NAIVE_PROFILER timestamps from training stdout and print per-step and average timings."""

import math
import re
import sys

WARMUP_STEPS = 2

PHASE_PAIRS = [
    ("forward_ms", "dataloader_step_done", "forward_pass_done"),
    ("backward_ms", "forward_pass_done", "backward_pass_done"),
    ("gradient_sync_ms", "backward_pass_done", "gradient_sync_done"),
    ("optimizer_ms", "gradient_sync_done", "optimizer_step_done"),
]
PHASE_COLS = [name for name, _, _ in PHASE_PAIRS] + ["other_ms"]
COLS = PHASE_COLS + ["total_ms"]


def parse(lines):
    pattern = re.compile(r"\[NAIVE_PROFILER\]\s+(\S+)\s+timestamp_us=(\d+)")
    phase_for_pair = {(start, end): name for name, start, end in PHASE_PAIRS}
    phase_markers = {marker for pair in phase_for_pair for marker in pair}
    phase_totals = {}
    other_ms = 0.0
    other_seen = False
    steps = []
    last_marker = None
    last_ts = None
    prev_optimizer_done_ts = None
    other_anchor_ts = None
    optimizer_done_ts = None

    for line in lines:
        m = pattern.search(line)
        if not m:
            continue
        marker, ts = m.group(1), int(m.group(2))

        if marker.startswith("iteration_"):
            row = dict(phase_totals)
            if other_seen:
                row["other_ms"] = other_ms
            if row:
                row["total_ms"] = sum(row.get(c, 0.0) for c in PHASE_COLS)
                row["step"] = marker
                steps.append(row)
            if optimizer_done_ts is not None:
                prev_optimizer_done_ts = optimizer_done_ts
            other_anchor_ts = prev_optimizer_done_ts
            phase_totals = {}
            other_ms = 0.0
            other_seen = False
            optimizer_done_ts = None
            last_marker = None
            last_ts = None
            continue

        if marker not in phase_markers:
            continue

        if last_marker is not None:
            phase = phase_for_pair.get((last_marker, marker))
            if phase is not None:
                phase_totals[phase] = phase_totals.get(phase, 0.0) + (ts - last_ts) / 1000.0

        if marker == "dataloader_step_done":
            if other_anchor_ts is not None:
                other_ms += (ts - other_anchor_ts) / 1000.0
                other_seen = True
                other_anchor_ts = None
            elif last_marker == "backward_pass_done":
                other_ms += (ts - last_ts) / 1000.0
                other_seen = True

        if marker == "optimizer_step_done":
            optimizer_done_ts = ts

        last_marker = marker
        last_ts = ts

    return steps


def main():
    lines = sys.stdin.readlines() if len(sys.argv) < 2 else open(sys.argv[1]).readlines()
    steps = parse(lines)
    if not steps:
        print("No profiler data found.")
        return

    header = f"{'step':<20}" + "".join(f"{c:>20}" for c in COLS)
    print(header)
    print("-" * len(header))

    for row in steps:
        parts = f"{row['step']:<20}"
        for c in COLS:
            v = row.get(c, float("nan"))
            parts += f"{v:>20.3f}"
        print(parts)

    avg_steps = steps[WARMUP_STEPS:] if len(steps) > WARMUP_STEPS else steps

    sums = {c: 0.0 for c in COLS}
    counts = {c: 0 for c in COLS}
    for row in avg_steps:
        for c in COLS:
            v = row.get(c, float("nan"))
            if not math.isnan(v):
                sums[c] += v
                counts[c] += 1

    print("-" * len(header))
    label = f"avg (skip {WARMUP_STEPS})"
    avg_line = f"{label:<20}"
    for c in COLS:
        avg_line += f"{sums[c] / counts[c]:>20.3f}" if counts[c] > 0 else f"{'N/A':>20}"
    print(avg_line)


if __name__ == "__main__":
    main()
