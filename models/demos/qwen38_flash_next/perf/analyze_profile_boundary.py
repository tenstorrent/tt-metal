# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0
"""Device time of one decode block boundary per part (Task 113), from a tests/test_profile_boundary.py run (Tracy ops
report): the TP reduce (reduce-scatter + all-gather, or the all-gather of the attention), the typecast of the GDN's
fp32 output, the hyper-connection write and the read's programs A and B. It is the measurement behind the replicated
vs fractured residual decision (qwen-fusion-validation phase84_task113_boundary_op/README.md, open question 1).

The fused hyper-connection programs all run through ttnn.generic_op, so the report names them all
GenericOpDeviceOperation; they are told apart by their order in the call, which the boundary mode fixes
(GENERIC_PROGRAMS).

The boundary's time: per call, each chip's total kernel time over the call's ops, the slowest chip of that call (the
chips run in lockstep, so it sets the pace), median over the calls; the same without the TP reduce's ops (the write and
the read alone: what fusing them changes). Per part, for diagnostics: the part's slowest chip per call, median over the
calls; the slowest chip can differ between parts, so the parts need not add up to the boundary's time.

  python models/demos/qwen38_flash_next/perf/analyze_profile_boundary.py --calls 3 --mode staged \\
      generated/profiler/reports/<run>
"""

import argparse
from dataclasses import dataclass

import pandas as pd

from models.demos.qwen38_flash_next.perf.analyze_profile_moe import KERNEL, ops_csv, profiled_ops, split_calls

GENERIC_OP = "GenericOpDeviceOperation"
# The generic_op programs of one boundary call in order, per DecodeBoundary mode (tt/fused/boundary.py).
GENERIC_PROGRAMS = {
    "staged": ("hc_write", "hc_read_a", "hc_read_b"),
    "fused_write": ("hc_read_a+write", "hc_read_b"),
    # The read hyper-connection running the merged read (HyperConnection.read_v2, QWEN38_HC_READ_V2).
    "staged_v2": ("hc_write", "hc_read_v2"),
    "fused_write_v2": ("hc_read_v2+write",),
}
# Report parts in this order; ops matched by OP CODE substring.
TP_REDUCE_OPS = ("ReduceScatter", "AllGather", "AllReduce", "AllBroadcast")
PARTS = ("tp_reduce", "typecast", *dict.fromkeys(p for names in GENERIC_PROGRAMS.values() for p in names), "other")


def label_ops(codes, mode):
    """The boundary part of each op of one call, in call order (codes: the OP CODE column)."""
    programs = iter(GENERIC_PROGRAMS[mode])
    labels = []
    for code in codes:
        code = str(code)
        if code.startswith(GENERIC_OP):
            label = next(programs, None)
            if label is None:
                raise SystemExit(f"more {GENERIC_OP} ops in a call than the {mode} boundary runs")
        elif any(name in code for name in TP_REDUCE_OPS):
            label = "tp_reduce"
        elif "Typecast" in code:
            label = "typecast"
        else:
            label = "other"
        labels.append(label)
    missing = list(programs)
    if missing:
        raise SystemExit(f"the {mode} boundary runs {missing} as well, not found in the call")
    return labels


@dataclass(frozen=True)
class BoundaryTimes:
    """Kernel us of one boundary call (median over the profiled calls)."""

    total: float  # the whole call: per call the slowest chip's total, median over the calls
    write_read: float  # the same without the TP reduce's ops: the write and the read
    parts: dict  # {part: us}, PARTS order, parts with no op left out: each part's slowest chip (diagnostic)


def _slowest_chip(ops):
    """Kernel us of these ops: summed per chip per call, the slowest chip of each call, median over the calls."""
    per_chip = ops.groupby(["call", "DEVICE ID"])[KERNEL].sum()
    return float(per_chip.groupby("call").max().median()) / 1e3


def boundary_times(ops, calls, mode, where="report"):
    """ops: the profiled op rows (profiled_ops) of `calls` boundary calls in this mode -> BoundaryTimes."""
    per_call = split_calls(ops, calls, where)
    first = ops[(ops["call"] == 0) & (ops["DEVICE ID"] == ops["DEVICE ID"].iloc[0])].sort_values("pos")
    labels = dict(zip(range(per_call), label_ops(first["OP CODE"], mode)))
    ops = ops.assign(part=ops["pos"].map(labels))
    present = set(ops["part"])
    return BoundaryTimes(
        total=_slowest_chip(ops),
        write_read=_slowest_chip(ops[ops["part"] != "tp_reduce"]),
        parts={part: _slowest_chip(ops[ops["part"] == part]) for part in PARTS if part in present},
    )


def report(path, calls, mode):
    csv = ops_csv(path)
    times = boundary_times(profiled_ops(pd.read_csv(csv)), calls, mode, csv)
    print(f"## {csv.parent.name} ({mode})")
    print(f"boundary kernel time per call: {times.total:.1f} us (slowest chip's total per call, median of {calls})")
    print(f"without the TP reduce (the write and the read): {times.write_read:.1f} us")
    print("per part (diagnostic: each part's slowest chip, median; need not add up to the total):")
    print("| part | kernel us |")
    print("|---|---|")
    for part, us in times.parts.items():
        print(f"| {part} | {us:.1f} |")
    print()


def main():
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("--calls", type=int, required=True, help="profiled calls per run (PROFILED_CALLS of the test)")
    p.add_argument("--mode", choices=sorted(GENERIC_PROGRAMS), required=True, help="the profiled boundary mode")
    p.add_argument("runs", nargs="+", help="report directories (generated/profiler/reports/<run>) or ops CSVs")
    args = p.parse_args()
    for run in args.runs:
        report(run, args.calls, args.mode)


if __name__ == "__main__":
    main()
