# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0
"""Device time of one decode block boundary per part (Task 113), from a tests/test_profile_boundary.py run (Tracy ops
report): the TP reduce (reduce-scatter + all-gather, or the all-gather of the attention), the typecast of the GDN's
fp32 output, the hyper-connection write and the read's programs A and B. It is the measurement behind the replicated
vs fractured residual decision (qwen-fusion-validation phase84_task113_boundary_op/README.md, open question 1).

The fused hyper-connection programs all run through ttnn.generic_op, so the report names them all
GenericOpDeviceOperation; they are told apart by their order in the call, which the boundary mode fixes
(GENERIC_PROGRAMS). Per part: the kernel time of the slowest chip of each call (the chips run in lockstep), median
over the calls, and its share of the boundary.

  python models/demos/qwen38_flash_next/perf/analyze_profile_boundary.py --calls 3 --mode staged \\
      generated/profiler/reports/<run>
"""

import argparse

import pandas as pd

from models.demos.qwen38_flash_next.perf.analyze_profile_moe import KERNEL, ops_csv, profiled_ops, split_calls

GENERIC_OP = "GenericOpDeviceOperation"
# The generic_op programs of one boundary call in order, per DecodeBoundary mode (tt/fused/boundary.py).
GENERIC_PROGRAMS = {
    "staged": ("hc_write", "hc_read_a", "hc_read_b"),
    "fused_write": ("hc_read_a+write", "hc_read_b"),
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


def part_times(ops, calls, mode, where="report"):
    """ops: the profiled op rows (profiled_ops) -> {part: kernel us} (slowest chip per call, median over the calls),
    in PARTS order, parts with no op left out."""
    per_call = split_calls(ops, calls, where)
    first = ops[(ops["call"] == 0) & (ops["DEVICE ID"] == ops["DEVICE ID"].iloc[0])].sort_values("pos")
    labels = dict(zip(range(per_call), label_ops(first["OP CODE"], mode)))
    ops = ops.assign(part=ops["pos"].map(labels))
    per_chip = ops.groupby(["part", "call", "DEVICE ID"])[KERNEL].sum()
    slowest = per_chip.groupby(["part", "call"]).max().groupby("part").median() / 1e3
    return {part: float(slowest[part]) for part in PARTS if part in slowest.index}


def report(path, calls, mode):
    csv = ops_csv(path)
    parts = part_times(profiled_ops(pd.read_csv(csv)), calls, mode, csv)
    total = sum(parts.values())
    print(f"## {csv.parent.name} ({mode})")
    print(f"boundary kernel time per call: {total:.1f} us (sum of the parts' slowest chips, median of {calls})")
    print("| part | kernel us | share |")
    print("|---|---|---|")
    for part, us in parts.items():
        print(f"| {part} | {us:.1f} | {100 * us / total:.0f}% |")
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
