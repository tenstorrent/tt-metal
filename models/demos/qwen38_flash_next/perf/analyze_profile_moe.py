# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0
"""Device time and op count per call of a tests/test_profile_moe.py run (Tracy ops report).

Keeps the ops between the PROFILE_START / PROFILE_END signposts (the profiled calls), splits each chip's ops into the
calls and reports per call: the op count per chip, and the device kernel and firmware time of the slowest chip
(the chips run in lockstep, so the slowest one sets the pace), median over the calls; then every op of a call with
its kernel time, slowest chip, median over the calls.

  python models/demos/qwen38_flash_next/perf/analyze_profile_moe.py --calls 3 generated/profiler/reports/<run> [...]

--calls is the number of profiled calls of the run (PROFILED_CALLS in tests/test_profile_moe.py).

When a call runs the sparse experts (one unified_routed_expert_ffn program per local expert), it also reports per
call, on the slowest chip: the expert programs' count, kernel time, firmware time and the op-to-op gaps before them,
and the same per expert (Task 93: the fixed per-expert cost).
"""

import argparse
from pathlib import Path

import pandas as pd

KERNEL = "DEVICE KERNEL DURATION [ns]"
FW = "DEVICE FW DURATION [ns]"
OP_TO_OP = "OP TO OP LATENCY [ns]"
EXPERT_OP = "unifiedroutedexpert"


def ops_csv(path):
    path = Path(path)
    if not path.is_dir():
        return path
    reports = sorted(path.glob("ops_perf_results_*.csv"))
    if not reports:
        raise SystemExit(f"{path}: no ops_perf_results_*.csv")
    return reports[-1]


def profiled_ops(df):
    """The op rows between the PROFILE_START and PROFILE_END signposts, in host order."""
    inside, rows = False, []
    for i, (code, op_type) in enumerate(zip(df["OP CODE"], df["OP TYPE"])):
        if op_type == "signpost":
            name = str(code).strip().strip("`").strip()
            if name == "PROFILE_START":
                inside = True
            elif name == "PROFILE_END":
                inside = False
        elif inside:
            rows.append(i)
    ops = df.iloc[rows].copy()
    for col in (KERNEL, FW, OP_TO_OP):
        if col not in ops:
            ops[col] = 0.0
        ops[col] = pd.to_numeric(ops[col], errors="coerce").fillna(0.0)
    return ops


def split_calls(ops, calls, where):
    """Number each chip's profiled ops by call ("call") and position in the call ("pos") -> ops per call. Raises
    SystemExit when the ops do not split into `calls` identical calls on every chip (where: the report, for the
    message)."""
    counts = ops.groupby("DEVICE ID").size()
    if ops.empty or counts.nunique() != 1 or counts.iloc[0] % calls:
        raise SystemExit(f"{where}: ops per chip {sorted(map(int, counts.unique()))} do not split into {calls} calls")
    per_call = int(counts.iloc[0]) // calls
    position = ops.groupby("DEVICE ID").cumcount()
    ops["call"], ops["pos"] = position // per_call, position % per_call
    if ops.groupby(["DEVICE ID", "call"])["OP CODE"].agg(tuple).nunique() != 1:
        raise SystemExit(f"{where}: the calls do not run the same ops in the same order on every chip")
    return per_call


def analyze(path, calls):
    csv = ops_csv(path)
    ops = profiled_ops(pd.read_csv(csv))
    counts = ops.groupby("DEVICE ID").size()
    per_call = split_calls(ops, calls, csv)

    # Per call, the chip with the largest total kernel time, and that same chip's firmware time.
    per_chip = ops.groupby(["call", "DEVICE ID"])[[KERNEL, FW]].sum()
    slowest_chip = per_chip.loc[per_chip.groupby("call")[KERNEL].idxmax()]
    by_op = ops.groupby(["pos", "call"]).agg(op=("OP CODE", "first"), kernel=(KERNEL, "max"))
    by_op = by_op.groupby("pos").agg(op=("op", "first"), kernel=("kernel", "median"))

    print(f"## {Path(path).name}")
    print(f"ops per call (per chip): {per_call}, chips: {len(counts)}")
    print(f"device kernel per call:  {slowest_chip[KERNEL].median() / 1e3:.1f} us (slowest chip, median of {calls})")
    print(f"device FW per call:      {slowest_chip[FW].median() / 1e3:.1f} us")
    print("| # | op | kernel us |")
    print("|---|---|---|")
    for pos, r in by_op.iterrows():
        print(f"| {pos} | {r.op} | {r.kernel / 1e3:.1f} |")
    print()
    expert_summary(ops, slowest_chip, calls)


def expert_summary(ops, slowest_chip, calls):
    """The sparse expert programs of each call on its slowest chip: count, kernel / FW time and the gaps before them."""
    experts = ops[ops["OP CODE"].astype(str).str.lower().str.contains(EXPERT_OP)]
    if experts.empty:
        return
    chips = set(slowest_chip.index)
    on_slowest = experts[[(c, d) in chips for c, d in zip(experts["call"], experts["DEVICE ID"])]]
    per_call = on_slowest.groupby("call").agg(
        n=("OP CODE", "size"), kernel=(KERNEL, "sum"), fw=(FW, "sum"), gap=(OP_TO_OP, "sum")
    )
    m = per_call.median()
    n = int(m["n"])
    print(f"### expert programs (slowest chip, median of {calls})")
    print("| | per call us | per expert us |")
    print("|---|---|---|")
    print(f"| programs | {n} | |")
    for label, col in (("kernel", "kernel"), ("FW", "fw"), ("op-to-op gap before", "gap"), ("kernel + gap", None)):
        total = m["kernel"] + m["gap"] if col is None else m[col]
        print(f"| {label} | {total / 1e3:.1f} | {total / n / 1e3:.1f} |")
    print()


def main():
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("--calls", type=int, required=True, help="profiled calls per run (PROFILED_CALLS of the test)")
    p.add_argument("runs", nargs="+", help="report directories (generated/profiler/reports/<run>) or ops CSVs")
    args = p.parse_args()
    for run in args.runs:
        analyze(run, args.calls)


if __name__ == "__main__":
    main()
