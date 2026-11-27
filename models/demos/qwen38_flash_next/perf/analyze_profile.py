# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0
"""Per-module device time, top ops and host overhead of a profiled run (bench.py --profile under Tracy).

Reads the Tracy ops report (ops_perf_results_*.csv) and the bench's profile.json. The profiled prefill and decode
step lie between `QWEN38_PROFILE_BEGIN/END <phase>` signposts; inside them `QWEN38_BEGIN/END <module>` signposts
(instrument.py) open and close module regions, and every op is charged to the innermost open region. Collectives
(instrument.CCL_PATTERN) are charged to "ccl" whatever region issued them.

The report has one row per op per chip (GLOBAL CALL COUNT is unique per op and chip). Times are summed per chip;
a module's or an op's time is that of its slowest chip (the chips run in lockstep through the collectives, so the
slowest one sets the pace). The device span of a chip runs from the firmware start of its first op in the phase to
the firmware end of its last; what the firmware durations do not cover is idle time between ops, mostly the device
waiting for the host to dispatch the next op. Host overhead is the host wall time of the phase minus the device span
of the slowest chip.

  python models/demos/qwen38_flash_next/perf/analyze_profile.py <bench out dir> [--ops-csv <report.csv>] \
      [--module hyper_connection ...]

--module also breaks a module down by op, first input shape (both operands for a matmul) and math fidelity, each row
on its slowest chip. Without --ops-csv, the newest report under $TT_METAL_HOME/generated/profiler/reports is used. Writes
profile_analysis.json and profile_analysis.md into the bench output directory.
"""

import argparse
import json
import os
import re
from collections import defaultdict
from pathlib import Path

import pandas as pd

from models.demos.qwen38_flash_next.perf.instrument import MODULES, SIGNPOST_BEGIN, SIGNPOST_END, is_ccl

PHASE_BEGIN = "QWEN38_PROFILE_BEGIN"
PHASE_END = "QWEN38_PROFILE_END"
CATEGORIES = MODULES + ("ccl",)
TOP_OPS = 15

KERNEL = "DEVICE KERNEL DURATION [ns]"
FW = "DEVICE FW DURATION [ns]"
OP_TO_OP = "OP TO OP LATENCY [ns]"
HOST = "HOST DURATION [ns]"
FW_START = "DEVICE FW START CYCLE"
FW_END = "DEVICE FW END CYCLE"
FIDELITY = "MATH FIDELITY"


def _logical(v):
    """A shape cell of the ops report, "4096[4096]" (padded[logical]) -> "4096"; empty -> None."""
    s = str(v).strip()
    if s in ("", "nan", "None"):
        return None
    m = re.search(r"\[(\d+)\]", s)
    return m.group(1) if m else s


def _shapes(df):
    """Per op: its first input's logical Y x X, and " x " the second input's for a matmul (both operands matter)."""

    def shape(i):
        y = df.get(f"INPUT_{i}_Y_PAD[LOGICAL]", pd.Series([None] * len(df), index=df.index)).map(_logical)
        x = df.get(f"INPUT_{i}_X_PAD[LOGICAL]", pd.Series([None] * len(df), index=df.index)).map(_logical)
        return [f"{a}x{b}" if a and b else "" for a, b in zip(y, x)]

    first, second = shape(0), shape(1)
    return [
        f"{a} x {b}" if b and "matmul" in str(code).lower() else a for code, a, b in zip(df["OP CODE"], first, second)
    ]


def latest_ops_csv():
    root = Path(os.environ.get("TT_METAL_PROFILER_DIR", Path(__file__).resolve().parents[4] / "generated/profiler"))
    reports = sorted((root / "reports").glob("*/ops_perf_results_*.csv"))
    if not reports:
        raise FileNotFoundError(f"no ops report under {root / 'reports'}")
    return reports[-1]


def _signpost(code):
    return str(code).strip().strip("`").strip()


def attribute(df):
    """Ops report (rows in host order) -> {phase: DataFrame of its ops with "category" and "module" columns}."""
    missing = [c for c in (KERNEL, FW, OP_TO_OP, HOST, FW_START, FW_END) if c not in df]
    if missing:
        raise SystemExit(f"the ops report has no device data (missing {', '.join(missing)}); run under `tracy -r`")
    for col in (KERNEL, FW, OP_TO_OP, HOST, FW_START, FW_END):
        df[col] = pd.to_numeric(df[col], errors="coerce").fillna(0.0)
    cols = ("OP CODE", "OP TYPE", "DEVICE ID", KERNEL, FW, OP_TO_OP, HOST, FW_START, FW_END)
    shapes = _shapes(df)
    fidelity = df.get(FIDELITY, pd.Series([""] * len(df), index=df.index)).fillna("").astype(str)
    phases = defaultdict(list)
    phase, stack = None, []
    for code, op_type, device, kernel, fw, gap, host, start, end, shape, fid in zip(
        *(df[c] for c in cols), shapes, fidelity
    ):
        if op_type == "signpost":
            kind, _, name = _signpost(code).partition(" ")
            if kind == PHASE_BEGIN:
                phase, stack = name, []
            elif kind == PHASE_END:
                phase = None
            elif kind == SIGNPOST_BEGIN:
                stack.append(name)
            elif kind == SIGNPOST_END and stack:
                stack.pop()
            continue
        if phase is None:
            continue
        module = stack[-1] if stack else "other"
        phases[phase].append(
            {
                "op": str(code),
                "category": "ccl" if is_ccl(str(code)) else module,
                "module": module,
                "device": device,
                "kernel_ns": kernel,
                "fw_ns": fw,
                "op_to_op_ns": gap,
                "host_ns": host,
                "fw_start_cycle": start,
                "fw_end_cycle": end,
                "shape": shape,
                "fidelity": fid,
            }
        )
    return {p: pd.DataFrame(rows) for p, rows in phases.items()}


def module_ops(ops, module):
    """A module's device time by op, first input shape and math fidelity (collectives excluded: they are "ccl"): each
    row's total on its slowest chip, sorted by it, with its share of the module's slowest-chip time."""
    mine = ops[ops["category"] == module]
    if mine.empty:
        return []
    module_ns = mine.groupby("device")["kernel_ns"].sum().max()
    keys = ["op", "shape", "fidelity"]
    per = mine.groupby([*keys, "device"]).agg(total_ns=("kernel_ns", "sum"), calls=("kernel_ns", "size"))
    per = per.reset_index()
    worst = per.loc[per.groupby(keys)["total_ns"].idxmax()]
    return [
        {
            "op": r.op,
            "shape": r.shape,
            "fidelity": r.fidelity,
            "calls_per_chip": int(r.calls),
            "total_ms": r.total_ns / 1e6,
            "mean_us": r.total_ns / r.calls / 1e3,
            "share_pct": 100.0 * r.total_ns / module_ns if module_ns else None,
        }
        for r in worst.sort_values("total_ns", ascending=False).itertuples()
    ]


def analyze_phase(ops, wall_s=None, modules_detail=()):
    chips = ops.groupby("device")
    per_chip = ops.groupby(["device", "category"])["kernel_ns"].sum().unstack(fill_value=0.0)
    chip_kernel = chips["kernel_ns"].sum()
    total_kernel = chip_kernel.max()
    modules = {}
    for cat in CATEGORIES:
        if cat in per_chip:
            col = per_chip[cat]
            modules[cat] = {
                "max_chip_ms": col.max() / 1e6,
                "mean_chip_ms": col.mean() / 1e6,
                "share_pct": 100.0 * col.max() / total_kernel if total_kernel else None,
            }

    # Device span per chip, cycles -> ns at the chip's own clock (FW duration ns over FW cycles).
    timed = ops[ops["fw_end_cycle"] > ops["fw_start_cycle"]]
    span = timed.groupby("device").agg(
        start=("fw_start_cycle", "min"),
        end=("fw_end_cycle", "max"),
        fw_ns=("fw_ns", "sum"),
        fw_cycles=("fw_end_cycle", "sum"),
    )
    span["fw_cycles"] -= timed.groupby("device")["fw_start_cycle"].sum()
    span["span_ns"] = (span["end"] - span["start"]) * span["fw_ns"] / span["fw_cycles"]
    # No op with firmware cycles (device profiler buffers overflowed, or no device data): no span to report.
    span_ms = idle_ms = critical_chip = None
    if len(span):
        span_ms = span["span_ns"].max() / 1e6
        idle_ms = (span["span_ns"] - span["fw_ns"]).max() / 1e6
        # The chip with the longest span, with its own firmware / idle / kernel split, so the parts add up.
        crit = span["span_ns"].idxmax()
        critical_chip = {
            "device": int(crit),
            "span_ms": span.at[crit, "span_ns"] / 1e6,
            "fw_ms": span.at[crit, "fw_ns"] / 1e6,
            "idle_ms": (span.at[crit, "span_ns"] - span.at[crit, "fw_ns"]) / 1e6,
            "kernel_ms": chip_kernel[crit] / 1e6,
        }
    # The first op of a phase reports its distance to whatever ran before the phase: leave it out.
    gaps = ops[ops.groupby("device").cumcount() > 0]["op_to_op_ns"]

    # Top ops: summed per chip, the slowest chip's total.
    per_op = ops.groupby(["op", "device"]).agg(total_ns=("kernel_ns", "sum"), calls=("kernel_ns", "size"))
    per_op = per_op.reset_index()
    worst = per_op.loc[per_op.groupby("op")["total_ns"].idxmax()].set_index("op")
    category = ops.groupby("op")["category"].agg(lambda c: c.mode()[0])
    top_ops = [
        {
            "op": op,
            "category": category[op],
            "calls_per_chip": int(r.calls),
            "total_ms": r.total_ns / 1e6,
            "mean_us": r.total_ns / r.calls / 1e3,
            "share_pct": 100.0 * r.total_ns / total_kernel if total_kernel else None,
        }
        for op, r in worst.sort_values("total_ns", ascending=False).head(TOP_OPS).iterrows()
    ]
    return {
        "device_programs_per_chip": int(chips.size().max()),
        "chips": int(ops["device"].nunique()),
        "modules": modules,
        "top_ops": top_ops,
        "device_kernel_ms": total_kernel / 1e6,
        "device_fw_ms": chips["fw_ns"].sum().max() / 1e6,
        "device_span_ms": span_ms,
        "device_idle_ms": idle_ms,
        "critical_chip": critical_chip,
        "op_to_op_median_us": float(gaps.median()) / 1e3 if len(gaps) else None,
        "host_wall_ms": None if wall_s is None else wall_s * 1e3,
        "host_overhead_ms": None if wall_s is None or span_ms is None else wall_s * 1e3 - span_ms,
        "module_ops": {m: module_ops(ops, m) for m in modules_detail},
    }


def header(meta):
    """What the tables measure: the profiled stack, the input and the profiler caveat."""
    n, full = meta.get("n_layers"), meta.get("full_layers")
    if full is None:
        stack = f"the first {n} decoder layers"
    elif n == full:
        stack = f"the full model ({n} decoder layers)"
    else:
        stack = f"the first {n} of {full} decoder layers (a bounded stack, not the full model)"
    lines = [
        "## Profile",
        "",
        f"Measured on {stack}: one prefill of {meta.get('isl')} tokens and one decode step, batch "
        f"{meta.get('batch')}. Every number below is measured on that stack; nothing is scaled to more layers. "
        "The embedding and lm_head run once per pass, so their share is larger than in the full model.",
        "",
        "Measured under the Tracy profiler, which adds host time: host wall time and the gaps between ops are "
        "larger than in the timing runs. Per-op device kernel times are not affected.",
    ]
    if meta.get("profile_flush_layers"):
        lines += [
            "",
            f"The device profiler was read every {meta['profile_flush_layers']} layers inside the profiled passes; "
            "that time counts as host time and as device idle time here.",
        ]
    if meta.get("note"):
        lines += ["", meta["note"]]
    return lines + [""]


def markdown(result):
    lines = header(result.get("profile", {}))
    for phase, r in result["phases"].items():
        lines += [
            f"### {phase}",
            "",
            f"{r['device_programs_per_chip']} device programs per chip on {r['chips']} chips; median gap between "
            f"ops on a chip {_f(r['op_to_op_median_us'], 1)} us.",
            "",
            "| | ms |",
            "|---|--:|",
            f"| host wall time | {_f(r['host_wall_ms'])} |",
            f"| device span, first op start to last op end (slowest chip) | {_f(r['device_span_ms'])} |",
            f"| device firmware time, sum over ops | {_f(r['device_fw_ms'])} |",
            f"| device kernel time, sum over ops | {_f(r['device_kernel_ms'])} |",
            f"| device idle between ops (span - firmware) | {_f(r['device_idle_ms'])} |",
            f"| host overhead (wall - device span) | {_f(r['host_overhead_ms'])} |",
            "",
            "| module | device ms (slowest chip) | mean chip ms | share of kernel time |",
            "|---|--:|--:|--:|",
        ]
        for cat, m in sorted(r["modules"].items(), key=lambda kv: -kv[1]["max_chip_ms"]):
            lines.append(f"| {cat} | {_f(m['max_chip_ms'])} | {_f(m['mean_chip_ms'])} | {_f(m['share_pct'], 1)}% |")
        lines += [
            "",
            "| # | op | module | calls per chip | total ms | mean us | share |",
            "|--:|---|---|--:|--:|--:|--:|",
        ]
        for i, o in enumerate(r["top_ops"], 1):
            lines.append(
                f"| {i} | `{o['op']}` | {o['category']} | {o['calls_per_chip']} | {_f(o['total_ms'])} | "
                f"{_f(o['mean_us'], 1)} | {_f(o['share_pct'], 1)}% |"
            )
        for module, rows in r.get("module_ops", {}).items():
            lines += [
                "",
                f"Ops of `{module}` (slowest chip per row; share of the module's time):",
                "",
                "| op | input shape | fidelity | calls per chip | total ms | mean us | share |",
                "|---|---|---|--:|--:|--:|--:|",
            ]
            lines += [
                f"| `{o['op']}` | {o['shape']} | {o['fidelity']} | {o['calls_per_chip']} | {_f(o['total_ms'])} | "
                f"{_f(o['mean_us'], 1)} | {_f(o['share_pct'], 1)}% |"
                for o in rows
            ]
        lines.append("")
    return "\n".join(lines)


def _f(v, digits=2):
    return "-" if v is None else f"{v:.{digits}f}"


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("bench_dir", type=Path, help="bench.py --profile output directory (has profile.json)")
    p.add_argument("--ops-csv", type=Path, help="Tracy ops report (default: the newest one)")
    p.add_argument(
        "--module",
        action="append",
        default=[],
        choices=CATEGORIES,
        help="also break this module down by op, input shape and fidelity (repeatable)",
    )
    a = p.parse_args(argv)
    ops_csv = a.ops_csv or latest_ops_csv()
    meta = json.loads((a.bench_dir / "profile.json").read_text())
    phases = attribute(pd.read_csv(ops_csv, low_memory=False))
    if not phases:
        raise SystemExit(f"{ops_csv}: no {PHASE_BEGIN} signposts; was it produced by bench.py --profile?")
    result = {
        "ops_csv": str(ops_csv),
        "profile": meta,
        "phases": {p: analyze_phase(ops, meta["host_wall_s"].get(p), a.module) for p, ops in phases.items()},
    }
    (a.bench_dir / "profile_analysis.json").write_text(json.dumps(result, indent=2) + "\n")
    md = markdown(result)
    (a.bench_dir / "profile_analysis.md").write_text(md)
    print(md)


if __name__ == "__main__":
    main()
