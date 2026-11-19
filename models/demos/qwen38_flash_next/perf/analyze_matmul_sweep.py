# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0
"""Device time per variant of a tests/test_decode_matmul_sweep.py run: its results JSON joined with the Tracy report.

For each variant, the ops between its start_<variant> / end_<variant> signposts are split into the profiled calls.
Per variant, the report gives:
- the device kernel time per call (the call's ops summed, median over the calls);
- the effective weight bandwidth (weight bytes / time) and its share of the 512 GB/s DRAM peak;
- the speedup over the default program;
- the time per decode step at the matmul's calls per step;
- PCC, and whether the output is bit-identical to the default program's.
Variants the device rejected are listed with their error.

  python models/demos/qwen38_flash_next/perf/analyze_matmul_sweep.py \
      generated/qwen38_matmul_sweep/<matmul>.json generated/profiler/reports/<run> [--out report.md]
"""

import argparse
import json
from pathlib import Path

import pandas as pd

from models.demos.qwen38_flash_next.perf.analyze_profile_moe import KERNEL, ops_csv

DRAM_PEAK_GB_S = 512


def variant_ops(df):
    """{variant: kernel ns of each op between start_<variant> and end_<variant>, in host order} (one chip)."""
    spans, current = {}, None
    kernels = pd.to_numeric(df[KERNEL], errors="coerce").fillna(0.0)
    for code, op_type, kernel in zip(df["OP CODE"], df["OP TYPE"], kernels):
        if op_type == "signpost":
            name = str(code).strip().strip("`").strip()
            if name.startswith("start_"):
                current = name[len("start_") :]
                spans[current] = []
            elif name.startswith("end_"):
                current = None
        elif current is not None:
            spans[current].append(float(kernel))
    return spans


def per_call_us(ops, calls):
    """Median over the calls of each call's summed kernel time, in us."""
    if not ops or len(ops) % calls:
        raise ValueError(f"{len(ops)} ops do not split into {calls} calls")
    n = len(ops) // calls
    totals = sorted(sum(ops[i * n : (i + 1) * n]) for i in range(calls))
    return totals[calls // 2] / 1e3


def report(result, csv):
    df = pd.read_csv(csv)
    if df["DEVICE ID"].nunique() != 1:
        raise SystemExit(f"{csv}: expected one chip, found {df['DEVICE ID'].nunique()}")
    spans = variant_ops(df)
    calls = result["profiled_calls"]
    rows, errors = [], []
    for r in result["variants"]:
        if r["status"] != "ok":
            errors.append(r)
            continue
        us = per_call_us(spans[r["variant"]], calls)
        rows.append({**r, "us": us, "gb_s": result["weight_bytes"] / us / 1e3})
    default_us = next(r["us"] for r in rows if r["variant"] == "default")

    shape = f"[{result['batch']}] x " if result["batch"] > 1 else ""
    lines = [
        f"## {result['matmul']}: {shape}{result['m']} x {result['k']} x {result['n']} {result['weight_dtype']}",
        f"weight {result['weight_bytes'] / 1e6:.2f} MB, floor {result['floor_us']:.1f} us at {DRAM_PEAK_GB_S} GB/s, "
        f"{result['calls_per_step']} calls per decode step, device grid {result['device_grid']}, "
        f"median of {calls} calls, {len(rows)} variants ran, {len(errors)} rejected",
        "",
        "| variant | us | GB/s | % peak | speedup | ms/step | PCC | identical to default |",
        "|---|---|---|---|---|---|---|---|",
    ]
    for r in sorted(rows, key=lambda r: r["us"]):
        lines.append(
            f"| {r['variant']} | {r['us']:.1f} | {r['gb_s']:.0f} | {100 * r['gb_s'] / DRAM_PEAK_GB_S:.0f} | "
            f"{default_us / r['us']:.2f}x | {r['us'] * result['calls_per_step'] / 1e3:.2f} | {r['pcc']:.6f} | "
            f"{'yes' if r['bit_identical_to_default'] else 'no (max diff %.3g)' % r['max_abs_diff_to_default']} |"
        )
    if errors:
        lines += ["", "Rejected by the device:", ""]
        lines += [f"- {r['variant']}: {r['error']}" for r in errors]
    return "\n".join(lines) + "\n"


def main():
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("results", type=Path, help="generated/qwen38_matmul_sweep/<matmul>.json of the run")
    p.add_argument("run", help="the run's report directory (generated/profiler/reports/<run>) or its ops CSV")
    p.add_argument("--out", type=Path, help="also write the report to this markdown file")
    args = p.parse_args()
    md = report(json.loads(args.results.read_text()), ops_csv(args.run))
    print(md)
    if args.out:
        args.out.write_text(md)


if __name__ == "__main__":
    main()
