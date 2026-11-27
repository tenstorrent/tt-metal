# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0
"""Device time per variant of a tests/test_decode_matmul_sweep.py run: its results JSON joined with the Tracy report.

For each variant, the ops between its start_<variant> / end_<variant> signposts are split into the profiled calls.
Before any timing, the run is validated (SweepReportError on a mismatch): every start_<variant> is closed by its own
end_<variant> before the next signpost, no variant is profiled twice, every variant that ran has exactly one span and
nothing else has one, and each span holds profiled_calls x ops_per_call ops (the results JSON; one matmul per call)
whose op codes repeat identically from call to call.
Per variant, the report gives:
- the device kernel time per call (the call's ops summed, median over the calls);
- the effective weight bandwidth (weight bytes / time) and its share of the 512 GB/s DRAM peak;
- the speedup over the default program;
- the time per decode step at the matmul's calls per step;
- PCC, and whether the output is bit-identical to the default program's;
- for a DECODE_CONFIGS matmul, the model's call: the selected config against the default program at the same placement.
Variants the device rejected are listed with their error.

  python models/demos/qwen38_flash_next/perf/analyze_matmul_sweep.py \
      generated/qwen38_matmul_sweep/<matmul>.json generated/profiler/reports/<run> [--out report.md]
"""

import argparse
import json
from pathlib import Path

import pandas as pd

from models.demos.qwen38_flash_next.perf.analyze_profile_moe import KERNEL, ops_csv
from models.demos.qwen38_flash_next.tt.matmul_configs import DEFAULT_PRODUCTION_VARIANT, SELECTED_VARIANT

DRAM_PEAK_GB_S = 512
START, END = "start_", "end_"
# Results JSONs written before the sweep recorded ops_per_call ran one matmul per call too.
DEFAULT_OPS_PER_CALL = 1


class SweepReportError(ValueError):
    """The Tracy report does not hold the sweep's profiled calls as the results JSON describes them."""


def variant_ops(df):
    """{variant: [(op code, kernel ns)] of the ops between start_<variant> and end_<variant>, in host order} (one
    chip). Raises SweepReportError on unmatched or nested signposts, an op code without a span, or a variant profiled
    twice."""
    spans, current, problems = {}, None, []
    kernels = pd.to_numeric(df[KERNEL], errors="coerce").fillna(0.0)
    for code, op_type, kernel in zip(df["OP CODE"], df["OP TYPE"], kernels):
        if op_type != "signpost":
            if current is not None:
                spans[current].append((str(code), float(kernel)))
            continue
        name = str(code).strip().strip("`").strip()
        if name.startswith(START):
            variant = name[len(START) :]
            if current is not None:
                problems.append(f"{name} inside the open span of {current}")
            if variant in spans:
                problems.append(f"{variant} profiled twice")
            current, spans[variant] = variant, []
        elif name.startswith(END):
            variant = name[len(END) :]
            if variant != current:
                problems.append(f"{name} closes {'no span' if current is None else f'the span of {current}'}")
            current = None
    if current is not None:
        problems.append(f"the span of {current} is never closed")
    if problems:
        raise SweepReportError("signposts: " + "; ".join(problems))
    return spans


def check_spans(spans, ran, calls, ops_per_call):
    """Each variant that ran (names, in order) has a span of calls x ops_per_call ops whose op codes are the same in
    every call, and no other variant has a span. Raises SweepReportError listing every problem."""
    problems = [f"{v}: ran but has no span" for v in ran if v not in spans]
    problems += [f"{v}: has a span but is not a variant that ran" for v in spans if v not in ran]
    expected = calls * ops_per_call
    for v in ran:
        ops = spans.get(v)
        if ops is None:
            continue
        if len(ops) != expected:
            problems.append(f"{v}: {len(ops)} ops, expected {calls} calls x {ops_per_call} = {expected}")
            continue
        codes = [tuple(code for code, _ in ops[i * ops_per_call : (i + 1) * ops_per_call]) for i in range(calls)]
        if len(set(codes)) != 1:
            problems.append(f"{v}: the calls ran different ops {sorted(set(codes))}")
    if problems:
        raise SweepReportError("; ".join(problems))


def per_call_us(ops, calls):
    """ops: kernel ns of a span already checked by check_spans. Median over the calls of each call's summed kernel
    time, in us."""
    n = len(ops) // calls
    totals = sorted(sum(ops[i * n : (i + 1) * n]) for i in range(calls))
    return totals[calls // 2] / 1e3


def report(result, csv):
    df = pd.read_csv(csv)
    if df["DEVICE ID"].nunique() != 1:
        raise SystemExit(f"{csv}: expected one chip, found {df['DEVICE ID'].nunique()}")
    spans = variant_ops(df)
    calls = result["profiled_calls"]
    ran = [r["variant"] for r in result["variants"] if r["status"] == "ok"]
    check_spans(spans, ran, calls, result.get("ops_per_call", DEFAULT_OPS_PER_CALL))
    rows, errors = [], []
    for r in result["variants"]:
        if r["status"] != "ok":
            errors.append(r)
            continue
        us = per_call_us([kernel for _, kernel in spans[r["variant"]]], calls)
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
    by_name = {r["variant"]: r for r in rows}
    selected = by_name.get(SELECTED_VARIANT)
    if selected is not None:
        # The default program at the model call's placement (DEFAULT_PRODUCTION_VARIANT), else the DRAM default.
        baseline = by_name.get(DEFAULT_PRODUCTION_VARIANT, by_name["default"])
        lines += [
            "",
            f"The model's call ({selected['output_dtype']} output, input {'L1' if selected['in_l1'] else 'DRAM'}, "
            f"output {'L1' if selected['out_l1'] else 'DRAM'}): {SELECTED_VARIANT} {selected['us']:.1f} us vs "
            f"{baseline['variant']} {baseline['us']:.1f} us ({baseline['us'] / selected['us']:.2f}x), "
            f"identical to default: {'yes' if selected['bit_identical_to_default'] else 'no'}",
        ]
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
