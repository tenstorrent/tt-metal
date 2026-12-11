#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Usage: python tools/llk2_regen/ttsim_perf_cycles.py [--op matmul|add|exp] [--repeats N] [--profiler-dir DIR] [--json OUT]
       python tools/llk2_regen/ttsim_perf_cycles.py --parse <profile_log_device.csv> --label estimated|board [--json OUT]

Cycle estimate for one compute kernel run from the tt-metal device profiler. Under ttsim-perf (bh_perf) the device
wall clock is the timing model's clock, so every number is ESTIMATED, not silicon. On the board the same script
gives measured cycles. Runs the op --repeats times in one process (program cache on: run 1 includes the JIT), reads
the device profiler after each run, and reports per run the TRISC-KERNEL span per core (max over the three TRISCs,
start of the first to end of the last) and per-TRISC spans, then median and range over the warm runs.
Needs TT_METAL_DEVICE_PROFILER=1 (set here if absent) and slow dispatch on ttsim.
Run under: tools/llk2_regen/ttsim_env.sh bh_perf -- python tools/llk2_regen/ttsim_perf_cycles.py --op matmul
"""
import argparse
import csv
import json
import os
import statistics
import sys
from collections import defaultdict


def parse_device_log(path):
    """{run_host_id: {(chip, x, y): {risc: [start, end]}}} for the *-KERNEL zones."""
    runs = defaultdict(lambda: defaultdict(dict))
    with open(path) as f:
        f.readline()  # "ARCH: ..., CHIP_FREQ[MHz]: ..." header line
        rd = csv.reader(f)
        hdr = [h.strip() for h in next(rd)]
        col = {h: i for i, h in enumerate(hdr)}
        for row in rd:
            row = [c.strip() for c in row]
            zone = row[col["zone name"]]
            if not zone.endswith("-KERNEL"):
                continue
            key = (int(row[col["PCIe slot"]]), int(row[col["core_x"]]), int(row[col["core_y"]]))
            risc = row[col["RISC processor type"]]
            t = int(row[col["time[cycles since reset]"]])
            run = int(row[col["run host ID"]])
            span = runs[run][key].setdefault(risc, [None, None])
            if row[col["type"]] == "ZONE_START":
                span[0] = t if span[0] is None else min(span[0], t)
            elif row[col["type"]] == "ZONE_END":
                span[1] = t if span[1] is None else max(span[1], t)
    return runs


def summarize(runs):
    out = []
    for run, cores in sorted(runs.items()):
        trisc_core_spans = []
        per_risc = defaultdict(list)
        for key, riscs in cores.items():
            tr = {r: s for r, s in riscs.items() if r.startswith("TRISC") and None not in s}
            for r, s in riscs.items():
                if None not in s:
                    per_risc[r].append(s[1] - s[0])
            if tr:
                trisc_core_spans.append(max(s[1] for s in tr.values()) - min(s[0] for s in tr.values()))
        if not trisc_core_spans:
            continue
        out.append(
            {
                "run_host_id": run,
                "cores": len(trisc_core_spans),
                "trisc_kernel_cycles_max_core": max(trisc_core_spans),
                "trisc_kernel_cycles_median_core": statistics.median(trisc_core_spans),
                "per_risc_max_cycles": {r: max(v) for r, v in sorted(per_risc.items())},
            }
        )
    return out


def run_op(op, repeats):
    import torch
    import ttnn

    dev = ttnn.open_device(device_id=0)
    try:
        torch.manual_seed(0)
        a = ttnn.from_torch(torch.randn(256, 256, dtype=torch.bfloat16), layout=ttnn.TILE_LAYOUT, device=dev)
        b = ttnn.from_torch(torch.randn(256, 256, dtype=torch.bfloat16), layout=ttnn.TILE_LAYOUT, device=dev)
        fn = {
            "matmul": lambda: ttnn.matmul(a, b),
            "add": lambda: ttnn.add(a, b),
            "exp": lambda: ttnn.exp(a),
        }[op]
        for _ in range(repeats):
            fn()
            ttnn.synchronize_device(dev)
            ttnn.ReadDeviceProfiler(dev)
    finally:
        ttnn.close_device(dev)


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--op", default="matmul", choices=["matmul", "add", "exp"])
    ap.add_argument("--repeats", type=int, default=6)
    ap.add_argument("--profiler-dir", default=None, help="TT_METAL_PROFILER_DIR (default: ./ttsim_profiler)")
    ap.add_argument("--parse", default=None, help="only parse an existing profile_log_device.csv")
    ap.add_argument("--label", default=None, help="label of the numbers (default: from TT_METAL_SIMULATOR)")
    ap.add_argument("--json", default=None)
    args = ap.parse_args()
    if args.parse and not args.label:
        ap.error("--parse needs --label (estimated for a ttsim-perf log, board for a board log)")

    if args.parse:
        log = args.parse
    else:
        pdir = os.path.abspath(args.profiler_dir or os.environ.get("TT_METAL_PROFILER_DIR", "ttsim_profiler"))
        os.environ["TT_METAL_PROFILER_DIR"] = pdir
        os.environ.setdefault("TT_METAL_DEVICE_PROFILER", "1")
        run_op(args.op, args.repeats)
        log = os.path.join(pdir, ".logs", "profile_log_device.csv")

    rows = summarize(parse_device_log(log))
    sim = os.environ.get("TT_METAL_SIMULATOR", "")
    label = args.label or (
        "estimated (ttsim-perf)" if "_perf" in sim else ("ttsim functional: not a timing model" if sim else "board")
    )
    op = "parsed" if args.parse else args.op
    for r in rows:
        print(
            f"CYCLES run={r['run_host_id']} cores={r['cores']} trisc_kernel_max={r['trisc_kernel_cycles_max_core']} "
            f"median_core={r['trisc_kernel_cycles_median_core']} per_risc={r['per_risc_max_cycles']} [{label}]"
        )
    warm = [r["trisc_kernel_cycles_max_core"] for r in rows[1:]] or [r["trisc_kernel_cycles_max_core"] for r in rows]
    summary = {"label": label, "op": op, "log": log, "runs": rows}
    if warm:
        med = statistics.median(warm)
        summary.update(
            warm_median=med,
            warm_min=min(warm),
            warm_max=max(warm),
            warm_range_pct=100.0 * (max(warm) - min(warm)) / med if med else None,
        )
        print(
            f"CYCLES op={op} warm runs={len(warm)} median={med} range={min(warm)}..{max(warm)} "
            f"({summary['warm_range_pct']:.3f}%) [{label}]"
        )
    if args.json:
        with open(args.json, "w") as f:
            json.dump(summary, f, indent=2)
    return 0 if rows else 1


if __name__ == "__main__":
    sys.exit(main())
