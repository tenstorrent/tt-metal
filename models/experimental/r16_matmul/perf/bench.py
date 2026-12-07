# SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
#
# SPDX-License-Identifier: Apache-2.0

"""Device-side benchmark for R16 matmul against the roofline and the stock ttnn.matmul.

Run with the device profiler on:

    TT_METAL_DEVICE_PROFILER=1 python models/experimental/r16_matmul/perf/bench.py \
        --case 1024x1024x1024:HiFi4 --mem l1

Times come from device zone timestamps (cycles), not host wall clock.

Add TT_METAL_PROFILE_PERF_COUNTERS=1 to also read the hardware FPU counter of every core. It counts
cycles in which the FPU executed an instruction, which checks the MVMUL count used for utilisation.
Use --breakdown to see when each RISC of each core starts and ends.
"""

import argparse
import csv
import os
import re
import statistics
from collections import defaultdict

import torch

import ttnn
from models.experimental.r16_matmul.r16_matmul import (
    input_memory_configs,
    make_plan,
    output_memory_config,
    r16_matmul,
)
from models.experimental.r16_matmul.roofline import PHASES, fpu_peak_tflops

PROFILER_CSV = os.path.join(os.environ.get("TT_METAL_HOME", "."), "generated/profiler/.logs/profile_log_device.csv")
MVMUL_PER_COMBO_PHASE = 32
KERNEL_ZONES = ("BRISC-KERNEL", "NCRISC-KERNEL", "TRISC-KERNEL")


def read_zones():
    """Parse the profiler CSV.

    Returns (freq_mhz, {run_id: [(core, risc, zone, start, end)]}, {run_id: [FPU counter per core]}).
    """
    with open(PROFILER_CSV) as f:
        freq_mhz = float(f.readline().split("CHIP_FREQ[MHz]:")[1].split(",")[0])
        reader = csv.reader(f)
        header = [h.strip() for h in next(reader)]
        col = {name: header.index(name) for name in header}
        open_zones = {}
        runs = defaultdict(list)
        fpu_counts = defaultdict(list)
        for row in reader:
            row = [x.strip() for x in row]
            run_id = row[col["run host ID"]]
            if row[col["type"]] == "TS_DATA":
                # Counter records carry JSON-like metadata with ';' separators; it is the last column.
                meta = ",".join(row[col["meta data"] :])
                if '"FPU_COUNTER"' in meta:
                    fpu_counts[run_id].append(int(re.search(r'"value":(\d+)', meta).group(1)))
                continue
            core = (int(row[col["core_x"]]), int(row[col["core_y"]]))
            risc = row[col["RISC processor type"]]
            zone = row[col["zone name"]]
            t = int(row[col["time[cycles since reset]"]])
            # A zone can repeat within a run (one R16 zone per row pair), so pair starts and ends in order.
            key = (run_id, core, risc, zone)
            if row[col["type"]] == "ZONE_START":
                open_zones[key] = t
            elif key in open_zones:
                runs[run_id].append((core, risc, zone, open_zones.pop(key), t))
    return freq_mhz, runs, fpu_counts


def summarize(run, flops, freq_mhz):
    """End-to-end span over all kernels, and per-core compute cycles when the R16 zones are present.

    Compute cycles run from the first unpack instruction to the last MVMUL of the core, so they
    include any wait for operand data that has not arrived yet and for packing between Dst blocks.
    """
    kernel = [z for z in run if z[2] in KERNEL_ZONES]
    span = max(z[4] for z in kernel) - min(z[3] for z in kernel)
    unpack_starts = defaultdict(list)
    math_ends = defaultdict(list)
    for core, _, zone, start, end in run:
        if zone == "R16-UNPACK":
            unpack_starts[core].append(start)
        elif zone == "R16-MATH":
            math_ends[core].append(end)
    compute = [max(math_ends[c]) - min(unpack_starts[c]) for c in math_ends]
    return {
        "span_cycles": span,
        "tflops": flops / (span / freq_mhz * 1e-6) / 1e12,
        "compute_cycles": compute,
        "cores": len({z[0] for z in kernel}),
    }


def run_case(device, m, n, k, fidelity_name, mem, runs, max_cores, with_stock, preload, fp32, bfp8, relay):
    """Run one case. Returns the record that report() needs once the profiler log exists."""
    fidelity = getattr(ttnn.MathFidelity, fidelity_name)
    mem_config = ttnn.L1_MEMORY_CONFIG if mem == "l1" else ttnn.DRAM_MEMORY_CONFIG
    a_config = b_config = mem_config
    out_config = mem_config
    if mem in ("sharded", "sharded-in"):
        a_config, b_config = input_memory_configs(device, m, n, k, max_cores, fp32, relay)
        mem_config = ttnn.DRAM_MEMORY_CONFIG
        out_config = output_memory_config(device, m, n, k, max_cores, fp32) if mem == "sharded" else mem_config
    grid = device.compute_with_storage_grid_size()
    plan = make_plan(
        m,
        n,
        k,
        max_cores or grid.x * grid.y,
        grid.x,
        fp32,
        sharded=mem in ("sharded", "sharded-in"),
        math_fidelity=fidelity,
    )

    a = torch.randn(1, 1, m, k).to(torch.bfloat16)
    b = torch.randn(1, 1, k, n).to(torch.bfloat16)
    a_dtype = ttnn.bfloat8_b if "a" in bfp8 else ttnn.bfloat16
    b_dtype = ttnn.bfloat8_b if "b" in bfp8 else ttnn.bfloat16
    ta = ttnn.from_torch(a, dtype=a_dtype, layout=ttnn.TILE_LAYOUT, device=device, memory_config=a_config)
    tb = ttnn.from_torch(b, dtype=b_dtype, layout=ttnn.TILE_LAYOUT, device=device, memory_config=b_config)

    ops = {
        "r16": lambda: r16_matmul(
            ta,
            tb,
            math_fidelity=fidelity,
            fp32_dest_acc_en=fp32,
            memory_config=out_config,
            max_cores=max_cores,
            preload=preload,
        )
    }
    if with_stock:
        # Stock runs its default program on DRAM tensors, whatever placement R16 is given.
        dram = ttnn.DRAM_MEMORY_CONFIG
        da = ttnn.from_torch(a, dtype=a_dtype, layout=ttnn.TILE_LAYOUT, device=device, memory_config=dram)
        db = ttnn.from_torch(b, dtype=b_dtype, layout=ttnn.TILE_LAYOUT, device=device, memory_config=dram)
        stock_cfg = ttnn.WormholeComputeKernelConfig(math_fidelity=fidelity, fp32_dest_acc_en=fp32, packer_l1_acc=False)
        ops["stock"] = lambda: ttnn.matmul(
            da, db, compute_kernel_config=stock_cfg, memory_config=dram, dtype=ttnn.bfloat16
        )

    for op in ops.values():
        # The first run compiles and fills the program cache; report() drops it.
        for _ in range(runs + 1):
            out = op()
            ttnn.synchronize_device(device)
            out.deallocate()
    ta.deallocate()
    tb.deallocate()
    return {"dims": (m, n, k), "fidelity": fidelity_name, "mem": mem, "plan": plan, "ops": list(ops), "runs": runs}


def print_breakdown(run):
    """Per RISC and zone: duration and end time over cores, relative to the first kernel start."""
    t0 = min(z[3] for z in run)
    by_zone = defaultdict(list)
    for core, risc, zone, start, end in run:
        by_zone[(risc, zone)].append((end - start, end - t0, core))
    for (risc, zone), rows in sorted(by_zone.items()):
        durations = [r[0] for r in rows]
        ends = [r[1] for r in rows]
        print(
            f"    {risc:8s} {zone:14s} n={len(rows):3d} "
            f"cycles min/med/max {min(durations):7d} {int(statistics.median(durations)):7d} {max(durations):7d} | "
            f"end min/med/max {min(ends):7d} {int(statistics.median(ends)):7d} {max(ends):7d} | "
            f"last core {max(rows, key=lambda r: r[1])[2]}"
        )


def report(cases, breakdown=False):
    """The profiler log is written when the device closes; runs appear in launch order."""
    freq_mhz, zones, fpu_counts = read_zones()
    run_ids = iter(sorted(zones, key=int))
    for case in cases:
        m, n, k = case["dims"]
        plan, fidelity_name = case["plan"], case["fidelity"]
        flops = 2.0 * m * n * k
        results = {}
        for name in case["ops"]:
            ids = [next(run_ids) for _ in range(case["runs"] + 1)]
            if name == "r16" and not all(any(z[2] == "R16-MATH" for z in zones[i]) for i in ids):
                raise RuntimeError("profiler runs do not line up with launched programs")
            results[name] = [summarize(zones[i], flops, freq_mhz) for i in ids[1:]]
            if name == "r16":
                r16_ids = ids[1:]

        peak_core = fpu_peak_tflops(fidelity_name)
        r16 = results["r16"]
        tflops = statistics.median(x["tflops"] for x in r16)
        mvmul_per_core = plan.r_dim * 2 * plan.kt * plan.p_dim * MVMUL_PER_COMBO_PHASE * PHASES[fidelity_name]
        compute = [c for x in r16 for c in x["compute_cycles"]]
        line = (
            f"{m}x{n}x{k} {fidelity_name} mem={case['mem']} cores={plan.num_cores} "
            f"region={plan.region_rows}x{plan.region_cols} block={2 * plan.g_dim}x{2 * plan.c_dim} | "
            f"r16 {tflops:7.2f} TFLOP/s = {100 * tflops / (peak_core * plan.num_cores):5.1f}% of FPU roof "
            f"({statistics.median(x['span_cycles'] for x in r16):.0f} cycles) | "
            f"FPU util while computing: median {100 * mvmul_per_core / statistics.median(compute):5.1f}% "
            f"min {100 * mvmul_per_core / max(compute):5.1f}%"
        )
        hw_fpu = [c for i in r16_ids for c in fpu_counts.get(i, [])]
        if hw_fpu:
            line += f" | hw FPU counter / expected MVMUL: {min(hw_fpu) / mvmul_per_core:.4f}..{max(hw_fpu) / mvmul_per_core:.4f}"
        if "stock" in results:
            stock = results["stock"]
            stock_tflops = statistics.median(x["tflops"] for x in stock)
            line += (
                f" | stock (DRAM) {stock_tflops:7.2f} TFLOP/s on {stock[0]['cores']} cores "
                f"({statistics.median(x['span_cycles'] for x in stock):.0f} cycles) | speedup {tflops / stock_tflops:5.2f}x"
            )
        print("BENCH " + line, flush=True)
        if breakdown:
            print_breakdown(zones[r16_ids[-1]])


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--case", action="append", required=True, help="MxNxK:Fidelity, e.g. 1024x1024x1024:HiFi4")
    parser.add_argument(
        "--mem",
        choices=("dram", "l1", "sharded", "sharded-in"),
        default="sharded",
        help="tensor placement: DRAM; L1 interleaved; L1 sharded so that nothing is read or written "
        "(inputs on the multicast senders, output in place); or sharded inputs with a DRAM output",
    )
    parser.add_argument("--runs", type=int, default=5)
    parser.add_argument("--max-cores", type=int, default=None)
    parser.add_argument("--no-stock", action="store_true")
    parser.add_argument("--preload", action="store_true", help="compute waits for all operand data first")
    parser.add_argument("--breakdown", action="store_true", help="print per-RISC zone timing of the last R16 run")
    parser.add_argument("--fp32", action="store_true", help="accumulate in float32 Dst (both ops)")
    parser.add_argument("--bfp8", choices=("", "a", "b", "ab"), default="", help="operands given as bfloat8_b")
    parser.add_argument("--relay", action="store_true", help="relay placement of the inputs (narrow regions)")
    args = parser.parse_args()
    if os.environ.get("TT_METAL_DEVICE_PROFILER") != "1":
        raise SystemExit("set TT_METAL_DEVICE_PROFILER=1")

    device = ttnn.open_device(device_id=0)
    cases = []
    try:
        for case in args.case:
            dims, fidelity_name = case.split(":")
            m, n, k = (int(x) for x in dims.split("x"))
            cases.append(
                run_case(
                    device,
                    m,
                    n,
                    k,
                    fidelity_name,
                    args.mem,
                    args.runs,
                    args.max_cores,
                    not args.no_stock,
                    args.preload,
                    args.fp32,
                    args.bfp8,
                    args.relay,
                )
            )
    finally:
        ttnn.close_device(device)
    report(cases, args.breakdown)


if __name__ == "__main__":
    main()
