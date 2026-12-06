# SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
#
# SPDX-License-Identifier: Apache-2.0

"""Sustained load: R16 runs back to back for a set time, and its outputs are checked.

A trace of --trace runs is replayed, so the device and not the host sets the pace. A checked
output must equal, bit for bit, the first output of the same operands, and that first output is
checked against torch. New operands are written every --fresh checks.

It reports the sustained rate, which includes the gaps between runs and any lowering of the AI
clock: the board's firmware lowers it to hold the power limit. It stops early when the board
temperature comes within --margin of the driver's limit.

    python models/experimental/r16_matmul/perf/soak.py --seconds 600
    python models/experimental/r16_matmul/perf/soak.py --case 1024x1024x1024:HiFi2 --mem dram

Run it without the device profiler: profiler buffers fill up within about a thousand runs.
"""

import argparse
import glob
import time

import torch

import ttnn
from models.experimental.r16_matmul.r16_matmul import input_memory_configs, output_memory_config, r16_matmul

MIN_PCC = 0.999


def board():
    """The hwmon directory of the board, or None."""
    for path in glob.glob("/sys/class/hwmon/hwmon*"):
        if open(f"{path}/name").read().strip() == "wormhole":
            return path
    return None


def sensors(path):
    """Temperature [C], power [W], current [A] and AI clock [MHz] of the board."""
    if path is None:
        return (0.0, 0.0, 0.0, 0)
    read = lambda name: int(open(f"{path}/{name}").read())
    clock = glob.glob("/sys/class/tenstorrent/*/tt_aiclk")
    return (
        read("temp1_input") / 1e3,
        read("power1_input") / 1e6,
        read("curr1_input") / 1e3,
        int(open(clock[0]).read()) if clock else 0,
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--case", default="1024x1024x1024:HiFi4", help="MxNxK:fidelity")
    parser.add_argument("--mem", choices=("sharded", "dram"), default="sharded")
    parser.add_argument("--seconds", type=float, default=300)
    parser.add_argument("--trace", type=int, default=100, help="runs per trace; 0 launches every run from the host")
    parser.add_argument("--check-every", type=int, default=50, help="with --trace 0: runs between checks")
    parser.add_argument("--fresh", type=int, default=20, help="checks between new operands")
    parser.add_argument("--margin", type=float, default=10, help="stop this many degrees below the temperature limit")
    parser.add_argument("--report", type=float, default=30, help="seconds between progress lines")
    args = parser.parse_args()
    shape, fidelity_name = args.case.split(":")
    m, n, k = map(int, shape.split("x"))
    fidelity = getattr(ttnn.MathFidelity, fidelity_name)
    per_check = args.trace or args.check_every

    device = ttnn.open_device(device_id=0, trace_region_size=64 << 20 if args.trace else 0)
    dram = ttnn.DRAM_MEMORY_CONFIG
    a_config, b_config = input_memory_configs(device, m, n, k) if args.mem == "sharded" else (dram, dram)
    out_config = output_memory_config(device, m, n, k) if args.mem == "sharded" else dram
    bf16, tile = ttnn.bfloat16, ttnn.TILE_LAYOUT

    def operands():
        a = torch.randn(1, 1, m, k).to(torch.bfloat16)
        b = torch.randn(1, 1, k, n).to(torch.bfloat16)
        return a, b, a.float() @ b.float()

    def pcc(got, want):
        return torch.corrcoef(torch.stack([got.float().flatten(), want.flatten()]))[0, 1].item()

    a, b, want = operands()
    ta = ttnn.from_torch(a, dtype=bf16, layout=tile, device=device, memory_config=a_config)
    tb = ttnn.from_torch(b, dtype=bf16, layout=tile, device=device, memory_config=b_config)
    run = lambda: r16_matmul(ta, tb, math_fidelity=fidelity, memory_config=out_config)

    # The run before the capture compiles the program; a trace cannot.
    first = ttnn.to_torch(run())
    worst_pcc = pcc(first, want)
    if args.trace:
        trace = ttnn.begin_trace_capture(device, cq_id=0)
        for _ in range(args.trace - 1):
            ttnn.deallocate(run())
        out = run()
        ttnn.end_trace_capture(device, trace, cq_id=0)

    hwmon = board()
    limit = int(open(f"{hwmon}/temp1_max").read()) / 1e3 if hwmon else 0.0
    start = sensors(hwmon)
    print(f"SOAK start {args.case} {args.mem} trace={args.trace}: {start[0]:.1f} C, {start[1]:.0f} W", flush=True)

    runs = checks = mismatches = operand_sets = 0
    busy = interval_busy = 0.0
    interval_runs = 0
    peak, clocks = list(start), []
    stopped_hot = False
    begin = last_report = time.time()
    while time.time() - begin < args.seconds:
        t0 = time.time()
        if args.trace:
            ttnn.execute_trace(device, trace, cq_id=0, blocking=True)
        else:
            for _ in range(args.check_every - 1):
                ttnn.deallocate(run())
            out = run()
            ttnn.synchronize_device(device)
        spent = time.time() - t0
        busy, interval_busy = busy + spent, interval_busy + spent
        runs, interval_runs = runs + per_check, interval_runs + per_check

        # Sampled before the read-back: the firmware raises the clock again once the load is gone.
        now = sensors(hwmon)
        clocks.append(now[3])
        peak = [max(p, v) for p, v in zip(peak, now)]

        got = ttnn.to_torch(out)
        if not args.trace:
            ttnn.deallocate(out)
        checks += 1
        if first is None:
            first = got
            worst_pcc = min(worst_pcc, pcc(got, want))
        elif not torch.equal(got, first):
            mismatches += 1
            print(f"SOAK MISMATCH at run {runs}: {(got != first).sum().item()} values differ", flush=True)
        if checks % args.fresh == 0:
            a, b, want = operands()
            for host, on_device in ((a, ta), (b, tb)):
                ttnn.copy_host_to_device_tensor(ttnn.from_torch(host, dtype=bf16, layout=tile), on_device)
            first = None
            operand_sets += 1

        if limit and now[0] > limit - args.margin:
            stopped_hot = True
            print(f"SOAK STOPPED: {now[0]:.1f} C is within {args.margin:.0f} C of the limit {limit:.0f} C", flush=True)
            break
        if time.time() - last_report > args.report:
            last_report = time.time()
            print(
                f"SOAK {last_report - begin:6.0f} s: runs {runs}, mismatches {mismatches}, {now[0]:.1f} C, "
                f"{now[1]:.0f} W, AI clock {now[3]} MHz, {interval_runs / interval_busy:.0f} runs/s",
                flush=True,
            )
            interval_runs, interval_busy = 0, 0.0

    rate = runs / busy
    ok = not mismatches and not stopped_hot and worst_pcc >= MIN_PCC
    print(
        f"SOAK {'PASS' if ok else 'FAIL'} {args.case} {args.mem} trace={args.trace}: {time.time() - begin:.0f} s, "
        f"runs {runs}, checks {checks}, mismatches {mismatches}, operand sets {operand_sets + 1}, "
        f"worst PCC {worst_pcc:.6f}"
    )
    print(f"SOAK rate: {rate:.0f} runs/s, {rate * 2 * m * n * k / 1e12:.1f} TFLOP/s sustained")
    print(
        f"SOAK board: {start[0]:.1f} C to at most {peak[0]:.1f} C (limit {limit:.0f} C), at most {peak[1]:.0f} W, "
        f"{peak[2]:.0f} A, AI clock {min(clocks)} to {max(clocks)} MHz, mean {sum(clocks) / len(clocks):.0f}"
    )
    ttnn.close_device(device)
    raise SystemExit(0 if ok else 1)


if __name__ == "__main__":
    main()
