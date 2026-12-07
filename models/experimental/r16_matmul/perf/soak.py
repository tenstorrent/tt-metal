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

--stock runs ttnn.matmul the same way, with the program config that perf/compare_stock.py
reports as its best for the case:

    python models/experimental/r16_matmul/perf/soak.py --case 1024x1024x1024:HiFi2 --stock 4:2x4:1

--minimal does so for ttnn.experimental.minimal_matmul, on interleaved tensors (--mem l1 or dram):

    python models/experimental/r16_matmul/perf/soak.py --case 1024x1024x1024:HiFi2 --mem l1 \
        --minimal 4:1:4:2x4:0

Run it without the device profiler: profiler buffers fill up within about a thousand runs.
"""

import argparse
import glob
import time

import torch

import ttnn
from models.experimental.r16_matmul.r16_matmul import input_memory_configs, output_memory_config, r16_matmul

MIN_PCC = 0.999
TILE = 32


def stock_matmul(device, a, b, fidelity, mem, config):
    """(A on the device, B on the device, op) for ttnn.matmul with its 2D multicast program.

    Placed as perf/compare_stock.py places it. sharded: in0 block-sharded over the grid, in1
    interleaved in L1, output block-sharded; in0_block_w is then the shard's width.
    config: in0_block_w:HxW:packer_l1_acc, with HxW the output subblock in tiles.
    """
    block_w, subblock, l1_acc = config.split(":")
    subblock_h, subblock_w = (int(x) for x in subblock.split("x"))
    (m, k), n = a.shape[-2:], b.shape[-1]
    grid = device.compute_with_storage_grid_size()
    per_core_m, per_core_n = -(-m // TILE // grid.y), -(-n // TILE // grid.x)
    shard_kt = k // TILE // grid.x
    a_config = b_config = out_config = ttnn.DRAM_MEMORY_CONFIG
    if mem == "sharded":
        everywhere = ttnn.CoreRangeSet([ttnn.CoreRange(ttnn.CoreCoord(0, 0), ttnn.CoreCoord(grid.x - 1, grid.y - 1))])
        shard = ttnn.ShardSpec(everywhere, [per_core_m * TILE, shard_kt * TILE], ttnn.ShardOrientation.ROW_MAJOR)
        a_config = ttnn.MemoryConfig(ttnn.TensorMemoryLayout.BLOCK_SHARDED, ttnn.BufferType.L1, shard)
        b_config = ttnn.L1_MEMORY_CONFIG
        out_config = ttnn.MemoryConfig(ttnn.TensorMemoryLayout.BLOCK_SHARDED, ttnn.BufferType.L1)
    program_config = ttnn.MatmulMultiCoreReuseMultiCastProgramConfig(
        compute_with_storage_grid_size=(grid.x, grid.y),
        in0_block_w=shard_kt if mem == "sharded" else int(block_w),
        out_subblock_h=subblock_h,
        out_subblock_w=subblock_w,
        out_block_h=per_core_m,
        out_block_w=per_core_n,
        per_core_M=per_core_m,
        per_core_N=per_core_n,
        transpose_mcast=False,
        fused_activation=None,
        fuse_batch=True,
    )
    compute_config = ttnn.WormholeComputeKernelConfig(
        math_fidelity=fidelity, math_approx_mode=False, fp32_dest_acc_en=False, packer_l1_acc=l1_acc == "1"
    )
    bf16, tile = ttnn.bfloat16, ttnn.TILE_LAYOUT
    ta = ttnn.from_torch(a, dtype=bf16, layout=tile, device=device, memory_config=a_config)
    tb = ttnn.from_torch(b, dtype=bf16, layout=tile, device=device, memory_config=b_config)
    op = lambda: ttnn.matmul(
        ta,
        tb,
        program_config=program_config,
        compute_kernel_config=compute_config,
        memory_config=out_config,
        dtype=bf16,
    )
    return ta, tb, op


def minimal_matmul(device, a, b, fidelity, mem, config):
    """(A on the device, B on the device, op) for ttnn.experimental.minimal_matmul.

    config: M:K:N:HxW:dst_full_sync_en, the block sizes and the output subblock in tiles.
    """
    m_block, k_block, n_block, subblock, full_sync = config.split(":")
    subblock_h, subblock_w = (int(x) for x in subblock.split("x"))
    grid = device.compute_with_storage_grid_size()
    mem_config = ttnn.DRAM_MEMORY_CONFIG if mem == "dram" else ttnn.L1_MEMORY_CONFIG
    program_config = ttnn.MinimalMatmulConfig(
        M_block_size=int(m_block),
        K_block_size=int(k_block),
        N_block_size=int(n_block),
        subblock_h=subblock_h,
        subblock_w=subblock_w,
        compute_with_storage_grid_size=ttnn.CoreCoord(grid.x, grid.y),
    )
    compute_config = ttnn.WormholeComputeKernelConfig(
        math_fidelity=fidelity,
        math_approx_mode=False,
        fp32_dest_acc_en=False,
        packer_l1_acc=True,
        dst_full_sync_en=full_sync == "1",
    )
    bf16, tile = ttnn.bfloat16, ttnn.TILE_LAYOUT
    ta = ttnn.from_torch(a, dtype=bf16, layout=tile, device=device, memory_config=mem_config)
    tb = ttnn.from_torch(b, dtype=bf16, layout=tile, device=device, memory_config=mem_config)
    op = lambda: ttnn.experimental.minimal_matmul(
        ta, tb, config=program_config, compute_kernel_config=compute_config, memory_config=mem_config, dtype=bf16
    )
    return ta, tb, op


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
    parser.add_argument("--mem", choices=("sharded", "l1", "dram"), default="sharded", help="l1: interleaved")
    parser.add_argument("--stock", default="", help="run ttnn.matmul instead: in0_block_w:HxW:packer_l1_acc")
    parser.add_argument("--minimal", default="", help="run minimal_matmul instead: M:K:N:HxW:dst_full_sync_en")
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
    op_name = f"ttnn.matmul {args.stock}" if args.stock else f"minimal_matmul {args.minimal}" if args.minimal else "r16"
    if args.mem == ("sharded" if args.minimal else "l1" if args.stock else ""):
        raise SystemExit(f"--mem {args.mem} is not a placement of this op")

    device = ttnn.open_device(device_id=0, trace_region_size=64 << 20 if args.trace else 0)
    bf16, tile = ttnn.bfloat16, ttnn.TILE_LAYOUT

    def operands():
        a = torch.randn(1, 1, m, k).to(torch.bfloat16)
        b = torch.randn(1, 1, k, n).to(torch.bfloat16)
        return a, b, a.float() @ b.float()

    def pcc(got, want):
        return torch.corrcoef(torch.stack([got.float().flatten(), want.flatten()]))[0, 1].item()

    a, b, want = operands()
    if args.stock:
        ta, tb, run = stock_matmul(device, a, b, fidelity, args.mem, args.stock)
    elif args.minimal:
        ta, tb, run = minimal_matmul(device, a, b, fidelity, args.mem, args.minimal)
    else:
        unsharded = ttnn.DRAM_MEMORY_CONFIG if args.mem == "dram" else ttnn.L1_MEMORY_CONFIG
        sharded = args.mem == "sharded"
        a_config, b_config = input_memory_configs(device, m, n, k) if sharded else (unsharded, unsharded)
        out_config = output_memory_config(device, m, n, k) if sharded else unsharded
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
    print(
        f"SOAK start {op_name} {args.case} {args.mem} trace={args.trace}: {start[0]:.1f} C, {start[1]:.0f} W",
        flush=True,
    )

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
        f"SOAK {'PASS' if ok else 'FAIL'} {op_name} {args.case} {args.mem} trace={args.trace}: {time.time() - begin:.0f} s, "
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
