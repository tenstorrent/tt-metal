# SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
#
# SPDX-License-Identifier: Apache-2.0

"""R16 matmul against ttnn.matmul, each in its best configuration, in one harness.

    python models/experimental/r16_matmul/perf/compare_stock.py --case 1024x1024x1024:HiFi2

Both sides are timed with the profiler's DEVICE KERNEL DURATION (first kernel start to last kernel
end over all cores), on warm programs, with the same dtypes, fidelity and Dst format (bfloat16, or
float32 with --fp32). --bfp8 gives operands as bfloat8_b; the result is bfloat16 either way.
ttnn.matmul is swept over its 2D multicast program config, for DRAM tensors and for L1 tensors
(in0 block-sharded, in1 interleaved, output block-sharded). Every candidate is checked against torch.

--minimal adds ttnn.experimental.minimal_matmul, searched over its block sizes, output subblock
and Dst sync, for DRAM tensors and for interleaved L1 tensors. --skip-stock leaves ttnn.matmul out.
"""

import os

# The profiler reads these when the device opens.
for _var in ("TT_METAL_DEVICE_PROFILER", "TT_METAL_PROFILER_MID_RUN_DUMP", "TT_METAL_PROFILER_CPP_POST_PROCESS"):
    os.environ.setdefault(_var, "1")
os.environ.setdefault("TT_METAL_PROFILER_DISABLE_DUMP_TO_FILES", "1")

import argparse
import itertools
import statistics

import torch

import ttnn
from models.experimental.r16_matmul.r16_matmul import input_memory_configs, output_memory_config, r16_matmul
from models.experimental.r16_matmul.roofline import fpu_peak_tflops

TILE = 32
KERNEL_DURATION = "DEVICE KERNEL DURATION [ns]"
MIN_PCC = 0.999
# Dst holds 8 bfloat16 or 4 float32 tiles per half; ttnn.matmul packs one subblock per half.
MAX_SUBBLOCK_TILES = {False: 8, True: 4}


def pcc(x, y):
    return torch.corrcoef(torch.stack([x.flatten().float(), y.flatten().float()]))[0, 1].item()


def measure(device, op, runs, ref):
    """Median, min and max kernel duration in ns over warm runs, plus cores used and PCC."""
    out = op()
    quality = pcc(ttnn.to_torch(out), ref)
    out.deallocate()
    ttnn.synchronize_device(device)
    ttnn.ReadDeviceProfiler(device)
    for _ in range(runs):
        op().deallocate()
    ttnn.synchronize_device(device)
    ttnn.ReadDeviceProfiler(device)
    programs = next(iter(ttnn.get_latest_programs_perf_data().values()))
    if len(programs) != runs:
        raise RuntimeError(f"expected {runs} profiled programs, got {len(programs)}")
    durations = [p.program_analyses_results[KERNEL_DURATION].duration for p in programs]
    return {
        "ns": statistics.median(durations),
        "min": min(durations),
        "max": max(durations),
        "cores": programs[0].core_count,
        "pcc": quality,
    }


def to_device(device, tensor, memory_config, dtype=ttnn.bfloat16):
    return ttnn.from_torch(tensor, dtype=dtype, layout=ttnn.TILE_LAYOUT, device=device, memory_config=memory_config)


def stock_candidates(device, a, b, fidelity, quick, fp32, dtypes):
    """Yield (label, op) for ttnn.matmul: the default program, then the tuned 2D multicast sweep."""
    m, k = a.shape[-2:]
    n = b.shape[-1]
    mt, nt, kt = m // TILE, n // TILE, k // TILE
    grid = device.compute_with_storage_grid_size()
    per_core_m, per_core_n = -(-mt // grid.y), -(-nt // grid.x)

    def compute_config(l1_acc):
        return ttnn.WormholeComputeKernelConfig(
            math_fidelity=fidelity, math_approx_mode=False, fp32_dest_acc_en=fp32, packer_l1_acc=l1_acc
        )

    dram = ttnn.DRAM_MEMORY_CONFIG
    a_dram, b_dram = to_device(device, a, dram, dtypes[0]), to_device(device, b, dram, dtypes[1])
    yield "default, DRAM", lambda: ttnn.matmul(
        a_dram, b_dram, compute_kernel_config=compute_config(False), dtype=ttnn.bfloat16
    )

    subblocks = [
        (h, w)
        for h, w in ((1, 1), (1, 2), (2, 1), (2, 2), (1, 4), (4, 1), (2, 4), (4, 2), (1, 8), (8, 1))
        if per_core_m % h == 0 and per_core_n % w == 0 and h * w <= MAX_SUBBLOCK_TILES[fp32]
    ]
    # Larger subblocks reuse Src more; the small ones only matter as a fallback.
    subblocks = sorted(subblocks, key=lambda s: -s[0] * s[1])[: 2 if quick else 4]
    shard_kt = kt // grid.x
    block_ws = sorted({w for w in (1, 2, 4, 8, 16, shard_kt) if w and kt % w == 0})
    if quick:
        block_ws = [w for w in block_ws if w in (2, shard_kt, 8)]

    def program_config(block_w, subblock):
        return ttnn.MatmulMultiCoreReuseMultiCastProgramConfig(
            compute_with_storage_grid_size=(grid.x, grid.y),
            in0_block_w=block_w,
            out_subblock_h=subblock[0],
            out_subblock_w=subblock[1],
            out_block_h=per_core_m,
            out_block_w=per_core_n,
            per_core_M=per_core_m,
            per_core_N=per_core_n,
            transpose_mcast=False,
            fused_activation=None,
            fuse_batch=True,
        )

    for block_w, subblock, l1_acc in itertools.product(block_ws, subblocks, (False, True)):
        label = f"2D mcast, DRAM, in0_block_w={block_w} subblock={subblock[0]}x{subblock[1]} l1_acc={int(l1_acc)}"
        yield label, lambda block_w=block_w, subblock=subblock, l1_acc=l1_acc: ttnn.matmul(
            a_dram,
            b_dram,
            program_config=program_config(block_w, subblock),
            compute_kernel_config=compute_config(l1_acc),
            memory_config=dram,
            dtype=ttnn.bfloat16,
        )

    # L1: in0 block-sharded over the grid, in1 interleaved, output block-sharded.
    if mt % grid.y or kt % grid.x:
        return
    in0_sharded = ttnn.MemoryConfig(
        ttnn.TensorMemoryLayout.BLOCK_SHARDED,
        ttnn.BufferType.L1,
        ttnn.ShardSpec(
            ttnn.CoreRangeSet([ttnn.CoreRange(ttnn.CoreCoord(0, 0), ttnn.CoreCoord(grid.x - 1, grid.y - 1))]),
            [per_core_m * TILE, shard_kt * TILE],
            ttnn.ShardOrientation.ROW_MAJOR,
        ),
    )
    out_sharded = ttnn.MemoryConfig(ttnn.TensorMemoryLayout.BLOCK_SHARDED, ttnn.BufferType.L1)
    a_l1, b_l1 = to_device(device, a, in0_sharded, dtypes[0]), to_device(device, b, ttnn.L1_MEMORY_CONFIG, dtypes[1])
    for subblock, l1_acc in itertools.product(subblocks, (False, True)):
        label = (
            f"2D mcast, L1 sharded, in0_block_w={shard_kt} subblock={subblock[0]}x{subblock[1]} l1_acc={int(l1_acc)}"
        )
        yield label, lambda subblock=subblock, l1_acc=l1_acc: ttnn.matmul(
            a_l1,
            b_l1,
            program_config=program_config(shard_kt, subblock),
            compute_kernel_config=compute_config(l1_acc),
            memory_config=out_sharded,
            dtype=ttnn.bfloat16,
        )


def minimal_search(device, a, b, fidelity, fp32, dtypes, runs, ref, exhaustive, verbose):
    """[(label, result)] of every ttnn.experimental.minimal_matmul candidate that ran and is correct.

    Its program is set by block sizes in tiles (M, K, N), an output subblock and dst_full_sync_en.
    Blocks larger than a core's share of C only cost L1, and nothing checks that a blocking fits
    L1: a candidate can fail when it is first run. The search starts from the largest blocks a
    core can use and changes one knob at a time, keeping the best: the K block, then the M and N
    blocks, then the subblock and the Dst sync. exhaustive runs every combination instead.
    It always accumulates over K blocks in L1, in the Dst format.
    """
    m, k = a.shape[-2:]
    n = b.shape[-1]
    mt, nt, kt = m // TILE, n // TILE, k // TILE
    grid = device.compute_with_storage_grid_size()
    # It lays M along the grid's rows of cores unless M > N.
    m_cores, n_cores = (grid.x, grid.y) if m > n else (grid.y, grid.x)
    per_core_m, per_core_n = -(-mt // m_cores), -(-nt // n_cores)
    halvings = lambda tiles: [tiles >> i for i in range(2) if tiles % (1 << i) == 0 and tiles >> i]
    m_blocks, n_blocks = halvings(per_core_m), halvings(per_core_n)
    k_blocks = [w for w in (32, 16, 8, 4, 2, 1) if kt % w == 0]

    def subblocks(m_block, n_block, full_sync):
        """Subblocks that divide the blocks and fit Dst, largest first."""
        cap = 16 // (1 if full_sync else 2) // (2 if fp32 else 1)
        shapes = [(h, w) for h in (1, 2, 4, 8) for w in (1, 2, 4, 8) if m_block % h == 0 and n_block % w == 0]
        return sorted((s for s in shapes if s[0] * s[1] <= cap), key=lambda s: -s[0] * s[1])

    found = []
    for placement, mem in (("DRAM", ttnn.DRAM_MEMORY_CONFIG), ("L1", ttnn.L1_MEMORY_CONFIG)):
        try:
            ta, tb = to_device(device, a, mem, dtypes[0]), to_device(device, b, mem, dtypes[1])
        except RuntimeError:
            continue
        tried = {}

        def run(m_block, k_block, n_block, subblock, full_sync):
            """Kernel duration of one candidate, or None if it does not run or is wrong."""
            key = (m_block, k_block, n_block, subblock, full_sync)
            if key not in tried:
                label = (
                    f"minimal, {placement}, blocks M={m_block} K={k_block} N={n_block} "
                    f"subblock={subblock[0]}x{subblock[1]} full_sync={int(full_sync)}"
                )
                config = ttnn.MinimalMatmulConfig(
                    M_block_size=m_block,
                    K_block_size=k_block,
                    N_block_size=n_block,
                    subblock_h=subblock[0],
                    subblock_w=subblock[1],
                    compute_with_storage_grid_size=ttnn.CoreCoord(grid.x, grid.y),
                )
                compute_config = ttnn.WormholeComputeKernelConfig(
                    math_fidelity=fidelity,
                    math_approx_mode=False,
                    fp32_dest_acc_en=fp32,
                    packer_l1_acc=True,
                    dst_full_sync_en=full_sync,
                )
                op = lambda: ttnn.experimental.minimal_matmul(
                    ta, tb, config=config, compute_kernel_config=compute_config, memory_config=mem, dtype=ttnn.bfloat16
                )
                tried[key] = None
                try:
                    result = measure(device, op, runs, ref)
                except RuntimeError as error:
                    if verbose:
                        print(f"  minimal rejected: {label}: {str(error).splitlines()[0][:120]}", flush=True)
                else:
                    if result["pcc"] < MIN_PCC:
                        print(f"  minimal WRONG RESULT (pcc {result['pcc']:.4f}): {label}", flush=True)
                    else:
                        tried[key] = result["ns"]
                        found.append((label, result))
            return tried[key]

        if exhaustive:
            for m_block, k_block, n_block, full_sync in itertools.product(m_blocks, k_blocks, n_blocks, (False, True)):
                for subblock in subblocks(m_block, n_block, full_sync)[:2]:
                    run(m_block, k_block, n_block, subblock, full_sync)
            continue
        best = None

        def keep_best(candidates):
            nonlocal best
            for candidate in candidates:
                ns = run(*candidate)
                if ns is not None and (best is None or ns < tried[best]):
                    best = candidate

        m_block, n_block = m_blocks[0], n_blocks[0]
        keep_best((m_block, k_block, n_block, subblocks(m_block, n_block, False)[0], False) for k_block in k_blocks)
        if best is None:
            continue
        k_block = best[1]
        keep_best(
            (mb, k_block, nb, subblocks(mb, nb, False)[0], False) for mb, nb in itertools.product(m_blocks, n_blocks)
        )
        m_block, n_block = best[0], best[2]
        keep_best(
            (m_block, k_block, n_block, subblock, full_sync)
            for full_sync in (False, True)
            for subblock in subblocks(m_block, n_block, full_sync)[:3]
        )
        ta.deallocate()
        tb.deallocate()
    return found


def r16_candidates(device, a, b, fidelity, fp32, dtypes):
    m, k = a.shape[-2:]
    n = b.shape[-1]
    dram = ttnn.DRAM_MEMORY_CONFIG
    a_dram, b_dram = to_device(device, a, dram, dtypes[0]), to_device(device, b, dram, dtypes[1])
    yield "DRAM", lambda: r16_matmul(a_dram, b_dram, math_fidelity=fidelity, fp32_dest_acc_en=fp32, memory_config=dram)
    configs = input_memory_configs(device, m, n, k, None, fp32)
    if configs is not None:
        a_l1, b_l1 = to_device(device, a, configs[0], dtypes[0]), to_device(device, b, configs[1], dtypes[1])
        out_config = output_memory_config(device, m, n, k, None, fp32)
        yield "L1 sharded", lambda: r16_matmul(
            a_l1, b_l1, math_fidelity=fidelity, fp32_dest_acc_en=fp32, memory_config=out_config
        )
    relayed = input_memory_configs(device, m, n, k, None, fp32, relay=True)
    if relayed is not None:
        # Both placements of the operands do not fit in L1 together.
        if configs is not None:
            a_l1.deallocate()
            b_l1.deallocate()
        a_relay, b_relay = to_device(device, a, relayed[0], dtypes[0]), to_device(device, b, relayed[1], dtypes[1])
        out_config = output_memory_config(device, m, n, k, None, fp32)
        yield "L1 sharded, relay", lambda: r16_matmul(
            a_relay, b_relay, math_fidelity=fidelity, fp32_dest_acc_en=fp32, memory_config=out_config
        )


def run_case(device, m, n, k, fidelity_name, runs, quick, verbose, fp32, bfp8, minimal, skip_stock):
    fidelity = getattr(ttnn.MathFidelity, fidelity_name)
    torch.manual_seed(0)
    a = torch.randn(1, 1, m, k).to(torch.bfloat16)
    b = torch.randn(1, 1, k, n).to(torch.bfloat16)
    ref = a.float() @ b.float()
    flops = 2.0 * m * n * k
    grid = device.compute_with_storage_grid_size()
    roof = fpu_peak_tflops(fidelity_name) * grid.x * grid.y

    def tflops(result):
        return flops / (result["ns"] * 1e-9) / 1e12

    def show(side, label, result):
        print(
            f"  {side:5s} {tflops(result):7.2f} TFLOP/s  {100 * tflops(result) / roof:5.1f}% of roof  "
            f"{result['ns']:9.0f} ns (min {result['min']}, max {result['max']})  "
            f"{result['cores']} cores  pcc {result['pcc']:.5f}  {label}",
            flush=True,
        )

    dst = "float32" if fp32 else "bfloat16"
    dtypes = tuple(ttnn.bfloat8_b if operand in bfp8 else ttnn.bfloat16 for operand in "ab")
    print(
        f"CASE {m}x{n}x{k} {fidelity_name} {dst} Dst, bfloat8_b operands '{bfp8}': "
        f"FPU roof {roof:.1f} TFLOP/s on {grid.x * grid.y} cores",
        flush=True,
    )
    best = {}
    sides = [("r16", r16_candidates(device, a, b, fidelity, fp32, dtypes))]
    if not skip_stock:
        sides.insert(0, ("stock", stock_candidates(device, a, b, fidelity, quick, fp32, dtypes)))
    for side, candidates in sides:
        for label, op in candidates:
            try:
                result = measure(device, op, runs, ref)
            except RuntimeError as error:
                if verbose:
                    print(f"  {side:5s} rejected: {label}: {str(error).splitlines()[0][:120]}", flush=True)
                continue
            if result["pcc"] < MIN_PCC:
                print(f"  {side:5s} WRONG RESULT (pcc {result['pcc']:.4f}): {label}", flush=True)
                continue
            if verbose:
                show(side, label, result)
            placement = "DRAM" if "DRAM" in label else "L1"
            key = (side, placement)
            if key not in best or result["ns"] < best[key][1]["ns"]:
                best[key] = (label, result)
            if side == "stock" and label.startswith("default"):
                best[("stock", "default")] = (label, result)

    if minimal:
        exhaustive = minimal == "exhaustive"
        for label, result in minimal_search(device, a, b, fidelity, fp32, dtypes, runs, ref, exhaustive, verbose):
            if verbose:
                show("minimal", label, result)
            key = ("minimal", "DRAM" if "DRAM" in label else "L1")
            if key not in best or result["ns"] < best[key][1]["ns"]:
                best[key] = (label, result)

    keys = (("stock", "default"), ("stock", "DRAM"), ("stock", "L1"), ("minimal", "DRAM"), ("minimal", "L1"))
    for key in keys + (("r16", "DRAM"), ("r16", "L1")):
        if key in best:
            show(f"BEST {key[0]}" if key[1] != "default" else "stock", *best[key])
    r16_any = min((best[k] for k in best if k[0] == "r16"), key=lambda e: e[1]["ns"])
    for other in ("stock", "minimal"):
        for placement in ("DRAM", "L1"):
            if (other, placement) in best and ("r16", placement) in best:
                ratio = best[(other, placement)][1]["ns"] / best[("r16", placement)][1]["ns"]
                print(f"  RATIO {placement}: r16 is {ratio:.2f}x best {other}", flush=True)
        if any(k[0] == other for k in best):
            other_any = min((best[k] for k in best if k[0] == other), key=lambda e: e[1]["ns"])
            ratio = other_any[1]["ns"] / r16_any[1]["ns"]
            print(f"  RATIO best-vs-best: r16 is {ratio:.2f}x best {other}", flush=True)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--case", action="append", required=True, help="MxNxK:Fidelity, e.g. 1024x1024x1024:HiFi2")
    parser.add_argument("--runs", type=int, default=5)
    parser.add_argument("--quick", action="store_true", help="smaller ttnn.matmul sweep")
    parser.add_argument("--verbose", action="store_true", help="print every candidate, not only the best")
    parser.add_argument("--fp32", action="store_true", help="accumulate in float32 Dst on both sides")
    parser.add_argument("--bfp8", choices=("", "a", "b", "ab"), default="", help="operands given as bfloat8_b")
    parser.add_argument(
        "--minimal",
        nargs="?",
        const="search",
        choices=("search", "exhaustive"),
        help="also time ttnn.experimental.minimal_matmul: one knob at a time, or every combination",
    )
    parser.add_argument("--skip-stock", action="store_true", help="leave ttnn.matmul out")
    args = parser.parse_args()

    device = ttnn.open_device(device_id=0)
    try:
        for case in args.case:
            dims, fidelity_name = case.split(":")
            m, n, k = (int(x) for x in dims.split("x"))
            run_case(
                device,
                m,
                n,
                k,
                fidelity_name,
                args.runs,
                args.quick,
                args.verbose,
                args.fp32,
                args.bfp8,
                args.minimal,
                args.skip_stock,
            )
    finally:
        ttnn.close_device(device)


if __name__ == "__main__":
    main()
