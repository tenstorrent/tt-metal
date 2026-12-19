# 2D matmul program sweep at prefill M (default 4096) with the K blocking fixed (in0_block_w 8, so every config gives
# the same sums in the same order): grid, output block and subblock per weight shape. Prints each config's time
# against the current tt/prefill.py mm_program and its max|d| against it (must be 0).
#   MS=4096 TOP=4 python prefill_mm_blocks.py [KxN ...]
import itertools
import os
import sys
import time

import torch

import ttnn
from models.autoports.google_gemma_4_12b_it.tt.prefill import MM_IN0_BLOCK_W, mm_program

dev = ttnn.open_device(device_id=0)
g = dev.compute_with_storage_grid_size()
ck = ttnn.init_device_compute_kernel_config(
    dev.arch(), math_fidelity=ttnn.MathFidelity.HiFi2, math_approx_mode=False, fp32_dest_acc_en=True, packer_l1_acc=True
)
D = ttnn.DRAM_MEMORY_CONFIG
MS = [int(x) for x in os.environ.get("MS", "4096").split(",")]
TOP = int(os.environ.get("TOP", "4"))
L1 = int(os.environ.get("L1", "1300000"))
SHAPES = [(3840, 15360), (15360, 3840), (3840, 4096), (4096, 3840), (3840, 2048), (3840, 8192), (8192, 3840)]
if len(sys.argv) > 1:
    SHAPES = [tuple(int(v) for v in s.split("x")) for s in sys.argv[1:]]
BW = MM_IN0_BLOCK_W
GRIDS = [(gx, gy) for gx in (11, 10, 9, 8) for gy in (10, 9, 8)]


def timeit(fn, reps=5):
    y = fn()
    ttnn.synchronize_device(dev)
    y.deallocate()
    t = time.perf_counter()
    for _ in range(reps):
        y = fn()
        y.deallocate()
    ttnn.synchronize_device(dev)
    return (time.perf_counter() - t) / reps


def blocks(pm, pn):
    """Output blocks (obh, obw) dividing (pm, pn) that fit L1, each with its best subblock; ranked several ways."""
    c = []
    for obh in [d for d in range(1, pm + 1) if pm % d == 0]:
        for obw in [d for d in range(1, min(pn, 16) + 1) if pn % d == 0]:
            if 2 * obh * BW * 2048 + 2 * BW * obw * 1088 + obh * obw * 6144 > L1:
                continue
            for sh, sw in ((1, 4), (2, 2), (4, 1), (1, 2), (2, 1), (1, 3), (3, 1), (1, 1)):
                if obh % sh == 0 and obw % sw == 0:
                    c.append((obh, obw, sh, sw))
                    break
    by_area = sorted(c, key=lambda b: -(b[0] * b[1]))
    by_w = sorted(c, key=lambda b: (-(b[2] * b[3]), -b[1], -b[0]))
    by_h = sorted(c, key=lambda b: (-(b[2] * b[3]), -b[0], -b[1]))
    out = []
    for b in itertools.chain(*zip(by_area, by_w, by_h)):
        if b not in out:
            out.append(b)
    return out[:TOP]


for K, N in SHAPES:
    w = ttnn.from_torch(torch.randn(K, N) * 0.02, dtype=ttnn.bfloat8_b, layout=ttnn.TILE_LAYOUT, device=dev)
    for M in MS:
        x = ttnn.from_torch(torch.randn(1, 1, M, K) * 0.1, dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=dev)
        Mt, Kt, Nt = M // 32, K // 32, N // 32
        floor = Mt * Kt * Nt * 32 / (110 * 1350e6)
        cur = mm_program(M, K, N, g.x, g.y)
        mm = lambda pc: ttnn.matmul(
            x, w, compute_kernel_config=ck, dtype=ttnn.bfloat16, memory_config=D, program_config=pc
        )
        t0 = timeit(lambda: mm(cur))
        y = mm(cur)
        ref = ttnn.to_torch(y).float()
        y.deallocate()
        print(
            f"K{K} N{N} M{M}: current grid {tuple(cur.compute_with_storage_grid_size)} block "
            f"{cur.out_block_h}x{cur.out_block_w} sub {cur.out_subblock_h}x{cur.out_subblock_w}: {t0 * 1e6:.0f} us "
            f"(util {floor / t0:.3f} at 1350 MHz)",
            flush=True,
        )
        res = []
        for gx, gy in GRIDS:
            pm, pn = -(-Mt // gy), -(-Nt // gx)
            for obh, obw, sh, sw in blocks(pm, pn):
                pc = ttnn.MatmulMultiCoreReuseMultiCastProgramConfig(
                    compute_with_storage_grid_size=(gx, gy),
                    in0_block_w=BW,
                    out_subblock_h=sh,
                    out_subblock_w=sw,
                    out_block_h=obh,
                    out_block_w=obw,
                    per_core_M=pm,
                    per_core_N=pn,
                    transpose_mcast=False,
                    fused_activation=None,
                    fuse_batch=False,
                )
                try:
                    t = timeit(lambda: mm(pc), reps=3)
                    y = mm(pc)
                    d = float((ttnn.to_torch(y).float() - ref).abs().max())
                    y.deallocate()
                except Exception as e:  # noqa: BLE001
                    print(f"   {gx}x{gy} {obh}x{obw} {sh}x{sw}: FAIL {str(e).splitlines()[0][:100]}", flush=True)
                    continue
                res.append((t, gx, gy, obh, obw, sh, sw, d))
        res.sort()
        for t, gx, gy, obh, obw, sh, sw, d in res[:8]:
            print(
                f"   {gx}x{gy} pm{-(-Mt // gy)} pn{-(-Nt // gx)} block {obh}x{obw} sub {sh}x{sw}: {t * 1e6:7.0f} us "
                f"({t / t0:.3f} of current, util {floor / t:.3f}) max|d| {d}",
                flush=True,
            )
        x.deallocate()
    w.deallocate()
ttnn.close_device(dev)
