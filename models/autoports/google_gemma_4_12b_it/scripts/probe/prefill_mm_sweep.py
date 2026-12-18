# Prefill matmul sweep on the model's shapes: auto config vs explicit 2D-mcast configs. Device time per call,
# FPU utilization vs the HiFi2 floor at 110 cores x AICLK. bf16 activations x bfp8 weights, fp32 accumulation.
import math
import os
import sys
import time

import torch

import ttnn

dev = ttnn.open_device(device_id=0)
g = dev.compute_with_storage_grid_size()
print("grid", g.x, g.y, flush=True)
AICLK = float(os.environ.get("AICLK", "1350"))
FID = {"lofi": (ttnn.MathFidelity.LoFi, 16), "hifi2": (ttnn.MathFidelity.HiFi2, 32)}[os.environ.get("FID", "hifi2")]
ck = ttnn.init_device_compute_kernel_config(
    dev.arch(), math_fidelity=FID[0], math_approx_mode=False, fp32_dest_acc_en=True, packer_l1_acc=True
)
M_LIST = [int(x) for x in os.environ.get("MS", "4096").split(",")]
SHAPES = [
    (3840, 4096),
    (3840, 2048),
    (4096, 3840),
    (3840, 15360),
    (15360, 3840),
    (3840, 8192),
    (8192, 3840),
    (3840, 512),
]
if len(sys.argv) > 1:
    SHAPES = [tuple(int(v) for v in s.split("x")) for s in sys.argv[1:]]


def timeit(fn, reps=4):
    y = fn()
    ttnn.synchronize_device(dev)
    y.deallocate()
    t = time.perf_counter()
    for _ in range(reps):
        y = fn()
        y.deallocate()
    ttnn.synchronize_device(dev)
    return (time.perf_counter() - t) / reps


def divisors(n, cap):
    return [d for d in range(1, min(n, cap) + 1) if n % d == 0]


def cfg2d(M, K, N, gx, gy, in0_bw, sub_h, sub_w, out_bh, out_bw):
    pm = math.ceil(M / 32 / gy)
    pn = math.ceil(N / 32 / gx)
    return ttnn.MatmulMultiCoreReuseMultiCastProgramConfig(
        compute_with_storage_grid_size=(gx, gy),
        in0_block_w=in0_bw,
        out_subblock_h=sub_h,
        out_subblock_w=sub_w,
        out_block_h=out_bh,
        out_block_w=out_bw,
        per_core_M=pm,
        per_core_N=pn,
        transpose_mcast=False,
        fused_activation=None,
        fuse_batch=False,
    )


for M in M_LIST:
    for K, N in SHAPES:
        x = ttnn.from_torch(torch.randn(1, 1, M, K) * 0.1, dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=dev)
        w = ttnn.from_torch(torch.randn(K, N) * 0.02, dtype=ttnn.bfloat8_b, layout=ttnn.TILE_LAYOUT, device=dev)
        tiles = (M / 32) * (K / 32) * (N / 32)
        floor = tiles * FID[1] / (110 * AICLK * 1e6)
        res = []
        try:
            t = timeit(
                lambda: ttnn.matmul(
                    x, w, compute_kernel_config=ck, dtype=ttnn.bfloat16, memory_config=ttnn.DRAM_MEMORY_CONFIG
                )
            )
            res.append((t, "auto"))
        except Exception as e:
            print("auto fail", str(e)[:150])
        try:
            t = timeit(
                lambda: ttnn.matmul(
                    x,
                    w,
                    compute_kernel_config=ck,
                    dtype=ttnn.bfloat16,
                    core_grid=ttnn.CoreGrid(y=g.y, x=g.x),
                    memory_config=ttnn.DRAM_MEMORY_CONFIG,
                )
            )
            res.append((t, "auto-coregrid"))
        except Exception as e:
            print("auto-cg fail", str(e)[:150])
        kt = K // 32
        for gx, gy in sorted(set([(g.x, g.y), (min(g.x, 11), min(g.y, 10))])):
            pm = math.ceil(M / 32 / gy)
            pn = math.ceil(N / 32 / gx)
            for in0_bw in [b for b in (2, 4, 8) if kt % b == 0]:
                for sub_h, sub_w in [(1, 4), (2, 2), (4, 1)]:
                    if sub_h * sub_w > 4 and True:
                        continue  # fp32 dest: 4 tiles of dst in half sync
                    # output blocking: largest out block whose CBs fit ~1.3 MB
                    cands = []
                    for out_bw in [pn] + [d for d in divisors(pn, pn - 1)[::-1] if d % sub_w == 0][:1]:
                        bhs = [
                            d
                            for d in divisors(pm, pm)[::-1]
                            if d % sub_h == 0
                            and 2 * d * in0_bw * 2048 + 2 * out_bw * in0_bw * 1088 + d * out_bw * 6144 <= 1_250_000
                        ]
                        if bhs and out_bw % sub_w == 0:
                            cands.append((bhs[0], out_bw))
                    for out_bh, out_bw in cands:
                        if True:
                            pc = cfg2d(M, K, N, gx, gy, in0_bw, sub_h, sub_w, out_bh, out_bw)
                            try:
                                t = timeit(
                                    lambda: ttnn.matmul(
                                        x,
                                        w,
                                        compute_kernel_config=ck,
                                        dtype=ttnn.bfloat16,
                                        program_config=pc,
                                        memory_config=ttnn.DRAM_MEMORY_CONFIG,
                                    ),
                                    reps=2,
                                )
                                res.append(
                                    (t, f"g{gx}x{gy} bw{in0_bw} sb{sub_h}x{sub_w} ob{out_bh}x{out_bw} pc{pm}x{pn}")
                                )
                            except Exception as e:
                                pass
        res.sort()
        print(f"M{M} K{K} N{N}: floor {floor * 1e3:.3f} ms", flush=True)
        for t, name in res[:6] + [r for r in res if r[1].startswith("auto")]:
            print(f"   {t * 1e3:8.3f} ms util {floor / t:.3f}  {name}", flush=True)
        x.deallocate()
        w.deallocate()
ttnn.close_device(dev)
