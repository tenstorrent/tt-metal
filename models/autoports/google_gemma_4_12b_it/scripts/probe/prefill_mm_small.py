# Small-M prefill matmuls (short prompts): auto config vs 1D in0-multicast configs (each core streams its own
# N slice of the interleaved bfp8 weight once). Floor = max(weight bytes / 512 GB/s, FPU tiles at HiFi2).
import math
import os
import sys
import time

import torch

import ttnn

dev = ttnn.open_device(device_id=0)
g = dev.compute_with_storage_grid_size()
ck = ttnn.init_device_compute_kernel_config(
    dev.arch(), math_fidelity=ttnn.MathFidelity.HiFi2, math_approx_mode=False, fp32_dest_acc_en=True, packer_l1_acc=True
)
M_LIST = [int(x) for x in os.environ.get("MS", "128,256,512").split(",")]
SHAPES = [(3840, 4096), (3840, 2048), (4096, 3840), (3840, 15360), (15360, 3840), (3840, 8192), (8192, 3840)]
if len(sys.argv) > 1:
    SHAPES = [tuple(int(v) for v in s.split("x")) for s in sys.argv[1:]]
D = ttnn.DRAM_MEMORY_CONFIG


def timeit(fn, reps=10):
    y = fn()
    ttnn.synchronize_device(dev)
    y.deallocate()
    t = time.perf_counter()
    for _ in range(reps):
        y = fn()
        y.deallocate()
    ttnn.synchronize_device(dev)
    return (time.perf_counter() - t) / reps


def cfg1d(M, N, ncores, in0_bw, sub_w, gx, gy):
    pm = M // 32
    pn = math.ceil(N / 32 / ncores)
    sub_h = 1
    return ttnn.MatmulMultiCoreReuseMultiCast1DProgramConfig(
        compute_with_storage_grid_size=(gx, gy),
        in0_block_w=in0_bw,
        out_subblock_h=sub_h,
        out_subblock_w=sub_w,
        out_block_h=pm,
        out_block_w=pn,
        per_core_M=pm,
        per_core_N=pn,
        fuse_batch=True,
        fused_activation=None,
        mcast_in0=True,
    )


for M in M_LIST:
    for K, N in SHAPES:
        x = ttnn.from_torch(torch.randn(1, 1, M, K) * 0.1, dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=dev)
        w = ttnn.from_torch(torch.randn(K, N) * 0.02, dtype=ttnn.bfloat8_b, layout=ttnn.TILE_LAYOUT, device=dev)
        ref = None
        fpu = (M / 32) * (K / 32) * (N / 32) * 32 / (110 * 1350e6)
        dram = K * N * 1088 / 1024 / 512e9
        floor = max(fpu, dram)
        res = []
        t = timeit(
            lambda: ttnn.matmul(
                x,
                w,
                compute_kernel_config=ck,
                dtype=ttnn.bfloat16,
                memory_config=D,
                core_grid=ttnn.CoreGrid(y=g.y, x=g.x),
            )
        )
        res.append((t, "auto-coregrid"))
        ref = ttnn.to_torch(
            ttnn.matmul(
                x,
                w,
                compute_kernel_config=ck,
                dtype=ttnn.bfloat16,
                memory_config=D,
                core_grid=ttnn.CoreGrid(y=g.y, x=g.x),
            )
        ).float()
        nt, kt = N // 32, K // 32
        tried = set()
        for pn in range(1, 17):
            ncores = math.ceil(nt / pn)
            if ncores > g.x * g.y or (pn, ncores) in tried:
                continue
            tried.add((pn, ncores))
            if ncores < 40:
                continue
            for in0_bw in [b for b in (2, 4, 6, 8, 10, 12, 16) if kt % b == 0]:
                # L1: in0 2 x pm x bw bf16, in1 2 x bw x pn bfp8, out/interm pm x pn fp32
                l1 = 2 * (M // 32) * in0_bw * 2048 + 2 * in0_bw * pn * 1088 + (M // 32) * pn * 6144
                if l1 > 1_200_000:
                    continue
                sub_w = max(d for d in range(1, 5) if pn % d == 0)
                pc = cfg1d(M, N, ncores, in0_bw, sub_w, g.x, g.y)
                try:
                    t = timeit(
                        lambda: ttnn.matmul(
                            x, w, compute_kernel_config=ck, dtype=ttnn.bfloat16, memory_config=D, program_config=pc
                        )
                    )
                    res.append((t, f"1d pn{pn} cores{ncores} bw{in0_bw} sw{sub_w}", pc))
                except Exception as e:
                    pass
        res.sort(key=lambda r: r[0])
        print(f"M{M} K{K} N{N}: floor {floor * 1e6:.0f} us (dram {dram * 1e6:.0f}, fpu {fpu * 1e6:.0f})", flush=True)
        for r in res[:4] + [r for r in res if r[1].startswith("auto")]:
            print(f"   {r[0] * 1e6:8.1f} us util {floor / r[0]:.3f}  {r[1]}", flush=True)
        best = res[0]
        if len(best) > 2:
            y = ttnn.to_torch(
                ttnn.matmul(
                    x, w, compute_kernel_config=ck, dtype=ttnn.bfloat16, memory_config=D, program_config=best[2]
                )
            ).float()
            print(f"   best vs auto max|d| {float((y - ref).abs().max()):.4f}", flush=True)
        x.deallocate()
        w.deallocate()
ttnn.close_device(dev)
