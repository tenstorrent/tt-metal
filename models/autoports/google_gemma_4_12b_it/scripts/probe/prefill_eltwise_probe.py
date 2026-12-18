# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0
# Prefill norm/eltwise ops of one layer at M rows: device time per op (synced, mean of REPS) and fusion candidates
# with max|d| against the current sequence (tt/prefill.py layer()).
import os
import time

import torch

import ttnn

dev = ttnn.open_device(device_id=0, l1_small_size=24576)
D = ttnn.DRAM_MEMORY_CONFIG
H, F = 3840, 15360
REPS = int(os.environ.get("REPS", "20"))
ck = ttnn.init_device_compute_kernel_config(
    dev.arch(),
    math_fidelity=ttnn.MathFidelity.HiFi4,
    math_approx_mode=False,
    fp32_dest_acc_en=True,
    packer_l1_acc=False,
)


def timeit(fn):
    y = fn()
    ttnn.synchronize_device(dev)
    t = time.perf_counter()
    for _ in range(REPS):
        y = fn()
    ttnn.synchronize_device(dev)
    return (time.perf_counter() - t) / REPS * 1e6, y


def tt(x, dt):
    return ttnn.from_torch(x, dtype=dt, layout=ttnn.TILE_LAYOUT, device=dev, memory_config=D)


def host(t):
    return ttnn.to_torch(t).float()


def maxd(a, b):
    return float((host(a) - host(b)).abs().max())


for M in [int(m) for m in os.environ.get("MS", "128,512,4096").split(",")]:
    torch.manual_seed(0)
    x = tt(torch.randn(1, 1, M, H) * 4, ttnn.float32)
    o = tt(torch.randn(1, 1, M, H), ttnn.bfloat16)
    g = tt(torch.randn(1, 1, M, F), ttnn.bfloat16)
    u = tt(torch.randn(1, 1, M, F), ttnn.bfloat16)
    w = ttnn.from_torch(
        (torch.rand(1, 1, H // 32, 32) + 0.5),
        dtype=ttnn.bfloat16,
        layout=ttnn.ROW_MAJOR_LAYOUT,
        device=dev,
        memory_config=D,
    )
    s = 0.7071
    norm = lambda a, wt=None: ttnn.rms_norm(
        a, epsilon=1e-6, weight=wt, memory_config=D, compute_kernel_config=ck
    )  # noqa
    res = {}
    res["norm fp32"], n32 = timeit(lambda: norm(x))
    res["typecast fp32->bf16"], _ = timeit(lambda: ttnn.typecast(n32, ttnn.bfloat16))
    res["norm bf16 +w"], o2 = timeit(lambda: norm(o, w))
    res["add fp32+bf16->fp32"], x2 = timeit(lambda: ttnn.add(x, o2, dtype=ttnn.float32, memory_config=D))
    res["mul fp32 scalar"], x4 = timeit(lambda: ttnn.multiply(x2, s, memory_config=D))
    res["gelu-mul bf16"], _ = timeit(lambda: ttnn.multiply(g, u, memory_config=D))
    # candidate: (x + o2) * s in one op (post activation)
    act = [ttnn.UnaryWithParam(ttnn.UnaryOpType.MUL_UNARY_SFPU, s)]
    res["add*s fused"], x4f = timeit(lambda: ttnn.add(x, o2, dtype=ttnn.float32, memory_config=D, activations=act))
    d_fused = maxd(x4, x4f)
    # candidate: gamma as a TILE tensor [1, 1, 32, H] (row 0 = gamma) instead of ROW_MAJOR sticks
    wt_host = ttnn.to_torch(w).float().reshape(1, 1, 1, H)
    w_tile = tt(torch.cat([wt_host, torch.zeros(1, 1, 31, H)], 2), ttnn.bfloat16)
    w_tile1 = ttnn.from_torch(wt_host, dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=dev, memory_config=D)
    for _ in range(2):  # second round: steady state
        res["norm bf16 +w (RM)"], o2 = timeit(lambda: norm(o, w))
        res["norm bf16 +w (TILE)"], o2t = timeit(lambda: norm(o, w_tile1))
    d_gamma = maxd(o2, o2t)
    res["norm fp32 again"], _ = timeit(lambda: norm(x))
    print(
        f"M={M}: "
        + " | ".join(f"{k} {v:.1f}us" for k, v in res.items())
        + f" | add*s fused max|d| {d_fused} | TILE gamma max|d| {d_gamma}",
        flush=True,
    )
ttnn.close_device(dev)
