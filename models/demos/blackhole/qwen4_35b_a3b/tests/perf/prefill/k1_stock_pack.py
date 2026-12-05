# SPDX-FileCopyrightText: Copyright (c) 2026 Tenstorrent AI ULC
# SPDX-License-Identifier: Apache-2.0
"""K1-MOE (a), stock-op feasibility: time the stock building blocks of a device-side packing at the chunk sizes (counts / one-hot cumsum / stable sort of the
(token, slot) pairs by local expert / scatter).  Question: can stock ops get the whole packing under ~0.05 us/token (0.41 ms at T = 8192)?  Lone run, chip 2.
Each block is timed eager (sync wall, median of 5) AND, when it can be captured, as one trace replay; a block that fails is reported, not fatal."""
import argparse
import json
import time

import torch

import ttnn

ap = argparse.ArgumentParser()
ap.add_argument("--T", type=int, default=8192)
ap.add_argument("--out", default=None)
a = ap.parse_args()
T, K, LO = a.T, 8, 128
fo = open(a.out, "a") if a.out else None


def rec(**k):
    s = json.dumps({"T": T, **k})
    print(s, flush=True)
    if fo:
        fo.write(s + "\n")
        fo.flush()


g = torch.Generator().manual_seed(0)
idx_h = torch.stack([torch.randperm(256, generator=g)[:8] for _ in range(T)])  # uniform draw: 25 % of pairs local
mesh = ttnn.open_mesh_device(ttnn.MeshShape(1, 1), trace_region_size=256 << 20)
try:
    dram = ttnn.DRAM_MEMORY_CONFIG
    idx = ttnn.from_torch(
        idx_h.reshape(1, 1, T, K).to(torch.int32),
        dtype=ttnn.uint16,
        layout=ttnn.TILE_LAYOUT,
        device=mesh,
        memory_config=dram,
    )
    mask = ttnn.from_torch(
        torch.where((torch.arange(256) >= LO) & (torch.arange(256) < LO + 64), 0, -1).to(torch.int32),
        dtype=ttnn.int32,
        layout=ttnn.ROW_MAJOR_LAYOUT,
        device=mesh,
    )

    def timeit(name, fn, n=5):
        try:
            for _ in range(2):
                o = fn()
                ttnn.synchronize_device(mesh)
            w = []
            for _ in range(n):
                t0 = time.perf_counter()
                o = fn()
                ttnn.synchronize_device(mesh)
                w.append((time.perf_counter() - t0) * 1e6)
            w.sort()
            rec(ev="block", name=name, eager_median_us=round(w[n // 2], 1), us_per_token=round(w[n // 2] / T, 4))
            return o
        except Exception as e:  # noqa: BLE001
            rec(ev="block", name=name, error=str(e).strip().splitlines()[0][:200])
            return None

    # counts (upstream op masked_bincount: reads the gate's TILE ids as is)
    timeit(
        "masked_bincount",
        lambda: ttnn.experimental.deepseek_prefill.masked_bincount(ttnn.reshape(idx, (T, K)), mask, 256, K),
    )

    # local expert id of every pair as a flat row [1, 8T]: (id - lo), 64 for another chip's expert (sort key)
    def keys():
        rm = ttnn.untilize(idx, use_multicore=True)
        f = ttnn.typecast(ttnn.reshape(rm, (1, 1, 1, T * K)), ttnn.int32)
        loc = ttnn.subtract(f, LO)
        ok = ttnn.logical_and(ttnn.ge(loc, 0), ttnn.lt(loc, 64))
        return ttnn.where(ok, loc, 64)

    k = timeit("keys (untilize, cast, sub, mask, where) on [1,8T]", keys)
    if k is not None:
        kt = ttnn.to_layout(ttnn.typecast(k, ttnn.bfloat16), ttnn.TILE_LAYOUT)  # keys <= 64 are exact in bf16
        timeit(
            "sort stable by local expert, 8T keys (bf16)", lambda: ttnn.sort(kt, dim=-1, descending=False, stable=True)
        )
    # one-hot [T, 64] cumsum along tokens (the rank of a token inside its expert)
    oh = ttnn.from_torch(
        (torch.rand(T, 64) < 0.125).to(torch.float32),
        dtype=ttnn.float32,
        layout=ttnn.TILE_LAYOUT,
        device=mesh,
        memory_config=dram,
    )
    timeit("cumsum [T,64] fp32 dim 0", lambda: ttnn.cumsum(oh, dim=0))
    # scatter of 8T values (the inverse permutation)
    src = ttnn.from_torch(
        torch.arange(T * K, dtype=torch.int32).reshape(1, T * K),
        dtype=ttnn.int32,
        layout=ttnn.ROW_MAJOR_LAYOUT,
        device=mesh,
    )
    ind = ttnn.from_torch(
        torch.randperm(T * K, dtype=torch.int64).to(torch.int32).reshape(1, T * K),
        dtype=ttnn.int32,
        layout=ttnn.ROW_MAJOR_LAYOUT,
        device=mesh,
    )
    zero = ttnn.from_torch(
        torch.zeros(1, T * K, dtype=torch.int32), dtype=ttnn.int32, layout=ttnn.ROW_MAJOR_LAYOUT, device=mesh
    )
    timeit("scatter 8T int32 (inverse permutation)", lambda: ttnn.scatter(zero, 1, ind, src))
finally:
    ttnn.close_mesh_device(mesh)
