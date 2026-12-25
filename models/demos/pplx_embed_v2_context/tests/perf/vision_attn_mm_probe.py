# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

"""Isolated times of the qkv and output projections of the vision attention (random data, 4096 rows)."""

import time

import torch

import ttnn
from models.demos.pplx_embed_v2_context.demo import embedding_model as em
from models.demos.pplx_embed_v2_context.tt.mm_config import prefill_linear_kwargs

dev = ttnn.open_device(device_id=0, **em.DEVICE_PARAMS)
L1, DRAM = ttnn.L1_MEMORY_CONFIG, ttnn.DRAM_MEMORY_CONFIG
B16, B8 = ttnn.bfloat16, ttnn.bfloat8_b


def up(shape, dt, mem=L1):
    return ttnn.from_torch(torch.randn(shape), dtype=dt, layout=ttnn.TILE_LAYOUT, device=dev, memory_config=mem)


def timed(name, fn, n=12):
    try:
        for _ in range(2):
            ttnn.deallocate(fn())
        tid = ttnn.begin_trace_capture(dev, cq_id=0)
        for _ in range(n):
            ttnn.deallocate(fn())
        ttnn.end_trace_capture(dev, tid, cq_id=0)
        ttnn.execute_trace(dev, tid, cq_id=0, blocking=True)
        t = time.perf_counter()
        ttnn.execute_trace(dev, tid, cq_id=0, blocking=True)
        print(f"MM {name}: {(time.perf_counter() - t) / n * 1e6:.1f} us", flush=True)
        ttnn.release_trace(dev, tid)
    except Exception as e:  # noqa: BLE001
        print(f"MM {name}: FAILED {str(e).strip().splitlines()[0][:160]}", flush=True)


for nm, n, ins, out in (("qkv", 2304, (B16, B8), B8), ("proj", 768, (B8,), B16)):
    for ti in ins:
        x = up((1, 1, 4096, 768), ti)
        for wm in (DRAM, L1):
            w, b = up((1, 1, 768, n), B8, wm), up((1, 1, 1, n), B16, wm)
            kw = prefill_linear_kwargs(
                dev,
                4096,
                768,
                n,
                w_dtype=B8,
                act_dtype=ti,
                out_dtype=out,
                fidelity="lofi",
                fp32_acc=True,
                memory_config=L1,
                l1_budget=1_050_000,
            )
            where = "DRAM" if wm is DRAM else "L1"
            if wm is DRAM:
                pc = kw["program_config"]
                print(
                    f"MM {nm} config: in0_block_w {pc.in0_block_w}, per_core {pc.per_core_M} x {pc.per_core_N}, "
                    f"out_block_h {pc.out_block_h}, subblock {pc.out_subblock_h} x {pc.out_subblock_w}",
                    flush=True,
                )
            timed(f"{nm} in {str(ti).split('.')[-1]} weights {where}", lambda: ttnn.linear(x, w, bias=b, **kw))
            ttnn.deallocate(w)
            ttnn.deallocate(b)
        ttnn.deallocate(x)

# Block shapes of the qkv projection by hand: (tile columns per core, subblock width, in0 block, fp32 DEST)
grid = dev.compute_with_storage_grid_size()
x = up((1, 1, 4096, 768), B16)
w, b = up((1, 1, 768, 2304), B8, DRAM), up((1, 1, 1, 2304), B16, DRAM)
for pn, sw, kw_, fp in (
    (8, 4, 6, True),
    (7, 1, 6, True),
    (7, 7, 6, False),
    (8, 8, 6, False),
    (7, 7, 8, False),
    (7, 7, 12, False),
):
    pc = ttnn.MatmulMultiCoreReuseMultiCastProgramConfig(
        compute_with_storage_grid_size=grid,
        in0_block_w=kw_,
        out_subblock_h=1,
        out_subblock_w=sw,
        per_core_M=13,
        per_core_N=pn,
        transpose_mcast=False,
        fused_activation=None,
        fuse_batch=True,
    )
    ck = ttnn.WormholeComputeKernelConfig(
        math_fidelity=ttnn.MathFidelity.LoFi, math_approx_mode=False, fp32_dest_acc_en=fp, packer_l1_acc=True
    )
    timed(
        f"qkv columns {pn} subblock 1x{sw} in0 {kw_} fp32 {fp}",
        lambda: ttnn.linear(x, w, bias=b, program_config=pc, compute_kernel_config=ck, memory_config=L1, dtype=B8),
    )
ttnn.close_device(dev)
