# SPDX-License-Identifier: Apache-2.0
"""Decode speed sweep: traced step at each (batch, context), DRAM floor (weights + KV read) and utilization.

Every user sits at position ctx-1. Page tables as vLLM gives them: full group all ctx/128 blocks, sliding groups only
the blocks of the last window (the rest the null block 0). KV contents are zeros (timing only).

  python -m models.autoports.google_gemma_4_12b_it.tests.test_decode_sweep --points 1:4096 1:32768 16:4096
"""
import argparse
import json
import os
import sys
import time

import torch

import ttnn

from ..tt.core import Gemma4Core
from ..tt.kv_layout import standalone_layout

BW = 512e9
OUT = "/home/ttuser/bringup-gemma4-12b-p150/work/logs/decode/sweep.json"


def kv_read_bytes(ctx):
    """Per user per step: sliding 40 layers x min(ctx, 1024) x 8 heads x 256 x (K+V); full 8 x ctx x 512 x (K+V); bfp8."""
    from ..tt.core import Gemma4Core

    b = Gemma4Core.KV_TILE_BYTES / 1024  # bytes per element in the cache dtype (bfp8 1.0625, bf16 2)
    return 40 * min(ctx, 1024) * 8 * 256 * 2 * b + 8 * ctx * 512 * 2 * b


def tables_for(layout, B, ctx):
    tabs, nxt = [], 1
    for g in layout.groups:
        t = torch.zeros(32, g.table_width, dtype=torch.int32)
        nblk = -(-ctx // g.block_size)
        first = 0 if g.kind == "full" else max(0, (ctx - 1 - 1024) // g.block_size)
        for r in range(B):
            n = nblk - first
            t[r, first:nblk] = torch.arange(nxt, nxt + n, dtype=torch.int32)
            nxt += n
        tabs.append(t)
    return tabs, nxt


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--points", nargs="+", default=["1:4096", "1:32768", "16:4096", "16:32768"])
    ap.add_argument("--iters", type=int, default=20)
    args = ap.parse_args()
    pts = [tuple(int(v) for v in p.split(":")) for p in args.points]
    max_ctx = max(c for _, c in pts)
    # GEMMA4_CFG_RING_EXTRA=<bytes>: shrink worker L1 by that much, which enlarges the kernel-config ring
    extra = int(os.environ.get("GEMMA4_CFG_RING_EXTRA", "0"))
    kw = (
        dict(  # this binding takes worker_l1_size only with every other keyword given
            # DEFAULT_WORKER_L1_SIZE is 0 ("hardware default"); the p150 default is 1460288 B (L1 view, 22:30Z)
            worker_l1_size=int(os.environ.get("GEMMA4_WORKER_L1_DEFAULT", "1460288")) - extra,
            l1_small_size=int(ttnn._ttnn.device.DEFAULT_L1_SMALL_SIZE),
            dispatch_core_config=ttnn.device.DispatchCoreConfig(),
        )
        if extra
        else {}
    )
    dev = ttnn.open_device(device_id=0, trace_region_size=96 * 1024 * 1024, **kw)
    results = []
    gap_fail = []
    try:
        core = Gemma4Core(dev, max_seq_len=max_ctx, load_prefill=False)
        wbytes = core.decode_weight_bytes()
        need = max(tables_for(standalone_layout(1, max_ctx), B, c)[1] for B, c in pts)
        layout = standalone_layout(num_blocks=need, max_seq_len=max_ctx)
        kv = core.allocate_kv_cache(layout)
        inp = core.decode_inputs(16)
        out = ttnn.from_torch(
            torch.zeros(1, 1, 32, 262144),
            dtype=ttnn.bfloat16,
            layout=ttnn.TILE_LAYOUT,
            device=dev,
            memory_config=ttnn.DRAM_MEMORY_CONFIG,
        )
        h2d = lambda t, dt, dst: ttnn.copy_host_to_device_tensor(
            ttnn.from_torch(t, dtype=dt, layout=ttnn.ROW_MAJOR_LAYOUT), dst
        )
        for B, ctx in pts:
            tabs, _ = tables_for(layout, B, ctx)
            for g, t in enumerate(tabs):
                h2d(t, ttnn.int32, inp["page_tables"][g])
            pos = torch.full((32,), -1, dtype=torch.int32)
            pos[:B] = ctx - 1
            h2d(pos, ttnn.int32, inp["positions"])
            tok = torch.zeros(1, 1, 1, 32, dtype=torch.int32)
            tok[0, 0, 0, :B] = 818
            h2d(tok, ttnn.uint32, inp["tokens"])
            core.decode_step(kv, B, out)
            ttnn.synchronize_device(dev)
            tid = ttnn.begin_trace_capture(dev, cq_id=0)
            core.decode_step(kv, B, out)
            ttnn.end_trace_capture(dev, tid, cq_id=0)
            ttnn.execute_trace(dev, tid, cq_id=0, blocking=True)
            t0 = time.time()
            for _ in range(args.iters):
                ttnn.execute_trace(dev, tid, cq_id=0, blocking=False)
            ttnn.synchronize_device(dev)
            dt = (time.time() - t0) / args.iters
            ttnn.release_trace(dev, tid)
            if os.environ.get("GEMMA4_TS"):
                T = torch.stack([ttnn.to_torch(core.ts_tensor(i)).to(torch.int64) & 0xFFFFFFFF for i in range(49)])
                torch.save(T, f"/home/ttuser/bringup-gemma4-12b-p150/work/logs/decode/ts_chain_b{B}_c{ctx}.pt")
                # tripwire: consecutive same-kind layer programs share one binary; a gap above 10 us means the
                # kernel-config ring no longer holds binary + two layers' args (each launch then waits for the previous)
                base = T[:, :, 0].min()
                us = lambda v: (((v - base) % (1 << 32)) / 1350)
                st = lambda i: us(T[i, :16, 31]).min().item()
                en = lambda i: us(T[i, :16, 51 if i == 0 else 47]).max().item()
                same = [(i, st(i + 1) - en(i)) for i in range(1, 47) if (i % 6 == 5) == ((i + 1) % 6 == 5)]
                worst = max(same, key=lambda x: x[1])
                print(f"same-kind program gaps: max {worst[1]:.1f} us after layer {worst[0]}", flush=True)
                if worst[1] > 10.0:
                    gap_fail.append((B, ctx, worst))
            lg = ttnn.to_torch(out).float()[0, 0, :B]
            kvb = B * kv_read_bytes(ctx)
            floor = (wbytes + kvb) / BW
            r = dict(
                batch=B,
                ctx=ctx,
                ms=dt * 1e3,
                floor_ms=floor * 1e3,
                util=floor / dt,
                weight_gb=wbytes / 1e9,
                kv_gb=kvb / 1e9,
                finite=bool(torch.isfinite(lg).all()),
            )
            results.append(r)
            print(
                f"B={B} ctx={ctx}: {dt * 1e3:.2f} ms/step (traced), floor {floor * 1e3:.2f} ms "
                f"(weights {wbytes / 1e9:.2f} GB + KV {kvb / 1e9:.2f} GB), DRAM util {floor / dt:.3f}, "
                f"{B / dt:.1f} tok/s total, logits finite {r['finite']}",
                flush=True,
            )
        json.dump(results, open(OUT, "w"), indent=1)
        if gap_fail:
            print(f"FAIL: same-kind program gaps above 10 us: {gap_fail}", flush=True)
            sys.exit(1)
    finally:
        ttnn.close_device(dev)


if __name__ == "__main__":
    main()
