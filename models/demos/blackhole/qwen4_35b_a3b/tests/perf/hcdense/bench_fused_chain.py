# SPDX-FileCopyrightText: Copyright (c) 2026 Tenstorrent AI ULC
# SPDX-License-Identifier: Apache-2.0
"""B2-HCDENSE P2: the fused read feeding the fused write (coefficient vector passed straight from gr_read to gr_write) on ONE chip
(via chips.sh).  Per real layer: new residual of read -> write (block output = the read's block, a stand-in with the right shape /
scale) vs the tt/gr.py oracle and vs the best stock chain (HCStock read + write); trace-replay time of the dependent
read -> write unit (R -> R' -> R'' ...: the per-sub-block read + write sum) for fused and stock.  One JSON line per layer."""
import argparse
import json
import signal

import torch

import ttnn
from models.demos.blackhole.qwen4_35b_a3b.tests.perf.hcdense.bench_util import (
    load_hc_weights,
    make_residual,
    open_dev,
    oracle_read_write,
    pcc,
    trace_time,
)
from models.demos.blackhole.qwen4_35b_a3b.ttnn.fused import gr_read as grr
from models.demos.blackhole.qwen4_35b_a3b.ttnn.fused.gr_write import gr_write
from models.demos.blackhole.qwen4_35b_a3b.ttnn.hc_stock import HCOpts, HCStock, prepare_from

ap = argparse.ArgumentParser()
ap.add_argument("--out", required=True)
ap.add_argument("--wdtype", default="bf16")
ap.add_argument("--layers", default="0:attn,20:mlp,39:mlp")
ap.add_argument("--steps", type=int, default=3)
ap.add_argument("--secs", type=float, default=2.0)
ap.add_argument("--mem", default="dram", help="residual / block memory: dram | l1")
ap.add_argument("--no-stock", action="store_true")
args = ap.parse_args()
signal.signal(signal.SIGTERM, lambda *_: (_ for _ in ()).throw(SystemExit(143)))
dev = open_dev()
MC = {"dram": ttnn.DRAM_MEMORY_CONFIG, "l1": ttnn.L1_MEMORY_CONFIG}[args.mem]
STOCK_OPTS = {
    "bf8": dict(kbatch=True, wdtype="bf8", down_out_fp32=False, kb_bf16_part=True, mid_l1=True, readers=3, gamma_bf16=True, norm_sharded=True),
    "bf16": dict(kbatch=True, down_out_fp32=False, kb_bf16_part=True, mid_l1=True, readers=3, gamma_bf16=True, norm_sharded=True),
}  # fmt: skip


def up(R, mc):
    return ttnn.from_torch(
        R.reshape(1, 4, 32, 2048).contiguous(),
        dtype=ttnn.bfloat16,
        layout=ttnn.TILE_LAYOUT,
        device=dev,
        memory_config=mc,
    )


host = lambda t: ttnn.to_torch(t).float().reshape(4, 32, 2048)  # noqa: E731

for spec in args.layers.split(","):
    layer, kind = spec.split(":")
    ws = load_hc_weights(int(layer), kind)
    host_w = prepare_from(ws)
    state = grr.prepare(dev, host_w, args.wdtype)
    layout = grr.Layout(dev)
    hc = None if args.no_stock else HCStock(dev, host_w, HCOpts(**STOCK_OPTS[args.wdtype]))
    r = dict(layer=int(layer), block=kind, wdtype=args.wdtype, mem=args.mem)
    try:
        w = dict(oracle=1.0, stock=1.0)
        for step in range(args.steps):
            R = make_residual(1000 * int(layer) + 200 + step)
            oblock, _inj, _ = oracle_read_write(ws, R, torch.zeros(32, 2048).bfloat16())
            _b, _i, oout = oracle_read_write(ws, R, oblock.bfloat16())  # oracle write of the oracle block
            Rd = up(R, MC)
            blk, coef = grr.gr_read(Rd, state, layout=layout, block_memory=MC)
            got = host(gr_write(blk, Rd, coef, memory_config=MC))
            w["oracle"] = min(w["oracle"], pcc(got, oout))
            if hc is not None:
                Rs = ttnn.from_torch(
                    R.reshape(1, 4, 32, 2048), dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=dev, memory_config=hc.r_mc
                )  # fmt: skip
                sb, si = hc.read(Rs)
                w["stock"] = min(w["stock"], pcc(got, host(hc.write(sb, si, Rs))))
        r["pcc_new_residual"] = {k: round(v, 7) for k, v in w.items() if hc is not None or k == "oracle"}

        R0 = up(make_residual(7), MC)
        hold = dict(R=R0)

        def unit():  # dependent chain: each unit reads the previous unit's new residual
            blk, coef = grr.gr_read(hold["R"], state, layout=layout, block_memory=MC)
            new = gr_write(blk, hold["R"], coef, memory_config=MC)
            old, hold["R"] = hold["R"], new
            return (blk, coef, old if old is not R0 else None)

        r["fused_read_write"] = trace_time(dev, unit, secs=args.secs)
        hold["R"] = R0
        if hc is not None:
            Rs0 = ttnn.from_torch(
                make_residual(7).reshape(1, 4, 32, 2048), dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=dev,
                memory_config=hc.r_mc,
            )  # fmt: skip
            hs = dict(R=Rs0)

            def unit_stock():
                sb, si = hc.read(hs["R"])
                new = hc.write(sb, si, hs["R"])
                old, hs["R"] = hs["R"], new
                return (sb, si, old if old is not Rs0 else None)

            r["stock_read_write"] = trace_time(dev, unit_stock, secs=args.secs)
    except Exception as e:
        r["error"] = f"{type(e).__name__}: {str(e)[:900]}"
    line = json.dumps(r)
    print(line, flush=True)
    open(args.out, "a").write(line + "\n")
ttnn.close_mesh_device(dev)
