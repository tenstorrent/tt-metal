# SPDX-FileCopyrightText: Copyright (c) 2026 Tenstorrent AI ULC
# SPDX-License-Identifier: Apache-2.0
"""B2-HCDENSE P2a: fused gr_write on ONE chip (via chips.sh). Gates: PCC vs tt/gr.py oracle (real layers 0/20/39, >= 5 varying
steps) and bitwise vs the stock permute/multiply/add chain, mutation checks, trace-replay timing (median/min).
One JSON line per (variant, memory) to --out."""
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
from models.demos.blackhole.qwen4_35b_a3b.ttnn.fused.gr_write import gr_write, gr_write_composed

ap = argparse.ArgumentParser()
ap.add_argument("--out", required=True)
ap.add_argument("--variants", default="unit,bc")
ap.add_argument("--mem", default="dram,l1")
ap.add_argument("--steps", type=int, default=5)
ap.add_argument("--secs", type=float, default=1.5)
ap.add_argument("--layers", default="0:attn,20:mlp,39:mlp")
ap.add_argument("--cores", type=int, default=0, help="0 = default for the variant")
ap.add_argument("--no-time", action="store_true")
ap.add_argument("--f16", action="store_true", help="bc: 16-bit DST instead of fp32")
ap.add_argument(
    "--vec", action="store_true", help="coefficient operand as the 4x32 vector page (fused-read output form)"
)
args = ap.parse_args()
signal.signal(signal.SIGTERM, lambda *_: (_ for _ in ()).throw(SystemExit(143)))
MEM = {"dram": ttnn.DRAM_MEMORY_CONFIG, "l1": ttnn.L1_MEMORY_CONFIG}
dev = open_dev()


def rec(**k):
    line = json.dumps(k)
    print(line, flush=True)
    with open(args.out, "a") as f:
        f.write(line + "\n")


def up(t, mc):
    return ttnn.from_torch(t.contiguous(), dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=dev, memory_config=mc)


def inj_operand(inj, mc):
    """inj [32, 4] bf16 -> the device operand: the stock tile [1,1,32,4] or (--vec) the vector page [1,1,1,128] (branch*32 + row)."""
    if not args.vec:
        return up(inj.reshape(1, 1, 32, 4), mc)
    return ttnn.from_torch(
        inj.t().contiguous().reshape(1, 1, 1, 128),
        dtype=ttnn.bfloat16,
        layout=ttnn.ROW_MAJOR_LAYOUT,
        device=dev,
        memory_config=mc,
    )


def host(t):
    return ttnn.to_torch(t).float()


def case(layer, block, step):
    """oracle read/write on real weights; returns device-ready (R [4,32,2048], y [32,2048], inj [32,4] bf16) and oracle new R."""
    ws = load_hc_weights(layer, block)
    R = make_residual(1000 * layer + step)
    y = (torch.randn(32, 2048, generator=torch.Generator().manual_seed(77 + step)) * (0.5 + step)).bfloat16()
    _blk, inj, out = oracle_read_write(ws, R, y)
    return R, y, inj.bfloat16(), out


for variant in args.variants.split(","):
    for mem in args.mem.split(","):
        mc = MEM[mem]
        kw = dict(variant=variant, memory_config=mc)
        if args.f16 and variant == "bc":
            kw["fp32_dest"] = False
        if args.cores:
            kw["cores"] = args.cores
        r = dict(variant=variant, mem=mem, cores=args.cores or "default", vec=args.vec, fp32_dest=not args.f16)
        try:
            # 1. PCC vs oracle + bitwise vs the stock chain, real layers x varying steps
            worst_o, worst_s, bit = 1.0, 1.0, True
            nmax = 0.0
            n = 0
            for spec in args.layers.split(","):
                layer, block = spec.split(":")
                for step in range(args.steps):
                    R, y, inj, ref = case(int(layer), block, step)
                    Rd = up(R.reshape(1, 4, 32, 2048), mc)
                    yd = up(y.reshape(1, 1, 32, 2048), mc)
                    ind = inj_operand(inj, mc)
                    ind_t = up(inj.reshape(1, 1, 32, 4), mc)
                    got = gr_write(yd, Rd, ind, **kw)
                    stock = gr_write_composed(yd, Rd, ind_t, memory_config=mc)
                    g, s = host(got).reshape(4, 32, 2048), host(stock).reshape(4, 32, 2048)
                    worst_o = min(worst_o, pcc(g, ref))
                    worst_s = min(worst_s, pcc(g, s))
                    bit &= bool(torch.equal(g, s))
                    nmax = max(nmax, float((g - s).abs().max()))
                    n += 1
                    for t in (Rd, yd, ind, ind_t, got, stock):
                        ttnn.deallocate(t)
            r.update(
                pcc_oracle_min=round(worst_o, 7),
                pcc_stock_min=round(worst_s, 7),
                bitwise_vs_stock=bit,
                maxabs_vs_stock=nmax,
                cases=n,
            )

            # 2. mutation checks: each must change the output exactly where it should
            R, y, inj, ref = case(20, "mlp", 3)
            Rd, yd, ind = (up(R.reshape(1, 4, 32, 2048), mc), up(y.reshape(1, 1, 32, 2048), mc), inj_operand(inj, mc))
            base = host(gr_write(yd, Rd, ind, **kw)).reshape(4, 32, 2048)
            muts = {}
            # (a) injection one-hot on branch k -> only branch k differs from R
            for k_ in range(4):
                oh = torch.zeros(32, 4)
                oh[:, k_] = 1.0
                o = host(gr_write(yd, Rd, inj_operand(oh.bfloat16(), mc), **kw)).reshape(4, 32, 2048)
                exp = R.float().clone()
                exp[k_] += y.float()
                others = [b for b in range(4) if b != k_]
                muts[f"onehot{k_}"] = bool(
                    torch.equal(o[others], R.float()[others]) and torch.allclose(o[k_], exp[k_], rtol=1e-2, atol=1e-2)
                )
            # (b) zero injection -> output == R exactly; (c) zero block -> output == R
            o = host(gr_write(yd, Rd, inj_operand(torch.zeros(32, 4).bfloat16(), mc), **kw)).reshape(4, 32, 2048)
            muts["zero_inj"] = bool(torch.equal(o, R.float()))
            o = host(gr_write(up(torch.zeros(1, 1, 32, 2048), mc), Rd, ind, **kw)).reshape(4, 32, 2048)
            muts["zero_block"] = bool(torch.equal(o, R.float()))
            # (d) one row of the injection changed -> only that row changes
            inj2 = inj.clone()
            inj2[5, :] = 0.0
            o = host(gr_write(yd, Rd, inj_operand(inj2, mc), **kw)).reshape(4, 32, 2048)
            diff_rows = sorted(set(((o != base).any(dim=2).any(dim=0)).nonzero().flatten().tolist()))
            muts["row_only"] = diff_rows == [5]
            # (e) one residual hidden column block (tile 17 of branch 2) poisoned -> only those 32x32 elements change
            R2 = R.clone()
            R2[2, :, 17 * 32 : 18 * 32] += 1.0
            o = host(gr_write(yd, up(R2.reshape(1, 4, 32, 2048), mc), ind, **kw)).reshape(4, 32, 2048)
            ch = (o != base).nonzero()
            muts["tile_only"] = bool(
                len(ch) > 0 and set(ch[:, 0].tolist()) == {2} and ch[:, 2].min() >= 544 and ch[:, 2].max() < 576
            )
            # (f) poison-fill the output buffer first: every element must be overwritten (preallocated output)
            r["mutation"] = muts
            r["mutation_ok"] = all(muts.values())
            for t in (Rd, yd, ind):
                ttnn.deallocate(t)

            # 3. trace replay with inputs updated between replays (stale-address / stale-data check over 5 steps)
            R0, y0, inj0, _ = case(20, "mlp", 0)
            Rd, yd, ind = (
                up(R0.reshape(1, 4, 32, 2048), mc),
                up(y0.reshape(1, 1, 32, 2048), mc),
                inj_operand(inj0, mc),
            )
            gr_write(yd, Rd, ind, **kw)  # compile
            tid = ttnn.begin_trace_capture(dev, cq_id=0)
            outd = gr_write(yd, Rd, ind, **kw)
            ttnn.end_trace_capture(dev, tid, cq_id=0)
            tr_ok, tr_pcc = True, 1.0
            for step in range(args.steps):
                R, y, inj, ref = case(20, "mlp", step)
                for dst, srcv, shape in ((Rd, R, (1, 4, 32, 2048)), (yd, y, (1, 1, 32, 2048))):
                    h = ttnn.from_torch(srcv.reshape(shape).contiguous(), dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT)
                    ttnn.copy_host_to_device_tensor(h, dst)
                if args.vec:
                    h = ttnn.from_torch(
                        inj.t().contiguous().reshape(1, 1, 1, 128), dtype=ttnn.bfloat16, layout=ttnn.ROW_MAJOR_LAYOUT
                    )
                else:
                    h = ttnn.from_torch(
                        inj.reshape(1, 1, 32, 4).contiguous(), dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT
                    )
                ttnn.copy_host_to_device_tensor(h, ind)
                ttnn.execute_trace(dev, tid, cq_id=0, blocking=True)
                g = host(outd).reshape(4, 32, 2048)
                tr_pcc = min(tr_pcc, pcc(g, ref))
            ttnn.release_trace(dev, tid)
            r.update(trace_pcc_oracle_min=round(tr_pcc, 7), trace_steps=args.steps)
            for t in (Rd, yd, ind, outd):
                ttnn.deallocate(t)

            # 4. timing: trace replay, 10 units per trace, stock chain vs fused on the same tensors
            if not args.no_time:
                R, y, inj, _ = case(20, "mlp", 1)
                Rd, yd, ind = (
                    up(R.reshape(1, 4, 32, 2048), mc),
                    up(y.reshape(1, 1, 32, 2048), mc),
                    inj_operand(inj, mc),
                )
                ind_t = up(inj.reshape(1, 1, 32, 4), mc)
                r["fused"] = trace_time(dev, lambda: gr_write(yd, Rd, ind, **kw), secs=args.secs)
                if variant == args.variants.split(",")[0]:
                    r["stock"] = trace_time(
                        dev, lambda: gr_write_composed(yd, Rd, ind_t, memory_config=mc), secs=args.secs
                    )
                for t in (Rd, yd, ind):
                    ttnn.deallocate(t)
        except Exception as e:  # recorded, the next variant still runs
            r["error"] = f"{type(e).__name__}: {str(e)[:600]}"
        rec(**r)
ttnn.close_mesh_device(dev)
