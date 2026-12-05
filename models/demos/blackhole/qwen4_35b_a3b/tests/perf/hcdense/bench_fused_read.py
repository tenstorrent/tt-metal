# SPDX-FileCopyrightText: Copyright (c) 2026 Tenstorrent AI ULC
# SPDX-License-Identifier: Apache-2.0
"""B2-HCDENSE P2b: fused gr_read (ONE program, no CCL) on ONE chip (via chips.sh).  Per real layer: PCC of the block and the
coefficient vector vs the tt/gr.py oracle, vs the best stock chain (HCStock, same weights) and vs a torch emulation of the device
rounding order, over --steps varying residuals; mutation checks (each must move the output exactly where it should); trace
replay with the inputs overwritten between replays; trace-replay timing (median / min) next to the stock chain.  One JSON line
per layer to --out."""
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
from models.demos.blackhole.qwen4_35b_a3b.ttnn.hc_stock import HCOpts, HCStock, prepare_from

ap = argparse.ArgumentParser()
ap.add_argument("--out", required=True)
ap.add_argument("--wdtype", default="bf16")
ap.add_argument("--layers", default="0:attn,20:mlp,39:mlp")
ap.add_argument("--steps", type=int, default=5)
ap.add_argument("--secs", type=float, default=1.5)
ap.add_argument("--no-time", action="store_true")
ap.add_argument("--no-check", action="store_true", help="timing only (first layer)")
ap.add_argument("--stock", action="store_true", help="also check against + time the best stock chain")
ap.add_argument("--sigmoid-mode", type=int, default=2, help="0 exact fp32, 1 fast approx, 2 exact bf16-precision")
ap.add_argument("--up-delay-us", type=float, default=None)
ap.add_argument("--bank-noc", default="none", help="0 | 1 | none: worker placement by DRAM bank")
ap.add_argument("--weights-noc", type=int, default=1)
ap.add_argument("--part-chunk", type=int, default=8)
ap.add_argument("--up-depth", type=int, default=1)
ap.add_argument("--down-depth", type=int, default=1)
ap.add_argument("--gate-pipe", type=int, default=-1, help="-1 auto (bf16), 0 off, 1 on")
ap.add_argument("--mem", default="dram", help="residual memory: dram | l1")
ap.add_argument("--block-mem", default="dram", help="block output memory: dram | l1")
args = ap.parse_args()
KW = dict(
    sigmoid_mode=args.sigmoid_mode,
    up_delay_us=args.up_delay_us,
    weights_noc=args.weights_noc,
    part_chunk=args.part_chunk,
    gate_pipe=None if args.gate_pipe < 0 else bool(args.gate_pipe),
    up_depth=args.up_depth,
    down_depth=args.down_depth,
)
signal.signal(signal.SIGTERM, lambda *_: (_ for _ in ()).throw(SystemExit(143)))
dev = open_dev()
MEM = {"dram": ttnn.DRAM_MEMORY_CONFIG, "l1": ttnn.L1_MEMORY_CONFIG}
MC, BMC = MEM[args.mem], MEM[args.block_mem]


def rec(**k):
    line = json.dumps(k)
    print(line, flush=True)
    with open(args.out, "a") as f:
        f.write(line + "\n")


def up(R):
    return ttnn.from_torch(
        R.reshape(1, 4, 32, 2048).contiguous(),
        dtype=ttnn.bfloat16,
        layout=ttnn.TILE_LAYOUT,
        device=dev,
        memory_config=MC,
    )


def host_tile(R):
    return ttnn.from_torch(R.reshape(1, 4, 32, 2048).contiguous(), dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT)


def torch_ref(host_w, R):
    """R [4, 32, 2048] bf16 -> the read's block in the device's rounding order (fp32 math, bf16 at the tile boundaries)."""
    x = R.float()
    r = torch.rsqrt((x * x).mean(-1, keepdim=True) + 1e-6)
    unit = (x * r).bfloat16().float()
    gamma = host_w["norm_scale"].reshape(4, 1, 2048).bfloat16().float()
    nws = (unit * gamma).bfloat16().float()  # [4, 32, 2048]
    p = nws.permute(1, 0, 2).reshape(32, 8192) @ host_w["down_inject"].reshape(8192, -1).float()
    lr = torch.nn.functional.silu(p).bfloat16().float()
    inj = (2 * torch.sigmoid(p[:, 256:260])).bfloat16().float()
    up_w = host_w["up"].reshape(-1, 8192).float()[:256]
    gate = torch.sigmoid((lr[:, :256] @ up_w).bfloat16().float().reshape(32, 4, 2048))
    return (gate.bfloat16().float() * nws.permute(1, 0, 2)).sum(1), inj


def host(t):
    return ttnn.to_torch(t).float()


def run(Rd, state, layout):
    blk, coef = grr.gr_read(Rd, state, layout=layout, block_memory=BMC, **KW)
    return host(blk).reshape(32, 2048), host(coef).reshape(4, 32)  # coef[b, row]


STOCK_OPTS = {
    "bf8": dict(kbatch=True, wdtype="bf8", down_out_fp32=False, kb_bf16_part=True, mid_l1=True, readers=3, gamma_bf16=True, norm_sharded=True),
    "bf16": dict(kbatch=True, down_out_fp32=False, kb_bf16_part=True, mid_l1=True, readers=3, gamma_bf16=True, norm_sharded=True),
}  # fmt: skip

for spec in args.layers.split(","):
    layer, kind = spec.split(":")
    ws = load_hc_weights(int(layer), kind)
    host_w = prepare_from(ws)
    state = grr.prepare(dev, host_w, args.wdtype)
    layout = grr.Layout(dev, None if args.bank_noc == "none" else int(args.bank_noc))
    hc = HCStock(dev, host_w, HCOpts(**STOCK_OPTS[args.wdtype])) if args.stock else None
    r = dict(layer=int(layer), block=kind, wdtype=args.wdtype, mem=args.mem, block_mem=args.block_mem)
    try:
        if not args.no_check:
            # 1. PCC over varying steps: oracle, torch emulation, stock chain; plus exact determinism
            w = dict(block_oracle=1.0, coef_oracle=1.0, block_torch=1.0, block_stock=1.0, coef_stock=1.0)
            det, nan = True, False
            for step in range(args.steps):
                R = make_residual(1000 * int(layer) + step)
                oblock, oinj, _ = oracle_read_write(ws, R, torch.zeros(32, 2048).bfloat16())
                tblock, _ = torch_ref(host_w, R)
                Rd = up(R)
                got, cv = run(Rd, state, layout)
                got2, cv2 = run(Rd, state, layout)
                det &= bool(torch.equal(got, got2) and torch.equal(cv, cv2))
                nan |= bool(torch.isnan(got).any() or torch.isnan(cv).any())
                w["block_oracle"] = min(w["block_oracle"], pcc(got, oblock))
                w["coef_oracle"] = min(w["coef_oracle"], pcc(cv, oinj.t()))
                w["block_torch"] = min(w["block_torch"], pcc(got, tblock))
                if hc is not None:
                    Rs = ttnn.from_torch(
                        R.reshape(1, 4, 32, 2048), dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=dev,
                        memory_config=hc.r_mc,
                    )  # fmt: skip
                    sb, si = hc.read(Rs)
                    w["block_stock"] = min(w["block_stock"], pcc(got, host(sb).reshape(32, 2048)))
                    w["coef_stock"] = min(w["coef_stock"], pcc(cv, host(si).reshape(32, 4).t()))
                    for t in (Rs, sb, si):
                        ttnn.deallocate(t)
                ttnn.deallocate(Rd)
            r["pcc"] = {k: round(v, 7) for k, v in w.items() if hc is not None or "stock" not in k}
            r["deterministic"], r["nan"], r["steps"] = det, nan, args.steps

            # 2. mutation checks against the oracle on the mutated residual; row independence is checked exactly
            R = make_residual(1000 * int(layer) + 3)
            base_got, base_cv = run(up(R), state, layout)
            muts = {}

            def check(name, Rm, lo=0.9995):
                oblock, oinj, _ = oracle_read_write(ws, Rm, torch.zeros(32, 2048).bfloat16())
                g, c = run(up(Rm), state, layout)
                muts[name] = dict(
                    block=round(pcc(g, oblock), 6),
                    coef=round(pcc(c, oinj.t()), 6),
                    moved=bool(not torch.equal(g, base_got)),
                    ok=bool(pcc(g, oblock) > lo and pcc(c, oinj.t()) > lo),
                )
                return g, c

            Rm = R.clone()
            Rm[2] = 0
            check("zero_branch2", Rm)
            check("scale_x8", (R.float() * 8).bfloat16())
            Rm = R.clone()
            Rm[3, :, 17 * 32 : 18 * 32] += 6.0
            check("poison_tile_b3_c17", Rm)
            Rm = R.clone()
            Rm[1, 5, :] = torch.randn(2048).bfloat16() * 3
            g, c = check("row5_b1", Rm)
            rows_changed = sorted(set((g != base_got).any(dim=1).nonzero().flatten().tolist()))
            coef_changed = sorted(set((c != base_cv).any(dim=0).nonzero().flatten().tolist()))
            muts["row5_b1"]["only_row5"] = bool(rows_changed == [5] and coef_changed == [5])
            muts["row5_b1"]["ok"] &= muts["row5_b1"]["only_row5"]
            r["mutation"] = muts
            r["mutation_ok"] = all(m["ok"] for m in muts.values())

            # 3. trace replay with the input overwritten between replays (stale-address / stale-data check)
            R0 = make_residual(1000 * int(layer))
            Rd = up(R0)
            grr.gr_read(Rd, state, layout=layout, block_memory=BMC, **KW)  # compile
            tid = ttnn.begin_trace_capture(dev, cq_id=0)
            tblk, tcoef = grr.gr_read(Rd, state, layout=layout, block_memory=BMC, **KW)
            ttnn.end_trace_capture(dev, tid, cq_id=0)
            worst_b, worst_c = 1.0, 1.0
            for step in range(args.steps):
                R = make_residual(1000 * int(layer) + 50 + step)
                ttnn.copy_host_to_device_tensor(host_tile(R), Rd)
                ttnn.execute_trace(dev, tid, cq_id=0, blocking=True)
                oblock, oinj, _ = oracle_read_write(ws, R, torch.zeros(32, 2048).bfloat16())
                worst_b = min(worst_b, pcc(host(tblk).reshape(32, 2048), oblock))
                worst_c = min(worst_c, pcc(host(tcoef).reshape(4, 32), oinj.t()))
            ttnn.release_trace(dev, tid)
            r["trace_pcc"] = dict(block=round(worst_b, 7), coef=round(worst_c, 7), steps=args.steps)
            ttnn.deallocate(Rd)

        # 4. timing: trace replay, fused vs the best stock chain
        if not args.no_time:
            R = make_residual(7)
            Rd = up(R)
            r["fused"] = trace_time(
                dev, lambda: grr.gr_read(Rd, state, layout=layout, block_memory=BMC, **KW), secs=args.secs
            )
            if hc is not None:
                Rs = ttnn.from_torch(
                    R.reshape(1, 4, 32, 2048), dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=dev,
                    memory_config=hc.r_mc,
                )  # fmt: skip
                r["stock"] = trace_time(dev, lambda: hc.read(Rs), secs=args.secs)
    except Exception as e:  # recorded; the process still closes the device
        r["error"] = f"{type(e).__name__}: {str(e)[:900]}"
    rec(**r)
    if args.no_check:
        break
ttnn.close_mesh_device(dev)
