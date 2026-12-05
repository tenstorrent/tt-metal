# SPDX-FileCopyrightText: Copyright (c) 2026 Tenstorrent AI ULC
# SPDX-License-Identifier: Apache-2.0
"""B2-HCDENSE part A bench (ONE chip, via chips.sh): HC read/write on a replicated residual, stock ops, trace replay.
Per variant: PCC vs reference.py oracle (>= 5 steps, varying residual / block output), us per read and per write (median/min
over windows), cumulative prefix times per stage, op count, weight bytes per read. One JSON line per variant."""
import argparse
import json
import os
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
from models.demos.blackhole.qwen4_35b_a3b.ttnn.hc_stock import READ_STAGES, HCOpts, HCStock, prepare_from

VARIANTS = {
    "p0": HCOpts(),
    "bf8": HCOpts(wdtype="bf8"),
    "bf16out": HCOpts(down_out_fp32=False),
    "midl1": HCOpts(mid_l1=True),
    "skipdram": HCOpts(skip_to_dram=True),
    "pipe3": HCOpts(readers=3),
    "pipe2": HCOpts(readers=2),
    "p1a": HCOpts(wdtype="bf8", down_out_fp32=False, mid_l1=True),
    "p1b": HCOpts(wdtype="bf8", down_out_fp32=False, mid_l1=True, skip_to_dram=True),
    "p1c": HCOpts(wdtype="bf8", down_out_fp32=False, mid_l1=True, skip_to_dram=True, readers=3),
    "p1d": HCOpts(wdtype="bf16", down_out_fp32=False, mid_l1=True, skip_to_dram=True, readers=3),
    "mixer": HCOpts(inject=False, up_nc=8),
    "mixer_p0": HCOpts(inject=False, up_nc=8),
    "mixer_p1": HCOpts(
        inject=False,
        up_nc=8,
        wdtype="bf8",
        down_out_fp32=False,
        mid_l1=True,
        readers=3,
        gamma_bf16=True,
        norm_sharded=True,
    ),
    "gbf16": HCOpts(gamma_bf16=True),
    "kb": HCOpts(kbatch=True),
    "kb_bf8": HCOpts(kbatch=True, wdtype="bf8"),
    "kb_bf16part": HCOpts(kbatch=True, kb_bf16_part=True, down_out_fp32=False),
    "kb_ibw16": HCOpts(kbatch=True, kb_ibw=16),
    "kb_ibw4": HCOpts(kbatch=True, kb_ibw=4),
    "kb_p1": HCOpts(
        kbatch=True, wdtype="bf8", down_out_fp32=False, kb_bf16_part=True, mid_l1=True, readers=3, gamma_bf16=True
    ),
    "kb_p1n": HCOpts(
        kbatch=True,
        wdtype="bf8",
        down_out_fp32=False,
        kb_bf16_part=True,
        mid_l1=True,
        readers=3,
        gamma_bf16=True,
        norm_sharded=True,
    ),
    "kb_p1n_f32g": HCOpts(
        kbatch=True, wdtype="bf8", down_out_fp32=False, kb_bf16_part=True, mid_l1=True, readers=3, norm_sharded=True
    ),
    "kb_p1n_bf16w": HCOpts(
        kbatch=True, down_out_fp32=False, kb_bf16_part=True, mid_l1=True, readers=3, gamma_bf16=True, norm_sharded=True
    ),
    "kb_p1n_fp32part": HCOpts(kbatch=True, wdtype="bf8", mid_l1=True, readers=3, gamma_bf16=True, norm_sharded=True),
    "p1n": HCOpts(wdtype="bf8", down_out_fp32=False, mid_l1=True, skip_to_dram=True, readers=3, norm_sharded=True),
    "kb_p1_bf16": HCOpts(kbatch=True, down_out_fp32=False, kb_bf16_part=True, mid_l1=True, readers=3, gamma_bf16=True),
}
for nc in (8, 16, 64):
    VARIANTS[f"dnc{nc}"] = HCOpts(down_nc=nc)
for nc in (1, 9):
    VARIANTS[f"unc{nc}"] = HCOpts(up_nc=nc)

ap = argparse.ArgumentParser()
ap.add_argument("--out", required=True)
ap.add_argument("--variants", default="p0")
ap.add_argument("--layer", type=int, default=20)
ap.add_argument("--block", default="mlp")
ap.add_argument("--steps", type=int, default=5)
ap.add_argument("--secs", type=float, default=1.5)
ap.add_argument("--no-prefix", action="store_true")
ap.add_argument("--extra-pcc", action="store_true", help="also PCC layers 0 attn / 39 mlp / mixer with this variant")
a = ap.parse_args()
stop = False
signal.signal(signal.SIGTERM, lambda *_: globals().__setitem__("stop", True))
fo = open(a.out, "a")


def rec(**k):
    s = json.dumps(k)
    print(s, flush=True)
    fo.write(s + "\n")
    fo.flush()


dev = open_dev()
rec(ev="open", visible=os.environ.get("TT_VISIBLE_DEVICES"), args=vars(a))


def to_dev(t, dtype=ttnn.bfloat16, mc=ttnn.DRAM_MEMORY_CONFIG):
    return ttnn.from_torch(t, dtype=dtype, layout=ttnn.TILE_LAYOUT, device=dev, memory_config=mc)


def check_pcc(hc: HCStock, ws, steps, tag):
    """Read -> write on the device vs oracle: block_input, injection-applied residual, per step (varying R and y)."""
    res = []
    for s in range(steps):
        R4 = make_residual(1000 * s + 7 + len(tag))
        y = (torch.randn(32, 2048) * (0.5 + s)).bfloat16()
        Rd = to_dev(R4.reshape(1, 4, 32, 2048), mc=hc.r_mc)
        block, inj = hc.read(Rd)
        ref_block, ref_inj, ref_out = oracle_read_write(ws, R4, y)
        b = ttnn.to_torch(block).float().reshape(32, 2048)
        r = dict(step=s, pcc_block=round(pcc(b, ref_block), 6))
        if inj is not None:
            yd = to_dev(y.reshape(1, 1, 32, 2048), mc=hc.mid)
            out = hc.write(yd, inj, Rd)
            o = ttnn.to_torch(out).float().reshape(4, 32, 2048)
            r["pcc_out"] = round(pcc(o, ref_out), 6)
            r["pcc_inj"] = round(pcc(ttnn.to_torch(inj).float().reshape(32, 4), ref_inj), 6)
            ttnn.deallocate(out)
            ttnn.deallocate(yd)
            ttnn.deallocate(inj)
        ttnn.deallocate(block)
        ttnn.deallocate(Rd)
        res.append(r)
    return res


for name in a.variants.split(","):
    if stop:
        break
    o = VARIANTS[name]
    try:
        blk = "mixer" if not o.inject else a.block
        ws = load_hc_weights(a.layer, blk)
        hc = HCStock(dev, prepare_from(ws), o)
        base = dict(
            ev="variant",
            name=name,
            opts=o.__dict__,
            layer=a.layer,
            block=blk,
            bytes_logical_read=hc.bytes_logical,
            bytes_streamed_read=hc.bytes_streamed,
        )
        pr = check_pcc(hc, ws, a.steps, name)
        rec(
            **base,
            ev2="pcc",
            pcc=pr,
            pcc_min_block=min(p["pcc_block"] for p in pr),
            pcc_min_out=min((p.get("pcc_out", 1.0) for p in pr), default=None),
        )
        if a.extra_pcc and o.inject:
            for l, b in [(0, "attn"), (39, "mlp")]:
                ws2 = load_hc_weights(l, b)
                hc2 = HCStock(dev, prepare_from(ws2), o)
                pr2 = check_pcc(hc2, ws2, a.steps, name + b)
                rec(
                    **base,
                    ev2="pcc_extra",
                    xlayer=l,
                    xblock=b,
                    pcc_min_block=min(p["pcc_block"] for p in pr2),
                    pcc_min_out=min(p["pcc_out"] for p in pr2),
                )
                hc2.deallocate()
        # timing
        R4 = make_residual(3)
        Rd = to_dev(R4.reshape(1, 4, 32, 2048), mc=hc.r_mc)
        t_read = trace_time(dev, lambda: hc.read(Rd), reps=10, secs=a.secs)
        rec(**base, ev2="time_read", **t_read)
        if o.inject:
            blk_t, inj_t = hc.read(Rd)
            t_write = trace_time(dev, lambda: hc.write(blk_t, inj_t, Rd), reps=10, secs=a.secs)
            rec(**base, ev2="time_write", **t_write)
            wp, prev = [], 0.0
            for k, nm in ((1, "permute(inj)"), (2, "multiply(block, coef)"), (3, "add(R, update)")):
                t = trace_time(dev, lambda k=k: hc.write(blk_t, inj_t, Rd, upto=k), reps=10, secs=0.5, min_windows=5)
                wp.append(dict(upto=k, stage=nm, cum_us=t["median_us"], delta_us=round(t["median_us"] - prev, 2)))
                prev = t["median_us"]
            rec(**base, ev2="write_prefix", rows=wp)
            ttnn.deallocate(blk_t)
            ttnn.deallocate(inj_t)
        if not a.no_prefix:
            prev, rows = 0.0, []
            for k in sorted(READ_STAGES):
                if k in (6,) or (not o.inject and k == 7):
                    continue
                t = trace_time(dev, lambda k=k: hc.read(Rd, upto=k), reps=10, secs=0.6, min_windows=5)
                rows.append(
                    dict(upto=k, stage=READ_STAGES[k], cum_us=t["median_us"], delta_us=round(t["median_us"] - prev, 2))
                )
                prev = t["median_us"]
            rec(**base, ev2="prefix", rows=rows)
        ttnn.deallocate(Rd)
        hc.deallocate()
    except Exception as e:
        rec(ev="variant", name=name, error=" | ".join(l.strip() for l in str(e).splitlines() if l.strip())[:600])
rec(ev="done", terminated=stop)
ttnn.close_mesh_device(dev)
