# SPDX-FileCopyrightText: Copyright (c) 2026 Tenstorrent AI ULC
# SPDX-License-Identifier: Apache-2.0
"""B2-HCDENSE part B bench (ONE chip, via chips.sh): per-chip TP4 dense decode projections, M=32, trace replay.
mode=shapes: each (K,N) x dtype x variant sweep (interleaved + DRAM-sharded single reader + 2/3-reader pipeline, core counts,
in0_block_w); mode=lm: LM-head 62080 columns in chunk plans. One JSON line per config: median/min us, GB/s on nominal and
streamed (bank-padded) bytes, % of bound at 455 / 500 GB/s, PCC vs torch fp32 (x_bf16 @ w)."""
import argparse
import json
import os
import signal

import torch

import ttnn
from models.demos.blackhole.qwen4_35b_a3b.tests.perf.hcdense.bench_util import open_dev, pcc, trace_time
from models.demos.blackhole.qwen4_35b_a3b.ttnn import dense_stock as ds
from models.demos.blackhole.qwen4_35b_a3b.ttnn.hcdense_consts import DENSE_SHAPES

PEAK_STOCK, PEAK_CUSTOM = (
    455.0,
    500.0,
)  # GB/s: coordinator 14:3xZ (b1/stock_sweep.jsonl pipe3 452-460), gpt_oss custom ~500
ap = argparse.ArgumentParser()
ap.add_argument("--out", required=True)
ap.add_argument("--mode", default="shapes")
ap.add_argument("--shapes", default=",".join(k for k in DENSE_SHAPES if k != "lm_head"))
ap.add_argument("--dtypes", default="bf8,bf4")
ap.add_argument("--variants", default="auto")  # auto | comma list | auto+ibw
ap.add_argument("--secs", type=float, default=0.8)
ap.add_argument("--ncap", type=int, default=32)
ap.add_argument("--plans", default="1x1940,4x485,5x388,10x194,5x256+3x220")  # lm chunk plans in tiles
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


def finish(meta, t, dev_out_torch, ref):
    nb, sb = meta["nominal_bytes"], meta["streamed_bytes"]
    med = t["median_us"]
    r = dict(meta)
    r.update(t)
    r["GBps_nominal"] = round(nb / med / 1e3, 1)
    r["GBps_nominal_at_min"] = round(nb / t["min_us"] / 1e3, 1)
    r["GBps_streamed"] = round(sb / med / 1e3, 1)
    r["pct_455"] = round(100 * (nb / PEAK_STOCK / 1e3) / med, 1)
    r["pct_500"] = round(100 * (nb / PEAK_CUSTOM / 1e3) / med, 1)
    r["bound_us_455"] = round(nb / PEAK_STOCK / 1e3, 2)
    r["pcc"] = round(pcc(dev_out_torch, ref), 6) if dev_out_torch is not None else None
    return r


def auto_variants(k, n, with_ibw=False):
    v = ["inter"]
    for nc in ds.valid_ncs(k, a.ncap):
        v += [f"sh1_{nc}", f"pipe2_{nc}", f"pipe3_{nc}"]
    return v


if a.mode == "shapes":
    for name in a.shapes.split(","):
        k, n = DENSE_SHAPES[name]
        g = torch.Generator().manual_seed(k * 7 + n)
        w_t = torch.randn(1, 1, k, n, generator=g) / k**0.5
        x_t = torch.randn(1, 1, 32, k, generator=g)
        for dn in a.dtypes.split(","):
            ref = (x_t.bfloat16().float() @ w_t.float()).reshape(32, n)
            variants = auto_variants(k, n) if a.variants.startswith("auto") else a.variants.split(",")
            done = {}
            ibw_pass = a.variants == "auto+ibw"
            queue = list(variants)
            while queue and not stop:
                var = queue.pop(0)
                w = x = None
                try:
                    fn, w, x, meta = ds.build(dev, x_t, w_t, dn, var)
                    meta["shape"] = name
                    out = fn()
                    o = ttnn.to_torch(out).float().reshape(-1, out.shape[-1])[:32, :n] if len(out.shape) else None
                    ttnn.deallocate(out)
                    t = trace_time(dev, fn, reps=20, secs=a.secs)
                    r = finish(meta, t, o, ref)
                    rec(ev="cfg", **r)
                    done[var] = r
                except Exception as e:
                    rec(
                        ev="cfg",
                        shape=name,
                        K=k,
                        N=n,
                        dtype=dn,
                        variant=var,
                        error=" | ".join(
                            l.strip() for l in str(e).splitlines() if l.strip() and not l.lstrip().startswith("---")
                        )[:400],
                    )
                for t_ in (w, x):
                    if t_ is not None:
                        ttnn.deallocate(t_)
                if not queue and ibw_pass:  # second pass: in0_block_w sweep on the top-3 DRAM-sharded configs
                    ibw_pass = False
                    top = sorted(
                        (r for v, r in done.items() if v != "inter" and r.get("pcc", 0) and r["pcc"] > 0.99),
                        key=lambda r: r["median_us"],
                    )[:3]
                    for r in top:
                        base = r["variant"].split("_")
                        for ibw in (1, 2, 4, 8, 16, 32):
                            if ibw != r["in0_block_w"]:
                                queue.append(f"{base[0]}_{base[1]}_{ibw}")
            if stop:
                break
        if stop:
            break

elif a.mode == "lm":
    k, n = DENSE_SHAPES["lm_head"]
    g = torch.Generator().manual_seed(5)
    w_t = torch.randn(1, 1, k, n, generator=g) / k**0.5
    x_t = torch.randn(1, 1, 32, k, generator=g)
    ref = (x_t.bfloat16().float() @ w_t.float()).reshape(32, n)
    for dn in a.dtypes.split(","):
        for plan in a.plans.split(","):
            chunks = []
            for part in plan.split("+"):
                c, t = part.split("x")
                chunks += [int(t) * 32] * int(c)
            if (
                sum(chunks) != n
            ):  # last chunk carries the remainder in tiles of the plan's sum mismatch (1940 tiles = 62080)
                rec(ev="cfg", plan=plan, error=f"plan sums to {sum(chunks)} != {n}")
                continue
            for var in a.variants.split(","):
                if stop:
                    break
                built, off = [], 0
                try:
                    for c in chunks:
                        fn, w, x, meta = ds.build(dev, x_t, w_t[..., off : off + c].contiguous(), dn, var)
                        built.append((fn, w, x, meta))
                        off += c

                    def chain():
                        outs = []
                        for fn, _, _, _ in built:
                            o_ = fn()
                            outs.append(ttnn.to_memory_config(o_, ttnn.DRAM_MEMORY_CONFIG))
                            ttnn.deallocate(o_)
                        return outs

                    outs = chain()
                    logits = torch.cat([ttnn.to_torch(o_).float().reshape(32, -1) for o_ in outs], dim=1)[:, :n]
                    for o_ in outs:
                        ttnn.deallocate(o_)
                    t = trace_time(dev, chain, reps=3, secs=a.secs)
                    meta = dict(
                        shape="lm_head",
                        K=k,
                        N=n,
                        dtype=dn,
                        variant=var,
                        plan=plan,
                        chunks=len(chunks),
                        nominal_bytes=ds.nominal_bytes(k, n, dn),
                        streamed_bytes=sum(m["streamed_bytes"] for *_, m in built),
                    )
                    rec(ev="cfg", **finish(meta, t, logits, ref))
                except Exception as e:
                    rec(
                        ev="cfg",
                        shape="lm_head",
                        dtype=dn,
                        plan=plan,
                        variant=var,
                        error=" | ".join(
                            l.strip() for l in str(e).splitlines() if l.strip() and not l.lstrip().startswith("---")
                        )[:400],
                    )
                for fn, w, x, _ in built:
                    ttnn.deallocate(w)
                    ttnn.deallocate(x)
rec(ev="done", terminated=stop)
ttnn.close_mesh_device(dev)
