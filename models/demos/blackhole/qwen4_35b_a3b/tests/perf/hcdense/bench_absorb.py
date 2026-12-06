# SPDX-FileCopyrightText: Copyright (c) 2026 Tenstorrent AI ULC
# SPDX-License-Identifier: Apache-2.0
"""F-HC ABSORB gate on ONE chip (via chips.sh): the HC write folded into the next HC read (``gr_read(..., absorb=(reduced, coef_prev))``)
vs ``gr_write`` followed by ``gr_read`` on the new residual.  BIT gate (torch.equal on R', block, coef) on real layer weights (attn of
``--layer`` feeding its mlp read), 32 random rows and a B=4-like residual (rows >= 4 zero, reduced rows >= 4 zero); trace-replay time of the
two forms (one JSON line per case).  Lone smoke first: ``--steps 1 --no-perf``.  Env: QWEN4_HC_WDTYPE (default bf8)."""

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
    trace_time,
)
from models.demos.blackhole.qwen4_35b_a3b.ttnn.fused import gr_read as grr
from models.demos.blackhole.qwen4_35b_a3b.ttnn.fused.gr_write import gr_write
from models.demos.blackhole.qwen4_35b_a3b.ttnn.hc_stock import prepare_from

ap = argparse.ArgumentParser()
ap.add_argument("--out", default=None)
ap.add_argument("--wdtype", default=os.environ.get("QWEN4_HC_WDTYPE", "bf8"))
ap.add_argument("--layers", default="20,0,39")
ap.add_argument("--steps", type=int, default=3)
ap.add_argument(
    "--rows", default="32,4", help="live rows of the cases (rows beyond are zero in R and in the block output)"
)
ap.add_argument("--secs", type=float, default=2.0)
ap.add_argument("--no-perf", action="store_true")
ap.add_argument("--parts", action="store_true", help="perf: also time gr_read alone and gr_write alone")
ap.add_argument(
    "--save-pt",
    default=None,
    help="dir: save every case's outputs (absorbed and chain R'/block/coef + input hash) as .pt",
)
ap.add_argument(
    "--compare-pt",
    default=None,
    help="dir of a --save-pt run (the sim): torch.equal of this run's outputs vs the saved ones",
)
args = ap.parse_args()
signal.signal(signal.SIGTERM, lambda *_: (_ for _ in ()).throw(SystemExit(143)))
dev = open_dev()
DRAM = ttnn.DRAM_MEMORY_CONFIG
up = lambda t, shape: ttnn.from_torch(  # noqa: E731
    t.reshape(*shape).contiguous(), dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=dev, memory_config=DRAM
)
host = lambda t: ttnn.to_torch(t).float()  # noqa: E731
fo = open(args.out, "a") if args.out else None


def case_pt(layer, live, step, **t):
    """--save-pt / --compare-pt: one file per (layer, live rows, step); returns torch.equal of every saved tensor (None = not comparing)."""
    t = {k: v.bfloat16().contiguous() for k, v in t.items()}
    f = lambda d: os.path.join(d, f"L{layer}_r{live}_s{step}.pt")  # noqa: E731
    if args.save_pt:
        os.makedirs(args.save_pt, exist_ok=True)
        torch.save(t, f(args.save_pt))
    if args.compare_pt:
        ref = torch.load(f(args.compare_pt))
        return {k: torch.equal(v, ref[k]) for k, v in t.items()}
    return None


def emit(**r):
    s = json.dumps(r)
    print(s, flush=True)
    if fo:
        fo.write(s + "\n")
        fo.flush()


layout = grr.Layout(dev)
for layer in [int(x) for x in args.layers.split(",")]:
    sa = grr.prepare(dev, prepare_from(load_hc_weights(layer, "attn")), args.wdtype)
    sm = grr.prepare(dev, prepare_from(load_hc_weights(layer, "mlp")), args.wdtype)
    for live in [int(x) for x in args.rows.split(",")]:
        eq = dict(R=True, block=True, coef=True)
        vs_ref = {}
        for step in range(args.steps):
            g = torch.Generator().manual_seed(7000 + 100 * layer + step)
            R = make_residual(1000 * layer + step)
            red = (torch.randn(1, 1, 32, 2048, generator=g) * 3).bfloat16()
            if live < 32:
                R[:, live:] = 0
                red[:, :, live:] = 0
            Rd, redd = up(R, (1, 4, 32, 2048)), up(red, (1, 1, 32, 2048))
            _blk, coef = grr.gr_read(Rd, sa, layout=layout)
            R1 = gr_write(redd, Rd, coef, memory_config=DRAM)
            blk_ref, coef_ref = grr.gr_read(R1, sm, layout=layout)
            blk, coef2, R1b = grr.gr_read(Rd, sm, layout=layout, absorb=(redd, coef))
            eq["R"] &= torch.equal(host(R1), host(R1b))
            eq["block"] &= torch.equal(host(blk_ref), host(blk))
            eq["coef"] &= torch.equal(host(coef_ref), host(coef2))
            ih = (R.float().sum().item(), red.float().sum().item())
            e = case_pt(layer, live, step, R=host(R1b), block=host(blk), coef=host(coef2), R_chain=host(R1),
                        block_chain=host(blk_ref), coef_chain=host(coef_ref), in_sums=torch.tensor(ih))  # fmt: skip
            if e is not None:
                vs_ref[f"s{step}"] = e
        r = dict(layer=layer, live_rows=live, wdtype=args.wdtype, steps=args.steps, bit_equal=eq)
        if args.compare_pt:
            r["vs_saved_equal"] = all(all(v.values()) for v in vs_ref.values())
            r["vs_saved"] = vs_ref
        if not args.no_perf:
            _blk, coef = grr.gr_read(Rd, sa, layout=layout)
            kw = dict(reps=5, secs=args.secs, min_windows=6, replays=3)

            def chain():
                n = gr_write(redd, Rd, coef, memory_config=DRAM)
                return grr.gr_read(n, sm, layout=layout)

            def absorbed():
                return grr.gr_read(Rd, sm, layout=layout, absorb=(redd, coef))

            a, b = trace_time(dev, chain, **kw), trace_time(dev, absorbed, **kw)
            if (
                args.parts
            ):  # where the saving goes: gr_read alone, gr_write alone (the absorbed read minus the read alone = the cost of the absorbed work)
                rd = trace_time(dev, lambda: grr.gr_read(Rd, sm, layout=layout), **kw)
                wr = trace_time(dev, lambda: gr_write(redd, Rd, coef, memory_config=DRAM), **kw)
                r.update(read_alone_us=rd["median_us"], write_alone_us=wr["median_us"],
                         absorb_extra_us=round(b["median_us"] - rd["median_us"], 2))  # fmt: skip
            r.update(write_plus_read_us=a["median_us"], write_plus_read_min=a["min_us"], absorbed_us=b["median_us"], absorbed_min=b["min_us"],
                     saved_us=round(a["median_us"] - b["median_us"], 2), programs_removed=1,
                     ratio_vs_5p3=round((a["median_us"] - b["median_us"]) / 5.3, 2))  # fmt: skip
        emit(**r)
ttnn.close_mesh_device(dev)
