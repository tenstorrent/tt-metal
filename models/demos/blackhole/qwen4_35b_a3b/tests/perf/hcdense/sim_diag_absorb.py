# SPDX-FileCopyrightText: Copyright (c) 2026 Tenstorrent AI ULC
# SPDX-License-Identifier: Apache-2.0
"""F-HC ABSORB diagnosis on ONE device (simulator or chip): (a) CONTROL = the non-absorbed chain gr_read(attn) -> gr_write -> gr_read(mlp) against the torch
oracle (tt/gr.py) with the real HC weights, PCC / max abs diff per output; (b) the absorbed read against that chain, per output: elements differing, max abs diff,
PCC and WHERE (branch, tile column, row) the differences sit.  Run on the simulator as
    PYTHONPATH=<worktree> bin/sim.sh run b2-hcdense -t 600 -- python sim_diag_absorb.py --layer 20 --rows 32 [--out X.jsonl]
"""
import argparse
import json
import os

import torch

import ttnn
from models.demos.blackhole.qwen4_35b_a3b.tests.perf.hcdense.bench_util import (
    load_hc_weights,
    make_residual,
    open_dev,
    oracle_read_write,
    pcc,
)
from models.demos.blackhole.qwen4_35b_a3b.ttnn.fused import gr_read as grr
from models.demos.blackhole.qwen4_35b_a3b.ttnn.fused.gr_write import gr_write
from models.demos.blackhole.qwen4_35b_a3b.ttnn.hc_stock import prepare_from

ap = argparse.ArgumentParser()
ap.add_argument("--layer", type=int, default=20)
ap.add_argument(
    "--rows", type=int, default=32, help="live rows (rows beyond are zero in R and in the all-reduced block)"
)
ap.add_argument("--wdtype", default=os.environ.get("QWEN4_HC_WDTYPE", "bf8"))
ap.add_argument("--seed", type=int, default=1)
ap.add_argument("--out", default=None)
args = ap.parse_args()
dev = open_dev()
DRAM = ttnn.DRAM_MEMORY_CONFIG
up = lambda t, shape: ttnn.from_torch(  # noqa: E731
    t.reshape(*shape).contiguous(), dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=dev, memory_config=DRAM
)
host = lambda t: ttnn.to_torch(t).float()  # noqa: E731
fo = open(args.out, "a") if args.out else None


def emit(**r):
    s = json.dumps(r)
    print(s, flush=True)
    if fo:
        fo.write(s + "\n")
        fo.flush()


def stats(a, b):
    a, b = a.float(), b.float()
    d = (a - b).abs()
    return dict(
        n=a.numel(),
        n_diff=int((a != b).sum()),
        max_abs=float(d.max()),
        max_ref=float(b.abs().max()),
        pcc=round(pcc(a, b), 6),
    )


def where(a, b, shape):
    """tile-granular location of the differing elements of two equally shaped tensors viewed as [lead, rows, cols]."""
    m = (a.float() != b.float()).reshape(shape)
    lead, rows, cols = shape
    per_lead = [int(m[i].sum()) for i in range(lead)]
    per_tile = m.reshape(lead, rows, cols // 32, 32).sum((1, 3))  # [lead, tiles]
    bad = [(i, int(t), int(per_tile[i, t])) for i in range(lead) for t in range(cols // 32) if per_tile[i, t]]
    per_row = [int(m[:, r].sum()) for r in range(rows)]
    return dict(
        per_lead=per_lead,
        bad_tiles=bad[:12],
        n_bad_tiles=len(bad),
        rows_with_diff=[r for r, c in enumerate(per_row) if c][:32],
    )


layout = grr.Layout(dev)
ws_a, ws_m = load_hc_weights(args.layer, "attn"), load_hc_weights(args.layer, "mlp")
sa, sm = grr.prepare(dev, prepare_from(ws_a), args.wdtype), grr.prepare(dev, prepare_from(ws_m), args.wdtype)
live = args.rows
g = torch.Generator().manual_seed(7000 + args.seed)
R = make_residual(1000 + args.seed)
red = (torch.randn(1, 1, 32, 2048, generator=g) * 3).bfloat16()
if live < 32:
    R[:, live:] = 0
    red[:, :, live:] = 0
Rd, redd = up(R, (1, 4, 32, 2048)), up(red, (1, 1, 32, 2048))

# ---- (a) control: the plain chain vs the torch oracle
blk0, coef0 = grr.gr_read(Rd, sa, layout=layout)
R1 = gr_write(redd, Rd, coef0, memory_config=DRAM)
blk1, coef1 = grr.gr_read(R1, sm, layout=layout)
b0_o, inj0_o, R1_o = oracle_read_write(ws_a, R, red.reshape(32, 2048))
b1_o, inj1_o, _ = oracle_read_write(ws_m, R1_o.bfloat16(), red.reshape(32, 2048))
c0 = host(coef0).reshape(4, 32).t()  # [rows, 4]  (coef element branch * 32 + row)
c1 = host(coef1).reshape(4, 32).t()
emit(ev="control", layer=args.layer, live=live, wdtype=args.wdtype,
     read_attn_block=stats(host(blk0).reshape(32, 2048)[:live], b0_o[:live]), read_attn_coef=stats(c0[:live], inj0_o[:live]),
     write_R=stats(host(R1).reshape(4, 32, 2048)[:, :live], R1_o[:, :live]),
     read_mlp_block=stats(host(blk1).reshape(32, 2048)[:live], b1_o[:live]), read_mlp_coef=stats(c1[:live], inj1_o[:live]))  # fmt: skip

# ---- (b) the absorbed read vs the chain (same inputs): where do they differ?
blk1a, coef1a, R1a = grr.gr_read(Rd, sm, layout=layout, absorb=(redd, coef0))
Rh, Rah = host(R1).reshape(4, 32, 2048), host(R1a).reshape(4, 32, 2048)
bh, bah = host(blk1).reshape(1, 32, 2048), host(blk1a).reshape(1, 32, 2048)
ch, cah = host(coef1).reshape(4, 32), host(coef1a).reshape(4, 32)
emit(ev="absorbed_vs_chain", layer=args.layer, live=live,
     R=dict(**stats(Rah, Rh), **where(Rah, Rh, (4, 32, 2048))),
     block=dict(**stats(bah, bh), **where(bah, bh, (1, 32, 2048))),
     coef=dict(**stats(cah, ch), rows_with_diff=[r for r in range(32) if (cah[:, r] != ch[:, r]).any()]),
     absorbed_vs_oracle_R=stats(Rah[:, :live], R1_o[:, :live]),
     absorbed_vs_oracle_block=stats(bah.reshape(32, 2048)[:live], b1_o[:live]))  # fmt: skip
ttnn.close_mesh_device(dev)
