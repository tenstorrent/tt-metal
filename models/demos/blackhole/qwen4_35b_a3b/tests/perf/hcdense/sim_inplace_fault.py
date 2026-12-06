# SPDX-FileCopyrightText: Copyright (c) 2026 Tenstorrent AI ULC
# SPDX-License-Identifier: Apache-2.0
"""F-HC R-in-L1: what the simulator does and does not detect about the in-place R' ordering (ONE device: simulator or chip).

The absorbed read with ``inplace=True`` (R' overwrites R in L1) is correct only because the workers write R' AFTER the r flags (every stats core has then read R).  This script runs the
in-place absorbed read on a fresh L1 copy of R for  variant x stats-delay  and compares block / coef / R' with the plain chain (gr_read -> gr_write -> gr_read) bit for bit:

  variant   late  = the shipped order (R' write after the r flags);
            early = the FAULT: the R' write moved before the r flags (``QWEN4_HR_FAULT_RNEW_EARLY``, a ``#ifdef`` hook, compiled out by default);
  delay     N loop iterations on every stats core before its first R read (``QWEN4_HR_FAULT_STATS_DELAY``): the ttsim schedule is deterministic and has no NoC timing, so a
            race window is only open if one side is made late on purpose (delay 0 = the simulator's own schedule).

    PYTHONPATH=<worktree> bin/sim.sh run b2-hcdense -t 3000 -- python sim_inplace_fault.py --delays 0,20000,200000 [--out X.jsonl]
Expected: late is bit-equal for every delay (order guaranteed by data dependence); early is bit-equal at delay 0 (the simulator's schedule never opens the window) and wrong once the delay
exceeds the worker's R' time (the simulator CAN catch the break, but only with the delay injected).
"""
import argparse
import json
import os

import torch

import ttnn
from models.demos.blackhole.qwen4_35b_a3b.tests.perf.hcdense.bench_util import load_hc_weights, make_residual, open_dev
from models.demos.blackhole.qwen4_35b_a3b.ttnn.fused import gr_read as grr
from models.demos.blackhole.qwen4_35b_a3b.ttnn.fused.gr_write import gr_write
from models.demos.blackhole.qwen4_35b_a3b.ttnn.hc_stock import prepare_from

ap = argparse.ArgumentParser()
ap.add_argument("--layer", type=int, default=20)
ap.add_argument("--rows", type=int, default=32)
ap.add_argument("--wdtype", default=os.environ.get("QWEN4_HC_WDTYPE", "bf8"))
ap.add_argument("--delays", default="0,20000,200000")
ap.add_argument("--variants", default="late,early")
ap.add_argument("--out", default=None)
args = ap.parse_args()
dev = open_dev()
DRAM, L1 = ttnn.DRAM_MEMORY_CONFIG, ttnn.L1_MEMORY_CONFIG
up = lambda t, shape, mc: ttnn.from_torch(  # noqa: E731
    t.reshape(*shape).contiguous(), dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=dev, memory_config=mc
)
host = lambda t: ttnn.to_torch(t).float()  # noqa: E731
fo = open(args.out, "a") if args.out else None


def emit(**r):
    s = json.dumps(r)
    print(s, flush=True)
    if fo:
        fo.write(s + "\n")
        fo.flush()


def nd(a, b):
    return int((a != b).sum())


layout = grr.Layout(dev)
ws_a, ws_m = load_hc_weights(args.layer, "attn"), load_hc_weights(args.layer, "mlp")
sa, sm = grr.prepare(dev, prepare_from(ws_a), args.wdtype), grr.prepare(dev, prepare_from(ws_m), args.wdtype)
live = args.rows
g = torch.Generator().manual_seed(7001)
R = make_residual(1001)
red = (torch.randn(1, 1, 32, 2048, generator=g) * 3).bfloat16()
if live < 32:
    R[:, live:] = 0
    red[:, :, live:] = 0
Rd, redd = up(R, (1, 4, 32, 2048), DRAM), up(red, (1, 1, 32, 2048), DRAM)

for k in ("QWEN4_HR_FAULT_RNEW_EARLY", "QWEN4_HR_FAULT_STATS_DELAY"):
    os.environ.pop(k, None)
blk0, coef0 = grr.gr_read(Rd, sa, layout=layout)
R1 = gr_write(redd, Rd, coef0, memory_config=DRAM)
blk1, coef1 = grr.gr_read(R1, sm, layout=layout)
Rh, bh, ch = host(R1).reshape(4, 32, 2048), host(blk1).reshape(32, 2048), host(coef1).reshape(4, 32)
emit(ev="chain_ready", layer=args.layer, live=live, wdtype=args.wdtype)

n_bad = 0
for variant in args.variants.split(","):
    for delay in [int(d) for d in args.delays.split(",")]:
        if variant == "early":
            os.environ["QWEN4_HR_FAULT_RNEW_EARLY"] = "1"
        else:
            os.environ.pop("QWEN4_HR_FAULT_RNEW_EARLY", None)
        os.environ["QWEN4_HR_FAULT_STATS_DELAY"] = str(delay)
        Rl = up(R, (1, 4, 32, 2048), L1)  # fresh copy: the in-place read overwrites it
        blk, coef, Rn = grr.gr_read(Rl, sm, layout=layout, absorb=(redd, coef0), rnew_memory=L1, inplace=True)
        Rr, br, cr = host(Rn).reshape(4, 32, 2048), host(blk).reshape(32, 2048), host(coef).reshape(4, 32)
        r = dict(
            ev="case",
            variant=variant,
            delay=delay,
            R_diff=nd(Rr, Rh),
            block_diff=nd(br, bh),
            coef_diff=nd(cr, ch),
            same_buffer=Rn is Rl,
        )
        r["bit_equal"] = r["R_diff"] == r["block_diff"] == r["coef_diff"] == 0
        emit(**r)
        ttnn.deallocate(Rl)
        n_bad += (not r["bit_equal"]) if variant == "late" else 0
emit(ev="done", late_mismatches=n_bad)
ttnn.close_mesh_device(dev)
