# SPDX-FileCopyrightText: Copyright (c) 2026 Tenstorrent AI ULC
# SPDX-License-Identifier: Apache-2.0
"""B2-HCDENSE P2b soak: one fixed input replayed --runs times through a captured trace; every replay's block and coefficient
vector must equal the first replay bit for bit (a rare flag / ordering race in the one-program read would show up as a mismatch or a
stall).  Run under chips.sh.  One JSON line to --out."""
import argparse
import json
import signal

import torch

import ttnn
from models.demos.blackhole.qwen4_35b_a3b.tests.perf.hcdense.bench_util import load_hc_weights, make_residual, open_dev
from models.demos.blackhole.qwen4_35b_a3b.ttnn.fused import gr_read as grr
from models.demos.blackhole.qwen4_35b_a3b.ttnn.hc_stock import prepare_from

ap = argparse.ArgumentParser()
ap.add_argument("--out", required=True)
ap.add_argument("--wdtype", default="bf16")
ap.add_argument("--layer", default="20:mlp")
ap.add_argument("--runs", type=int, default=300)
args = ap.parse_args()
signal.signal(signal.SIGTERM, lambda *_: (_ for _ in ()).throw(SystemExit(143)))
dev = open_dev()
layer, kind = args.layer.split(":")
state = grr.prepare(dev, prepare_from(load_hc_weights(int(layer), kind)), args.wdtype)
layout = grr.Layout(dev)
Rd = ttnn.from_torch(
    make_residual(11).reshape(1, 4, 32, 2048), dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=dev,
    memory_config=ttnn.DRAM_MEMORY_CONFIG,
)  # fmt: skip
grr.gr_read(Rd, state, layout=layout)  # compile
tid = ttnn.begin_trace_capture(dev, cq_id=0)
blk, coef = grr.gr_read(Rd, state, layout=layout)
ttnn.end_trace_capture(dev, tid, cq_id=0)
ref = None
bad = 0
for i in range(args.runs):
    ttnn.execute_trace(dev, tid, cq_id=0, blocking=True)
    cur = (ttnn.to_torch(blk).float(), ttnn.to_torch(coef).float())
    ref = ref or cur
    bad += int(not (torch.equal(cur[0], ref[0]) and torch.equal(cur[1], ref[1])))
ttnn.release_trace(dev, tid)
line = json.dumps(dict(wdtype=args.wdtype, layer=args.layer, runs=args.runs, mismatches=bad))
print(line, flush=True)
open(args.out, "a").write(line + "\n")
ttnn.close_mesh_device(dev)
