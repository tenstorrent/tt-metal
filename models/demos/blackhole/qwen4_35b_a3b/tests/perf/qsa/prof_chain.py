# SPDX-FileCopyrightText: Copyright (c) 2026 Tenstorrent AI ULC
# SPDX-License-Identifier: Apache-2.0
"""B2-QSA per-PROGRAM device-kernel / firmware durations of the stock QSA chain via the device profiler (ONE chip, chips.sh).
Needs TT_METAL_DEVICE_PROFILER=1 TT_METAL_PROFILER_MID_RUN_DUMP=1 TT_METAL_PROFILER_CPP_POST_PROCESS=1. One warm untraced run, then
`runs` measured runs; each is followed by ReadDeviceProfiler and every program's DEVICE KERNEL / FW duration is dumped in dispatch order
(step name from the chain's step list; the step's programs are the consecutive entries)."""
import argparse
import json

import torch

import ttnn
from models.demos.blackhole.qwen4_35b_a3b.tests.perf.hcdense.bench_util import open_dev
from models.demos.blackhole.qwen4_35b_a3b.tests.perf.qsa import qsa_data as qd
from models.demos.blackhole.qwen4_35b_a3b.ttnn.qsa_stock import TILE, QsaChipStock, QsaShape, StepInputs

ap = argparse.ArgumentParser()
ap.add_argument("--out", required=True)
ap.add_argument("--tag", default="p0")
ap.add_argument("--pos", type=int, default=8191)
ap.add_argument("--wdtype", default="bf8")
ap.add_argument("--chunk", type=int, default=32)
ap.add_argument("--pad", type=int, default=0)
ap.add_argument("--runs", type=int, default=3)
ap.add_argument("--fused", type=int, default=0)
ap.add_argument(
    "--nomask", type=int, default=1
)  # dead lanes attend to a zero KV row: the out-proj rows are exactly 0 without the row-mask multiply
ap.add_argument("--kv", default="row")
ap.add_argument(
    "--idxtail", type=int, default=0
)  # fused index_tail program (qsa_q4.index_tail4) instead of split/index_q/ring/pool
ap.add_argument("--x", default="")  # extra QsaChipStock switches, "sel_pipe=1,post_tiles=2" (ints)
a = ap.parse_args()
xo = {k: int(v) for k, v in (kv.split("=") for kv in a.x.split(",") if kv)}
torch.set_num_threads(8)
w, cfg = qd.load_weights(3)
geom = cfg.per_chip(4).qsa
U, hist = 16, a.pos - 3
case = qd.make_case(w, users=U, hist=hist, steps=4, seed=3)
ws = w.chip_shard(geom, 0)
shape = QsaShape.from_dims(ws.dims, users=U, ctx=8320, pad_to=a.pad)
dev = open_dev(64)
chain = QsaChipStock(
    dev,
    ws,
    shape,
    0,
    wdtype=a.wdtype,
    sdpa_chunk=a.chunk,
    fused=bool(a.fused),
    mask_out=not a.nomask,
    kv_mode=a.kv,
    idx_tail=bool(a.idxtail),
    **xo,
)
cos, sin = qd.rope_table_cfg(ws.dims, hist + 16)
chain.load_history(
    case["keys"][:, :1], case["values"][:, :1], qd.pool_blocks(case["raw"], cos, sin, ws.index_k_norm, ws.eps)
)
chain.set_inputs(StepInputs(shape, 0, cos, sin).host(a.pos))
chain.set_hidden(case["hidden"][0].reshape(U, -1).repeat(2, 1)[:TILE])
steps = chain.steps()
for _ in range(2):  # warm (compile + cache)
    chain.run()
ttnn.synchronize_device(dev)
ttnn.ReadDeviceProfiler(dev)
ttnn.get_latest_programs_perf_data()
fo = open(a.out, "a")
for run in range(a.runs):
    bounds = []
    for name, f in steps:
        f()
        bounds.append(name)
    chain.free_all()
    ttnn.synchronize_device(dev)
    ttnn.ReadDeviceProfiler(dev)
    data = ttnn.get_latest_programs_perf_data() or {}
    for d, ps in data.items():
        for i, p in enumerate(ps):
            res = p.program_analyses_results
            rec = dict(
                tag=a.tag,
                run=run,
                i=i,
                kernel_ns=res.get("DEVICE KERNEL DURATION [ns]").duration
                if res.get("DEVICE KERNEL DURATION [ns]")
                else None,
                fw_ns=res.get("DEVICE FW DURATION [ns]").duration if res.get("DEVICE FW DURATION [ns]") else None,
                uid=str(getattr(p, "program_execution_uid", "")),
                name=str(getattr(p, "op_name", getattr(p, "name", ""))),
            )
            fo.write(json.dumps(rec) + "\n")
    fo.write(json.dumps(dict(tag=a.tag, run=run, steps=bounds)) + "\n")
fo.close()
chain.close()
ttnn.close_mesh_device(dev)
