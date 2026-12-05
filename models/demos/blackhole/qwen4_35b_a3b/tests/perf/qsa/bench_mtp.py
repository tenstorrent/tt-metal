# SPDX-FileCopyrightText: Copyright (c) 2026 Tenstorrent AI ULC
# SPDX-License-Identifier: Apache-2.0
"""B2-QSA WP3 / E2 (ONE chip via chips.sh): the bench_chain timing with lane = (user, row): ``--rpu 2`` = MTP k=1 (users = users per pair, 2 lanes each),
``--live`` live users (the rest are dead lanes, as QWEN4_B < 32 does), ``--pos`` = position of row 0 (row 1 at pos + 1); ``--passes 1`` skips the row-1 index
pass (timing probe only, WRONG results: shows what the second index_tail program costs).
B2-QSA P1 timing (ONE chip via chips.sh): per-step and per-layer us of the stock QSA chain, trace replay.
Position pos (default 8191 = context 8192, 2048 complete blocks, no tail), 16 live users, chip (pair 0, head 0). Per step: cumulative-prefix
trace times (step k = T(prefix k) - T(prefix k-1)), device-program count of the step from a ttnn graph capture; the full chain in
trace replay (>= 5 steady windows, median + min). Program counts and times go to one JSON line per step."""
import argparse
import json

import torch

import ttnn
from models.demos.blackhole.qwen4_35b_a3b.tests.perf.hcdense.bench_util import open_dev, trace_time
from models.demos.blackhole.qwen4_35b_a3b.tests.perf.qsa import qsa_data as qd
from models.demos.blackhole.qwen4_35b_a3b.ttnn.qsa_stock import TILE, QsaChipStock, QsaShape, StepInputs

ap = argparse.ArgumentParser()
ap.add_argument("--out", required=True)
ap.add_argument("--tag", default="p0")
ap.add_argument("--pos", type=int, default=8191)
ap.add_argument("--wdtype", default="bf8")
ap.add_argument("--chunk", type=int, default=32)
ap.add_argument("--pad", type=int, default=0)
ap.add_argument("--fid", default="HiFi4")
ap.add_argument("--cap", type=int, default=8320)
ap.add_argument("--reps", type=int, default=3)
ap.add_argument("--secs", type=float, default=1.0)
ap.add_argument("--prefix", type=int, default=1)
ap.add_argument("--fused", type=int, default=0)
ap.add_argument(
    "--nomask", type=int, default=1
)  # dead lanes attend to a zero KV row: the out-proj rows are exactly 0 without the row-mask multiply
ap.add_argument("--kv", default="row")
ap.add_argument(
    "--idxtail", type=int, default=0
)  # fused index_tail program (qsa_q4.index_tail4) instead of split/index_q/ring/pool
ap.add_argument("--rpu", type=int, default=1)
ap.add_argument("--users", type=int, default=0)  # pool users (0 = 16 // rpu)
ap.add_argument("--live", type=int, default=0)  # live users (0 = all)
ap.add_argument("--passes", type=int, default=2)
ap.add_argument("--x", default="")  # extra QsaChipStock switches, "sel_pipe=1,post_tiles=2" (ints)
a = ap.parse_args()
xo = {k: int(v) for k, v in (kv.split("=") for kv in a.x.split(",") if kv)}
torch.set_num_threads(8)
w, cfg = qd.load_weights(3)
geom = cfg.per_chip(4).qsa
U, hist = a.users or 16 // a.rpu, a.pos - 3 if a.pos % 4 == 3 else a.pos - (a.pos % 4)
live = a.live or U
case = qd.make_case(w, users=U, hist=hist, steps=4, seed=3)
ws = w.chip_shard(geom, 0)
shape = QsaShape.from_dims(ws.dims, users=U, ctx=a.cap, pad_to=a.pad)
dev = open_dev(300)
chain = QsaChipStock(
    dev,
    ws,
    shape,
    0,
    wdtype=a.wdtype,
    sdpa_chunk=a.chunk,
    fid_sdpa=a.fid,
    fused=bool(a.fused),
    mask_out=not a.nomask,
    kv_mode=a.kv,
    idx_tail=bool(a.idxtail),
    rows_per_user=a.rpu,
    **xo,
)
if a.passes == 1:
    chain.row_order = (0,)
cos, sin = qd.rope_table_cfg(ws.dims, hist + 16)
chain.load_history(
    case["keys"][:, :1], case["values"][:, :1], qd.pool_blocks(case["raw"], cos, sin, ws.index_k_norm, ws.eps)
)
chain.set_inputs(StepInputs(shape, 0, cos, sin, live, a.rpu).host(a.pos))
chain.set_hidden(case["hidden"][0].reshape(U, -1).repeat_interleave(a.rpu, 0).repeat(2, 1)[:TILE])
steps = chain.steps()
fo = open(a.out, "a")


def rec(d):
    d["tag"], d["pos"], d["wdtype"], d["chunk"], d["pad"], d["fid"] = a.tag, a.pos, a.wdtype, a.chunk, a.pad, a.fid
    d["fused"], d["mask"], d["idxtail"], d["x"] = a.fused, int(not a.nomask), a.idxtail, a.x
    d["rpu"], d["users"], d["live"], d["passes"] = a.rpu, U, live, a.passes
    print(json.dumps(d), flush=True)
    fo.write(json.dumps(d) + "\n")
    fo.flush()


def prefix_fn(k):
    def fn():
        for _, f in steps[:k]:
            f()
        chain.free_all()

    return fn


# warm everything eagerly (program cache), program counts per step
for _, f in steps:
    f()
chain.free_all()
ttnn.synchronize_device(dev)
counts = []
for name, f in steps:
    pass
for k, (name, f) in enumerate(steps):
    for _, g in steps[:k]:
        g()
    ttnn.synchronize_device(dev)
    ttnn.graph.begin_graph_capture(ttnn.graph.RunMode.NORMAL)
    f()
    cap = ttnn.graph.end_graph_capture()
    names = [n["params"].get("name", "") for n in cap if n.get("node_type") == "function_start"]
    prim = [
        x
        for x in names
        if x.startswith("ttnn::prim::") or "DeviceOperation" in x or x.startswith("tt::tt_metal::operation")
    ]
    counts.append(len(prim))
    chain.free_all()
    ttnn.synchronize_device(dev)
prev, rows = 0.0, []
if a.prefix:
    for k in range(1, len(steps) + 1):
        r = trace_time(dev, prefix_fn(k), reps=a.reps, secs=a.secs / 2, min_windows=8, replays=3)
        rows.append(r)
        d = dict(
            event="step",
            k=k,
            step=steps[k - 1][0],
            programs=counts[k - 1],
            cum_median_us=r["median_us"],
            cum_min_us=r["min_us"],
            step_median_us=round(r["median_us"] - prev, 2),
        )
        prev = r["median_us"]
        rec(d)
full = trace_time(dev, prefix_fn(len(steps)), reps=a.reps, secs=a.secs * 2, min_windows=12, replays=5)
rec(dict(event="layer", programs=sum(counts), **full))
chain.close()
ttnn.close_mesh_device(dev)
