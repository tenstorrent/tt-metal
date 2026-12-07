# SPDX-FileCopyrightText: Copyright (c) 2026 Tenstorrent AI ULC
# SPDX-License-Identifier: Apache-2.0

"""K2 integration check: ``MoeBlock`` with ``BlockOpts.stream`` (the stream experts) against the same block's stock path (moe_compute + tilize + R1 tail), in ONE process
on ONE chip (simulator or silicon): ``blk.use_stream`` is the A/B switch.  Per x: rows < ``--rows`` of both block partials (PCC, gain), rows >= ``--rows`` of the stream
partial == moe_front's shared partial (dead rows: shared only).  ``--trace``: the stream path captured and replayed (V2 rules: persistent tensors before the capture, one
eager call before it).  Run: ``PYTHONPATH=<worktree> python bench_stream_block.py --rows 8 --out <jsonl>``.
"""

import argparse
import json

import torch

import ttnn
from models.demos.blackhole.qwen4_35b_a3b.tests.perf.hcdense.bench_util import open_dev, pcc
from models.demos.blackhole.qwen4_35b_a3b.ttnn.fused import experts_stock as es
from models.demos.blackhole.qwen4_35b_a3b.ttnn.fused import moe_block as mb

ap = argparse.ArgumentParser()
ap.add_argument("--rows", type=int, default=8)
ap.add_argument("--chip", type=int, default=1)
ap.add_argument("--cases", type=int, default=3)
ap.add_argument("--trace", action="store_true")
ap.add_argument("--out", required=True)
a = ap.parse_args()
fo = open(a.out, "a")


def rec(**k):
    s = json.dumps({"rows": a.rows, **k})
    print(s, flush=True)
    fo.write(s + "\n")
    fo.flush()


def read(t, geo):
    return ttnn.to_torch(ttnn.get_device_tensors(t)[0]).float().reshape(-1, geo.hidden)[: geo.tokens]


mesh = open_dev(96)
rc = 0
try:
    geo = es.Geo.from_config(es.load_config(), ep=4, chip=a.chip)
    w = mb.BlockWeights.random(geo.cfg, seed=3)
    se = es.StockExperts(
        mesh,
        geo,
        tail="lean",
        route="pinned",
        sharded_out=True,
        ohsd=8,
        fp32_dest_acc_en=True,
        math_fidelity=ttnn.MathFidelity.LoFi,
        fill=False,
        mask_scores=True,
    )
    se.mask_scores, se.score_trim = False, 1.0
    opts = mb.BlockOpts(
        r1=True, fused_front=True, front_partial="fp32", front_keep_stock=False, stream=True, stream_rows=a.rows
    )
    blk = mb.MoeBlock(mesh, se, w, a.chip, opts)
    assert blk.set_dead_live(a.rows)
    xt = ttnn.from_torch(
        torch.zeros(1, 1, 32, 2048).bfloat16(), dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=mesh,
        memory_config=ttnn.DRAM_MEMORY_CONFIG,
    )  # fmt: skip
    set_x = lambda x: ttnn.copy_host_to_device_tensor(  # noqa: E731
        ttnn.from_torch(x.reshape(1, 1, 32, 2048).bfloat16(), dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT), xt
    )
    rec(ev="ready", use_stream=blk.use_stream, stream_rows=blk.stream.rows)
    g = torch.Generator().manual_seed(21)
    for case in range(a.cases):
        set_x(torch.randn(32, 2048, generator=g))
        blk.use_stream = False
        stock = read(blk.block(xt), geo)
        shared = read(blk.front.shared, geo)
        blk.use_stream = True
        got = read(blk.block(xt), geo)
        R = a.rows
        ref = stock[:R]
        rec(
            ev="case",
            case=case,
            pcc_live=round(pcc(got[:R], ref), 5),
            gain_live=round(float((got[:R] * ref).sum() / (ref * ref).sum().clamp_min(1e-30)), 4),
            dead_rows_equal_shared=bool(torch.equal(got[R:], shared[R:])),
            finite=bool(torch.isfinite(got).all()),
        )
    if a.trace:
        blk.use_stream = True
        for _ in range(2):  # compile + the second warm call (V2: one eager call before the capture)
            blk.block(xt)
        ttnn.synchronize_device(mesh)
        tid = ttnn.begin_trace_capture(mesh, cq_id=0)
        out = blk.block(xt)
        ttnn.end_trace_capture(mesh, tid, cq_id=0)
        ttnn.synchronize_device(mesh)
        for case in range(a.cases):
            set_x(torch.randn(32, 2048, generator=g))
            for rep in range(2):
                ttnn.execute_trace(mesh, tid, cq_id=0, blocking=True)
                got = read(out, geo)
                blk.use_stream = False
                stock = read(blk.block(xt), geo)
                blk.use_stream = True
                ref = stock[: a.rows]
                rec(ev="trace", case=case, replay=rep, pcc_live=round(pcc(got[: a.rows], ref), 5))
except Exception as e:  # noqa: BLE001
    import traceback

    rc = 1
    rec(ev="exception", type=type(e).__name__, text=str(e)[:3000], tb=traceback.format_exc()[-1800:])
finally:
    rec(ev="closing")
    ttnn.close_mesh_device(mesh)
raise SystemExit(rc)
