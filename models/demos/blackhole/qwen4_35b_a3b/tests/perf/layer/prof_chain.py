# SPDX-FileCopyrightText: Copyright (c) 2026 Tenstorrent AI ULC
# SPDX-License-Identifier: Apache-2.0
"""b2-gdn: the layer-0 GDN sub-block chain (HC read, in-projection, gdn_step, out-projection, HC write) run eagerly under the device
profiler (TT_METAL_DEVICE_PROFILER=1): per-program kernel start / end per core land in the profiler CSV; ``prof_chain_parse.py`` reads them."""

import argparse
import os

import ttnn
from models.demos.blackhole.qwen4_35b_a3b.checkpoint import Qwen4Checkpoint
from models.demos.blackhole.qwen4_35b_a3b.tests import layer_oracle as lo
from models.demos.blackhole.qwen4_35b_a3b.ttnn import layer as L
from models.demos.blackhole.qwen4_35b_a3b.ttnn.hcdense_consts import SNAPSHOT

from models.demos.blackhole.qwen4_35b_a3b.tests.perf.layer.common import Rec, open_chip  # isort: skip

ap = argparse.ArgumentParser()
ap.add_argument("--label", required=True)
ap.add_argument("--role", type=int, default=0)
ap.add_argument("--chains", type=int, default=4)
ap.add_argument(
    "--only-step", type=int, default=0, help="the chain is N back-to-back gdn_step calls on one projection (standalone)"
)
ap.add_argument("--trace", type=int, default=0, help="capture the chain in a trace and profile the replays")
args = ap.parse_args()
rec = Rec(args.label)
mesh = open_chip()
rec(ev="open", visible=os.environ.get("TT_VISIBLE_DEVICES"), p3=L.gdn_p3.enabled(), split=L.gs.SPLIT_TILES)
try:
    ck = Qwen4Checkpoint(SNAPSHOT)
    unit = L.Unit(0)
    hc_a = L.Hc(mesh, unit, "attn", L.grr.Layout(mesh))
    gdn = L.GdnShard(mesh, unit, args.role, proj_direct=True, out_direct=True)
    R = L.upload_residual(mesh, lo.embedding_inputs(ck, 1, 0)[0])

    if args.only_step:
        b0, c0 = hc_a.read(R, block_memory=gdn.act_mc)
        proj0 = ttnn.to_memory_config(gdn.w_in(b0), L.L1)
        r = gdn.ring

        def chain():
            for _ in range(args.only_step):
                L.gs.run(proj0, [r[1], r[2], r[3]], r[0], gdn.taps, gdn.constants, gdn.norm, gdn.state, gdn.out)

    else:

        def chain():
            b, c = hc_a.read(R, block_memory=gdn.act_mc)
            proj = gdn.project(b, True)
            gdn.step(proj, 0)
            p = gdn.out_project()
            R1 = hc_a.write(p, R, c, memory_config=L.DRAM)
            for t in (p, c, b, R1):
                ttnn.deallocate(t)

    chain()
    ttnn.synchronize_device(mesh)
    ttnn.ReadDeviceProfiler(mesh)
    if args.trace:
        tid = ttnn.begin_trace_capture(mesh, cq_id=0)
        chain()
        ttnn.end_trace_capture(mesh, tid, cq_id=0)
        ttnn.synchronize_device(mesh)
        for _ in range(args.chains):
            ttnn.execute_trace(mesh, tid, cq_id=0, blocking=True)
            ttnn.synchronize_device(mesh)
            ttnn.ReadDeviceProfiler(mesh)
    else:
        for _ in range(args.chains):
            chain()
            ttnn.synchronize_device(mesh)
            ttnn.ReadDeviceProfiler(mesh)
    rec(ev="prof_done")
finally:
    ttnn.close_mesh_device(mesh)
