# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0
"""Full 4x8 mesh: the one-program router (tt/router_mm.py router_fused) with the per-block reader vs every read of the slice in flight
(DSV41_ROUTER_STREAM=1).

Per T and S: weights and ids of every chip compared bit for bit between the arms, and the unprofiled wall per call of a trace of RST_N
back-to-back calls (median of RST_R replays, arms alternated twice). Gate weights of layer RST_LAYER (2) from the checkpoint.
Env: RST_T (default 4,6,8,12,16,24), RST_S (5), RST_N (16), RST_R (7). Results: FD_OUT/router_stream.json and ROUTER_STREAM lines.
"""

import json
import os
import statistics
import time

import pytest
import torch

import ttnn
from models.demos.blackhole.deepseek_v41_flash.tests.test_router_v2 import make_gate
from models.demos.blackhole.deepseek_v41_flash.tt.router_mm import router_fused

OUT = os.environ.get("FD_OUT", "/tmp/router_stream")
TS = [int(t) for t in os.environ.get("RST_T", "4,6,8,12,16,24").split(",") if t]
SS = [int(s) for s in os.environ.get("RST_S", "5").split(",") if s]
N = int(os.environ.get("RST_N", "16"))
R = int(os.environ.get("RST_R", "7"))


def _wall(md, fn):
    fn()
    ttnn.synchronize_device(md)
    tid = ttnn.begin_trace_capture(md, cq_id=0)
    for _ in range(N):
        fn()
    ttnn.end_trace_capture(md, tid, cq_id=0)
    ttnn.execute_trace(md, tid, cq_id=0, blocking=True)
    ws = []
    for _ in range(R):
        t0 = time.perf_counter()
        ttnn.execute_trace(md, tid, cq_id=0, blocking=False)
        ttnn.synchronize_device(md)
        ws.append((time.perf_counter() - t0) / N * 1e6)
    ttnn.release_trace(md, tid)
    return statistics.median(ws)


def _chips(t):
    return [ttnn.to_torch(d).contiguous() for d in ttnn.get_device_tensors(t)]


def _same(a, b):
    return all(torch.equal(x.view(torch.int16), y.view(torch.int16)) for x, y in zip(a, b))


@pytest.mark.parametrize("mesh_device", [(4, 8)], indirect=True)
@pytest.mark.parametrize("device_params", [{"l1_small_size": 16384, "trace_region_size": 200_000_000}], indirect=True)
@pytest.mark.timeout(2400)
@torch.no_grad()
def test_router_stream(mesh_device):
    md = mesh_device
    os.makedirs(OUT, exist_ok=True)
    torch.manual_seed(7)
    gate, _ = make_gate(md, int(os.environ.get("RST_LAYER", "2")), 32)
    res, ok = dict(N=N, R=R), True
    for S in SS:
        wk, bt = gate._mm_consts(S)
        for T in TS:
            h = ttnn.from_torch(
                (torch.randn(1, 1, T, 5120) * 1.5).bfloat16(),
                dtype=ttnn.bfloat16,
                layout=ttnn.TILE_LAYOUT,
                device=md,
                memory_config=ttnn.DRAM_MEMORY_CONFIG,
                mesh_mapper=ttnn.ReplicateTensorToMesh(md),
            )
            run = lambda: router_fused(h, wk, bt, S, gate.k, 1e-20, 1.5, out_l1=True)
            got, walls = {}, {}
            for arm in ("off", "on", "off2", "on2"):
                os.environ["DSV41_ROUTER_STREAM"] = "1" if arm.startswith("on") else "0"
                if arm in ("off", "on"):
                    outs = run()
                    ttnn.synchronize_device(md)
                    got[arm] = [_chips(t) for t in outs]
                    for t in outs:
                        ttnn.deallocate(t)

                def loop():
                    for t in run():
                        ttnn.deallocate(t)

                walls[arm] = _wall(md, loop)
            os.environ["DSV41_ROUTER_STREAM"] = "0"
            eq = [_same(a, b) for a, b in zip(got["off"], got["on"])]
            ok &= all(eq)
            r = dict(
                T=T,
                S=S,
                bitexact=dict(weights=eq[0], ids=eq[1]),
                off_us=round(min(walls["off"], walls["off2"]), 2),
                on_us=round(min(walls["on"], walls["on2"]), 2),
                walls={a: round(v, 2) for a, v in walls.items()},
            )
            r["saving_us"] = round(r["off_us"] - r["on_us"], 2)
            res[f"S{S}_T{T}"] = r
            print("ROUTER_STREAM " + json.dumps(r), flush=True)
            ttnn.deallocate(h)
    json.dump(res, open(os.path.join(OUT, "router_stream.json"), "w"), indent=1)
    print("ROUTER_STREAM_DONE ok=" + str(ok), flush=True)
    assert ok
