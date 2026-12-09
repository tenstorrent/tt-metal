# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0
"""dense2 (opt2), full 4x8 mesh: the decode router with DSV41_ROUTER_RBANK (bank-paged gate weight, one 16 KB packet per block, every block in
flight) vs the stock reader, as deployed: T <= 16 router + shared expert as one program (DSV41_ROUTER_SHARED_SEQ=1), T = 24 the router alone
(chained split-K, DSV41_ROUTER_T24_CHAIN; the shared expert at that row count is not SkinnyShared).

Per T: shared-expert partial, router weights and router ids of every chip compared bit for bit (off vs on), then the unprofiled wall per call of a
trace of D2R_N back-to-back calls (median of D2R_R replays), off / on alternated D2R_ALT times. Gate weights of layer D2R_LAYER (2) from the
checkpoint. Env: D2R_T (4,6,8,12,16,24), D2R_N (16), D2R_R (7), D2R_ALT (3). Results: FD_OUT/d2_router.json, D2R lines.
"""

import json
import os
import statistics
import time

# before the model imports: tt/router.py reads DSV41_ROUTER_S at import
for _k, _v in (
    ("DSV41_ROUTER", "fused2"),
    ("DSV41_ROUTER_S", "5"),
    ("DSV41_ROUTER_SHARED", "1"),
    ("DSV41_ROUTER_SHARED_SEQ", "1"),
    ("DSV41_ROUTER_T24_S", "5"),
    ("DSV41_ROUTER_T24_CHAIN", "1"),
    ("DSV41_DENSE_PLACE", "1"),
    ("DSV41_DENSE_RECT", "1"),
    ("DSV41_SKINNY_SHARED", "1"),
):
    os.environ.setdefault(_k, _v)

import pytest
import torch

import ttnn
from models.demos.blackhole.deepseek_v41_flash.tests.test_router_v2 import make_gate
from models.demos.blackhole.deepseek_v41_flash.tt import router_shared as RS
from models.demos.blackhole.deepseek_v41_flash.tt.skinny_shared import SkinnyShared

OUT = os.environ.get("FD_OUT", "/tmp/d2_router")
TS = [int(t) for t in os.environ.get("D2R_T", "4,6,8,12,16,24").split(",") if t]
N = int(os.environ.get("D2R_N", "16"))
R = int(os.environ.get("D2R_R", "7"))
ALT = int(os.environ.get("D2R_ALT", "3"))
DIM = 5120


def _wall(md, fn):
    """median unprofiled us per call of ``fn`` (N calls per trace, R replays). Every program fn issues must already be in the program
    cache after one eager call; if one is not, the capture is closed before the error goes up (an open capture blocks every later
    write and the device close)."""
    fn()
    ttnn.synchronize_device(md)
    tid = ttnn.begin_trace_capture(md, cq_id=0)
    try:
        for _ in range(N):
            fn()
    except Exception:
        ttnn.end_trace_capture(md, tid, cq_id=0)
        ttnn.release_trace(md, tid)
        raise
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


def _rb(on):
    os.environ["DSV41_ROUTER_RBANK"] = "1" if on else "0"


@pytest.mark.parametrize("mesh_device", [(4, 8)], indirect=True)
@pytest.mark.parametrize("device_params", [{"l1_small_size": 16384, "trace_region_size": 200_000_000}], indirect=True)
@pytest.mark.timeout(2400)
@torch.no_grad()
def test_d2_router(mesh_device):
    md = mesh_device
    os.makedirs(OUT, exist_ok=True)
    torch.manual_seed(5)
    bf = lambda *s: (torch.randn(*s) * 0.03).bfloat16().float()
    sk = SkinnyShared(md, bf(1, 1, DIM, 2304), bf(1, 1, DIM, 2304), bf(1, 1, 2304, DIM))
    res, ok = dict(N=N, R=R, ALT=ALT), True
    for T in TS:
        gate, _ = make_gate(md, int(os.environ.get("D2R_LAYER", "2")), T)
        h = ttnn.from_torch(
            (torch.randn(1, 1, T, DIM) * 1.5).bfloat16(),
            dtype=ttnn.bfloat16,
            layout=ttnn.TILE_LAYOUT,
            device=md,
            memory_config=ttnn.DRAM_MEMORY_CONFIG,
            mesh_mapper=ttnn.ReplicateTensorToMesh(md),
        )

        def call():
            got = RS.run(gate, sk, h, T) if T <= 16 else None
            if got is not None:
                part, (w, i) = got
                return part, w, i
            # T = 24: the router alone (chained split-K); the shared expert of that row count is not SkinnyShared (T <= 16)
            w, i = gate._forward_fused2(h)
            return w, i

        got = {}
        for on in (False, True):
            _rb(on)
            outs = call()
            ttnn.synchronize_device(md)
            got[on] = [_chips(t) for t in outs]
            for t in outs:
                ttnn.deallocate(t)
        eq = [_same(a, b) for a, b in zip(got[False], got[True])]
        if len(eq) == 2:
            eq = [None] + eq  # no shared-expert partial at T > 16
        ok &= all(e is not False for e in eq)

        def loop():
            for t in call():
                ttnn.deallocate(t)

        walls = {0: [], 1: []}
        for _ in range(ALT):
            for on in (False, True):
                _rb(on)
                walls[int(on)].append(_wall(md, loop))
        _rb(False)
        off, on = statistics.median(walls[0]), statistics.median(walls[1])
        r = dict(
            T=T,
            merged=T <= 16,
            bitexact=dict(part=eq[0], weights=eq[1], ids=eq[2]),
            off_us=round(off, 2),
            on_us=round(on, 2),
            saving_us=round(off - on, 2),
            walls={k: [round(v, 2) for v in vs] for k, vs in walls.items()},
        )
        res[f"T{T}"] = r
        print("D2R " + json.dumps(r), flush=True)
        ttnn.deallocate(h)
    json.dump(res, open(os.path.join(OUT, "d2_router.json"), "w"), indent=1)
    print("D2R_DONE ok=" + str(ok), flush=True)
    assert ok
