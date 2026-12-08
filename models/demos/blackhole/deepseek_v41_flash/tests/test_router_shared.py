# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0
"""Full 4x8 mesh: router + shared expert as one program (tt/router_shared.py, DSV41_ROUTER_SHARED=1) vs the two programs of the decode layer
(the fused2 router, then SkinnyShared).

Per T and placement (DSV41_DENSE_PLACE 0 / 1): router weights, router ids and the shared-expert partial of every chip compared bit for bit
between the two-program and the merged arms (plain, and DSV41_ROUTER_SHARED_SEQ), and the unprofiled wall per call of a trace of RS_N back-to-back calls (median of RS_R replays).
Needs DSV41_ROUTER=fused2 and DSV41_ROUTER_S (production 5) in the environment at import, the gate weights of layer RS_LAYER (2) from the
checkpoint. Env: RS_T (default 4,6,8), RS_N (16), RS_R (7), RS_DIAG (1: also time router alone on its stock / moved cores and SkinnyShared alone). Results: FD_OUT/router_shared.json and ROUTER_SHARED lines.
"""

import json
import os
import statistics
import time

import pytest
import torch

import ttnn
from models.demos.blackhole.deepseek_v41_flash.tests.test_router_v2 import make_gate
from models.demos.blackhole.deepseek_v41_flash.tt import router_shared as RS
from models.demos.blackhole.deepseek_v41_flash.tt.skinny_shared import SkinnyShared

OUT = os.environ.get("FD_OUT", "/tmp/router_shared")
TS = [int(t) for t in os.environ.get("RS_T", "4,6,8").split(",") if t]
N = int(os.environ.get("RS_N", "16"))
R = int(os.environ.get("RS_R", "7"))
DIM = 5120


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
def test_router_shared(mesh_device):
    md = mesh_device
    os.makedirs(OUT, exist_ok=True)
    assert os.environ.get("DSV41_ROUTER") == "fused2"
    torch.manual_seed(5)
    bf = lambda *s: (torch.randn(*s) * 0.03).bfloat16().float()
    sk = SkinnyShared(md, bf(1, 1, DIM, 2304), bf(1, 1, DIM, 2304), bf(1, 1, 2304, DIM))
    res, ok = dict(N=N, R=R, S=None), True
    for T in TS:
        gate, _ = make_gate(md, int(os.environ.get("RS_LAYER", "2")), T)
        res["S"] = gate.fused2_s()
        h = ttnn.from_torch(
            (torch.randn(1, 1, T, DIM) * 1.5).bfloat16(),
            dtype=ttnn.bfloat16,
            layout=ttnn.TILE_LAYOUT,
            device=md,
            memory_config=ttnn.DRAM_MEMORY_CONFIG,
            mesh_mapper=ttnn.ReplicateTensorToMesh(md),
        )

        def two():
            part = sk(h, T)
            w, i = gate._forward_fused2(h)
            return part, w, i

        def merged():
            part, (w, i) = RS.run(gate, sk, h, T)
            return part, w, i

        def mseq():  # DSV41_ROUTER_SHARED_SEQ: the bank readers start after the router's weight reads
            os.environ["DSV41_ROUTER_SHARED_SEQ"] = "1"
            try:
                return merged()
            finally:
                os.environ["DSV41_ROUTER_SHARED_SEQ"] = "0"

        for place in ("0", "1"):
            os.environ["DSV41_DENSE_PLACE"] = place
            got = {}
            for name, fn in (("two", two), ("merged", merged), ("mseq", mseq)):
                outs = fn()
                ttnn.synchronize_device(md)
                got[name] = [_chips(t) for t in outs]
                for t in outs:
                    ttnn.deallocate(t)
            eq = [_same(a, b) for a, b in zip(got["two"], got["merged"])]
            eqs = [_same(a, b) for a, b in zip(got["two"], got["mseq"])]
            ok &= all(eq) and all(eqs)

            def loop(fn):
                def f():
                    for t in fn():
                        ttnn.deallocate(t)

                return f

            arms = [
                ("two", two),
                ("merged", merged),
                ("mseq", mseq),
                ("two2", two),
                ("merged2", merged),
                ("mseq2", mseq),
            ]
            if (
                os.environ.get("RS_DIAG", "0") == "1"
            ):  # each part alone: router on its stock / moved cores, SkinnyShared

                def r_moved():
                    prog, io, outs = gate.fused2_program(h, RS.router_cores(gate.fused2_s()))
                    ttnn.generic_op(io, prog)
                    return outs

                arms += [
                    ("r_stock", lambda: gate._forward_fused2(h)),
                    ("r_moved", r_moved),
                    ("sk_only", lambda: (sk(h, T),)),
                ]
            walls = {a: _wall(md, loop(fn)) for a, fn in arms}
            r = dict(
                T=T,
                place=int(place),
                bitexact=dict(part=eq[0], weights=eq[1], ids=eq[2]),
                bitexact_seq=dict(part=eqs[0], weights=eqs[1], ids=eqs[2]),
                two_us=round(min(walls["two"], walls["two2"]), 2),
                merged_us=round(min(walls["merged"], walls["merged2"]), 2),
                mseq_us=round(min(walls["mseq"], walls["mseq2"]), 2),
                walls={a: round(v, 2) for a, v in walls.items()},
            )
            r["saving_us"] = round(r["two_us"] - r["merged_us"], 2)
            res[f"T{T}_p{place}"] = r
            print("ROUTER_SHARED " + json.dumps(r), flush=True)
        os.environ["DSV41_DENSE_PLACE"] = "0"
        ttnn.deallocate(h)
    json.dump(res, open(os.path.join(OUT, "router_shared.json"), "w"), indent=1)
    print("ROUTER_SHARED_DONE ok=" + str(ok), flush=True)
    assert ok
