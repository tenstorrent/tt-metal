# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0
"""Full 4x8 mesh: the shared expert at T = 9..16 rows, bank kernel (tt/skinny_shared.py, two row tiles) vs the column-parallel TP path
(tt/shared_expert_tp.py, what layer.py runs there unless DSV41_SKINNY_SHARED_T16=1).

Per T: PCC of each path against torch on the dequantised weights and of the bank kernel against the TP path (rows 0..T-1, every chip),
and the unprofiled wall per call of a trace of SR_N back-to-back calls (median of SR_R replays; the bank kernel with DSV41_DENSE_PLACE
off and on). Env: SR_T (default 8,12,16), SR_N (16), SR_R (7). Results: FD_OUT/shared_rows.json and SHARED_ROWS lines.
"""

import json
import os
import statistics
import time

import pytest
import torch

import ttnn
from models.demos.blackhole.deepseek_v41_flash.tt.shared_expert_tp import DSV41SharedExpertColTP
from models.demos.blackhole.deepseek_v41_flash.tt.skinny_shared import SkinnyShared

OUT = os.environ.get("FD_OUT", "/tmp/shared_rows")
TS = [int(t) for t in os.environ.get("SR_T", "8,12,16").split(",") if t]
N = int(os.environ.get("SR_N", "16"))
R = int(os.environ.get("SR_R", "7"))
DIM, INTER, L = 5120, 2304, 10.0


def _pcc(a, b):
    a, b = a.double().flatten(), b.double().flatten()
    return float(torch.corrcoef(torch.stack([a, b]))[0, 1])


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


@pytest.mark.parametrize("mesh_device", [(4, 8)], indirect=True)
@pytest.mark.parametrize("device_params", [{"l1_small_size": 16384, "trace_region_size": 200_000_000}], indirect=True)
@pytest.mark.timeout(2400)
@torch.no_grad()
def test_shared_rows(mesh_device):
    md = mesh_device
    os.makedirs(OUT, exist_ok=True)
    cols = tuple(md.shape)[1]
    torch.manual_seed(5)
    w0, w1 = ((torch.randn(1, 1, DIM, INTER) * 0.03).bfloat16().float() for _ in range(2))
    w2 = (torch.randn(1, 1, INTER, DIM) * 0.03).bfloat16().float()
    rep = ttnn.ReplicateTensorToMesh(md)
    deq = lambda w: ttnn.to_torch(
        ttnn.get_device_tensors(
            ttnn.from_torch(w, dtype=ttnn.bfloat8_b, layout=ttnn.TILE_LAYOUT, device=md, mesh_mapper=rep)
        )[0]
    ).float()
    d0, d1, d2 = deq(w0).reshape(DIM, INTER), deq(w1).reshape(DIM, INTER), deq(w2).reshape(INTER, DIM)
    sk = SkinnyShared(md, w0, w1, w2)
    tp = DSV41SharedExpertColTP(md, w0, w1, w2)
    res, ok = dict(N=N, R=R), True
    for T in TS:
        x = (torch.randn(1, 1, T, DIM) * 1.5).bfloat16().float()
        h = ttnn.from_torch(
            x,
            dtype=ttnn.bfloat16,
            layout=ttnn.TILE_LAYOUT,
            device=md,
            memory_config=ttnn.DRAM_MEMORY_CONFIG,
            mesh_mapper=rep,
        )
        out = ttnn.allocate_tensor_on_device(
            ttnn.Shape([1, 1, 32, DIM]), ttnn.bfloat16, ttnn.TILE_LAYOUT, md, ttnn.DRAM_MEMORY_CONFIG
        )
        os.environ["DSV41_DENSE_PLACE"] = "0"
        sk(h, T, out)
        o_tp = tp.forward(h)
        ttnn.synchronize_device(md)
        got_sk = [ttnn.to_torch(d).float().reshape(-1, DIM)[:T] for d in ttnn.get_device_tensors(out)]
        got_tp = [ttnn.to_torch(d).float().reshape(-1, DIM)[:T] for d in ttnn.get_device_tensors(o_tp)]
        ttnn.deallocate(o_tp)
        p_sk, p_tp, p_x = [], [], []
        for chip in range(32):
            sl = slice(288 * (chip % cols), 288 * (chip % cols + 1))
            xx = x.reshape(T, DIM)
            g = (xx @ d0[:, sl]).bfloat16().float().clamp(max=L)
            u = (xx @ d1[:, sl]).bfloat16().float().clamp(-L, L)
            ref = (torch.nn.functional.silu(g) * u).bfloat16().float() @ d2[sl]
            p_sk.append(_pcc(got_sk[chip], ref))
            p_tp.append(_pcc(got_tp[chip], ref))
            p_x.append(_pcc(got_sk[chip], got_tp[chip]))
        walls = {}
        for arm in ("tp", "sk", "sk_place", "tp2", "sk2", "sk_place2"):
            os.environ["DSV41_DENSE_PLACE"] = "1" if arm.startswith("sk_place") else "0"
            fn = (lambda: tp.forward(h)) if arm.startswith("tp") else (lambda: sk(h, T, out))
            walls[arm] = _wall(md, fn)
        os.environ["DSV41_DENSE_PLACE"] = "0"
        r = dict(
            T=T,
            pcc_sk_ref_min=round(min(p_sk), 6),
            pcc_tp_ref_min=round(min(p_tp), 6),
            pcc_sk_tp_min=round(min(p_x), 6),
            tp_us=round(min(walls["tp"], walls["tp2"]), 2),
            sk_us=round(min(walls["sk"], walls["sk2"]), 2),
            sk_place_us=round(min(walls["sk_place"], walls["sk_place2"]), 2),
            walls={a: round(v, 2) for a, v in walls.items()},
        )
        ok &= r["pcc_sk_ref_min"] > 0.999
        res[f"T{T}"] = r
        print("SHARED_ROWS " + json.dumps(r), flush=True)
        ttnn.deallocate(out)
        ttnn.deallocate(h)
    json.dump(res, open(os.path.join(OUT, "shared_rows.json"), "w"), indent=1)
    print("SHARED_ROWS_DONE ok=" + str(ok), flush=True)
    assert ok
