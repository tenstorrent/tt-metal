"""Chunked GDP prefill recurrence (tt/gdp/chunked.py) vs the exact sequential recurrence in fp64 on the same inputs
(random conv-like q/k/v, realistic decays and betas), a continuation from a slot, and timing.

  NEMOCHONK_MESH=1x2 python tests/test_gdp_chunked.py --t 256 --time 2048,8192
"""
from __future__ import annotations

import argparse
import os
import sys
import time

import torch

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "..", "..", ".."))
import ttnn  # noqa: E402

from models.autoports.mistralai_nemochonk_nano_95b_a7b_preview.tt.gdp import chunked as ch  # noqa: E402
from models.autoports.mistralai_nemochonk_nano_95b_a7b_preview.tt.gdp import chunked_ref as cr  # noqa: E402
from models.autoports.mistralai_nemochonk_nano_95b_a7b_preview.tt.gdp.decode import GdpState  # noqa: E402

H6 = 6


def inputs(T, seed):
    g = torch.Generator().manual_seed(seed)
    q = torch.randn(T, H6, 128, generator=g).bfloat16().float()
    k = torch.randn(T, 3, H6, 128, generator=g).bfloat16().float()
    v = (0.5 * torch.randn(T, 3, H6, 64, generator=g)).bfloat16().float()
    rate = torch.tensor([0.002, 0.01, 0.03, 0.08, 0.2, 0.5])  # per head: slow .. fast decay
    glog = -(rate[None, :] * torch.rand(T, H6, generator=g) * 2)
    # decay spikes as in real layers (log decay down to -4e4: the state is wiped)
    glog = torch.where(torch.rand(T, H6, generator=g) < 0.02, torch.full_like(glog, -4e4), glog)
    beta = torch.sigmoid(torch.randn(T, 3, H6, generator=g))
    return q, k, v, glog, beta


def to_dev(mesh, q, k, v, glog, beta):
    T = q.shape[0]
    rep = ttnn.ReplicateTensorToMesh(mesh)
    mk = lambda x, dt: ttnn.from_torch(x, dtype=dt, layout=ttnn.TILE_LAYOUT, device=mesh, mesh_mapper=rep)  # noqa
    gt = torch.zeros(1, 1, T, 32)
    gt[0, 0, :, :H6] = glog
    bt = torch.zeros(1, 1, T, 32)
    for j in range(3):
        bt[0, 0, :, 8 + 6 * j: 14 + 6 * j] = beta[:, j]
    return (mk(q.reshape(1, T, 768), ttnn.bfloat16), mk(k.reshape(1, T, 2304), ttnn.bfloat16),
            mk(v.reshape(1, T, 1152), ttnn.bfloat16), mk(gt, ttnn.float32), mk(bt, ttnn.float32))


def reference(q, k, v, glog, beta, S0=None):
    """per head fp64: o [T, 6, 64], S^T [6, 128, 64]"""
    os_, Ss = [], []
    for h in range(H6):
        o, X = cr.sequential(q[:, h].double(), k[:, :, h].double(), v[:, :, h].double(), glog[:, h].double(),
                             beta[:, :, h].double(), None if S0 is None else S0[h])
        os_.append(o)
        Ss.append(X)
    return torch.stack(os_, 1), torch.stack(Ss)


def rel(a, b):
    return ((a.double() - b.double()).norm() / b.double().norm()).item()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--t", type=int, default=256)
    ap.add_argument("--time", default="")
    a = ap.parse_args()
    shape = tuple(int(x) for x in os.environ.get("NEMOCHONK_MESH", "1x4").split("x"))
    mesh = ttnn.open_mesh_device(ttnn.MeshShape(*shape))
    try:
        l1_res = ch.reserve_decode_l1(mesh)  # noqa: F841  (doc/DESIGN.md L1 contract: decode owns the top 320 KB)
        gdr = ch.ChunkedGdr(mesh)
        print(f"[chunked] L1: CB budget {ch.l1_cb_budget(mesh)} B per core, margin {gdr.l1_margin} B", flush=True)
        st = GdpState(mesh, 3)
        T = a.t
        q, k, v, glog, beta = inputs(T, 0)
        t0 = time.time()
        o_r, S_r = reference(q, k, v, glog, beta)
        print(f"[chunked] reference T={T} {time.time() - t0:.1f}s", flush=True)
        dev = to_dev(mesh, q, k, v, glog, beta)
        o = gdr(*dev, st, 1, 0)
        od = ttnn.to_torch(ttnn.get_device_tensors(o)[0]).float().reshape(T, H6, 64)
        Sd = ttnn.to_torch(ttnn.get_device_tensors(st.rec)[0]).float()[1]
        per_head = [f"{rel(od[:, h], o_r[:, h]):.1e}" for h in range(H6)]
        print(f"[chunked] RESULT T={T} one shot: o relerr {rel(od, o_r):.3e} (per head {per_head}), "
              f"state relerr {rel(Sd, S_r):.3e}", flush=True)
        ok = rel(od, o_r) < 5e-3 and rel(Sd, S_r) < 5e-3
        # continuation: [0, T/2) then [T/2, T) from the slot
        h1 = T // 2
        d1 = to_dev(mesh, q[:h1], k[:h1], v[:h1], glog[:h1], beta[:h1])
        d2 = to_dev(mesh, q[h1:], k[h1:], v[h1:], glog[h1:], beta[h1:])
        gdr(*d1, st, 2, 0)
        o2 = gdr(*d2, st, 2, h1)
        od2 = ttnn.to_torch(ttnn.get_device_tensors(o2)[0]).float().reshape(T - h1, H6, 64)
        Sd2 = ttnn.to_torch(ttnn.get_device_tensors(st.rec)[0]).float()[2]
        print(f"[chunked] RESULT continuation [0,{h1}) + [{h1},{T}): o relerr {rel(od2, o_r[h1:]):.3e}, "
              f"state relerr {rel(Sd2, S_r):.3e}", flush=True)
        ok = ok and rel(od2, o_r[h1:]) < 5e-3 and rel(Sd2, S_r) < 5e-3
        for L in [int(x) for x in a.time.split(",") if x]:
            q, k, v, glog, beta = inputs(L, 1)
            dev = to_dev(mesh, q, k, v, glog, beta)
            for _ in range(2):
                ttnn.deallocate(gdr(*dev, st, 0, 0))
            ttnn.synchronize_device(mesh)
            marks = []

            def mark(name):
                ttnn.synchronize_device(mesh)
                marks.append((name, time.time()))
            n = 5
            tt = {}
            for _ in range(n):
                ttnn.synchronize_device(mesh)
                t0 = time.time()
                marks.clear()
                ttnn.deallocate(gdr(*dev, st, 0, 0, timer=mark))
                prev = t0
                for name, t in marks:
                    tt[name] = tt.get(name, 0) + (t - prev) / n
                    prev = t
            print(f"[chunked] RESULT time T={L}: total {1e3 * sum(tt.values()):.2f} ms | "
                  + " ".join(f"{k} {1e3 * v:.2f}" for k, v in tt.items()), flush=True)
        print(f"[chunked] {'PASS' if ok else 'FAIL'}", flush=True)
        if not ok:
            sys.exit(1)
    finally:
        ttnn.close_mesh_device(mesh)


if __name__ == "__main__":
    main()
