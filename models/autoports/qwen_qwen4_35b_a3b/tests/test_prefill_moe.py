#!/usr/bin/env python3
"""tt/prefill_moe.py (one-program routed experts) vs torch (bf16 checkpoint weights, chip 0's half of the
intermediate dim), layer 0, then a timing at T=4096 with uniform random routing.
Run through tools/devjob.sh:  python -u tests/test_prefill_moe.py"""
import os
import sys
import time

import numpy as np
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
MODEL = os.path.dirname(HERE)
sys.path.insert(0, os.path.join(MODEL, "reference"))
sys.path.insert(0, os.path.join(MODEL, "tt"))
sys.path.insert(0, MODEL)

from prefill_moe import PrefillMoE, route_layout  # noqa: E402
from tt.fused.common import open_q4_mesh  # noqa: E402
from weights import WeightLoader, load_moe  # noqa: E402

import ttnn  # noqa: E402


def pcc(a, b):
    a, b = a.double().flatten(), b.double().flatten()
    a, b = a - a.mean(), b - b.mean()
    return float(a @ b / (a.norm() * b.norm()))


def main():
    md = open_q4_mesh()
    try:
        L = WeightLoader(md)
        c = L.cfg
        m = load_moe(L, 0)
        P = PrefillMoE(md)
        rep = ttnn.ReplicateTensorToMesh(md)
        host = lambda t: ttnn.to_torch(ttnn.get_device_tensors(t)[0]).float()  # noqa: E731
        torch.manual_seed(0)
        rng = np.random.default_rng(0)
        # correctness: 200 tokens over experts 0..11 (counts 0..~140 rows: items of 1..4 row tiles)
        T, K = 200, 8
        ids = np.stack([rng.choice(12, K, replace=False) for _ in range(T)])
        x = (torch.randn(T, c.hidden) * 0.5).bfloat16()
        gidx, pos_of, items, R = route_layout(ids, c.n_experts)
        xs = x[torch.as_tensor(gidx)].reshape(1, 1, R, c.hidden)
        xs_d = ttnn.from_torch(xs, dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=md, mesh_mapper=rep)
        dn = P.run(xs_d, m["Wegu"], m["Wed"], items, R)
        out = host(dn)[0, 0]
        gu = L.raw("layers.0.mlp.experts.gate_up_proj")  # [E, 2I, H]
        dw = L.raw("layers.0.mlp.experts.down_proj")  # [E, H, I]
        I = c.moe_inter // 2
        ref = torch.zeros(R, c.hidden)
        valid = torch.zeros(R, dtype=torch.bool)
        for e in range(12):
            rows = torch.as_tensor(pos_of.reshape(T, K)[ids == e])
            if len(rows) == 0:
                continue
            xe = xs[0, 0, rows].float()
            g = xe @ gu[e, :I].float().T
            u = xe @ gu[e, c.moe_inter : c.moe_inter + I].float().T
            ref[rows] = (torch.nn.functional.silu(g) * u) @ dw[e, :, :I].float().T
            valid[rows] = True
        p = pcc(out[valid], ref[valid])
        rel = float((out[valid] - ref[valid]).norm() / ref[valid].norm())
        print(f"items {len(items)} R {R}: pcc {p:.6f} rel {rel:.4f}", flush=True)
        # in-place row gather (x_rm + gidx) must give the same rows bit for bit
        Tp = -(-T // 32) * 32
        xr = torch.zeros(Tp, c.hidden).bfloat16()
        xr[:T] = x
        xr_d = ttnn.from_torch(xr, dtype=ttnn.bfloat16, layout=ttnn.ROW_MAJOR_LAYOUT, device=md, mesh_mapper=rep)
        gi_d = ttnn.from_torch(
            torch.as_tensor(gidx, dtype=torch.int32).reshape(R // 32, 32),
            dtype=ttnn.uint32,
            layout=ttnn.ROW_MAJOR_LAYOUT,
            device=md,
            mesh_mapper=rep,
        )
        out_g = host(P.run(xr_d, m["Wegu"], m["Wed"], items, R, gidx=gi_d))[0, 0]
        same = bool(torch.equal(out_g[valid], out[valid]))
        print(f"gather path identical: {same}", flush=True)
        print("PASS" if p > 0.999 and same else "FAIL", flush=True)
        # timing: T=4096 uniform routing
        T = 4096
        ids = np.stack([rng.choice(c.n_experts, K, replace=False) for _ in range(T)])
        gidx, pos_of, items, R = route_layout(ids, c.n_experts)
        xs_d = ttnn.from_torch(
            torch.randn(1, 1, R, c.hidden).bfloat16(),
            dtype=ttnn.bfloat16,
            layout=ttnn.TILE_LAYOUT,
            device=md,
            mesh_mapper=rep,
        )
        xr_d = ttnn.from_torch(
            torch.randn(T, c.hidden).bfloat16(),
            dtype=ttnn.bfloat16,
            layout=ttnn.ROW_MAJOR_LAYOUT,
            device=md,
            mesh_mapper=rep,
        )
        gi_d = ttnn.from_torch(
            torch.as_tensor(gidx, dtype=torch.int32).reshape(R // 32, 32),
            dtype=ttnn.uint32,
            layout=ttnn.ROW_MAJOR_LAYOUT,
            device=md,
            mesh_mapper=rep,
        )
        for tag, args in (("xs", (xs_d,)), ("gather", (xr_d,))):
            for it in range(3):
                ttnn.synchronize_device(md)
                t0 = time.perf_counter()
                dn = P.run(args[0], m["Wegu"], m["Wed"], items, R, gidx=gi_d if tag == "gather" else None)
                ttnn.synchronize_device(md)
                print(
                    f"[time T=4096 {tag}] items {len(items)} R {R}: {(time.perf_counter() - t0) * 1e3:.3f} ms",
                    flush=True,
                )
                ttnn.deallocate(dn)
    finally:
        ttnn.close_mesh_device(md)


if __name__ == "__main__":
    main()
