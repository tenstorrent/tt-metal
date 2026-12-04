# SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
# SPDX-License-Identifier: Apache-2.0
"""Prefill routed-experts kernel on the decode bank layout (tt/prefill_xp.py) vs a torch reference (bf8-quantised
weights, bf16 x, fp32 math, bf16 act) on random weights and random top-8 routes of --S tokens, per chip; then timing
(--reps) at --S and at each --time-S (no reference: constant x), against the experts' FPU and weight-byte floors.

  tools/devjob.sh pf_xp 900 python models/autoports/qwen_qwen4_35b_a3b/tests/test_prefill_xp.py --S 1024
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time

import torch

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", "..", "..")))

import ttnn  # noqa: E402
from models.autoports.qwen_qwen4_35b_a3b.tt.mk.mesh import close_mesh, open_mesh  # noqa: E402
from models.autoports.qwen_qwen4_35b_a3b.tt.prefill import expert_plan  # noqa: E402
from models.autoports.qwen_qwen4_35b_a3b.tt.prefill_ref import stats  # noqa: E402
from models.autoports.qwen_qwen4_35b_a3b.tt.prefill_xp import PfExperts, bank_tensor  # noqa: E402

E, H, I = 256, 2048, 128


def q8(w):
    t = ttnn.from_torch(w.float(), dtype=ttnn.bfloat8_b, layout=ttnn.TILE_LAYOUT)
    return ttnn.to_torch(t).float()


def routes(S, g):
    return torch.rand(S, E, generator=g).topk(8, dim=-1).indices


def timed(fn, reps):
    fn()
    ttnn.synchronize_device(fn.mesh)
    t0 = time.time()
    for _ in range(reps):
        fn()
    ttnn.synchronize_device(fn.mesh)
    return (time.time() - t0) / reps


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--S", type=int, default=1024)
    ap.add_argument("--time-S", type=int, nargs="*", default=[4096, 32768])
    ap.add_argument("--reps", type=int, default=5)
    ap.add_argument("--mb", type=int, default=8)
    ap.add_argument("--fid", default="hifi4")
    ap.add_argument("--chips", type=int, default=4, help="chips checked against the reference")
    ap.add_argument("--out", default="")
    a = ap.parse_args()
    g = torch.Generator().manual_seed(0)
    gus = [(torch.randn(E, H, 2 * I, generator=g) * 0.03).bfloat16() for _ in range(4)]
    dns = [(torch.randn(E, I, H, generator=g) * 0.05).bfloat16() for _ in range(4)]
    mesh = open_mesh()
    res = dict(S=a.S, mb=a.mb, fid=a.fid)
    ok = True
    try:
        wt = bank_tensor(mesh, gus, dns)
        # the on-device relayout (standard xp_gu / xp_dn -> bank layout) must give the same bytes
        from models.autoports.qwen_qwen4_35b_a3b.tt.prefill_gather import ExpertsToBank

        def std(ts):
            h = ttnn.from_torch(torch.stack([t.float() for t in ts])[:, None], dtype=ttnn.bfloat8_b,
                                layout=ttnn.TILE_LAYOUT, mesh_mapper=ttnn.ShardTensorToMesh(mesh, dim=0))  # fmt: skip
            return ttnn.to_device(h, mesh, memory_config=ttnn.DRAM_MEMORY_CONFIG)

        sgu, sdn = std(gus), std(dns)
        t0 = time.time()
        wt2 = ExpertsToBank(mesh)(sgu, sdn)
        ttnn.synchronize_device(mesh)
        t_conv = time.time() - t0
        a0 = ttnn.to_torch(ttnn.get_device_tensors(wt)[1])
        a1 = ttnn.to_torch(ttnn.get_device_tensors(wt2)[1])
        same = bool(torch.equal(a0, a1))
        if not same:  # where: per bank (32 columns) and tile class (gate / up / down) of the first experts
            t0_, t1_ = a0.reshape(-1, 96, 32, 8, 32), a1.reshape(-1, 96, 32, 8, 32)
            for b in range(8):
                eq = [(t0_[:4, r0:r1, :, b] == t1_[:4, r0:r1, :, b]).float().mean().item()
                      for r0, r1 in ((0, 32), (32, 64), (64, 96))]  # fmt: skip
                print(f"  bank {b}: equal fraction gate {eq[0]:.3f} up {eq[1]:.3f} down {eq[2]:.3f}")
            print("  bank tensor shape", list(a0.shape), "sample", a0[0, :4].tolist(), a1[0, :4].tolist())
        res["relayout_equal"], res["relayout_s"] = same, t_conv
        print(f"relayout to bank layout: equal {same} ({t_conv:.3f} s incl. compile)")
        ok &= same
        for t in (sgu, sdn, wt2):
            ttnn.deallocate(t)
        xp = PfExperts(mesh, wt, mb=a.mb, fid=a.fid)
        ids = routes(a.S, g)
        plan, idx, _ = expert_plan(ids, a.S, (a.S + 127) // 128 * 128)
        npad = idx.numel()
        x = torch.randn(npad, H, generator=g).bfloat16()
        xg = ttnn.from_torch(x.reshape(1, 1, npad, H), dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT,
                             mesh_mapper=ttnn.ReplicateTensorToMesh(mesh))  # fmt: skip
        xg = ttnn.to_device(xg, mesh, memory_config=ttnn.DRAM_MEMORY_CONFIG)
        y = xp.run(xg, plan)
        yd = [ttnn.to_torch(t) for t in ttnn.get_device_tensors(y)]
        for c in range(a.chips):
            ref = torch.zeros(npad, H)
            for e, r0, nr, n in plan:
                gu, dn = q8(gus[c][e]), q8(dns[c][e])
                h = x[r0 : r0 + n].float() @ gu
                act = (torch.nn.functional.silu(h[:, :I]) * h[:, I:]).bfloat16().float()
                ref[r0 : r0 + n] = act @ dn
            real = torch.cat([torch.arange(r0, r0 + n) for e, r0, nr, n in plan])
            s = stats(yd[c].reshape(npad, H)[real], ref[real])
            res[f"chip{c}"] = s
            print(f"chip {c}: pcc {s['pcc']:.6f} rel {s['rel']:.2e} gain {s['gain']:.5f}")
            ok &= s["pcc"] > 0.9999 and abs(s["gain"] - 1) < 2e-3
        ttnn.deallocate(xg)
        ttnn.deallocate(y)
        for S in a.time_S:
            plan, idx, _ = expert_plan(routes(S, g), S, (S + 127) // 128 * 128)
            npad = idx.numel()
            xg = ttnn.full([1, 1, npad, H], 0.01, dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=mesh,
                           memory_config=ttnn.DRAM_MEMORY_CONFIG)  # fmt: skip
            y = ttnn.empty([1, 1, npad, H], ttnn.float32, ttnn.TILE_LAYOUT, mesh, ttnn.DRAM_MEMORY_CONFIG)

            def fn():
                xp.run(xg, plan, y=y)

            fn.mesh = mesh
            dt = timed(fn, a.reps)
            rt = npad // 32
            cyc = {"lofi": 16, "hifi2": 32, "hifi3": 48, "hifi4": 64}[a.fid]
            fpu = rt * (64 * 8 + 4 * 64) * cyc / (110 * 1350e6)
            dram = E * 768 * 1088 / 512e9
            nmax = max(len(p) for p in xp.last_items)
            res[f"t{S}"] = dict(ms=dt * 1e3, fpu_ms=fpu * 1e3, w_ms=dram * 1e3, rows=npad, max_items=nmax)
            print(f"S {S}: rows {npad} {dt * 1e3:.3f} ms/layer; FPU floor ({a.fid}) {fpu * 1e3:.3f} ms, weight bytes "
                  f"{dram * 1e3:.3f} ms, util {max(fpu, dram) / dt:.3f}; items/core max {nmax}")  # fmt: skip
            ttnn.deallocate(xg)
            ttnn.deallocate(y)
    finally:
        close_mesh(mesh)
    print("PASS" if ok else "FAIL")
    if a.out:
        json.dump(res, open(a.out, "w"), indent=1)
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
