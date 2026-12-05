# SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
# SPDX-License-Identifier: Apache-2.0
"""Prefill GR head kernel (tt/prefill_gr.PfGrHead, kernels/prefill/pf_grh*) vs an fp32 torch reference and vs the
ttnn path it replaces (4 rms_norm + 4 multiply + 4 typecast + concat), on random branch tensors with per-row scales
spanning 1e-2 .. 1e2; the inject folded into the head (PFGH_INJ, Opts.gr_inj) == PfInject then the head, bitwise
(r in place, n fp32, n16); then timing of both paths at each --time-Sl (local rows per chip), and inject + head vs
the folded head.

  tools/devjob.sh pf_grh 600 python -m models.autoports.qwen_qwen4_35b_a3b.tests.test_prefill_grh
"""

from __future__ import annotations

import argparse
import os
import sys
import time

import torch

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", "..", "..")))

import ttnn  # noqa: E402
from models.autoports.qwen_qwen4_35b_a3b.tt.mk.mesh import close_mesh, open_mesh  # noqa: E402
from models.autoports.qwen_qwen4_35b_a3b.tt.prefill_gr import PfGrHead, PfGrMid, PfInject  # noqa: E402
from models.autoports.qwen_qwen4_35b_a3b.tt.prefill_ref import stats  # noqa: E402

H, EPS = 2048, 1e-6


def ttnn_head(r, w):
    ck = ttnn.WormholeComputeKernelConfig(math_fidelity=ttnn.MathFidelity.HiFi4, math_approx_mode=False,
                                          fp32_dest_acc_en=True, packer_l1_acc=True)  # fmt: skip
    D = ttnn.DRAM_MEMORY_CONFIG
    ns = []
    for b in range(4):
        n = ttnn.rms_norm(r[b], epsilon=EPS, compute_kernel_config=ck, memory_config=D)
        ns.append(ttnn.multiply(n, w[b], memory_config=D))
        ttnn.deallocate(n)
    t16 = [ttnn.typecast(n, ttnn.bfloat16) for n in ns]
    n16 = ttnn.concat(t16, dim=3, memory_config=D)
    for t in t16:
        ttnn.deallocate(t)
    return n16, ns


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--Sl", type=int, default=1024)
    ap.add_argument("--time-Sl", type=int, nargs="*", default=[1024, 2048, 8192])
    ap.add_argument("--reps", type=int, default=5)
    a = ap.parse_args()
    g = torch.Generator().manual_seed(0)
    mesh = open_mesh()
    ok = True
    try:
        rep = lambda t, dt=ttnn.float32: ttnn.to_device(  # noqa: E731
            ttnn.from_torch(t, dtype=dt, layout=ttnn.TILE_LAYOUT, mesh_mapper=ttnn.ReplicateTensorToMesh(mesh)),
            mesh, memory_config=ttnn.DRAM_MEMORY_CONFIG)  # fmt: skip
        Sl = a.Sl
        rh = [torch.randn(Sl, H, generator=g) * torch.exp(torch.randn(Sl, 1, generator=g) * 1.5) for _ in range(4)]
        wh = [1.0 + 0.3 * torch.randn(H, generator=g) for _ in range(4)]
        r = [rep(t.reshape(1, 1, Sl, H)) for t in rh]
        w = [rep(t.reshape(1, 1, 1, H)) for t in wh]
        ref = [t / torch.sqrt((t.double() ** 2).mean(-1, keepdim=True) + EPS).float() * wb for t, wb in zip(rh, wh)]
        ref16 = torch.cat([t.bfloat16() for t in ref], -1)
        grh = PfGrHead(mesh)
        n16, ns = grh.run(r, w)
        t16, tns = ttnn_head(r, w)
        for c, (d16, dt16) in enumerate(zip(ttnn.get_device_tensors(n16), ttnn.get_device_tensors(t16))):
            d16 = ttnn.to_torch(d16).reshape(Sl, 4 * H)
            dt16 = ttnn.to_torch(dt16).reshape(Sl, 4 * H)
            for b in range(4):
                dn = ttnn.to_torch(ttnn.get_device_tensors(ns[b])[c]).reshape(Sl, H)
                tn = ttnn.to_torch(ttnn.get_device_tensors(tns[b])[c]).reshape(Sl, H)
                rel_k = ((dn - ref[b]).abs() / ref[b].abs().clamp_min(1e-3)).max().item()
                rel_t = ((tn - ref[b]).abs() / ref[b].abs().clamp_min(1e-3)).max().item()
                sk, st = stats(dn, ref[b]), stats(tn, ref[b])
                print(f"chip {c} branch {b}: n fp32 kernel pcc {sk['pcc']:.9f} rel {sk['rel']:.2e} max rel "
                      f"{rel_k:.2e} | ttnn path pcc {st['pcc']:.9f} rel {st['rel']:.2e} max rel {rel_t:.2e}")  # fmt: skip
                ok &= sk["rel"] <= max(2 * st["rel"], 1e-6) and sk["pcc"] > 0.999999
            # bf16: kernel vs reference rounding (fraction of elements differing by > 1 bf16 ulp)
            ulp = (ref16.float().abs() * 2.0**-7).clamp_min(1e-30)
            fk = ((d16.float() - ref16.float()).abs() > ulp).float().mean().item()
            ft = ((dt16.float() - ref16.float()).abs() > ulp).float().mean().item()
            eq = (d16 == ref16).float().mean().item()
            print(f"chip {c} n16: == bf16(ref) {eq:.5f}, > 1 ulp: kernel {fk:.2e}, ttnn path {ft:.2e}")
            ok &= fk <= max(2 * ft, 1e-5)
        for t in r + ns + tns + [n16, t16]:  # w is kept for the timing
            ttnn.deallocate(t)
        # GR middle: d -> h16 = bf16(silu(d / 4)), c = 2 sigmoid(d / 4), vs torch fp32 and vs the ttnn ops it replaces
        dh = torch.randn(Sl, 288, generator=g) * 6
        d = rep(dh.reshape(1, 1, Sl, 288))
        grm = PfGrMid(mesh)
        kh, kc = grm.run(d)
        th = ttnn.typecast(ttnn.silu(ttnn.multiply(ttnn.slice(d, [0, 0, 0, 0], [1, 1, Sl, 256]), 0.25)), ttnn.bfloat16)
        tc = ttnn.multiply(ttnn.sigmoid(ttnn.multiply(ttnn.slice(d, [0, 0, 0, 256], [1, 1, Sl, 288]), 0.25)), 2.0)
        rh = torch.nn.functional.silu(dh[:, :256] / 4)
        rc = 2 * torch.sigmoid(dh[:, 256:] / 4)
        errs = {}
        for nm, (a_, b_) in (("kernel", (kh, kc)), ("ttnn", (th, tc))):
            hh = ttnn.to_torch(ttnn.get_device_tensors(a_)[0]).reshape(Sl, 256).float()
            cc = ttnn.to_torch(ttnn.get_device_tensors(b_)[0]).reshape(Sl, 32).float()
            eh = ((hh - rh).abs() / rh.abs().clamp_min(1e-2)).max().item()
            ec = ((cc - rc).abs() / rc.abs().clamp_min(1e-3)).max().item()
            print(f"GR mid {nm}: h16 max rel err {eh:.2e} (bf16 ulp 3.9e-3), c max rel err {ec:.2e}")
            errs[nm] = (eh, ec)
        # no worse than the ttnn ops it replaces (or within 1 bf16 ulp / 1e-5)
        ok &= errs["kernel"][0] <= max(1.5 * errs["ttnn"][0], 4e-3) and errs["kernel"][1] <= max(
            1.5 * errs["ttnn"][1], 1e-5
        )
        for t in (d, kh, kc, th, tc):
            ttnn.deallocate(t)
        # inject folded into the head == PfInject then PfGrHead, bitwise (r updated in place, n, n16)
        Sl = a.Sl
        inj = PfInject(mesh)
        r0 = [torch.randn(Sl, H, generator=g) * torch.exp(torch.randn(Sl, 1, generator=g)) for _ in range(4)]
        yh = torch.randn(Sl, H, generator=g)
        chh = torch.rand(Sl, 32, generator=g) * 2
        res = []
        for fold in (False, True):
            rr_ = [rep(t.reshape(1, 1, Sl, H)) for t in r0]
            y_, c_ = rep(yh.reshape(1, 1, Sl, H)), rep(chh.reshape(1, 1, Sl, 32))
            if fold:
                n16, ns = grh.run(rr_, w, inj=(y_, c_))
            else:
                inj.run(rr_, y_, c_)
                n16, ns = grh.run(rr_, w)
            ttnn.synchronize_device(mesh)
            res.append([[ttnn.to_torch(t) for t in ttnn.get_device_tensors(x)] for x in rr_ + ns + [n16]])
            for t in rr_ + ns + [n16, y_, c_]:
                ttnn.deallocate(t)
        same = all(torch.equal(u, v) for a_, b_ in zip(*res) for u, v in zip(a_, b_))
        refr = [t + yh * chh[:, b : b + 1] for b, t in enumerate(r0)]
        rmax = max((res[1][b][0].reshape(Sl, H) - refr[b]).abs().max().item() for b in range(4))
        print(f"inject folded into the head (Sl {Sl}): r / n / n16 bitwise == inject + head: {same}; r vs torch "
              f"y * c + r max |d| {rmax:.2e}", flush=True)  # fmt: skip
        ok &= same
        for Sl in a.time_Sl:
            r = [ttnn.full([1, 1, Sl, H], 0.5 + 0.1 * b, dtype=ttnn.float32, layout=ttnn.TILE_LAYOUT, device=mesh,
                           memory_config=ttnn.DRAM_MEMORY_CONFIG) for b in range(4)]  # fmt: skip
            tm = {}
            for nm, fn in (("kernel", lambda: grh.run(r, w)), ("ttnn", lambda: ttnn_head(r, w))):
                outs = fn()
                ttnn.synchronize_device(mesh)
                t0 = time.time()
                for _ in range(a.reps):
                    for t in [outs[0]] + list(outs[1]):
                        ttnn.deallocate(t)
                    outs = fn()
                ttnn.synchronize_device(mesh)
                tm[nm] = (time.time() - t0) / a.reps * 1e3
                for t in [outs[0]] + list(outs[1]):
                    ttnn.deallocate(t)
            y_ = ttnn.full([1, 1, Sl, H], 0.25, dtype=ttnn.float32, layout=ttnn.TILE_LAYOUT, device=mesh,
                           memory_config=ttnn.DRAM_MEMORY_CONFIG)  # fmt: skip
            c_ = ttnn.full([1, 1, Sl, 32], 0.5, dtype=ttnn.float32, layout=ttnn.TILE_LAYOUT, device=mesh,
                           memory_config=ttnn.DRAM_MEMORY_CONFIG)  # fmt: skip
            for nm, fn in (("inject + head", lambda: (inj.run(r, y_, c_), grh.run(r, w))[1]),
                           ("folded head", lambda: grh.run(r, w, inj=(y_, c_)))):  # fmt: skip
                outs = fn()
                ttnn.synchronize_device(mesh)
                t0 = time.time()
                for _ in range(a.reps):
                    for t in [outs[0]] + list(outs[1]):
                        ttnn.deallocate(t)
                    outs = fn()
                ttnn.synchronize_device(mesh)
                tm[nm] = (time.time() - t0) / a.reps * 1e3
                for t in [outs[0]] + list(outs[1]):
                    ttnn.deallocate(t)
            ttnn.deallocate(y_)
            ttnn.deallocate(c_)
            print(f"Sl {Sl}: inject + head {tm['inject + head']:.3f} ms, folded head {tm['folded head']:.3f} ms")
            byt = 4 * Sl * H * 4 * 2 + Sl * 4 * H * 2
            print(f"Sl {Sl}: GR head kernel {tm['kernel']:.3f} ms, ttnn path {tm['ttnn']:.3f} ms; kernel DRAM bytes "
                  f"{byt / 1e6:.0f} MB = {byt / 512e9 * 1e3:.3f} ms at 512 GB/s")  # fmt: skip
            for t in r:
                ttnn.deallocate(t)
    finally:
        close_mesh(mesh)
    print("PASS" if ok else "FAIL")
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
