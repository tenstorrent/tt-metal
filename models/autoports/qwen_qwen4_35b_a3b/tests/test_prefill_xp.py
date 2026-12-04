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
from models.autoports.qwen_qwen4_35b_a3b.tt.prefill_xp import (  # noqa: E402
    PfCombine,
    PfCombineRM,
    PfExperts,
    bank_tensor,
    rm_table,
    scatter_tables,
)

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
    ap.add_argument("--mb", type=int, default=12)
    ap.add_argument("--fid", default="hifi4")
    ap.add_argument("--chips", type=int, default=4, help="chips checked against the reference")
    ap.add_argument("--out", default="")
    a = ap.parse_args()
    g = torch.Generator().manual_seed(0)
    gus = [(torch.randn(E, H, 2 * I, generator=g) * 0.03).bfloat16() for _ in range(4)]
    dns = [(torch.randn(E, I, H, generator=g) * 0.05).bfloat16() for _ in range(4)]
    mesh = open_mesh(trace_region_size=64 << 20)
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
        same = bool(torch.equal(a0.reshape(-1), a1.reshape(-1)))
        if not same:  # where: first differing tile (expert, tile, bank)
            t0_, t1_ = a0.reshape(-1, 96, 32, 8, 32), a1.reshape(-1, 96, 32, 8, 32)
            bad = ((t0_ != t1_).any(dim=(2, 4))).nonzero()
            print(f"  {bad.shape[0]} differing tiles of {t0_.shape[0] * 96 * 8}; first (expert, tile, bank): "
                  f"{bad[:8].tolist()}; experts touched {bad[:, 0].unique().numel()}")  # fmt: skip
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
        # scatter to token-major slabs + combine (shared y + sum_k w_k slab_k), S not a multiple of 128
        comb = PfCombine(mesh)
        S = a.S - 24
        Sp = (S + 127) // 128 * 128
        ids, wts = routes(S, g), torch.rand(S, 8, generator=g)
        idf, plan, idx, dst, wk, wsr = scatter_tables(ids, wts, S, Sp)
        xa = torch.randn(Sp, H, generator=g).bfloat16()
        ysh = torch.randn(Sp, H, generator=g) * 0.1

        def rep(t, dt, layout=ttnn.TILE_LAYOUT):
            h = ttnn.from_torch(t, dtype=dt, layout=layout, mesh_mapper=ttnn.ReplicateTensorToMesh(mesh))
            return ttnn.to_device(h, mesh, memory_config=ttnn.DRAM_MEMORY_CONFIG)

        npad = idx.numel()
        xg = rep(xa[idx].reshape(1, 1, npad, H), ttnn.bfloat16)
        dst_t = rep(dst.reshape(npad // 32, 32).to(torch.int32), ttnn.uint32, ttnn.ROW_MAJOR_LAYOUT)
        wt_t = rep(wk, ttnn.float32, ttnn.ROW_MAJOR_LAYOUT)
        ysh_t = rep(ysh.reshape(1, 1, Sp, H), ttnn.float32)
        slabs = ttnn.empty([1, 1, 8 * Sp + 32, H], ttnn.float32, ttnn.TILE_LAYOUT, mesh, ttnn.DRAM_MEMORY_CONFIG)
        xp.run(xg, plan, y=slabs, dst=dst_t)
        out = comb.run(slabs, wt_t, ysh_t)
        od = [ttnn.to_torch(t).reshape(Sp, H) for t in ttnn.get_device_tensors(out)]
        refs = []
        for c in range(a.chips):
            ref = ysh.clone()
            refs.append(ref)
            for k in range(8):
                for e in idf[:S, k].unique().tolist():
                    tk = (idf[:S, k] == e).nonzero()[:, 0]
                    h = xa[tk].float() @ q8(gus[c][e])
                    act = (torch.nn.functional.silu(h[:, :I]) * h[:, I:]).bfloat16().float()
                    ref[tk] += wts[tk, k : k + 1] * (act @ q8(dns[c][e]))
            st = stats(od[c][:S], ref[:S])
            pad_ok = bool(torch.isfinite(od[c]).all())
            res[f"comb_chip{c}"] = dict(st, pad_finite=pad_ok)
            print(f"scatter+combine chip {c}: pcc {st['pcc']:.6f} rel {st['rel']:.2e} gain {st['gain']:.5f} "
                  f"finite {pad_ok}")  # fmt: skip
            ok &= st["pcc"] > 0.9999 and abs(st["gain"] - 1) < 2e-3 and pad_ok
        # row-major bf16 weighted slabs + tilizing combine (the pipeline default)
        combr = PfCombineRM(mesh)
        tab_t = rep(rm_table(dst, wsr), ttnn.uint32, ttnn.ROW_MAJOR_LAYOUT)
        slr = ttnn.empty([1, 1, 8 * Sp + 32, H], ttnn.bfloat16, ttnn.ROW_MAJOR_LAYOUT, mesh, ttnn.DRAM_MEMORY_CONFIG)
        xp.run(xg, plan, y=slr, dst=tab_t, rm=True)
        out2 = combr.run(slr, ysh_t)
        od2 = [ttnn.to_torch(t).reshape(Sp, H) for t in ttnn.get_device_tensors(out2)]
        for c in range(a.chips):
            st = stats(od2[c][:S], refs[c][:S])
            res[f"combr_chip{c}"] = st
            print(f"rm scatter+combine chip {c}: pcc {st['pcc']:.6f} rel {st['rel']:.2e} gain {st['gain']:.5f}")
            ok &= st["pcc"] > 0.9999 and abs(st["gain"] - 1) < 2e-3
        # item lists from a DRAM table (fixed runtime args, traceable) == runtime-arg items, bitwise
        xpd = PfExperts(mesh, wt, mb=a.mb, fid=a.fid, items_dram=True)
        items = xpd.items_buffer()
        slr2 = ttnn.empty([1, 1, 8 * Sp + 32, H], ttnn.bfloat16, ttnn.ROW_MAJOR_LAYOUT, mesh, ttnn.DRAM_MEMORY_CONFIG)
        xpd.run(xg, plan, y=slr2, dst=tab_t, rm=True, items=items)
        out3 = combr.run(slr2, ysh_t)
        same = all(torch.equal(ttnn.to_torch(t).reshape(Sp, H), od2[c])
                   for c, t in enumerate(ttnn.get_device_tensors(out3)))  # fmt: skip
        res["items_dram_equal"] = same
        print(f"items from DRAM == items in runtime args: {same}")
        ok &= same
        # x rows read in the kernel from the row-major activations (no gathered copy) == gathered x, bitwise
        xa_t = rep(xa.reshape(Sp, H), ttnn.bfloat16, ttnn.ROW_MAJOR_LAYOUT)
        tab3 = rep(rm_table(dst, wsr, idx), ttnn.uint32, ttnn.ROW_MAJOR_LAYOUT)
        slr3 = ttnn.empty([1, 1, 8 * Sp + 32, H], ttnn.bfloat16, ttnn.ROW_MAJOR_LAYOUT, mesh, ttnn.DRAM_MEMORY_CONFIG)
        xp.run(xa_t, plan, y=slr3, dst=tab3, rm=True, xrm=True)
        out4 = combr.run(slr3, ysh_t)
        same = all(torch.equal(ttnn.to_torch(t).reshape(Sp, H), od2[c])
                   for c, t in enumerate(ttnn.get_device_tensors(out4)))  # fmt: skip
        res["xrm_equal"] = same
        print(f"x rows read in-kernel (row-major) == gathered x: {same}")
        ok &= same
        for t in (xg, dst_t, wt_t, ysh_t, slabs, out, tab_t, slr, out2, slr2, out3, items, xa_t, tab3, slr3, out4):
            ttnn.deallocate(t)
        for S in a.time_S:
            Sp = S
            idf, plan, idx, dst, wk, wsr = scatter_tables(routes(S, g), torch.rand(S, 8, generator=g), S, Sp)
            npad = idx.numel()
            xg = ttnn.full([1, 1, npad, H], 0.01, dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=mesh,
                           memory_config=ttnn.DRAM_MEMORY_CONFIG)  # fmt: skip
            y = ttnn.empty([1, 1, npad, H], ttnn.float32, ttnn.TILE_LAYOUT, mesh, ttnn.DRAM_MEMORY_CONFIG)
            dst_t = rep(dst.reshape(npad // 32, 32).to(torch.int32), ttnn.uint32, ttnn.ROW_MAJOR_LAYOUT)
            wt_t = rep(wk, ttnn.float32, ttnn.ROW_MAJOR_LAYOUT)
            ysh_t = ttnn.full([1, 1, Sp, H], 0.0, dtype=ttnn.float32, layout=ttnn.TILE_LAYOUT, device=mesh,
                              memory_config=ttnn.DRAM_MEMORY_CONFIG)  # fmt: skip
            slabs = ttnn.empty([1, 1, 8 * Sp + 32, H], ttnn.float32, ttnn.TILE_LAYOUT, mesh, ttnn.DRAM_MEMORY_CONFIG)
            out = ttnn.empty([1, 1, Sp, H], ttnn.float32, ttnn.TILE_LAYOUT, mesh, ttnn.DRAM_MEMORY_CONFIG)

            def f_sorted():
                xp.run(xg, plan, y=y)

            def f_scatter():
                xp.run(xg, plan, y=slabs, dst=dst_t)

            def f_comb():
                comb.run(slabs, wt_t, ysh_t, out=out)

            tab_t = rep(rm_table(dst, wsr), ttnn.uint32, ttnn.ROW_MAJOR_LAYOUT)
            slr = ttnn.empty(
                [1, 1, 8 * Sp + 32, H], ttnn.bfloat16, ttnn.ROW_MAJOR_LAYOUT, mesh, ttnn.DRAM_MEMORY_CONFIG
            )

            def f_rm():
                xp.run(xg, plan, y=slr, dst=tab_t, rm=True)

            def f_combr():
                combr.run(slr, ysh_t, out=out)

            xa_t = ttnn.full([Sp, H], 0.01, dtype=ttnn.bfloat16, layout=ttnn.ROW_MAJOR_LAYOUT, device=mesh,
                             memory_config=ttnn.DRAM_MEMORY_CONFIG)  # fmt: skip
            tab3 = rep(rm_table(dst, wsr, idx), ttnn.uint32, ttnn.ROW_MAJOR_LAYOUT)

            def f_xrm():
                xp.run(xa_t, plan, y=slr, dst=tab3, rm=True, xrm=True)

            def probe(defs):
                def f():
                    os.environ["PFXP_PROBE"] = defs
                    try:
                        xp.run(xa_t, plan, y=slr, dst=tab3, rm=True, xrm=True)
                    finally:
                        os.environ.pop("PFXP_PROBE", None)

                return f

            def f_gather():  # what xrm replaces: the ttnn.embedding gather of the sorted x rows
                ttnn.deallocate(ttnn.embedding(idx_t, xa_t, layout=ttnn.TILE_LAYOUT,
                                               memory_config=ttnn.DRAM_MEMORY_CONFIG))  # fmt: skip

            idx_t = rep(idx.reshape(1, npad).to(torch.int32), ttnn.uint32, ttnn.ROW_MAJOR_LAYOUT)

            tm = {}
            for nm, fn in (("sorted", f_sorted), ("scatter", f_scatter), ("combine", f_comb), ("rm", f_rm),
                           ("combine_rm", f_combr), ("rm_xrm", f_xrm), ("x_gather", f_gather),
                           ("xrm_no_w", probe("PFXP_PROBE_NOW")), ("xrm_no_y", probe("PFXP_PROBE_NOY")),
                           ("xrm_no_w_y", probe("PFXP_PROBE_NOW,PFXP_PROBE_NOY"))):  # fmt: skip
                fn.mesh = mesh
                tm[nm] = timed(fn, a.reps) * 1e3
            # host vs device: enqueue-only time of the eager call (python plan + program dispatch), the host item
            # schedule alone, and the device time of a traced replay (items from DRAM, written before the replay)
            t0 = time.time()
            for _ in range(a.reps):
                f_xrm()
            enq = (time.time() - t0) / a.reps * 1e3
            ttnn.synchronize_device(mesh)
            t0 = time.time()
            for _ in range(a.reps):
                xp.items(plan)
            tm["host_items"] = (time.time() - t0) / a.reps * 1e3
            tm["enqueue"] = enq
            itb = xpd.items_buffer()
            for nm, defs in (("trace", ""), ("trace_no_w_y", "PFXP_PROBE_NOW,PFXP_PROBE_NOY")):
                os.environ["PFXP_PROBE"] = defs
                try:
                    xpd.write_items(plan, itb)
                    xpd.run(xa_t, None, y=slr, dst=tab3, rm=True, xrm=True, items=itb)  # compile
                    ttnn.synchronize_device(mesh)
                    tid = ttnn.begin_trace_capture(mesh, cq_id=0)
                    xpd.run(xa_t, None, y=slr, dst=tab3, rm=True, xrm=True, items=itb)
                    ttnn.end_trace_capture(mesh, tid, cq_id=0)
                    ttnn.execute_trace(mesh, tid, cq_id=0, blocking=True)
                    t0 = time.time()
                    for _ in range(a.reps):
                        ttnn.execute_trace(mesh, tid, cq_id=0, blocking=False)
                    ttnn.synchronize_device(mesh)
                    tm[nm] = (time.time() - t0) / a.reps * 1e3
                    ttnn.release_trace(mesh, tid)
                finally:
                    os.environ.pop("PFXP_PROBE", None)
            ttnn.deallocate(itb)
            print(
                f"S {S}: rm_xrm eager {tm['rm_xrm']:.3f} ms = enqueue {enq:.3f} (host item schedule "
                f"{tm['host_items']:.3f}); traced replay (device) {tm['trace']:.3f}, no_w_y {tm['trace_no_w_y']:.3f}"
            )
            rt = npad // 32
            cyc = {"lofi": 16, "hifi2": 32, "hifi3": 48, "hifi4": 64}[a.fid]
            fpu = rt * (64 * 8 + 4 * 64) * cyc / (110 * 1350e6) * 1e3
            nmax = max(len(p) for p in xp.last_items)
            # DRAM bytes of the scatter design: x rows (bf16) + weights per item + y rows (fp32) write; combine reads
            items = sum(len(p) for p in xp.last_items)
            byt = npad * H * 2 + items * 768 * 1088 + npad * H * 4
            res[f"t{S}"] = dict(tm, fpu_ms=fpu, dram_ms=byt / 512e9 * 1e3, rows=npad, items=items, max_items=nmax)
            print(f"S {S}: rows {npad}, items {items} (max/core {nmax}); ms/layer: sorted {tm['sorted']:.3f}, scatter "
                  f"{tm['scatter']:.3f}, combine {tm['combine']:.3f}, rm {tm['rm']:.3f}, combine_rm {tm['combine_rm']:.3f}, rm_xrm {tm['rm_xrm']:.3f}, x_gather {tm['x_gather']:.3f}, probes no_w {tm['xrm_no_w']:.3f} no_y {tm['xrm_no_y']:.3f} no_w_y {tm['xrm_no_w_y']:.3f}; FPU floor ({a.fid}) {fpu:.3f}, kernel DRAM bytes "
                  f"{byt / 1e9:.2f} GB = {byt / 512e9 * 1e3:.3f} ms")  # fmt: skip
            for t in (xg, y, dst_t, wt_t, ysh_t, slabs, out, tab_t, slr, xa_t, tab3, idx_t):
                ttnn.deallocate(t)
    finally:
        close_mesh(mesh)
    print("PASS" if ok else "FAIL")
    if a.out:
        json.dump(res, open(a.out, "w"), indent=1)
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
