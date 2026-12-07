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
    xp_tables,
)

E, H, I = 256, 2048, 128
GOLD = "/home/ubuntu/bringup/ref/goldens/prefill_S4096"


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
    ap.add_argument("--golden-routes", type=int, default=None, help="timing: routes of this golden layer (repeated)")
    ap.add_argument("--variants", nargs="*", default=[], help="timing: only these variants (default all)")
    ap.add_argument("--no-host-trace", action="store_true", help="timing: skip the host / traced-replay split")
    ap.add_argument("--host-prof", action="store_true", help="timing: cProfile of the eager rm_xrm call (host)")
    a = ap.parse_args()
    g = torch.Generator().manual_seed(0)
    # 256 routed experts + the shared one at slot 256 (as the decode MoE stage's tensor)
    gus = [(torch.randn(E + 1, H, 2 * I, generator=g) * 0.03).bfloat16() for _ in range(4)]
    dns = [(torch.randn(E + 1, I, H, generator=g) * 0.05).bfloat16() for _ in range(4)]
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

        sgu, sdn = std([t[:E] for t in gus]), std([t[:E] for t in dns])
        shg, shd = std([t[E] for t in gus]), std([t[E] for t in dns])
        t0 = time.time()
        conv = ExpertsToBank(mesh, shared=True)
        wt2 = conv(sgu, sdn, shg, shd)
        conv.release()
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
        for t in (sgu, sdn, shg, shd, wt2):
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
        plan_f, tab_f = xp_tables(ids, wts, S, Sp)  # the pipeline's one-pass tables: same plan and bytes
        same = plan_f == plan and torch.equal(tab_f, rm_table(dst, wsr, idx))
        res["xp_tables_equal"] = same
        print(f"xp_tables == scatter_tables + rm_table: {same}")
        ok &= same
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
        # weight reads on RISC0, x rows + output rows on RISC1 (PFXP_SPLIT) == the default roles, bitwise
        xps = PfExperts(mesh, wt, mb=a.mb, fid=a.fid, items_dram=True, split=True)
        slr4 = ttnn.empty([1, 1, 8 * Sp + 32, H], ttnn.bfloat16, ttnn.ROW_MAJOR_LAYOUT, mesh, ttnn.DRAM_MEMORY_CONFIG)
        xps.run(xa_t, plan, y=slr4, dst=tab3, rm=True, xrm=True, items=items)
        out5 = combr.run(slr4, ysh_t)
        same = all(torch.equal(ttnn.to_torch(t).reshape(Sp, H), od2[c])
                   for c, t in enumerate(ttnn.get_device_tensors(out5)))  # fmt: skip
        res["split_equal"] = same
        print(f"split roles (weights RISC0, x + y RISC1) == default roles: {same}")
        ok &= same
        # routing weight on the activation rows before D (PFXP_WACT): vs the reference (same bars) and vs the default
        xpw = PfExperts(mesh, wt, mb=a.mb, fid=a.fid, items_dram=True, split=True, wact=True)
        xpw.run(xa_t, plan, y=slr4, dst=tab3, rm=True, xrm=True, items=items)
        out6 = combr.run(slr4, ysh_t)
        for c, t in enumerate(ttnn.get_device_tensors(out6)):
            if c >= a.chips:
                continue
            ow = ttnn.to_torch(t).reshape(Sp, H)
            st, sd = stats(ow[:S], refs[c][:S]), stats(ow[:S], od2[c][:S])
            res[f"wact_chip{c}"] = dict(ref=st, vs_default=sd)
            print(f"wact chip {c}: vs ref pcc {st['pcc']:.6f} rel {st['rel']:.2e} gain {st['gain']:.5f} (default vs "
                  f"ref rel {res[f'combr_chip{c}']['rel']:.2e}); vs default pcc {sd['pcc']:.7f} rel {sd['rel']:.2e}")  # fmt: skip
            ok &= st["pcc"] > 0.9999 and abs(st["gain"] - 1) < 2e-3
        # GU pushed per K chunk, D per bank (PFXP_GU_STREAM) == wact, bitwise (fresh slab: rows it misses differ)
        xpg = PfExperts(mesh, wt, mb=a.mb, fid=a.fid, items_dram=True, split=True, wact=True, gu_stream=True)
        slr5 = ttnn.empty([1, 1, 8 * Sp + 32, H], ttnn.bfloat16, ttnn.ROW_MAJOR_LAYOUT, mesh, ttnn.DRAM_MEMORY_CONFIG)
        xpg.run(xa_t, plan, y=slr5, dst=tab3, rm=True, xrm=True, items=items)
        out7 = combr.run(slr5, ysh_t)
        same = all(torch.equal(ttnn.to_torch(t).reshape(Sp, H)[:S], ttnn.to_torch(u).reshape(Sp, H)[:S])
                   for t, u in zip(ttnn.get_device_tensors(out7), ttnn.get_device_tensors(out6)))  # fmt: skip
        res["gu_stream_equal"] = same
        print(f"GU / D streamed per chunk / bank (PFXP_GU_STREAM) == wact: {same}")
        ok &= same
        ttnn.deallocate(out7)
        ttnn.deallocate(slr5)
        ttnn.deallocate(out6)
        # the shared expert as bank slot 256 in the kernel (9th slab, weight 1) + its gate in the combine (PFC_SHG)
        gate = torch.rand(Sp, generator=g)
        gt = torch.zeros(Sp, 32)
        gt[:, 0] = gate
        gate_t = rep(gt.reshape(1, 1, Sp, 32), ttnn.float32)
        plan_s, tab_s = xp_tables(ids, wts, S, Sp, shared=True)
        tab_st = rep(tab_s, ttnn.uint32, ttnn.ROW_MAJOR_LAYOUT)
        sl9 = ttnn.empty([1, 1, 9 * Sp + 32, H], ttnn.bfloat16, ttnn.ROW_MAJOR_LAYOUT, mesh, ttnn.DRAM_MEMORY_CONFIG)
        for nm, xk in (("default", xpd), ("split_wact", xpw)):
            xk.run(xa_t, plan_s, y=sl9, dst=tab_st, rm=True, xrm=True, items=items)
            o9 = combr.run(sl9, gate_t, gate=True)
            for c, t in enumerate(ttnn.get_device_tensors(o9)):
                if c >= a.chips:
                    continue
                h = xa.float() @ q8(gus[c][E])
                act = (torch.nn.functional.silu(h[:, :I]) * h[:, I:]).bfloat16().float()
                ref = refs[c] - ysh + gate[:, None] * (act @ q8(dns[c][E]))
                st = stats(ttnn.to_torch(t).reshape(Sp, H)[:S], ref[:S])
                res[f"shared_{nm}_chip{c}"] = st
                print(f"shared expert in-kernel ({nm}) + gated combine chip {c}: pcc {st['pcc']:.6f} rel "
                      f"{st['rel']:.2e} gain {st['gain']:.5f}")  # fmt: skip
                ok &= st["pcc"] > 0.9999 and abs(st["gain"] - 1) < 2e-3
            ttnn.deallocate(o9)
        for t in (gate_t, tab_st, sl9):
            ttnn.deallocate(t)
        for t in (
            xg,
            dst_t,
            wt_t,
            ysh_t,
            slabs,
            out,
            tab_t,
            slr,
            out2,
            slr2,
            out3,
            items,
            xa_t,
            tab3,
            slr3,
            out4,
            slr4,
            out5,
        ):
            ttnn.deallocate(t)
        for S in a.time_S:
            Sp = S
            if a.golden_routes is not None:  # real routes: a golden layer's top-8 of 4096 tokens, repeated to S
                gd = torch.load(f"{GOLD}/layer_{a.golden_routes:02d}.pt", mmap=True)
                rep_ = -(-S // 4096)
                rids, rw = torch.cat([gd["moe.topk_ids"]] * rep_)[:S], torch.cat([gd["moe.topk_w"]] * rep_)[:S].float()
            else:
                rids, rw = routes(S, g), torch.rand(S, 8, generator=g)
            idf, plan, idx, dst, wk, wsr = scatter_tables(rids, rw, S, Sp)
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

            def f_split():
                xps.run(xa_t, plan, y=slr, dst=tab3, rm=True, xrm=True)

            def probe_s(defs):
                def f():
                    os.environ["PFXP_PROBE"] = defs
                    try:
                        xps.run(xa_t, plan, y=slr, dst=tab3, rm=True, xrm=True)
                    finally:
                        os.environ.pop("PFXP_PROBE", None)

                return f

            xps = PfExperts(mesh, wt, mb=a.mb, fid=a.fid, split=True)
            xpw = PfExperts(mesh, wt, mb=a.mb, fid=a.fid, split=True, wact=True)

            def probe_w(defs):
                def f():
                    os.environ["PFXP_PROBE"] = defs
                    try:
                        xpw.run(xa_t, plan, y=slr, dst=tab3, rm=True, xrm=True)
                    finally:
                        os.environ.pop("PFXP_PROBE", None)

                return f

            tm = {}
            vs = (("sorted", f_sorted), ("scatter", f_scatter), ("combine", f_comb), ("rm", f_rm),
                  ("combine_rm", f_combr), ("rm_xrm", f_xrm), ("x_gather", f_gather),
                  ("xrm_no_w", probe("PFXP_PROBE_NOW")), ("xrm_no_y", probe("PFXP_PROBE_NOY")),
                  ("xrm_no_w_y", probe("PFXP_PROBE_NOW,PFXP_PROBE_NOY")), ("split", f_split),
                  ("split_no_w", probe_s("PFXP_PROBE_NOW")), ("split_no_y", probe_s("PFXP_PROBE_NOY")),
                  ("split_no_w_y", probe_s("PFXP_PROBE_NOW,PFXP_PROBE_NOY")), ("wact", probe_w("")),
                  ("wact_no_w", probe_w("PFXP_PROBE_NOW")), ("wact_no_y", probe_w("PFXP_PROBE_NOY")),
                  ("wact_no_w_y", probe_w("PFXP_PROBE_NOW,PFXP_PROBE_NOY")), ("wact_gus", probe_w("PFXP_GU_STREAM")),
                  ("wact_gus_no_y", probe_w("PFXP_GU_STREAM,PFXP_PROBE_NOY")))  # fmt: skip
            for nm, fn in vs:
                if a.variants and nm not in a.variants:
                    continue
                fn.mesh = mesh
                tm[nm] = timed(fn, a.reps) * 1e3
            print(f"S {S}: " + ", ".join(f"{k} {v:.3f}" for k, v in tm.items()))
            if not a.no_host_trace:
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
            if a.host_prof:  # where the eager call's host time goes (python plan, descriptors, dispatch)
                import cProfile
                import pstats

                f_xrm()
                ttnn.synchronize_device(mesh)
                pr = cProfile.Profile()
                pr.enable()
                for _ in range(20):
                    f_xrm()
                pr.disable()
                ttnn.synchronize_device(mesh)
                print(f"S {S}: host profile of 20 eager rm_xrm calls (cumulative):")
                pstats.Stats(pr).sort_stats("cumulative").print_stats(25)
                pstats.Stats(pr).sort_stats("tottime").print_stats(15)
            rt = npad // 32
            cyc = {"lofi": 16, "hifi2": 32, "hifi3": 48, "hifi4": 64}[a.fid]
            fpu = rt * (64 * 8 + 4 * 64) * cyc / (110 * 1350e6) * 1e3
            per_ = xp.items(plan)
            nmax = max(len(p) for p in per_)
            # DRAM bytes of the default (rm) design: x rows (bf16) + weights per item + bf16 y rows; combine reads
            items = sum(len(p) for p in per_)
            byt = npad * H * 2 + items * 768 * 1088 + npad * H * 2  # x bf16, weights, bf16 rm slabs
            res[f"t{S}"] = dict(tm, fpu_ms=fpu, dram_ms=byt / 512e9 * 1e3, rows=npad, items=items, max_items=nmax)
            print(
                f"S {S}: rows {npad}, items {items} (max/core {nmax}); ms/layer: "
                + ", ".join(f"{k} {v:.3f}" for k, v in tm.items())
                + f"; FPU floor ({a.fid}) {fpu:.3f}, kernel DRAM bytes {byt / 1e9:.2f} GB = {byt / 512e9 * 1e3:.3f} ms"
            )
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
