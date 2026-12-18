"""GDP prefill on device vs the fp32 CPU reference (reference/model.py), then decode continuing from its state.

Cases (block-`--block` inputs from real text through the embedding, block 0 by default):
  1. prefill T1 tokens from zero state           -> y (sum of the 4 chip partials) and final state vs reference
  2. prefill T2 more tokens (start_pos = T1)      -> chunked-prefill continuation
  3. prefill with padding (n_valid < T)           -> state hand-off uses only the valid rows
  4. --decode N decode steps on the prefilled state (decode stage kernel) -> p vs fp64 reference
  --time L1,L2,...: per-stage times of a prefill of L tokens (synchronized marks) and total.
"""
from __future__ import annotations

import argparse
import os
import sys
import time

import torch

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "..", "..", ".."))
import ttnn  # noqa: E402

from models.autoports.mistralai_nemochonk_nano_95b_a7b_preview.tt import ckpt  # noqa: E402
from models.autoports.mistralai_nemochonk_nano_95b_a7b_preview.tt.gdp import decode as gd  # noqa: E402
from models.autoports.mistralai_nemochonk_nano_95b_a7b_preview.tt.gdp import prefill as gp  # noqa: E402
from models.autoports.mistralai_nemochonk_nano_95b_a7b_preview.tests.test_gdp_decode import (  # noqa: E402
    block0_inputs,
    text_ids,
)

REFDIR = os.path.join(os.path.dirname(__file__), "..", "reference")


def rel(a, b):
    a, b = a.double(), b.double()
    return ((a - b).norm() / b.norm().clamp_min(1e-30)).item()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--block", type=int, default=0)
    ap.add_argument("--t1", type=int, default=128)
    ap.add_argument("--t2", type=int, default=96)
    ap.add_argument("--decode", type=int, default=32)
    ap.add_argument("--time", default="")
    ap.add_argument("--recurrence", default=None, help="op | chunked (default: prefill.RECURRENCE)")
    a = ap.parse_args()
    if a.recurrence:
        gp.RECURRENCE = a.recurrence
    print(f"[gdp-prefill] recurrence {gp.RECURRENCE}", flush=True)
    sys.path.insert(0, REFDIR)
    import model as ref

    block = ckpt.blocks()[a.block]
    T1, T2, ND = a.t1, a.t2, a.decode
    ids = text_ids(T1 + T2 + ND + 8)
    H = block0_inputs(block, ids[: T1 + T2 + ND])  # [N, 3072] bf16 values
    R = ref.Reference(threads=12)
    st = R.new_state()
    w = gd.GdpWeights(block)
    shape = tuple(int(v) for v in os.environ.get("NEMOCHONK_MESH", "1x4").split("x"))
    NC = shape[0] * shape[1]  # chips under test (4 on the QB2, 2 on a card lane: heads 0..6*NC-1)
    NH = NC * gd.H_LOCAL
    chans = torch.cat([gd.local_channels(Hh) for Hh in range(NH)])

    def ref_gdp(hrows, st_):
        """Reference y restricted to the heads under test (= the sum of the NC chips' partials)."""
        cap = {}
        R.gdp(a.block, hrows, st_, lambda n, t: cap.__setitem__(n, t))
        pm = cap["gdp_normed_out"].clone()
        pm[:, NH * 64 :] = 0
        return R.lin(pm, R.block_weights(a.block)["wo"], "gdp")

    mesh = ttnn.open_mesh_device(ttnn.MeshShape(*shape))
    try:
        from models.autoports.mistralai_nemochonk_nano_95b_a7b_preview.tt.gdp.chunked import reserve_decode_l1
        l1_res = reserve_decode_l1(mesh)  # noqa: F841  (doc/DESIGN.md L1 contract: decode owns the top 320 KB)
        pw = gp.GdpPrefillWeights(mesh, block, host=w)
        state = gd.GdpState(mesh, slots=4)
        slot = 2
        dec = gd.GdpDecode(mesh, w, state=state)

        def run_prefill(hrows, start, n_valid=None, slot=slot):
            T = hrows.shape[0]
            Tp = (T + 31) // 32 * 32
            hp = torch.zeros(1, 1, Tp, 3072)
            hp[0, 0, :T] = hrows
            ht = ttnn.from_torch(hp, dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=mesh,
                                 mesh_mapper=ttnn.ReplicateTensorToMesh(mesh))
            y = gp.gdp_prefill(pw, ht, state, slot, start, n_valid=T if n_valid is None else n_valid)
            yd = ttnn.to_torch(y, mesh_composer=ttnn.ConcatMeshToTensor(mesh, dim=0)).float()  # [NC,1,Tp,3072]
            return yd.sum(0)[0, :T]

        def check_state(tag):
            Sd, Cd = dec.get_state(slot)
            S_err = max(rel(Sd[h], st.gdp_S[a.block][h]) for h in range(NH))
            C_err = rel(Cd[:, chans], st.gdp_conv[a.block][:, chans])
            print(f"[gdp-prefill] {tag}: state relerr max/head {S_err:.3e}; conv state relerr {C_err:.3e}", flush=True)
            return S_err

        # 1. from zero
        y_ref = ref_gdp(H[:T1], st)
        y_dev = run_prefill(H[:T1], 0)
        print(f"[gdp-prefill] RESULT case1 T={T1}: y relerr {rel(y_dev, y_ref):.3e}", flush=True)
        check_state("case1")
        # diagnosis: the recurrence alone, fed the exact bf16-rounded host projections (as the decode test is)
        Wd = [gd.projection_weight(w, c).bfloat16().double() for c in range(NC)]
        pj = [(H[:T1].double() @ Wd[c]).bfloat16().double() for c in range(NC)]
        hp = torch.zeros(1, 1, T1, 3072)
        hp[0, 0] = H[:T1]
        ht = ttnn.from_torch(hp, dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=mesh,
                             mesh_mapper=ttnn.ReplicateTensorToMesh(mesh))
        for fid in (ttnn.MathFidelity.HiFi2, ttnn.MathFidelity.HiFi3, ttnn.MathFidelity.HiFi4):
            pdv = ttnn.to_torch(ttnn.linear(ht, pw.wp, dtype=ttnn.bfloat16, compute_kernel_config=gp._cfg(fid)),
                                mesh_composer=ttnn.ConcatMeshToTensor(mesh, dim=0)).double()
            e = max(rel(pdv[c, 0, :, : gd.QKV_W], pj[c][:, : gd.QKV_W]) for c in range(NC))
            print(f"[gdp-prefill] diag: device projection ({fid}) vs host bf16 projection relerr {e:.3e}", flush=True)
        Sd, _ = dec.get_state(slot)
        es = []
        for Hh in range(NH):
            c, hl = divmod(Hh, gd.H_LOCAL)
            C = torch.zeros(3, gd.CH, dtype=torch.float64)
            S = torch.zeros(64, 128, dtype=torch.float64)
            for t in range(T1):
                _, C, S, _ = gd.reference_step(pj[c][t].float(), C, S, w, c, hl)
            es.append(rel(Sd[Hh], S))
        print(f"[gdp-prefill] diag: state vs reference fed host bf16 projections: max/head {max(es):.3e} "
              f"median {sorted(es)[len(es) // 2]:.3e}", flush=True)
        S_host = []
        for Hh in range(NH):
            c, hl = divmod(Hh, gd.H_LOCAL)
            C = torch.zeros(3, gd.CH, dtype=torch.float64)
            S = torch.zeros(64, 128, dtype=torch.float64)
            for t in range(T1):
                _, C, S, _ = gd.reference_step(pj[c][t].float(), C, S, w, c, hl)
            S_host.append(S)
        variants = {"horner": dict(wy_inverse=ttnn.ChunkGdnWyInverse.HORNER),
                    "phased": dict(program_config=ttnn.ChunkGdnPhasedProgramConfig()),
                    "fused-noexact": dict(exact_state=False),
                    "op": dict(recurrence="op"), "chunked": dict(recurrence="chunked")}
        for name, kw in variants.items():
            try:
                gp.gdp_prefill(pw, ht, state, slot, 0, n_valid=T1, gdr_kwargs=kw)
                Sd, _ = dec.get_state(slot)
                es = [rel(Sd[Hh], S_host[Hh]) for Hh in range(NH)]
                print(f"[gdp-prefill] diag variant {name}: state max/head {max(es):.3e}", flush=True)
            except Exception as ex:  # noqa: BLE001  (diagnostic only)
                print(f"[gdp-prefill] diag variant {name}: failed {str(ex)[:200]}", flush=True)
        run_prefill(H[:T1], 0)  # restore the slot for the continuation case
        # 2. continuation
        y_ref = ref_gdp(H[T1 : T1 + T2], st)
        y_dev = run_prefill(H[T1 : T1 + T2], T1)
        print(f"[gdp-prefill] RESULT case2 continuation T={T2} from {T1}: y relerr {rel(y_dev, y_ref):.3e}", flush=True)
        check_state("case2")
        # 4. decode continuing from the prefilled state
        stab = gd.slot_table(mesh, [slot])
        S_ref = st.gdp_S[a.block].double().clone()
        C_ref = st.gdp_conv[a.block].bfloat16().double().clone()
        Sh = [S_ref[h] for h in range(NH)]
        Ch = [C_ref[:, gd.local_channels(h)] for h in range(NH)]
        errs = []
        for t in range(ND):
            hrow = H[T1 + T2 + t].double()
            host = torch.zeros(NC, 1, 32, gd.PROJ_W)
            proj = [(hrow @ Wd[c]).bfloat16().float() for c in range(NC)]
            for c in range(NC):
                host[c, 0, 0] = proj[c]
            pt = ttnn.to_device(ttnn.from_torch(host, dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT,
                                                mesh_mapper=ttnn.ShardTensorToMesh(mesh, dim=0)), mesh)
            out = dec(pt, stab, 1)
            pd = ttnn.to_torch(out, mesh_composer=ttnn.ConcatMeshToTensor(mesh, dim=0)).float()
            for c in range(NC):
                for h in range(gd.H_LOCAL):
                    Hh = c * gd.H_LOCAL + h
                    p, Ch[Hh], Sh[Hh], _ = gd.reference_step(proj[c], Ch[Hh], Sh[Hh], w, c, h)
                    errs.append(rel(pd[c, 0, 0, 64 * h : 64 * h + 64], p))
        if ND:
            e = torch.tensor(errs)
            print(f"[gdp-prefill] RESULT decode after prefill ({ND} steps): p relerr max {e.max():.3e} "
                  f"median {e.median():.3e}", flush=True)
        # 3. padded prefill from zero on a fresh slot
        st3 = R.new_state()
        Tv = T1 - 28
        R.gdp(a.block, H[:Tv], st3, None)
        run_prefill(H[:T1], 0, n_valid=Tv)
        Sd, Cd = dec.get_state(slot)
        S_err = max(rel(Sd[h], st3.gdp_S[a.block][h]) for h in range(NH))
        C_err = rel(Cd[:, chans], st3.gdp_conv[a.block][:, chans])
        print(f"[gdp-prefill] RESULT case3 padded ({Tv} of {T1}): state relerr {S_err:.3e}, conv relerr {C_err:.3e}")

        # chunked prefill at arbitrary boundaries (1- and 2-token chunks) == one prefill
        NT = 200
        y_one = run_prefill(H[:NT], 0, slot=0)
        ys = []
        for c0, c1 in ((0, 37), (37, 38), (38, 40), (40, NT)):
            ys.append(run_prefill(H[c0:c1], c0, slot=1))
        y_ch = torch.cat(ys)
        S0, C0 = dec.get_state(0)
        S1, C1 = dec.get_state(1)
        ey = rel(y_ch, y_one)
        es = max(rel(S1[Hh], S0[Hh]) for Hh in range(NH))
        ec = rel(C1[:, chans], C0[:, chans])
        print(f"[gdp-prefill] RESULT chunks [0,37)[37,38)[38,40)[40,200) vs one prefill: y relerr {ey:.3e}, "
              f"state {es:.3e}, conv {ec:.3e}", flush=True)
        assert ec == 0.0, "conv history differs between chunked and one-shot prefill"
        assert ey < 2e-2 and es < 2e-2, "chunked prefill disagrees with one-shot prefill"
        # slot management: snapshot / reset / restore / move / remap
        hnd = state.snapshot(1)
        state.reset(1)
        Sz, Cz = dec.get_state(1)
        assert Sz.abs().max() == 0 and Cz.abs().max() == 0, "reset left state behind"
        state.restore(hnd, 1)
        Sr, Cr = dec.get_state(1)
        assert torch.equal(Sr, S1) and torch.equal(Cr, C1), "snapshot/restore mismatch"
        state.move({3: 1})
        assert torch.equal(dec.get_state(3)[0], S1), "move mismatch"
        state.remap([1, 0, 2, 3])
        assert torch.equal(dec.get_state(0)[0], S1) and torch.equal(dec.get_state(1)[0], S0), "remap mismatch"
        print("[gdp-prefill] RESULT slot ops (snapshot/reset/restore/move/remap): ok", flush=True)

        for L in [int(x) for x in a.time.split(",") if x]:
            hp = torch.randn(1, 1, L, 3072) * 0.5
            ht = ttnn.from_torch(hp, dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=mesh,
                                 mesh_mapper=ttnn.ReplicateTensorToMesh(mesh))
            for rep in range(2):
                marks = []
                ttnn.synchronize_device(mesh)
                t0 = time.time()

                def mark(name):
                    ttnn.synchronize_device(mesh)
                    marks.append((name, time.time()))

                gp.gdp_prefill(pw, ht, state, slot, 0, timer=mark)
                ttnn.synchronize_device(mesh)
                t1 = time.time()
                gp.gdp_prefill(pw, ht, state, slot, 0)
                ttnn.synchronize_device(mesh)
                t2 = time.time()
            prev = t0
            parts = []
            for name, tm in marks:
                parts.append(f"{name} {1e3 * (tm - prev):.2f}")
                prev = tm
            print(f"[gdp-prefill] RESULT time L={L}: total {1e3 * (t2 - t1):.2f} ms (unsynced) | "
                  f"synced parts ms: {', '.join(parts)}", flush=True)
    finally:
        ttnn.close_mesh_device(mesh)


if __name__ == "__main__":
    main()
