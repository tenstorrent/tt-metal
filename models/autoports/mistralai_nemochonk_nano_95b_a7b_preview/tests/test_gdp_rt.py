"""Runtime-indexed GDP state copies (tt/gdp/rtcopy.py) and gdp_prefill with NEMO_GDP_RT_HIST on vs off.

  1. EntryCopy: conv / rec entries between a state and a pool at several (i, j): bit-exact, other entries untouched.
  2. ConvTail vs the host: n_valid in 1..T, old history zero or not: bit-exact.
  3. gdp_prefill RT vs legacy on the same inputs (block 0, real text): from zero padded (n_valid < T), continuations
     at starts that are not multiples of 32 (1-, 2-, 37-token chunks), bucket padding (n_valid of a larger T) vs
     the unpadded shape: y on the valid rows, recurrent state and conv history.
  4. Program-cache entries: RT prefills at new n_valid / start / slot after warm-up compile nothing.
"""
from __future__ import annotations

import os
import sys

import torch

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "..", "..", ".."))
import ttnn  # noqa: E402

from models.autoports.mistralai_nemochonk_nano_95b_a7b_preview.tt import ckpt  # noqa: E402
from models.autoports.mistralai_nemochonk_nano_95b_a7b_preview.tt.gdp import decode as gd  # noqa: E402
from models.autoports.mistralai_nemochonk_nano_95b_a7b_preview.tt.gdp import prefill as gp  # noqa: E402
from models.autoports.mistralai_nemochonk_nano_95b_a7b_preview.tt.gdp import rtcopy  # noqa: E402
from models.autoports.mistralai_nemochonk_nano_95b_a7b_preview.tests.test_gdp_decode import (  # noqa: E402
    block0_inputs,
    text_ids,
)

FAIL = []


def check(ok, msg):
    print(f"[gdp-rt] {'ok  ' if ok else 'FAIL'} {msg}", flush=True)
    if not ok:
        FAIL.append(msg)


def rel(a, b):
    a, b = a.double(), b.double()
    return ((a - b).norm() / max(b.norm(), 1e-30)).item()


def entries(mesh):
    f = getattr(mesh, "num_program_cache_entries", None)
    return f() if f else -1


def host(t, mesh):
    return ttnn.to_torch(t, mesh_composer=ttnn.ConcatMeshToTensor(mesh, dim=0)).float()


def main():
    shape = tuple(int(v) for v in os.environ.get("NEMOCHONK_MESH", "1x4").split("x"))
    mesh = ttnn.open_mesh_device(ttnn.MeshShape(*shape))
    NC = shape[0] * shape[1]
    torch.manual_seed(0)
    try:
        from models.autoports.mistralai_nemochonk_nano_95b_a7b_preview.tt.gdp.chunked import reserve_decode_l1
        l1_res = reserve_decode_l1(mesh)  # noqa: F841

        # 1. EntryCopy
        cp = rtcopy.entry_copy(mesh)
        S, P = 5, 7
        conv_h = [torch.randn(S, 3, gd.QKV_W).bfloat16().float() for _ in range(NC)]
        rec_h = [torch.randn(S, 6, 128, 64) for _ in range(NC)]
        pconv_h = [torch.randn(P, 3, gd.QKV_W).bfloat16().float() for _ in range(NC)]
        prec_h = [torch.randn(P, 6, 128, 64) for _ in range(NC)]
        conv = gd._shard0(mesh, conv_h, gd.BF16, layout=ttnn.ROW_MAJOR_LAYOUT)
        rec = gd._shard0(mesh, rec_h, gd.FP32)
        pconv = gd._shard0(mesh, pconv_h, gd.BF16, layout=ttnn.ROW_MAJOR_LAYOUT)
        prec = gd._shard0(mesh, prec_h, gd.FP32)
        exp_pc, exp_pr = torch.cat(pconv_h), torch.cat(prec_h)
        exp_c, exp_r = torch.cat(conv_h), torch.cat(rec_h)
        exp_pc, exp_pr = exp_pc.view(NC, P, 3, -1).clone(), exp_pr.view(NC, P, 6, 128, 64).clone()
        exp_c, exp_r = exp_c.view(NC, S, 3, -1).clone(), exp_r.view(NC, S, 6, 128, 64).clone()
        for i, j in ((0, 6), (4, 0), (2, 3)):  # state -> pool
            cp(conv, i, pconv, j)
            cp(rec, i, prec, j)
            exp_pc[:, j] = exp_c[:, i]
            exp_pr[:, j] = exp_r[:, i]
        for i, j in ((1, 6), (3, 0)):  # pool j -> state i (state has S = 5 entries, the pool P = 7)
            cp(pconv, j, conv, i)
            cp(prec, j, rec, i)
            exp_c[:, i] = exp_pc[:, j]
            exp_r[:, i] = exp_pr[:, j]
        cp(conv, 1, conv, 4)  # within one tensor
        cp(rec, 1, rec, 4)
        exp_c[:, 4] = exp_c[:, 1]
        exp_r[:, 4] = exp_r[:, 1]
        ok = (torch.equal(host(pconv, mesh).view_as(exp_pc), exp_pc) and torch.equal(host(prec, mesh).view_as(exp_pr), exp_pr)
              and torch.equal(host(conv, mesh).view_as(exp_c), exp_c) and torch.equal(host(rec, mesh).view_as(exp_r), exp_r))
        check(ok, "EntryCopy conv / rec state <-> pool, in-tensor: bit-exact, others untouched")

        # 2. ConvTail
        tail = rtcopy.conv_tail(mesh)
        T = 128
        proj_h = [torch.randn(1, 1, T, gd.PROJ_W).bfloat16().float() for _ in range(NC)]
        old_h = [torch.randn(1, 3, gd.QKV_W).bfloat16().float() for _ in range(NC)]
        proj = gd._shard0(mesh, proj_h, gd.BF16)
        old = gd._shard0(mesh, old_h, gd.BF16, layout=ttnn.ROW_MAJOR_LAYOUT)
        cst = gd._shard0(mesh, [torch.zeros(4, 3, gd.QKV_W)] * NC, gd.BF16, layout=ttnn.ROW_MAJOR_LAYOUT)
        bad = []
        for nv in (1, 2, 3, 4, 15, 16, 17, 31, 32, 33, 34, 35, 47, 48, 63, 64, 65, 100, 127, 128):
            tail(proj, old, cst, 2, nv)
            got = host(cst, mesh).view(NC, 4, 3, gd.QKV_W)
            for c in range(NC):
                full = torch.cat([old_h[c][0], proj_h[c][0, 0, :nv, : gd.QKV_W]])
                if not torch.equal(got[c, 2], full[-3:]) or got[c, [0, 1, 3]].abs().max() != 0:
                    bad.append((nv, c))
        check(not bad, f"ConvTail n_valid 1..128 vs host: bit-exact (bad {bad[:6]})")

        # 3. gdp_prefill RT vs legacy
        block = ckpt.blocks()[0]
        ids = text_ids(520)
        H = block0_inputs(block, ids[:512])
        w = gd.GdpWeights(block)
        pw = gp.GdpPrefillWeights(mesh, block, host=w)
        state = gd.GdpState(mesh, slots=4)
        dec = gd.GdpDecode(mesh, w, state=state)

        def prefill(rows, start, slot, Tp, rt):
            gp.RT_HIST = rt
            n = rows.shape[0]
            hp = torch.zeros(1, 1, Tp, 3072)
            hp[0, 0, :n] = rows
            ht = ttnn.from_torch(hp, dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=mesh,
                                 mesh_mapper=ttnn.ReplicateTensorToMesh(mesh))
            y = gp.gdp_prefill(pw, ht, state, slot, start, n_valid=n)
            return host(y, mesh).sum(0)[0, :n]

        def pad32(n):
            return (n + 31) // 32 * 32

        def run_seq(bounds, slot, rt, bucket=0):
            ys = []
            for c0, c1 in bounds:
                n = c1 - c0
                ys.append(prefill(H[c0:c1], c0, slot, max(pad32(n), bucket), rt))
            return torch.cat(ys)

        def cmp(tag, ya, yb, sa, sb, exact):
            (Sa, Ca), (Sb, Cb) = dec.get_state(sa), dec.get_state(sb)
            ey, es, ec = rel(ya, yb), rel(Sa, Sb), rel(Ca, Cb)
            ok = (ey == 0 and es == 0 and ec == 0) if exact else (ey < 5e-3 and es < 5e-3 and ec < 5e-3)
            check(ok, f"{tag}: y {ey:.3e} state {es:.3e} conv {ec:.3e} ({'bit-exact' if exact else 'tol 5e-3'})")

        seqs = {
            "from zero padded [0,100)": [(0, 100)],
            "continuations [0,37)[37,38)[38,40)[40,140)[140,173)": [(0, 37), (37, 38), (38, 40), (40, 140), (140, 173)],
            "continuations [0,128)[128,129)[129,300)": [(0, 128), (128, 129), (129, 300)],
        }
        for tag, b in seqs.items():
            ya = run_seq(b, 0, rt=False)
            yb = run_seq(b, 1, rt=True)
            cmp(f"RT vs legacy {tag}", yb, ya, 1, 0, exact=True)
        # bucket padding: every chunk padded to 256 rows (RT) vs the 32-padded legacy shapes
        b = [(0, 37), (37, 38), (38, 140), (140, 300)]
        ya = run_seq(b, 0, rt=False)
        yb = run_seq(b, 1, rt=True, bucket=320)
        cmp("RT bucket-padded (T=320) vs legacy 32-padded", yb, ya, 1, 0, exact=False)

        # 3b. padding vs the fp32 golden: the final state after [0, n) from zero, unpadded (n = 288, 64: multiples of
        # 32) and padded to 320 / 640 / 1280 rows, legacy (host row mask) and RT (kernels zero g / beta >= n_valid); a
        # padded state worse than the unpadded one = pad rows reach the recurrence (a defect), no worse = rounding.
        # n = 300: the least-padded shape (320) is the baseline
        sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "reference"))
        import model as ref

        R = ref.Reference(threads=12)
        NH = NC * gd.H_LOCAL
        chans = torch.cat([gd.local_channels(h) for h in range(NH)])

        def golden(rows):
            st = R.new_state()
            R.gdp(0, rows, st, lambda n, t: None)
            return st.gdp_S[0], st.gdp_conv[0]

        def score(slot, Sg, Cg):
            Sd, Cd = dec.get_state(slot)
            return max(rel(Sd[h], Sg[h]) for h in range(NH)), rel(Cd[:, chans], Cg[:, chans])

        for n in (288, 64, 300):
            Sg, Cg = golden(H[:n])
            errs = {}
            for rt in (False, True):
                for Tp in sorted({pad32(n), 320, 640, 1280}):
                    prefill(H[:n], 0, 3, Tp, rt)
                    errs[(rt, Tp)] = score(3, Sg, Cg)
                    print(f"[gdp-rt] info: [0,{n}) {'RT    ' if rt else 'legacy'} T={Tp:5d} vs fp32: state max/head "
                          f"{errs[(rt, Tp)][0]:.3e} conv {errs[(rt, Tp)][1]:.3e}", flush=True)
            base = errs[(False, pad32(n))][0]
            worst = max(e[0] for e in errs.values())
            check(worst <= 1.1 * base + 1e-5,
                  f"[0,{n}) padded state no worse than the {pad32(n)}-row state vs fp32 ({worst:.3e} vs {base:.3e}; "
                  f"worst at {max(errs, key=lambda k: errs[k][0])})")

        # 4. program cache: warm the RT path at T in {32, 64, 128}, then new n_valid / starts / slots
        for Tp in (32, 64, 128):
            prefill(H[:Tp], 0, 2, Tp, True)
            prefill(H[Tp : Tp + Tp - 5], Tp, 2, Tp, True)
        e0 = entries(mesh)
        pos = 0
        for n, slot in ((7, 3), (61, 3), (100, 2), (1, 0), (2, 1), (33, 3), (127, 0), (120, 1)):
            prefill(H[pos : pos + n], pos, slot, pad32(n), True)
            pos += n
        e1 = entries(mesh)
        check(e0 >= 0 and e1 == e0, f"RT prefills at new n_valid / start / slot compiled {e1 - e0} programs ({e0} -> {e1})")
        pos = 0
        for n, slot in ((7, 3), (61, 3), (100, 2), (1, 0), (2, 1), (33, 3), (127, 0), (120, 1)):
            prefill(H[pos : pos + n], pos, slot, pad32(n), False)
            pos += n
        print(f"[gdp-rt] info: the same prefills on the legacy path compiled {entries(mesh) - e1} programs", flush=True)
    finally:
        ttnn.close_mesh_device(mesh)
    print(f"[gdp-rt] RESULT {'PASS' if not FAIL else 'FAIL ' + '; '.join(FAIL)}", flush=True)
    sys.exit(1 if FAIL else 0)


if __name__ == "__main__":
    main()
