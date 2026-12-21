# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0
"""One chip (device or ttsim): the fused draft chain (tt/draftf.py, DSV41_DRAFTF_CHAIN) against spec2 Stage B's drafting tail as rel10 runs it.

chain  8 vocab columns emulated on one chip (the all-gathers on the host), U = 1 / 2 / 4 users, draft modes all greedy / all sampled / mixed,
       logits cases random / ties (equal maxima in several columns) / bf16 (logits on the bf16 grid: many equal bf16 values).
       Stock (reference) = the rel10 flag-on B2 tail: the markov_step chain (greedy drafts, gsrc), then per step the bias matmul, slice + add,
       local_cands (typecast + ttnn.topk), the candidates gathered, s2_draw (tile_out), and the me_all tilize.
       Fused = fstep x 5 (+ host gather) + ffinal.
       Compared: the 5U drafts and me_all (integer views), the store rows of sampled users, greedy users' (max, index) step tiles vs the
       markov_step chain, the fused candidates vs local_cands (set mismatches counted: only bf16 ties at the 32nd place may differ), and every
       sampled token / store row against tt/spec2_stageb.draw_step on the fused candidates (the CPU reference of the law and draw).
       Pass: greedy users bit-exact in every case; sampled users bit-exact in the random case; the CPU law check exact everywhere.
time   (device only) one step, one column, U = 2 / 4: markov_step (stock greedy step), the stock sampled step (matmul + slice / to_layout / add +
       local_cands + s2_draw) and fstep, each captured DF_K times in a trace -> ms per call.
Env: DF_ONLY (chain,time), DF_U (default 1,2,4), DF_CASES (random,ties,bf16), DF_K (16), DF_REPS (20), DF_OUT (json), DF_SIM=1 (no timing).
"""

import json
import os

import pytest
import torch

import ttnn
from models.demos.blackhole.deepseek_v41_flash.tests import test_draft2_one_chip as D2
from models.demos.blackhole.deepseek_v41_flash.tt import draft_fused as DF
from models.demos.blackhole.deepseek_v41_flash.tt import draftf as F
from models.demos.blackhole.deepseek_v41_flash.tt import spec2_dev as S2D
from models.demos.blackhole.deepseek_v41_flash.tt import spec2_stageb as S

ONLY = os.environ.get("DF_ONLY", "chain,time").split(",")
US = [int(u) for u in os.environ.get("DF_U", "1,2,4").split(",")]
CASES = os.environ.get("DF_CASES", "random,ties,bf16").split(",")
OUT = os.environ.get("DF_OUT", "")
SIM = os.environ.get("DF_SIM", "0") == "1"
COLS, SHARD = S.NCOL, S.SHARD
RES = {}


def _log(m):
    print(m, flush=True)


def _save(key, row):
    RES.setdefault(key, []).append(row)
    _log(f"DRAFTF_1C {key} {json.dumps(row)}")
    if OUT:
        os.makedirs(os.path.dirname(OUT) or ".", exist_ok=True)
        json.dump(RES, open(OUT, "w"), indent=1)


def _ckc(md):
    return ttnn.init_device_compute_kernel_config(
        md.arch(),
        math_fidelity=ttnn.MathFidelity.HiFi4,
        math_approx_mode=False,
        fp32_dest_acc_en=True,
        packer_l1_acc=False,
    )


def _i32(t):
    h = D2._host(t)
    return h.view(torch.int32) if h.dtype == torch.float32 else h.to(torch.int32)


def _gather_u32(md, outs):
    """host all-gather of fp32 step tiles along dim 3, bit-preserving (uploaded as uint32 TILE)"""
    return D2._up(md, torch.cat([_i32(o) for o in outs], dim=3), ttnn.uint32, ttnn.TILE_LAYOUT)


def _params(U, modes, gen):
    rows = []
    temps = [1.0, 0.7, 1.3, 1.0]
    for u in range(U):
        p = [0] * S.PAR_W
        p[S.P_MODE] = S.MODE_RULE
        p[S.P_INVT] = S.q16_invT(temps[u % 4])
        p[S.P_TOPP] = S.q24_topp([0.95, 1.0, 0.9, 0.95][u % 4])
        p[S.P_TOPK] = [32, 0, 20, 32][u % 4]
        p[S.P_DRAFT] = int(modes[u])
        for s_ in range(5):
            p[S.P_DQ + s_] = int(torch.randint(0, S.Q24, (1,), generator=gen))
        rows.append(p)
    return rows


def _inputs(md, U, R, case, gen):
    d = D2._mc_inputs(md, COLS, SHARD, U, R, case, gen)
    return d


def _stock(md, d, U, R, bufs, ckc):
    """rel10's flag-on tail: markov_step chain (gsrc) + the sampled tail. -> (drafts [5U], me_all [R,256], per-step stock pairs (greedy chain),
    per-step candidates (values, ids) [U, 8 x 32] per column, the gathered tensors)"""
    from models.demos.blackhole.deepseek_v41_flash.tt.pair_select import pair_select  # noqa: F401

    T = 5 * U
    drafts_g, me_g = DF.mchain_alloc(md, U, R)
    src = d["tok"]
    gpairs = []
    for i in range(5):
        pc = [
            DF.markov_step(i, src, d["lrms"][c], d["heads"][c], d["emb"], SHARD, COLS, U, T, drafts_g, me_g)
            for c in range(COLS)
        ]
        gpairs.append([D2._host(p) for p in pc])
        src = D2._gather_up(md, pc)
    DF.markov_final(src, d["emb"], SHARD, COLS, U, T, drafts_g)
    gsrc = drafts_g
    tok = ttnn.slice(d["tok"], [0, 0], [U, 1])
    me_next = me_next_t = None
    toks, mes, cands = [], [], []
    for i in range(5):
        if me_next is not None:
            me_rm = me_next
        else:
            me_rm = ttnn.reshape(
                ttnn.embedding(tok, d["emb"], layout=ttnn.ROW_MAJOR_LAYOUT, dtype=ttnn.bfloat16), [1, 1, U, 256]
            )
        mes.append(me_rm)
        me = me_next_t if me_next_t is not None else ttnn.to_layout(me_rm, ttnn.TILE_LAYOUT)
        cvs, cis = [], []
        for c in range(COLS):
            bias = ttnn.matmul(me, d["heads"][c], compute_kernel_config=ckc, dtype=ttnn.float32)
            lg = ttnn.add(
                ttnn.slice(d["lrms"][c], [0, 0, i * U, 0], [1, 1, (i + 1) * U, SHARD]),
                ttnn.to_layout(bias, ttnn.ROW_MAJOR_LAYOUT),
            )
            v, ix = S2D.local_cands(lg)
            cvs.append(v)
            cis.append(ix)
        cv, ci = ttnn.concat(cvs, dim=3), ttnn.concat(cis, dim=3)
        hv = ttnn.to_torch(cv).reshape(-1, 256)[:U].view(torch.int16).long() & 0xFFFF
        hi = ttnn.to_torch(ci).reshape(-1, 256)[:U].long() & 0xFFFF
        cands.append((hv, hi))
        if i + 1 < 5:
            tok, me_next, me_next_t = S2D.draw(gsrc, cv, ci, bufs, d["emb"], i, tile_out=True)
        else:
            tok, me_next = S2D.draw(gsrc, cv, ci, bufs, d["emb"], i)
        toks.append(tok)
    pad = [D2._up(md, torch.zeros(1, 1, R - T, 256), ttnn.bfloat16, ttnn.ROW_MAJOR_LAYOUT)] if R != T else []
    me_all = ttnn.to_layout(ttnn.concat(mes + pad, dim=2), ttnn.TILE_LAYOUT, dtype=ttnn.bfloat16)
    drafts = ttnn.concat(toks, dim=0)
    return D2._host(drafts).reshape(-1), D2._host(me_all).reshape(R, 256), gpairs, cands


def _fused(md, d, U, R, bufs):
    T = 5 * U
    drafts, me_all = DF.mchain_alloc(md, U, R)
    src = d["tok"]
    steps = []
    for i in range(5):
        oc = [
            F.fstep(i, src, d["lrms"][c], d["heads"][c], d["emb"], SHARD, COLS, U, T, drafts, me_all, bufs)
            for c in range(COLS)
        ]
        steps.append([_i32(o) for o in oc])
        src = _gather_u32(md, oc)
    F.ffinal(src, d["emb"], SHARD, COLS, U, T, drafts, bufs)
    return D2._host(drafts).reshape(-1), D2._host(me_all).reshape(R, 256), steps


def _unpack(step_cols, U):
    """fused step tiles (int32 host [1,1,U?,64] per column, tile layout already undone by to_torch) -> per user (max bits, index, vals [8][32],
    ids [8][32])"""
    out = []
    for u in range(U):
        mx, ix, vals, ids = [], [], [], []
        for c in range(COLS):
            t = step_cols[c].reshape(-1, 64)
            mx.append(int(t[u, 0]) & 0xFFFFFFFF)
            ix.append(int(torch.tensor([int(t[u, 32])], dtype=torch.int32).view(torch.float32)))
            vw = [int(x) & 0xFFFFFFFF for x in t[u, 16:32]]
            iw = [int(x) & 0xFFFFFFFF for x in t[u, 48:64]]
            vals.append([(w >> (16 * h)) & 0xFFFF for w in vw for h in (0, 1)])
            ids.append([(w >> (16 * h)) & 0xFFFF for w in iw for h in (0, 1)])
        out.append((mx, ix, vals, ids))
    return out


def case_chain(md):
    ckc = _ckc(md)
    ok_all = True
    for U in US:
        T = 5 * U
        R = 8 if 5 <= T <= 7 else T
        for case in CASES:
            for mix in ("greedy", "sampled", "mixed"):
                gen = torch.Generator().manual_seed(9100 + 10 * U + len(case) + len(mix))
                d = _inputs(md, U, R, case, gen)
                modes = [0] * U if mix == "greedy" else ([1] * U if mix == "sampled" else [u % 2 for u in range(U)])
                par = torch.tensor(_params(U, modes, gen))
                b_s, b_f = S2D.Spec2Buffers(md, U), S2D.Spec2Buffers(md, U)
                b_s.upload(par)
                b_f.upload(par)
                dr_s, me_s, gpairs, cands = _stock(md, d, U, R, b_s, ckc)
                dr_f, me_f, steps = _fused(md, d, U, R, b_f)
                st_s = D2._host(b_s.store).reshape(5 * U, S.ST_W).long() & 0xFFFFFFFF
                st_f = D2._host(b_f.store).reshape(5 * U, S.ST_W).long() & 0xFFFFFFFF
                g_ok = s_ok = True
                for u in range(U):
                    rows = [i * U + u for i in range(5)]
                    same = torch.equal(dr_s[rows].long(), dr_f[rows].long()) and torch.equal(
                        D2._bits(me_s[rows]), D2._bits(me_f[rows])
                    )
                    if modes[u] == 0:
                        g_ok &= same
                    else:
                        s_ok &= same and torch.equal(st_s[5 * u : 5 * u + 5], st_f[5 * u : 5 * u + 5])
                # greedy users' (max, index) vs the markov_step chain; candidate sets vs local_cands; CPU law check
                pair_bad = cand_diff = law_bad = val_diff = 0
                for i in range(5):
                    un = _unpack(steps[i], U)
                    for u in range(U):
                        mx, ix, vals, ids = un[u]
                        if modes[u] == 0:
                            for c in range(COLS):
                                ref = gpairs[i][c].reshape(-1, 64)
                                rm = int(ref[u, 0].view(torch.int32)) & 0xFFFFFFFF
                                ri = int(ref[u, 32])
                                pair_bad += int(rm != mx[c] or ri != ix[c])
                        else:
                            hv, hi = cands[i]
                            for c in range(COLS):
                                sv = set(
                                    zip(hv[u, 32 * c : 32 * c + 32].tolist(), hi[u, 32 * c : 32 * c + 32].tolist())
                                )
                                cand_diff += len(sv ^ set(zip(vals[c], ids[c]))) // 2
                                # (the values must agree as a list: only the ids of equal bf16 values may differ)
                                val_diff += int(hv[u, 32 * c : 32 * c + 32].tolist() != vals[c])
                            t, row = S.draw_step(par[u].tolist(), vals, ids, 0, i)
                            law_bad += int(t != int(dr_f[i * U + u]))
                            law_bad += int(
                                row is not None and [x & 0xFFFFFFFF for x in row] != st_f[5 * u + i].tolist()
                            )
                # sampled users: exact law (CPU reference on the fused candidates) and the same candidate values as ttnn.topk; the drafts /
                # store rows themselves may differ only where equal bf16 values tie at the 32nd place (cand_set_diff > 0)
                ok = g_ok and pair_bad == 0 and law_bad == 0 and val_diff == 0 and (s_ok or cand_diff > 0)
                ok_all &= ok
                _save(
                    "chain",
                    dict(
                        U=U,
                        case=case,
                        mix=mix,
                        ok=ok,
                        greedy_exact=g_ok,
                        sampled_exact=s_ok,
                        pair_bad=pair_bad,
                        cand_set_diff=cand_diff,
                        cand_val_diff=val_diff,
                        law_bad=law_bad,
                        drafts_s=dr_s.tolist()[:10],
                        drafts_f=dr_f.tolist()[:10],
                    ),
                )
    return ok_all


def case_time(md):
    if SIM:
        return True
    ckc = _ckc(md)
    for U in [u for u in US if u > 1] or US:
        T = 5 * U
        R = T
        gen = torch.Generator().manual_seed(77 + U)
        d = _inputs(md, U, R, "random", gen)
        par = torch.tensor(_params(U, [1] * U, gen))
        bufs = S2D.Spec2Buffers(md, U)
        bufs.upload(par)
        lr, hd, em = d["lrms"][0], d["heads"][0], d["emb"]
        drafts, me_all = DF.mchain_alloc(md, U, R)
        pg = D2._gather_up(md, [DF.markov_step(0, d["tok"], lr, hd, em, SHARD, COLS, U, T, drafts, me_all)] * COLS)
        fg = _gather_u32(md, [F.fstep(0, d["tok"], lr, hd, em, SHARD, COLS, U, T, drafts, me_all, bufs)] * COLS)
        me_t = ttnn.to_layout(
            ttnn.reshape(
                ttnn.embedding(
                    ttnn.slice(d["tok"], [0, 0], [U, 1]), em, layout=ttnn.ROW_MAJOR_LAYOUT, dtype=ttnn.bfloat16
                ),
                [1, 1, U, 256],
            ),
            ttnn.TILE_LAYOUT,
        )
        lg0 = ttnn.add(
            ttnn.slice(lr, [0, 0, 0, 0], [1, 1, U, SHARD]),
            ttnn.to_layout(ttnn.matmul(me_t, hd, compute_kernel_config=ckc, dtype=ttnn.float32), ttnn.ROW_MAJOR_LAYOUT),
        )
        cv0, ci0 = S2D.local_cands(lg0)
        cv, ci = ttnn.concat([cv0] * COLS, dim=3), ttnn.concat([ci0] * COLS, dim=3)

        def stock_sampled():
            b = ttnn.matmul(me_t, hd, compute_kernel_config=ckc, dtype=ttnn.float32)
            lg = ttnn.add(ttnn.slice(lr, [0, 0, U, 0], [1, 1, 2 * U, SHARD]), ttnn.to_layout(b, ttnn.ROW_MAJOR_LAYOUT))
            S2D.local_cands(lg)
            S2D.draw(drafts, cv, ci, bufs, em, 1, tile_out=True)

        row = dict(U=U)
        row["markov_step_ms"], row["markov_step_progs"] = D2._trace_ms(
            md, lambda: DF.markov_step(1, pg, lr, hd, em, SHARD, COLS, U, T, drafts, me_all)
        )
        row["stock_sampled_ms"], row["stock_sampled_progs"] = D2._trace_ms(md, stock_sampled)
        row["fstep_ms"], row["fstep_progs"] = D2._trace_ms(
            md, lambda: F.fstep(1, fg, lr, hd, em, SHARD, COLS, U, T, drafts, me_all, bufs)
        )
        # breakdown (DSV41_DRAFTF_DBG: 1 no law, 2 no candidates in the scan, 4 argmax-only merges); all-greedy params for comparison
        for dbg in (1, 2, 4, 7):
            os.environ["DSV41_DRAFTF_DBG"] = str(dbg)
            try:
                row[f"fstep_dbg{dbg}_ms"], _ = D2._trace_ms(
                    md, lambda: F.fstep(1, fg, lr, hd, em, SHARD, COLS, U, T, drafts, me_all, bufs)
                )
            finally:
                os.environ.pop("DSV41_DRAFTF_DBG", None)
        bufs_g = S2D.Spec2Buffers(md, U)
        bufs_g.upload(torch.tensor(_params(U, [0] * U, gen)))
        row["fstep_greedy_ms"], _ = D2._trace_ms(
            md, lambda: F.fstep(1, fg, lr, hd, em, SHARD, COLS, U, T, drafts, me_all, bufs_g)
        )
        row["ffinal_ms"], _ = D2._trace_ms(md, lambda: F.ffinal(fg, em, SHARD, COLS, U, T, drafts, bufs))
        row["markov_final_ms"], _ = D2._trace_ms(md, lambda: DF.markov_final(pg, em, SHARD, COLS, U, T, drafts))
        gs = md.compute_with_storage_grid_size()
        row["l1"] = F.l1_bytes(U, COLS, SHARD, grid=(int(gs.x), int(gs.y)))
        _save("time", row)
    return True


STRICT_FLAGS = ("DSV41_RFL_FSTEP_ROOTS", "DSV41_RFL_FSTEP_SORTASC")
STRICT_ARMS = [
    ("off", ()),
    ("roots", ("DSV41_RFL_FSTEP_ROOTS",)),
    ("sortasc", ("DSV41_RFL_FSTEP_SORTASC",)),
    ("both", STRICT_FLAGS),
]


def case_strict(md):
    """rf-lat DSV41_RFL_FSTEP_ROOTS: the fused chain with the flag off vs on on the same inputs, every output compared bit for bit (the 5U drafts,
    me_all, every step tile of every column, the store rows), U x cases x draft modes; and fstep ms per call off / on (U > 1, device only).
    """
    ok_all = True
    for U in US:
        T = 5 * U
        R = 8 if 5 <= T <= 7 else T
        for case in CASES:
            for mix in ("greedy", "sampled", "mixed"):
                gen = torch.Generator().manual_seed(9300 + 10 * U + len(case) + len(mix))
                d = _inputs(md, U, R, case, gen)
                modes = [0] * U if mix == "greedy" else ([1] * U if mix == "sampled" else [u % 2 for u in range(U)])
                par = torch.tensor(_params(U, modes, gen))
                res = {}
                for arm, flags in STRICT_ARMS:
                    for f_ in STRICT_FLAGS:
                        os.environ[f_] = "1" if f_ in flags else "0"
                    b = S2D.Spec2Buffers(md, U)
                    b.upload(par)
                    dr, me, steps = _fused(md, d, U, R, b)
                    st = D2._host(b.store).reshape(5 * U, S.ST_W).long() & 0xFFFFFFFF
                    res[arm] = (dr.long(), D2._bits(me), [torch.stack([x.long() for x in sc]) for sc in steps], st)
                for f_ in STRICT_FLAGS:
                    os.environ[f_] = "0"
                a = res["off"]
                for arm, _ in STRICT_ARMS[1:]:
                    b_ = res[arm]
                    same = dict(
                        drafts=torch.equal(a[0], b_[0]),
                        me_all=torch.equal(a[1], b_[1]),
                        steps=all(torch.equal(x, y) for x, y in zip(a[2], b_[2])),
                        store=torch.equal(a[3], b_[3]),
                    )
                    ok = all(same.values())
                    ok_all &= ok
                    _save("strict", dict(U=U, case=case, mix=mix, arm=arm, ok=ok, **same))
    if not SIM:
        for U in [u for u in US if u > 1]:
            T = 5 * U
            gen = torch.Generator().manual_seed(77 + U)
            d = _inputs(md, U, T, "random", gen)
            bufs = S2D.Spec2Buffers(md, U)
            bufs.upload(torch.tensor(_params(U, [1] * U, gen)))
            lr, hd, em = d["lrms"][0], d["heads"][0], d["emb"]
            drafts, me_all = DF.mchain_alloc(md, U, T)
            fg = _gather_u32(md, [F.fstep(0, d["tok"], lr, hd, em, SHARD, COLS, U, T, drafts, me_all, bufs)] * COLS)
            row = dict(U=U)
            for arm, flags in STRICT_ARMS:
                for f_ in STRICT_FLAGS:
                    os.environ[f_] = "1" if f_ in flags else "0"
                row[f"fstep_{arm}_ms"], _ = D2._trace_ms(
                    md, lambda: F.fstep(1, fg, lr, hd, em, SHARD, COLS, U, T, drafts, me_all, bufs)
                )
            for f_ in STRICT_FLAGS:
                os.environ[f_] = "0"
            _save("strict_time", row)
    return ok_all


CASE_FNS = {"chain": case_chain, "time": case_time, "strict": case_strict}


def _run_all(md):
    ok = True
    for name, fn in CASE_FNS.items():
        if name in ONLY:
            r = fn(md)
            _log(f"DRAFTF_1C_RESULT {name} {'PASS' if r else 'FAIL'}")
            ok &= r
    return ok


@pytest.mark.parametrize("mesh_device", [(1, 1)], indirect=True)
@pytest.mark.parametrize("device_params", D2.PARAMS, indirect=True)
@torch.no_grad()
def test_draftf_one_chip(mesh_device):
    assert _run_all(mesh_device)


if __name__ == "__main__":
    md = ttnn.open_mesh_device(ttnn.MeshShape(1, 1), l1_small_size=16384)
    try:
        with torch.no_grad():
            ok = _run_all(md)
        _log(f"DRAFTF_1C_ALL {'PASS' if ok else 'FAIL'}")
    finally:
        ttnn.close_mesh_device(md)
