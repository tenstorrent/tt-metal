# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0
"""Full 4x8 mesh, one boot: load-based decode buckets (DSV41_LOAD_TRACES) at the served build, 40 layers. Next to the full adaptive set (k = 3, 5)
the bucket runners of the first Ub users of every mesh row are built as the server builds them (generator_vllm: SpecRunner(..., drafter=
seedr.drafter_root.view_users(Ub), Ub=Ub)), every runner compiled before any trace exists, then captured. Both take forced agent routes
(MB_ROUTES, test_draft2_round_ab._Routes); a bucket runner gets the rows of its users out of the full block's routes, so both see the same
routes for the same users.

Per k and arm (full / bucket alternated QW_ALT times from the same restored state):
  - exactness of the users u < Ub of every mesh row: logits of trace A (bit for bit), the mono round's read-back pack (accepted tokens, accept
    counts, drafts, confidences) and the served greedy round (r._round with greedy rows: a, m, drafts, confidences) of the bucket runner
    against the full runner's rows of the same users;
  - time: unprofiled replay walls M, A, B1, B2, SRV_s (A + S + B1 + B2 back to back, sampled rows) and H_s (host-inclusive served round).
Results: FD_OUT/qw292_bucket_ab.json and QWB_ARM / QWB_AB lines. Env: QW_UBS (default "1"), QW_LT_KS ("1:3,5;2:3,5"; default every k of the
full set), QW_ALT (3), QW_SEEDS (route draws, 1), QW_WALLS, plus the FD_* / MB_ROUTES variables of test_draft2_round_ab.py.
"""

import json
import os
import statistics
import time

import numpy as np
import pytest
import torch

import ttnn
from models.demos.blackhole.deepseek_v41_flash.tests import test_draft2_round_ab as D
from models.demos.blackhole.deepseek_v41_flash.tests import test_fusedec_round_prof as RP
from models.demos.blackhole.deepseek_v41_flash.tt.spec_model import SpecRunner

UBS = [int(x) for x in os.environ.get("QW_UBS", "1").split(",") if x.strip()]
ROUTES_ON = os.environ.get("QW_ROUTES", "1") == "1"  # 0: natural routing (the router's own ids), no forced routes
DIAG = (
    os.environ.get("QW_DIAG", "0") == "1"
)  # per mesh row / block row checks + a full arm with the other users' tokens changed
ALT = int(os.environ.get("QW_ALT", "3"))
SEEDS = int(os.environ.get("QW_SEEDS", "1"))
WALLS = os.environ.get("QW_WALLS", "M,A,B1,B2,SRV_s,H_s").split(",")
GREEDY = dict(temperature=0.0, top_k=1, top_p=1.0)
SAMPLED = dict(temperature=0.6, top_k=0, top_p=0.95)


def _ks_for(Ub, ks):
    for part in [p for p in os.environ.get("QW_LT_KS", "").split(";") if p.strip()]:
        u, _, kk = part.partition(":")
        if int(u) == Ub:
            return [k for k in ks if k in {int(x) for x in kk.split(",") if x.strip()}]
    return list(ks)


def _sub_routes(ids, rows, U, Ub, n):
    """the route rows of users u < Ub of every mesh row out of a full block's routes [L, rows * U * n, 6] (token row r * U * n + u * n + j)"""
    sel = [r * U * n + u * n + j for r in range(rows) for u in range(Ub) for j in range(n)]
    return np.ascontiguousarray(ids[:, sel])


def _sel_logits(lg, rows, cols, U, Ub, n):
    """per device: the logit rows of users u < Ub (rows u * n + j of the device's block)"""
    out = []
    for d, t in enumerate(lg):
        t2 = t.reshape(-1, t.shape[-1])
        out.append(t2[: Ub * n] if U == Ub else torch.cat([t2[u * n : (u + 1) * n] for u in range(Ub)]))
    return out


def _sel_rows(x, phys, B):
    """a host read-back with a leading per-user dim of B -> the rows of ``phys``; anything else unchanged"""
    if torch.is_tensor(x):
        return x[phys] if x.dim() >= 1 and int(x.shape[0]) == B else x
    if isinstance(x, (list, tuple)):
        return type(x)(_sel_rows(v, phys, B) for v in x)
    return x


def _diff(a, b):
    if torch.is_tensor(a) and torch.is_tensor(b):
        if a.shape != b.shape:
            return f"shape {tuple(a.shape)} vs {tuple(b.shape)}"
        n = int((a != b).sum())
        if n and a.is_floating_point():
            return [
                n,
                round(float((a.float() - b.float()).abs().max()), 6),
                [round(x, 5) for x in a.reshape(-1)[:5].tolist()],
                [round(x, 5) for x in b.reshape(-1)[:5].tolist()],
            ]
        return n
    if isinstance(a, (list, tuple)):
        return [_diff(x, y) for x, y in zip(a, b)]
    return None if a == b else f"{a} vs {b}"


def _diag(*a):
    try:
        return _diag0(*a)
    except Exception as e:  # noqa: BLE001 (diagnostics only)
        return f"diag failed: {type(e).__name__}: {e}"


def _diag0(lg, lg_ref, pk, pk_ref, rows, cols, Ub, n):
    """per mesh row: logits PCC and bit equality of the live block rows, argmax of the logits (columns concatenated) against the pack's argmax
    ids of both sides (checks the row selection), argmax equality per block row j"""
    out = []
    for r in range(rows):
        a = torch.cat([lg[r * cols + c] for c in range(cols)], dim=-1)
        b = torch.cat([lg_ref[r * cols + c] for c in range(cols)], dim=-1)
        am, bm = a.argmax(-1), b.argmax(-1)
        ids = pk[0][r * Ub : (r + 1) * Ub].reshape(-1)[: Ub * n].long() if torch.is_tensor(pk[0]) else None
        ids_ref = pk_ref[0][r * Ub : (r + 1) * Ub].reshape(-1)[: Ub * n].long() if torch.is_tensor(pk_ref[0]) else None
        out.append(
            dict(
                row=r,
                pcc=round(D._pcc([a], [b]), 6),
                bitexact=bool(torch.equal(a.view(torch.int32), b.view(torch.int32))),
                argmax_eq_per_j=[bool(x) for x in (am == bm).tolist()],
                logit_argmax_vs_pack=None if ids is None else bool(torch.equal(am, ids)),
                ref_logit_argmax_vs_pack=None if ids_ref is None else bool(torch.equal(bm, ids_ref)),
            )
        )
    return out


@pytest.mark.parametrize("mesh_device", [(4, 8)], indirect=True)
@pytest.mark.parametrize("device_params", RP.PARAMS, indirect=True)
@pytest.mark.timeout(10800)
@torch.no_grad()
def test_qw292_bucket_ab(mesh_device):
    md = mesh_device
    Z = dict(np.load(D.ROUTES)) if ROUTES_ON else {}
    out_dir = RP.OUT
    os.makedirs(out_dir, exist_ok=True)
    D._set_flags(None)
    gen, runner, X, base = RP._setup(md, None)
    spec = gen.spec
    full = dict(spec.runners)
    master = spec.seedr
    rows, cols = md.shape
    U = master.U
    dr = master.drafter_root
    buckets = {}
    for Ub in UBS:
        assert Ub < U, (Ub, U)
        dv = dr.view_users(Ub)
        buckets[Ub] = {k: SpecRunner(gen.m, k, drafter=dv, Ub=Ub) for k in _ks_for(Ub, sorted(full))}
    D._log(
        f"QWB setup: B={RP.B} U={U} full ks {sorted(full)} buckets {dict((u, sorted(s)) for u, s in buckets.items())}"
    )
    Xw = torch.cat([X, X[:, :1].repeat(1, 8)], dim=1)[:, :8]
    routes = {}
    for k, r in full.items() if ROUTES_ON else ():
        routes[("full", k)] = (D._Routes(md, r.dec, Z[f"off_k{k}_s0"]), None)
    for Ub, rs in buckets.items() if ROUTES_ON else ():
        for k, br in rs.items():
            routes[(Ub, k)] = (D._Routes(md, br.dec, _sub_routes(Z[f"off_k{k}_s0"], rows, U, Ub, br.n)), Ub)
    from models.demos.blackhole.deepseek_v41_flash.tt import moe_rc

    if moe_rc.rc_R():
        moe_rc.set_tables(md, on=True)
    t0 = time.time()
    for k, r in full.items():
        r.prepare(Xw[:, : r.n], base)
    for Ub, rs in buckets.items():
        for k, br in rs.items():
            br.prepare(Xw[br.phys, : br.n], base[br.phys])
    D._log(f"QWB compile pass in {time.time() - t0:.0f} s")
    t0 = time.time()
    for k, r in full.items():
        r.capture_trace()
    for Ub, rs in buckets.items():
        for k, br in rs.items():
            br.capture_trace()
    D._log(f"QWB captured in {time.time() - t0:.0f} s")
    if hasattr(gen.m, "mem_report"):
        gen.m.mem_report("qw292 harness: full + bucket runners captured")

    res = dict(
        meta=dict(B=RP.B, U=U, layers=RP.LAYERS, base=base.tolist(), ubs=UBS, alt=ALT, seeds=SEEDS, routes=D.ROUTES)
    )
    ok_all = True
    D._timed(f"{D.AGENT} qw292 bucket A/B B={RP.B} Ub {UBS}")
    try:
        for Ub, rs in buckets.items():
            for k, br in rs.items():
                r = full[k]
                phys = br.phys
                Bf, n = r.B, r.n
                Xf, Xb, bb = Xw[:, :n], Xw[phys, :n], base[phys]

                def fresh(x, xr, bs):
                    r.dec.restore_states(r.snaps)
                    br.dec.restore_states(br.snaps)
                    x._ensure(bs)
                    x._use(bs)
                    x.dec.set_force(x.n - 1)
                    x._feed(xr, bs)

                def one(x, xr, bs):
                    fresh(x, xr, bs)
                    D._xt(md, x.tid_a)
                    ttnn.synchronize_device(md)
                    lg = D._logits(x.cur_logits)
                    fresh(x, xr, bs)
                    D._xt(md, x.tid)
                    ttnn.synchronize_device(md)
                    pk = D._host(x._readback(x.pack_mono))
                    fresh(x, xr, bs)
                    sg = D._served(x, xr, bs, GREEDY) if (x.sampled and x.split_tail) else None
                    w = {}
                    fresh(x, xr, bs)
                    for nm, tid in (("M", x.tid), ("A", x.tid_a), ("B1", x.tid_b1), ("B2", x.tid_b2)):
                        if tid is not None and nm in WALLS:
                            w[nm] = RP._wall(md, lambda tid=tid: D._xt(md, tid))
                    if x.sampled and x.split_tail:
                        D._set_cfg(x, SAMPLED)
                        if "SRV_s" in WALLS:

                            def srv_round():
                                D._xt(md, x.tid_a)
                                x.tid_s.replay()
                                ttnn.execute_trace(md, x.tid_b1, cq_id=0, blocking=False)
                                ttnn.execute_trace(md, x.tid_b2, cq_id=0, blocking=False)

                            w["SRV_s"] = RP._wall(md, srv_round)
                        if "H_s" in WALLS:
                            x.sample_cfg = dict(SAMPLED, gens=torch.Generator().manual_seed(7))
                            try:
                                w["H_s"] = RP._wall(md, lambda: x._round(xr, bs, None, lazy_tail=False), reps=D.H_REPS)
                            finally:
                                x.sample_cfg = None
                    ttnn.synchronize_device(md)
                    r.dec.restore_states(r.snaps)
                    br.dec.restore_states(br.snaps)
                    return lg, pk, sg, w

                per_draw = {}
                for s in range(SEEDS):
                    if ROUTES_ON:
                        routes[("full", k)][0].set(Z[f"off_k{k}_s{s}"])
                        routes[(Ub, k)][0].set(_sub_routes(Z[f"off_k{k}_s{s}"], rows, U, Ub, n))
                    walls, checks, ref_f, ref_b = {"full": [], "bucket": []}, [], None, None
                    for i, v in enumerate(["full", "bucket"] * ALT):
                        x, xr, bs = (r, Xf, base) if v == "full" else (br, Xb, bb)
                        lg, pk, sg, w = one(x, xr, bs)
                        if v == "full":
                            lg_s = _sel_logits(lg, rows, cols, U, Ub, n)
                            pk_s, sg_s = _sel_rows(pk, phys, Bf), _sel_rows(sg, phys, Bf)
                            cur = (lg_s, pk_s, sg_s)
                            chk = dict(arm=i, v=v)
                            if ref_f is not None:
                                chk["repeat_bitexact"] = (
                                    D._eq(lg_s, ref_f[0]) and D._eq(pk_s, ref_f[1]) and D._eq(sg_s, ref_f[2])
                                )
                            ref_f = ref_f or cur
                        else:
                            lg_s = _sel_logits(lg, rows, cols, Ub, Ub, n)
                            cur = (lg_s, pk, sg)
                            chk = dict(
                                arm=i,
                                v=v,
                                logits_bitexact=D._eq(lg_s, ref_f[0]),
                                logits_pcc=round(D._pcc(lg_s, ref_f[0]), 7),
                                pack_equal=D._eq(pk, ref_f[1]),
                                pack_diff=_diff(pk, ref_f[1]),
                                served_greedy_equal=D._eq(sg, ref_f[2]) if sg is not None else None,
                                served_greedy_diff=_diff(sg, ref_f[2]) if sg is not None else None,
                            )
                            if ref_b is not None:
                                chk["repeat_bitexact"] = (
                                    D._eq(lg_s, ref_b[0]) and D._eq(pk, ref_b[1]) and D._eq(sg, ref_b[2])
                                )
                            ref_b = ref_b or cur
                            chk["pass"] = bool(
                                chk["logits_bitexact"] and chk["pack_equal"] and chk["served_greedy_equal"] is not False
                            )
                            ok_all &= chk["pass"]
                            if DIAG:
                                chk["diag"] = _diag(lg_s, ref_f[0], pk, ref_f[1], rows, cols, Ub, n)
                        checks.append(chk)
                        walls[v].append(w)
                        D._log(
                            f"QWB_ARM Ub={Ub} k={k} s={s} {json.dumps(chk, default=str)} walls {json.dumps({a: round(b, 4) for a, b in w.items()})}"
                        )
                    if DIAG:
                        dead = [i for i in range(Bf) if i not in set(phys.tolist())]
                        Xp = Xf.clone()
                        Xp[dead] = torch.randint(
                            1000, 100000, (len(dead), n), generator=torch.Generator().manual_seed(11)
                        )
                        lg, pk, sg, _ = one(r, Xp, base)
                        lg_s = _sel_logits(lg, rows, cols, U, Ub, n)
                        dchk = dict(
                            v="full_other_users_changed",
                            logits_bitexact=D._eq(lg_s, ref_f[0]),
                            logits_pcc=round(D._pcc(lg_s, ref_f[0]), 7),
                            pack_diff=_diff(_sel_rows(pk, phys, Bf), ref_f[1]),
                            diag=_diag(lg_s, ref_f[0], _sel_rows(pk, phys, Bf), ref_f[1], rows, cols, Ub, n),
                        )
                        checks.append(dchk)
                        D._log(f"QWB_DIAG Ub={Ub} k={k} s={s} {json.dumps(dchk, default=str)}")
                    med = {v: {nm: statistics.median([w[nm] for w in walls[v]]) for nm in walls[v][0]} for v in walls}
                    per_draw[s] = dict(
                        walls=walls,
                        median=med,
                        saving_ms={
                            nm: round(med["full"][nm] - med["bucket"][nm], 4)
                            for nm in med["full"]
                            if nm in med["bucket"]
                        },
                        checks=checks,
                    )
                    D._log(f"QWB_DRAW Ub={Ub} k={k} s={s} median {json.dumps(med)} saving {per_draw[s]['saving_ms']}")
                res[f"Ub{Ub}_k{k}"] = dict(T_full=r.U * n, T_bucket=br.U * n, draws=per_draw)
                sav = {
                    nm: round(statistics.median([d["saving_ms"][nm] for d in per_draw.values()]), 4)
                    for nm in next(iter(per_draw.values()))["saving_ms"]
                }
                D._log(f"QWB_AB Ub={Ub} k={k} T {r.U * n} -> {br.U * n} saving {sav}")
                json.dump(res, open(os.path.join(out_dir, "qw292_bucket_ab.json"), "w"), indent=1, default=str)
    finally:
        D._timed(f"{D.AGENT} qw292 bucket A/B B={RP.B}", end=True)
    json.dump(res, open(os.path.join(out_dir, "qw292_bucket_ab.json"), "w"), indent=1, default=str)
    D._log("QWB_DONE ok=" + str(ok_all))
    assert ok_all
