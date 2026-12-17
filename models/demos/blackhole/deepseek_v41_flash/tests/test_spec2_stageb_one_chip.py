# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

"""One chip: spec2 Stage B programs (tt/spec2_dev.py) against their reference tt/spec2_stageb.py, and the verify against tt/spec2_verify.py.

cands   ``local_cands`` (typecast + ttnn.topk) of 8 column logits: values / ids equal torch's top-32 of the bf16 logits (as sets per row).
verify  ``s2_verify.cpp`` at U = 1 / 2 / 4 x n = 4 / 6 (+ a ragged span case): greedy / match / block / token rows, a draft that is not the
        store's token (fallback), g < n - 1; a_in and the debug rows equal spec2_stageb.verify_user bit for bit; (tau, Y) of the rule rows vs
        spec2_verify.verify_block / verify_token on the same laws and uniforms (agreement rate reported, >= 99 %).
draw    ``s2_draw.cpp`` at U = 1 / 2 / 4, steps 0 / 2 / 4, tile_out on / off: draft-mode-0 users take the stock tail's token bit for bit;
        sampled users' token and store row equal spec2_stageb.draw_step; embedding row / TILE copy = the table row of the token.
blend   ``s2_blend.cpp``: the confidences of draft-mode-0 users from the stock tail, of the others from the sampled tail.
law     device law check of the verify program: fixed target laws P_0..P_g and drafter laws Q_0..Q_{g-1}, drafts drawn from Q on the host, 3,000
        rounds per rule with fresh uniforms; chi-square of the emitted 2-token histogram against P_0 x P_1.
Env: S2_ONLY (comma list of cands, verify, draw, blend, law), S2_LAW_ROUNDS (default 3000), S2_OUT (json results file).
"""

import json
import os

import pytest
import torch

import ttnn
from models.demos.blackhole.deepseek_v41_flash.tt import spec2_dev as D
from models.demos.blackhole.deepseek_v41_flash.tt import spec2_stageb as S
from models.demos.blackhole.deepseek_v41_flash.tt import spec2_verify as R

ONLY = os.environ.get("S2_ONLY", "cands,verify,draw,blend,law").split(",")
RES = {}


def _done():
    out = os.environ.get("S2_OUT")
    if out:
        json.dump(RES, open(out, "w"), indent=1)


def _col_logits(T, gen, hot, hot_scale=3.0):
    """8 x [T, 16160] fp32 logits: background N(0,1) - 4, the ``hot`` global ids raised by hot_scale * N(0,1) + 2 (per row)."""
    cols = [torch.randn(T, S.SHARD, generator=gen) - 4.0 for _ in range(S.NCOL)]
    for t in hot:
        c, i = t // S.SHARD, t % S.SHARD
        cols[c][:, i] = hot_scale * torch.randn(T, generator=gen) + 2.0
    return cols


def _dev_cands(md, cols):
    """-> (cv, ci) device [1,1,T,256] (8 column top-32s concatenated, as the all-gather lays them out)."""
    vs, is_ = [], []
    for x in cols:
        t = ttnn.from_torch(x.reshape(1, 1, *x.shape), device=md, dtype=ttnn.float32, layout=ttnn.TILE_LAYOUT)
        v, i = D.local_cands(t)
        vs.append(v)
        is_.append(i)
    return ttnn.concat(vs, dim=3), ttnn.concat(is_, dim=3)


def _host_cands(cv, ci):
    """-> per row (vals [8][32] bf16 bits, ids [8][32])."""
    hv = ttnn.to_torch(cv).reshape(-1, 256).contiguous().view(torch.int16).long() & 0xFFFF
    hi = ttnn.to_torch(ci).reshape(-1, 256).long()
    return [
        (
            [hv[r, 32 * c : 32 * c + 32].tolist() for c in range(S.NCOL)],
            [hi[r, 32 * c : 32 * c + 32].tolist() for c in range(S.NCOL)],
        )
        for r in range(hv.shape[0])
    ]


def _rm_u32(md, x):
    return ttnn.from_torch(
        torch.as_tensor(x).to(torch.int32),
        device=md,
        dtype=ttnn.uint32,
        layout=ttnn.ROW_MAJOR_LAYOUT,
        memory_config=ttnn.DRAM_MEMORY_CONFIG,
    )


def _store_upload(md, bufs, rows):
    host = torch.zeros(bufs.rows * 5 * bufs.U, S.ST_W, dtype=torch.int32)
    for k, row in rows.items():
        host[k] = torch.tensor(row, dtype=torch.int32)
    ttnn.copy_host_to_device_tensor(
        ttnn.from_torch(host, dtype=ttnn.uint32, layout=ttnn.ROW_MAJOR_LAYOUT, mesh_mapper=bufs.map), bufs.store
    )


@pytest.mark.parametrize("mesh_device", [(1, 1)], indirect=True)
@torch.no_grad()
def test_cands_one_chip(mesh_device):
    if "cands" not in ONLY:
        pytest.skip("S2_ONLY")
    md = mesh_device
    gen = torch.Generator().manual_seed(1)
    bad = 0
    for T in (4, 10, 24):
        x = torch.randn(T, S.SHARD, generator=gen) * 3
        v, i = D.local_cands(
            ttnn.from_torch(x.reshape(1, 1, T, -1), device=md, dtype=ttnn.float32, layout=ttnn.TILE_LAYOUT)
        )
        hv = ttnn.to_torch(v).reshape(T, 32).float()
        hi = ttnn.to_torch(i).reshape(T, 32).long()
        xb = x.to(torch.bfloat16).float()
        ref = torch.topk(xb, 32, dim=-1).values
        bad += int((hv != ref).any()) + int((xb.gather(1, hi) != hv).any())
        assert all(bool((hv[r, :-1] >= hv[r, 1:]).all()) for r in range(T))
    RES["cands"] = dict(bad=bad, idx_dtype=str(i.dtype))
    _done()
    assert bad == 0


def _verify_case(md, U, n, gen, case):
    T = U * n
    tokens = torch.randperm(S.NCOL * S.SHARD, generator=gen)[:12].tolist()
    cv, ci = _dev_cands(md, _col_logits(T, gen, tokens))
    hc = _host_cands(cv, ci)
    # drafter laws of the store: candidates from logits around the same hot ids
    qv, qi = _dev_cands(md, _col_logits(5 * U, gen, tokens, hot_scale=2.5))
    hq = _host_cands(qv, qi)
    bufs = D.Spec2Buffers(md, U)
    rule = S.RULE_TOKEN if case == "token" else S.RULE_BLOCK
    pars, stores, X = [], {}, torch.zeros(T, dtype=torch.long)
    base = torch.randint(0, S.NCOL * S.SHARD, (T,), generator=gen)
    meta = []
    for u in range(U):
        mode = [S.MODE_RULE, S.MODE_GREEDY, S.MODE_MATCH, S.MODE_RULE][u % 4] if case == "mixed" else S.MODE_RULE
        g = n - 1 if case != "short" else max(1, n - 3)
        r0, nr = u * n, n
        if case == "ragged" and U > 1:
            nr = n - (u % 2)
            r0 = sum(n - (w % 2) for w in range(u))
        uni = {S.P_URES: int(torch.randint(0, S.Q24, (1,), generator=gen))}
        for j in range(6):
            uni[S.P_V + j] = int(torch.randint(0, S.Q24, (1,), generator=gen))
            uni[S.P_ETA + j] = int(torch.randint(0, S.Q24, (1,), generator=gen))
        for s_ in range(5):
            uni[S.P_DQ + s_] = int(torch.randint(0, S.Q24, (1,), generator=gen))
        p = [0] * S.PAR_W
        p[S.P_MODE], p[S.P_INVT], p[S.P_TOPP], p[S.P_TOPK] = mode, S.q16_invT(1.0), S.q24_topp(0.95), 32
        p[S.P_G], p[S.P_DRAFT], p[S.P_RULE], p[S.P_ROW0], p[S.P_NROW] = g, 1, rule, r0, nr
        for k, v in uni.items():
            p[k] = v
        X[r0] = base[r0]
        qtok = []
        for j in range(5):
            t, row = S.draw_step(p, hq[5 * u + j][0], hq[5 * u + j][1], 0, j)
            stores[5 * u + j] = row
            qtok.append(t)
            if j + 1 < nr:
                X[r0 + j + 1] = t
        if case == "fallback" and nr > 2:
            X[r0 + 2] = (X[r0 + 2] + 1) % (S.NCOL * S.SHARD)
        pars.append(p)
        meta.append((r0, nr, qtok))
    bufs.upload(torch.tensor(pars))
    _store_upload(md, bufs, stores)
    ctrl = torch.zeros(T, 32, dtype=torch.int32)
    ctrl[:, 0] = X.to(torch.int32)
    ctrl_t = ttnn.from_torch(
        ctrl, device=md, dtype=ttnn.int32, layout=ttnn.ROW_MAJOR_LAYOUT, memory_config=ttnn.DRAM_MEMORY_CONFIG
    )
    a_in = _rm_u32(md, torch.full((T, 1), 7))
    D.verify(cv, ci, _rm_u32(md, base.reshape(T, 1)), ctrl_t, bufs, a_in, U, n)
    a_dev = ttnn.to_torch(a_in).reshape(-1).long() & 0xFFFFFFFF
    dbg_dev = ttnn.to_torch(bufs.dbg).reshape(U, S.DBG_W).long()
    ok, agree, ruled = True, 0, 0
    for u in range(U):
        r0, nr, qtok = meta[u]
        p = pars[u]
        P = [S.law(*hc[r0 + j], p[S.P_INVT], p[S.P_TOPP], p[S.P_TOPK]) for j in range(nr)]
        Q = [S.store_law(stores[5 * u + j]) for j in range(5)]
        xs = [int(x) for x in X[r0 : r0 + nr]]
        a_ref, dref = S.verify_user(p, P, Q, xs, [int(b) for b in base[r0 : r0 + nr]], qtok, nr)
        dv = dbg_dev[u].tolist()
        same = a_dev[r0 : r0 + nr].tolist() == a_ref and dv[:7] == [
            dref["mode"],
            dref["tau"],
            dref["Y"],
            dref["g"],
            dref["rs"],
            dref["wg"],
            dref["why"],
        ]
        ok &= same
        if not same:
            print(
                f"S2 verify MISMATCH U={U} n={n} case={case} u={u}: dev a {a_dev[r0:r0+nr].tolist()} dbg {dv[:7]} ref a {a_ref} dbg {dref}"
            )
        if dref["mode"] == S.MODE_RULE:
            ruled += 1
            g = dref["g"]
            first = P[dref["tau"]][0]  # (both inverse-CDF walks in P_tau's candidate order)
            vocab = first + sorted(({t for lw in P + Q[:g] for t in lw[0]} | set(xs)) - set(first))
            Pd, Qd = S.dense(P[: g + 1], vocab).unsqueeze(0), S.dense(Q[:g], vocab).unsqueeze(0)
            Xi = torch.tensor([[vocab.index(x) for x in xs[1 : g + 1]]])
            ures = torch.tensor([p[S.P_URES] / S.Q24], dtype=torch.float64)
            if rule == S.RULE_BLOCK:
                eta = torch.tensor([[p[S.P_ETA + i] / S.Q24 for i in range(g + 1)]], dtype=torch.float64)
                tau, Y = R.verify_block(Pd, Qd, Xi, eta, ures)
            else:
                ua = torch.tensor([[p[S.P_ETA + j + 1] / S.Q24 for j in range(g)]], dtype=torch.float64)
                tau, Y = R.verify_token(Pd, Qd, Xi, ua, ures)
            agree += int(int(tau) == int(dv[1]) and vocab[int(Y)] == int(dv[2]))
    return ok, agree, ruled


@pytest.mark.parametrize("mesh_device", [(1, 1)], indirect=True)
@torch.no_grad()
def test_verify_one_chip(mesh_device):
    if "verify" not in ONLY:
        pytest.skip("S2_ONLY")
    md = mesh_device
    gen = torch.Generator().manual_seed(11)
    res, ok_all, agree, ruled = [], True, 0, 0
    for U in (1, 2, 4):
        for n in (4, 6):
            for case in ("block", "token", "mixed", "fallback", "short", "ragged"):
                for rep in range(4):
                    ok, a, r = _verify_case(md, U, n, gen, case)
                    ok_all &= ok
                    agree += a
                    ruled += r
                    res.append(dict(U=U, n=n, case=case, rep=rep, exact=ok, agree=a, ruled=r))
    RES["verify"] = dict(cases=len(res), all_exact=ok_all, rule_rows=ruled, agree_vs_spec2_verify=agree, rows=res)
    _done()
    print(
        f"S2 verify: {len(res)} cases, device == spec2_stageb: {ok_all}; rule rows {ruled}, (tau, Y) == spec2_verify on {agree}"
    )
    assert ok_all
    assert ruled > 50 and agree >= 0.99 * ruled


@pytest.mark.parametrize("mesh_device", [(1, 1)], indirect=True)
@torch.no_grad()
def test_draw_one_chip(mesh_device):
    """s2_draw: draft-mode-0 users take the stock tail's token (gsrc row step U + u) bit for bit; sampled users = spec2_stageb.draw_step
    (token and store row); embedding row and TILE copy = the table row of the token (TILE: +0.0 for zeros, as pair_select / tilize).
    """
    if "draw" not in ONLY:
        pytest.skip("S2_ONLY")
    md = mesh_device
    gen = torch.Generator().manual_seed(21)
    V, E = S.NCOL * S.SHARD, 256
    embed_h = torch.randn(V, E, generator=gen).to(torch.bfloat16)
    embed_h[:, :3] = -0.0
    embed = ttnn.from_torch(
        embed_h, device=md, dtype=ttnn.bfloat16, layout=ttnn.ROW_MAJOR_LAYOUT, memory_config=ttnn.DRAM_MEMORY_CONFIG
    )
    ok_all, cases = True, 0
    for U in (1, 2, 4):
        for step in (0, 2, 4):
            for tile_out in (False, True):
                bufs = D.Spec2Buffers(md, U)
                hot = torch.randperm(V, generator=gen)[:10].tolist()
                cv, ci = _dev_cands(md, _col_logits(U, gen, hot))
                hc = _host_cands(cv, ci)
                gh = torch.randint(0, V, (5 * U, 1), generator=gen)
                gsrc = _rm_u32(md, gh)
                pars = []
                for u in range(U):
                    p = [0] * S.PAR_W
                    p[S.P_INVT], p[S.P_TOPP], p[S.P_TOPK], p[S.P_DRAFT] = (
                        S.q16_invT(0.8 + 0.2 * u),
                        S.q24_topp(0.95),
                        32,
                        u % 2,
                    )
                    p[S.P_DQ + step] = int(torch.randint(0, S.Q24, (1,), generator=gen))
                    pars.append(p)
                bufs.upload(torch.tensor(pars))
                _store_upload(md, bufs, {})
                outs = D.draw(gsrc, cv, ci, bufs, embed, step, tile_out=tile_out)
                tok = ttnn.to_torch(outs[0]).reshape(-1).long()
                st = ttnn.to_torch(bufs.store).reshape(5 * U, S.ST_W).long()
                for u in range(U):
                    t_ref, row_ref = S.draw_step(pars[u], hc[u][0], hc[u][1], int(gh[step * U + u]), step)
                    good = int(tok[u]) == t_ref
                    if row_ref is not None:
                        good &= st[5 * u + step].tolist() == row_ref
                    else:
                        good &= int(tok[u]) == int(gh[step * U + u])
                    ok_all &= good
                    if not good:
                        print(f"S2 draw MISMATCH U={U} step={step} u={u}: dev {int(tok[u])} ref {t_ref}")
                emb = ttnn.to_torch(outs[1]).reshape(U, E)
                ok_all &= bool(torch.equal(emb.view(torch.int16), embed_h[tok].view(torch.int16)))
                if tile_out:
                    et = ttnn.to_torch(outs[2]).reshape(U, E)
                    want = embed_h[tok].clone()
                    want[want == 0] = 0.0
                    ok_all &= bool(torch.equal(et.view(torch.int16), want.view(torch.int16)))
                cases += 1
    RES["draw"] = dict(cases=cases, all_exact=ok_all)
    _done()
    assert ok_all


@pytest.mark.parametrize("mesh_device", [(1, 1)], indirect=True)
@torch.no_grad()
def test_blend_one_chip(mesh_device):
    """s2_blend: element i U + u = b where user u's draft mode is 1, else a."""
    if "blend" not in ONLY:
        pytest.skip("S2_ONLY")
    md = mesh_device
    gen = torch.Generator().manual_seed(41)
    ok = True
    for U in (1, 2, 4):
        bufs = D.Spec2Buffers(md, U)
        dm = [(u * 7 + 1) % 2 for u in range(U)]
        pars = [[0] * S.PAR_W for _ in range(U)]
        for u in range(U):
            pars[u][S.P_DRAFT] = dm[u]
        bufs.upload(torch.tensor(pars))
        ah = torch.randint(0, 65536, (1, 5 * U), generator=gen)
        bh = torch.randint(0, 65536, (1, 5 * U), generator=gen)
        out = D.blend(_rm_u32(md, ah), _rm_u32(md, bh), bufs, U)
        got = ttnn.to_torch(out).reshape(-1).long()
        want = torch.tensor([int(bh[0, i]) if dm[i % U] else int(ah[0, i]) for i in range(5 * U)])
        ok &= bool(torch.equal(got, want))
    RES["blend"] = dict(all_exact=ok)
    _done()
    assert ok


@pytest.mark.parametrize("mesh_device", [(1, 1)], indirect=True)
@torch.no_grad()
def test_law_one_chip(mesh_device):
    """Prefix-independent toy target (P_j fixed rows) and drafter (Q_j fixed): the emitted tokens must be independent draws from P_0, P_1."""
    if "law" not in ONLY:
        pytest.skip("S2_ONLY")
    from scipy.stats import chi2

    md = mesh_device
    gen = torch.Generator().manual_seed(31)
    rounds = int(os.environ.get("S2_LAW_ROUNDS", "3000"))
    n, U, g = 4, 1, 3
    hot = torch.randperm(S.NCOL * S.SHARD, generator=gen)[:5].tolist()
    cols = [torch.full((n, S.SHARD), -30.0) - torch.rand(n, S.SHARD, generator=gen) for _ in range(S.NCOL)]
    qcols = [torch.full((5, S.SHARD), -30.0) - torch.rand(5, S.SHARD, generator=gen) for _ in range(S.NCOL)]
    for t in hot:
        c, i = t // S.SHARD, t % S.SHARD
        cols[c][:, i] = 1.2 * torch.randn(n, generator=gen)
        qcols[c][:, i] = 1.2 * torch.randn(5, generator=gen)
    cv, ci = _dev_cands(md, cols)
    qv, qi = _dev_cands(md, qcols)
    hc, hq = _host_cands(cv, ci), _host_cands(qv, qi)
    invT, topp = S.q16_invT(1.0), S.Q24
    P = [S.law(*hc[j], invT, topp, 32) for j in range(n)]
    Qlaw = [S.law(*hq[j], invT, topp, 32) for j in range(5)]
    bufs = D.Spec2Buffers(md, U)
    a_in = _rm_u32(md, torch.zeros(n, 1))
    base_t = _rm_u32(md, torch.zeros(n, 1))
    out = {}
    for rule in (S.RULE_BLOCK, S.RULE_TOKEN):
        cnt = {}
        for _ in range(rounds):
            U24 = lambda: int(torch.randint(0, S.Q24, (1,), generator=gen))  # noqa: E731
            xs, rows = [hot[0]], {}
            for j in range(5):
                t = Qlaw[j][0][S.draw(Qlaw[j][1], U24())]
                row = [0] * S.ST_W
                row[S.ST_IDS : S.ST_IDS + len(Qlaw[j][0])] = Qlaw[j][0]
                row[S.ST_WTS : S.ST_WTS + len(Qlaw[j][1])] = Qlaw[j][1]
                row[S.ST_TOK], row[S.ST_K] = t, len(Qlaw[j][0])
                rows[j] = row
                if j < g:
                    xs.append(t)
            p = [0] * S.PAR_W
            p[S.P_MODE], p[S.P_INVT], p[S.P_TOPP], p[S.P_TOPK], p[S.P_G], p[S.P_RULE], p[S.P_NROW] = (
                2,
                invT,
                topp,
                32,
                g,
                rule,
                n,
            )
            for k in list(range(S.P_ETA, S.P_ETA + 6)) + [S.P_URES] + list(range(S.P_V, S.P_V + 6)):
                p[k] = U24()
            bufs.upload(torch.tensor([p]))
            _store_upload(md, bufs, rows)
            ctrl = torch.zeros(n, 32, dtype=torch.int32)
            ctrl[:, 0] = torch.tensor(xs, dtype=torch.int32)
            ctrl_t = ttnn.from_torch(
                ctrl, device=md, dtype=ttnn.int32, layout=ttnn.ROW_MAJOR_LAYOUT, memory_config=ttnn.DRAM_MEMORY_CONFIG
            )
            D.verify(cv, ci, base_t, ctrl_t, bufs, a_in, U, n)
            a = (ttnn.to_torch(a_in).reshape(-1).long() & 0xFFFFFFFF).tolist()
            m = 0
            while m < g and a[m] == xs[m + 1]:
                m += 1
            em = xs[1 : m + 1] + [a[m]]
            if len(em) < 2:  # the next round's first token: a target draw from P_1 (prefix-independent toy)
                em.append(P[1][0][S.draw(P[1][1], U24())])
            k2 = tuple(em[:2])
            cnt[k2] = cnt.get(k2, 0) + 1
        exp = {(x, y): wx / S.Q24 * wy / S.Q24 * rounds for x, wx in zip(*P[0]) for y, wy in zip(*P[1])}
        keys = [k for k in exp if exp[k] >= 5]
        chi = sum((cnt.get(k, 0) - exp[k]) ** 2 / exp[k] for k in keys)
        other_o, other_e = rounds - sum(cnt.get(k, 0) for k in keys), rounds - sum(exp[k] for k in keys)
        df = len(keys) - 1
        if other_e >= 5:
            chi += (other_o - other_e) ** 2 / other_e
            df += 1
        pv = float(chi2.sf(chi, df))
        out["block" if rule == S.RULE_BLOCK else "token"] = dict(rounds=rounds, chi2=chi, df=df, p=pv)
        print(f"S2 law rule={rule}: chi2 {chi:.1f} df {df} p {pv:.3g}")
    RES["law"] = out
    _done()
    assert min(v["p"] for v in out.values()) > 1e-3
