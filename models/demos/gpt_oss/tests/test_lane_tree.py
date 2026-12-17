# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

"""DFLASH_LANE_TREE (dflash/batched.py, kernels/lane_tree.hpp) on a 1 x 4 mesh:
1. drafter draws with TREE_DRAFT (chain draws, siblings without replacement, gate, b2) == a host mirror;
2. the glue (gate, slots 4 .. 7, logical / flagged positions) == a host mirror;
3. the tree verify (LANE_TREE: rrs2x / lev_row / plain draws on tree users' rows, chain LEV elsewhere) == a host mirror;
4. the walk (accepted path -> chain format, move records) == a host mirror;
5. the K / V move (target BFP8_b layers by both page tables, drafter BF16 layers) == the rows moved on the host;
6. exactness of the whole tree round (host mirror, prefix-dependent target): the emitted tokens' joint distribution
   == the target's (chi2), against the chain round's acceptance.

    pytest models/demos/gpt_oss/tests/test_lane_tree.py -s
"""

import os
import random
import types

import pytest
import torch

import ttnn
from models.demos.gpt_oss.tests.test_lane_lev import ACC_SALT, _lev, _pick, _top33, _u, _weights
from models.demos.gpt_oss.tests.test_lane_sample import (  # noqa: F401
    PER_DEV,
    VOCAB,
    _bf16_key,
    _ids,
    _logits,
    _rep,
    mesh,
)
from models.demos.gpt_oss.tt.dflash import batched as bmod
from models.demos.gpt_oss.tt.dflash.argmax import lev_qinv
from models.demos.gpt_oss.tt.dflash.batched import _LaneSample

SIB_SALT, B2_SALT, ACC2_SALT = 0x68E31DA4, 0x1B873593, 0x27D4EB2F
FLAG = 0x40000000
DEPTH = [0, 1, 2, 3, 3, 2, 1, 2]
C1 = [1, 2, 3, None, None, None, 7, None]
C2 = [6, 5, 4, None, None, None, None, None]
G16 = int(round(bmod.LANE_TREE_GATE * 65536))


def _pick_excl(ti, tw, x, u):
    tot = sum(w for i, w in zip(ti, tw) if i != x)
    if tot == 0:
        return -1
    t = (tot * u) >> 32
    c, last = 0, -1
    for i, w in zip(ti, tw):
        if i == x or w == 0:
            continue
        last = i
        c += w
        if c > t:
            return i
    return last


def _draw_r(ti, r, uu):
    rt = sum(r)
    if rt == 0:
        return ti[-1]
    t = (rt >> 32) * uu + (((rt & 0xFFFFFFFF) * uu) >> 32)
    c = 0
    for i, x in zip(ti, r):
        c += x
        if c > t and x > 0:
            return i
    return ti[-1]


def _lev_w(ti, tw, qi, qw, d, seed, pos):
    """lev_row on weights (keep >= 2)."""
    tot, qd, qtot = sum(tw), dict(zip(qi, qw)), sum(qw)
    pd = dict(zip(ti, tw))
    wq, wp = qd.get(d, 0), pd.get(d, 0)
    uu = _u(seed, pos)
    if wq == 0 or qtot == 0:
        return _pick(ti, tw, uu)
    u1 = _u(seed ^ ACC_SALT, pos)
    if u1 * wq * tot < (wp * qtot) << 32:  # (exact: sample_row.hpp accept_below)
        return d
    r = [max(0, a * qtot - qd.get(i, 0) * tot) >> 22 for i, a in zip(ti, tw)]
    return _draw_r(ti, r, uu)


def _rrs2x(ti, tw, qi, qw, a, b, seed, pos):
    """rrs2x (keep >= 2): a ~ q, b ~ q without a."""
    tot, qd, qtot = sum(tw), dict(zip(qi, qw)), sum(qw)
    pd = dict(zip(ti, tw))
    wq, wp = qd.get(a, 0), pd.get(a, 0)
    if wq == 0 or qtot == 0:
        return _pick(ti, tw, _u(seed, pos))
    u1 = _u(seed ^ ACC_SALT, pos)
    if u1 * wq * tot < (wp * qtot) << 32:  # (exact: sample_row.hpp accept_below)
        return a
    r = [max(0, x * qtot - qd.get(i, 0) * tot) >> 22 for i, x in zip(ti, tw)]
    rt = sum(r)
    if rt == 0:
        return ti[-1]
    rb = dict(zip(ti, r)).get(b, 0)
    q2tot = qtot - wq
    w2b = 0 if b == a else qd.get(b, 0)
    u2 = _u(seed ^ ACC2_SALT, pos)
    if w2b > 0 and q2tot > 0 and u2 * w2b * rt < (rb * q2tot) << 32:  # (exact)
        return b
    r2 = [max(0, x * q2tot - (0 if i == a else qd.get(i, 0)) * rt) >> 29 for i, x in zip(ti, r)]
    return _draw_r(ti, r2, _u(seed, pos))


def _draft_row(ti, tw, seed, pos, s):
    """TREE_DRAFT row s (seed already salted): (token, col 1, col 2)."""
    tok = _pick(ti, tw, _u(seed, pos)) if len(ti) > 1 else (ti[0] if ti else 0)
    c1, c2 = -1, 0
    if 1 <= s <= 3 and len(ti) > 1:
        c1 = _pick_excl(ti, tw, tok, _u(seed ^ SIB_SALT, pos))
        if s == 1:
            c2 = 1 if (tw[0] << 16) < G16 * sum(tw) else 0
        elif s == 2:
            c2 = _pick(ti, tw, _u(seed ^ B2_SALT, pos))
    elif s == 2:
        c2 = tok
    return tok, c1, c2


def _glue(d3, look, kcap, pos_rows, pos_um, U):
    """lane_tree_glue.cpp: (drafts [rows], vpos [rows], pos_ba [rows], tree users)."""
    rows = 8 * U
    d = [d3[r][0] for r in range(rows)]
    vp, pb, tus = list(pos_rows), list(pos_um), []
    for u in range(U):
        tree = d3[U + u][2] == 1 and all(d3[s * U + u][1] >= 0 for s in (1, 2, 3))
        tree = tree and all(look[s * U + u] < 0 for s in range(1, 8))
        start = pos_rows[u]
        tree = tree and kcap[u] < 1e6 and start + 7 <= kcap[u]
        if tree:
            tus.append(u)
            d[4 * U + u], d[5 * U + u] = d3[3 * U + u][1], d3[2 * U + u][1]
            d[6 * U + u], d[7 * U + u] = d3[U + u][1], d3[2 * U + u][2]
            for s in range(8):
                vp[s * U + u] -= s - DEPTH[s]
            pb[8 * u] |= FLAG
    return d, vp, pb, tus


def _walk(d, v, pb, U):
    """lane_tree_walk.cpp: (d, v, mv [16 U])."""
    d, v = list(d), list(v)
    mv = [0] * (16 * U)
    for u in range(U):
        if not pb[8 * u] & FLAG:
            continue
        start = pb[8 * u] & ~FLAG
        dt = [d[s * U + u] for s in range(8)]
        vt = [v[s * U + u] for s in range(8)]
        node, path = 0, []
        while True:
            fin = vt[node]
            nxt = None
            if C1[node] is not None and dt[C1[node]] == fin:
                nxt = C1[node]
            elif C2[node] is not None and dt[C2[node]] == fin:
                nxt = C2[node]
            if nxt is None or len(path) == 3:
                break
            path.append(nxt)
            node = nxt
        k = len(path)
        for j, s in enumerate(path):
            d[(j + 1) * U + u] = dt[s]
            v[j * U + u] = dt[s]
        v[k * U + u] = fin
        d[(k + 1) * U + u] = (int(fin) + 1) % 200000
        n = 0
        for j, s in enumerate(path):
            if s != j + 1:
                mv[16 * u + 1 + 2 * n], mv[16 * u + 2 + 2 * n] = start + s, start + j + 1
                n += 1
        mv[16 * u] = n
    return d, v, mv


def _fake(mesh, U, **kw):
    r = types.SimpleNamespace(mesh=mesh, users=U, rows=8 * U, block=8)
    r.__dict__.update(kw)
    return r


def _tile_rows(t, cols=1):
    x = ttnn.to_torch(ttnn.get_device_tensors(t)[0]).float()
    return x.reshape(-1, x.shape[-1])[:, :cols].tolist()


@pytest.mark.parametrize("U", [4, 8, 12, 16])
def test_lane_tree_sampler(mesh, U):
    """1 + 3: TREE_DRAFT and LANE_TREE vs the host mirror (flat-ish drafter rows: gates open on most users)."""
    rows, row0, B = 8 * U, 0, 8
    g = torch.Generator().manual_seed(3100 + U)
    # every row's top 48 candidates spaced ~0.12 apart above a low tail (few BFP8 ties at the top-32 boundary), the
    # drafter's near the target's (most drafts plausible, flat enough to open the gate)
    base = torch.randn(rows, 4 * PER_DEV, generator=g) * 0.3
    ramp = torch.linspace(9.0, 3.4, 48)
    tops = [torch.randperm(4 * PER_DEV, generator=g)[:48] for _ in range(U)]  # (one support per user: drafts accept)
    for r_ in range(rows):
        base[r_, tops[r_ % U][torch.randperm(48, generator=g)]] += ramp
    tx = base + 0.25 * torch.randn(rows, 4 * PER_DEV, generator=g)
    qx = base + 0.25 * torch.randn(rows, 4 * PER_DEV, generator=g)
    tl, tb = _logits(mesh, tx)
    ql, qb = _logits(mesh, qx)
    ls = _LaneSample(PER_DEV, VOCAB)
    samp = [(500 + 31 * u, [1.0, 0.8, 1.0][u % 3], [32, 16, 32][u % 3], [1.0, 1.0, 0.9][u % 3]) for u in range(U)]
    if U >= 8:
        samp[5] = (7, 0.0, 1, 1.0)  # (a greedy user: no tree)
    words = _LaneSample.param_words(samp)
    prm = _rep(mesh, torch.tensor(words, dtype=torch.int32).reshape(1, 4 * U), ttnn.uint32)
    starts = [1000 + 37 * u for u in range(U)]
    pos_h = [starts[r % U] + r // U for r in range(rows)]
    pos = _rep(mesh, torch.tensor(pos_h, dtype=torch.int32).reshape(1, rows), ttnn.uint32)
    qg = ls.gather(ls.device(ql))
    # 1. the drafter's tree draws
    dt3 = ls.sample(qg, mesh, pos, prm, U, rows=rows, row0=row0, salt=_LaneSample.DRAFT_SALT, tree="draft")
    assert list(dt3.shape)[-1] == 32
    got = _tile_rows(dt3, 3)
    exp3, nbad, nchk = [], 0, 0
    ties = set()
    for r in range(rows):
        k, i, tie = _top33(qb[r - row0])
        if tie:
            ties.add(r)
        w = words[4 * (r % U) : 4 * (r % U) + 4]
        ti, tw = _weights(k, i, lev_qinv(w[1]), w[2], w[3])
        e = _draft_row(ti, tw, w[0] ^ _LaneSample.DRAFT_SALT, pos_h[r], r // U)
        exp3.append(e)
        if tie:
            continue
        nchk += 1
        if [int(x) for x in got[r]] != list(e):
            nbad += 1
            if nbad < 5:
                print("draft mismatch", r, got[r], e)
    gates = sum(1 for u in range(U) if got[U + u][2] == 1.0)
    print(f"U {U}: tree draft rows checked {nchk}, mismatches {nbad}, gates open {gates}/{U}")
    assert nbad == 0
    # 2 (inline). the tree users: every user with an open gate (no lookup, kcap open)
    d3 = [[int(x) for x in row] for row in got]
    look = [-1.0] * rows
    pb_h = [starts[u] + i for u in range(U) for i in range(8)]
    d, vp, pb, tus = _glue(d3, look, [1.0e5] * U, pos_h, pb_h, U)
    assert tus, "no tree user"
    # 3. the tree verify
    enc = _rep(mesh, torch.tensor(d, dtype=torch.int32).reshape(1, rows), ttnn.uint32)
    vpos = _rep(mesh, torch.tensor(vp, dtype=torch.int32).reshape(1, rows), ttnn.uint32)
    pbt = _rep(mesh, torch.tensor(pb, dtype=torch.int64).to(torch.int32), ttnn.int32)
    tg = ls.gather(ls.device(tl))
    vt = ls.sample(tg, mesh, vpos, prm, U, lev=(qg, row0, enc), tree=pbt)
    v = _ids(vt)
    assert all(x == v[0] for x in v[1:])
    v = v[0]
    nbad = nchk = 0
    kinds = {"rrs": 0, "lev": 0, "leaf": 0, "chain": 0}
    acc = {"rrs1": 0, "rrs2": 0, "lev": 0}
    for r in range(rows):
        s, u = r // U, r % U
        pk, pi, tie = _top33(tb[r])
        w = words[4 * u : 4 * u + 4]
        seed = w[0]
        if u in tus:
            ti, tw = _weights(pk, pi, w[1], w[2], w[3])
            if len(ti) <= 1:
                e = ti[0]
            elif C1[s] is None:
                e = _pick(ti, tw, _u(seed, vp[r]))
                kinds["leaf"] += 1
            else:
                dr = (DEPTH[s] + 1) * U + u
                qk, qi, tie2 = _top33(qb[dr - row0])
                tie = tie or tie2
                qi_, qw = _weights(qk, qi, lev_qinv(w[1]), w[2], w[3])
                c1 = d[C1[s] * U + u]
                if C2[s] is None:
                    e = _lev_w(ti, tw, qi_, qw, c1, seed, vp[r])
                    kinds["lev"] += 1
                    acc["lev"] += e == c1
                else:
                    c2 = d[C2[s] * U + u]
                    e = _rrs2x(ti, tw, qi_, qw, c1, c2, seed, vp[r])
                    kinds["rrs"] += 1
                    acc["rrs1"] += e == c1
                    acc["rrs2"] += e == c2
        else:
            drow = r + U
            qk = qi = None
            lookup = s >= B - 1
            if not lookup:
                qk, qi, tie2 = _top33(qb[drow - row0])
                tie = tie or tie2
            e = _lev(pk, pi, qk, qi, w, pos_h[r], d[drow] if s < B - 1 else -1, lookup)
            kinds["chain"] += 1
        if tie:
            continue
        nchk += 1
        if e != v[r]:
            nbad += 1
            if nbad < 5:
                print("verify mismatch", r, s, u, u in tus, v[r], e)
    print(
        f"U {U}: tree verify rows checked {nchk}, mismatches {nbad}; tree users {len(tus)}, rows {kinds}, "
        f"accepts {acc}"
    )
    assert nbad == 0


@pytest.mark.parametrize("U", [4, 8, 16, 32])
def test_lane_tree_glue_walk(mesh, U):
    """2 + 4: the glue and the walk kernels vs their mirrors (synthetic inputs covering every path)."""
    rows = 8 * U
    rnd = random.Random(U)
    d3 = []
    for r in range(rows):
        s = r // U
        c0 = rnd.randrange(1, 199000)
        c1 = rnd.randrange(1, 199000) if (s in (1, 2, 3) and rnd.random() > 0.02) else -1
        c2 = (1 if rnd.random() > 0.08 else 0) if s == 1 else (rnd.randrange(1, 199000) if s == 2 else 0)
        d3.append([c0, c1, c2])
    look = [-1.0] * rows
    for r in rnd.sample(range(U, rows), max(1, U // 8)):
        look[r] = float(rnd.randrange(0, 1000))
    starts = [500 + 41 * u + (u % 3) * 13 for u in range(U)]
    kcap = [float(starts[u] + (7 if u % 7 else 3)) for u in range(U)]
    kcap[0] = 1.0e7
    pos_h = [starts[r % U] + r // U for r in range(rows)]
    pb_h = [starts[u] + i for u in range(U) for i in range(8)]
    ds = torch.zeros(1, 1, rows, 32)
    for r in range(rows):
        ds[0, 0, r, :3] = torch.tensor(d3[r], dtype=torch.float32)
    t_ds = _rep(mesh, ds, ttnn.float32, ttnn.TILE_LAYOUT)
    t_lk = _rep(mesh, torch.tensor(look).reshape(1, 1, rows, 1), ttnn.float32, ttnn.TILE_LAYOUT)
    t_kc = _rep(mesh, torch.tensor(kcap).reshape(1, 1, 1, U), ttnn.float32, ttnn.TILE_LAYOUT)
    t_pr = _rep(mesh, torch.tensor(pos_h, dtype=torch.int32).reshape(1, rows), ttnn.uint32)
    t_pu = _rep(mesh, torch.tensor(pb_h, dtype=torch.int32), ttnn.int32)
    t_vp = _rep(mesh, torch.zeros(1, rows, dtype=torch.int32), ttnn.uint32)
    t_pb = _rep(mesh, torch.zeros(rows, dtype=torch.int32), ttnn.int32)
    t_mv = _rep(mesh, torch.full((1, 16 * U), 77, dtype=torch.int32), ttnn.int32)
    r = _fake(
        mesh, U, look=t_lk, kcap=t_kc, pos_rows=t_pr, pos=[None] * 8 + [t_pu], vpos_rows=t_vp, pos_ba=t_pb, tree_mv=t_mv
    )
    out = bmod._lane_tree_glue(r, t_ds)
    d, vp, pb, tus = _glue(d3, look, kcap, pos_h, pb_h, U)
    got_d = [int(x[0]) for x in _tile_rows(out)]
    got_vp = ttnn.to_torch(ttnn.get_device_tensors(t_vp)[0]).reshape(-1).long().tolist()
    got_pb = [x & 0xFFFFFFFF for x in ttnn.to_torch(ttnn.get_device_tensors(t_pb)[0]).reshape(-1).long().tolist()]
    print(f"U {U}: glue tree users {tus}")
    assert got_d == [int(x) for x in d], [(i, a, b) for i, (a, b) in enumerate(zip(got_d, d)) if a != b][:8]
    assert got_vp == vp
    assert got_pb == [x & 0xFFFFFFFF for x in pb]
    assert 0 < len(tus) < U
    # the walk: verify draws steering each tree user down a chosen path (every path shape across users)
    paths = [[], [1], [6], [1, 2], [1, 5], [6, 7], [1, 2, 3], [1, 2, 4]]
    v = [float(rnd.randrange(1, 199000)) for _ in range(rows)]
    want = {}
    for j, u in enumerate(tus):
        p = paths[j % len(paths)]
        want[u] = p
        node = 0
        for s in p:
            v[node * U + u] = float(d[s * U + u])
            node = s
        # the final draw: no child's token
        kids = [d[c * U + u] for c in (C1[node], C2[node]) if c is not None]
        x = rnd.randrange(1, 199000)
        while x in kids:
            x += 1
        v[node * U + u] = float(x)
    t_d = _rep(mesh, torch.tensor(d, dtype=torch.float32).reshape(1, 1, rows, 1), ttnn.float32, ttnn.TILE_LAYOUT)
    t_v = _rep(mesh, torch.tensor(v, dtype=torch.float32).reshape(1, 1, rows, 1), ttnn.float32, ttnn.TILE_LAYOUT)
    bmod._lane_tree_walk(r, t_d, t_v)
    ed, ev, emv = _walk(d, v, pb, U)
    gd = [x[0] for x in _tile_rows(t_d)]
    gv = [x[0] for x in _tile_rows(t_v)]
    gmv = ttnn.to_torch(ttnn.get_device_tensors(t_mv)[0]).reshape(-1).long().tolist()
    assert gd == [float(x) for x in ed]
    assert gv == [float(x) for x in ev]
    assert gmv == emv, (gmv, emv)
    # the chain format: leading matches == the path length
    for u, p in want.items():
        k = 0
        while k < 7 and ed[(k + 1) * U + u] == ev[k * U + u]:
            k += 1
        assert k == len(p), (u, p, k)
    print(f"U {U}: walk paths {[want[u] for u in tus]}, moves {[emv[16 * u] for u in tus]}")


def test_lane_kv_move(mesh):
    """5: lane_kv_move.cpp vs the rows moved on the host (3 target layers, one sliding; 2 drafter layers)."""
    U, nkv, bs, nb = 8, 2, 64, 40
    g = torch.Generator().manual_seed(5)
    rep = ttnn.ReplicateTensorToMesh(mesh)
    mk = lambda dt: ttnn.from_torch(torch.randn(nb, nkv, bs, 64, generator=g), dtype=dt, layout=ttnn.TILE_LAYOUT,
                                    device=mesh, mesh_mapper=rep)  # fmt: skip
    tc = [(mk(ttnn.bfloat8_b), mk(ttnn.bfloat8_b)) for _ in range(3)]
    dc = [(mk(ttnn.bfloat16), mk(ttnn.bfloat16)) for _ in range(2)]
    pt = torch.stack([torch.randperm(nb - 1, generator=g)[:16] + 1 for _ in range(U)]).int()
    ps = torch.stack([torch.randperm(nb - 1, generator=g)[:16] + 1 for _ in range(U)]).int()
    pd = torch.stack([torch.randperm(nb - 1, generator=g)[:16] + 1 for _ in range(U)]).int()
    # distinct blocks per user (no two users' moves touch one tile): blocks u * 4 + .. of a permutation
    perm = (torch.randperm(nb - 1, generator=g) + 1).int()
    for tab in (pt, ps, pd):
        perm = perm[torch.randperm(nb - 1, generator=g)]
        tab[:, :4] = perm[: 4 * U].reshape(U, 4)
    starts = [57, 120, 30, 3, 95, 60, 2, 150]  # (positions start + 0 .. 7: across 32-row tiles and 64-row blocks)
    paths = [[1, 2, 4], [6, 7], [1, 5], [6], [], [1, 2, 3], [6, 7], [1, 5]]
    mv = [0] * (16 * U)
    for u, p in enumerate(paths):
        n = 0
        for j, s in enumerate(p):
            if s != j + 1:
                mv[16 * u + 1 + 2 * n], mv[16 * u + 2 + 2 * n] = starts[u] + s, starts[u] + j + 1
                n += 1
        mv[16 * u] = n
    layers = [types.SimpleNamespace(self_attn=types.SimpleNamespace(config=types.SimpleNamespace(sliding_window=w)))
              for w in (None, 128, None)]  # fmt: skip
    putpt = lambda t: ttnn.from_torch(t, dtype=ttnn.int32, layout=ttnn.ROW_MAJOR_LAYOUT, device=mesh, mesh_mapper=rep)
    verify = types.SimpleNamespace(kv_cache=tc, local_kv_heads=nkv, page_table=putpt(pt), swa_page_table=putpt(ps))
    draft = types.SimpleNamespace(caches=dc, nkv=nkv, page_table=putpt(pd))
    r = _fake(
        mesh,
        U,
        verify=verify,
        draft=draft,
        model=types.SimpleNamespace(layers=layers),
        tree_mv=_rep(mesh, torch.tensor(mv, dtype=torch.int32).reshape(1, -1), ttnn.int32),
    )
    back = lambda t: ttnn.to_torch(ttnn.get_device_tensors(t)[0]).float()
    before = [[back(t) for t in kv] for kv in tc + dc]
    bmod._lane_kv_move(r)
    after = [[back(t) for t in kv] for kv in tc + dc]
    nmov = 0
    for li in range(5):
        tab = (ps if li == 1 else pt) if li < 3 else pd
        for k in range(2):
            exp = before[li][k].clone()
            for u in range(U):
                for m in range(mv[16 * u]):
                    src, dst = mv[16 * u + 1 + 2 * m], mv[16 * u + 2 + 2 * m]
                    bsrc, bdst = int(tab[u, src // bs]), int(tab[u, dst // bs])
                    exp[bdst, :, dst % bs] = exp[bsrc, :, src % bs]
                    nmov += 1
            assert torch.equal(after[li][k], exp), (li, k, (after[li][k] != exp).nonzero()[:5])
    print(f"kv move: {nmov} row moves over 5 layers x K / V exact")


# -- 6. exactness of the tree round (host mirror) -------------------------------------------------------------------
V6 = 7


def _keys(logits):
    return [_bf16_key(x) for x in logits]


def _target(prefix):
    """the target's next-token logits after prefix (a tuple of ids): depends on the whole prefix."""
    h = hash(prefix) & 0xFFFF
    rng = random.Random(h * 7 + len(prefix))
    return [rng.gauss(0.0, 1.3) for _ in range(V6)]


def _drafter(prefix, d):
    """the drafter's logits for step d of a block anchored after prefix (no dependence on the block's drafts)."""
    rng = random.Random((hash(prefix) & 0xFFFF) * 13 + d)
    t = _target(prefix)
    return [0.6 * t[i] + rng.gauss(0.0, 0.9) for i in range(V6)]


def _pw(logits):
    return _weights(_keys(logits), list(range(V6)), 65536, 32, 65536)


def _round(prefix, seed, start, tree_on):
    """one round from prefix (its last token the anchor at position start): the emitted tokens."""
    q = [None] + [_pw(_drafter(prefix, s)) for s in range(1, 8)]
    sd = seed ^ _LaneSample.DRAFT_SALT
    dr = [None] * 8
    for s in range(1, 8):
        dr[s] = _draft_row(q[s][0], q[s][1], sd, start + s, s)
    if tree_on and all(dr[s][1] >= 0 for s in (1, 2, 3)):
        tok = [None, dr[1][0], dr[2][0], dr[3][0], dr[3][1], dr[2][1], dr[1][1], dr[2][2]]
        par = [None, 0, 1, 2, 2, 1, 0, 6]
        pre = [prefix] + [None] * 7
        for s in range(1, 8):
            pre[s] = pre[par[s]] + (tok[s],)
        v = [None] * 8
        for s in range(8):
            ti, tw = _pw(_target(pre[s]))
            pos = start + DEPTH[s]
            if C1[s] is None:
                v[s] = _pick(ti, tw, _u(seed, pos))
            elif C2[s] is None:
                v[s] = _lev_w(ti, tw, q[DEPTH[s] + 1][0], q[DEPTH[s] + 1][1], tok[C1[s]], seed, pos)
            else:
                v[s] = _rrs2x(ti, tw, q[DEPTH[s] + 1][0], q[DEPTH[s] + 1][1], tok[C1[s]], tok[C2[s]], seed, pos)
        out, node = [], 0
        while True:
            y = v[node]
            out.append(y)
            nxt = next((c for c in (C1[node], C2[node]) if c is not None and tok[c] == y), None)
            if nxt is None:
                return out
            node = nxt
    out = []
    for s in range(8):  # (the chain)
        ti, tw = _pw(_target(prefix + tuple(out)))
        y = (
            _pick(ti, tw, _u(seed, start + s))
            if s == 7
            else _lev_w(ti, tw, q[s + 1][0], q[s + 1][1], dr[s + 1][0], seed, start + s)
        )
        out.append(y)
        if s == 7 or y != dr[s + 1][0]:
            return out


def test_lane_tree_exact_host():
    """The emitted sequence's first 3 tokens over many independent generations == the target's joint (chi2)."""

    N = int(os.environ.get("LT_EXACT_N", "30000"))
    res = {}
    for mode in ("tree", "chain"):
        cnt, ntok, nround = {}, 0, 0
        for n in range(N):
            seed = (n * 2654435761 + 12345) & 0x7FFFFFFF
            prefix, start, toks = (3,), 100, []
            while len(toks) < 3:
                o = _round(prefix + tuple(toks), seed, start + len(toks), mode == "tree")
                nround += 1
                ntok += len(o)
                toks += o
            key = tuple(toks[:3])
            cnt[key] = cnt.get(key, 0) + 1
        # the target's joint over 3 tokens
        chi, df = 0.0, 0
        for a in range(V6):
            ta, wa = _pw(_target((3,)))
            pa = dict(zip(ta, wa)).get(a, 0) / sum(wa)
            for b in range(V6):
                tb_, wb = _pw(_target((3, a)))
                pb_ = dict(zip(tb_, wb)).get(b, 0) / sum(wb)
                for c in range(V6):
                    tc_, wc = _pw(_target((3, a, b)))
                    pc = dict(zip(tc_, wc)).get(c, 0) / sum(wc)
                    e = N * pa * pb_ * pc
                    o = cnt.get((a, b, c), 0)
                    if e >= 5:
                        chi += (o - e) ** 2 / e
                        df += 1
                    elif e == 0:
                        assert o == 0, (a, b, c)
        res[mode] = (chi / max(1, df - 1), ntok / nround)
        print(
            f"exact {mode}: {N} generations, chi2/df {chi / max(1, df - 1):.3f} over {df} cells, "
            f"tokens / round {ntok / nround:.3f}"
        )
    assert res["tree"][0] < 1.3 and res["chain"][0] < 1.3
