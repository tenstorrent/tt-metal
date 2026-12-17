# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

"""DFLASH_SAMPLE_LEV lanes (dflash/batched.py _LaneSample, kernels/lane_sample.cpp LEV / SEED_SALT) on a 1 x 4 mesh:
1. drafter draws (row0 offset, salt) == a host reference of the integer sampler;
2. Leviathan verify outputs == a host reference (accept min(1, p / q), else the residual) for drafter drafts, the
   one-hot rule for lookup drafts and the last rows;
3. exactness: one fixed (p, q) row pair over many positions: the committed token (out if != draft, else the draft) is
   distributed as p (chi2 by value); the acceptance rate is reported against the one-hot rule's p(argmax q).

    pytest models/demos/gpt_oss/tests/test_lane_lev.py -s
"""


import pytest
import torch

import ttnn
from models.demos.gpt_oss.tests.test_lane_sample import mesh  # noqa: F401 (the fixture)
from models.demos.gpt_oss.tests.test_lane_sample import (
    EXP,
    PER_DEV,
    VOCAB,
    _bf16_key,
    _draw,
    _ids,
    _key_q8,
    _logits,
    _mix32,
    _rep,
)
from models.demos.gpt_oss.tt.dflash.argmax import lev_qinv
from models.demos.gpt_oss.tt.dflash.batched import _LaneSample

ACC_SALT = 0x5BD1E995


def _u(seed, pos):
    return _mix32(seed ^ _mix32((pos * 0x9E3779B9 + 0x632BE5AB) & 0xFFFFFFFF))


def _weights(keys, ids, inv_t, top_k, top_p):
    K = 32 if top_k <= 0 or top_k > 32 else top_k
    order = sorted(range(len(keys)), key=lambda i: (-keys[i], ids[i]))[:K]
    tk, ti = [keys[i] for i in order], [ids[i] for i in order]
    if len(ti) <= 1:
        return ti, [1 << 24] * len(ti)
    v0 = _key_q8(tk[0])
    tw = []
    for k in tk:
        a = v0 - _key_q8(k)
        x = min((a * inv_t) >> 16, 0xFFFFFFFF)
        y = (x * 94548 + 32768) >> 16
        n2 = y >> 8
        tw.append(0 if n2 >= 25 else EXP[y & 255] >> n2)
    keep = len(tw)
    if top_p < 65536:
        need = (sum(tw) * top_p + 65535) >> 16
        c = 0
        for j, w in enumerate(tw):
            c += w
            if c >= need:
                keep = j + 1
                break
    return ti[:keep], tw[:keep]


def _pick(ti, tw, u):
    tot = sum(tw)
    t = (tot * u) >> 32
    c = 0
    for i, w in zip(ti, tw):
        c += w
        if c > t:
            return i
    return ti[-1]


def _lev(pk, pi, qk, qi, w, pos, d, lookup):
    """The kernel's LEV row: p list (keys, ids), q list (or None), params w, the row's position, its draft."""
    ti, tw = _weights(pk, pi, w[1], w[2], w[3])
    if len(ti) <= 1:
        return ti[0]
    uu = _u(w[0], pos)
    if lookup or qk is None:
        return _pick(ti, tw, uu)
    qi_, qw = _weights(qk, qi, lev_qinv(w[1]), w[2], w[3])
    qd = dict(zip(qi_, qw))
    pd = dict(zip(ti, tw))
    wq, wp = qd.get(d, 0), pd.get(d, 0)
    qtot, tot = sum(qw), sum(tw)
    if wq == 0 or qtot == 0:
        return _pick(ti, tw, uu)
    u1 = _u(w[0] ^ ACC_SALT, pos)
    if u1 * wq * tot < (wp * qtot) << 32:  # (exact: sample_row.hpp accept_below)
        return d
    r = [max(0, a * qtot - qd.get(i, 0) * tot) >> 22 for i, a in zip(ti, tw)]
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


def _top33(row):
    v, i = torch.topk(row, 33)
    return [_bf16_key(a) for a in v[:32].tolist()], i[:32].tolist(), float(v[31]) == float(v[32])


@pytest.mark.parametrize("U,B", [(4, 8), (12, 8), (16, 8), (32, 4)])
def test_lane_lev(mesh, U, B):
    rows = U * B
    row0 = (U // 32) * 32
    g = torch.Generator().manual_seed(1000 + rows)
    base = torch.randn(rows, 4 * PER_DEV, generator=g) * 2.0
    base[:, :3000] += 5.0
    tx = base + 0.6 * torch.randn(rows, 4 * PER_DEV, generator=g)  # the target
    qx = (base + 0.6 * torch.randn(rows, 4 * PER_DEV, generator=g))[row0:]  # the drafter (rows row0 ..)
    tl, tb = _logits(mesh, tx)
    ql, qb = _logits(mesh, qx)
    ls = _LaneSample(PER_DEV, VOCAB)
    pos_h = (torch.arange(rows, dtype=torch.int32) * 3 + 500).reshape(1, rows)
    pos = _rep(mesh, pos_h, ttnn.uint32)
    samp = [(77 + 13 * u, [1.0, 0.8][u % 2], [32, 16][u % 2], 1.0) for u in range(U)]
    words = _LaneSample.param_words(samp)
    prm = _rep(mesh, torch.tensor(words, dtype=torch.int32).reshape(1, 4 * U), ttnn.uint32)

    # 1. drafter draws
    qg = ls.gather(ls.device(ql))
    dtok = ls.sample(qg, mesh, pos, prm, U, rows=rows, row0=row0, salt=_LaneSample.DRAFT_SALT)
    dr = _ids(dtok)
    assert all(x == dr[0] for x in dr[1:])
    dr = dr[0]
    nbad = nchk = 0
    for r in range(row0, rows):
        k, i, tie = _top33(qb[r - row0])
        if tie:
            continue
        w = words[4 * (r % U) : 4 * (r % U) + 4]
        exp = _draw(k, i, w[0] ^ _LaneSample.DRAFT_SALT, lev_qinv(w[1]), w[2], w[3], int(pos_h[0, r]))
        nchk += 1
        nbad += exp != dr[r]
    assert all(dr[r] == 0 for r in range(row0))
    print(f"U {U} B {B}: drafter draws checked {nchk}, mismatches {nbad}")
    assert nbad == 0

    # 2. Leviathan verify: every 3rd draft row a lookup draft (a random token)
    look = torch.full((rows,), -1.0)
    look[U::3] = torch.randint(0, VOCAB, (len(range(U, rows, 3)),), generator=g).float()
    d = torch.tensor(dr, dtype=torch.float32)
    d = torch.where(look >= 0, look, d)
    enc_h = (d + (look >= 0).float() * 1048576).to(torch.int32).reshape(1, rows)
    enc = _rep(mesh, enc_h, ttnn.uint32)
    tg = ls.gather(ls.device(tl))
    vt = ls.sample(tg, mesh, pos, prm, U, lev=(qg, row0, enc))
    v = _ids(vt)
    assert all(x == v[0] for x in v[1:])
    v = v[0]
    nbad = nchk = nacc = ndr = 0
    for r in range(rows):
        i_ = r // U
        pk, pi, tie = _top33(tb[r])
        w = words[4 * (r % U) : 4 * (r % U) + 4]
        drow = r + U
        lookup = i_ >= B - 1 or bool(look[drow] >= 0) if i_ < B - 1 else True
        qk = qi = None
        if not lookup:
            qk, qi, tie2 = _top33(qb[drow - row0])
            tie = tie or tie2
        if tie:
            continue
        exp = _lev(pk, pi, qk, qi, w, int(pos_h[0, r]), int(d[drow]) if i_ < B - 1 else -1, lookup)
        nchk += 1
        nbad += exp != v[r]
        if not lookup:
            ndr += 1
            nacc += v[r] == int(d[drow])
    print(f"U {U} B {B}: LEV rows checked {nchk}, mismatches {nbad}; drafter drafts {ndr}, accepted {nacc}")
    assert nbad == 0


def test_lev_exact(mesh):
    """One (p, q) pair (target row, drafter row) replicated over 32 users x 4 rows, many positions."""
    U, B = 32, 4
    rows, row0 = U * B, 32
    g = torch.Generator().manual_seed(7)
    base = torch.randn(4 * PER_DEV, generator=g) * 1.5
    base[:2000] += 6.0
    p_row = base + 0.8 * torch.randn(4 * PER_DEV, generator=g)
    q_row = base + 0.8 * torch.randn(4 * PER_DEV, generator=g)
    tl, tb = _logits(mesh, p_row.reshape(1, -1).expand(rows, -1).contiguous())
    ql, qb = _logits(mesh, q_row.reshape(1, -1).expand(rows - row0, -1).contiguous())
    ls = _LaneSample(PER_DEV, VOCAB)
    words = _LaneSample.param_words([(4242 + u, 1.0, 32, 1.0) for u in range(U)])
    prm = _rep(mesh, torch.tensor(words, dtype=torch.int32).reshape(1, 4 * U), ttnn.uint32)
    pos = _rep(mesh, torch.zeros(1, rows, dtype=torch.int32), ttnn.uint32)
    enc = _rep(mesh, torch.zeros(1, rows, dtype=torch.int32), ttnn.uint32)
    qg = ls.gather(ls.device(ql))
    tg = ls.gather(ls.device(tl))
    cnt, acc, n = {}, 0, 0
    for rep in range(30):
        ph = (torch.arange(rows, dtype=torch.int32) + rep * rows + 11).reshape(1, rows)
        ttnn.copy_host_to_device_tensor(ttnn.from_torch(ph, dtype=ttnn.uint32,
                                                        mesh_mapper=ttnn.ReplicateTensorToMesh(mesh)), pos)  # fmt: skip
        dt = ls.sample(qg, mesh, pos, prm, U, rows=rows, row0=row0, salt=_LaneSample.DRAFT_SALT)
        dr = _ids(dt)[0]
        dt.deallocate(True)
        ttnn.copy_host_to_device_tensor(ttnn.from_torch(torch.tensor(dr, dtype=torch.int32).reshape(1, rows),
                                                        dtype=ttnn.uint32,
                                                        mesh_mapper=ttnn.ReplicateTensorToMesh(mesh)), enc)  # fmt: skip
        vt = ls.sample(tg, mesh, pos, prm, U, lev=(qg, row0, enc))
        v = _ids(vt)[0]
        vt.deallocate(True)
        for r in range(rows - U):  # (rows whose next row holds a drafter draft)
            y = v[r]
            acc += y == dr[r + U]
            cnt[y] = cnt.get(y, 0) + 1
            n += 1
    v, i = torch.topk(tb[0], 32)
    p = torch.softmax(v.double(), 0).numpy()
    qv, qi = torch.topk(qb[0], 32)
    q = dict(zip(qi.tolist(), torch.softmax(qv.double(), 0).numpy()))
    onehot = float(p[(i == qi[0]).nonzero()[0][0]]) if (i == qi[0]).any() else 0.0
    sum_min = sum(min(float(pp), q.get(int(t), 0.0)) for pp, t in zip(p, i.tolist()))
    pv, ev = {}, {}
    for a, x in zip(v.tolist(), p):
        pv[float(a)] = pv.get(float(a), 0.0) + x
    for y, c in cnt.items():
        a = float(tb[0, y])
        ev[a] = ev.get(a, 0.0) + c / n
    outside = sum(c for a, c in ev.items() if a not in pv)
    keys = [a for a in pv if pv[a] > 5.0 / n]
    chi2 = sum((ev.get(a, 0.0) - pv[a]) ** 2 / pv[a] * n for a in keys) / max(1, len(keys) - 1)
    print(
        f"LEV exact: {n} draws, accept {acc / n:.3f} (sum min(p, q) {sum_min:.3f}, one-hot p(argmax q) "
        f"{onehot:.3f}), outside {outside:.4f}, chi2/df {chi2:.2f} over {len(keys)} values"
    )
    assert outside == 0.0 and chi2 < 2.0


@pytest.mark.parametrize("U,B", [(4, 8), (12, 8), (16, 8), (32, 8)])
def test_lane_lev_encin(mesh, U, B):
    """lane_sample.cpp ENC_IN (lev = (dg, row0, d_tok, look)) == the enc-tensor form, bit for bit, over 4 positions."""
    rows = U * B
    row0 = (U // 32) * 32
    g = torch.Generator().manual_seed(2000 + rows)
    base = torch.randn(rows, 4 * PER_DEV, generator=g) * 2.0
    base[:, :3000] += 5.0
    tl, _ = _logits(mesh, base + 0.6 * torch.randn(rows, 4 * PER_DEV, generator=g))
    ql, _ = _logits(mesh, (base + 0.6 * torch.randn(rows, 4 * PER_DEV, generator=g))[row0:])
    ls = _LaneSample(PER_DEV, VOCAB)
    samp = [(91 + 7 * u, [1.0, 0.7][u % 2], [32, 20][u % 2], [1.0, 0.9][u % 3 == 0]) for u in range(U)]
    prm = _rep(mesh, torch.tensor(_LaneSample.param_words(samp), dtype=torch.int32).reshape(1, 4 * U), ttnn.uint32)
    qg = ls.gather(ls.device(ql))
    tg = ls.gather(ls.device(tl))
    nrow = 0
    for rep in range(4):
        pos_h = (torch.arange(rows, dtype=torch.int32) * 5 + 300 + rep * 977).reshape(1, rows)
        pos = _rep(mesh, pos_h, ttnn.uint32)
        dtok = ls.sample(qg, mesh, pos, prm, U, rows=rows, row0=row0, salt=_LaneSample.DRAFT_SALT)
        dr = torch.tensor(_ids(dtok)[0], dtype=torch.float32)
        look = torch.full((rows,), -1.0)
        look[U + rep :: 3] = torch.randint(0, VOCAB, (len(range(U + rep, rows, 3)),), generator=g).float()
        if rep == 1:
            look[U + 1] = -0.0  # (ttnn.ge(-0.0, 0.0): a lookup draft)
            look[U + 2] = 0.0
        d = torch.where(look >= 0, look, dr)
        enc = _rep(mesh, (d + (look >= 0).float() * 1048576).to(torch.int32).reshape(1, rows), ttnn.uint32)
        dt = _rep(mesh, d.reshape(1, 1, rows, 1), ttnn.float32, ttnn.TILE_LAYOUT)
        lk = _rep(mesh, look.reshape(1, 1, rows, 1), ttnn.float32, ttnn.TILE_LAYOUT)
        a = _ids(ls.sample(tg, mesh, pos, prm, U, lev=(qg, row0, enc)))
        b = _ids(ls.sample(tg, mesh, pos, prm, U, lev=(qg, row0, dt, lk)))
        assert all(x == a[0] for x in a) and all(x == b[0] for x in b)
        nbad = sum(x != y for x, y in zip(a[0], b[0]))
        nrow += rows
        assert nbad == 0, (rep, [(r, x, y) for r, (x, y) in enumerate(zip(a[0], b[0])) if x != y][:8])
    print(f"U {U} B {B}: ENC_IN == enc over {nrow} rows")
