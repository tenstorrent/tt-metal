# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

"""DFLASH_TREE merges (kernels/argmax_merge.cpp TREE_DRAFT / TREE_VERIFY) on a 1 x 4 mesh with synthetic LM-head lists:
the 8-row drafter merge feeding the 4-row LEV verify merge (as the batch-1 4-row round, DFLASH_B1_V4).
1. gate on (flat q1, (p + 3) % 32 >= 2): the drafts, the stash (record 2 = q1 without a), the TREE_BIT in vpos[3]
   == a host mirror; the verify's virtual-chain result, next positions, context rows and K / V move record == a host
   mirror of the 2-candidate rejection, over many positions (all three outcomes seen);
2. gate off (peaked q1, or (p + 3) % 32 < 2): no tree, the plain 4-row LEV chain;
3. exactness: fixed p / q rows, many positions: the first committed token is distributed as p (chi2 by value).

    pytest models/demos/gpt_oss/tests/test_b1_tree.py -s
"""

import pytest
import torch

import ttnn
from models.demos.gpt_oss.tests.test_b1_lev import _dev, _per_dev, _topn
from models.demos.gpt_oss.tests.test_lane_lev import ACC_SALT, _pick, _u, _weights
from models.demos.gpt_oss.tests.test_lane_sample import _bf16_key, mesh  # noqa: F401 (the fixture)
from models.demos.gpt_oss.tt.dflash.argmax import LEV_DRAFT_SALT, ArgmaxGather, lev_qinv

VD = 50272
DR, VR, NLD, NLV, LEVN = 8, 4, 36, 12, 8
MASK = 200000
INV = 0xFFFFFFFF
TREE_B_SALT = 0x68E31DA4
TREE_ACC2_SALT = 0x27D4EB2F
TREE_BIT = 0x40000000


def _lists(x, n, rows):
    host, cand = [], [dict() for _ in range(rows)]
    for g in range(4):
        sl = x[:, g * VD : (g + 1) * VD]
        v, i = torch.topk(sl, n, dim=1)
        lst = torch.zeros(n, rows, 2, dtype=torch.int64)
        for r in range(rows):
            cand[r][g] = []
            for c in range(n):
                k = _bf16_key(float(v[r, c]))
                lst[c, r, 0] = k
                lst[c, r, 1] = int(i[r, c])
                cand[r][g].append((k, g * VD + int(i[r, c])))
        host.append(lst.reshape(1, -1).int())
    return host, cand


class _Setup:
    def __init__(self, mesh, xd, xv, samp):
        self.mesh = mesh
        self.dg = ArgmaxGather(mesh, DR, NLD, VD, kind=0, lev=True, lev_n=LEVN)
        self.vg = ArgmaxGather(mesh, VR, NLV, VD, kind=1, sample=True, lev=True, tree=True)
        hd, self.cd = _lists(xd, NLD, DR)
        hv, self.cv = _lists(xv, NLV, VR)
        self.ld, self.lv = _per_dev(mesh, hd), _per_dev(mesh, hv)
        self.words = ArgmaxGather.param_words([samp])
        ttnn.copy_host_to_device_tensor(ttnn.from_torch(torch.tensor(self.words, dtype=torch.int32).reshape(1, 1, 1, 8),
                                        dtype=ttnn.uint32, layout=ttnn.ROW_MAJOR_LAYOUT,
                                        mesh_mapper=ttnn.ReplicateTensorToMesh(mesh)), self.vg.params)  # fmt: skip
        self.t_toks = _dev(mesh, torch.full((1, 32), MASK, dtype=torch.int32), ttnn.uint32)
        self.t_pos = _dev(mesh, torch.full((32,), -1, dtype=torch.int32), ttnn.int32)
        self.t_rot = _dev(mesh, torch.zeros(1, 32, dtype=torch.int32), ttnn.uint32)
        self.t_bound = _dev(mesh, torch.full((32,), -1, dtype=torch.int32), ttnn.int32)
        self.t_cpos = _dev(mesh, torch.full((32,), -1, dtype=torch.int32), ttnn.int32)
        self.t_crot = _dev(mesh, torch.zeros(1, 32, dtype=torch.int32), ttnn.uint32)
        self.vpos = _dev(mesh, torch.zeros(DR, dtype=torch.int32), ttnn.int32)
        self.tokens = _dev(mesh, torch.zeros(1, DR, dtype=torch.int32), ttnn.uint32, ttnn.L1_MEMORY_CONFIG)
        self.result = _dev(mesh, torch.zeros(1, 2 * VR, dtype=torch.int32), ttnn.uint32, ttnn.L1_MEMORY_CONFIG)
        self.acc = (MASK, [self.vpos, self.t_toks, self.t_pos, self.t_rot, self.t_bound, self.t_cpos, self.t_crot], DR)

    def set_start(self, start, last=7):
        w = lambda t, v, dt: ttnn.copy_host_to_device_tensor(
            ttnn.from_torch(
                v, dtype=dt, layout=ttnn.ROW_MAJOR_LAYOUT, mesh_mapper=ttnn.ReplicateTensorToMesh(self.mesh)
            ),
            t,
        )
        w(self.vpos, torch.arange(start, start + DR, dtype=torch.int32), ttnn.int32)
        w(self.t_pos, torch.tensor([start + i for i in range(DR)] + [-1] * (32 - DR), dtype=torch.int32), ttnn.int32)
        w(self.t_toks, torch.tensor([[last] + [MASK] * 31], dtype=torch.int32), ttnn.uint32)

    def draft(self, tree=True):
        self.dg(
            self.ld, self.t_toks, self.tokens, lev=(self.vg.params, self.t_pos), tree_vpos=self.vpos if tree else None
        )

    def verify(self):
        self.vg(self.lv, self.tokens, self.result, accept=self.acc)

    def read(self, t):
        v = [ttnn.to_torch(d).reshape(-1).long().tolist() for d in ttnn.get_device_tensors(t)]
        assert all(x == v[0] for x in v[1:]), "devices disagree"
        return [x & 0xFFFFFFFF for x in v[0]]


def _q(cd, r, w):
    c = sum((_topn(cd[r][g], LEVN) for g in range(4)), [])
    return _weights([k for k, _ in c], [i for _, i in c], lev_qinv(w[1]), w[2], w[3])


def _p(cv, r, w):
    c = sum((cv[r][g] for g in range(4)), [])
    return _weights([k for k, _ in c], [i for _, i in c], w[1], w[2], w[3])


def _ref_draft(cd, w, start):
    """(drafts rows 1 .. 7, tree?, record 2 (ids, weights)) of the tree drafter merge."""
    seed = w[0] ^ LEV_DRAFT_SALT
    d = [None]
    for r in range(1, DR):
        qi, qw = _q(cd, r, w)
        d.append(qi[0] if len(qi) == 1 else _pick(qi, qw, _u(seed, start + r)))
    qi, qw = _q(cd, 1, w)
    tree = len(qi) >= 2 and 10 * qw[0] < 9 * sum(qw) and (start + 3) % 32 >= 2
    rec2 = None
    if tree:
        w3 = [0 if i == d[1] else x for i, x in zip(qi, qw)]
        b = _pick(qi, w3, _u(seed ^ TREE_B_SALT, start + 1))
        d[3] = b
        rec2 = (qi, w3)
    return d, tree, rec2


def _lev_row(ti, tw, qd, qtot, d, seed, pos):
    """lev_row (keep >= 2): (token, accepted)"""
    tot = sum(tw)
    pd = dict(zip(ti, tw))
    wq, wp = qd.get(d, 0), pd.get(d, 0)
    uu = _u(seed, pos)
    if wq == 0 or qtot == 0:
        return _pick(ti, tw, uu), False
    u1 = _u(seed ^ ACC_SALT, pos)
    if u1 * wq * tot < (wp * qtot) << 32:  # (exact: sample_row.hpp accept_below)
        return d, True
    r = [max(0, a * qtot - qd.get(i, 0) * tot) >> 22 for i, a in zip(ti, tw)]
    return _draw_r(ti, r, uu), False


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


def _rrs2(ti, tw, q1, a, q3, b, seed, pos):
    """tree_rrs2: (token, oc)"""
    tot = sum(tw)
    qd, qtot = dict(zip(*q1)), sum(q1[1])
    q3d, q3tot = dict(zip(*q3)), sum(q3[1])
    pd = dict(zip(ti, tw))
    wq, wp = qd.get(a, 0), pd.get(a, 0)
    u1 = _u(seed ^ ACC_SALT, pos)
    if u1 * wq * tot < (wp * qtot) << 32:  # (exact: sample_row.hpp accept_below)
        return a, 1
    r = [max(0, x * qtot - qd.get(i, 0) * tot) >> 22 for i, x in zip(ti, tw)]
    rt = sum(r)
    if rt == 0:
        return ti[-1], 3
    rb = dict(zip(ti, r)).get(b, 0)
    w2b = q3d.get(b, 0)
    u2 = _u(seed ^ TREE_ACC2_SALT, pos)
    if w2b > 0 and u2 * w2b * rt < (rb * q3tot) << 32:  # (exact)
        return b, 2
    r2 = [max(0, x * q3tot - q3d.get(i, 0) * rt) >> 29 for i, x in zip(ti, r)]
    return _draw_r(ti, r2, _u(seed, pos)), 3


def _ref_verify(cv, cd, w, start, blk, rec2):
    """the 4-row tree verify merge: (result [o0..o3, best0..best3], oc, accepted k, next anchor)"""
    seed = w[0]
    P = [_p(cv, r, w) for r in range(VR)]
    q1, q2 = _q(cd, 1, w), _q(cd, 2, w)
    a, a2, b = blk[1], blk[2], blk[3]
    tok, oc = _rrs2(P[0][0], P[0][1], q1, a, rec2, b, seed, start)
    if oc == 1:
        t1, ok = _lev_row(P[1][0], P[1][1], dict(zip(*q2)), sum(q2[1]), a2, seed, start + 1)
        if ok:
            t2 = _pick(P[2][0], P[2][1], _u(seed, start + 2))
            return [blk[0], a, a2, INV, a, a2, t2, INV], oc, 2, t2
        return [blk[0], a, a2, INV, a, t1, INV, INV], oc, 1, t1
    if oc == 2:
        t3 = _pick(P[3][0], P[3][1], _u(seed, start + 1))
        return [blk[0], b, INV, INV, b, t3, INV, t3], oc, 1, t3
    return [blk[0], INV, INV, INV, tok, INV, INV, INV], oc, 0, tok


def _logits(g, base, noise):
    return (base + noise * torch.randn(base.shape, generator=g)).bfloat16().float()


def _worlds(g, flat_q1):
    base = torch.randn(DR, 4 * VD, generator=g) * 1.5
    base[:, :1500] += 5.0
    base[:, VD : VD + 1500] += 5.0
    xd, xv = _logits(g, base, 0.7), _logits(g, base[:VR], 0.7)
    if flat_q1:  # drafter row 1: its top candidates within ~0.3 of each other (q1 max well below 0.9)
        top = torch.topk(xd[1], 40).indices
        xd[1, top] = (10.0 + 0.3 * torch.rand(40, generator=g)).bfloat16().float()
        # target row 0: its mass on the drafter row's 10 best (kept by its per-device top 8), well above the shared
        # base's natural tops near 10 .. 11: p > q there and p ~ 0 on q's other kept candidates, so all three tree
        # outcomes occur
        xv[0, torch.topk(xd[1], 10).indices] = (14.0 + 0.6 * torch.rand(10, generator=g)).bfloat16().float()
    else:  # one dominant candidate
        xd[1, torch.argmax(xd[1])] += 20.0
    return xd, xv


@pytest.mark.parametrize("samp", [(91, 1.0, 32, 1.0), (7, 0.8, 20, 0.95)])
def test_b1_tree(mesh, samp):
    g = torch.Generator().manual_seed(11 + samp[0])
    xd, xv = _worlds(g, True)
    s = _Setup(mesh, xd, xv, samp)
    w = s.words
    seen = {1: 0, 2: 0, 3: 0}
    ntree = 0
    for it in range(96):
        start = 2000 + 7 * it + samp[0]
        s.set_start(start)
        s.draft()
        blk = s.read(s.tokens)
        d, tree, rec2 = _ref_draft(s.cd, w, start)
        assert blk[1:] == d[1:], (it, blk, d)
        st = s.read(s.dg.stash)
        vp = s.read(s.vpos)
        assert st[0] == start and st[2] == (1 if tree else 0), (it, st[:4], tree)
        assert vp[3] == ((start + 3) | TREE_BIT if tree else start + 3), (it, vp)
        if tree:
            ntree += 1
            r2 = st[4 + 2 * 68 : 4 + 3 * 68]
            k = len(rec2[0])
            assert r2[0] == k and r2[1] == sum(rec2[1]) and r2[2] == blk[3] and r2[4 : 4 + k] == rec2[0] and \
                r2[36 : 36 + k] == rec2[1], (it, r2[:8])  # fmt: skip
        s.verify()
        res = s.read(s.result)
        if not tree:
            continue
        exp, oc, k, nxt = _ref_verify(s.cv, s.cd, w, start, blk, rec2)
        seen[oc] += 1
        assert res == exp, (it, oc, res, exp)
        vp2 = s.read(s.vpos)
        assert vp2 == [start + k + 1 + i for i in range(DR)], (it, vp2)
        tk = s.read(s.t_toks)
        assert tk[0] == nxt and tk[1] == MASK
        cp = [x if x < 2**31 else x - 2**32 for x in s.read(s.t_cpos)]
        if oc == 2:
            assert cp[:4] == [start, -1, -1, start + 1] and all(x == -1 for x in cp[4:]), (it, cp[:8])
        else:
            assert cp[:4] == [start + i if i <= k else -1 for i in range(4)], (it, cp[:8])
        mv = [x if x < 2**31 else x - 2**32 for x in s.read(s.vg.tree_mv)]
        assert mv[:3] == ([1, start + 3, start + 1] if oc == 2 else [0, start + 3, start + 1]), (it, mv[:4])
    print(f"samp {samp}: {ntree} tree rounds of 96, outcomes {seen}")
    assert ntree >= 80 and all(v > 0 for v in seen.values())


def test_b1_tree_gate_off(mesh):
    g = torch.Generator().manual_seed(3)
    xd, xv = _worlds(g, False)
    s = _Setup(mesh, xd, xv, (55, 1.0, 32, 1.0))
    for start in (3000, 3001, 3002, 3010):  # peaked q1: never a tree
        s.set_start(start)
        s.draft()
        assert s.read(s.dg.stash)[2] == 0 and s.read(s.vpos)[3] == start + 3
    g = torch.Generator().manual_seed(4)
    xd, xv = _worlds(g, True)
    s = _Setup(mesh, xd, xv, (55, 1.0, 32, 1.0))
    for start in (3005, 3006, 3037):  # flat q1, but (p + 3) % 32 < 2: p + 1 .. p + 3 cross a 32-position chunk
        s.set_start(start)
        s.draft()
        assert s.read(s.dg.stash)[2] == 0 and s.read(s.vpos)[3] == start + 3, start
        s.verify()  # (the plain LEV chain: no INV block entries)
        assert INV not in s.read(s.result)[:VR]


def test_b1_tree_exact(mesh):
    g = torch.Generator().manual_seed(23)
    xd, xv = _worlds(g, True)
    s = _Setup(mesh, xd, xv, (4243, 1.0, 32, 1.0))
    w = s.words
    cnt, n, oc = {}, 0, {}
    start = 700
    for it in range(1600):
        if (start + 3) % 32 < 2:
            start += 2
        s.set_start(start)
        s.draft()
        s.verify()
        res = s.read(s.result)
        y = res[VR]
        o = "b" if res[1] != INV and res[2] == INV else ("a" if res[1] != INV else "r")
        oc[o] = oc.get(o, 0) + 1
        cnt[y] = cnt.get(y, 0) + 1
        n += 1
        start += 5
    ti, tw = _p(s.cv, 0, w)
    P = {i: x / sum(tw) for i, x in zip(ti, tw)}
    c = sum((s.cv[0][g_] for g_ in range(4)), [])
    val = {i: k for k, i in c}
    pv, ev = {}, {}
    for i, x in P.items():
        pv[val[i]] = pv.get(val[i], 0.0) + x
    outside = 0
    for y, k in cnt.items():
        if y not in P:
            outside += k
            continue
        ev[val[y]] = ev.get(val[y], 0.0) + k / n
    keys = [a for a in pv if pv[a] > 5.0 / n]
    chi2 = sum((ev.get(a, 0.0) - pv[a]) ** 2 / pv[a] * n for a in keys) / max(1, len(keys) - 1)
    print(f"b1 tree exact: {n} rounds, outcomes {oc}, outside {outside}, chi2/df {chi2:.2f} over {len(keys)} values")
    assert outside == 0 and chi2 < 2.0 and oc.get("b", 0) > 20
