# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

"""DFLASH_SAMPLE_LEV batch-1 merges (dflash/argmax.py lev; kernels/argmax_merge.cpp LEV_DRAFT / LEV_VERIFY) on a 1 x 4
mesh, with synthetic LM-head lists:
1. the drafter merge's drafts == a host reference (each device's top LEV_N, then the integer sampler, DRAFT salt);
2. the verify merge's outputs == a host Leviathan reference (rows 0 .. 6 against the stashed q, row 7 a plain draw);
3. without a fresh stash (a second verify) or with a host-written block: the one-hot rule (plain draws);
4. exactness: fixed (p, q) rows, the device acceptance advancing the positions round after round: the committed
   token at the first verify row is distributed as p (chi2 by value); acceptance vs sum min(p, q).

    pytest models/demos/gpt_oss/tests/test_b1_lev.py -s
"""

import pytest
import torch

import ttnn
from models.demos.gpt_oss.tests.test_lane_lev import _lev, _weights
from models.demos.gpt_oss.tests.test_lane_sample import _bf16_key, _draw, mesh  # noqa: F401 (the fixture)
from models.demos.gpt_oss.tt.dflash.argmax import LEV_DRAFT_SALT, ArgmaxGather

VD = 50272
ROWS, NLD, NLV, LEVN = 8, 36, 12, 8
MASK = 200000


def _dev(mesh, t, dtype, mc=ttnn.DRAM_MEMORY_CONFIG):
    return ttnn.from_torch(t, dtype=dtype, layout=ttnn.ROW_MAJOR_LAYOUT, device=mesh, memory_config=mc,
                           mesh_mapper=ttnn.ReplicateTensorToMesh(mesh))  # fmt: skip


def _per_dev(mesh, rows_lists):
    """rows_lists[g] = [1, n * ROWS * 2] int32 -> one tensor, device g holding its own lists."""
    t = torch.cat(rows_lists, dim=0).reshape(len(rows_lists), 1, 1, -1)
    return ttnn.from_torch(t, dtype=ttnn.uint32, layout=ttnn.ROW_MAJOR_LAYOUT, device=mesh,
                           memory_config=ttnn.L1_MEMORY_CONFIG, mesh_mapper=ttnn.ShardTensorToMesh(mesh, dim=0))  # fmt: skip


def _lists(x, n):
    """x: [ROWS, 4 * VD] logits (BF16 values) -> (per-device list tensors' host data, per-row candidates
    {device: [(key, global id)]})."""
    host, cand = [], [dict() for _ in range(ROWS)]
    for g in range(4):
        sl = x[:, g * VD : (g + 1) * VD]
        v, i = torch.topk(sl, n, dim=1)
        lst = torch.zeros(n, ROWS, 2, dtype=torch.int64)
        for r in range(ROWS):
            cand[r][g] = []
            for c in range(n):
                k = _bf16_key(float(v[r, c]))
                lst[c, r, 0] = k
                lst[c, r, 1] = int(i[r, c])
                cand[r][g].append((k, g * VD + int(i[r, c])))
        host.append(lst.reshape(1, -1).int())
    return host, cand


def _topn(c, n):
    return sorted(c, key=lambda t: (-t[0], t[1]))[:n]


class _Setup:
    def __init__(self, mesh, xd, xv, samp):
        self.mesh = mesh
        self.dg = ArgmaxGather(mesh, ROWS, NLD, VD, kind=0, lev=True, lev_n=LEVN)
        self.vg = ArgmaxGather(mesh, ROWS, NLV, VD, kind=1, sample=True, lev=True)
        hd, self.cd = _lists(xd, NLD)
        hv, self.cv = _lists(xv, NLV)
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
        self.vpos = _dev(mesh, torch.zeros(ROWS, dtype=torch.int32), ttnn.int32)
        self.tokens = _dev(mesh, torch.zeros(1, ROWS, dtype=torch.int32), ttnn.uint32, ttnn.L1_MEMORY_CONFIG)
        self.result = _dev(mesh, torch.zeros(1, 2 * ROWS, dtype=torch.int32), ttnn.uint32, ttnn.L1_MEMORY_CONFIG)
        self.acc = (MASK, [self.vpos, self.t_toks, self.t_pos, self.t_rot, self.t_bound, self.t_cpos, self.t_crot])

    def set_start(self, start, last=7):
        w = lambda t, v, dt: ttnn.copy_host_to_device_tensor(
            ttnn.from_torch(
                v, dtype=dt, layout=ttnn.ROW_MAJOR_LAYOUT, mesh_mapper=ttnn.ReplicateTensorToMesh(self.mesh)
            ),
            t,
        )
        w(self.vpos, torch.arange(start, start + ROWS, dtype=torch.int32), ttnn.int32)
        w(
            self.t_pos,
            torch.tensor([start + i for i in range(ROWS)] + [-1] * (32 - ROWS), dtype=torch.int32),
            ttnn.int32,
        )
        w(self.t_toks, torch.tensor([[last] + [MASK] * 31], dtype=torch.int32), ttnn.uint32)

    def draft(self):
        self.dg(self.ld, self.t_toks, self.tokens, lev=(self.vg.params, self.t_pos))

    def verify(self):
        self.vg(self.lv, self.tokens, self.result, accept=self.acc)

    def read(self, t):
        v = [ttnn.to_torch(d).reshape(-1).long().tolist() for d in ttnn.get_device_tensors(t)]
        assert all(x == v[0] for x in v[1:]), "devices disagree"
        return v[0]


def _ref_drafts(cd, words, pos0):
    out = [None]
    for r in range(1, ROWS):
        c = sum((_topn(cd[r][g], LEVN) for g in range(4)), [])
        out.append(_draw([k for k, _ in c], [i for _, i in c], words[0] ^ LEV_DRAFT_SALT, words[1], words[2], words[3],
                         pos0 + r))  # fmt: skip
    return out


def _qlist(cd, r):
    c = sum((_topn(cd[r][g], LEVN) for g in range(4)), [])
    return [k for k, _ in c], [i for _, i in c]


def _plist(cv, r):
    c = sum((cv[r][g] for g in range(4)), [])
    return [k for k, _ in c], [i for _, i in c]


def _logits(g, base, noise):
    x = base + noise * torch.randn(base.shape, generator=g)
    return x.bfloat16().float()


@pytest.mark.parametrize("samp", [(91, 1.0, 32, 1.0), (7, 0.7, 20, 0.95), (3, 0.0, 1, 1.0), (13, 0.03, 32, 1.0)])
def test_b1_lev(mesh, samp):
    g = torch.Generator().manual_seed(5 + samp[0])
    base = torch.randn(ROWS, 4 * VD, generator=g) * 1.5
    base[:, :1500] += 5.0
    base[:, VD : VD + 1500] += 5.0
    xd, xv = _logits(g, base, 0.7), _logits(g, base, 0.7)
    s = _Setup(mesh, xd, xv, samp)
    w = s.words
    start = 1000 + samp[0]
    s.set_start(start)
    # 0. no stash yet (tags start invalid): the plain draws (the SAMPLE merge alone)
    ttnn.copy_host_to_device_tensor(ttnn.from_torch(torch.tensor([[7] + [11 + i for i in range(ROWS - 1)]], dtype=torch.int32),
                                    dtype=ttnn.uint32, layout=ttnn.ROW_MAJOR_LAYOUT,
                                    mesh_mapper=ttnn.ReplicateTensorToMesh(mesh)), s.tokens)  # fmt: skip
    print(f"vpos after set_start {s.read(s.vpos)}, t_pos {s.read(s.t_pos)[:8]}")
    s.verify()
    print(f"vpos after verify {s.read(s.vpos)}")
    b0 = s.read(s.result)[ROWS:]
    pl0 = [_lev(*_plist(s.cv, r), None, None, w, start + r, -1, True) for r in range(ROWS)]
    print(f"samp {samp}: plain verify {b0} expected {pl0}")
    assert b0 == pl0
    s.set_start(start)

    # 1. drafts
    s.draft()
    blk = s.read(s.tokens)
    exp = _ref_drafts(s.cd, w, start)
    print(f"samp {samp}: block {blk} expected drafts {exp[1:]}")
    assert blk[0] == 7 and blk[1:] == exp[1:]

    # the stash vs the host's q (keep, total, draft, ids, weights per draft row)
    st = s.read(s.dg.stash)
    st = [x & 0xFFFFFFFF for x in st]
    print(f"stash header {st[:4]}")
    nbad = 0
    for r in range(1, ROWS):
        rec = st[4 + (r - 1) * 68 : 4 + r * 68]
        qk, qi = _qlist(s.cd, r)
        hi, hw = _weights(qk, qi, w[1], w[2], w[3])
        ok = (
            rec[0] == len(hi)
            and rec[1] == sum(hw)
            and rec[2] == blk[r]
            and rec[4 : 4 + len(hi)] == hi
            and rec[36 : 36 + len(hw)] == hw
        )
        if not ok:
            nbad += 1
            print(
                f"row {r}: stash keep {rec[0]} total {rec[1]} draft {rec[2]} ids {rec[4:8]} w {rec[36:40]} | host keep "
                f"{len(hi)} total {sum(hw)} ids {hi[:4]} w {hw[:4]}"
            )
    assert st[0] == start and nbad == 0

    # 2. Leviathan verify
    s.verify()
    res = s.read(s.result)
    assert res[:ROWS] == blk
    best = res[ROWS:]
    ref = []
    for r in range(ROWS):
        pk, pi = _plist(s.cv, r)
        if r + 1 < ROWS:
            qk, qi = _qlist(s.cd, r + 1)
            ref.append(_lev(pk, pi, qk, qi, w, start + r, blk[r + 1], False))
        else:
            ref.append(_lev(pk, pi, None, None, w, start + r, -1, True))
    plain0 = [_lev(*_plist(s.cv, r), None, None, w, start + r, -1, True) for r in range(ROWS)]
    print(f"samp {samp}: verify {best} expected {ref} (plain draws {plain0})")
    assert best == ref

    # 3. no fresh stash -> one-hot (plain draws); the block unchanged
    s.set_start(start)
    s.verify()
    best2 = s.read(s.result)[ROWS:]
    plain = [_lev(*_plist(s.cv, r), None, None, w, start + r, -1, True) for r in range(ROWS)]
    print(f"samp {samp}: stale-stash verify {best2} expected plain {plain}")
    assert best2 == plain
    # a fresh stash but a host-written block (a lookup round's tokens) -> one-hot
    s.set_start(start)
    s.draft()
    hb = [7] + [11 + i for i in range(ROWS - 1)]
    ttnn.copy_host_to_device_tensor(ttnn.from_torch(torch.tensor([hb], dtype=torch.int32), dtype=ttnn.uint32,
                                    layout=ttnn.ROW_MAJOR_LAYOUT, mesh_mapper=ttnn.ReplicateTensorToMesh(mesh)), s.tokens)  # fmt: skip
    s.verify()
    best3 = s.read(s.result)[ROWS:]
    assert best3 == plain, (best3, plain)


def test_b1_lev_exact(mesh):
    g = torch.Generator().manual_seed(17)
    row = torch.randn(4 * VD, generator=g) * 1.5
    row[:1200] += 6.0
    p_row = _logits(g, row, 0.8)
    q_row = _logits(g, row, 0.8)
    s = _Setup(mesh, q_row.reshape(1, -1).expand(ROWS, -1).contiguous(), p_row.reshape(1, -1).expand(ROWS, -1).contiguous(),
               (4242, 1.0, 32, 1.0))  # fmt: skip
    s.set_start(500)
    cnt, acc, n = {}, 0, 0
    for _ in range(1500):
        s.draft()
        s.verify()
        res = s.read(s.result)
        blk, best = res[:ROWS], res[ROWS:]
        y = best[0]
        acc += y == blk[1]
        cnt[y] = cnt.get(y, 0) + 1
        n += 1
    pk, pi = _plist(s.cv, 0)
    ti, tw = _weights(pk, pi, 65536, 32, 65536)
    P = {i: x / sum(tw) for i, x in zip(ti, tw)}
    qk, qi = _qlist(s.cd, 1)
    qi_, qw = _weights(qk, qi, 65536, 32, 65536)
    Q = {i: x / sum(qw) for i, x in zip(qi_, qw)}
    sum_min = sum(min(P[i], Q.get(i, 0.0)) for i in P)
    # by value (ids tie at equal BF16 values)
    val = {i: k for k, i in zip(pk, pi)}
    pv, ev = {}, {}
    for i, x in P.items():
        pv[val[i]] = pv.get(val[i], 0.0) + x
    outside = 0
    for y, c in cnt.items():
        if y not in val:
            outside += c
            continue
        ev[val[y]] = ev.get(val[y], 0.0) + c / n
    keys = [a for a in pv if pv[a] > 5.0 / n]
    chi2 = sum((ev.get(a, 0.0) - pv[a]) ** 2 / pv[a] * n for a in keys) / max(1, len(keys) - 1)
    print(
        f"b1 LEV exact: {n} rounds, accept {acc / n:.3f} (sum min(p, q) {sum_min:.3f}), outside {outside}, "
        f"chi2/df {chi2:.2f} over {len(keys)} values"
    )
    assert outside == 0 and chi2 < 2.0
