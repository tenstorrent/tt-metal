# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

"""B1_PREMASK: the batch-1 verify's rescore chooses each row's candidates under the merge's token mask
(kernels/lm_rescore_reader.cpp RS_MASK, kernels/argmax_merge.cpp B1_PREMASK) on a 1 x 4 mesh with synthetic stage-1
lists, a synthetic BF8 column stream and random rows of x:
1. mask word 0: the stage-2 lists bit-identical to the rescore without RS_MASK;
2. mask word 1: each row's candidate columns == a host mirror (the K best allowed stage-1 entries, then the best
   forbidden ones; ties to the lower column), the threshold key == max(the K-th entry when allowed, every core's K-th
   key), entry 1's high half == the best stage-1 key when its column is forbidden (else -32768); every candidate's
   rescored key == its key in a mask-off run whose lists put that column first (the same BF8 logit);
3. the merge with B1_PREMASK: mask word 0 bit-identical to the B1_MASK merge; mask word 1 flags == the B1_MASK mirror
   with the row's unpenalised best raised to entry 1's key.

    pytest models/demos/gpt_oss/tests/unit/test_b1_premask.py -s
"""

import random

import torch

import ttnn
from models.demos.gpt_oss.tests.test_lane_sample import _key_q8, mesh  # noqa: F401 (the fixture)
from models.demos.gpt_oss.tests.unit.test_b1_mask import _MMerge, _pack
from models.demos.gpt_oss.tests.unit.test_b1_pen import EPS_Q8, NL, V, VD, _read
from models.demos.gpt_oss.tt.dflash.argmax import ArgmaxGather
from models.demos.gpt_oss.tt.dflash.lm_rescore import LMRescore
from models.demos.gpt_oss.tt.dflash.penalty import LanePenalties
from models.demos.gpt_oss.tt.dflash.verify import split_flag
from models.demos.gpt_oss.tt.fused_decode.stream import BFP8_TILE_BYTES

ROWS, K, N1, H = 8, NL, 24, 2880
NT = 96  # (column tiles of the synthetic BF8 stream: the stage-1 columns are < NT * 32)
KT = H // 32 + 1
COL_BYTES = KT * BFP8_TILE_BYTES


def _rep(mesh, t, dtype, mc):
    return ttnn.from_torch(t, dtype=dtype, layout=ttnn.ROW_MAJOR_LAYOUT, device=mesh, memory_config=mc,
                           mesh_mapper=ttnn.ReplicateTensorToMesh(mesh))  # fmt: skip


def _s32(t):
    return ((t.to(torch.int64) + (1 << 31)) % (1 << 32) - (1 << 31)).to(torch.int32)


def _w8(g):
    """a BF8 column stream: NT column tiles of KT tiles (exponent bytes 127 - 4, random sign / mantissa bytes)"""
    b = torch.randint(0, 256, (NT, KT, BFP8_TILE_BYTES), generator=g, dtype=torch.int64)
    b[:, :, :64] = 123
    b = b.reshape(NT, COL_BYTES // 4, 4)
    w = b[..., 0] | (b[..., 1] << 8) | (b[..., 2] << 16) | (b[..., 3] << 24)
    return _s32(w)


def _x(g):
    """[ROWS, 32] row tiles of BF16 (kx of them) in 2 KB pages"""
    kx = H // 32
    v = (torch.randn(kx, 2, ROWS, 16, generator=g) * 0.05).bfloat16().view(torch.int16).to(torch.int64) & 0xFFFF
    v = v.reshape(-1)
    w = v[0::2] | (v[1::2] << 16)
    pages = -(-w.numel() // 512)
    out = torch.zeros(pages * 512, dtype=torch.int64)
    out[: w.numel()] = w
    return _s32(out.reshape(pages, 512))


def _stage1(g, rows=ROWS):
    """per core i (columns [i * NT * 32 / N1, ...)) and row: K distinct columns with descending order keys"""
    span = NT * 32 // N1
    keys = torch.zeros(N1, rows, K, dtype=torch.int64)
    cols = torch.zeros(N1, rows, K, dtype=torch.int64)
    for i in range(N1):
        for r in range(rows):
            c = torch.randperm(span, generator=g)[:K] + i * span
            k = torch.randint(-3000, 6000, (K,), generator=g)
            o = sorted(zip(k.tolist(), c.tolist()), key=lambda e: (-e[0], e[1]))
            keys[i, r] = torch.tensor([e[0] for e in o])
            cols[i, r] = torch.tensor([e[1] for e in o])
    return keys, cols


def _lists1(keys, cols):
    t = torch.stack([keys, cols], dim=-1).reshape(N1 * ROWS, K * 2)
    return _s32(t)


def _mirror(keys, cols, allowed, r):
    """(columns of the table, threshold key, entry 1's high half) for row r with the mask on (allowed: set)"""
    ent, mlast, mbest = [], -32768, None
    for i in range(N1):
        for j in range(K):
            k, c = int(keys[i, r, j]), int(cols[i, r, j])
            if j == K - 1:
                mlast = max(mlast, k)
            if mbest is None or k > mbest[0] or (k == mbest[0] and c < mbest[1]):
                mbest = (k, c)
            ent.append((k if c in allowed else k - 65536, c))
    ent.sort(key=lambda e: (-e[0], e[1]))
    tab = ent[:K]
    kth = tab[-1][0]
    th = kth if (kth >= -32768 and kth > mlast) else mlast
    u1 = mbest[0] if mbest[1] not in allowed else -32768
    return [c for _, c in tab], max(th, -32768), u1


def _s16(x):
    x &= 0xFFFF
    return x - 0x10000 if x & 0x8000 else x


def _decode(l2, r):
    """stage-2 lists -> row r's [(key, column, high half)] per candidate slot j"""
    out = []
    for j in range(K):
        e = 2 * (ROWS * j + r)
        k = l2[e]
        k = k - (1 << 32) if k & 0x80000000 else k
        out.append((k, l2[e + 1] & 0xFFFF, _s16(l2[e + 1] >> 16)))
    return out


def test_b1_premask_rescore(mesh):
    g = torch.Generator().manual_seed(5)
    random.seed(5)
    pen = LanePenalties(mesh, V // 4)
    ag = ArgmaxGather(mesh, ROWS, NL, VD, kind=1, sample=True, lev=True)
    ag.attach_pen(pen)
    ag.attach_mask()
    L1, DRAM = ttnn.L1_MEMORY_CONFIG, ttnn.DRAM_MEMORY_CONFIG
    w8 = _rep(mesh, _w8(g), ttnn.uint32, DRAM)
    x = _rep(mesh, _x(g), ttnn.uint32, DRAM)
    l2 = _rep(mesh, torch.zeros(1, K * ROWS * 2, dtype=torch.int32), ttnn.uint32, L1)
    plain = LMRescore(mesh, ROWS, K, N1, H)
    plain.thr = True
    pm = LMRescore(mesh, ROWS, K, N1, H)
    pm.thr = True
    pm.attach_mask(ag.mask, ag.MASK_WORDS * 4, ag.params, ag.noc_xy)
    rep = ttnn.ReplicateTensorToMesh(mesh)

    def word5(v):
        w = ArgmaxGather.param_words([(1, 0.0, 1, 1.0)])
        w[5] = v
        ttnn.copy_host_to_device_tensor(ttnn.from_torch(torch.tensor(w, dtype=torch.int32).reshape(1, 1, 1, 8),
                                        dtype=ttnn.uint32, layout=ttnn.ROW_MAJOR_LAYOUT, mesh_mapper=rep), ag.params)  # fmt: skip

    def run(op, lists_host):
        l1 = _rep(mesh, lists_host, ttnn.uint32, L1)
        op(l1, x, w8, l2)
        out = _read(l2)
        l1.deallocate(True)
        return out

    n_rows = n_small = n_u1 = 0
    for it in range(12):
        keys, cols = _stage1(g)
        lh = _lists1(keys, cols)
        # 1. mask word 0 == no RS_MASK
        word5(0)
        a = run(plain, lh)
        b = run(pm, lh)
        assert a == b, f"it {it}: mask word 0 differs from the rescore without RS_MASK"
        # 2. masks: tight sets (some listed, some not), loose sets, all allowed, none listed
        allowed = torch.ones(ROWS, V, dtype=torch.bool)
        sets = []
        for r in range(ROWS):
            kind = (it + r) % 4
            listed = cols[:, r].reshape(-1).tolist()
            if kind == 0:  # tight: a few listed columns (not the best) + unlisted ones
                s = set(random.sample(listed[K:], 3)) | {random.randrange(NT * 32) for _ in range(4)}
            elif kind == 1:  # loose: all but the best few entries
                top = sorted(zip(keys[:, r].reshape(-1).tolist(), listed), key=lambda e: (-e[0], e[1]))[:5]
                s = set(range(V)) - {c for _, c in top}
            elif kind == 2:
                s = set(range(V))
            else:  # none listed
                s = set(range(NT * 32, NT * 32 + 50))
            allowed[r] = False
            allowed[r, sorted(s)] = True
            sets.append(s)
        cols_h = _pack(allowed)
        # (every device holds the same local columns here: device 0's mask words on each)
        dw = VD // 32
        mk = torch.cat([cols_h[:, :dw]] * 4, dim=1)
        ag.upload_mask(mk)
        word5(1)
        c = run(pm, lh)
        for r in range(ROWS):
            exp_cols, exp_th, exp_u1 = _mirror(keys, cols, sets[r], r)
            got = _decode(c, r)
            assert [e[1] for e in got] == exp_cols, f"it {it} row {r}: columns {[e[1] for e in got]} vs {exp_cols}"
            assert all(e[2] == exp_th for j, e in enumerate(got) if j != 1), f"it {it} row {r}: thr"
            assert got[1][2] == exp_u1, f"it {it} row {r}: entry 1 {got[1][2]} vs {exp_u1}"
            n_rows += 1
            n_small += int(len(sets[r]) < 10)
            n_u1 += int(exp_u1 != -32768)
        # rescored keys: each candidate's key == a mask-off run with that column first in core 0's list of every row
        word5(0)
        for r in range(ROWS):
            got = _decode(c, r)
            for j0 in range(0, K, 4):
                k2, c2 = keys.clone(), cols.clone()
                for rr in range(ROWS):
                    c2[0, rr, :4] = torch.tensor([got[j0 + q][1] for q in range(4)])
                    k2[0, rr, :4] = 20000 + torch.arange(4, 0, -1)
                d = run(plain, _lists1(k2, c2))
                ref = {e[1]: e[0] for e in _decode(d, r)}
                for q in range(4):
                    assert ref[got[j0 + q][1]] == got[j0 + q][0], f"it {it} row {r}: key of column {got[j0 + q][1]}"
    print(f"premask rescore: {n_rows} rows ({n_small} tight, {n_u1} with a forbidden best) as the mirror")


def test_b1_premask_merge(mesh):
    """the merge with B1_PREMASK: mask word 0 == the B1_MASK merge; mask word 1: flags with the raised best"""
    from models.demos.gpt_oss.tests.unit.test_b1_mask import NOPEN
    from models.demos.gpt_oss.tests.unit.test_b1_pen import _lists, _world

    g = torch.Generator().manual_seed(21)
    random.seed(21)
    pen = LanePenalties(mesh, V // 4)
    m0 = _MMerge(mesh, ROWS, pen)
    m1 = _MMerge(mesh, ROWS, pen, mask=False)
    m1.g.attach_mask()
    m1.g.premask = True
    slot = 4
    pen.set_params(slot, *NOPEN)
    n_flag = 0
    for it in range(16):
        x = _world(g, ROWS, [1, 2, 3], [4, 5])
        host, cand, thr = _lists(x, ROWS, True)
        block = [int(torch.argmax(x[0]))] + [int(torch.argmax(x[r])) for r in range(ROWS - 1)]
        # entry 1's high half: a forbidden best key (raised: some rows lowered) or -32768
        u1 = [
            random.choice([-32768, int(max(k for k, _ in cand[r][0])) + random.randint(-300, 600)]) for r in range(ROWS)
        ]
        h1 = []
        for d in range(4):
            t = host[d].clone().to(torch.int64).reshape(NL, ROWS, 2)
            for r in range(ROWS):
                t[1, r, 1] = (t[1, r, 1] & 0xFFFF) | ((u1[r] & 0xFFFF) << 16)
            h1.append(_s32(t.reshape(1, -1)))
        allowed = torch.ones(ROWS, V, dtype=torch.bool)
        allowed[:, 200000:] = False
        cols_h = _pack(allowed)
        # mask word 0: identical (entry 1's high half is never read)
        a, _ = m0.run_m(host, block, 100 + it, 0, None)
        b, _ = m1.run_m(host, block, 100 + it, 0, None)
        assert a == b, f"it {it}: mask word 0"
        # mask word 1: the flag uses max(ub, u1)
        b, _ = m1.run_m(h1, block, 100 + it, 0, cols_h)
        res, fl = split_flag(b)
        best, ub, th, wk = [], [], [], []
        for r in range(ROWS):
            cs = sorted(
                [e for gg in range(4) for e in cand[r][gg] if bool(allowed[r, e[1]])], key=lambda e: (-e[0], e[1])
            )
            best.append(cs[0][1])
            wk.append(cs[0][0])
            ub.append(max(max(k for k, _ in cand[r][gg]) for gg in range(4)))
            ub[-1] = max(ub[-1], u1[r])
            th.append(max(thr[r][gg] for gg in range(4)))
        k = 0
        while k + 1 < ROWS and block[1 + k] == best[k]:
            k += 1
        exp = next((r for r in range(k + 1) if wk[r] < ub[r] and _key_q8(wk[r]) < _key_q8(th[r]) + EPS_Q8), None)
        assert (fl is None) == (exp is None) and (fl is None or fl == exp), f"it {it}: flag {fl} vs {exp}"
        assert res[ROWS : ROWS + k + 1] == best[: k + 1], f"it {it}: argmaxes"
        n_flag += int(exp is not None)
    print(f"premask merge: 16 rounds, {n_flag} flagged as the mirror")
