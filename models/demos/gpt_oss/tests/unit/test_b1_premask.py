# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

"""B1_PREMASK: the batch-1 sampled verify's per-row merge (kernels/lm_rescore_reader.cpp RS_SELECT) chooses each
row's candidates under the merge's token mask (RS_MASK, kernels/argmax_merge.cpp B1_PREMASK) on a 1 x 4 mesh with
synthetic stage-1 lists:
1. mask word 0: the merged lists bit-identical to the merge without RS_MASK;
2. mask word 1: each row's candidate columns == a host mirror (the K best allowed stage-1 entries, then the best
   forbidden ones; ties to the lower column), the threshold key == max(the K-th entry when allowed, every core's K-th
   key), entry 1's high half == the best stage-1 key when its column is forbidden (else -32768); every candidate's
   key == its stage-1 key;
3. the merge with B1_PREMASK: mask word 0 bit-identical to the B1_MASK merge; mask word 1 flags == the B1_MASK mirror
   with the row's unpenalised best raised to entry 1's key.

    pytest models/demos/gpt_oss/tests/unit/test_b1_premask.py -s
"""

import random

import torch

import ttnn
from models.demos.gpt_oss.tests.test_lane_sample import mesh  # noqa: F401 (the fixture)
from models.demos.gpt_oss.tests.unit.test_b1_mask import _MMerge, _pack
from models.demos.gpt_oss.tests.unit.test_b1_pen import EPS_Q8, NL, V, VD, _key_q8, _read
from models.demos.gpt_oss.tt.dflash.argmax import ArgmaxGather
from models.demos.gpt_oss.tt.dflash.lm_rescore import LMRescore
from models.demos.gpt_oss.tt.dflash.penalty import LanePenalties
from models.demos.gpt_oss.tt.dflash.verify import split_flag

ROWS, K, N1, H = 8, NL, 24, 2880
NT = 96  # (the stage-1 columns are < NT * 32)


def _rep(mesh, t, dtype, mc):
    return ttnn.from_torch(t, dtype=dtype, layout=ttnn.ROW_MAJOR_LAYOUT, device=mesh, memory_config=mc,
                           mesh_mapper=ttnn.ReplicateTensorToMesh(mesh))  # fmt: skip


def _s32(t):
    return ((t.to(torch.int64) + (1 << 31)) % (1 << 32) - (1 << 31)).to(torch.int32)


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


def test_b1_premask_select(mesh):
    g = torch.Generator().manual_seed(5)
    random.seed(5)
    pen = LanePenalties(mesh, V // 4)
    ag = ArgmaxGather(mesh, ROWS, NL, VD, kind=1, sample=True, lev=True)
    ag.attach_pen(pen)
    ag.attach_mask()
    L1 = ttnn.L1_MEMORY_CONFIG
    l2 = _rep(mesh, torch.zeros(1, K * ROWS * 2, dtype=torch.int32), ttnn.uint32, L1)
    plain = LMRescore(mesh, ROWS, K, N1, H, select=True)
    plain.thr = True
    pm = LMRescore(mesh, ROWS, K, N1, H, select=True)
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
        op(l1, None, None, l2)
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
        assert a == b, f"it {it}: mask word 0 differs from the merge without RS_MASK"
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
        # each candidate's key == its stage-1 key
        k1 = {(r, int(cols[i, r, j])): int(keys[i, r, j]) for i in range(N1) for r in range(ROWS) for j in range(K)}
        for r in range(ROWS):
            for j, (kk, cc, _) in enumerate(_decode(c, r)):
                assert kk == k1[(r, cc)], f"it {it} row {r}: key of column {cc}"
    print(f"premask select: {n_rows} rows ({n_small} tight, {n_u1} with a forbidden best) as the mirror")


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
