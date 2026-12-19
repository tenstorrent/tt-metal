# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

"""B1_MASK: a token mask (structured output) in the batch-1 verify merge (kernels/argmax_merge.cpp B1_MASK,
dflash/argmax.py attach_mask) on a 1 x 4 mesh with synthetic rescored lists (as test_b1_pen.py), with and without
penalties (mask after the penalty adjust):
1. greedy rows: the merge's argmaxes == a host mirror (the allowed candidates' keys; forbidden ones dropped), its
   flag == the mirror's (a lowered winner below max thr + PEN_EPS, or no allowed candidate); every unflagged committed
   row's argmax == the argmax of the masked (and penalised) logits over the whole vocabulary; the penalty state after
   COMMIT as without the mask;
2. mask word 0: bit-identical to the merge without B1_MASK (the same penalty word);
3. sampled rows: every draw == a bit-exact host mirror of the device sampler over the allowed candidates (top-k /
   top-p among them), flagged only for a committed row without an allowed candidate;
4. one fixed row over many positions: the draws ~ the masked softmax over the kept allowed candidates (TV), never a
   forbidden token.

    pytest models/demos/gpt_oss/tests/unit/test_b1_mask.py -s
"""

import random

import pytest
import torch

import ttnn
from models.demos.gpt_oss.tests.test_lane_lev import _pick, _u, _weights
from models.demos.gpt_oss.tests.test_lane_sample import mesh  # noqa: F401 (the fixture)
from models.demos.gpt_oss.tests.unit.test_b1_pen import (
    _key_q8,
    _samp_flag,
    EPS_Q8,
    MASK,
    V,
    _counts,
    _key_val,
    _lists,
    _Merge,
    _pen_key,
    _world,
)
from models.demos.gpt_oss.tt.dflash.argmax import ArgmaxGather
from models.demos.gpt_oss.tt.dflash.penalty import LanePenalties, reference
from models.demos.gpt_oss.tt.dflash.verify import split_flag

WORDS = -(-V // 32)
NOPEN = (0.0, 0.0, 1.0)


def _pack(allowed):
    """[R, V] bool -> [R, ceil(V / 32)] int32 (xgrammar packing)"""
    R = allowed.shape[0]
    a = torch.zeros(R, WORDS * 32, dtype=torch.int64)
    a[:, :V] = allowed.long()
    w = (a.reshape(R, WORDS, 32) << torch.arange(32, dtype=torch.int64)).sum(-1)
    return ((w + (1 << 31)) % (1 << 32) - (1 << 31)).to(torch.int32)


class _MMerge(_Merge):
    def __init__(self, mesh, rows, pen, mask=True):
        super().__init__(mesh, rows, pen=pen)
        if mask:
            self.g.attach_mask()

    def run_m(self, lists_host, block, start, pen_word, cols, samp=(1234, 0.0, 1, 1.0)):
        """cols: [rows, WORDS] int32 or None (mask word 0)"""
        if cols is not None:
            self.g.upload_mask(cols)
        rep = ttnn.ReplicateTensorToMesh(self.mesh)
        w = ArgmaxGather.param_words([samp])
        w[4] = pen_word
        w[5] = 1 if cols is not None else 0
        ttnn.copy_host_to_device_tensor(ttnn.from_torch(torch.tensor(w, dtype=torch.int32).reshape(1, 1, 1, 8),
                                        dtype=ttnn.uint32, layout=ttnn.ROW_MAJOR_LAYOUT, mesh_mapper=rep), self.g.params)  # fmt: skip
        ttnn.copy_host_to_device_tensor(ttnn.from_torch(torch.arange(start, start + 8, dtype=torch.int32), dtype=ttnn.int32,
                                        layout=ttnn.ROW_MAJOR_LAYOUT, mesh_mapper=rep), self.t["vpos"])  # fmt: skip
        blk = (list(block) + [0] * 8)[:8]
        ttnn.copy_host_to_device_tensor(ttnn.from_torch(torch.tensor([blk], dtype=torch.int32), dtype=ttnn.uint32,
                                        layout=ttnn.ROW_MAJOR_LAYOUT, mesh_mapper=rep), self.tokens)  # fmt: skip
        from models.demos.gpt_oss.tests.unit.test_b1_pen import _per_dev, _read

        lists = _per_dev(self.mesh, lists_host)
        self.g(lists, self.tokens, self.result, accept=self.acc)
        res = _read(self.result)
        nxt = {k: _read(v) for k, v in self.t.items()}
        lists.deallocate(True)
        return res, nxt


def _row_keys(cand, thr, block, r, cnt, prm, allowed):
    """row r's (penalised) allowed candidate keys / ids, max threshold, max raw key"""
    pres, freq, rep = prm
    keys, ids = [], []
    ub = th = -(1 << 31)
    for g in range(4):
        ub = max(ub, max(k for k, _ in cand[r][g]))
        th = max(th, thr[r][g])
        for k, t in cand[r][g]:
            if not bool(allowed[r, t]):
                continue
            m = sum(1 for j in range(1, r + 1) if block[j] == t)
            cv = float(cnt[t])
            keys.append(_pen_key(k, cv, m, pres, freq, rep) if (cv > 0 or m > 0) else k)
            ids.append(t)
    return keys, ids, th, ub


def _mirror_g(cand, thr, block, rows, cnt, prm, allowed):
    best, flag_r = [], []
    for r in range(rows):
        keys, ids, th, ub = _row_keys(cand, thr, block, r, cnt, prm, allowed)
        if not keys:
            best.append(None)
            flag_r.append(True)
            continue
        o = sorted(zip(keys, ids), key=lambda e: (-e[0], e[1]))
        best.append(o[0][1])
        flag_r.append(o[0][0] < ub and _key_q8(o[0][0]) < _key_q8(th) + EPS_Q8)
    k = 0
    while k + 1 < rows and block[1 + k] == best[k]:
        k += 1
    flag = next((r for r in range(k + 1) if flag_r[r]), None)
    return best, flag, k


def _mirror_s(cand, thr, block, rows, cnt, prm, allowed, w, start):
    best = []
    for r in range(rows):
        keys, ids, _, _ = _row_keys(cand, thr, block, r, cnt, prm, allowed)
        if not keys:
            best.append(None)
            continue
        ti, tw = _weights(keys, ids, w[1], w[2], w[3])
        best.append(ti[0] if len(ti) == 1 else _pick(ti, tw, _u(w[0], start + r)))
    k = 0
    while k + 1 < rows and block[1 + k] == best[k]:
        k += 1
    flag = next((r for r in range(k + 1) if best[r] is None), None)
    if flag is None:  # (then any row with fewer than top_k allowed candidates above the outside bound)
        per_row = [_row_keys(cand, thr, block, r, cnt, prm, allowed) for r in range(rows)]
        flag = _samp_flag([(keys, th, ub) for keys, _, th, ub in per_row], w[2])
    return best, flag, k


def _mask_world(g, x, rows, kind):
    """allowed [rows, V]: 'loose' (all but a few specials and some top tokens), 'tight' (a handful of ids, some among
    the top candidates), 'none' (row 0 allows only ids outside every candidate list)"""
    allowed = torch.ones(rows, V, dtype=torch.bool)
    top = torch.topk(x, 24, dim=1).indices
    for r in range(rows):
        if kind == "loose":
            allowed[r, 200000:] = False
            for t in top[r, :4].tolist():
                if float(torch.rand(1, generator=g)) < 0.5:
                    allowed[r, t] = False
        else:
            allowed[r] = False
            ids = torch.randint(0, V, (6,), generator=g).tolist()
            ids += [t for t in top[r].tolist() if float(torch.rand(1, generator=g)) < 0.3]
            allowed[r, ids] = True
            if kind == "none" and r == 0:
                allowed[r] = False
                allowed[r, torch.randint(0, V, (4,), generator=g)] = True
                allowed[r, top[r]] = False
    return allowed


@pytest.mark.parametrize("pen_on", [False, True])
def test_b1_mask_greedy(mesh, pen_on):
    rows = 8
    g = torch.Generator().manual_seed(11 + pen_on)
    random.seed(11 + pen_on)
    pen = LanePenalties(mesh, V // 4)
    m = _MMerge(mesh, rows, pen)
    ref_m = _MMerge(mesh, rows, pen, mask=False)  # (B1_PEN without B1_MASK)
    slot = 4
    params = [(0.5, 0.5, 1.1), (0.0, 1.5, 1.0), (2.0, 0.0, 1.0)]
    n_rows = n_flag = n_full = 0
    for it in range(36):
        kind = ("loose", "tight", "none")[it % 3]
        prm = params[it % len(params)] if pen_on else NOPEN
        pen.set_params(slot, *prm)
        prompt = [int(t) for t in torch.randint(0, V, (30,), generator=g)]
        out = [int(t) for t in torch.randint(0, V, (20,), generator=g)]
        out += [out[3], out[3], out[7]]
        start = 100 + it * 37
        if pen_on:
            pen.write_rows(slot, prompt, out, anchor=(start, out[-1]))
        cnt = _counts(prompt, out) if pen_on else torch.zeros(V)
        x = _world(g, rows, out, prompt)
        host, cand, thr = _lists(x, rows, True)
        allowed = _mask_world(g, x, rows, kind)
        cols = _pack(allowed)
        block = [out[-1]] + [MASK] * 7
        acc = random.randint(0, rows - 1)
        for i in range(1, rows):
            b_, _, _ = _mirror_g(cand, thr, block, rows, cnt, prm, allowed)
            nb = b_[i - 1] if b_[i - 1] is not None else MASK
            block[i] = nb if i <= acc else random.choice(out[-6:] + [nb])
        best, flag, k = _mirror_g(cand, thr, block, rows, cnt, prm, allowed)
        pw = slot + 1 if pen_on else 0
        res, nxt = m.run_m(host, block, start, pw, cols)
        res, dflag = split_flag(res)
        assert res[:rows] == block[:rows], (it, res[:rows], block[:rows])
        want = [0xFFFFFFFF if b is None else b for b in best]
        assert res[rows : 2 * rows] == want, (it, kind, res[rows:], want)
        assert dflag == flag, (it, kind, dflag, flag)
        n_rows += k + 1
        n_flag += flag is not None
        for r in range(k + 1 if flag is None else flag):
            xr = x[r].float().clone()
            xr[~allowed[r]] = float("-inf")
            ref = reference(xr, prompt, out, list(block[1 : r + 1]), *prm) if pen_on else xr
            full = int(torch.argmax(ref))
            f_, b_ = float(ref[full]), float(ref[best[r]])
            assert full == best[r] or f_ - b_ <= abs(f_) * 2**-8, (it, kind, r, full, best[r], f_, b_)
            n_full += 1
        if pen_on:  # (COMMIT: the history + the accepted drafts + the target's token, as without the mask)
            com = out + block[1 : k + 1] + [want[k]]
            if flag is None:
                wc = _counts(prompt, com)
                got = ttnn.to_torch(pen.cnt, mesh_composer=ttnn.ConcatMeshToTensor(mesh, dim=1))[slot]
                assert torch.equal(got.float(), wc), it
        # mask word 0: bit-identical to the merge without B1_MASK
        if pen_on:
            pen.write_rows(slot, prompt, out, anchor=(start, out[-1]))
        r_off, n_off = m.run_m(host, block, start, pw, None)
        if pen_on:
            pen.write_rows(slot, prompt, out, anchor=(start, out[-1]))
        r_pl, n_pl = ref_m.run_m(host, block, start, pw, None)
        assert r_off == r_pl and n_off == n_pl, (it, r_off, r_pl)
    print(f"pen {pen_on}: {n_rows} committed rows, {n_flag} flagged rounds of 36, {n_full} rows == full-vocab argmax")
    assert n_flag > 0 and n_full > 0


@pytest.mark.parametrize("pen_on", [False, True])
def test_b1_mask_sample(mesh, pen_on):
    rows = 8
    g = torch.Generator().manual_seed(21 + pen_on)
    random.seed(21 + pen_on)
    pen = LanePenalties(mesh, V // 4)
    m = _MMerge(mesh, rows, pen)
    slot = 6
    params = [(0.5, 0.5, 1.1), (0.0, 1.5, 1.0), (2.0, 0.0, 1.0)]
    samps = [(77, 1.0, 0, 1.0), (991, 0.7, 20, 1.0), (5, 1.0, 0, 0.9), (31337, 1.3, 32, 0.95)]
    n_rows = n_flag = 0
    for it in range(36):
        kind = ("loose", "tight", "none")[it % 3]
        prm = params[it % len(params)] if pen_on else NOPEN
        samp = samps[it % len(samps)]
        w = ArgmaxGather.param_words([samp])
        pen.set_params(slot, *prm)
        prompt = [int(t) for t in torch.randint(0, V, (30,), generator=g)]
        out = [int(t) for t in torch.randint(0, V, (20,), generator=g)]
        start = 300 + it * 41
        if pen_on:
            pen.write_rows(slot, prompt, out, anchor=(start, out[-1]))
        cnt = _counts(prompt, out) if pen_on else torch.zeros(V)
        x = _world(g, rows, out, prompt)
        host, cand, thr = _lists(x, rows, True)
        allowed = _mask_world(g, x, rows, kind)
        block = [out[-1]] + [MASK] * 7
        acc = random.randint(0, rows - 1)
        for i in range(1, rows):
            b_, _, _ = _mirror_s(cand, thr, block, rows, cnt, prm, allowed, w, start)
            nb = b_[i - 1] if b_[i - 1] is not None else MASK
            block[i] = nb if i <= acc else random.choice(out[-6:] + [nb])
        best, flag, k = _mirror_s(cand, thr, block, rows, cnt, prm, allowed, w, start)
        raw, _ = m.run_m(host, block, start, slot + 1 if pen_on else 0, _pack(allowed), samp)
        res, dflag = split_flag(raw)
        assert dflag == flag, (it, kind, dflag, flag)
        want = [0xFFFFFFFF if b is None else b for b in best]
        assert res[rows : 2 * rows] == want, (it, kind, samp, res[rows:], want)
        for r in range(rows):
            assert best[r] is None or bool(allowed[r, best[r]]), (it, r)
        n_rows += k + 1
        n_flag += flag is not None
    print(f"pen {pen_on}: {n_rows} committed sampled rows, {n_flag} flagged")
    assert n_flag > 0


def test_b1_mask_sample_dist(mesh):
    """one fixed row 0 over many positions: the draws ~ the softmax of the kept allowed candidates"""
    g = torch.Generator().manual_seed(9)
    rows = 8
    pen = LanePenalties(mesh, V // 4)
    m = _MMerge(mesh, rows, pen)
    samp = (4242, 1.0, 0, 1.0)
    x = torch.randn(rows, V, generator=g)
    hot = torch.randint(0, V, (14,), generator=g).tolist()
    for t in hot:
        x[:, t] = 5.0 + float(torch.rand(1, generator=g))
    x = x.bfloat16().float()
    host, cand, thr = _lists(x, rows, True)
    allowed = torch.ones(rows, V, dtype=torch.bool)
    allowed[:, hot[:5]] = False  # (the mask removes some of the top tokens: the draws follow the rest)
    cols = _pack(allowed)
    m.g.upload_mask(cols)
    keys, ids, _, _ = _row_keys(cand, thr, [0] * 8, 0, torch.zeros(V), NOPEN, allowed)
    w = ArgmaxGather.param_words([samp])
    ti, tw = _weights(keys, ids, w[1], w[2], w[3])
    kd = dict(zip(ids, keys))
    p = torch.softmax(torch.tensor([_key_val(kd[i]) for i in ti], dtype=torch.float64) / samp[1], dim=0)
    N = 1000
    hist = {}
    for n in range(N):
        start = 1000 + 3 * n
        res, _ = m.run_m(host, [1] + [MASK] * 7, start, 0, cols, samp)
        res, fl = split_flag(res)
        hist[res[rows]] = hist.get(res[rows], 0) + 1
    assert not set(hist) & set(hot[:5]), "a forbidden token was drawn"
    assert set(hist) <= set(ti), set(hist) - set(ti)
    emp = torch.tensor([hist.get(i, 0) / N for i in ti], dtype=torch.float64)
    tv = 0.5 * float((emp - p).abs().sum())
    print(f"TV(empirical, masked softmax over the kept candidates) {tv:.3f}; top p {float(p.max()):.3f}")
    assert tv < 0.09, tv
