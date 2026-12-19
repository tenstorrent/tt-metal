# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

"""B1_PEN: penalties in the batch-1 verify merge (kernels/argmax_merge.cpp B1_PEN, dflash/argmax.py attach_pen)
on a 1 x 4 mesh with synthetic rescored lists (12 candidates per device and row, the lists' column words carrying the
row's threshold key as lm_rescore RS_THR writes them), the lane penalty state (dflash/penalty.py LanePenalties):
1. the merge's argmaxes == a host mirror of its arithmetic on the candidates (bit exact), its flags == the mirror's;
   every unflagged committed row's argmax == the argmax of vLLM's penalties (penalty.reference) over the whole
   vocabulary; the state after the round's COMMIT == the counts of the history + the committed tokens;
2. the same round again (a dropped round re-run: REWIND) gives the same result and state;
3. penalty word 0: result and next inputs bit-identical to a merge without B1_PEN on lists without threshold bits.
Sampled rows, test_b1_pen_sample:
4. every row's draw == a bit-exact host mirror of the device sampler (row_weights / draw_u / pick) on the penalised
   candidate keys (the same adjust as the greedy rows'), the kept-set statistic bit == the mirror's, never a re-run
   flag; the COMMIT state as in 1;
5. at temperature 0.001 the draws equal the greedy merge's argmaxes on the same lists (the same penalised keys);
6. one fixed row over many positions: the empirical draw distribution vs the penalised softmax over the kept
   candidates (total variation).
The real-round check (the served model's verify rows) is test_b1_pen_rounds.py.

    pytest models/demos/gpt_oss/tests/unit/test_b1_pen.py -s
"""

import random
import struct

import pytest
import torch

import ttnn
from models.demos.gpt_oss.tests.test_lane_lev import _pick, _u, _weights
from models.demos.gpt_oss.tests.test_lane_sample import _bf16_key, mesh  # noqa: F401 (the fixture)
from models.demos.gpt_oss.tt.dflash.argmax import ArgmaxGather
from models.demos.gpt_oss.tt.dflash.penalty import LanePenalties, reference
from models.demos.gpt_oss.tt.dflash.verify import split_flag

VD, NL, MASK = 50272, 32, 200000  # (NL: the sampled verify keeps each device's exact top 32)
V = 4 * VD
EPS_Q8 = 512


def _dev(mesh, t, dtype, mc=ttnn.DRAM_MEMORY_CONFIG):
    return ttnn.from_torch(t, dtype=dtype, layout=ttnn.ROW_MAJOR_LAYOUT, device=mesh, memory_config=mc,
                           mesh_mapper=ttnn.ReplicateTensorToMesh(mesh))  # fmt: skip


def _per_dev(mesh, host):
    t = torch.cat(host, dim=0).reshape(len(host), 1, 1, -1)
    return ttnn.from_torch(t, dtype=ttnn.uint32, layout=ttnn.ROW_MAJOR_LAYOUT, device=mesh,
                           memory_config=ttnn.L1_MEMORY_CONFIG, mesh_mapper=ttnn.ShardTensorToMesh(mesh, dim=0))  # fmt: skip


def _read(t):
    v = [ttnn.to_torch(d).reshape(-1).long().tolist() for d in ttnn.get_device_tensors(t)]
    v = [[x & 0xFFFFFFFF for x in a] for a in v]
    assert all(x == v[0] for x in v[1:]), "devices disagree"
    return v[0]


def _lists(x, rows, thr_bits):
    """x [rows, V] BF16 values -> (per-device lists [key, column (| thr << 16)], cand[r][g] = [(key, id)], thr[r][g])"""
    host, cand, thr = [], [dict() for _ in range(rows)], [dict() for _ in range(rows)]
    for g in range(4):
        v, i = torch.topk(x[:, g * VD : (g + 1) * VD], NL + 1, dim=1)
        lst = torch.zeros(NL, rows, 2, dtype=torch.int64)
        for r in range(rows):
            th = _bf16_key(float(v[r, NL - 1]))  # (the K-th candidate's key: every other column scores at most this)
            thr[r][g] = th
            cand[r][g] = []
            for c in range(NL):
                k = _bf16_key(float(v[r, c]))
                lst[c, r, 0] = k
                lst[c, r, 1] = int(i[r, c]) | (((th & 0xFFFF) << 16) if thr_bits else 0)
                cand[r][g].append((k, g * VD + int(i[r, c])))
        host.append(lst.reshape(1, -1).to(torch.int64).bitwise_and(0xFFFFFFFF).to(torch.int64))
    host = [((h + (1 << 31)) % (1 << 32) - (1 << 31)).to(torch.int32) for h in host]
    return host, cand, thr


def _key_val(k):
    b = (k ^ 0x7FFF if k < 0 else k) & 0xFFFF
    return struct.unpack("<f", struct.pack("<I", b << 16))[0]


def _pen_key(key, cv, m, pres, freq, rep):
    """the merge's arithmetic on one candidate (FP32, rounded to BF16, re-keyed)"""
    x = torch.tensor(_key_val(key), dtype=torch.float32)
    n = torch.tensor(float(int(cv)) + float(m), dtype=torch.float32)
    y = x / torch.tensor(rep, dtype=torch.float32) if x > 0 else x * torch.tensor(rep, dtype=torch.float32)
    y = y - (
        torch.tensor(pres, dtype=torch.float32) * (1.0 if n > 0 else 0.0) + torch.tensor(freq, dtype=torch.float32) * n
    )
    b = int(y.to(torch.bfloat16).view(torch.int16).item())
    return b ^ ((b >> 31) & 0x7FFF) if b < 0 else b


class _Merge:
    def __init__(self, mesh, rows, pen=None, tree=False):
        self.mesh, self.rows = mesh, rows
        self.g = ArgmaxGather(mesh, rows, NL, VD, kind=1, sample=True, lev=True, tree=tree)
        if pen is not None:
            self.g.attach_pen(pen)
        self.t = {}
        self.t["vpos"] = _dev(mesh, torch.zeros(8, dtype=torch.int32), ttnn.int32)
        self.t["toks"] = _dev(mesh, torch.full((1, 32), MASK, dtype=torch.int32), ttnn.uint32)
        for k in ("pos", "bound", "cpos"):
            self.t[k] = _dev(mesh, torch.full((32,), -1, dtype=torch.int32), ttnn.int32)
        for k in ("rot", "crot"):
            self.t[k] = _dev(mesh, torch.zeros(1, 32, dtype=torch.int32), ttnn.uint32)
        self.tokens = _dev(mesh, torch.zeros(1, 8, dtype=torch.int32), ttnn.uint32, ttnn.L1_MEMORY_CONFIG)
        self.result = _dev(mesh, torch.zeros(1, 2 * rows, dtype=torch.int32), ttnn.uint32, ttnn.L1_MEMORY_CONFIG)
        ts = [self.t[k] for k in ("vpos", "toks", "pos", "rot", "bound", "cpos", "crot")]
        self.acc = (MASK, ts, 8) if rows != 8 else (MASK, ts)

    def run(self, lists_host, block, start, pen_word, samp=(1234, 0.0, 1, 1.0)):
        rep = ttnn.ReplicateTensorToMesh(self.mesh)
        w = ArgmaxGather.param_words([samp])
        w[4] = pen_word
        ttnn.copy_host_to_device_tensor(ttnn.from_torch(torch.tensor(w, dtype=torch.int32).reshape(1, 1, 1, 8),
                                        dtype=ttnn.uint32, layout=ttnn.ROW_MAJOR_LAYOUT, mesh_mapper=rep), self.g.params)  # fmt: skip
        ttnn.copy_host_to_device_tensor(ttnn.from_torch(torch.arange(start, start + 8, dtype=torch.int32), dtype=ttnn.int32,
                                        layout=ttnn.ROW_MAJOR_LAYOUT, mesh_mapper=rep), self.t["vpos"])  # fmt: skip
        blk = (list(block) + [0] * 8)[:8]
        ttnn.copy_host_to_device_tensor(ttnn.from_torch(torch.tensor([blk], dtype=torch.int32), dtype=ttnn.uint32,
                                        layout=ttnn.ROW_MAJOR_LAYOUT, mesh_mapper=rep), self.tokens)  # fmt: skip
        lists = _per_dev(self.mesh, lists_host)
        self.g(lists, self.tokens, self.result, accept=self.acc)
        res = _read(self.result)
        nxt = {k: _read(v) for k, v in self.t.items()}
        lists.deallocate(True)
        return res, nxt


def _mirror(x, cand, thr, block, rows, hist_out, prompt, prm):
    """(device argmaxes, first flagged row <= k or None, k, the full-vocabulary penalised argmax per row)"""
    pres, freq, rep = prm
    cnt = torch.zeros(V)
    for t in hist_out:
        cnt[t] += 1
    for t in set(prompt):
        cnt[t] += 0.25
    best, full, wk, gub, gthr, refs = [], [], [], [], [], []
    for r in range(rows):
        cs = []
        ub = th = -(1 << 31)
        for g in range(4):
            ub = max(ub, max(k for k, _ in cand[r][g]))
            th = max(th, thr[r][g])
            for k, t in cand[r][g]:
                m = sum(1 for j in range(1, r + 1) if block[j] == t)
                cv = float(cnt[t])
                cs.append((_pen_key(k, cv, m, pres, freq, rep) if (cv > 0 or m > 0) else k, t))
        cs.sort(key=lambda e: (-e[0], e[1]))
        best.append(cs[0][1])
        wk.append(cs[0][0])
        gub.append(ub)
        gthr.append(th)
        ref = reference(x[r].float(), prompt, hist_out, list(block[1 : r + 1]), pres, freq, rep)
        full.append(int(torch.argmax(ref)))
        refs.append(ref)
    k = 0
    while k + 1 < rows and block[1 + k] == best[k]:
        k += 1
    flag = None
    for r in range(k + 1):
        if wk[r] < gub[r] and _key_q8(wk[r]) < _key_q8(gthr[r]) + EPS_Q8:
            flag = r
            break
    return best, flag, k, (full, refs)


def _world(g, rows, hist_out, prompt):
    """logits where the history's tokens compete with fresh ones"""
    x = torch.randn(rows, V, generator=g) * 2.0
    hot = list(set(hist_out[-12:])) + list(set(prompt[:6]))
    for r in range(rows):
        for t in hot:
            x[r, t] = 9.0 + 3.0 * float(torch.rand(1, generator=g))
        for t in torch.randint(0, V, (6,), generator=g).tolist():
            x[r, t] = 8.0 + 3.0 * float(torch.rand(1, generator=g))
    return x.bfloat16().float()


@pytest.mark.parametrize("rows", [4, 8])
def test_b1_pen_merge(mesh, rows):
    g = torch.Generator().manual_seed(rows)
    random.seed(rows)
    pen = LanePenalties(mesh, VD)
    m = _Merge(mesh, rows, pen=pen, tree=rows == 4)
    plain = _Merge(mesh, rows, pen=None, tree=rows == 4)
    slot = 5
    params = [(0.5, 0.5, 1.1), (0.0, 1.5, 1.0), (2.0, 0.0, 1.0), (0.0, 0.0, 2.0), (1.0, 0.3, 1.3)]
    n_rows = n_flag = n_full = 0
    for it in range(40):
        prm = params[it % len(params)]
        pen.set_params(slot, *prm)
        prompt = [int(t) for t in torch.randint(0, V, (30,), generator=g)]
        out = [int(t) for t in torch.randint(0, V, (20,), generator=g)]
        out += [out[3], out[3], out[7]]
        start = 100 + it * 37  # (the anchor's position: the last output token)
        pen.write_rows(slot, prompt, out, anchor=(start, out[-1]))
        x = _world(g, rows, out, prompt)
        host, cand, thr = _lists(x, rows, True)
        # drafts: the mirror's argmaxes for a random prefix (acceptance), then hot tokens (in-block counts)
        block = [out[-1]] + [MASK] * 7
        acc = random.randint(0, rows - 1)
        for i in range(1, rows):
            best_i, _, _, _ = _mirror(x, cand, thr, block, rows, out, prompt, prm)
            block[i] = best_i[i - 1] if i <= acc else random.choice(out[-6:] + [best_i[i - 1]])
        best, flag, k, (full, refs) = _mirror(x, cand, thr, block, rows, out, prompt, prm)
        res, nxt = m.run(host, block, start, slot + 1)
        res, dflag = split_flag(res)
        assert res[:rows] == block[:rows], (it, res[:rows], block[:rows])
        assert res[rows : 2 * rows] == best, (it, prm, res[rows:], best)
        assert dflag == flag, (it, dflag, flag)
        n_rows += k + 1
        n_flag += flag is not None
        for r in range(k + 1 if flag is None else flag):
            # (== the argmax, or a near tie: the merge rounds the penalised scores to BF16, the reference does not)
            f_, b_ = float(refs[r][full[r]]), float(refs[r][best[r]])
            assert full[r] == best[r] or f_ - b_ <= abs(f_) * 2**-8, (it, r, full[r], best[r], f_, b_)
            n_full += 1
        # the state after COMMIT: the history + the accepted drafts + the target's token
        com = out + block[1 : k + 1] + [best[k]]
        want = torch.zeros(V)
        for t in com:
            want[t] += 1
        for t in set(prompt):
            want[t] += 0.25
        got = ttnn.to_torch(pen.cnt, mesh_composer=ttnn.ConcatMeshToTensor(mesh, dim=1))[slot]
        assert torch.equal(got.float(), want), (it, (got.float() - want).abs().nonzero()[:5].tolist())
        # REWIND: the same round again (as after a dropped round) -> the same result and state
        res2, nxt2 = m.run(host, block, start, slot + 1)
        assert split_flag(res2)[0] == res and nxt2 == nxt, it
        got2 = ttnn.to_torch(pen.cnt, mesh_composer=ttnn.ConcatMeshToTensor(mesh, dim=1))[slot]
        assert torch.equal(got2.float(), want), it
        # penalty word 0: bit-identical to the merge without B1_PEN (lists without the threshold bits)
        host0, _, _ = _lists(x, rows, False)
        r_off, n_off = m.run(host, block, start, 0)
        r_pl, n_pl = plain.run(host0, block, start, 0)
        assert r_off == r_pl and n_off == n_pl, (it, r_off, r_pl)
    print(f"rows {rows}: {n_rows} committed rows, {n_flag} flagged rounds of 40, {n_full} rows == full-vocab argmax")


def _key_q8(key):
    """kernels/argmax_merge.cpp key_q8: a signed 16-bit BF16 order key -> its value in Q8 fixed point"""
    b = (key ^ 0x7FFF if key < 0 else key) & 0xFFFF
    e = (b >> 7) & 0xFF
    if e == 0:
        return 0
    m = (b & 0x7F) | 0x80
    sh = e - 126
    v = m << min(sh, 22) if sh >= 0 else (0 if sh < -8 else m >> -sh)
    return -v if b & 0x8000 else v


def _samp_flag(per_row, top_k):
    """the sampled rows' flag (kernels/argmax_merge.cpp B1_PEN): the first row (any row) with fewer than top_k
    candidates above every column outside the candidates; per_row: [(candidate keys, max thr, max ub)]"""
    for r, (keys, th, ub) in enumerate(per_row):
        if sum(1 for k in keys if k >= ub or _key_q8(k) >= _key_q8(th) + EPS_Q8) < top_k:
            return r
    return None


def _pen_keys(cand, thr, block, r, cnt, prm):
    """row r's penalised candidate keys / ids over the 4 devices (the merge's arithmetic), max threshold, max key"""
    pres, freq, rep = prm
    keys, ids = [], []
    ub = th = -(1 << 31)
    for g in range(4):
        ub = max(ub, max(k for k, _ in cand[r][g]))
        th = max(th, thr[r][g])
        for k, t in cand[r][g]:
            m = sum(1 for j in range(1, r + 1) if block[j] == t)
            cv = float(cnt[t])
            keys.append(_pen_key(k, cv, m, pres, freq, rep) if (cv > 0 or m > 0) else k)
            ids.append(t)
    return keys, ids, th, ub


def _kept(keys, ids, inv_t, top_k, top_p):
    """row_weights: (kept ids, weights, kept keys)"""
    ti, tw = _weights(keys, ids, inv_t, top_k, top_p)
    kd = dict(zip(ids, keys))
    return ti, tw, [kd[i] for i in ti]


def _mirror_samp(cand, thr, block, rows, cnt, prm, w, start):
    """(draws per row, k) of the sampled merge (no stash: plain draws at positions start + r)"""
    best = []
    for r in range(rows):
        keys, ids, _, _ = _pen_keys(cand, thr, block, r, cnt, prm)
        ti, tw, _ = _kept(keys, ids, w[1], w[2], w[3])
        best.append(ti[0] if len(ti) == 1 else _pick(ti, tw, _u(w[0], start + r)))
    k = 0
    while k + 1 < rows and block[1 + k] == best[k]:
        k += 1
    return best, k


def _counts(prompt, out):
    cnt = torch.zeros(V)
    for t in out:
        cnt[t] += 1
    for t in set(prompt):
        cnt[t] += 0.25
    return cnt


@pytest.mark.parametrize("rows", [4, 8])
def test_b1_pen_sample(mesh, rows):
    g = torch.Generator().manual_seed(100 + rows)
    random.seed(100 + rows)
    pen = LanePenalties(mesh, VD)
    m = _Merge(mesh, rows, pen=pen, tree=rows == 4)
    slot = 9
    params = [(0.5, 0.5, 1.1), (0.0, 1.5, 1.0), (2.0, 0.0, 1.0), (0.0, 0.0, 2.0), (1.0, 0.3, 1.3)]
    samps = [(77, 1.0, 0, 1.0), (991, 0.7, 20, 1.0), (5, 1.0, 0, 0.9), (31337, 1.3, 32, 0.95)]
    n_rows = n_lowered = n_flag = 0
    for it in range(40):
        prm = params[it % len(params)]
        samp = samps[it % len(samps)]
        w = ArgmaxGather.param_words([samp])
        pen.set_params(slot, *prm)
        prompt = [int(t) for t in torch.randint(0, V, (30,), generator=g)]
        out = [int(t) for t in torch.randint(0, V, (20,), generator=g)]
        out += [out[3], out[3], out[7]]
        start = 300 + it * 41
        pen.write_rows(slot, prompt, out, anchor=(start, out[-1]))
        cnt = _counts(prompt, out)
        x = _world(g, rows, out, prompt)
        host, cand, thr = _lists(x, rows, True)
        block = [out[-1]] + [MASK] * 7
        acc = random.randint(0, rows - 1)
        for i in range(1, rows):
            b_, _ = _mirror_samp(cand, thr, block, rows, cnt, prm, w, start)
            block[i] = b_[i - 1] if i <= acc else random.choice(out[-6:] + [b_[i - 1]])
        best, k = _mirror_samp(cand, thr, block, rows, cnt, prm, w, start)
        raw, _ = m.run(host, block, start, slot + 1, samp)
        res, fl = split_flag(raw)
        per_row = [_pen_keys(cand, thr, block, r, cnt, prm) for r in range(rows)]
        exp = _samp_flag([(keys, th, ub) for keys, _, th, ub in per_row], w[2])
        assert fl == exp, (it, prm, samp, fl, exp)
        n_flag += fl is not None
        assert res[:rows] == block[:rows], (it, res[:rows], block[:rows])
        assert res[rows : 2 * rows] == best, (it, prm, samp, res[rows:], best)
        n_rows += k + 1
        for r in range(rows):
            keys, ids, _, ub = _pen_keys(cand, thr, block, r, cnt, prm)
            n_lowered += max(keys) < ub
        com = out + block[1 : k + 1] + [best[k]]
        want = _counts(prompt, com)
        got = ttnn.to_torch(pen.cnt, mesh_composer=ttnn.ConcatMeshToTensor(mesh, dim=1))[slot]
        assert torch.equal(got.float(), want), (it, (got.float() - want).abs().nonzero()[:5].tolist())
        # (5) T -> 0: the draws are the greedy merge's argmaxes (the same penalised keys), unless the top is a tie
        pen.write_rows(slot, prompt, out, anchor=(start, out[-1]))
        r_g, _ = m.run(host, block, start, slot + 1)
        pen.write_rows(slot, prompt, out, anchor=(start, out[-1]))
        r_c, _ = m.run(host, block, start, slot + 1, (samp[0], 0.001, 0, 1.0))
        r_g, _ = split_flag(r_g)
        r_c, _ = split_flag(r_c)
        for r in range(rows):
            keys, _, _, _ = _pen_keys(cand, thr, block, r, cnt, prm)
            if sorted(keys)[-1] != sorted(keys)[-2]:
                assert r_c[rows + r] == r_g[rows + r], (it, r, r_c[rows + r], r_g[rows + r])
    print(f"rows {rows}: {n_rows} committed sampled rows, {n_lowered} rows with a lowered top, {n_flag} flagged rounds")


def test_b1_pen_sample_dist(mesh):
    """one fixed row 0 over many positions: the draws ~ the penalised softmax over the kept candidates"""
    g = torch.Generator().manual_seed(7)
    rows = 8
    pen = LanePenalties(mesh, VD)
    m = _Merge(mesh, rows, pen=pen)
    slot, prm, samp = 3, (0.5, 0.8, 1.2), (4242, 1.0, 0, 1.0)
    pen.set_params(slot, *prm)
    prompt = [int(t) for t in torch.randint(0, V, (30,), generator=g)]
    out = [int(t) for t in torch.randint(0, V, (20,), generator=g)]
    x = torch.randn(rows, V, generator=g)
    hot = list(set(out[-12:]))
    for t in hot:
        x[:, t] = 6.0 + float(torch.rand(1, generator=g))  # (history tokens on top: the penalties move the mass)
    for t in torch.randint(0, V, (8,), generator=g).tolist():
        x[:, t] = 5.0 + float(torch.rand(1, generator=g))
    x = x.bfloat16().float()
    host, cand, thr = _lists(x, rows, True)
    cnt = _counts(prompt, out)
    keys, ids, _, _ = _pen_keys(cand, thr, [out[-1]] + [MASK] * 7, 0, cnt, prm)
    w = ArgmaxGather.param_words([samp])
    ti, tw, tk = _kept(keys, ids, w[1], w[2], w[3])
    vals = torch.tensor([_key_val(k) for k in tk], dtype=torch.float64)
    p = torch.softmax(vals / samp[1], dim=0)
    N = 1000
    hist = {}
    for n in range(N):
        start = 1000 + 3 * n
        pen.write_rows(slot, prompt, out, anchor=(start, out[-1]))
        res, _ = m.run(host, [out[-1]] + [MASK] * 7, start, slot + 1, samp)
        res, _ = split_flag(res)
        hist[res[rows]] = hist.get(res[rows], 0) + 1
    assert set(hist) <= set(ti), set(hist) - set(ti)
    emp = torch.tensor([hist.get(i, 0) / N for i in ti], dtype=torch.float64)
    tv = 0.5 * float((emp - p).abs().sum())
    # (unpenalised: the softmax of the raw keys; the draws must follow the penalised one)
    raw = [k for g_ in range(4) for k, _ in cand[0][g_]]
    raw_ids = [t for g_ in range(4) for _, t in cand[0][g_]]
    ri, _, rk = _kept(raw, raw_ids, w[1], w[2], w[3])
    pr = torch.softmax(torch.tensor([_key_val(k) for k in rk], dtype=torch.float64) / samp[1], dim=0)
    pr_d = dict(zip(ri, pr.tolist()))
    tv_raw = 0.5 * sum(abs(hist.get(i, 0) / N - pr_d.get(i, 0.0)) for i in set(ri) | set(hist))
    print(
        f"TV(empirical, penalised softmax) {tv:.3f}; TV(empirical, unpenalised softmax) {tv_raw:.3f}; "
        f"top penalised p {float(p.max()):.3f}"
    )
    assert tv < 0.09, tv
    assert tv_raw > tv + 0.1, (tv, tv_raw)


def test_b1_pen_tree(mesh):
    """(DFLASH_TREE) the 4-row tree verify with penalties (sampled): == the tree mirror (test_b1_tree._ref_verify) on
    the penalised candidates, row 3 (t0 b ..) penalised with the in-block history b alone"""
    from models.demos.gpt_oss.tests import test_b1_tree as tb

    g = torch.Generator().manual_seed(29)
    xd, xv = tb._worlds(g, True)
    samp = (91, 1.0, 32, 1.0)
    s = tb._Setup(mesh, xd, xv, samp)
    pen = LanePenalties(mesh, VD)
    s.vg.attach_pen(pen)
    slot, prm = 4, (0.3, 0.6, 1.15)
    pen.set_params(slot, *prm)
    w = list(s.words)
    w[4] = slot + 1
    ttnn.copy_host_to_device_tensor(ttnn.from_torch(torch.tensor(w, dtype=torch.int32).reshape(1, 1, 1, 8),
                                    dtype=ttnn.uint32, layout=ttnn.ROW_MAJOR_LAYOUT,
                                    mesh_mapper=ttnn.ReplicateTensorToMesh(mesh)), s.vg.params)  # fmt: skip
    # the history: tokens among the target rows' and drafter row 1's best (the penalties move the tree's p)
    top_v = torch.topk(xv[0], 16).indices.tolist()
    top_d = torch.topk(xd[1], 10).indices.tolist()
    prompt = top_v[8:12] + [int(t) for t in torch.randint(0, V, (10,), generator=g)]
    out = top_v[:4] + top_d[:3] + top_d[:2] + [7]
    cnt = _counts(prompt, out)
    seen = {1: 0, 2: 0, 3: 0}
    ntree = 0
    for it in range(64):
        start = 4000 + 7 * it
        pen.write_rows(slot, prompt, out, anchor=(start, 7))
        s.set_start(start)
        s.draft()
        blk = s.read(s.tokens)
        d, tree, rec2 = tb._ref_draft(s.cd, s.words, start)
        assert blk[1:] == d[1:], (it, blk, d)
        s.verify()
        res, _ = split_flag(s.read(s.result))  # (a flag re-runs the step on the lanes; the result is still written)
        if not tree:
            continue
        ntree += 1
        cvp = []
        for r in range(tb.VR):
            hist = [blk[3]] if r == 3 else blk[1 : r + 1]
            rows_ = {}
            for g_ in range(4):
                rows_[g_] = []
                for k, t in s.cv[r][g_]:
                    m_ = sum(1 for h in hist if h == t)
                    cv_ = float(cnt[t])
                    rows_[g_].append((_pen_key(k, cv_, m_, *prm) if (cv_ > 0 or m_ > 0) else k, t))
            cvp.append(rows_)
        exp, oc, k, nxt = tb._ref_verify(cvp, s.cd, s.words, start, blk, rec2)
        seen[oc] += 1
        assert res == exp, (it, oc, res, exp)
        # the state after COMMIT: the chain's tokens
        com = [t for t in exp[1 : 1 + k]] + [nxt]
        want = _counts(prompt, out + com)
        got = ttnn.to_torch(pen.cnt, mesh_composer=ttnn.ConcatMeshToTensor(mesh, dim=1))[slot]
        assert torch.equal(got.float(), want), (it, oc, (got.float() - want).abs().nonzero()[:5].tolist())
    print(f"tree with penalties: {ntree} tree rounds of 64, outcomes {seen}")
    assert ntree >= 40 and seen[2] > 0
