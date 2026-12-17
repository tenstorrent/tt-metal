# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

"""CPU tests of spec2 Stage B's integer arithmetic (tt/spec2_stageb.py, the reference of draft_kernels/s2_verify.cpp / s2_draw.cpp):
the exp tables equal the kernel literals; the integer law equals the float top-32 / 1/T / top-p law; the integer token / block rules give the
tau / Y of tt/spec2_verify.py with the same uniforms; the emitted two-token law equals the target joint (chi-square); parameter packing."""

import math
import os
import re

import pytest
import torch

from models.demos.blackhole.deepseek_v41_flash.tt import spec2_stageb as S
from models.demos.blackhole.deepseek_v41_flash.tt import spec2_verify as R

KDIR = os.path.join(os.path.dirname(__file__), "..", "tt", "draft_kernels")
PAD = -60.0


def bf16_bits(x):
    return int(torch.tensor([float(x)], dtype=torch.bfloat16).view(torch.int16).item()) & 0xFFFF


def bf16_val(b):
    return float(torch.tensor([b if b < 0x8000 else b - 0x10000], dtype=torch.int16).view(torch.bfloat16).item())


def cands(logits, seed=0):
    """{global id: logit} -> (vals [8][32] bf16 bits, ids [8][32]) per column, sorted descending, padded with low distinct logits."""
    g = torch.Generator().manual_seed(seed)
    per = [[] for _ in range(S.NCOL)]
    for t, v in logits.items():
        per[t // S.SHARD].append((bf16_bits(v), t % S.SHARD))
    vals, ids = [], []
    for c in range(S.NCOL):
        used = {i for _, i in per[c]}
        fill = [i for i in torch.randperm(S.SHARD, generator=g)[:64].tolist() if i not in used]
        lst = per[c] + [(bf16_bits(PAD - 0.25 * j), fill[j]) for j in range(S.KC - len(per[c]))]
        lst.sort(key=lambda p: -S.bf16_key(p[0]))
        vals.append([p[0] for p in lst])
        ids.append([p[1] for p in lst])
    return vals, ids


def par_row(invT=1.0, top_p=1.0, top_k=32, mode=S.MODE_RULE, g=3, rule=S.RULE_BLOCK, uni=None, n=4, draft=1, row0=0):
    p = [0] * S.PAR_W
    p[S.P_MODE], p[S.P_INVT], p[S.P_TOPP], p[S.P_TOPK] = mode, S.q16_invT(1.0 / invT), S.q24_topp(top_p), top_k
    p[S.P_G], p[S.P_DRAFT], p[S.P_RULE], p[S.P_ROW0], p[S.P_NROW] = g, draft, rule, row0, n
    if uni is not None:
        for k, v in uni.items():
            p[k] = int(v)
    return p


def test_tables_match_kernel():
    src = open(os.path.join(KDIR, "s2_tables.hpp")).read()
    for name, ref in (("S2_T1", S.T1), ("S2_T2", S.T2)):
        body = re.search(name + r"\[256\] = \{(.*?)\};", src, re.S).group(1)
        assert [int(x) for x in re.findall(r"(\d+)u", body)] == ref


def test_par_words_match_kernel():
    src = open(os.path.join(KDIR, "s2_common.hpp")).read()
    for k in (
        "P_MODE",
        "P_INVT",
        "P_TOPP",
        "P_TOPK",
        "P_G",
        "P_DRAFT",
        "P_RULE",
        "P_ROW0",
        "P_ETA",
        "P_URES",
        "P_NROW",
        "P_V",
        "P_DQ",
    ):
        assert int(re.search(k + r" = (\d+)", src).group(1)) == getattr(S, k), k
    for k in ("ST_W", "ST_IDS", "ST_WTS", "ST_TOK", "ST_K", "PAR_W", "DBG_W"):
        assert int(re.search(k + r" = (\d+)", src).group(1)) == getattr(S, k), k


def test_bf16_q16_and_key():
    for x in [0.0, -0.0, 1.0, -1.0, 3.140625, -27.5, 1e-3, 100.0, -1e4, 2e5]:
        b = bf16_bits(x)
        v = bf16_val(b)
        q = S.bf16_q16(b)
        if abs(v) < 2**15:
            assert abs(q / 65536.0 - v) <= 2**-16 + 1e-12, (x, q / 65536.0, v)
    xs = sorted({bf16_bits(x) for x in torch.randn(500).tolist() + [0.0, -0.0]}, key=S.bf16_key)
    vs = [bf16_val(b) for b in xs]
    assert all(vs[i] <= vs[i + 1] for i in range(len(vs) - 1))


def test_exp_q30():
    for s in [0.0, 0.1, 0.6931, 1.0, 5.0, 12.3, 22.9]:
        q = int(s * 2**24)
        e = S.exp_q30(q)
        assert abs(e / 2**30 - math.exp(-q / 2**24)) < 6e-8
    assert S.exp_q30(23 << 24) == 0


@pytest.mark.parametrize(
    "T,top_p,top_k", [(1.0, 1.0, 32), (1.0, 0.95, 32), (0.7, 0.9, 20), (1.3, 0.8, 32), (0.6, 1.0, 5)]
)
def test_law_vs_float(T, top_p, top_k):
    g = torch.Generator().manual_seed(int(T * 100 + top_p * 10 + top_k))
    for trial in range(40):
        nsup = int(torch.randint(2, 60, (1,), generator=g))
        tok = torch.randperm(S.NCOL * S.SHARD, generator=g)[:nsup].tolist()
        lg = (torch.randn(nsup, generator=g) * float(torch.empty(1).uniform_(0.5, 4.0, generator=g))).tolist()
        vals, ids = cands(dict(zip(tok, lg)), seed=trial)
        law_ids, w = S.law(vals, ids, S.q16_invT(T), S.q24_topp(top_p), top_k)
        assert sum(w) == S.Q24 and all(x >= 0 for x in w)
        merged = S.merge_top(vals, ids, S.KC)
        mv = torch.tensor([bf16_val(b) for b, _ in merged])
        ref = R.shared_sampler_law(mv, T, top_p, top_k)
        mine = torch.zeros(S.KC, dtype=torch.float64)
        pos = {t: i for i, (_, t) in enumerate(merged)}
        for t, x in zip(law_ids, w):
            mine[pos[t]] = x / S.Q24
        # the nucleus boundary can differ only where the cumulative mass sits on top_p within the rounding
        assert float((mine - ref).abs().max()) < 2e-5 or _nucleus_edge(ref, top_p), (trial, (mine - ref).abs().max())


def _nucleus_edge(ref, top_p):
    pr, _ = torch.sort(ref, descending=True)
    return bool(((torch.cumsum(pr, 0) - top_p).abs() < 1e-5).any())


def test_draw_exact_counts():
    w = [S.Q24 // 2, S.Q24 // 4, 0, S.Q24 // 8, S.Q24 - S.Q24 // 2 - S.Q24 // 4 - S.Q24 // 8]
    edges = [0]
    for x in w:
        edges.append(edges[-1] + x)
    for i in range(len(w)):
        if w[i]:
            assert S.draw(w, edges[i]) == i and S.draw(w, edges[i + 1] - 1) == i


# ---- toy autoregressive target / drafter over a few global ids ---------------------------------------------------------------------


class Toy:
    def __init__(self, seed, V=5, sigma=1.0, scale=2.0, T=1.0, top_p=1.0, pointmass=False):
        g = torch.Generator().manual_seed(seed)
        self.tok = torch.randperm(S.NCOL * S.SHARD, generator=g)[:V].tolist()
        self.seed, self.sigma, self.scale, self.V, self.T, self.top_p, self.pm = (
            seed,
            sigma,
            scale,
            V,
            T,
            top_p,
            pointmass,
        )
        self._memo = {}

    def _lg(self, prefix, salt):
        h = hash((self.seed, salt) + tuple(prefix)) & 0x7FFFFFFF
        g = torch.Generator().manual_seed(h)
        return torch.randn(self.V, generator=g)

    def p_law(self, prefix):
        key = ("p",) + tuple(prefix)
        if key not in self._memo:
            self._memo[key] = self._p_law(prefix)
        return self._memo[key]

    def q_law(self, prefix):
        key = ("q",) + tuple(prefix)
        if key not in self._memo:
            self._memo[key] = self._q_law(prefix)
        return self._memo[key]

    def _p_law(self, prefix):
        lg = self.scale * self._lg(prefix, 0)
        vals, ids = cands(dict(zip(self.tok, lg.tolist())), seed=1)
        return S.law(vals, ids, S.q16_invT(self.T), S.q24_topp(self.top_p), 32)

    def _q_law(self, prefix):
        lg = self.scale * self._lg(prefix, 0) + self.sigma * self._lg(prefix, 1)
        if self.pm:
            j = int(torch.argmax(lg))
            return [self.tok[j]], [S.Q24]
        vals, ids = cands(dict(zip(self.tok, lg.tolist())), seed=2)
        return S.law(vals, ids, S.q16_invT(self.T), S.q24_topp(self.top_p), 32)


def run_round(toy, prefix, g, rule, gen):
    """Drafts from q (integer draws), then verify_user -> emitted tokens."""
    U = lambda: int(torch.randint(0, S.Q24, (1,), generator=gen))  # noqa: E731
    X, Q, qtok = [prefix[-1]], [], []
    for j in range(g):
        ql = toy.q_law(prefix + X[1:])
        x = ql[0][S.draw(ql[1], U())]
        Q.append(ql)
        qtok.append(x)
        X.append(x)
    n = g + 1
    P = [toy.p_law(prefix + X[1 : j + 1]) for j in range(n)]
    uni = {S.P_URES: U()}
    for j in range(n):
        uni[S.P_V + j] = U()
        uni[S.P_ETA + j] = U()
    par = par_row(mode=S.MODE_RULE, g=g, rule=rule, uni=uni, n=n)
    a, dbg = S.verify_user(par, P, Q, X, [0] * n, qtok, n)
    m = 0
    while m < g and a[m] == X[m + 1]:
        m += 1
    return X[1 : m + 1] + [a[m]], dbg, P, Q, X, par


@pytest.mark.parametrize("rule", [S.RULE_BLOCK, S.RULE_TOKEN])
@pytest.mark.parametrize("g", [3, 5])
def test_rule_vs_float_reference(rule, g):
    """Same laws, same drafts, same uniforms: the integer rule's (tau, Y) equals tt/spec2_verify.py's on (almost) every round; the rare
    differences sit on a rounding boundary of the stop / accept test."""
    gen = torch.Generator().manual_seed(77 + g + 10 * rule)
    same, tot = 0, 0
    for seed in range(60):
        toy = Toy(seed, V=6, sigma=1.2, scale=1.5, T=1.0, top_p=0.95 if seed % 2 else 1.0)
        for _ in range(10):
            _, dbg, P, Q, X, par = run_round(toy, [toy.tok[0]], g, rule, gen)
            if dbg["mode"] != S.MODE_RULE:
                continue
            # the inverse-CDF walks of both sides must visit the residual's support in the same order: P_tau's candidate order first
            first = P[dbg["tau"]][0]
            vocab = first + sorted(({t for lw in P + Q for t in lw[0]} | set(X)) - set(first))
            Pd = S.dense(P, vocab).unsqueeze(0)
            Qd = S.dense(Q, vocab).unsqueeze(0)
            Xi = torch.tensor([[vocab.index(x) for x in X[1:]]])
            u = lambda k: torch.tensor([[par[k] / S.Q24]], dtype=torch.float64)  # noqa: E731
            ures = torch.tensor([par[S.P_URES] / S.Q24], dtype=torch.float64)
            if rule == S.RULE_BLOCK:
                eta = torch.cat([u(S.P_ETA + i) for i in range(g + 1)], dim=1)
                tau, Y = R.verify_block(Pd, Qd, Xi, eta, ures)
            else:
                ua = torch.cat([u(S.P_ETA + j + 1) for j in range(g)], dim=1)
                tau, Y = R.verify_token(Pd, Qd, Xi, ua, ures)
            tot += 1
            same += int(int(tau) == dbg["tau"] and vocab[int(Y)] == dbg["Y"])
    assert tot > 400
    assert same / tot >= 0.995, (same, tot)


def _joint_test(toy, g, rule, trials, seed):
    """Chi-square of the emitted 2-token law against the target joint P(x1) P(x2 | x1) (a round that emits one token is extended by a
    target draw, as the next round would)."""
    gen = torch.Generator().manual_seed(seed)
    start = [toy.tok[0]]
    cnt = {}
    for _ in range(trials):
        out, *_ = run_round(toy, start, g, rule, gen)
        if len(out) < 2:
            pl = toy.p_law(start + out)
            out = out + [pl[0][S.draw(pl[1], int(torch.randint(0, S.Q24, (1,), generator=gen)))]]
        k = tuple(out[:2])
        cnt[k] = cnt.get(k, 0) + 1
    exp = {}
    p0 = toy.p_law(start)
    for a, wa in zip(*p0):
        p1 = toy.p_law(start + [a])
        for b, wb in zip(*p1):
            exp[(a, b)] = (wa / S.Q24) * (wb / S.Q24) * trials
    keys = [k for k in exp if exp[k] >= 5]
    chi = sum((cnt.get(k, 0) - exp[k]) ** 2 / exp[k] for k in keys)
    rest_o = trials - sum(cnt.get(k, 0) for k in keys)
    rest_e = trials - sum(exp[k] for k in keys)
    if rest_e >= 5:
        chi += (rest_o - rest_e) ** 2 / rest_e
    df = len(keys) - (0 if rest_e >= 5 else 1)
    return chi, df


@pytest.mark.parametrize("rule", [S.RULE_BLOCK, S.RULE_TOKEN])
def test_emitted_law_chi_square(rule):
    from scipy.stats import chi2

    ps = []
    for seed, (g, pm) in enumerate([(3, False), (5, False), (3, True)]):
        toy = Toy(100 + seed, V=4, sigma=1.5, scale=1.2, T=1.0, top_p=1.0, pointmass=pm)
        chi, df = _joint_test(toy, g, rule, 6000, 900 + seed + 10 * rule)
        ps.append(float(chi2.sf(chi, df)))
    assert min(ps) > 1e-3, ps


def test_match_and_greedy_modes():
    toy = Toy(5, V=6)
    X = [toy.tok[0], toy.tok[1], toy.tok[2], toy.tok[3]]
    P = [toy.p_law(X[: j + 1]) for j in range(4)]
    par = par_row(mode=S.MODE_GREEDY, n=4)
    a, d = S.verify_user(par, P, [], X, [11, 12, 13, 14], [], 4)
    assert a == [11, 12, 13, 14] and d["mode"] == 0
    uni = {S.P_V + j: 1234567 * (j + 1) for j in range(4)}
    par = par_row(mode=S.MODE_MATCH, uni=uni, n=4)
    a, d = S.verify_user(par, P, [], X, [0] * 4, [], 4)
    assert a == [P[j][0][S.draw(P[j][1], uni[S.P_V + j])] for j in range(4)] and d["mode"] == 1
    # rule with a draft that is not the store's token -> match fallback
    Q = [toy.q_law(X[: j + 1]) for j in range(3)]
    par = par_row(mode=S.MODE_RULE, g=3, uni=uni, n=4)
    a2, d2 = S.verify_user(par, P, Q, X, [0] * 4, [X[1], X[2] + 1, X[3]], 4)
    assert d2["mode"] == 1 and d2["why"] == 1 and a2 == a
    # a user with one row (k = 0 in a ragged block): match
    a3, d3 = S.verify_user(par_row(mode=S.MODE_RULE, g=3, uni=uni, n=1), P[:1], [], X[:1], [0], [], 1)
    assert d3["mode"] == 1 and len(a3) == 1


def test_draw_step_store_row():
    vals, ids = cands({5: 2.0, 16160 * 3 + 7: 1.5, 16160 * 7 + 9: 0.5}, seed=3)
    par = par_row(draft=1, uni={S.P_DQ + 2: S.Q24 - 1})
    t, row = S.draw_step(par, vals, ids, 999, 2)
    lw = S.store_law(row)
    assert sum(lw[1]) == S.Q24 and row[S.ST_TOK] == t and t == lw[0][S.draw(lw[1], S.Q24 - 1)]
    t0, row0 = S.draw_step(par_row(draft=0), vals, ids, 999, 2)
    assert t0 == 999 and row0 is None


def test_pack_params_and_uniforms():
    B, n = 8, 4
    gens = [torch.Generator().manual_seed(i) for i in range(B)]
    uni = S.draw_uniforms(gens, B, n)
    again = S.draw_uniforms([torch.Generator().manual_seed(i) for i in range(B)], B, n)
    assert torch.equal(uni, again) and int(uni.max()) < S.Q24 and int(uni.min()) >= 0
    par = S.pack_params(B, n, [2] * B, [65536] * B, [S.Q24] * B, [32] * B, [3] * B, [1] * B, S.RULE_BLOCK, uni, U=2)
    assert par[:, S.P_ROW0].tolist() == [0, 4] * 4 and par[:, S.P_NROW].tolist() == [n] * B
    assert torch.equal(par[:, S.P_V : S.P_V + n], uni[:, :n])
    assert torch.equal(par[:, S.P_ETA + 1 : S.P_ETA + n], uni[:, n : 2 * n - 1])
    assert torch.equal(par[:, S.P_DQ : S.P_DQ + 5], uni[:, 2 * n :])
    assert int(par.max()) < 2**31


# ---- the device programs' arithmetic compiled for the host (draft_kernels/s2_common.hpp) against this reference ----------------------------

HARNESS = r"""
#include <cstdio>
#include <cstdint>
#include "s2_common.hpp"
static uint16_t cv[8 * 1024];
static uint16_t ci[8 * 1024];
static uint32_t rd() { unsigned long long x; if (scanf("%llu", &x) != 1) return 0; return (uint32_t)x; }
int main() {
    char kind[4];
    while (scanf("%3s", kind) == 1) {
        for (int i = 0; i < 8 * 1024; ++i) cv[i] = (uint16_t)rd();
        for (int i = 0; i < 8 * 1024; ++i) ci[i] = (uint16_t)rd();
        uint32_t par[64];
        for (int i = 0; i < 64; ++i) par[i] = rd();
        if (kind[0] == 'V') {
            uint32_t r0 = rd(), nr = rd(), xt[6], bs[6], strow[5][80];
            for (uint32_t j = 0; j < nr; ++j) xt[j] = rd();
            for (uint32_t j = 0; j < nr; ++j) bs[j] = rd();
            for (int j = 0; j < 5; ++j) for (int i = 0; i < 80; ++i) strow[j][i] = rd();
            const uint32_t* st[5] = {strow[0], strow[1], strow[2], strow[3], strow[4]};
            static s2::Law P[6];
            uint32_t rr[32], out[16 * 6], dbg[16];
            s2::verify_user<2>(par, cv, reinterpret_cast<const uint8_t*>(ci), r0, nr, xt, bs, st, P, rr, out, dbg);
            for (uint32_t j = 0; j < nr; ++j) printf("%u ", out[16 * j]);
            for (int i = 0; i < 7; ++i) printf("%u ", dbg[i]);
            printf("\n");
        } else {
            uint32_t row = rd(), step = rd();
            s2::Law L;
            s2::make_law<2>(cv, reinterpret_cast<const uint8_t*>(ci), row, par[s2::P_INVT], par[s2::P_TOPP], par[s2::P_TOPK], L);
            const uint32_t t = L.id[s2::draw(L.w, L.k, par[s2::P_DQ + step])];
            printf("%u %u", t, L.k);
            for (uint32_t i = 0; i < L.k; ++i) printf(" %u %u", L.id[i], L.w[i]);
            printf("\n");
        }
    }
    return 0;
}
"""


def _tiles(rows):
    """rows: per row (vals [8][32], ids [8][32]) -> flat bf16 / id tile buffers [8 * 1024] (row r of tile c = candidates of column c)."""
    cvb, cib = [0] * (8 * 1024), [0] * (8 * 1024)
    for r, (vals, ids) in enumerate(rows):
        for c in range(S.NCOL):
            for j in range(S.KC):
                el = ((r >> 4) << 9) + ((j >> 4) << 8) + ((r & 15) << 4) + (j & 15)
                cvb[c * 1024 + el], cib[c * 1024 + el] = vals[c][j], ids[c][j]
    return cvb, cib


def test_kernel_arithmetic_host(tmp_path):
    import shutil
    import subprocess

    cxx = shutil.which("g++")
    if cxx is None:
        pytest.skip("no g++")
    src = tmp_path / "h.cpp"
    src.write_text(HARNESS)
    exe = tmp_path / "h"
    subprocess.run([cxx, "-O2", "-std=c++17", f"-I{KDIR}", str(src), "-o", str(exe)], check=True)
    gen = torch.Generator().manual_seed(5)
    lines, expect = [], []
    for case in range(400):
        n = 4 if case % 2 else 6
        nsup = int(torch.randint(3, 40, (1,), generator=gen))
        tok = torch.randperm(S.NCOL * S.SHARD, generator=gen)[:nsup].tolist()
        rows = []
        for r in range(n):
            lg = (torch.randn(nsup, generator=gen) * 2).tolist()
            rows.append(cands(dict(zip(tok, lg)), seed=case * 10 + r))
        cvb, cib = _tiles(rows)
        uni = {
            k: int(torch.randint(0, S.Q24, (1,), generator=gen))
            for k in list(range(S.P_ETA, S.P_ETA + 6))
            + [S.P_URES]
            + list(range(S.P_V, S.P_V + 6))
            + list(range(S.P_DQ, S.P_DQ + 5))
        }
        mode = [S.MODE_RULE, S.MODE_RULE, S.MODE_MATCH, S.MODE_GREEDY][case % 4]
        par = par_row(
            invT=1.0 / float(torch.empty(1).uniform_(0.5, 1.5, generator=gen)),
            top_p=[1.0, 0.95, 0.8][case % 3],
            top_k=[32, 20, 32, 5][case % 4],
            mode=mode,
            g=int(torch.randint(1, n, (1,), generator=gen)),
            rule=S.RULE_TOKEN if case % 8 >= 4 else S.RULE_BLOCK,
            uni=uni,
            n=n,
        )
        # drafter laws: draws from laws of nearby logits; the drafts are those draws (a few rounds carry a foreign draft)
        st, qtok = [], []
        for j in range(5):
            lg = (torch.randn(nsup, generator=gen) * 2).tolist()
            t, row = S.draw_step(par, *cands(dict(zip(tok, lg)), seed=case * 10 + 7 + j), 0, j)
            st.append(row)
            qtok.append(t)
        xs = [tok[0]] + qtok[: n - 1]
        if case % 16 == 3:
            xs[2] = (xs[2] + 1) % (S.NCOL * S.SHARD)
        bs = torch.randint(0, S.NCOL * S.SHARD, (n,), generator=gen).tolist()
        P = [S.law(*rows[j], par[S.P_INVT], par[S.P_TOPP], par[S.P_TOPK]) for j in range(n)]
        a, d = S.verify_user(par, P, [S.store_law(x) for x in st], xs, bs, qtok, n)
        expect.append(a + [d["mode"], d["tau"], d["Y"], d["g"], d["rs"], d["wg"], d["why"]])
        lines.append("V " + " ".join(map(str, cvb + cib + par + [0, n] + xs + bs + [v for row in st for v in row])))
        # one draft step of row 1's candidates
        t_ref, row_ref = S.draw_step(par, *rows[1], 0, case % 5)
        lw = S.store_law(row_ref)
        expect.append([t_ref, len(lw[0])] + [v for pair in zip(*lw) for v in pair])
        lines.append("D " + " ".join(map(str, cvb + cib + par + [1, case % 5])))
    got = subprocess.run(
        [str(exe)], input="\n".join(lines) + "\n", capture_output=True, text=True, check=True
    ).stdout.split("\n")
    bad = [i for i, e in enumerate(expect) if [int(x) for x in got[i].split()] != e]
    assert not bad, (len(bad), bad[:5], got[bad[0]] if bad else None, expect[bad[0]] if bad else None)
