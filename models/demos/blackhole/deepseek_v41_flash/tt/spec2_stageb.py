# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

"""Stage B of spec2 (DSV41_SPEC2_SAMPLED=1): sampled drafts plus token / block verification for sampled rows, host side and the integer
arithmetic of the two device programs (draft_kernels/s2_verify.cpp, draft_kernels/s2_draw.cpp) as pure Python (the CPU reference the
device programs must equal bit for bit).

Laws. A law is built from the 8 vocab columns' top-32 candidates (bf16 values sorted descending, column-local ids): an 8-way merge keeps the
first K = min(top_k, 32) (ties: the lower column first), the weights are exp(-(v_0 - v_i) / T) in fixed point (Q16 differences, the scaled gap
in Q24, a 2^-x table product in Q30), the nucleus keeps the prefix whose mass before the candidate is below top_p, and the kept weights are normalized to integers
that sum to exactly 2^24. A draw with a 24-bit uniform u takes the first candidate whose cumulative weight exceeds u, so P(i) = W_i / 2^24
exactly: the drafter's q and the target's p used by the verifier are the very numbers the draws used.

Verification (per user, g drafts): the rules of tt/spec2_verify.py in integers. Probabilities are Q24 integers; block weights
w_i = min(floor(w_{i-1} pX / qX), 2^24); residuals r_i(x) = max(floor(w_i P_i(x) / 2^24) - Q_i(x), 0); the stop test eta_i <= h_i is the exact
integer comparison eta (|r| + 2^24 - w) < |r| 2^24. Rounding moves a law by at most ~2^-24 per token.
The emitted row tokens a_j (what the accept step compares with the drafts): X_{j+1} for j < tau, Y at tau, and a fresh target draw from P_j for
j > tau, so the stock accept step (leading run of a_j == X_{j+1}) gives m = tau, unless Y equals X_{tau+1}; the run then continues as the match
rule over target draws, which emits target samples and keeps the law.
"""

import os

import torch

NCOL = 8  # vocab columns of the mesh (8 devices per mesh row)
SHARD = 16160  # vocab entries per column (129280 / 8)
KC = 32  # candidates per column / per law
Q24 = 1 << 24
LOG2E_Q30 = 1549082005  # round(log2(e) * 2^30)
LN2_Q30 = 744261118  # round(ln(2) * 2^30)
EXP_CUT_Q24 = 23 << 24  # scaled logit gaps beyond 23 nats weigh less than 2^-33 of the top candidate: weight 0
Y_CUT_Q24 = 31 << 24

# per-user parameter row (uint32 words), uploaded once per sampled round
PAR_W = 64
P_MODE, P_INVT, P_TOPP, P_TOPK, P_G, P_DRAFT, P_RULE = 0, 1, 2, 3, 4, 5, 6
P_ROW0, P_NROW = (
    7,
    15,
)  # the user's verify rows r0 .. r0 + nr - 1 in its mesh row (u n / n for a uniform block; any span of a ragged block)
P_ETA = 8  # eta_0..eta_5 (block: stop tests; token: u_acc of draft j at P_ETA + j + 1)
P_URES = 14
P_V = 16  # v_0..v_5: fresh target draws of rows after tau (and of every row in the match mode)
P_DQ = 24  # drafter uniforms of the 5 draft steps
MODE_GREEDY, MODE_MATCH, MODE_RULE = 0, 1, 2
RULE_BLOCK, RULE_TOKEN = 0, 1

# per-(user, draft step) law store row (uint32 words): ids, weights, drawn token, support size
ST_W = 80
ST_IDS, ST_WTS, ST_TOK, ST_K = 0, 32, 64, 65
DBG_W = 16  # verify debug row: mode used, tau, Y, g, |r_tau|, w_g, reason


def sampled_on():
    return os.environ.get("DSV41_SPEC2_SAMPLED", "0") == "1"


def rule_from_env():
    r = os.environ.get("DSV41_SPEC2_RULE", "block").strip().lower()
    if r not in ("block", "token"):
        raise ValueError(f"DSV41_SPEC2_RULE={r!r}: block or token")
    return RULE_TOKEN if r == "token" else RULE_BLOCK


def exp_tables():
    """T1[k] = round(2^30 * 2^(-k/256)), T2[k] = round(2^30 * 2^(-k/65536)), k < 256 (the device programs carry the same literals)."""
    t1 = [int(round((1 << 30) * 2.0 ** (-k / 256.0))) for k in range(256)]
    t2 = [int(round((1 << 30) * 2.0 ** (-k / 65536.0))) for k in range(256)]
    return t1, t2


T1, T2 = exp_tables()


def bf16_key(b):
    """Unsigned key with the order of the bf16 values (bits b)."""
    b &= 0xFFFF
    return (~b) & 0xFFFF if b & 0x8000 else b | 0x8000


def bf16_q16(b):
    """bf16 bits -> signed Q16 integer (truncated; |x| >= 2^15 saturates; zero / subnormal -> 0)."""
    b &= 0xFFFF
    e = (b >> 7) & 0xFF
    if e == 0:
        return 0
    if e == 0xFF:
        mag = 0x7FFFFFFF
    else:
        mant = 128 | (b & 0x7F)
        sh = e - 118
        if sh >= 0:
            mag = 0x7FFFFFFF if sh > 22 else mant << sh
        else:
            mag = mant >> (-sh) if -sh < 32 else 0
    return -mag if b & 0x8000 else mag


def exp_q30(s_q24):
    """2^30 * exp(-s), s >= 0 in Q24 (0 beyond EXP_CUT_Q24): 2^-y with y = s log2(e), the fraction of y as three 8-bit pieces (two tables, and
    1 - x ln 2 for the last piece, whose second-order term is below 2^-33)."""
    if s_q24 >= EXP_CUT_Q24:
        return 0
    y = (s_q24 * LOG2E_Q30) >> 30
    if y >= Y_CUT_Q24:
        return 0
    ip, f = y >> 24, y & 0xFFFFFF
    m = (T1[f >> 16] * T2[(f >> 8) & 0xFF]) >> 30
    m = (m * ((1 << 30) - (((f & 0xFF) * LN2_Q30) >> 24))) >> 30
    return m >> ip


def merge_top(vals, ids, k):
    """vals / ids: NCOL lists of KC (bf16 bits, column-local ids), each sorted descending -> [(bf16 bits, global id)] of the first k."""
    heads = [0] * NCOL
    out = []
    for _ in range(k):
        best, bk = -1, -1
        for c in range(NCOL):
            h = heads[c]
            if h < KC:
                kk = bf16_key(vals[c][h])
                if kk > bk:
                    best, bk = c, kk
        out.append((vals[best][heads[best]], best * SHARD + int(ids[best][heads[best]])))
        heads[best] += 1
    return out


def law(vals, ids, invT_q16, topp_q24, topk):
    """-> (ids [K], weights [K]) with sum(weights) == 2^24 (zero weights may remain at the tail)."""
    k = int(topk) if 1 <= int(topk) <= KC else KC
    cand = merge_top(vals, ids, k)
    v0 = bf16_q16(cand[0][0])
    e = []
    for b, _ in cand:
        d = v0 - bf16_q16(b)
        e.append(exp_q30((d * invT_q16) >> 8))
    tot = sum(e)
    tp = max(1, min(int(topp_q24), Q24))
    kept, cum = 0, 0
    for x in e:
        if (cum << 24) < tp * tot:
            kept += 1
            cum += x
        else:
            break
    if tp >= Q24:
        kept, cum = len(e), tot
    recip = (1 << 62) // cum
    w = [(e[i] * recip) >> 38 for i in range(kept)]
    w[0] += Q24 - sum(w)
    return [c[1] for c in cand[:kept]], w


def draw(w, u24):
    c = 0
    for i, x in enumerate(w):
        c += x
        if u24 < c:
            return i
    return len(w) - 1


def weight_of(lw, tok):
    ids, w = lw
    for i, t in enumerate(ids):
        if t == tok:
            return w[i]
    return 0


def _residual(P, Q, w_q24, token_rule):
    """Residual weights over P's support: token rule max(P - Q, 0); block rule max(floor(w P / 2^24) - Q, 0)."""
    out = []
    for t, p in zip(*P):
        q = weight_of(Q, t)
        pv = p if token_rule else (w_q24 * p) >> 24
        out.append(max(pv - q, 0))
    return out


def _draw_residual(P, r, u24):
    rs = sum(r)
    if rs == 0:
        return P[0][draw(P[1], u24)]
    tgt = (u24 * rs) >> 24
    c = 0
    for i, x in enumerate(r):
        c += x
        if tgt < c:
            return P[0][i]
    return P[0][len(r) - 1]


def verify_user(par, P, Q, X, base, qtok, n):
    """One user's rows. par: the user's parameter row; P: n target laws (rows 0..n-1; any for greedy); Q: g drafter laws of the store;
    X: the round's tokens [n] (X[0] = t, X[j+1] = draft j); base: the greedy argmax tokens [n]; qtok: the store's drawn tokens [g].
    -> (a [n] tokens for the accept step, dbg dict)."""
    mode = par[P_MODE]
    dbg = dict(mode=mode, tau=0, Y=0, g=0, rs=0, wg=0, why=0)
    if mode == MODE_GREEDY:
        return list(base[:n]), dbg
    vdraw = lambda j: P[j][0][draw(P[j][1], par[P_V + j])]  # noqa: E731
    if mode == MODE_RULE and n < 2:
        mode = MODE_MATCH
    if mode == MODE_RULE:
        g = max(1, min(int(par[P_G]), n - 1))
        dbg["g"] = g
        pX = [weight_of(P[j], X[j + 1]) for j in range(g)]
        qX = [weight_of(Q[j], X[j + 1]) for j in range(g)]
        if any(int(qtok[j]) != int(X[j + 1]) for j in range(g)):
            mode, dbg["why"] = MODE_MATCH, 1
        elif any(q == 0 for q in qX):
            mode, dbg["why"] = MODE_MATCH, 2
    if mode == MODE_MATCH:
        dbg["mode"] = MODE_MATCH
        return [vdraw(j) for j in range(n)], dbg
    token_rule = par[P_RULE] == RULE_TOKEN
    if token_rule:
        tau = 0
        while tau < g and par[P_ETA + tau + 1] * qX[tau] < (pX[tau] << 24):
            tau += 1
        wt = Q24
    else:
        w = [Q24]
        for i in range(1, g + 1):
            w.append(min((w[i - 1] * pX[i - 1]) // qX[i - 1], Q24))
        tau = 0
        for i in range(1, g):
            r = _residual(P[i], Q[i], w[i], False)
            rs = sum(r)
            if par[P_ETA + i] * (rs + Q24 - w[i]) < (rs << 24):
                tau = i
        if par[P_ETA + g] < w[g]:
            tau = g
        wt = w[tau]
        dbg["wg"] = w[g]
    if tau == g:
        Y = P[g][0][draw(P[g][1], par[P_URES])]
    else:
        r = _residual(P[tau], Q[tau], wt, token_rule)
        dbg["rs"] = sum(r)
        Y = _draw_residual(P[tau], r, par[P_URES])
    dbg.update(tau=tau, Y=Y)
    a = [int(X[j + 1]) for j in range(tau)] + [Y] + [vdraw(j) for j in range(tau + 1, n)]
    return a, dbg


def draw_step(par, cv, ci, gtok, step):
    """One drafter step for one user: -> (token, store row or None). cv / ci: the user's gathered candidates (NCOL lists of KC)."""
    if par[P_DRAFT] == 0:
        return int(gtok), None
    ids, w = law(cv, ci, par[P_INVT], par[P_TOPP], par[P_TOPK])
    t = ids[draw(w, par[P_DQ + step])]
    row = [0] * ST_W
    row[ST_IDS : ST_IDS + len(ids)] = ids
    row[ST_WTS : ST_WTS + len(w)] = w
    row[ST_TOK], row[ST_K] = t, len(ids)
    return t, row


def store_law(row):
    k = int(row[ST_K])
    return [int(x) for x in row[ST_IDS : ST_IDS + k]], [int(x) for x in row[ST_WTS : ST_WTS + k]]


# ---- host side: parameters of one round -----------------------------------------------------------------------------------------------------------


def q16_invT(temperature):
    t = float(temperature)
    return min(int(round(65536.0 / max(t, 1e-6))), (1 << 31) - 1) if t > 0 else 65536


def q24_topp(top_p):
    p = 1.0 if top_p is None else float(top_p)
    return Q24 if p >= 1.0 else max(1, int(round(p * Q24)))


def u24(x):
    """torch.rand floats are k / 2^24: their 24-bit integers, exactly."""
    return (x.double() * Q24).floor().clamp(0, Q24 - 1).long()


def draw_uniforms(gens, B, n):
    """Per runner row (user) the uniforms of one round, in one fixed order per generator call: v_0..v_{n-1}, eta_1..eta_{n-1}, u_res,
    dq_0..dq_4 -> long [B, 2n + 5] (24-bit integers). ``gens``: one generator per row or one shared."""
    m = 2 * n + 5
    out = torch.empty(B, m, dtype=torch.long)
    if isinstance(gens, (list, tuple)):
        groups = {}
        for i in range(B):
            groups.setdefault(id(gens[i]), (gens[i], []))[1].append(i)
        for g, idx in groups.values():
            out[torch.tensor(idx)] = u24(torch.rand(len(idx), m, generator=g))
    else:
        out[:] = u24(torch.rand(B, m, generator=gens))
    return out


def pack_params(B, n, mode, invT_q16, topp_q24, topk, g, draft, rule, uni, U=None, row0=None, nrow=None):
    """[B, PAR_W] int64 rows (uint32 values). mode / invT_q16 / topp_q24 / topk / g / draft: [B] ints; uni: draw_uniforms(...) [B, 2n + 5]
    (n = the most rows of a user). Rows of user b: ``row0`` / ``nrow`` [B] (mesh-row local), default (b % U) n / n (a uniform block).
    """
    par = torch.zeros(B, PAR_W, dtype=torch.long)
    if row0 is None:
        row0 = (torch.arange(B) % int(U if U is not None else B)) * n
    par[:, P_ROW0] = torch.as_tensor(row0, dtype=torch.long)
    par[:, P_NROW] = torch.as_tensor(n if nrow is None else nrow, dtype=torch.long)
    par[:, P_MODE] = torch.as_tensor(mode, dtype=torch.long)
    par[:, P_INVT] = torch.as_tensor(invT_q16, dtype=torch.long)
    par[:, P_TOPP] = torch.as_tensor(topp_q24, dtype=torch.long)
    par[:, P_TOPK] = torch.as_tensor(topk, dtype=torch.long)
    par[:, P_G] = torch.as_tensor(g, dtype=torch.long)
    par[:, P_DRAFT] = torch.as_tensor(draft, dtype=torch.long)
    par[:, P_RULE] = int(rule)
    par[:, P_V : P_V + n] = uni[:, :n]
    par[:, P_ETA + 1 : P_ETA + n] = uni[:, n : 2 * n - 1]
    par[:, P_URES] = uni[:, 2 * n - 1]
    par[:, P_DQ : P_DQ + 5] = uni[:, 2 * n : 2 * n + 5]
    return par


# ---- float view of the integer laws (tests: the same rule in tt/spec2_verify.py) ----------------------------------------------------------------


def dense(lws, vocab_ids):
    """Laws [(ids, weights)] -> float64 [len(lws), len(vocab_ids)] probabilities over the given id list (weight / 2^24)."""
    pos = {t: i for i, t in enumerate(vocab_ids)}
    out = torch.zeros(len(lws), len(vocab_ids), dtype=torch.float64)
    for r, (ids, w) in enumerate(lws):
        for t, x in zip(ids, w):
            out[r, pos[t]] += x / Q24
    return out
