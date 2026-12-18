// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0

// spec2 Stage B (DSV41_SPEC2_SAMPLED): integer laws over the 8 columns' top-32 candidates, 24-bit draws and the token /
// block rules. Bit for bit the arithmetic of tt/spec2_stageb.py (law, draw, verify_user, draw_step); keep the two in
// step. Candidates: bf16 values / column-local ids of an all-gathered [R, 256] TILE pair (column c = tile c, sorted
// descending by ttnn.topk).
#pragma once
#include <stdint.h>

namespace s2 {

constexpr uint32_t NCOL = 8, KC = 32, SHARD = 16160;
constexpr uint32_t Q24 = 1u << 24;
constexpr uint64_t LOG2E_Q30 = 1549082005ull;
constexpr uint64_t LN2_Q30 = 744261118ull;
constexpr uint64_t EXP_CUT_Q24 = 23ull << 24, Y_CUT_Q24 = 31ull << 24;
constexpr uint32_t PAR_W = 64, P_MODE = 0, P_INVT = 1, P_TOPP = 2, P_TOPK = 3, P_G = 4, P_DRAFT = 5, P_RULE = 6,
                   P_ROW0 = 7, P_ETA = 8, P_URES = 14, P_NROW = 15, P_V = 16, P_DQ = 24;
constexpr uint32_t ST_W = 80, ST_IDS = 0, ST_WTS = 32, ST_TOK = 64, ST_K = 65;
constexpr uint32_t DBG_W = 16;

#include "s2_tables.hpp"

struct Law {
    uint32_t k;
    uint32_t id[KC];
    uint32_t w[KC];
};

// element (r, c) of a 32x32 tile (faces of 16x16, row-major inside a face)
inline uint32_t tile_el(uint32_t r, uint32_t c) {
    return ((r >> 4) << 9) + ((c >> 4) << 8) + ((r & 15) << 4) + (c & 15);
}

inline uint32_t bf16_key(uint32_t b) { return (b & 0x8000u) ? ((~b) & 0xFFFFu) : (b | 0x8000u); }

inline int32_t bf16_q16(uint32_t b) {
    const uint32_t e = (b >> 7) & 0xFFu;
    if (e == 0) {
        return 0;
    }
    uint32_t mag;
    if (e == 0xFFu) {
        mag = 0x7FFFFFFFu;
    } else {
        const uint32_t mant = 128u | (b & 0x7Fu);
        const int32_t sh = (int32_t)e - 118;
        if (sh >= 0) {
            mag = sh > 22 ? 0x7FFFFFFFu : (mant << sh);
        } else {
            mag = (-sh) < 32 ? (mant >> (-sh)) : 0u;
        }
    }
    return (b & 0x8000u) ? -(int32_t)mag : (int32_t)mag;
}

// n / d for d > 0 (shift-subtract: no 64-bit division helper needed)
inline uint64_t udiv64(uint64_t n, uint64_t d) {
    if (d == 0) {
        return ~0ull;
    }
    uint64_t q = 0, r = 0;
    for (int i = 63; i >= 0; --i) {
        r = (r << 1) | ((n >> i) & 1ull);
        if (r >= d) {
            r -= d;
            q |= 1ull << i;
        }
    }
    return q;
}

// 2^30 exp(-s), s in Q24: 2^-y, y = s log2(e), fraction as three 8-bit pieces (two tables, 1 - x ln 2 for the last)
inline uint32_t exp_q30(uint64_t s) {
    if (s >= EXP_CUT_Q24) {
        return 0;
    }
    const uint64_t y = (s * LOG2E_Q30) >> 30;
    if (y >= Y_CUT_Q24) {
        return 0;
    }
    const uint32_t ip = (uint32_t)(y >> 24), f = (uint32_t)(y & 0xFFFFFFu);
    uint64_t m = ((uint64_t)S2_T1[f >> 16] * (uint64_t)S2_T2[(f >> 8) & 0xFFu]) >> 30;
    m = (m * ((1ull << 30) - (((uint64_t)(f & 0xFFu) * LN2_Q30) >> 24))) >> 30;
    return (uint32_t)(m >> ip);
}

// law over the 8 columns' candidates: val(c, h) = bf16 bits, lid(c, h) = column-local id of candidate h of column c
// (each column sorted descending)
template <typename FV, typename FI>
inline void make_law_g(FV val, FI lid, uint32_t invT, uint32_t topp, uint32_t topk, Law& L) {
    const uint32_t k = (topk >= 1 && topk <= KC) ? topk : KC;
    uint32_t heads[NCOL] = {0, 0, 0, 0, 0, 0, 0, 0};
    int32_t hk[NCOL];  // key of each column's head (-1: exhausted), recomputed only for the column that advanced
    for (uint32_t c = 0; c < NCOL; ++c) {
        heads[c] = 0;
        hk[c] = (int32_t)bf16_key(val(c, 0));
    }
    int32_t v0 = 0;
    uint32_t e[KC] = {};
    uint64_t tot = 0;
    for (uint32_t i = 0; i < k; ++i) {
        int32_t best = -1;
        int32_t bk = -1;
        for (uint32_t c = 0; c < NCOL; ++c) {
            if (hk[c] > bk) {
                best = (int32_t)c;
                bk = hk[c];
            }
        }
        const uint32_t c = (uint32_t)best;
        const uint32_t b = val(c, heads[c]);
        L.id[i] = c * SHARD + lid(c, heads[c]);
        heads[c] += 1;
        hk[c] = heads[c] < KC ? (int32_t)bf16_key(val(c, heads[c])) : -1;
        const int32_t v = bf16_q16(b);
        if (i == 0) {
            v0 = v;
        }
        const uint64_t d = (uint64_t)((int64_t)v0 - (int64_t)v);
        e[i] = exp_q30((d * (uint64_t)invT) >> 8);
        tot += e[i];
    }
    const uint64_t tp = topp < 1 ? 1 : (topp > Q24 ? Q24 : topp);
    uint32_t kept = 0;
    uint64_t cum = 0;
    if (tp >= Q24) {
        kept = k;
        cum = tot;
    } else {
        for (uint32_t i = 0; i < k; ++i) {
            if ((cum << 24) < tp * tot) {
                kept += 1;
                cum += e[i];
            } else {
                break;
            }
        }
    }
    const uint64_t recip = udiv64(1ull << 62, cum);
    uint32_t sum = 0;
    for (uint32_t i = 0; i < kept; ++i) {
        L.w[i] = (uint32_t)(((uint64_t)e[i] * recip) >> 38);
        sum += L.w[i];
    }
    L.w[0] += Q24 - sum;
    L.k = kept;
}

// law of candidate row r: cv (bf16) / ci (IB-byte ids) are the 8 staged tiles of the gathered pair
template <uint32_t IB>
inline void make_law(
    const uint16_t* cv, const uint8_t* ci, uint32_t r, uint32_t invT, uint32_t topp, uint32_t topk, Law& L) {
    make_law_g(
        [&](uint32_t c, uint32_t h) -> uint32_t { return cv[c * 1024 + tile_el(r, h)]; },
        [&](uint32_t c, uint32_t h) -> uint32_t {
            const uint32_t el = c * 1024 + tile_el(r, h);
            return IB == 2 ? (uint32_t)reinterpret_cast<const uint16_t*>(ci)[el]
                           : reinterpret_cast<const uint32_t*>(ci)[el];
        },
        invT,
        topp,
        topk,
        L);
}

inline uint32_t draw(const uint32_t* w, uint32_t k, uint32_t u) {
    uint32_t c = 0;
    for (uint32_t i = 0; i < k; ++i) {
        c += w[i];
        if (u < c) {
            return i;
        }
    }
    return k - 1;
}

inline uint32_t weight_of(const uint32_t* ids, const uint32_t* w, uint32_t k, uint32_t tok) {
    for (uint32_t i = 0; i < k; ++i) {
        if (ids[i] == tok) {
            return w[i];
        }
    }
    return 0;
}

// residual over P's support into r[]; returns |r|. token rule: max(P - Q, 0); block: max(floor(wq P / 2^24) - Q, 0)
inline uint32_t residual(
    const Law& P, const uint32_t* qid, const uint32_t* qw, uint32_t qk, uint32_t wq, bool token_rule, uint32_t* r) {
    uint32_t rs = 0;
    for (uint32_t i = 0; i < P.k; ++i) {
        const uint32_t q = weight_of(qid, qw, qk, P.id[i]);
        const uint32_t pv = token_rule ? P.w[i] : (uint32_t)(((uint64_t)wq * P.w[i]) >> 24);
        r[i] = pv > q ? pv - q : 0;
        rs += r[i];
    }
    return rs;
}

inline uint32_t draw_residual(const Law& P, const uint32_t* r, uint32_t rs, uint32_t u) {
    if (rs == 0) {
        return P.id[draw(P.w, P.k, u)];
    }
    const uint32_t tgt = (uint32_t)(((uint64_t)u * rs) >> 24);
    uint32_t c = 0;
    for (uint32_t i = 0; i < P.k; ++i) {
        c += r[i];
        if (tgt < c) {
            return P.id[i];
        }
    }
    return P.id[P.k - 1];
}

// One user's verify (s2_verify.cpp; tt/spec2_stageb.verify_user). par: the user's parameter row; cv / ci: staged
// candidate tiles; rows r0 .. r0 + nr - 1 of them are the user's; xt[j] / bs[j]: the round's token / the greedy token
// of row j; st[j]: store row of draft step j (read for j < g when the mode is 2); P: nr law slots; r: KC scratch words;
// out: row j's token at out[16 j]; dbg: DBG_W words.
template <uint32_t IB>
inline void verify_user(
    const uint32_t* par,
    const uint16_t* cv,
    const uint8_t* ci,
    uint32_t r0,
    uint32_t nr,
    const uint32_t* xt,
    const uint32_t* bs,
    const uint32_t* const* st,
    Law* P,
    uint32_t* r,
    uint32_t* out,
    uint32_t* dbg) {
    uint32_t mode = par[P_MODE];
    for (uint32_t i = 0; i < DBG_W; ++i) {
        dbg[i] = 0;
    }
    dbg[0] = mode;
    if (mode == 0) {
        for (uint32_t j = 0; j < nr; ++j) {
            out[16 * j] = bs[j];
        }
        return;
    }
    for (uint32_t j = 0; j < nr; ++j) {
        make_law<IB>(cv, ci, r0 + j, par[P_INVT], par[P_TOPP], par[P_TOPK], P[j]);
    }
    if (mode == 2 && nr < 2) {
        mode = 1;
    }
    uint32_t g = 0;
    uint32_t pX[5] = {0, 0, 0, 0, 0}, qX[5] = {0, 0, 0, 0, 0};
    if (mode == 2) {
        g = par[P_G];
        g = g < 1 ? 1 : g;
        g = g > nr - 1 ? nr - 1 : g;
        dbg[3] = g;
        for (uint32_t j = 0; j < g; ++j) {
            pX[j] = weight_of(P[j].id, P[j].w, P[j].k, xt[j + 1]);
            qX[j] = weight_of(st[j] + ST_IDS, st[j] + ST_WTS, st[j][ST_K], xt[j + 1]);
        }
        for (uint32_t j = 0; j < g && mode == 2; ++j) {
            if (st[j][ST_TOK] != xt[j + 1]) {
                mode = 1;
                dbg[6] = 1;
            }
        }
        for (uint32_t j = 0; j < g && mode == 2; ++j) {
            if (qX[j] == 0) {
                mode = 1;
                dbg[6] = 2;
            }
        }
    }
    uint32_t tau = 0;
    if (mode == 2) {
        const bool token_rule = par[P_RULE] == 1;
        uint32_t wt = Q24;
        if (token_rule) {
            while (tau < g && (uint64_t)par[P_ETA + tau + 1] * qX[tau] < ((uint64_t)pX[tau] << 24)) {
                ++tau;
            }
        } else {
            uint32_t w[6] = {0, 0, 0, 0, 0, 0};
            w[0] = Q24;
            for (uint32_t i = 1; i <= g; ++i) {
                const uint64_t q = udiv64((uint64_t)w[i - 1] * pX[i - 1], qX[i - 1]);
                w[i] = q < Q24 ? (uint32_t)q : Q24;
            }
            for (uint32_t i = 1; i < g; ++i) {
                const uint32_t rs = residual(P[i], st[i] + ST_IDS, st[i] + ST_WTS, st[i][ST_K], w[i], false, r);
                if ((uint64_t)par[P_ETA + i] * (uint64_t)(rs + Q24 - w[i]) < ((uint64_t)rs << 24)) {
                    tau = i;
                }
            }
            if (par[P_ETA + g] < w[g]) {
                tau = g;
            }
            wt = w[tau];
            dbg[5] = w[g];
        }
        uint32_t Y;
        if (tau == g) {
            Y = P[g].id[draw(P[g].w, P[g].k, par[P_URES])];
        } else {
            const uint32_t rs = residual(P[tau], st[tau] + ST_IDS, st[tau] + ST_WTS, st[tau][ST_K], wt, token_rule, r);
            dbg[4] = rs;
            Y = draw_residual(P[tau], r, rs, par[P_URES]);
        }
        dbg[1] = tau;
        dbg[2] = Y;
        for (uint32_t j = 0; j < tau; ++j) {
            out[16 * j] = xt[j + 1];
        }
        out[16 * tau] = Y;
        for (uint32_t j = tau + 1; j < nr; ++j) {
            out[16 * j] = P[j].id[draw(P[j].w, P[j].k, par[P_V + j])];
        }
    } else {
        dbg[0] = 1;
        for (uint32_t j = 0; j < nr; ++j) {
            out[16 * j] = P[j].id[draw(P[j].w, P[j].k, par[P_V + j])];
        }
    }
}

}  // namespace s2
