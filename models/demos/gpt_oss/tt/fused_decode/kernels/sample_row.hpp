// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0

// One row's temperature / top-k / top-p draw from its candidates [order key, id] (argmax_merge.cpp SAMPLE,
// lane_sample.cpp). The weights take the logits at full BF16 precision (key_q32).
#pragma once
#include <stdint.h>

#include "sample_exp2.hpp"

inline uint32_t mix32(uint32_t x) {  // lowbias32 (Wellons): a well-mixed 32-bit bijection
    x ^= x >> 16;
    x *= 0x7feb352du;
    x ^= x >> 15;
    x *= 0x846ca68bu;
    x ^= x >> 16;
    return x;
}

// signed order key (16-bit BF16 order key) -> the value in Q32 fixed point (integer only): exact for BF16 magnitudes
// 2^-24 .. 2^30 (smaller ones are cut to their Q32 bits, under 2^-32 off). The weights take each logit difference at
// the logits' own precision before the temperature scales it (a Q8 value loses the BF16 bits below 2^-8, which a
// temperature below 1 magnifies).
inline int64_t key_q32(int32_t key) {
    const uint32_t b = static_cast<uint32_t>(key < 0 ? (key ^ 0x7FFF) : key) & 0xFFFF;
    const int32_t e = (b >> 7) & 0xFF;
    if (e == 0) {
        return 0;
    }
    const int64_t m = static_cast<int64_t>((b & 0x7F) | 0x80);
    const int32_t sh = e - 102;  // value = m 2^(e - 134) = (m << (e - 102)) / 2^32
    const int64_t v = sh >= 0 ? (m << (sh > 54 ? 54 : sh)) : (sh < -8 ? 0 : (m >> -sh));
    return (b & 0x8000) ? -v : v;
}

// floor(a inv_t / 2^40): the logit difference a (Q32, >= 0) over the temperature (inv_t = 1 / T in Q16) in Q8,
// saturated to 32 bits, from widening 32 x 32 multiplies only. Equals (a_q8 inv_t) >> 16 when a = a_q8 2^24.
inline uint32_t scaled_q8(uint64_t a, uint32_t inv_t) {
    const uint64_t hi = static_cast<uint64_t>(static_cast<uint32_t>(a >> 32)) * inv_t;
    const uint64_t lo = static_cast<uint64_t>(static_cast<uint32_t>(a)) * inv_t;
    if ((a >> 32) > 0xFFFFFFFFull || (hi >> 8) > 0xFFFFFFFFull) {
        return 0xFFFFFFFFu;
    }
    const uint64_t x = (hi >> 8) + (((hi & 0xFFu) + (lo >> 32)) >> 8);  // (hi 2^32 + lo) >> 40
    return x > 0xFFFFFFFFull ? 0xFFFFFFFFu : static_cast<uint32_t>(x);
}

// One row's sampling weights: the top min(top_k, 32, n) of its n candidates [order key, id] by (key desc, id asc) into
// tkey / tid, their weights 2^((v_j - v_0) / T log2 e) in Q24 into tw, cut to the smallest prefix holding top_p of the
// mass. Returns the kept count (0: no candidate; 1: the argmax only, tw[0] = 1 << 24) and the kept total.
inline uint32_t row_tail(uint32_t m, uint32_t inv_t, uint32_t top_p, volatile tt_l1_ptr int32_t* tkey,
                         volatile tt_l1_ptr uint32_t* tid, volatile tt_l1_ptr uint32_t* tw, uint32_t& total_out,
                         tt_l1_ptr uint64_t* P);

inline uint32_t row_weights(volatile tt_l1_ptr uint32_t* cand, uint32_t n, uint32_t inv_t, uint32_t top_k,
                            uint32_t top_p, volatile tt_l1_ptr int32_t* tkey, volatile tt_l1_ptr uint32_t* tid,
                            volatile tt_l1_ptr uint32_t* tw, uint32_t& total_out, tt_l1_ptr uint64_t* P) {
    uint32_t K = top_k == 0 || top_k > 32 ? 32 : top_k;
    if (K > n) {
        K = n;
    }
    // the top K by (key desc, id asc): insertion on one packed 64-bit order word per candidate (key with the sign
    // flipped high, ~id low: a larger word ranks first), in the L1 scratch P (K words, not volatile: kept in
    // registers across the shifts), then unpacked into tkey / tid
    uint32_t m = 0;
    for (uint32_t c = 0; c < n; ++c) {
        const uint32_t id = cand[2 * c + 1];
        if (id == 0xFFFFFFFFu) {
            continue;
        }
        const uint64_t w = (static_cast<uint64_t>(cand[2 * c] ^ 0x80000000u) << 32) | static_cast<uint32_t>(~id);
        if (m == K && w <= P[K - 1]) {
            continue;
        }
        uint32_t p = m < K ? m++ : K - 1;
        while (p > 0 && w > P[p - 1]) {
            P[p] = P[p - 1];
            --p;
        }
        P[p] = w;
    }
    return row_tail(m, inv_t, top_p, tkey, tid, tw, total_out, P);
}

// (SAMPLE_RUNS) the same top K when the n = G * L candidates are G runs of L, each sorted by (key desc, id asc) with
// its pads (id 0xFFFFFFFF, word 0) last: a G-way merge of the run heads, K x G compares in place of the insertion.
// Equal to row_weights: the order words are distinct (each id appears once) and a pad's word 0 is below every real one.
template <uint32_t G>
inline uint32_t row_weights_runs(volatile tt_l1_ptr uint32_t* cand, uint32_t L, uint32_t inv_t, uint32_t top_k,
                                 uint32_t top_p, volatile tt_l1_ptr int32_t* tkey, volatile tt_l1_ptr uint32_t* tid,
                                 volatile tt_l1_ptr uint32_t* tw, uint32_t& total_out, tt_l1_ptr uint64_t* P) {
    uint32_t K = top_k == 0 || top_k > 32 ? 32 : top_k;
    uint64_t hw[G];
    uint32_t hi[G];
    for (uint32_t g = 0; g < G; ++g) {
        hi[g] = 0;
        const uint32_t id = cand[2 * g * L + 1];
        hw[g] = (L == 0 || id == 0xFFFFFFFFu)
                    ? 0ull
                    : (static_cast<uint64_t>(cand[2 * g * L] ^ 0x80000000u) << 32) | static_cast<uint32_t>(~id);
    }
    uint32_t m = 0;
    while (m < K) {
        uint32_t bg = 0;
        for (uint32_t g = 1; g < G; ++g) {
            if (hw[g] > hw[bg]) {
                bg = g;
            }
        }
        if (hw[bg] == 0ull) {
            break;
        }
        P[m++] = hw[bg];
        const uint32_t j = ++hi[bg];
        if (j >= L) {
            hw[bg] = 0ull;
        } else {
            const uint32_t id = cand[2 * (bg * L + j) + 1];
            hw[bg] = id == 0xFFFFFFFFu
                         ? 0ull
                         : (static_cast<uint64_t>(cand[2 * (bg * L + j)] ^ 0x80000000u) << 32) | static_cast<uint32_t>(~id);
        }
    }
    return row_tail(m, inv_t, top_p, tkey, tid, tw, total_out, P);
}

// sort one row's n [key, id] pairs in place by (key desc, id asc), pads last (SAMPLE_RUNS: a device's run before the
// exchange); insertion on the packed words, n <= 16
inline void sort_run(volatile tt_l1_ptr uint32_t* q, uint32_t n) {
    uint64_t w[16];
    for (uint32_t c = 0; c < n; ++c) {
        const uint32_t id = q[2 * c + 1];
        const uint64_t x =
            id == 0xFFFFFFFFu ? 0ull : (static_cast<uint64_t>(q[2 * c] ^ 0x80000000u) << 32) | static_cast<uint32_t>(~id);
        uint32_t p = c;
        while (p > 0 && x > w[p - 1]) {
            w[p] = w[p - 1];
            --p;
        }
        w[p] = x;
    }
    for (uint32_t c = 0; c < n; ++c) {
        if (w[c] == 0ull) {
            q[2 * c] = 0x80000000u;
            q[2 * c + 1] = 0xFFFFFFFFu;
        } else {
            q[2 * c] = static_cast<uint32_t>(w[c] >> 32) ^ 0x80000000u;
            q[2 * c + 1] = ~static_cast<uint32_t>(w[c]);
        }
    }
}

inline uint32_t row_tail(uint32_t m, uint32_t inv_t, uint32_t top_p, volatile tt_l1_ptr int32_t* tkey,
                         volatile tt_l1_ptr uint32_t* tid, volatile tt_l1_ptr uint32_t* tw, uint32_t& total_out,
                         tt_l1_ptr uint64_t* P) {
    for (uint32_t j = 0; j < m; ++j) {
        tkey[j] = static_cast<int32_t>(static_cast<uint32_t>(P[j] >> 32) ^ 0x80000000u);
        tid[j] = ~static_cast<uint32_t>(P[j]);
    }
    if (m <= 1) {
        tw[0] = 1u << 24;
        total_out = m == 1 ? (1u << 24) : 0u;
        return m;
    }
    // weights: a = v_0 - v_j >= 0 (Q32, exact: key_q32); x = a / T (Q8: the first rounding, after the temperature);
    // y = x log2 e (Q8); w = 2^(-y / 256) in Q24. Only widening 32 x 32 multiplies (no 64-bit multiply helper on the
    // RISC-V cores); sum of <= 32 weights < 2^30.
    const int64_t v0 = key_q32(tkey[0]);
    uint32_t total = 0;
    for (uint32_t j = 0; j < m; ++j) {
        const uint32_t x = scaled_q8(static_cast<uint64_t>(v0 - key_q32(tkey[j])), inv_t);
        const uint64_t y = (static_cast<uint64_t>(x) * 94548u + 32768u) >> 16;  // log2 e = 94548 / 65536
        const uint64_t n2 = y >> 8;
        const uint32_t w = n2 >= 25 ? 0u : (EXP2NEG_Q24[static_cast<uint32_t>(y & 255)] >> static_cast<uint32_t>(n2));
        tw[j] = w;
        total += w;
    }
    // top_p: the smallest prefix whose weight reaches top_p of the total (at least one token)
    uint32_t keep = m;
    if (top_p < 65536u) {
        const uint32_t need = static_cast<uint32_t>((static_cast<uint64_t>(total) * top_p + 65535u) >> 16);
        uint32_t cum = 0;
        for (uint32_t j = 0; j < m; ++j) {
            cum += tw[j];
            if (cum >= need) {
                keep = j + 1;
                break;
            }
        }
        total = 0;
        for (uint32_t j = 0; j < keep; ++j) {
            total += tw[j];
        }
    }
    total_out = total;
    return keep;
}

// the uniform draw for (seed, position): u = hash(seed, position)
// DFLASH_LEV_QTEMP: the drafter's proposal q at temperature tau times the user's (q's inverse temperature scaled by
// QS = 65536 / tau, Q16). Speculative sampling stays exact for any q; only the acceptance changes.
inline uint32_t q_inv(uint32_t inv_t, uint32_t qs) {
    const uint64_t v = (static_cast<uint64_t>(inv_t) * qs) >> 16;
    return v > 0xFFFFFFFFull ? 0xFFFFFFFFu : static_cast<uint32_t>(v);
}
#ifdef LEV_QSCALE
#define LEVQ_INV(x) q_inv((x), LEV_QSCALE)
#else
#define LEVQ_INV(x) (x)
#endif
#ifdef QSCALE_MAIN
#define MAIN_INV(x) q_inv((x), QSCALE_MAIN)
#else
#define MAIN_INV(x) (x)
#endif
inline uint32_t draw_u(uint32_t seed, int32_t pos) {
    return mix32(seed ^ mix32(static_cast<uint32_t>(pos) * 0x9E3779B9u + 0x632BE5ABu));
}

// the kept token whose cumulative weight passes u * total
inline uint32_t pick(volatile tt_l1_ptr uint32_t* tid, volatile tt_l1_ptr uint32_t* tw, uint32_t keep, uint32_t total,
                     uint32_t u) {
    const uint32_t t = static_cast<uint32_t>((static_cast<uint64_t>(total) * u) >> 32);  // in [0, total)
    uint32_t cum = 0;
    for (uint32_t j = 0; j < keep; ++j) {
        cum += tw[j];
        if (cum > t) {
            return tid[j];
        }
    }
    return tid[keep - 1];
}

// the weight of token x in a kept list (0: not kept)
inline uint32_t find_w(volatile tt_l1_ptr uint32_t* id, volatile tt_l1_ptr uint32_t* w, uint32_t n, uint32_t x) {
    for (uint32_t j = 0; j < n; ++j) {
        if (id[j] == x) {
            return w[j];
        }
    }
    return 0;
}

// q's weights by id: a 64-slot open-addressing table [id, w] in L1 (QH, 128 words), built once per row (q keeps at
// most 32 ids, so a probe always ends at an empty slot); a lookup equals find_w (a repeated id: its first entry)
inline void qh_build(tt_l1_ptr uint32_t* QH, volatile tt_l1_ptr uint32_t* qid, volatile tt_l1_ptr uint32_t* qw, uint32_t qk) {
    for (uint32_t s = 0; s < 64; ++s) {
        QH[2 * s] = 0xFFFFFFFFu;
    }
    for (uint32_t j = 0; j < qk; ++j) {
        const uint32_t x = qid[j];
        uint32_t h = (x * 0x9E3779B1u) >> 26;
        while (QH[2 * h] != 0xFFFFFFFFu && QH[2 * h] != x) {
            h = (h + 1) & 63;
        }
        if (QH[2 * h] == 0xFFFFFFFFu) {
            QH[2 * h] = x;
            QH[2 * h + 1] = qw[j];
        }
    }
}
inline uint32_t qh_find(const tt_l1_ptr uint32_t* QH, uint32_t x) {
    uint32_t h = (x * 0x9E3779B1u) >> 26;
    for (;;) {
        const uint32_t id = QH[2 * h];
        if (id == x) {
            return QH[2 * h + 1];
        }
        if (id == 0xFFFFFFFFu) {
            return 0;
        }
        h = (h + 1) & 63;
    }
}
constexpr uint32_t LEV_ACC_SALT = 0x5bd1e995u;  // (the accept test's draw)

// Exact accept test u / 2^32 < num / (w tot), i.e. u w tot < num 2^32, for u, w < 2^32, tot < 2^64 and num < 2^64:
// both sides as 128-bit (hi, lo) products from 32-bit limbs (no rounding of u w before the multiply by tot).
inline bool accept_below(uint32_t u, uint32_t w, uint64_t tot, uint64_t num) {
    const uint64_t a = static_cast<uint64_t>(u) * w;
    const uint64_t a0 = a & 0xFFFFFFFFu, a1 = a >> 32, t0 = tot & 0xFFFFFFFFu, t1 = tot >> 32;
    const uint64_t p00 = a0 * t0, p01 = a0 * t1, p10 = a1 * t0, p11 = a1 * t1;
    const uint64_t mid = (p00 >> 32) + (p01 & 0xFFFFFFFFu) + (p10 & 0xFFFFFFFFu);
    const uint64_t hi = p11 + (p01 >> 32) + (p10 >> 32) + (mid >> 32);
    const uint64_t lo = (mid << 32) | (p00 & 0xFFFFFFFFu);
    const uint64_t rhi = num >> 32, rlo = num << 32;  // num 2^32
    return hi < rhi || (hi == rhi && lo < rlo);
}

// Leviathan speculative sampling of one row whose draft d was drawn from q: p = (tid, tw, keep, total) (row_weights
// of the target), q = (qid, qw, qk, qtot) (row_weights of the drafter, same parameters). Accept d iff
// u1 < p(d) / q(d), else draw from the residual max(0, p - q) over p's kept tokens; d outside q's kept set (q cannot
// have drawn it): a plain draw from p. Overwrites tw (the residual). keep >= 2.
inline uint32_t lev_row(volatile tt_l1_ptr uint32_t* tid, volatile tt_l1_ptr uint32_t* tw, uint32_t keep,
                        uint32_t total, volatile tt_l1_ptr uint32_t* qid, volatile tt_l1_ptr uint32_t* qw,
                        uint32_t qk, uint32_t qtot, uint32_t d, uint32_t seed, int32_t pos, tt_l1_ptr uint32_t* QH) {
    qh_build(QH, qid, qw, qk);
    const uint32_t wq = qh_find(QH, d), wp = find_w(tid, tw, keep, d);
    if (wq == 0 || qtot == 0) {
        return pick(tid, tw, keep, total, draw_u(seed, pos));
    }
    // accept iff u1 < p(d) / q(d) = (wp qtot) / (wq total), exactly
    const uint32_t u1 = draw_u(seed ^ LEV_ACC_SALT, pos);
    if (accept_below(u1, wq, total, static_cast<uint64_t>(wp) * qtot)) {
        return d;
    }
    // the residual: r_j = tw_j qtot - q_j total (< 2^54), >> 22 to 32 bits (a total of <= 32 below 2^37)
    uint64_t rtot = 0;
    for (uint32_t j = 0; j < keep; ++j) {
        const uint64_t a = static_cast<uint64_t>(tw[j]) * qtot;
        const uint64_t b = static_cast<uint64_t>(qh_find(QH, tid[j])) * total;
        const uint32_t rj = a > b ? static_cast<uint32_t>((a - b) >> 22) : 0u;
        tw[j] = rj;
        rtot += rj;
    }
    const uint32_t uu = draw_u(seed, pos);
    uint32_t tok = tid[keep - 1];
    if (rtot > 0) {
        const uint64_t t = (rtot >> 32) * uu + ((static_cast<uint64_t>(rtot & 0xFFFFFFFFu) * uu) >> 32);
        uint64_t cum = 0;
        for (uint32_t j = 0; j < keep; ++j) {
            cum += tw[j];
            if (cum > t && tw[j] > 0) {
                tok = tid[j];
                break;
            }
        }
    }
    return tok;
}

// One row's draw from its n candidates (top: L1 scratch for 3 x 32 words: tkey, tid, tw).
inline uint32_t sample_row(volatile tt_l1_ptr uint32_t* cand, uint32_t n, uint32_t seed, uint32_t inv_t, uint32_t top_k,
                           uint32_t top_p, int32_t pos, volatile tt_l1_ptr int32_t* tkey,
                           volatile tt_l1_ptr uint32_t* tid, volatile tt_l1_ptr uint32_t* tw, tt_l1_ptr uint64_t* P) {
    uint32_t total = 0;
    const uint32_t keep = row_weights(cand, n, inv_t, top_k, top_p, tkey, tid, tw, total, P);
    if (keep <= 1) {
        return keep == 1 ? tid[0] : 0xFFFFFFFFu;
    }
    return pick(tid, tw, keep, total, draw_u(seed, pos));
}

#if defined(TREE_DRAFT) || defined(LANE_TREE)
constexpr uint32_t LT_SIB_SALT = 0x68e31da4u;   // (DFLASH_LANE_TREE draft: a sibling drawn without the chain's token)
constexpr uint32_t LT_B2_SALT = 0x1b873593u;    // (the second branch's depth-2 draw b2)
constexpr uint32_t LT_ACC2_SALT = 0x27d4eb2fu;  // (the verify's second-candidate accept test)

// a draw from the kept list without token x (weights renormalized): 0xFFFFFFFF when nothing else has weight
inline uint32_t pick_excl(
    volatile tt_l1_ptr uint32_t* tid,
    volatile tt_l1_ptr uint32_t* tw,
    uint32_t keep,
    uint32_t total,
    uint32_t x,
    uint32_t u) {
    const uint32_t tot = total - find_w(tid, tw, keep, x);
    if (tot == 0) {
        return 0xFFFFFFFFu;
    }
    const uint32_t t = static_cast<uint32_t>((static_cast<uint64_t>(tot) * u) >> 32);  // in [0, tot)
    uint32_t cum = 0, last = 0xFFFFFFFFu;
    for (uint32_t j = 0; j < keep; ++j) {
        if (tid[j] == x || tw[j] == 0) {
            continue;
        }
        last = tid[j];
        cum += tw[j];
        if (cum > t) {
            return tid[j];
        }
    }
    return last;
}

// (DFLASH_LANE_TREE verify) recursive rejection over two drafter candidates drawn without replacement: a ~ q, b ~ q2 =
// q without a. p = (tid, tw, keep, total) (the target's row_weights), q = (qid, qw, qk, qtot). Accept a iff
// u1 < p(a) / q(a); else the residual r = max(0, p - q) (lev_row's); accept b iff u2 < r(b) / q2(b); else a draw from
// max(0, r - q2) (over p's kept tokens: never a or b). As argmax_merge.cpp tree_rrs2 with q2 = q minus a (no second
// list). Overwrites tw. keep >= 2.
inline uint32_t rrs2x(
    volatile tt_l1_ptr uint32_t* tid,
    volatile tt_l1_ptr uint32_t* tw,
    uint32_t keep,
    uint32_t total,
    volatile tt_l1_ptr uint32_t* qid,
    volatile tt_l1_ptr uint32_t* qw,
    uint32_t qk,
    uint32_t qtot,
    uint32_t a,
    uint32_t b,
    uint32_t seed,
    int32_t pos,
    tt_l1_ptr uint32_t* QH) {
    qh_build(QH, qid, qw, qk);
    const uint32_t wq = qh_find(QH, a), wp = find_w(tid, tw, keep, a);
    if (wq == 0 || qtot == 0) {  // (not reached: a was drawn from q)
        return pick(tid, tw, keep, total, draw_u(seed, pos));
    }
    const uint32_t u1 = draw_u(seed ^ LEV_ACC_SALT, pos);
    if (accept_below(u1, wq, total, static_cast<uint64_t>(wp) * qtot)) {
        return a;
    }
    // r_j = max(p_j qtot - q_j total, 0) >> 22 (< 2^31: weights <= 2^24, qtot <= 2^29), r(b)
    uint64_t rtot = 0;
    uint32_t rb = 0;
    for (uint32_t j = 0; j < keep; ++j) {
        const uint64_t x = static_cast<uint64_t>(tw[j]) * qtot;
        const uint64_t y = static_cast<uint64_t>(qh_find(QH, tid[j])) * total;
        const uint32_t rj = x > y ? static_cast<uint32_t>((x - y) >> 22) : 0u;
        tw[j] = rj;
        rtot += rj;
        rb = tid[j] == b ? rj : rb;
    }
    if (rtot == 0) {
        return tid[keep - 1];  // (rounding only: as lev_row)
    }
    // accept b iff u2 < r(b) / q2(b) = (r_b q2tot) / (w2b rtot), exactly
    const uint32_t q2tot = qtot - wq;
    const uint32_t w2b = b == a ? 0u : qh_find(QH, b);
    const uint32_t u2 = draw_u(seed ^ LT_ACC2_SALT, pos);
    if (w2b > 0 && q2tot > 0 && accept_below(u2, w2b, rtot, static_cast<uint64_t>(rb) * q2tot)) {
        return b;
    }
    // r'_j = max(r_j q2tot - q2_j rtot, 0) >> 29 (< 2^32), q2_j = q_j except q2_a = 0
    uint64_t r2 = 0;
    for (uint32_t j = 0; j < keep; ++j) {
        const uint64_t x = static_cast<uint64_t>(tw[j]) * q2tot;
        const uint64_t y = tid[j] == a ? 0ull : static_cast<uint64_t>(qh_find(QH, tid[j])) * rtot;
        const uint32_t rj = x > y ? static_cast<uint32_t>((x - y) >> 29) : 0u;
        tw[j] = rj;
        r2 += rj;
    }
    const uint32_t uu = draw_u(seed, pos);
    uint32_t tok = tid[keep - 1];
    if (r2 > 0) {
        const uint64_t t = (r2 >> 32) * uu + ((static_cast<uint64_t>(r2 & 0xFFFFFFFFu) * uu) >> 32);
        uint64_t cum = 0;
        for (uint32_t j = 0; j < keep; ++j) {
            cum += tw[j];
            if (cum > t && tw[j] > 0) {
                tok = tid[j];
                break;
            }
        }
    }
    return tok;
}
#endif
