// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0
//
// qmk MoE router math in integer arithmetic (the data-movement RISCs are rv32im: no FPU, soft-float expf / divide
// cost thousands of cycles). Pure C++ (no device headers): tests/test_mk_moe.py compiles it on the host and checks it
// against float64 over random and edge inputs.
//
//   top-8:      ranked by the fp32 logit (exact compare of the bits as an orderable key); equal logits -> the LOWER
//               expert id first (torch.topk on the softmax probabilities does not define a tie order; probabilities
//               can also tie where the logits differ in the last bit). The 8 come out in descending order.
//   weights:    w_k = exp(l_k - l_0) / sum_j exp(l_j - l_0) over the top 8 (l_0 = the largest): the softmax over all
//               256 experts followed by the renormalisation over the top 8 is exactly this (the full denominator
//               cancels).
//   sigmoid:    sg = 1 / (1 + exp(-z)).
// exp: logits to Q24 fixed point (truncated, |error| <= 2^-24; |l| >= 128 saturates), d = l - l_0 <= 0 (d < -80 ->
// weight 0), 2^(d log2 e) = 2^n * 2^f with a
// degree-7 polynomial for 2^f on [0, 1) in Q30 (max relative error 1.4e-10 + rounding), kept as mantissa / exponent
// (full relative precision for small values); sums in Q60; ratios via one 64-bit reciprocal per row; results rounded
// to fp32.
#pragma once

#include <cstdint>

namespace qmk_moe {

constexpr uint32_t TOPK = 8;

// orderable key of fp32 bits: a > b as floats <=> key(a) > key(b) (-0 < +0; NaN not handled); every key > 0
inline uint32_t okey(uint32_t b) { return b ^ (static_cast<uint32_t>(static_cast<int32_t>(b) >> 31) | 0x80000000u); }
inline uint32_t from_key(uint32_t k) { return k ^ ((k & 0x80000000u) ? 0x80000000u : 0xFFFFFFFFu); }

// fp32 bits -> round-toward-zero Q24 fixed point (|v| < 2^-24 -> 0, |v| >= 128 saturates)
inline int32_t to_q24(uint32_t bits) {
    const int32_t e = static_cast<int32_t>((bits >> 23) & 255);
    if (e < 103) {
        return 0;
    }
    const uint32_t m = (bits & 0x7FFFFFu) | 0x800000u;
    const int32_t sh = e - 126;  // value * 2^24 = m * 2^(e - 127 - 23 + 24)
    const uint32_t q = sh >= 8 ? 0x7FFFFFFFu : (sh >= 0 ? (m << sh) : (m >> (-sh)));
    return (bits & 0x80000000u) ? -static_cast<int32_t>(q) : static_cast<int32_t>(q);
}

inline uint32_t clz64(uint64_t v) {
    const uint32_t hi = static_cast<uint32_t>(v >> 32);
    if (hi) {
        return __builtin_clz(hi);
    }
    const uint32_t lo = static_cast<uint32_t>(v);
    return lo ? 32 + __builtin_clz(lo) : 64;
}

// a positive value m * 2^e with m normalised to [2^31, 2^32) (m = 0: zero)
struct F {
    uint32_t m;
    int32_t e;
};

// exp(d) for d <= 0 (Q24, int64 to take any difference of two Q24 values); d < -80 -> 0
inline F exp_f(int64_t d) {
    constexpr int64_t DMIN = -(80ll << 24);
    if (d < DMIN) {
        return F{0, 0};
    }
    constexpr int32_t LOG2E_Q30 = 1549082005;  // log2(e) * 2^30
    const int32_t t = static_cast<int32_t>((static_cast<int64_t>(static_cast<int32_t>(d)) * LOG2E_Q30) >> 30);  // Q24
    const int32_t n = t >> 24;                                       // floor, <= 0
    const uint32_t x = (static_cast<uint32_t>(t) & 0xFFFFFFu) << 6;  // f in Q30, [0, 2^30)
    constexpr uint32_t c[8] = {1073741824u, 744261129u, 257941057u, 59598471u, 10322243u, 1442191u, 153490u, 23243u};
    uint32_t p = c[7];
    for (int i = 6; i >= 0; --i) {
        p = c[i] + static_cast<uint32_t>((static_cast<uint64_t>(p) * x) >> 30);  // 32 x 32 -> 64
    }
    // 2^f in Q30 ([2^30, 2^31]; the rounding can reach 2^31 at f -> 1)
    if (p >> 31) {
        return F{0x80000000u, n - 30};
    }
    return F{p << 1, n - 31};
}

// F -> unsigned Q60 (values <= 8)
inline uint64_t q60(const F& v) {
    if (v.m == 0) {
        return 0;
    }
    const int32_t sh = v.e + 60;  // value * 2^60 = m * 2^(e + 60)
    if (sh >= 0) {
        return static_cast<uint64_t>(v.m) << sh;
    }
    return -sh >= 32 ? 0 : (v.m >> (-sh));
}

inline F from_q60(uint64_t v) {
    const uint32_t lz = clz64(v);
    return F{static_cast<uint32_t>((v << lz) >> 32), -28 - static_cast<int32_t>(lz)};
}

// reciprocal of a nonzero F: r ~ 2^63 / m
struct Recip {
    uint32_t r;
    int32_t e;
};
inline Recip recip(const F& den) { return Recip{static_cast<uint32_t>(0x7FFFFFFFFFFFFFFFull / den.m), den.e}; }

// fp32 bits of num / den, round to nearest (denormal results -> 0)
inline uint32_t ratio_bits(const F& num, const Recip& rc) {
    if (num.m == 0) {
        return 0;
    }
    const uint64_t q = static_cast<uint64_t>(num.m) * rc.r;  // (num.m / den.m) * 2^63, in [2^62, 2^64)
    const uint32_t lq = q >> 63 ? 0 : 1;
    const uint32_t sh = 40 - lq;  // keep 24 bits
    uint32_t m = static_cast<uint32_t>(q >> sh);
    m += static_cast<uint32_t>((q >> (sh - 1)) & 1);
    int32_t be = 127 - static_cast<int32_t>(lq) + num.e - rc.e;
    if (m >> 24) {
        m >>= 1;
        ++be;
    }
    if (be <= 0) {
        return 0;
    }
    return (static_cast<uint32_t>(be) << 23) | (m & 0x7FFFFFu);
}

struct NoMark {
    void operator()(uint32_t) const {}
};

// running top-8 (key = okey of the logit, descending; ties -> the earlier = lower id first)
struct Top8 {
    uint32_t key[TOPK] = {0, 0, 0, 0, 0, 0, 0, 0};  // every real key is > 0: the first 8 always enter
    uint32_t id[TOPK] = {0, 0, 0, 0, 0, 0, 0, 0};
    uint32_t thr = 0;
    inline void insert(uint32_t k, uint32_t i) {
        if (k > thr) {  // equal to the 8th: the earlier (lower) id stays
            uint32_t q = TOPK - 1;
            while (q > 0 && key[q - 1] < k) {  // strictly smaller ones move down (equal ones stay ahead)
                key[q] = key[q - 1];
                id[q] = id[q - 1];
                --q;
            }
            key[q] = k;
            id[q] = i;
            thr = key[TOPK - 1];
        }
    }
    // logits of segments [s0, s1) (seg(s) -> pointer to the 16 contiguous logits of ids 16 s .. 16 s + 15)
    template <class Seg>
    inline void scan(Seg seg, uint32_t s0, uint32_t s1) {
        for (uint32_t s = s0; s < s1; ++s) {
            const uint32_t* p = seg(s);
            for (uint32_t c = 0; c < 16; c += 8) {
                // 8 loads back to back (the data-movement RISCs' L1 load latency dominates a 1-by-1 loop), one
                // compare against the 8th for the group, element by element only when one of them enters
                const uint32_t k0 = okey(p[c]), k1 = okey(p[c + 1]), k2 = okey(p[c + 2]), k3 = okey(p[c + 3]);
                const uint32_t k4 = okey(p[c + 4]), k5 = okey(p[c + 5]), k6 = okey(p[c + 6]), k7 = okey(p[c + 7]);
                const uint32_t m01 = k0 > k1 ? k0 : k1, m23 = k2 > k3 ? k2 : k3;
                const uint32_t m45 = k4 > k5 ? k4 : k5, m67 = k6 > k7 ? k6 : k7;
                const uint32_t m03 = m01 > m23 ? m01 : m23, m47 = m45 > m67 ? m45 : m67;
                if ((m03 > m47 ? m03 : m47) > thr) {
                    const uint32_t i = 16 * s + c;
                    insert(k0, i);
                    insert(k1, i + 1);
                    insert(k2, i + 2);
                    insert(k3, i + 3);
                    insert(k4, i + 4);
                    insert(k5, i + 5);
                    insert(k6, i + 6);
                    insert(k7, i + 7);
                }
            }
        }
    }
    // the renormalised softmax weights of the 8 (fp32 bits)
    inline void weights(uint32_t* wts) const {
        F e[TOPK];
        uint64_t sum = 0;
        const int32_t q0 = to_q24(from_key(key[0]));
        for (uint32_t j = 0; j < TOPK; ++j) {
            e[j] = exp_f(static_cast<int64_t>(to_q24(from_key(key[j]))) - q0);
            sum += q60(e[j]);
        }
        const Recip rc = recip(from_q60(sum));
        for (uint32_t j = 0; j < TOPK; ++j) {
            wts[j] = ratio_bits(e[j], rc);
        }
    }
};

// merge of np sorted top-8 lists of consecutive id ranges (list p: keyp(p, j), idp(p, j), j < 8): the top 8 overall,
// ties -> the lower list (= the lower id). Reads np + 8 heads.
template <class KeyP, class IdP>
inline void merge8(uint32_t np, KeyP keyp, IdP idp, Top8& out) {
    uint32_t pos[16], head[16];
    for (uint32_t p = 0; p < np; ++p) {
        pos[p] = 0;
        head[p] = keyp(p, 0);
    }
    for (uint32_t j = 0; j < TOPK; ++j) {
        uint32_t b = 0;
        for (uint32_t p = 1; p < np; ++p) {
            if (head[p] > head[b]) {
                b = p;
            }
        }
        out.key[j] = head[b];
        out.id[j] = idp(b, pos[b]);
        ++pos[b];
        head[b] = pos[b] < TOPK ? keyp(b, pos[b]) : 0;
    }
    out.thr = out.key[TOPK - 1];
}

// top-8 of 16 * nseg logits, descending, ties -> lower id first; then the renormalised softmax weights (fp32 bits).
// mark(0) after the scan.
template <class Seg, class Mark = NoMark>
inline void topk8(Seg seg, uint32_t nseg, uint32_t* ids, uint32_t* wts, Mark mark = Mark()) {
    Top8 t;
    t.scan(seg, 0, nseg);
    mark(0);
    for (uint32_t j = 0; j < TOPK; ++j) {
        ids[j] = t.id[j];
    }
    t.weights(wts);
}

// sigmoid(z), z as fp32 bits -> fp32 bits
inline uint32_t sigmoid_bits(uint32_t zb) {
    const int64_t q = to_q24(zb);
    const F e = exp_f(q >= 0 ? -q : q);  // exp(-|z|)
    const Recip rc = recip(from_q60((1ull << 60) + q60(e)));
    return ratio_bits(q >= 0 ? F{0x80000000u, -31} : e, rc);
}

}  // namespace qmk_moe
