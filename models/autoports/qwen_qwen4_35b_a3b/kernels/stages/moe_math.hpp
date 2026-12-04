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
// exp: logits to Q24 fixed point (truncated, |error| <= 2^-24), d = l - l_0 <= 0, 2^(d log2 e) = 2^n * 2^f with a
// degree-7 polynomial for 2^f on [0, 1) in Q30 (max relative error 1.4e-10 + rounding), kept as mantissa / exponent
// (full relative precision for small values); sums in Q60; ratios via one 64-bit reciprocal per row; results rounded
// to fp32.
#pragma once

#include <cstdint>

namespace qmk_moe {

// orderable key of fp32 bits: a > b as floats <=> key(a) > key(b) (-0 < +0; NaN not handled)
inline uint32_t okey(uint32_t bits) { return (bits & 0x80000000u) ? ~bits : (bits | 0x80000000u); }

// fp32 bits -> round-toward-zero Q24 fixed point (denormals -> 0, |v| >= 2^38 clamped)
inline int64_t to_q24(uint32_t bits) {
    const int32_t e = static_cast<int32_t>((bits >> 23) & 255);
    if (e == 0) {
        return 0;
    }
    const uint64_t m = (bits & 0x7FFFFFu) | 0x800000u;
    const int32_t sh = e - 126;  // value * 2^24 = m * 2^(e - 127 - 23 + 24)
    uint64_t q;
    if (sh >= 0) {
        q = m << (sh > 38 ? 38 : sh);
    } else {
        q = (-sh) >= 64 ? 0 : (m >> (-sh));
    }
    return (bits & 0x80000000u) ? -static_cast<int64_t>(q) : static_cast<int64_t>(q);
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

// exp(d) for d <= 0 (Q24); d < -100 -> 0
inline F exp_f(int64_t d) {
    constexpr int64_t DMIN = -(100ll << 24);
    if (d < DMIN) {
        return F{0, 0};
    }
    constexpr int64_t LOG2E_Q30 = 1549082005;         // log2(e) * 2^30
    const int64_t t = (d * LOG2E_Q30) >> 30;          // Q24, <= 0 (arithmetic shift: floor)
    const int32_t n = static_cast<int32_t>(t >> 24);  // floor, <= 0
    const uint32_t f = static_cast<uint32_t>(t - (static_cast<int64_t>(n) << 24));  // [0, 2^24)
    const uint64_t x = static_cast<uint64_t>(f) << 6;                               // Q30
    constexpr uint32_t c[8] = {1073741824u, 744261129u, 257941057u, 59598471u, 10322243u, 1442191u, 153490u, 23243u};
    uint64_t p = c[7];
    for (int i = 6; i >= 0; --i) {
        p = c[i] + ((p * x) >> 30);
    }
    // 2^f in Q30 ([2^30, 2^31]; the rounding can reach 2^31 at f -> 1)
    if (p >> 31) {
        return F{0x80000000u, n - 30};
    }
    return F{static_cast<uint32_t>(p) << 1, n - 31};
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

constexpr uint32_t TOPK = 8;

// top-8 of n logits (fp32 bits via get(i)), descending, ties -> lower id first; then the renormalised softmax weights
// (fp32 bits). Returns nothing; ids / wts are TOPK words each.
template <class Get>
inline void topk8(Get get, uint32_t n, uint32_t* ids, uint32_t* wts) {
    uint32_t key[TOPK], lb[TOPK];
    uint32_t cnt = 0;
    for (uint32_t i = 0; i < n; ++i) {
        const uint32_t b = get(i);
        const uint32_t k = okey(b);
        if (cnt == TOPK && k <= key[TOPK - 1]) {
            continue;  // equal to the 8th: the earlier (lower) id stays
        }
        uint32_t p = cnt < TOPK ? cnt : TOPK - 1;
        while (p > 0 && key[p - 1] < k) {  // strictly smaller ones move down (equal ones stay ahead)
            key[p] = key[p - 1];
            lb[p] = lb[p - 1];
            ids[p] = ids[p - 1];
            --p;
        }
        key[p] = k;
        lb[p] = b;
        ids[p] = i;
        if (cnt < TOPK) {
            ++cnt;
        }
    }
    F e[TOPK];
    uint64_t s = 0;
    const int64_t q0 = to_q24(lb[0]);
    for (uint32_t j = 0; j < TOPK; ++j) {
        e[j] = exp_f(to_q24(lb[j]) - q0);
        s += q60(e[j]);
    }
    const Recip rc = recip(from_q60(s));
    for (uint32_t j = 0; j < TOPK; ++j) {
        wts[j] = ratio_bits(e[j], rc);
    }
}

// sigmoid(z), z as fp32 bits -> fp32 bits
inline uint32_t sigmoid_bits(uint32_t zb) {
    const int64_t q = to_q24(zb);
    const F e = exp_f(q >= 0 ? -q : q);  // exp(-|z|)
    const Recip rc = recip(from_q60((1ull << 60) + q60(e)));
    return ratio_bits(q >= 0 ? F{0x80000000u, -31} : e, rc);
}

}  // namespace qmk_moe
