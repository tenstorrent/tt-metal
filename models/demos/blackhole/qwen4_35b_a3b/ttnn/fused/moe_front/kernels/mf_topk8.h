// SPDX-FileCopyrightText: Copyright (c) 2026 Tenstorrent AI ULC
// SPDX-License-Identifier: Apache-2.0
//
// moe_front: the router top-8 + softmax of ONE token as plain integer C++ (no FPU, no tt-metal headers), so the same
// source runs on the data-movement RISC-V cores and, compiled with g++, in the host tests
// (tests/test_moe_front_host.py).
//
// Semantics (the single definition; the torch reference `reference.router_top8` mirrors it bit for bit):
//   * the 256 router logits of a token are bf16 (rounded by the matmul pack, as the stock chain's bf16 logits);
//   * order = bf16 value descending, ties broken by the LOWER expert id (stable); -0 sorts below +0; NaN is not
//   supported;
//   * the 8 selected values are softmax-ed in fixed point: d_i = v_0 - v_i (v_0 the largest), e_i = 2^(-d_i * log2 e)
//   from a
//     65-entry table with linear interpolation (Q24), S = sum e_i, score_i = e_i / S rounded to bf16 (RNE).
// softmax over 256 -> top-8 -> renormalise equals top-8 of the logits -> softmax over those 8 (the normaliser cancels).

#pragma once

#include <stdint.h>

#ifdef MF_HOST
#define MF_INLINE static inline
#define MF_MEMBER inline
#else
#define MF_INLINE static inline __attribute__((always_inline))
#define MF_MEMBER inline __attribute__((always_inline))
#endif

namespace mf {

constexpr uint32_t TOPK = 8;

// bf16 bits -> 16-bit key whose unsigned order is the float order (-inf < ... < -0 < +0 < ... < +inf)
MF_INLINE uint32_t bf16_key(uint32_t b) {
    const uint32_t s = (b & 0x8000u) ? 0xFFFFu : 0u;
    return (b ^ (s | 0x8000u)) & 0xFFFFu;
}

MF_INLINE uint32_t key_bf16(uint32_t k) { return (k & 0x8000u) ? (k ^ 0x8000u) : (~k & 0xFFFFu); }

// The running top-8 of a token: p[j] = (key << 16) | (0xFFFF - id), sorted descending, so one unsigned compare orders
// by value and then by the LOWER id (ids arrive in ascending order: an equal key never beats an earlier one).  A value
// can enter only if its packed word beats p[7].  `lo` / `span` are a one-subtract pre-filter on the raw bf16 bits
// (b - lo < span): once the threshold key is positive (>= 0x8000) it is exactly "b is a positive value above the
// threshold", before that every value is a candidate (lo = 0, span = 0x10000) and the packed compare decides.
struct Top8 {
    uint32_t p[TOPK];
    uint32_t lo, span;

    MF_MEMBER Top8() {
        for (uint32_t j = 0; j < TOPK; ++j) {
            p[j] = 0;
        }
        lo = 0;
        span = 0x10000u;
    }

    MF_MEMBER void one(uint32_t b, uint32_t id) {
        if (b - lo < span) {
            const uint32_t v = (bf16_key(b) << 16) | (0xFFFFu - id);
            if (v > p[TOPK - 1]) {
                uint32_t j = TOPK - 1;
                while (j > 0 && p[j - 1] < v) {
                    p[j] = p[j - 1];
                    --j;
                }
                p[j] = v;
                const uint32_t tk = p[TOPK - 1] >> 16;
                if (tk >= 0x8000u) {
                    lo = tk - 0x7FFFu;
                    span = 0x8000u - lo;
                } else {
                    lo = 0;
                    span = 0x10000u;
                }
            }
        }
    }

    // 16 bf16 values (8 words) of experts id .. id + 15
    MF_MEMBER void run(const volatile uint32_t* w, uint32_t id) {
        for (uint32_t i = 0; i < 8; ++i) {
            const uint32_t word = w[i];
            one(word & 0xFFFFu, id + 2 * i);
            one(word >> 16, id + 2 * i + 1);
        }
    }

    MF_MEMBER void result(uint16_t* ids, uint16_t* vals) const {
        for (uint32_t j = 0; j < TOPK; ++j) {
            ids[j] = static_cast<uint16_t>(0xFFFFu - (p[j] & 0xFFFFu));
            vals[j] = static_cast<uint16_t>(key_bf16(p[j] >> 16));
        }
    }
};

// The top-8 of NSLOT x 32 bf16 values read in ascending expert order: slot s holds experts 32 s .. 32 s + 31 as 16
// words at base + s * STRIDE_WORDS (STRIDE_WORDS = 16: one contiguous row; 20: 80 B slots whose last 16 B are a flag).
// Output: ids / bf16 values sorted (value desc, id asc).
template <uint32_t NSLOT, uint32_t STRIDE_WORDS>
MF_INLINE void top8_slots(const volatile uint32_t* base, uint16_t* ids, uint16_t* vals) {
    Top8 t;
    for (uint32_t s = 0; s < NSLOT; ++s) {
        t.run(base + s * STRIDE_WORDS, s * 32);
        t.run(base + s * STRIDE_WORDS + 8, s * 32 + 16);
    }
    t.result(ids, vals);
}

// The same straight from NSLOT bf16 TILES (face layout, `tile_words` u32 apart): the row `r` of tile s = experts 32 s
// .. 32 s + 31 is two runs of 16 values (faces (r >> 4) * 2 and + 1), element (r, c) = 16-bit word (r >> 4) * 512 + (c
// >> 4)
// * 256 + (r & 15) * 16 + (c & 15) of the tile.  No staging copy.
template <uint32_t NSLOT>
MF_INLINE void top8_tiles(
    const volatile uint32_t* tiles, uint32_t tile_words, uint32_t r, uint16_t* ids, uint16_t* vals) {
    Top8 t;
    for (uint32_t s = 0; s < NSLOT; ++s) {
        const volatile uint32_t* lo = tiles + s * tile_words + (r >> 4) * 256 + (r & 15) * 8;
        t.run(lo, s * 32);
        t.run(lo + 128, s * 32 + 16);
    }
    t.result(ids, vals);
}

// bf16 -> signed fixed point with 12 fraction bits (|v| >= 2^13 saturates to +-2^29, |v| < 2^-12 is 0)
MF_INLINE int32_t bf16_q12(uint32_t b) {
    const uint32_t e = (b >> 7) & 0xFFu;
    const uint32_t m = (b & 0x7Fu) | 0x80u;
    int32_t q;
    if (e <= 114) {
        q = 0;
    } else if (e >= 140) {
        q = 1 << 29;
    } else {
        const int32_t s = static_cast<int32_t>(e) - 122;
        q = s >= 0 ? static_cast<int32_t>(m << s) : static_cast<int32_t>(m >> (-s));
    }
    return (b & 0x8000u) ? -q : q;
}

// 2^(-i/64) in Q24, i = 0..64
constexpr uint32_t EXP2_TABLE[65] = {
    16777216, 16596492, 16417715, 16240863, 16065917, 15892855, 15721658, 15552304, 15384775, 15219050, 15055111,
    14892937, 14732511, 14573813, 14416824, 14261526, 14107901, 13955931, 13805598, 13656884, 13509772, 13364245,
    13220286, 13077877, 12937002, 12797645, 12659789, 12523418, 12388516, 12255067, 12123055, 11992466, 11863283,
    11735492, 11609078, 11484025, 11360319, 11237946, 11116891, 10997140, 10878679, 10761494, 10645571, 10530897,
    10417458, 10305242, 10194234, 10084422, 9975792,  9868333,  9762032,  9656875,  9552851,  9449948,  9348154,
    9247455,  9147842,  9049301,  8951823,  8855394,  8760003,  8665641,  8572295,  8479954,  8388608,
};

// exp(-d / 4096) in Q24 for d >= 0 (Q12 fixed point), 0 once it is below 2^-24
MF_INLINE uint32_t exp_neg_q24(uint32_t d) {
    if (d > (24u << 12)) {
        d = 24u << 12;
    }
    const uint32_t t = (d * 5909u + 2048u) >> 12;  // d * log2(e) in Q12 (5909 / 4096 = 1.44263)
    const uint32_t n = t >> 12;
    if (n >= 24) {
        return 0;
    }
    const uint32_t f = t & 0xFFFu;
    const uint32_t i = f >> 6, r = f & 63u;
    const uint32_t a = EXP2_TABLE[i], b = EXP2_TABLE[i + 1];
    return (a - (((a - b) * r) >> 6)) >> n;
}

MF_INLINE uint32_t clz32(uint32_t v) {  // v != 0; no libgcc call on the device
    uint32_t n = 0;
    if ((v >> 16) == 0) {
        n += 16;
        v <<= 16;
    }
    if ((v >> 24) == 0) {
        n += 8;
        v <<= 8;
    }
    if ((v >> 28) == 0) {
        n += 4;
        v <<= 4;
    }
    if ((v >> 30) == 0) {
        n += 2;
        v <<= 2;
    }
    if ((v >> 31) == 0) {
        n += 1;
    }
    return n;
}

// e / S as bf16 bits (RNE), e <= S, e may be 0
MF_INLINE uint32_t ratio_bf16(uint32_t e, uint32_t S) {
    if (e == 0) {
        return 0;
    }
    const uint32_t ce = clz32(e), cs = clz32(S);
    const uint32_t ne = e << ce, ns = S << cs;              // [2^31, 2^32)
    const uint32_t q = (ne >> 1) / (ns >> 16);              // in (2^14, 2^16]: ratio = q * 2^(cs - ce - 15)
    const int32_t p = 31 - static_cast<int32_t>(clz32(q));  // msb position: 14, 15 or 16
    const uint32_t shift = static_cast<uint32_t>(p - 7);
    uint32_t sig = q >> shift;  // 8 bits incl. the leading one
    const uint32_t rem = q & ((1u << shift) - 1u), half = 1u << (shift - 1);
    if (rem > half || (rem == half && (sig & 1u))) {
        ++sig;
    }
    int32_t exp = 127 + p + static_cast<int32_t>(cs) - static_cast<int32_t>(ce) - 15;
    if (sig == 0x100u) {
        sig = 0x80u;
        ++exp;
    }
    if (exp <= 0) {
        return 0;
    }
    return (static_cast<uint32_t>(exp) << 7) | (sig & 0x7Fu);
}

// sorted (descending) bf16 values -> softmax scores as bf16 bits
MF_INLINE void softmax8(const uint16_t* vals, uint16_t* scores) {
    const int32_t q0 = bf16_q12(vals[0]);
    uint32_t e[TOPK];
    uint32_t S = 0;
    for (uint32_t j = 0; j < TOPK; ++j) {
        const int32_t d = q0 - bf16_q12(vals[j]);
        e[j] = exp_neg_q24(static_cast<uint32_t>(d < 0 ? 0 : d));
        S += e[j];
    }
    for (uint32_t j = 0; j < TOPK; ++j) {
        scores[j] = static_cast<uint16_t>(ratio_bf16(e[j], S));
    }
}

}  // namespace mf
