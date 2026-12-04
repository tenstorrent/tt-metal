// SPDX-FileCopyrightText: © 2026 Tenstorrent Inc.
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <cstdint>

#include "api/dataflow/dataflow_api.h"

// bfloat8_b -> bfloat16 decode on a data-movement RISC, bit-exact against the host's rendering
// (unpack_bfp8_tiles_into_float_vec, then float32 -> bfloat16; bfloat8_b has no exponent rebias).
//
// Datum byte b of a group with shared exponent e: m = b & 0x7F (hidden bit explicit, bit 6).
//   m == 0                 -> signed zero (sign kept)
//   s = left shifts until bit 6 of m is set (0..6)
//   s > e                  -> +0 (sign dropped)
//   else                   -> sign | (e - s) << 7 | ((m << s) << 1) & 0x7F; float32 -> bfloat16 is exact
//                             here (7 significant mantissa bits) except NaN (e - s == 0xFF, mantissa
//                             nonzero: only e == 0xFF, s == 0, m & 0x3F != 0), which the host renders as
//                             0xFFFF whatever the sign and payload.
//
// bfp8 tile: 64 exponent bytes (one per 16-datum face row, face-major), then 1024 datum bytes face-major.
// Group g (0..63) = face g / 16, face row g % 16; its exponent is byte g, its datums bytes 64 + 16 g.
//
// Fast path (LUT): a group with 6 <= e <= 254 can neither flush (s <= 6 <= e) nor hold a NaN, so
// every datum is LUT[b] + ((e - 6) << 7) on its low 16 bits, with LUT[b] = sign << 15 | mant7 |
// (6 - s) << 7 (never negative, so the add never carries into the sign) and its high half 0xFFFF;
// a zero datum has a zero high half, which masks the exponent add off (one srai, and, add).
// The LUT is .rodata, copied into the RISC's local memory by the kernel's crt before the go
// signal (off the timed path) and read with single-cycle local loads.
// Any other group (e < 6: flushes possible; e == 255: inf / NaN) takes the exact per-datum path.

namespace g6_to_layout::bfp8_decode {

constexpr uint32_t EXPONENT_BYTES = 64;
constexpr uint32_t GROUP_DATUMS = 16;
constexpr uint32_t HOST_NAN_BITS = 0xFFFF;
constexpr uint32_t TILE_BYTES_BFP8 = EXPONENT_BYTES + 1024;

constexpr uint32_t norm_shift(uint32_t m) {
    uint32_t s = 0;
    while ((m << s) < 0x40) {
        ++s;
    }
    return s;
}

struct Lut {
    uint32_t v[256];
};

constexpr Lut make_lut() {
    Lut lut{};
    for (uint32_t b = 0; b < 256; ++b) {
        const uint32_t m = b & 0x7F;
        const uint32_t sign = (b >> 7) << 15;
        if (m == 0) {
            lut.v[b] = sign;
        } else {
            const uint32_t s = norm_shift(m);
            const uint32_t mant = ((m << s) << 1) & 0x7F;
            lut.v[b] = 0xFFFF0000u | (sign + ((6 - s) << 7) + mant);
        }
    }
    return lut;
}

#ifndef G6_DM_IMPL
#define G6_DM_IMPL 0
#endif
#if G6_DM_IMPL == 0
#if defined(G6_DM_LUT_IN_L1)
// Kept in the kernel's L1 text image: no crt copy into local memory before the kernel starts (a 1 KB
// .rodata copy measured ~900 cycles of start delay on c20), at the cost of L1 loads per lookup.
__attribute__((section(".text.g6_bfp8_lut"), used)) inline constexpr Lut LUT = make_lut();
#else
inline constexpr Lut LUT = make_lut();
#endif
#endif

// Zero-patch LUT (impl 3 / 4): no mask bits, so LUTZ[b] + ((e - 6) << 7) is the bf16 for every datum
// with m != 0; the two zero entries (0x00, 0x80) are rewritten per group to sign - e7, so the same add
// leaves exactly the sign. Mutable and kept in the kernel's L1 text image (no crt copy).
struct LutZ {
    uint32_t v[256];
};

constexpr LutZ make_lutz() {
    LutZ lut{};
    for (uint32_t b = 0; b < 256; ++b) {
        const uint32_t m = b & 0x7F;
        const uint32_t sign = (b >> 7) << 15;
        if (m == 0) {
            lut.v[b] = sign;
        } else {
            const uint32_t s = norm_shift(m);
            const uint32_t mant = ((m << s) << 1) & 0x7F;
            lut.v[b] = sign + ((6 - s) << 7) + mant;
        }
    }
    return lut;
}

// The tables are emitted only for the decode that uses them (G6_DM_IMPL, set by the host with the impl
// compile-time arg) and carry `used`: the kernels link with LTO, which drops the section attribute of an
// unused-attributed table and puts it back in the crt-copied .data (measured: ~1000 cycles of start delay).
#if G6_DM_IMPL == 3 || G6_DM_IMPL == 4 || G6_DM_IMPL == 6
__attribute__((section(".text.g6_bfp8_lutz"), used)) inline LutZ LUTZ = make_lutz();
#endif

// No-mask LUT for impl 5 (const, L1 text, uint16): LUT16[b] + e7 is the bf16 of every datum with m != 0.
struct Lut16 {
    uint16_t v[256];
};

constexpr Lut16 make_lut16() {
    Lut16 lut{};
    const LutZ z = make_lutz();
    for (uint32_t b = 0; b < 256; ++b) {
        lut.v[b] = static_cast<uint16_t>(z.v[b]);
    }
    return lut;
}

#if G6_DM_IMPL == 5
__attribute__((section(".text.g6_bfp8_lut16"), used)) inline constexpr Lut16 LUT16 = make_lut16();
#endif

#ifndef G6_DM_UNROLL
#define G6_DM_UNROLL 4
#endif
#define G6_DM_PRAGMA(x) _Pragma(#x)
#define G6_DM_UNROLL_LOOP(n) G6_DM_PRAGMA(GCC unroll n)

// Exact decode of one datum for any exponent (the reference; also the fast path's fallback).
FORCE_INLINE uint32_t decode_exact(uint32_t b, uint32_t e) {
    const uint32_t m = b & 0x7F;
    const uint32_t sign = (b & 0x80) << 8;
    if (m == 0) {
        return sign;
    }
    const uint32_t s = (m < 2) + (m < 4) + (m < 8) + (m < 16) + (m < 32) + (m < 64);
    if (s > e) {
        return 0;
    }
    const uint32_t mant = ((m << s) << 1) & 0x7F;
    const uint32_t exp = e - s;
    if (exp == 0xFF && mant != 0) {
        return HOST_NAN_BITS;
    }
    return sign | (exp << 7) | mant;
}

#if G6_DM_IMPL == 0
FORCE_INLINE uint32_t lut_one(uint32_t b, uint32_t e7) {
    const uint32_t t = LUT.v[b];
    return t + (e7 & static_cast<uint32_t>(static_cast<int32_t>(t) >> 16));
}

FORCE_INLINE uint32_t lut_pair(uint32_t b0, uint32_t b1, uint32_t e7) {
    return (lut_one(b0, e7) & 0xFFFF) | (lut_one(b1, e7) << 16);
}
#endif

// Fast-range datum without a LUT (6 <= e <= 254, so no flush and no NaN): clz normalizes m (Zbb).
// big_e = e + 25 (s = clz(m) - 25). A zero datum keeps only its sign.
FORCE_INLINE uint32_t clz_one(uint32_t b, uint32_t big_e) {
    const uint32_t m = b & 0x7F;
    const uint32_t lz = __builtin_clz(m | 1);  // m == 0 is masked below; m | 1 keeps clz defined
    const uint32_t mant = (m << (lz - 24)) & 0x7F;
    const uint32_t body = (((big_e - lz) << 7) | mant) & (0u - (m != 0));
    return body | ((b & 0x80) << 8);
}

// impl 0: LUT fast path + exact fallback per group; impl 1: exact per-datum decode everywhere (branchy);
// impl 2: clz fast path (no LUT) + exact fallback; impl 3: zero-patch L1 LUT, word loads; impl 4: zero-patch
// L1 LUT, byte loads and halfword stores; impl 5: const L1 uint16 LUT without mask bits, a word holding a
// zero-mantissa byte takes the exact path. Unroll of the fast loops: G6_DM_UNROLL (default 4).
// Decodes group `group` of the bfp8 tile at `tile` (L1) into 16 bf16 at `dst` (L1, 4-B aligned).
template <uint32_t impl>
FORCE_INLINE void decode_group(uint32_t tile, uint32_t group, uint32_t dst) {
    const uint32_t e = reinterpret_cast<const tt_l1_ptr uint8_t*>(tile)[group];
    const auto src = reinterpret_cast<const tt_l1_ptr uint32_t*>(tile + EXPONENT_BYTES + group * GROUP_DATUMS);
    auto out = reinterpret_cast<tt_l1_ptr uint32_t*>(dst);
    if (false) {
#if G6_DM_IMPL == 0
    } else if (impl == 0 && e - 6 <= 254 - 6) {
        const uint32_t e7 = (e - 6) << 7;
        G6_DM_UNROLL_LOOP(G6_DM_UNROLL)
        for (uint32_t w = 0; w < 4; ++w) {
            const uint32_t word = src[w];
            out[2 * w] = lut_pair(word & 0xFF, (word >> 8) & 0xFF, e7);
            out[2 * w + 1] = lut_pair((word >> 16) & 0xFF, word >> 24, e7);
        }
#endif
#if G6_DM_IMPL == 3
    } else if (impl == 3 && e - 6 <= 254 - 6) {
        const uint32_t e7 = (e - 6) << 7;
        uint32_t* lut = LUTZ.v;
        lut[0x00] = 0u - e7;
        lut[0x80] = 0x8000u - e7;
        G6_DM_UNROLL_LOOP(G6_DM_UNROLL)
        for (uint32_t w = 0; w < 4; ++w) {
            const uint32_t word = src[w];
            out[2 * w] = (lut[word & 0xFF] + e7) | ((lut[(word >> 8) & 0xFF] + e7) << 16);
            out[2 * w + 1] = (lut[(word >> 16) & 0xFF] + e7) | ((lut[word >> 24] + e7) << 16);
        }
#endif
#if G6_DM_IMPL == 6
    } else if (impl == 6 && e - 6 <= 254 - 6) {
        // impl 3 with the group's loads batched: the RISC's L1 loads are in order and blocking only at their
        // first use, so the 4 datum words and then the 16 table entries are issued back to back (the memory
        // clobbers keep the compiler from sinking them next to their uses) and their latencies overlap.
        const uint32_t e7 = (e - 6) << 7;
        uint32_t* lut = LUTZ.v;
        lut[0x00] = 0u - e7;
        lut[0x80] = 0x8000u - e7;
        uint32_t w[4];
#pragma GCC unroll 4
        for (uint32_t k = 0; k < 4; ++k) {
            w[k] = src[k];
        }
        uint32_t t[16];
#pragma GCC unroll 4
        for (uint32_t k = 0; k < 4; ++k) {
            t[4 * k + 0] = lut[w[k] & 0xFF];
            t[4 * k + 1] = lut[(w[k] >> 8) & 0xFF];
            t[4 * k + 2] = lut[(w[k] >> 16) & 0xFF];
            t[4 * k + 3] = lut[w[k] >> 24];
        }
        asm volatile("" ::: "memory");
#pragma GCC unroll 8
        for (uint32_t k = 0; k < 8; ++k) {
            out[k] = (t[2 * k] + e7) | ((t[2 * k + 1] + e7) << 16);
        }
#endif
#if G6_DM_IMPL == 4
    } else if (impl == 4 && e - 6 <= 254 - 6) {
        const uint32_t e7 = (e - 6) << 7;
        uint32_t* lut = LUTZ.v;
        lut[0x00] = 0u - e7;
        lut[0x80] = 0x8000u - e7;
        const auto bytes = reinterpret_cast<const tt_l1_ptr uint8_t*>(src);
        auto out16 = reinterpret_cast<tt_l1_ptr uint16_t*>(dst);
        G6_DM_UNROLL_LOOP(G6_DM_UNROLL)
        for (uint32_t c = 0; c < GROUP_DATUMS; ++c) {
            out16[c] = lut[bytes[c]] + e7;
        }
#endif
#if G6_DM_IMPL == 5
    } else if (impl == 5 && e - 6 <= 254 - 6) {
        const uint32_t e7 = (e - 6) << 7;
        G6_DM_UNROLL_LOOP(G6_DM_UNROLL)
        for (uint32_t w = 0; w < 4; ++w) {
            const uint32_t word = src[w];
            const uint32_t x = word & 0x7F7F7F7Fu;
            if ((((x - 0x01010101u) & ~x) & 0x80808080u) == 0) {
                // No zero-mantissa byte in the word.
                out[2 * w] = (LUT16.v[word & 0xFF] + e7) | ((LUT16.v[(word >> 8) & 0xFF] + e7) << 16);
                out[2 * w + 1] = (LUT16.v[(word >> 16) & 0xFF] + e7) | ((LUT16.v[word >> 24] + e7) << 16);
            } else {
                out[2 * w] = decode_exact(word & 0xFF, e) | (decode_exact((word >> 8) & 0xFF, e) << 16);
                out[2 * w + 1] = decode_exact((word >> 16) & 0xFF, e) | (decode_exact(word >> 24, e) << 16);
            }
        }
#endif
    } else if (impl == 2 && e - 6 <= 254 - 6) {
        const uint32_t big_e = e + 25;
#pragma GCC unroll 1
        for (uint32_t w = 0; w < 4; ++w) {
            const uint32_t word = src[w];
            out[2 * w] = clz_one(word & 0xFF, big_e) | (clz_one((word >> 8) & 0xFF, big_e) << 16);
            out[2 * w + 1] = clz_one((word >> 16) & 0xFF, big_e) | (clz_one(word >> 24, big_e) << 16);
        }
    } else {
#pragma GCC unroll 1
        for (uint32_t w = 0; w < 4; ++w) {
            const uint32_t word = src[w];
            out[2 * w] = decode_exact(word & 0xFF, e) | (decode_exact((word >> 8) & 0xFF, e) << 16);
            out[2 * w + 1] = decode_exact((word >> 16) & 0xFF, e) | (decode_exact(word >> 24, e) << 16);
        }
    }
}

// Group of tile row r (0..31), face column h (0: columns 0..15, 1: columns 16..31).
FORCE_INLINE uint32_t group_of(uint32_t r, uint32_t h) { return (r >> 4) * 32 + h * 16 + (r & 15); }

}  // namespace g6_to_layout::bfp8_decode
