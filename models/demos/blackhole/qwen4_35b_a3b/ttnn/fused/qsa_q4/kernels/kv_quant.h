// SPDX-FileCopyrightText: Copyright (c) 2026 Tenstorrent AI ULC
// SPDX-License-Identifier: Apache-2.0
//
// clang-format off
// P2 "F1" (raw fp8_e4m3 KV pool): THE quantizer, the only code that produces a byte of the pool: the decode writer W1
// (``write_row``: 16 pack tiles) and the prefill row scatter W2 (``write_row_rm``: a row-major bf16 row), both through
// the same chunk16 / dst_word / constant blocks, so a decode-written and a prefill-written row are the same bytes (the P3
// prefix-cache invariant); no typecast anywhere in the write path: the stock cast truncates, S4S6 T1.
// Contract (b5-model p2/P2_F1_CPU_SPEC.md s2, P2_F1_CPU_SPEC_v3.md s1 / s3; oracle = ttnn/kv_quant_ref.quant_codes,
// table sha256 257d2dcf...da1acf): input bf16 bits b, integer ops only
//   s = sign (0x80)            a = b & 0x7FFF
//   a <  0x3C80  (|x| < 2^-6, bf16 exponent <= 120)  -> s   flush to SIGNED zero, decided BEFORE rounding (a value
//                                                          that would round up to 2^-6 from below still flushes)
//   a >= 0x7F80  (exponent 255): NaN -> 0x7F (sign dropped), inf -> s | 0x7E
//   else  code = RNE(a / 16) - 960   round to nearest EVEN on the 4 dropped mantissa bits, carry into the exponent
//                                    (960 = 120 << 3)
//         code > 0x7E -> 0x7E        saturate: never 0x7F for a finite input (the device reads 0x7F as +512, S4S6 T1)
//         byte = s | code
// Subnormal e4m3 codes are never emitted (reader parity with the L1 table).  Zero bytes decode to 0 (the dummy row
// stays all zero).
// With d = a - 0x3C80 the RNE collapses to  code = (d + 135 + ((d >> 4) & 1)) >> 4  (a - 15360 = d + 128,
// 15360 = 960 * 16; bit 4 of a equals bit 4 of d because 0x3C80 is a multiple of 32).  The rare classes (flush,
// saturate, inf, NaN) are ONE unsigned branch  d >= SAT_FROM - 0x3C80  (a below 0x3C80 wraps; SAT_FROM = 0x43E9 is the
// first magnitude above the tie at 464.0, whose rounded code is 0x7F), so the common path has no clamp: one branch per
// element, ~15 instructions per element at -O2 (budget: tests/test_kv_quant_budget_no_device.py).
//
// Host-compilable (stdlib only): tests/test_kv_quant_header_no_device.py runs every one of the 65,536 bf16 patterns and
// the row assembly through g++ against the python table; on the device it is included by kv_row_writer_q.cpp.  No tt
// header is included here.
// clang-format on

#pragma once

#include <cstdint>

#define KQ_INLINE __attribute__((always_inline)) inline

namespace kv_quant {
constexpr uint32_t NAN_CODE = 0x7F, MAX_CODE = 0x7E, ONES_CODE = 0x38;
constexpr uint32_t FLUSH_BELOW = 0x3C80;  // magnitude bits below this: |x| < 2^-6
constexpr uint32_t SAT_FROM = 0x43E9;     // first magnitude above the tie 0x43E8 = 464.0 (between 0x7E = 448 and 0x7F =
                                          // 480): its rounded code is 0x7F
constexpr uint32_t D_LIMIT = SAT_FROM - FLUSH_BELOW;  // d >= D_LIMIT: flush (wrapped), saturate, exponent 255

// the face layout of a 32x32 bf16 tile (the same numbers as qsa_block/kernels/tile_rows.h; the kernel static_asserts
// the equality)
constexpr uint32_t TILE_BYTES = 2048, FACE_BYTES = 512, HALF_ROW_BYTES = 32;
constexpr uint32_t PACK_TILES = 16, HEAD_TILES = 8;  // tiles 0..7 = V, 8..15 = K of the lane row
constexpr uint32_t HD = 256;                         // e4m3 bytes of V and of K
constexpr uint32_t ONES_BYTES = 32, PAD_BYTES = 32;  // K-split: [V | ones | K | pad]
constexpr uint32_t ONES_WORDS = ONES_BYTES / 4, PAD_WORDS = PAD_BYTES / 4;

constexpr uint32_t chunk_offset(uint32_t row, uint32_t half) {
    return (((row >> 4) << 1) + half) * FACE_BYTES + (row & 15) * HALF_ROW_BYTES;
}

// pool row bytes: plain 512, K-split 576
template <bool KS>
constexpr uint32_t row_bytes() {
    return KS ? 2 * HD + ONES_BYTES + PAD_BYTES : 2 * HD;
}

// byte of one element: ``sgn`` = 0x80 for a negative bf16, ``a`` = its 15-bit magnitude; ``nan`` counts the NaN bytes
// (0x7F) emitted. The common path (d < D_LIMIT: |x| in [2^-6, 464]) has no clamp: its largest code is 0x7E by
// construction (a < SAT_FROM).
KQ_INLINE uint32_t e4m3(uint32_t sgn, uint32_t a, uint32_t& nan) {
    const uint32_t d = a - FLUSH_BELOW;
    if (__builtin_expect(d >= D_LIMIT, 0)) {
        if (a > 0x7F80) {  // NaN: 0x7F, sign dropped
            ++nan;
            return NAN_CODE;
        }
        return a < FLUSH_BELOW ? sgn : (sgn | MAX_CODE);  // flush to signed zero / saturate (finite overflow and inf)
    }
    return sgn | ((d + 135 + ((d >> 4) & 1)) >> 4);
}

// two bf16 words (4 elements, element 0 in the low half of x0) -> one word of 4 bytes (element 0 in byte 0)
KQ_INLINE uint32_t word4(uint32_t x0, uint32_t x1, uint32_t& nan) {
    const uint32_t c0 = e4m3((x0 >> 8) & 0x80, x0 & 0x7FFF, nan);
    const uint32_t c1 = e4m3((x0 >> 24) & 0x80, (x0 >> 16) & 0x7FFF, nan);
    const uint32_t c2 = e4m3((x1 >> 8) & 0x80, x1 & 0x7FFF, nan);
    const uint32_t c3 = e4m3((x1 >> 24) & 0x80, (x1 >> 16) & 0x7FFF, nan);
    return c0 | (c1 << 8) | (c2 << 16) | (c3 << 24);
}

// 16 elements (a tile row half: 8 source words) -> 16 bytes (4 destination words).  ``S`` / ``D``: anything with
// operator[] and operator+ in units of a 32-bit word (``CoreLocalMem<volatile uint32_t>`` on the device, ``uint32_t*``
// on the host).
template <class S, class D>
KQ_INLINE void chunk16(const S& s, const D& d, uint32_t& nan) {
    d[0] = word4(s[0], s[1], nan);
    d[1] = word4(s[2], s[3], nan);
    d[2] = word4(s[4], s[5], nan);
    d[3] = word4(s[6], s[7], nan);
}

// destination word of the 16-byte chunk (tile t, half) of the pool row
template <bool KS>
constexpr uint32_t dst_word(uint32_t t, uint32_t half) {
    return (t * 2 + half) * 4 + ((KS && t >= HEAD_TILES) ? ONES_WORDS : 0);
}

// the constant blocks of a K-split row (ones 0x38 after V, pad 0 after K; nothing for the plain row): ONE definition
// shared by the decode (tile) and the prefill (row-major) assembly
template <bool KS, class D>
KQ_INLINE void write_const_blocks(const D& row) {
    if constexpr (KS) {
        for (uint32_t k = 0; k < ONES_WORDS; ++k) {
            row[HD / 4 + k] = ONES_CODE * 0x01010101u;  // bytes 256..287, after V
            row[(2 * HD + ONES_BYTES) / 4 + k] = 0;     // bytes 544..575, after K
        }
    }
}

// the lane's pool row from the 16 pack tiles (``pack`` = first tile, bf16 tile layout; value tiles 0..7, key
// tiles 8..15): [V | (ones) | K | (pad)] e4m3. Returns through ``nan`` the number of NaN bytes (0x7F) written.
template <bool KS, class S, class D>
KQ_INLINE void write_row(uint32_t lane, const S& pack, const D& row, uint32_t& nan) {
    write_const_blocks<KS>(row);
    for (uint32_t t = 0; t < PACK_TILES; ++t) {
        for (uint32_t half = 0; half < 2; ++half) {
            chunk16(pack + (t * TILE_BYTES + chunk_offset(lane, half)) / 4, row + dst_word<KS>(t, half), nan);
        }
    }
}

// PREFILL row assembly (W2 ``kv_quant_rows``): the source is a ROW-MAJOR bf16 row of 512 elements = 256 words, [V 256 |
// K 256] (value elements in words 0..127, key elements in words 128..255, the K-split ones are NOT in the source: the
// constant blocks write them), the destination is the pool row ``write_row`` writes.  Chunk c (16 elements, 8 words)
// is the (tile c >> 1, half c & 1) chunk of the decode assembly: the same chunk16, the same dst_word, the same constant
// blocks.  Returns through ``nan`` the number of NaN bytes (0x7F) written.
template <bool KS, class S, class D>
KQ_INLINE void write_row_rm(const S& src, const D& row, uint32_t& nan) {
    write_const_blocks<KS>(row);
    for (uint32_t c = 0; c < 2 * PACK_TILES; ++c) {
        chunk16(src + c * 8, row + dst_word<KS>(c >> 1, c & 1), nan);
    }
}
}  // namespace kv_quant
