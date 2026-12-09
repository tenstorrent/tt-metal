// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0

// aten_sort: the canonical-key encoding shared by the compute kernel (canonicalize / restore) and the writer
// (nan_patch). Single source of truth for the special words (op_design.md, Block schedule, keys_block / emit_block).
//
// The topk network (ckernel_sfpu_topk.h) loads / stores the value (key) tiles in the DEFAULT SFPU format, which is a
// float mode that flushes subnormal words (measured: 0x00000001 -> 0, 0x80000001 -> 0x80000000; positions, loaded as
// INT32, survive). So every key handed to the network is a NORMAL float32 word (or +0.0), order-preserving in the
// sign-and-magnitude compare the network performs:
//
//   x word w, sign s, magnitude m = w & 0x7FFFFFFF
//   position >= n (sentinel)  -> key SENT_KEY (largest normal of the losing sign), pos SENT_POS (loses every tie)
//   m == 0 (+-0.0)            -> key 0, pos 2p + s                       (one tie class; the sign rides bit 0)
//   m > 0x7F800000 (NaN)      -> key NAN_KEY (above every mapped number), pos 2p
//   otherwise                 -> key s | ((m >> 1) + KEY_EXP_ONE),        pos (t << TIE_BIT) | 2p
//                                where t = (m & 1) ^ s ^ descending: the bit the halving dropped, as the most
//                                significant tie-break of the INT32 position word (resolves m = 2j vs 2j + 1).
//
// Mapped magnitudes lie in [0x00800000, 0x40400000] (+inf -> 0x40400000): never subnormal, never inf / NaN.
// restore inverts it exactly; a NaN comes back as CANON_NAN, the writer's "fetch my payload from x" marker.
//
// x's dtype (Refinement 7; host VALUE_KINDS) only changes the word w the encoding starts from:
//   float32  : x's word.
//   bfloat16 : its float32 word, w16 << 16 (exact). Whole-tile paths unpack x from a UInt16 CB raw into the low half
//              of the 32-bit DEST word (a Float16_b CB would go through srcA: NaN -> inf, subnormals and -0.0 -> +0.0)
//              and widen in canonicalize; the long paths' readers widen the dense rows on the RISC. Values go back out
//              as the high half (HI16 store into a UInt16 CB; the long writers narrow on the RISC). A NaN restores as
//              CANON_NAN, whose high half is a NaN: a bfloat16 NaN only has to stay a NaN, so there is no nan_patch.
//   int32    : sign-magnitude, sm = w < 0 ? w ^ 0x7FFFFFFF : w (exact, order-preserving), then the halving encoding
//              WITHOUT the +-0 and NaN classes: -1 -> sm 0x80000000 must stay a key below 0, and every magnitude is a
//              number. Keys are again normal floats (magnitudes 0x00800000 .. 0x407FFFFF), so every comparator, the
//              sentinels (which lie above / below them) and the RISC pair order are the float32 path's.

#pragma once

#include <cstdint>

namespace aten_sort {

constexpr uint32_t SIGN_BIT = 0x80000000u;
constexpr uint32_t MAG_MASK = 0x7FFFFFFFu;
constexpr uint32_t INF_MAG = 0x7F800000u;      // magnitudes above this are NaN
constexpr uint32_t KEY_EXP_ONE = 0x00800000u;  // +1 in the exponent field: lifts halved magnitudes out of subnormals
constexpr uint32_t NAN_KEY = 0x7F000000u;      // normal word above every mapped magnitude (<= 0x40400000)
constexpr uint32_t CANON_NAN = 0x7FC00000u;    // restore's NaN output: the writer's nan_patch marker
constexpr uint32_t SENT_POS = 0x7FFFFFFFu;     // sentinel position: above every (1 << TIE_BIT) | (2p + 1)
constexpr uint32_t TIE_BIT = 30;               // position-word bit carrying the halving's dropped bit
constexpr uint32_t POS_FIELD_MASK = (1u << TIE_BIT) - 1;      // 2p + negzero
constexpr uint32_t MAX_LINE_POSITIONS = 1u << (TIE_BIT - 1);  // 2p + 1 < 2^TIE_BIT
constexpr uint32_t SENT_KEY_ASCENDING = 0x7F7FFFFFu;          // largest normal: last in an ascending sort
constexpr uint32_t SENT_KEY_DESCENDING = 0xFF7FFFFFu;         // most negative normal: last in a descending sort

constexpr uint32_t sent_key(bool descending) { return descending ? SENT_KEY_DESCENDING : SENT_KEY_ASCENDING; }

// x's dtype (host VALUE_KINDS, one compile-time arg per kernel).
constexpr uint32_t KIND_FLOAT32 = 0;
constexpr uint32_t KIND_BFLOAT16 = 1;
constexpr uint32_t KIND_INT32 = 2;
// Only float32 values need nan_patch: a bfloat16 NaN may come back as any NaN, an int32 has no NaN.
constexpr bool patches_nans(uint32_t kind) { return kind == KIND_FLOAT32; }
// Bytes per element of a value tile in L1 / DRAM.
constexpr uint32_t value_bytes(uint32_t kind) { return kind == KIND_BFLOAT16 ? 2 : 4; }

// int32 <-> sign-magnitude (an involution): negative words flip their magnitude bits.
constexpr uint32_t int_to_sm(uint32_t w) { return (w & SIGN_BIT) ? (w ^ MAG_MASK) : w; }

// across_tiles (an outer dim: lines of at most 64 positions, one element per whole tile). The position sits ABOVE a
// 24-bit low field: position word = (t << TIE_BIT) | (p << ACROSS_POS_SHIFT) | low, low = the sign of a zero (bit 0,
// as 2p + negzero elsewhere) or a NaN's sign (bit NAN_PAYLOAD_SIGN) and mantissa (bits 0..22). Ties still break by p
// (unique per line) before low, and restore rebuilds every NaN bit-exact: an across output tile holds one rank of 1024
// lines, so there is no line edge for the writer's nan_patch to scan from.
constexpr uint32_t ACROSS_POS_SHIFT = 24;
constexpr uint32_t ACROSS_MAX_LINE = 1u << (TIE_BIT - ACROSS_POS_SHIFT);  // 64: p << 24 stays below the tie bit
constexpr uint32_t NAN_PAYLOAD_SIGN = 23;
constexpr uint32_t MANTISSA_BITS = 23;

// A NaN value word: CANON_NAN from restore, or (topk_select, which emits x's raw words) a NaN that may have lost its
// sign or payload. The writer refetches every NaN word's bits from x (nan_patch).
constexpr bool is_nan_word(uint32_t w) { return (w & MAG_MASK) > INF_MAG; }

// Tile geometry of a 32-bit 32x32 tile in L1: four 16x16 faces (row-major face order), 16 words per face row.
constexpr uint32_t TILE_DIM = 32;
constexpr uint32_t FACE_DIM = 16;
constexpr uint32_t FACE_ROW_WORDS = FACE_DIM;
constexpr uint32_t FACE_WORDS = FACE_DIM * FACE_DIM;
constexpr uint32_t FACE_ROW_BYTES = FACE_ROW_WORDS * sizeof(uint32_t);  // 64
constexpr uint32_t FACE_BYTES = FACE_WORDS * sizeof(uint32_t);          // 1024

// Word offset of element (r, c) of a 32-bit tile.
constexpr uint32_t tile_word_offset(uint32_t r, uint32_t c) {
    return (2 * (r / FACE_DIM) + (c / FACE_DIM)) * FACE_WORDS + (r % FACE_DIM) * FACE_ROW_WORDS + (c % FACE_DIM);
}

// The network's total order on canonical pairs as an unsigned order (dataflow RISCs: splitter search, k-way merges):
// keys are sign-and-magnitude normal floats (or +0); the global direction reverses the key order; position words
// (< 2^31, the tie bit 30 above 2p + negzero) break ties ascending in both directions.
template <bool DESCENDING>
constexpr uint32_t key_order(uint32_t key) {
    const uint32_t u = (key & SIGN_BIT) ? ~key : (key | SIGN_BIT);
    return DESCENDING ? ~u : u;
}

// The inverse of key_order: the canonical key of an order word.
template <bool DESCENDING>
constexpr uint32_t key_from_order(uint32_t order) {
    const uint32_t u = DESCENDING ? ~order : order;
    return (u & SIGN_BIT) ? (u & ~SIGN_BIT) : ~u;
}

template <bool DESCENDING>
constexpr bool pair_less(uint32_t ka, uint32_t pa, uint32_t kb, uint32_t pb) {
    const uint32_t ua = key_order<DESCENDING>(ka);
    const uint32_t ub = key_order<DESCENDING>(kb);
    return ua < ub || (ua == ub && pa < pb);
}

// restore on a dataflow RISC (long_line_topk's collector): the exact inverse of the encoding above, the scalar twin of
// aten_sort_sfpu.h restore_vector. A NaN comes back as CANON_NAN (nan_patch refetches x's word); a sentinel as (0, 0).
struct Restored {
    uint32_t value;
    uint32_t index;
};

// INT_KEYS: int32 keys (no +-0 / NaN classes; the sign-magnitude word maps back to two's complement). bfloat16 keys
// restore as float32 (the caller narrows to the high half).
template <bool DESCENDING, bool INT_KEYS = false>
constexpr Restored restore_pair(uint32_t key, uint32_t pp) {
    if (pp == SENT_POS) {
        return {0u, 0u};
    }
    const uint32_t sign = key >> 31;
    const uint32_t kmag = key & MAG_MASK;
    const uint32_t index = (pp & POS_FIELD_MASK) >> 1;
    if (!INT_KEYS && kmag == 0) {
        return {pp << 31, index};  // bit 0 of 2p + negzero -> the sign of the zero
    }
    if (!INT_KEYS && kmag == NAN_KEY) {
        return {CANON_NAN, index};
    }
    const uint32_t dropped = ((pp >> TIE_BIT) ^ sign) ^ (DESCENDING ? 1u : 0u);
    const uint32_t value = (sign << 31) | (((kmag - KEY_EXP_ONE) << 1) | dropped);
    return {INT_KEYS ? int_to_sm(value) : value, index};
}

// ---- bfloat16 values on the dataflow RISCs (long paths) ----

// Byte offset of element (r, c) of a tile of ELEM_BYTES-byte elements (faces of 16 x 16 elements).
template <uint32_t ELEM_BYTES>
constexpr uint32_t tile_byte_offset(uint32_t r, uint32_t c) {
    return tile_word_offset(r, c) * ELEM_BYTES;
}

}  // namespace aten_sort
