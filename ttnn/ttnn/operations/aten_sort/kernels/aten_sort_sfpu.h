// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0

// aten_sort op-local SFPU transforms over one DEST slab: key tiles at idst, idst+1 and their position tiles at
// idst+2, idst+3 (the topk network's slab layout, ckernel_sfpu_topk.h dst_indices_offset = 2 tiles).
//
// Raw-LLK justification (op_design.md, "Helpers considered and rejected"): both transforms read a key tile AND its
// position tile and write both (2-in / 2-out per element pair); eltwise_chain elements are 1-in / 1-out per DEST slot,
// so no kernel_lib helper expresses them. Every load / store here is raw Int32 (DataLayout::I32). The key encoding
// (aten_sort_common.h) keeps every key a normal float word, because the topk network moves keys in a float mode that
// flushes subnormal words.
//
// Called on the MATH thread through _llk_math_eltwise_unary_sfpu_params_(fn, idst, VectorMode::RC): fn runs once per
// face (8 SFPU vectors), dst_reg already at that face of tile idst.

#pragma once

#include <cstdint>

#include "aten_sort_common.h"

namespace aten_sort_sfpu {

// What an x word in DEST holds (Refinement 7, aten_sort_common.h): a float32 word (float32 x; bfloat16 x widened by
// the long paths' readers), a bfloat16 word in its low half (bfloat16 x unpacked raw from a UInt16 CB: widened here,
// w16 << 16), or an int32.
constexpr uint32_t X_FLOAT = 0;
constexpr uint32_t X_RAW16 = 1;
constexpr uint32_t X_INT32 = 2;

}  // namespace aten_sort_sfpu

#ifdef TRISC_MATH
#include <utility>

#include "ckernel_sfpu_topk.h"
#include "sfpi.h"

namespace aten_sort_sfpu {

constexpr uint32_t DST_TILE_SFPI = 32;  // one 32x32 tile in sfpi dst_reg units
constexpr uint32_t FACE_VECTORS = 8;    // SFPU vectors per 16x16 face

// Instruction-count notes (measured ~46 cycles / vector for a first, constant-heavy version): masks come from
// shifts instead of loaded 32-bit constants — mag = (w << 1) >> 1, sign = w >> 31 (logical), the tie bit
// ((w ^ sign) << 31) >> 1 — and the sentinel test runs only where a sentinel can be: per tile, a real tile skips it
// and an all-sentinel tile is a constant fill; only a partial last tile (a line ending mid-tile) tests per element.

// int32 <-> sign-magnitude (an involution): negative words flip their magnitude bits, (sign << 31) - sign.
sfpi_inline sfpi::vUInt int_sm_flip(const sfpi::vUInt w, const sfpi::vUInt sign) { return w ^ ((sign << 31u) - sign); }

// Canonical (key, position word) of x word w at position field p2 (2 p; across_tiles: p << ACROSS_POS_SHIFT,
// aten_sort_common.h): the normal-float key and the position word carrying the halving's dropped bit; ±0 one tie class
// (the sign in bit 0), NaN one key (NAN_PAYLOAD: its sign and mantissa in the low field, restored bit-exact). int32:
// the same halving of its sign-magnitude word, no zero or NaN class (aten_sort_common.h).
template <bool DESCENDING, bool NAN_PAYLOAD = false, uint32_t X_KIND = X_FLOAT>
sfpi_inline void canonical_pair(const sfpi::vUInt x, const sfpi::vUInt p2, sfpi::vUInt& key, sfpi::vUInt& pos) {
    using namespace aten_sort;
    if constexpr (X_KIND == X_INT32) {
        const sfpi::vUInt sign = x >> 31u;
        const sfpi::vUInt sm = int_sm_flip(x, sign);
        key = (((sm << 1u) >> 2u) + static_cast<int32_t>(KEY_EXP_ONE)) | (sign << 31u);
        // the dropped bit xor the sign: bit 0 of sm ^ sign, which is bit 0 of x
        sfpi::vUInt tie = x;
        if constexpr (DESCENDING) {
            tie = ~tie;
        }
        pos = ((tie << 31u) >> 1u) | p2;
        return;
    }
    const sfpi::vUInt w = X_KIND == X_RAW16 ? x << 16u : x;
    const sfpi::vUInt sign = w >> 31u;
    const sfpi::vUInt mag = (w << 1u) >> 1u;
    // Normal-float key: halve the magnitude, lift it one exponent unit; the dropped bit (mag & 1) becomes the tie
    // bit 30 of the position word, xor the sign (a larger magnitude is a smaller negative), xor descending.
    key = ((mag >> 1u) + static_cast<int32_t>(KEY_EXP_ONE)) | (sign << 31u);
    sfpi::vUInt tie = w ^ sign;
    if constexpr (DESCENDING) {
        tie = ~tie;
    }
    pos = ((tie << 31u) >> 1u) | p2;
    v_if(mag == sfpi::vUInt(0u)) {
        key = sfpi::vUInt(0u);
        pos = p2 | sign;
    }
    v_elseif(mag > sfpi::vUInt(INF_MAG)) {
        key = sfpi::vUInt(NAN_KEY);
        if constexpr (NAN_PAYLOAD) {
            pos = p2 | (sign << NAN_PAYLOAD_SIGN) | ((w << (32u - MANTISSA_BITS)) >> (32u - MANTISSA_BITS));
        } else {
            pos = p2;
        }
    }
    v_endif;
}

// keys_block canonicalize of one vector pair: (x word w, column c) -> (key, position word) with position
// p = c + 32 t; aten_sort_common.h. tile_pos2 = 2 * 32 t (the position word holds 2p).
template <uint32_t KEY_OFF, uint32_t POS_OFF, uint32_t LINE_N, bool DESCENDING, bool CHECK_SENTINEL, uint32_t X_KIND>
sfpi_inline void canonicalize_vector(const sfpi::vUInt tile_pos2) {
    using namespace aten_sort;
    constexpr auto U32 = sfpi::DataLayout::U32;
    const sfpi::vUInt w = sfpi::dst_reg[KEY_OFF].mode<U32>();
    const sfpi::vUInt column = sfpi::dst_reg[POS_OFF].mode<U32>();
    const sfpi::vUInt p2 = (column << 1u) + tile_pos2;
    sfpi::vUInt key;
    sfpi::vUInt pos;
    canonical_pair<DESCENDING, false, X_KIND>(w, p2, key, pos);
    if constexpr (CHECK_SENTINEL) {
        v_if(p2 >= sfpi::vUInt(2 * LINE_N)) {
            key = sfpi::vUInt(sent_key(DESCENDING));
            pos = sfpi::vUInt(SENT_POS);
        }
        v_endif;
    }
    sfpi::dst_reg[KEY_OFF].mode<U32>() = key;
    sfpi::dst_reg[POS_OFF].mode<U32>() = pos;
}

// keys_block canonicalize over one face of one key tile (at the call's idst) and its position base tile (idst + 2,
// column index c); tile_pos2 = 2 * 32 t of that key tile. CHECK_SENTINEL only for a tile holding position n.
template <uint32_t LINE_N, bool DESCENDING, bool CHECK_SENTINEL, uint32_t X_KIND = X_FLOAT>
sfpi_inline void canonicalize_tile_face(uint32_t tile_pos2) {
    const sfpi::vUInt pos2 = tile_pos2;
#pragma GCC unroll 0
    for (uint32_t v = 0; v < FACE_VECTORS; ++v) {
        canonicalize_vector<0, 2 * DST_TILE_SFPI, LINE_N, DESCENDING, CHECK_SENTINEL, X_KIND>(pos2);
        sfpi::dst_reg++;
    }
}

// keys_block for a tile entirely past the line (t >= ceil(n / 32)): the sentinel pair, no loads.
template <bool DESCENDING>
sfpi_inline void sentinel_tile_face() {
    using namespace aten_sort;
    constexpr auto U32 = sfpi::DataLayout::U32;
#pragma GCC unroll 0
    for (uint32_t v = 0; v < FACE_VECTORS; ++v) {
        sfpi::dst_reg[0].mode<U32>() = sfpi::vUInt(sent_key(DESCENDING));
        sfpi::dst_reg[2 * DST_TILE_SFPI].mode<U32>() = sfpi::vUInt(SENT_POS);
        sfpi::dst_reg++;
    }
}

// down_columns (second-last dim) canonicalize of one key tile (at the call's idst; positions written to idst + 2):
// lines run down the tile's columns as they are, so element (r, c) is position 32 t + r of line c; tile_pos2 = 2 * 32
// t. The row comes from the lane (no position base tile): vector vv is face f = vv / 8, v = vv % 8, rows 16 (f >> 1) +
// 4 (v >> 1) + lane / 8, lane = vConstTileId / 2 (zero_columns_face's lane layout). CHECK_SENTINEL only for a tile
// holding position n. Called once per tile (VectorMode::RC_custom).
template <uint32_t LINE_N, bool DESCENDING, bool CHECK_SENTINEL, uint32_t X_KIND = X_FLOAT>
sfpi_inline void canonicalize_rows_tile(uint32_t tile_pos2) {
    using namespace aten_sort;
    constexpr auto U32 = sfpi::DataLayout::U32;
    const sfpi::vInt tid = sfpi::vConstTileId;
    const sfpi::vUInt lane_row2 = sfpi::as<sfpi::vUInt>(tid & 0x30) >> 3u;  // 2 (lane / 8)
#pragma GCC unroll 0
    for (uint32_t vv = 0; vv < DST_TILE_SFPI; ++vv) {
        const uint32_t f = vv / FACE_VECTORS;
        const uint32_t v = vv % FACE_VECTORS;
        const sfpi::vUInt p2 = lane_row2 + (tile_pos2 + 2 * FACE_DIM * (f >> 1) + 8 * (v >> 1));
        const sfpi::vUInt w = sfpi::dst_reg[0].mode<U32>();
        sfpi::vUInt key;
        sfpi::vUInt pos;
        canonical_pair<DESCENDING, false, X_KIND>(w, p2, key, pos);
        if constexpr (CHECK_SENTINEL) {
            v_if(p2 >= sfpi::vUInt(2 * LINE_N)) {
                key = sfpi::vUInt(sent_key(DESCENDING));
                pos = sfpi::vUInt(SENT_POS);
            }
            v_endif;
        }
        sfpi::dst_reg[0].mode<U32>() = key;
        sfpi::dst_reg[2 * DST_TILE_SFPI].mode<U32>() = pos;
        sfpi::dst_reg++;
    }
}

// across_tiles (an outer dim) canonicalize over one face of one key tile: every element is position t of its own line.
// NAN_PAYLOAD (short lines): pos_field = t << ACROSS_POS_SHIFT, NaN payloads carried in the position word
// (aten_sort_common.h); otherwise (long_merge_split) pos_field = 2 t, a NaN canonical (restored as CANON_NAN).
template <bool DESCENDING, bool NAN_PAYLOAD = true, uint32_t X_KIND = X_FLOAT>
sfpi_inline void canonicalize_across_tile_face(uint32_t pos_field) {
    constexpr auto U32 = sfpi::DataLayout::U32;
    const sfpi::vUInt p = pos_field;
#pragma GCC unroll 0
    for (uint32_t v = 0; v < FACE_VECTORS; ++v) {
        const sfpi::vUInt w = sfpi::dst_reg[0].mode<U32>();
        sfpi::vUInt key;
        sfpi::vUInt pos;
        canonical_pair<DESCENDING, NAN_PAYLOAD, X_KIND>(w, p, key, pos);
        sfpi::dst_reg[0].mode<U32>() = key;
        sfpi::dst_reg[2 * DST_TILE_SFPI].mode<U32>() = pos;
        sfpi::dst_reg++;
    }
}

// emit_block restore of one vector pair: (key, position word) -> (x word, position); a NaN key -> CANON_NAN (the
// writer fetches its payload from x; ACROSS: the NaN rebuilt from the position word's payload, the index above it).
// CHECK_SENTINEL (lines ending mid-tile only): a sentinel -> (0, 0); on tile-aligned lines a sentinel never reaches a
// written tile, so the test is compiled out. INT_KEYS: int32 keys (no zero / NaN class; the sign-magnitude word back to
// two's complement). VALUES16: the value goes to a UInt16 CB as the high half of its float32 word (bfloat16): stored
// in HI16 mode, the layout the packer reads a UInt16 datum of a 32-bit DEST from (measured,
// test_aten_sort_format_probe.py).
template <
    uint32_t KEY_OFF,
    uint32_t POS_OFF,
    bool DESCENDING,
    bool CHECK_SENTINEL,
    bool ACROSS,
    bool INT_KEYS = false,
    bool VALUES16 = false>
sfpi_inline void restore_vector() {
    using namespace aten_sort;
    constexpr auto U32 = sfpi::DataLayout::U32;
    const sfpi::vUInt key = sfpi::dst_reg[KEY_OFF].mode<U32>();
    const sfpi::vUInt pp = sfpi::dst_reg[POS_OFF].mode<U32>();
    const sfpi::vUInt sign = key >> 31u;
    const sfpi::vUInt kmag = (key << 1u) >> 1u;
    sfpi::vUInt dropped = (pp >> TIE_BIT) ^ sign;  // pp < 2^31: pp >> 30 is the tie bit alone
    if constexpr (DESCENDING) {
        dropped = dropped ^ sfpi::vUInt(1u);
    }
    sfpi::vUInt value = (sign << 31u) | (((kmag - static_cast<int32_t>(KEY_EXP_ONE)) << 1u) | dropped);
    // (pp & POS_FIELD_MASK) >> 1, or the across position field (pp & POS_FIELD_MASK) >> ACROSS_POS_SHIFT
    constexpr uint32_t INDEX_SHIFT = (32u - TIE_BIT) + (ACROSS ? ACROSS_POS_SHIFT : 1u);
    sfpi::vUInt index = (pp << (32u - TIE_BIT)) >> INDEX_SHIFT;
    if constexpr (INT_KEYS) {
        value = int_sm_flip(value, sign);
    } else {
        v_if(kmag == sfpi::vUInt(0u)) {
            value = pp << 31u;  // bit 0 of 2p + negzero -> the sign of the zero (keys are never -0)
        }
        v_elseif(kmag == sfpi::vUInt(NAN_KEY)) {
            if constexpr (ACROSS) {
                // sign (bit NAN_PAYLOAD_SIGN) and mantissa (bits 0..22) of the low field around the NaN exponent
                value = (((pp << (31u - NAN_PAYLOAD_SIGN)) >> 31u) << 31u) | sfpi::vUInt(INF_MAG) |
                        ((pp << (32u - MANTISSA_BITS)) >> (32u - MANTISSA_BITS));
            } else {
                value = sfpi::vUInt(CANON_NAN);
            }
        }
        v_endif;
    }
    if constexpr (CHECK_SENTINEL) {
        v_if(pp == sfpi::vUInt(SENT_POS)) {
            value = sfpi::vUInt(0u);
            index = sfpi::vUInt(0u);
        }
        v_endif;
    }
    if constexpr (VALUES16) {
        sfpi::dst_reg[KEY_OFF].mode<sfpi::DataLayout::HI16>() = value;
    } else {
        sfpi::dst_reg[KEY_OFF].mode<U32>() = value;
    }
    sfpi::dst_reg[POS_OFF].mode<U32>() = index;
}

template <bool DESCENDING, bool CHECK_SENTINEL, bool ACROSS = false, bool INT_KEYS = false, bool VALUES16 = false>
sfpi_inline void restore_slab_face() {
#pragma GCC unroll 0
    for (uint32_t v = 0; v < FACE_VECTORS; ++v) {
        restore_vector<0 * DST_TILE_SFPI, 2 * DST_TILE_SFPI, DESCENDING, CHECK_SENTINEL, ACROSS, INT_KEYS, VALUES16>();
        restore_vector<1 * DST_TILE_SFPI, 3 * DST_TILE_SFPI, DESCENDING, CHECK_SENTINEL, ACROSS, INT_KEYS, VALUES16>();
        sfpi::dst_reg++;
    }
}

// A value tile of float32 words (bfloat16 values) -> the HI16 layout of a UInt16 CB's pack (see restore_vector).
// Called once per tile (VectorMode::RC_custom).
sfpi_inline void values_to_pack16_tile() {
#pragma GCC unroll 0
    for (uint32_t vv = 0; vv < DST_TILE_SFPI; ++vv) {
        const sfpi::vUInt f = sfpi::dst_reg[0].mode<sfpi::DataLayout::U32>();
        sfpi::dst_reg[0].mode<sfpi::DataLayout::HI16>() = f;
        sfpi::dst_reg++;
    }
}

// topk emit: zero columns [COL0, 32) of the restored value tile at the call's idst and of its index tile (idst + 2),
// in the line layout (after transpose_out: column c of output tile j is rank 32 j + c). Columns >= k hold real
// elements, so restore's sentinel path does not clear them. Called once per tile (VectorMode::RC_custom) and walks
// the four faces itself: lane layout of an SFPU vector (32-bit DEST, as ckernel_sfpu_sinkhorn.h): face f at
// dst_reg offset 8 f (cols 16 (f & 1) ..), vector v covers 4 rows x the even (v even) or odd (v odd) columns, lane
// column 2 (lane & 7) = vConstTileId & 0xE.
template <uint32_t COL0, uint32_t FACE, uint32_t INDEX_TILE_OFF>
sfpi_inline void zero_columns_face() {
    constexpr auto U32 = sfpi::DataLayout::U32;
    constexpr uint32_t FACE_COL = aten_sort::FACE_DIM * (FACE & 1);
    constexpr uint32_t KEY = 8 * FACE;                                   // dst_reg offset of the face in the value tile
    constexpr uint32_t POS = INDEX_TILE_OFF * DST_TILE_SFPI + 8 * FACE;  // ... and in its index tile
    if constexpr (COL0 <= FACE_COL) {                       // the whole face lies past the kept columns
#pragma GCC unroll 8
        for (uint32_t v = 0; v < FACE_VECTORS; ++v) {
            sfpi::dst_reg[KEY + v].mode<U32>() = sfpi::vUInt(0u);
            sfpi::dst_reg[POS + v].mode<U32>() = sfpi::vUInt(0u);
        }
    } else if constexpr (COL0 < FACE_COL + aten_sort::FACE_DIM) {  // the face holds the cut
        const sfpi::vInt lane_col = sfpi::vConstTileId & 0xE;      // even column of the lane inside the face
#pragma GCC unroll 8
        for (uint32_t v = 0; v < FACE_VECTORS; ++v) {
            // column = FACE_COL + lane_col + parity (v & 1) >= COL0
            const int32_t first = static_cast<int32_t>(COL0 - FACE_COL) - static_cast<int32_t>(v & 1);
            sfpi::vUInt value = sfpi::dst_reg[KEY + v].mode<U32>();
            sfpi::vUInt index = sfpi::dst_reg[POS + v].mode<U32>();
            v_if(lane_col >= first) {
                value = sfpi::vUInt(0u);
                index = sfpi::vUInt(0u);
            }
            v_endif;
            sfpi::dst_reg[KEY + v].mode<U32>() = value;
            sfpi::dst_reg[POS + v].mode<U32>() = index;
        }
    }
}

// INDEX_TILE_OFF: the index tile's distance above the value tile (2 in a slab, 1 for topk_select's acc).
template <uint32_t COL0, uint32_t INDEX_TILE_OFF = 2>
sfpi_inline void zero_columns_tile() {
    static_assert(COL0 < aten_sort::TILE_DIM, "COL0: the first zeroed column of a partial output tile");
    zero_columns_face<COL0, 0, INDEX_TILE_OFF>();
    zero_columns_face<COL0, 1, INDEX_TILE_OFF>();
    zero_columns_face<COL0, 2, INDEX_TILE_OFF>();
    zero_columns_face<COL0, 3, INDEX_TILE_OFF>();
}

// network_block cross-slab compare-exchange of the slab's two key tiles (tile-for-tile, every element): the max in
// the (key, position) total order to slot 0, the min to slot 1, positions moving with their keys. Same comparator
// as topk_merge(m_iter = 0, k = 32) — the LLK's own stable compare-exchange
// (ckernel::sfpu::topk_cmp_swap_stable_min_to_vd, index tracking from topk_tile_init) — but with compile-time
// (TTI) load / store offsets: the LLK merge encodes every load / store at run time (TT_), which made it RISC-issue
// bound (~40 cycles per vector compare-exchange, measured). Keys and positions move as raw INT32 words.
// Precondition: topk_tile_init() since the last non-topk SFPU init (index tracking on, no swap reversal).
template <ckernel::TopkTieOrder TIE_ORDER>
sfpi_inline void cross_merge_face() {
    using namespace ckernel;
    constexpr uint32_t TILE_ADDR = 2 * DST_TILE_SFPI;  // SFPLOAD address units per 32-bit tile (64 rows)
    constexpr auto INT32_MODE = InstrModLoadStore::INT32;
    constexpr auto SFPU_TIE = static_cast<sfpu::TopkTieOrder>(TIE_ORDER);
    TOPK_SFPENCC_ALL_LANES_ON();  // the stable comparator's CC entry invariant
#pragma GCC unroll 8
    for (uint32_t v = 0; v < FACE_VECTORS; ++v) {
        TTI_SFPLOAD(p_sfpu::LREG0, INT32_MODE, ADDR_MOD_7, 0 * TILE_ADDR);  // key, slot 0
        TTI_SFPLOAD(p_sfpu::LREG1, INT32_MODE, ADDR_MOD_7, 1 * TILE_ADDR);  // key, slot 1
        TTI_SFPLOAD(p_sfpu::LREG4, INT32_MODE, ADDR_MOD_7, 2 * TILE_ADDR);  // its position (tracks LREG0)
        TTI_SFPLOAD(p_sfpu::LREG5, INT32_MODE, ADDR_MOD_7, 3 * TILE_ADDR);  // its position (tracks LREG1)
        sfpu::topk_cmp_swap_stable_min_to_vd<p_sfpu::LREG0, p_sfpu::LREG1, p_sfpswap::ALL_ROWS_MAX, SFPU_TIE>();
        TTI_SFPSTORE(p_sfpu::LREG0, INT32_MODE, ADDR_MOD_7, 0 * TILE_ADDR);
        TTI_SFPSTORE(p_sfpu::LREG1, INT32_MODE, ADDR_MOD_7, 1 * TILE_ADDR);
        TTI_SFPSTORE(p_sfpu::LREG4, INT32_MODE, ADDR_MOD_7, 2 * TILE_ADDR);
        TTI_SFPSTORE(p_sfpu::LREG5, INT32_MODE, ADDR_MOD_7, 3 * TILE_ADDR);
        sfpi::dst_reg++;
    }
}

// ---- long_line_sort (Refinement 2) ----

// Lane layout of an SFPU vector over a 32-bit DEST tile (as zero_columns_face / ckernel_sfpu_sinkhorn.h): vector vv of
// a tile (dst_reg++ order, 32 per tile) is face f = vv / 8, v = vv % 8; it covers rows 16 (f >> 1) + 4 (v >> 1) +
// lane / 8 and columns 16 (f & 1) + (v & 1) + 2 (lane & 7); vConstTileId = 2 lane.

// Phase A canonicalize of one dense tile (the DEST key tile the call addresses) of a core's slice: its row R is the
// valid row of source tile t0 + 32 u + R (the reader packs one source row per dense row). Element (R, C) is line
// position p = 32 (t0 + 32 u + R) + C; tile_pos2 = 2 * 32 (t0 + 32 u) is 2 p of element (0, 0). Writes the canonical
// pair to the key tile and its position tile (+2 tiles); positions >= pos2_end / 2 (unread dense rows, the padding of
// a line ending mid-tile) become sentinels. Called once per dense tile (VectorMode::RC_custom), so a slab's first tile
// is canonicalized while its second is still loading (Refinement 6).
template <bool DESCENDING, uint32_t X_KIND = X_FLOAT>
sfpi_inline void canonicalize_dense_tile(uint32_t tile_pos2, uint32_t pos2_end) {
    using namespace aten_sort;
    constexpr auto U32 = sfpi::DataLayout::U32;
    // lane part of 2 (32 R + C): 64 (lane / 8) + 4 (lane & 7), lane = vConstTileId / 2
    const sfpi::vInt tid = sfpi::vConstTileId;
    const sfpi::vUInt lane2 = sfpi::as<sfpi::vUInt>(((tid & 0x30) << 2) + ((tid & 0xE) << 1));
    const sfpi::vUInt end2 = pos2_end;
#pragma GCC unroll 0
    for (uint32_t vv = 0; vv < DST_TILE_SFPI; ++vv) {
        const uint32_t f = vv / FACE_VECTORS;
        const uint32_t v = vv % FACE_VECTORS;
        const uint32_t base2 = tile_pos2 + 1024 * (f >> 1) + 256 * (v >> 1) + 32 * (f & 1) + 2 * (v & 1);
        const sfpi::vUInt p2 = lane2 + base2;
        const sfpi::vUInt w = sfpi::dst_reg[0].mode<U32>();
        sfpi::vUInt key;
        sfpi::vUInt pos;
        canonical_pair<DESCENDING, false, X_KIND>(w, p2, key, pos);
        v_if(p2 >= end2) {
            key = sfpi::vUInt(sent_key(DESCENDING));
            pos = sfpi::vUInt(SENT_POS);
        }
        v_endif;
        sfpi::dst_reg[0].mode<U32>() = key;
        sfpi::dst_reg[2 * DST_TILE_SFPI].mode<U32>() = pos;
        sfpi::dst_reg++;
    }
}

// Lane reversal of the slab in DEST (key tiles 0, 1 and their position tiles): in every lane whose column bit BIT
// equals WHEN, key ^= sign and pos ^= 0x7FFFFFFF. That reverses the network's total order on (key, position) in
// those lanes (keys are normal floats or +0: a sign flip reverses their order; positions are < 2^31), so one
// network call sorts the reversed lanes in the opposite direction. An involution: the same call undoes it.
template <uint32_t BIT, uint32_t WHEN>
sfpi_inline void reverse_lanes_slab() {
    constexpr auto U32 = sfpi::DataLayout::U32;
    static_assert(BIT < 5 && WHEN < 2, "a column bit of a 32-column tile");
    const sfpi::vUInt sign = sfpi::vUInt(aten_sort::SIGN_BIT);
    const sfpi::vUInt mag = sfpi::vUInt(aten_sort::MAG_MASK);
    const sfpi::vInt tid = sfpi::vConstTileId;
#pragma GCC unroll 0
    for (uint32_t vv = 0; vv < 2 * DST_TILE_SFPI; ++vv) {
        const uint32_t f = (vv / FACE_VECTORS) % 4;
        const uint32_t v = vv % FACE_VECTORS;
        if constexpr (BIT == 0 || BIT == 4) {
            // column bit 0 = v & 1, column bit 4 = f & 1: the whole vector
            const uint32_t bit = BIT == 0 ? (v & 1) : (f & 1);
            if (bit == WHEN) {
                const sfpi::vUInt key = sfpi::dst_reg[0].mode<U32>();
                const sfpi::vUInt pos = sfpi::dst_reg[2 * DST_TILE_SFPI].mode<U32>();
                sfpi::dst_reg[0].mode<U32>() = key ^ sign;
                sfpi::dst_reg[2 * DST_TILE_SFPI].mode<U32>() = pos ^ mag;
            }
        } else {
            // column bits 1..3 = bits 0..2 of lane & 7 = bits 1..3 of vConstTileId
            sfpi::vUInt key = sfpi::dst_reg[0].mode<U32>();
            sfpi::vUInt pos = sfpi::dst_reg[2 * DST_TILE_SFPI].mode<U32>();
            v_if((tid & static_cast<int>(1u << BIT)) == static_cast<int>(WHEN << BIT)) {
                key = key ^ sign;
                pos = pos ^ mag;
            }
            v_endif;
            sfpi::dst_reg[0].mode<U32>() = key;
            sfpi::dst_reg[2 * DST_TILE_SFPI].mode<U32>() = pos;
        }
        sfpi::dst_reg++;
    }
}

// ---- topk_select (Refinement 3): top-8 of a whole short line in one DEST residency ----
//
// topk's tie order is free, so the selection runs the plain (unstable) SFPSWAP network on RAW x words: SFPSWAP orders
// 32-bit words by sign and magnitude, which is the float order once the only out-of-place class, the negative NaNs,
// is folded up (descending: a negative NaN loses its sign; ascending: NaNs become the canonical NaN, then every key's
// sign flips, which reverses the order, so one network serves both directions). Equal words are torch ties; any member
// is a valid pick. Loads / stores are raw INT32, so no word is ever flushed, and a selected key IS x's word (no
// restore): a NaN whose bits changed is still a NaN and the writer refetches its payload from x (nan_patch).
//
// DEST (SyncFull, 8 x 32-bit tiles): a chunk of up to 4 of x's line tiles at tiles 0..3, transposed (line = column,
// chunk position 32 t + row); the running top 8 ("acc") keys in tile ACC_TILE, its positions in tile ACC_TILE + 1,
// rows 0..7. A line of more tiles passes through DEST chunk by chunk inside one residency; acc carries over. A vector
// at address 64 t + 16 f + 4 q + 2 par (f = 2 fr + fc) holds rows 16 fr + 4 q + rg (rg = lane / 8) of the 8 columns 16
// fc + par + 2 (lane & 7): one "bundle" (fc, par) is 8 lines. Rows r0 .. r0 + 15 of a bundle sit at 2 r0 + bundle base:
// a "group" of 4 vectors (LREG0..3, positions tracked in LREG4..7).
//
// Per chunk, per bundle, per group (chunk rows r0 = 16 g < the chunk's n): the LLK's unstable bitonic phases 0..2 (runs
// of 8: rows 0-7 decreasing, 8-15 increasing), the half-cleaner (the top 8 of the 16 as a bitonic run in LREG0..1), a
// bitonic rebuild into one sorted run; then (every group but the line's first) the same half-cleaner + rebuild against
// acc. acc is kept decreasing (the selection order) and each group's run increasing, so every half-cleaner pairs
// opposite runs. Groups wholly past the line (sentinel tiles) are skipped; rows >= n of a partial group are the
// sentinel 0xFFFFFFFF, the smallest word of the key space (canonical keys never take it).
//
// Index tracking (SFPU control bit 2) moves LREG4..7 with every SFPSWAP / SFPTRANSP of LREG0..3. With it set, an ALU
// write to LREG4..7 is unsupported (erratum TEN-2932), so each group canonicalizes (scratch LREG4..5) and generates
// its positions with tracking off, then turns it on for the network and the acc merge.
//
// Perf 2 (supersedes the whole-tile-row layout above where they differ): a core's unit is HALF a tile row, two x
// tiles' halves per DEST tile, so only the two face-column-0 bundles run (sel::half_stage below); the 4-bundle
// whole-row path was deleted.
namespace sel {

using namespace ckernel;

constexpr uint32_t TILE_ADDR = 2 * DST_TILE_SFPI;  // SFPLOAD address units per 32-bit tile
constexpr uint32_t ACC_TILE = 4;                   // acc keys; positions in ACC_TILE + 1
constexpr uint32_t ACC = ACC_TILE * TILE_ADDR;
constexpr uint32_t RUN = 8;  // selected run length (the in-register network's run)
constexpr uint32_t GROUP_ROWS = 16;
constexpr uint32_t ROW_VECTOR_ROWS = 4;  // rows per SFPU vector (row groups)
constexpr auto I32 = ckernel::InstrModLoadStore::INT32;
constexpr uint32_t ALL = ckernel::p_sfpswap::ALL_ROWS_MAX;
constexpr uint32_t R01 = ckernel::p_sfpswap::ROWS_01_MAX;  // row groups 0, 1 max to the first operand, 2, 3 min
constexpr uint32_t R02 = ckernel::p_sfpswap::ROWS_02_MAX;  // row groups 0, 2 max to the first operand, 1, 3 min

inline void tracking_on() {
    TTI_SFPCONFIG(0x004, 0xF, 1);  // SFPU control: index tracking (bit 2), no swap reversal
    TTI_SFPNOP;
    TTI_SFPNOP;
}

inline void tracking_off() {
    TTI_SFPCONFIG(0x000, 0xF, 1);
    TTI_SFPNOP;
    TTI_SFPNOP;
}

inline void set_base(uint32_t addr) {
    ckernel::sfpu::set_dst_write_addr(addr);
    TTI_SETRWC(p_setrwc::CLR_NONE, 0, 0, 0, 0, p_setrwc::SET_D);
}

// The 16 rows in LREG0..3 (rows 4 q .. 4 q + 3 in LREG q) -> rows 0..7 decreasing, rows 8..15 increasing: the LLK's
// unstable phases 0..2 (bitonic_topk_ph{0,1,2}), with the transpose pair between phases 0 and 1 elided and the
// increasing half of phase 2's distance-4 step done by operand order instead of a swap + unconditional swap.
inline void sort_runs8() {
    TTI_SFPTRANSP(0, 0, 0, 0);                          // LREG i = rows {i, 4 + i, 8 + i, 12 + i}
    TTI_SFPSWAP(0, p_sfpu::LREG0, p_sfpu::LREG1, ALL);  // phase 0: pairs (0,1) decreasing, (2,3) increasing
    TTI_SFPSWAP(0, p_sfpu::LREG3, p_sfpu::LREG2, ALL);
    TTI_SFPSWAP(0, p_sfpu::LREG0, p_sfpu::LREG2, R02);  // phase 1: runs of 4, alternating
    TTI_SFPSWAP(0, p_sfpu::LREG1, p_sfpu::LREG3, R02);
    TTI_SFPSWAP(0, p_sfpu::LREG0, p_sfpu::LREG1, R02);
    TTI_SFPSWAP(0, p_sfpu::LREG2, p_sfpu::LREG3, R02);
    TTI_SFPTRANSP(0, 0, 0, 0);
    TTI_SFPSWAP(0, p_sfpu::LREG0, p_sfpu::LREG1, ALL);  // phase 2, distance 4: rows 0-7 decreasing, 8-15 increasing
    TTI_SFPSWAP(0, p_sfpu::LREG3, p_sfpu::LREG2, ALL);
    TTI_SFPTRANSP(0, 0, 0, 0);
    TTI_SFPSWAP(0, p_sfpu::LREG0, p_sfpu::LREG2, R01);  // distance 2
    TTI_SFPSWAP(0, p_sfpu::LREG1, p_sfpu::LREG3, R01);
    TTI_SFPSWAP(0, p_sfpu::LREG0, p_sfpu::LREG1, R01);  // distance 1
    TTI_SFPSWAP(0, p_sfpu::LREG2, p_sfpu::LREG3, R01);
    TTI_SFPTRANSP(0, 0, 0, 0);
}

// Sort the bitonic 8-run in LREG0 (rows 0..3), LREG1 (rows 4..7) decreasing (DESC) or increasing; LREG2..3 garbage.
template <bool DESC>
inline void rebuild8() {
    if constexpr (DESC) {
        TTI_SFPSWAP(0, p_sfpu::LREG0, p_sfpu::LREG1, ALL);  // distance 4
        TTI_SFPTRANSP(0, 0, 0, 0);                          // LREG i = rows {i, 4 + i, 8 + i, 12 + i}
        TTI_SFPSWAP(0, p_sfpu::LREG0, p_sfpu::LREG2, ALL);  // distance 2
        TTI_SFPSWAP(0, p_sfpu::LREG1, p_sfpu::LREG3, ALL);
        TTI_SFPSWAP(0, p_sfpu::LREG0, p_sfpu::LREG1, ALL);  // distance 1
        TTI_SFPSWAP(0, p_sfpu::LREG2, p_sfpu::LREG3, ALL);
        TTI_SFPTRANSP(0, 0, 0, 0);
    } else {
        TTI_SFPSWAP(0, p_sfpu::LREG1, p_sfpu::LREG0, ALL);
        TTI_SFPTRANSP(0, 0, 0, 0);
        TTI_SFPSWAP(0, p_sfpu::LREG2, p_sfpu::LREG0, ALL);
        TTI_SFPSWAP(0, p_sfpu::LREG3, p_sfpu::LREG1, ALL);
        TTI_SFPSWAP(0, p_sfpu::LREG1, p_sfpu::LREG0, ALL);
        TTI_SFPSWAP(0, p_sfpu::LREG3, p_sfpu::LREG2, ALL);
        TTI_SFPTRANSP(0, 0, 0, 0);
    }
}

// Half-cleaner of the 8-run in LREG0..1 against the opposite-direction 8-run in LREG2..3: their top 8 (bitonic) to
// LREG0..1.
inline void half_clean() {
    TTI_SFPSWAP(0, p_sfpu::LREG0, p_sfpu::LREG2, ALL);
    TTI_SFPSWAP(0, p_sfpu::LREG1, p_sfpu::LREG3, ALL);
}

// Keys of LREG LK -> the network's key space (tracking off; scratch LREG4, and LREG5 = CANON_NAN when ascending).
// DESCENDING: a negative NaN (int32 in [-0x7FFFFF, -1]) -> |w| (above +inf); LREG12 = 0x7FFFFFFF, LREG13 = 0x7FFFFF.
// ascending: NaN -> CANON_NAN, then the sign flips; LREG12 = 0x7FFFFFFF, LREG13 = -0x7F800001, LREG14 = 0x80000000.
template <bool DESCENDING, uint32_t LK>
inline void canon() {
    TTI_SFPMOV(0, LK, p_sfpu::LREG4, 0);
    if constexpr (DESCENDING) {
        // lanes w >= -0x7FFFFF: the non-negative words (a no-op) and the negative NaNs
        TTI_SFPIADD(0, p_sfpu::LREG13, p_sfpu::LREG4, sfpi::SFPIADD_MOD1_ARG_LREG_DST | sfpi::SFPIADD_MOD1_CC_GTE0);
        TTI_SFPAND(0, p_sfpu::LREG12, LK, 0);
    } else {
        TTI_SFPAND(0, p_sfpu::LREG12, p_sfpu::LREG4, 0);
        // lanes |w| > 0x7F800000: NaN
        TTI_SFPIADD(0, p_sfpu::LREG13, p_sfpu::LREG4, sfpi::SFPIADD_MOD1_ARG_LREG_DST | sfpi::SFPIADD_MOD1_CC_GTE0);
        TTI_SFPMOV(0, p_sfpu::LREG5, LK, 0);
    }
    TOPK_SFPENCC_ALL_LANES_ON();
    if constexpr (!DESCENDING) {
        TTI_SFPXOR(0, p_sfpu::LREG14, LK, 0);
    }
}

inline void load_canon_nan_lreg5() {
    TTI_SFPLOADI(p_sfpu::LREG5, sfpi::SFPLOADI_MOD0_USHORT, 0);
    TTI_SFPLOADI(p_sfpu::LREG5, sfpi::SFPLOADI_MOD0_UPPER, aten_sort::CANON_NAN >> 16);
}

// LREG4 = lane / 8 (the row group of every lane; LTILEID = 2 lane).
inline void row_group_lreg4() {
    TTI_SFPMOV(0, p_sfpu::LTILEID, p_sfpu::LREG4, 0);
    TTI_SFPSHFT((-4) & 0xFFF, 0, p_sfpu::LREG4, 1);
}

// Key vector LK = rows R0 .. R0 + 3 of the line at DEST offset OFF from the bundle base: x's word, canonicalized; rows
// >= n (a line ending mid-tile) the sentinel 0xFFFFFFFF. RAW16: x's bfloat16 word in the low half, widened to its
// float32 word (w16 << 16) first; the selected keys stay float32 words (values_to_pack16_tile before the pack).
template <bool DESCENDING, uint32_t LINE_N, uint32_t LK, uint32_t R0, uint32_t OFF, bool RAW16>
inline void load_key() {
    if constexpr (R0 >= LINE_N) {
        TTI_SFPLOADI(LK, sfpi::SFPLOADI_MOD0_SHORT, 0xFFFF);  // sign-extended: 0xFFFFFFFF
    } else {
        TTI_SFPLOAD(LK, I32, ADDR_MOD_7, OFF);
        if constexpr (RAW16) {
            TTI_SFPSHFT(16, 0, LK, 1);  // immediate shift left by 16
        }
        canon<DESCENDING, LK>();
        if constexpr (R0 + ROW_VECTOR_ROWS > LINE_N) {
            // lanes with row group rg >= n - R0 -> sentinel
            TTI_SFPLOADI(p_sfpu::LREG5, sfpi::SFPLOADI_MOD0_SHORT, 0xFFFF);
            row_group_lreg4();
            TTI_SFPIADD(
                (R0 - LINE_N) & 0xFFF,
                p_sfpu::LREG4,
                p_sfpu::LREG4,
                sfpi::SFPIADD_MOD1_ARG_IMM | sfpi::SFPIADD_MOD1_CC_GTE0);
            TTI_SFPMOV(0, p_sfpu::LREG5, LK, 0);
            TOPK_SFPENCC_ALL_LANES_ON();
            if constexpr (!DESCENDING) {
                load_canon_nan_lreg5();
            }
        }
    }
}

// Perf 2 (moe_face_split): the work unit is HALF a tile row (16 lines). The reader lands x tile t's half (faces 0-1 =
// rows 0..15, or faces 2-3 = rows 16..31: 2 contiguous faces) in faces 2 (t % 2) .. + 1 of DEST tile t / 2 of the chunk.
// After the copy + transpose_dest, DEST tile j holds, in column c < 16 (face column 0), line c at chunk positions
// 64 j + row; in column 16 + c (face column 1) the same line at positions 64 j + 32 + row. Stage S = 4 j + 2 fc + fr
// covers chunk positions 16 S .. 16 S + 15 at DEST address 64 j + 32 fr + 16 fc from the parity base; every stage of
// parity par chains into the one acc of that parity (acc's face column 0, rows 0..7: the half's 16 lines), so a half
// runs 2 x 8 stages per 4 x tiles where a whole tile row ran 4 bundles x 8 groups (and half the copies / transposes).
// Measured (perf_experiments/moe_face_split, p150b): moe_routing_1024 6727 -> 4821 ns; grid-filling (4096, 2048) k 8
// 144287 -> 125128 ns. Stage S: its top 8 sorted decreasing (the line's first stage: it seeds acc) or increasing, merged
// into acc otherwise, stored back to acc (keys at offset ACC, positions one tile above). Every DEST address is a
// compile-time constant; only the position immediate is runtime.
template <bool DESCENDING, uint32_t LINE_N, bool FIRST, uint32_t POS0, uint32_t OFF, bool RAW16>
inline void half_stage(uint32_t pos_base) {
    if constexpr (POS0 < LINE_N) {
        tracking_off();
        if constexpr (!DESCENDING) {
            load_canon_nan_lreg5();
        }
        load_key<DESCENDING, LINE_N, p_sfpu::LREG0, POS0 + 0, OFF + 0, RAW16>();
        load_key<DESCENDING, LINE_N, p_sfpu::LREG1, POS0 + 4, OFF + 4, RAW16>();
        load_key<DESCENDING, LINE_N, p_sfpu::LREG2, POS0 + 8, OFF + 8, RAW16>();
        load_key<DESCENDING, LINE_N, p_sfpu::LREG3, POS0 + 12, OFF + 12, RAW16>();
        // positions pos_base + POS0 + 4 q + rg (a 12-bit signed immediate: lines of <= 2048 positions)
        row_group_lreg4();
        TT_SFPIADD(
            (pos_base + POS0) & 0xFFF,
            p_sfpu::LREG4,
            p_sfpu::LREG4,
            sfpi::SFPIADD_MOD1_ARG_IMM | sfpi::SFPIADD_MOD1_CC_NONE);
        TTI_SFPIADD(4, p_sfpu::LREG4, p_sfpu::LREG5, sfpi::SFPIADD_MOD1_ARG_IMM | sfpi::SFPIADD_MOD1_CC_NONE);
        TTI_SFPIADD(8, p_sfpu::LREG4, p_sfpu::LREG6, sfpi::SFPIADD_MOD1_ARG_IMM | sfpi::SFPIADD_MOD1_CC_NONE);
        TTI_SFPIADD(12, p_sfpu::LREG4, p_sfpu::LREG7, sfpi::SFPIADD_MOD1_ARG_IMM | sfpi::SFPIADD_MOD1_CC_NONE);
        tracking_on();
        sort_runs8();
        half_clean();
        rebuild8<FIRST>();
        if constexpr (!FIRST) {
            TTI_SFPLOAD(p_sfpu::LREG2, I32, ADDR_MOD_7, ACC + 0);
            TTI_SFPLOAD(p_sfpu::LREG3, I32, ADDR_MOD_7, ACC + 4);
            // after the keys (key loads capture LREG4..7)
            TTI_SFPLOAD(p_sfpu::LREG6, I32, ADDR_MOD_7, ACC + TILE_ADDR + 0);
            TTI_SFPLOAD(p_sfpu::LREG7, I32, ADDR_MOD_7, ACC + TILE_ADDR + 4);
            half_clean();
            rebuild8<true>();
        }
        TTI_SFPSTORE(p_sfpu::LREG0, I32, ADDR_MOD_7, ACC + 0);
        TTI_SFPSTORE(p_sfpu::LREG1, I32, ADDR_MOD_7, ACC + 4);
        TTI_SFPSTORE(p_sfpu::LREG4, I32, ADDR_MOD_7, ACC + TILE_ADDR + 0);
        TTI_SFPSTORE(p_sfpu::LREG5, I32, ADDR_MOD_7, ACC + TILE_ADDR + 4);
    }
}

template <bool DESCENDING, uint32_t LINE_N, bool SEED, bool RAW16, uint32_t... S>
inline void half_stages(uint32_t pos_base, std::integer_sequence<uint32_t, S...>) {
    (half_stage<
         DESCENDING,
         LINE_N,
         SEED && S == 0,
         16 * S,
         64 * (S / 4) + 32 * (S % 2) + 16 * ((S / 2) % 2),
         RAW16>(pos_base),
     ...);
}

}  // namespace sel

// topk_select, one chunk of a half tile row (CHUNK_N chunk positions in ceil(CHUNK_N / 64) DEST tiles, two x tiles per
// DEST tile, transposed; those past the line end mid-tile as sentinels; line positions pos_base + ..): every stage of
// both parities merged into its acc (SEED: the line's first chunk, whose first stage seeds acc). Called once per chunk
// (VectorMode::RC_custom); leaves index tracking off.
template <bool DESCENDING, uint32_t CHUNK_N, bool SEED, bool RAW16 = false>
inline void select_chunk_half(uint32_t pos_base) {
    using namespace ckernel;
    using namespace sel;
    constexpr uint32_t STAGES = (CHUNK_N + GROUP_ROWS - 1) / GROUP_ROWS;
    static_assert(STAGES * GROUP_ROWS <= 2 * ACC_TILE * aten_sort::TILE_DIM, "the chunk's tiles sit below acc in DEST");
    TOPK_SFPENCC_ALL_LANES_ON();
    sfpi::vConstIntPrgm0 = static_cast<int>(aten_sort::MAG_MASK);
    sfpi::vConstIntPrgm1 = DESCENDING ? 0x007FFFFF : -0x7F800001;
    sfpi::vConstIntPrgm2 = static_cast<int>(aten_sort::SIGN_BIT);
    for (uint32_t par = 0; par < 2; ++par) {
        set_base(2 * par);
        half_stages<DESCENDING, CHUNK_N, SEED, RAW16>(pos_base, std::make_integer_sequence<uint32_t, STAGES>{});
    }
    tracking_off();
    set_base(0);
}

// topk_select output, after a half's last chunk: acc's face column 0 (the half's 16 lines; after transpose_out output
// faces 0-1) holds the top K (<= 8) in the selection order in rows 0 .. K-1 of DEST tile ACC_TILE (x's words; a NaN may
// have lost its sign) and its positions in tile ACC_TILE + 1: the ascending sign flip on the two face-column-0 bundles,
// rows >= K zeroed in faces 0 and 2 of the keys and of the positions (DEST keeps the previous residency's output there:
// measured, it is not cleared between residencies).
template <bool DESCENDING, uint32_t K>
inline void select_finish_half() {
    using namespace ckernel;
    using namespace sel;
    static_assert(K >= 1 && K <= RUN, "topk_select keeps one run of RUN");
    TOPK_SFPENCC_ALL_LANES_ON();
    tracking_off();
    set_base(ACC);
    if constexpr (!DESCENDING) {
        // the selected keys' signs back (LREG14 = 0x80000000 from select_chunk_half)
        for (uint32_t par = 0; par < 2; ++par) {
            for (uint32_t q = 0; q * ROW_VECTOR_ROWS < K; ++q) {
                const uint32_t addr = 2 * par + 4 * q;
                TT_SFPLOAD(p_sfpu::LREG0, I32, ADDR_MOD_7, addr);
                TTI_SFPXOR(0, p_sfpu::LREG14, p_sfpu::LREG0, 0);
                TT_SFPSTORE(p_sfpu::LREG0, I32, ADDR_MOD_7, addr);
            }
        }
    }
    // zero rows >= K of both output tiles (faces 0 and 2: face column 0)
    TTI_SFPLOADI(p_sfpu::LREG0, sfpi::SFPLOADI_MOD0_USHORT, 0);
    for (uint32_t f = 0; f < 4; f += 2) {
        for (uint32_t q = 0; q < 4; ++q) {
            const uint32_t r0 = 16 * (f >> 1) + 4 * q;
            if (r0 + ROW_VECTOR_ROWS <= K) {
                continue;
            }
            if (r0 < K) {
                // lanes rg >= K - r0 only
                row_group_lreg4();
                TT_SFPIADD(
                    (r0 - K) & 0xFFF,
                    p_sfpu::LREG4,
                    p_sfpu::LREG4,
                    sfpi::SFPIADD_MOD1_ARG_IMM | sfpi::SFPIADD_MOD1_CC_GTE0);
            }
            for (uint32_t par = 0; par < 2; ++par) {
                const uint32_t addr = 16 * f + 4 * q + 2 * par;
                TT_SFPSTORE(p_sfpu::LREG0, I32, ADDR_MOD_7, addr);
                TT_SFPSTORE(p_sfpu::LREG0, I32, ADDR_MOD_7, TILE_ADDR + addr);
            }
            TOPK_SFPENCC_ALL_LANES_ON();
        }
    }
    set_base(0);
}

}  // namespace aten_sort_sfpu

#endif  // TRISC_MATH
