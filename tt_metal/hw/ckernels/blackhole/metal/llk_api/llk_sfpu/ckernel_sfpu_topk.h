// SPDX-FileCopyrightText: © 2024 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <cstdint>
#include "ckernel.h"
#include "ckernel_defs.h"
#include "llk_math_eltwise_unary_sfpu.h"
#include "ckernel_addrmod.h"
#include "ckernel_instr_params.h"
#include "ckernel_ops.h"
#include "sfpu/ckernel_sfpu_load_config.h"
#include "sfpi.h"

// Replay windows for the phase >= 4 step loop's load16/store16
#define TOPK_STEP_LOAD_REPLAY_START 16
#define TOPK_STEP_STORE_REPLAY_START 24

using namespace sfpi;

namespace ckernel {
namespace sfpu {
static std::int32_t topk_replay_init = 0;

// Tie-break polarity for the stable compare-exchange. A property of the GLOBAL sort order, not
// of any one call's sort direction, so it is a template parameter of the network entry points.
enum class TopkTieOrder : std::uint8_t { Unset, Ascending, Descending };

inline void set_dst_write_addr(std::uint32_t addr) {
    LLK_ASSERT(addr < DEST_REGISTER_HALF_SIZE, "Address overflow in set_dst_write_addr");
    std::uint32_t dst_index = addr + get_dest_buffer_base();
    TT_SETC16(DEST_TARGET_REG_CFG_MATH_Offset_ADDR32, dst_index);
}

// UInt16 values in 32-bit DEST (fp32_dest_acc_en): datum lives in the low 16 bits with garbage in the
// high half (#50215 / bit-11 removal). Sort/topk must INT32-load values, clear the high bits before
// compare-swap, and SFPSTORE mode-9 before pack so the packer reads the high half. Gated by
// TOPK_UINT16_FP32_DEST from the sort program factory when values are UInt16 and indices force 32-bit DEST.
#if defined(TOPK_UINT16_FP32_DEST) && TOPK_UINT16_FP32_DEST
constexpr bool TOPK_UINT16_IN_FP32_DEST = true;
#else
constexpr bool TOPK_UINT16_IN_FP32_DEST = false;
#endif

// SFPSTORE mode 9 (SFPSTORE_MOD0_FMT_LO16): low→high 16-bit so packer sees UInt16 in 32-bit DEST.
constexpr std::uint32_t TOPK_SFPSTORE_MODE_PACK_UINT16 = 9;

// Low half of a 32-bit DEST word: the u16 datum under #50215 garbage, the u16 index half of a
// fused [bf16|u16] key, and the fused tie-complement operand.
constexpr std::uint32_t TOPK_LO16_MASK = 0x0000FFFF;

// All lanes enabled, CC result true. A macro, not a function: some sites sit inside replay-record windows.
#define TOPK_SFPENCC_ALL_LANES_ON() TTI_SFPENCC(sfpi::SFPENCC_IMM12_BOTH, 0, 0, sfpi::SFPENCC_MOD1_EI_RI)

// Rank-stamped keys carry a TAG_BITS-wide rank tag in the value word's low bits: 16 for bf16 values
// (the whole low half is free), 6..15 for fp32 keys whose low mantissa bits are known to be zero.
template <std::uint32_t TAG_BITS>
constexpr std::uint32_t topk_tag_mask() {
    static_assert(TAG_BITS >= 6 && TAG_BITS <= 16, "rank tag field must be 6..16 bits (a 64-rank chain needs 6)");
    return (1u << TAG_BITS) - 1u;
}

// LREG14 <- ~tag mask: the SFPAND operand that clears a stale tag field without loads mid-sweep.
template <std::uint32_t TAG_BITS>
inline void _topk_load_tag_clear_mask_() {
    constexpr std::uint32_t clear_mask = ~topk_tag_mask<TAG_BITS>();
    _sfpu_load_config32_(p_sfpu::LREG14, clear_mask >> 16, clear_mask & 0xFFFF);
}

// Fused-key mode (FUSED template parameter on the drivers below): the network sorts opaque
// [bf16|u16] packed words that live only in the value region — index loads/stores disappear
// (half the DEST traffic) and every value access must be raw INT32, because a float-mode store
// denormal-flushes 0x0000xxxx keys (value +0.0), silently erasing the index bits.

// 32 SFPU vectors cover one 32-bit DEST tile at addresses 0,2,...,62. Explicit offsets on
// ADDR_MOD_7 (topk's incr=0 bank) avoid mutating ADDR_MOD_6 used for alt-stores.
// tile_index / store_mode are template parameters so the leaf uses TTI_SFPLOAD/TTI_SFPSTORE
// (ISA-immediate encoding); no RISC-V setup for the operand registers per vector.
#define TOPK_UINT16_STRIP_VEC(base, off, store_mode)                                  \
    TTI_SFPLOAD(p_sfpu::LREG0, InstrModLoadStore::INT32, ADDR_MOD_7, (base) + (off)); \
    TTI_SFPAND(0, p_sfpu::LREG12, p_sfpu::LREG0, 0);                                  \
    TTI_SFPSTORE(p_sfpu::LREG0, store_mode, ADDR_MOD_7, (base) + (off))

template <std::uint32_t tile_index, std::uint32_t store_mode>
inline void topk_uint16_strip_tile() {
    constexpr std::uint32_t base = tile_index * 64;
    TOPK_UINT16_STRIP_VEC(base, 0, store_mode);
    TOPK_UINT16_STRIP_VEC(base, 2, store_mode);
    TOPK_UINT16_STRIP_VEC(base, 4, store_mode);
    TOPK_UINT16_STRIP_VEC(base, 6, store_mode);
    TOPK_UINT16_STRIP_VEC(base, 8, store_mode);
    TOPK_UINT16_STRIP_VEC(base, 10, store_mode);
    TOPK_UINT16_STRIP_VEC(base, 12, store_mode);
    TOPK_UINT16_STRIP_VEC(base, 14, store_mode);
    TOPK_UINT16_STRIP_VEC(base, 16, store_mode);
    TOPK_UINT16_STRIP_VEC(base, 18, store_mode);
    TOPK_UINT16_STRIP_VEC(base, 20, store_mode);
    TOPK_UINT16_STRIP_VEC(base, 22, store_mode);
    TOPK_UINT16_STRIP_VEC(base, 24, store_mode);
    TOPK_UINT16_STRIP_VEC(base, 26, store_mode);
    TOPK_UINT16_STRIP_VEC(base, 28, store_mode);
    TOPK_UINT16_STRIP_VEC(base, 30, store_mode);
    TOPK_UINT16_STRIP_VEC(base, 32, store_mode);
    TOPK_UINT16_STRIP_VEC(base, 34, store_mode);
    TOPK_UINT16_STRIP_VEC(base, 36, store_mode);
    TOPK_UINT16_STRIP_VEC(base, 38, store_mode);
    TOPK_UINT16_STRIP_VEC(base, 40, store_mode);
    TOPK_UINT16_STRIP_VEC(base, 42, store_mode);
    TOPK_UINT16_STRIP_VEC(base, 44, store_mode);
    TOPK_UINT16_STRIP_VEC(base, 46, store_mode);
    TOPK_UINT16_STRIP_VEC(base, 48, store_mode);
    TOPK_UINT16_STRIP_VEC(base, 50, store_mode);
    TOPK_UINT16_STRIP_VEC(base, 52, store_mode);
    TOPK_UINT16_STRIP_VEC(base, 54, store_mode);
    TOPK_UINT16_STRIP_VEC(base, 56, store_mode);
    TOPK_UINT16_STRIP_VEC(base, 58, store_mode);
    TOPK_UINT16_STRIP_VEC(base, 60, store_mode);
    TOPK_UINT16_STRIP_VEC(base, 62, store_mode);
}

#undef TOPK_UINT16_STRIP_VEC

inline void topk_uint16_clear_value_tiles_high_bits() {
    if constexpr (TOPK_UINT16_IN_FP32_DEST) {
        sfpi::vConstIntPrgm0 = TOPK_LO16_MASK;
        set_dst_write_addr(0);
        TTI_SETRWC(p_setrwc::CLR_NONE, 0, 0, 0, 0, p_setrwc::SET_D);
        topk_uint16_strip_tile<0, static_cast<std::uint32_t>(InstrModLoadStore::INT32)>();
        topk_uint16_strip_tile<1, static_cast<std::uint32_t>(InstrModLoadStore::INT32)>();
        set_dst_write_addr(0);
        TTI_SETRWC(p_setrwc::CLR_NONE, 0, 0, 0, 0, p_setrwc::SET_D);
    }
}

inline void topk_uint16_prepare_value_tile_for_pack(std::uint32_t dst_tile_index) {
    if constexpr (TOPK_UINT16_IN_FP32_DEST) {
        TOPK_SFPENCC_ALL_LANES_ON();  // the constant write and the strip sweep are lane-predicated
        sfpi::vConstIntPrgm0 = TOPK_LO16_MASK;
        TTI_STALLWAIT(p_stall::STALL_SFPU, p_stall::MATH);
        set_dst_write_addr(0);
        TTI_SETRWC(p_setrwc::CLR_NONE, 0, 0, 0, 0, p_setrwc::SET_D);
        if (dst_tile_index == 0) {
            topk_uint16_strip_tile<0, TOPK_SFPSTORE_MODE_PACK_UINT16>();
        } else {
            LLK_ASSERT(dst_tile_index == 1, "prepare_value_tile_for_pack expects dst tile 0 or 1");
            topk_uint16_strip_tile<1, TOPK_SFPSTORE_MODE_PACK_UINT16>();
        }
        set_dst_write_addr(0);
    } else {
        (void)dst_tile_index;
    }
}

// Ungated variant for the fused-key final extraction: a u16 datum transposed into 32-bit DEST
// lands in the low half with stale garbage above it, while the packer reads the high half.
// Strip the garbage and move the datum up (SFPSTORE mode 9). Runs on MATH while DEST is acquired,
// after the transpose has drained.
inline void _topk_uint16_move_dest_tile_to_pack_half_(std::uint32_t dst_tile_index) {
    TOPK_SFPENCC_ALL_LANES_ON();  // the constant write and the strip sweep are lane-predicated
    sfpi::vConstIntPrgm0 = TOPK_LO16_MASK;
    TTI_STALLWAIT(p_stall::STALL_SFPU, p_stall::MATH);
    set_dst_write_addr(0);
    TTI_SETRWC(p_setrwc::CLR_NONE, 0, 0, 0, 0, p_setrwc::SET_D);
    switch (dst_tile_index) {
        case 0: topk_uint16_strip_tile<0, TOPK_SFPSTORE_MODE_PACK_UINT16>(); break;
        case 1: topk_uint16_strip_tile<1, TOPK_SFPSTORE_MODE_PACK_UINT16>(); break;
        case 2: topk_uint16_strip_tile<2, TOPK_SFPSTORE_MODE_PACK_UINT16>(); break;
        default:
            LLK_ASSERT(dst_tile_index == 3, "move_dest_tile_to_pack_half expects dst tile 0..3");
            topk_uint16_strip_tile<3, TOPK_SFPSTORE_MODE_PACK_UINT16>();
            break;
    }
    set_dst_write_addr(0);
}

// Fused-key stable topk. Each datum becomes one 32-bit word: the bf16 value in the high half, its
// u16 index in the low half. SFPSWAP compares words by sign and magnitude, so equal values are
// ordered by the index bits and the plain unstable network sorts stably. So that the LOWER index
// wins a tie in the requested direction, the index is complemented (XOR 0xFFFF) for positive values
// when sorting descending and for negative values when sorting ascending.
// Needs 32-bit DEST and raw INT32 loads/stores. Fuse each newly loaded pair of tiles once, after
// they are transposed into DEST and before their local sort; defuse each output tile once.
template <bool largest>
inline void _topk_fuse_tile_() {
    // Lanes-on FIRST: the constant programming below goes through the SFPCONFIG path, which is
    // lane-PREDICATED (and clobbers LREG0 transiently) — programmed under a partially-enabled
    // ambient CC state, disabled lanes would keep stale LREG12 bits and the mask/complement would
    // silently misfire in exactly those lanes.
    TOPK_SFPENCC_ALL_LANES_ON();
    sfpi::vConstIntPrgm0 = TOPK_LO16_MASK;

    set_dst_write_addr(0);
    TTI_SETRWC(p_setrwc::CLR_NONE, 0, 0, 0, 0, p_setrwc::SET_D);

    // 9-slot body: one 32-lane vector per replay. The XOR complement runs only in lanes selected
    // by the value-sign test; the AND mask and the OR must be unconditional, hence the bracketing.
    load_replay_buf<Exec>(0, 9, [] {
        TTI_SFPLOAD(p_sfpu::LREG0, InstrModLoadStore::INT32, ADDR_MOD_7, 0);    // value [bf16|0x0000]
        TTI_SFPLOAD(p_sfpu::LREG1, InstrModLoadStore::INT32, ADDR_MOD_7, 128);  // index [garbage|u16]
        TTI_SFPAND(0, p_sfpu::LREG12, p_sfpu::LREG1, 0);                        // L1 &= 0x0000FFFF (#50215)
        TTI_SFPSETCC(0, p_sfpu::LREG0, 0, largest ? sfpi::SFPSETCC_MOD1_LREG_GTE0 : sfpi::SFPSETCC_MOD1_LREG_LT0);
        TTI_SFPXOR(0, p_sfpu::LREG12, p_sfpu::LREG1, 0);  // complement enabled lanes
        TOPK_SFPENCC_ALL_LANES_ON();                      // all lanes back on
        TTI_SFPOR(0, p_sfpu::LREG1, p_sfpu::LREG0, 0);    // L0 |= L1 -> packed key
        TTI_SFPSTORE(p_sfpu::LREG0, InstrModLoadStore::INT32, ADDR_MOD_7, 0);
        TTI_INCRWC(0, 2, 0, 0);  // next 32-lane vector (Matrix-unit issue, free vs the SFPU port)
    });
    for (int i = 1; i < 64; i++) {
        TTI_REPLAY(0, 9, 0, 0);
    }

    set_dst_write_addr(0);
    TTI_SETRWC(p_setrwc::CLR_NONE, 0, 0, 0, 0, p_setrwc::SET_D);

    // Slots 0..8 now hold the fuse body; make the network re-record its cached windows.
    topk_replay_init = 0;
}

template <bool largest, std::uint32_t index_store_mode = static_cast<std::uint32_t>(InstrModLoadStore::INT32)>
inline void _topk_defuse_tile_(const int num_tiles) {
    // Lanes-on FIRST — the constant write is lane-predicated (see _topk_fuse_tile_).
    TOPK_SFPENCC_ALL_LANES_ON();
    sfpi::vConstIntPrgm0 = TOPK_LO16_MASK;

    set_dst_write_addr(0);
    TTI_SETRWC(p_setrwc::CLR_NONE, 0, 0, 0, 0, p_setrwc::SET_D);

    // 10-slot body. The sign test runs on the packed word BEFORE its halves are cleared: bit 31
    // is the fused value's sign (the network moves whole words raw), so the same predicate as the
    // fuse selects the same lanes — the complement is self-inverse.
    load_replay_buf<Exec>(0, 10, [] {
        TTI_SFPLOAD(p_sfpu::LREG0, InstrModLoadStore::INT32, ADDR_MOD_7, 0);  // packed [bf16|idx']
        TTI_SFPMOV(0, p_sfpu::LREG0, p_sfpu::LREG1, 0);
        TTI_SFPSETCC(0, p_sfpu::LREG0, 0, largest ? sfpi::SFPSETCC_MOD1_LREG_GTE0 : sfpi::SFPSETCC_MOD1_LREG_LT0);
        TTI_SFPXOR(0, p_sfpu::LREG12, p_sfpu::LREG1, 0);  // un-complement lo16
        TOPK_SFPENCC_ALL_LANES_ON();
        TTI_SFPLOADI(p_sfpu::LREG1, sfpi::SFPLOADI_MOD0_UPPER, 0);  // L1 = [0x0000|u16 idx]
        TTI_SFPLOADI(p_sfpu::LREG0, sfpi::SFPLOADI_MOD0_LOWER, 0);  // L0 = [bf16|0x0000] (exact bf16 pack)
        TTI_SFPSTORE(p_sfpu::LREG0, InstrModLoadStore::INT32, ADDR_MOD_7, 0);
        TTI_SFPSTORE(p_sfpu::LREG1, index_store_mode, ADDR_MOD_7, 128);  // index region restored
        TTI_INCRWC(0, 2, 0, 0);
    });
    const int n = 32 * num_tiles;
    for (int i = 1; i < n; i++) {
        TTI_REPLAY(0, 10, 0, 0);
    }

    set_dst_write_addr(0);
    TTI_SETRWC(p_setrwc::CLR_NONE, 0, 0, 0, 0, p_setrwc::SET_D);

    topk_replay_init = 0;
}

// =============================================================================
//  Rank-stamped stable topk (RANK_STAMPED)
// =============================================================================
//
// Stable topk beyond the u16 index limit: the value words' free low 16 bits
// carry a sign-conditioned LOCAL RANK tag while the true (u32) index tiles
// keep riding the index-tracking swaps at DEST offset 128. The plain UNSTABLE
// SFPSWAP network then sorts distinct packed keys:
//
//     value word = [bf16 value | rank XOR (0xFFFF iff value_pos XNOR largest)]
//
// Under the raw sign-magnitude compare, key order within an equal-value class
// equals ascending-rank order along the GLOBAL sort direction (and the mirror
// order in the flipped direction) for both value signs -- the same
// conditioning the fused-key engine applies to its u16 index tag, with a
// local rank standing in for the index that no longer fits 16 bits.
//
// Ranks are LOCAL and are re-derived at every stamping point:
//   * once per freshly transposed 2-tile slab, before the local sort:
//     rank = the datum's 64-sequence position (`_topk_stamp_local_positions_`).
//     Both live callers satisfy the precondition "storage position order ==
//     ascending global index among equal values": a fresh slab trivially
//     (position IS the width offset), and the single-core insertion
//     accumulator inductively (it is re-sorted stably each round and covers
//     strictly lower width chunks than the incoming tile).
//   * before every compare inside the merge: rank = position within the
//     k-run; the LEFT run (always sorted in the global direction and always
//     the lower global-index range in the classic merge tree) takes
//     [0, min(k, 32)) -- every in-tree merge is a single call per tile pair,
//     so the left-run base is always 0 (a K=64 split-call variant would need
//     a per-call rank base plumbed back in) -- the RIGHT (mirror-direction)
//     run is complemented through 2K-1 into the disjoint upper range. Folded
//     into `_bitonic_topk_merge<..., RANK_STAMPED>`.
//   * rebuild needs nothing: it inherits distinct, correctly tie-ordered
//     tags from the preceding merge (value tiles travel as raw 32-bit words
//     through Float32-format CBs, exactly like fused packed keys).
// The stale tags are stripped (`_topk_strip_rank_tags_`) after the final
// transpose, before the value pack, which would otherwise RNE-round on them.
//
// Requires 32-bit DEST: every value load/store switches to raw INT32 (a
// float-mode store would denormal-flush 0x0000xxxx tagged words -- the fused
// rule), and the index tiles use the INT32 arm the u32 index path already has.
//
// TEN-2932 discipline (index-tracking mode is ON): the merge-time stamp runs
// AFTER the true indices are loaded into LREG4/5, so it must not issue any
// SFPLOAD/SFPLOADI to LREG0..3 (loads capture into LREG4..7); its low-16
// clear is an SFPAND against LREG14 = 0xFFFF0000 and every op is an ALU
// write to LREG0..3 or a programmable-constant read. The standalone sweeps
// below run while LREG4..7 are dead, so their load captures are harmless.

// Stamp one value tile (dst tile 0 or 1) with sign-conditioned rank tags rank_base + [0, 32) in a
// TAG_BITS-wide field (see topk_tag_mask). rank_base must be a multiple of 32 and rank_base + 31
// must fit the field. Clobbers LREG0..2 and leaves all lanes enabled.
template <bool largest, std::uint32_t TAG_BITS = 16>
inline void _topk_stamp_tile_rank_range_(std::uint32_t dst_tile_index, std::uint32_t rank_base) {
    constexpr std::uint32_t TAG_MASK = topk_tag_mask<TAG_BITS>();
    // Lanes-on FIRST -- the constant programming below goes through the
    // lane-PREDICATED SFPCONFIG path (see _topk_fuse_tile_).
    TOPK_SFPENCC_ALL_LANES_ON();
    sfpi::vConstIntPrgm0 = TAG_MASK;  // LREG12: tag complement operand
    if constexpr (TAG_BITS != 16) {
        _topk_load_tag_clear_mask_<TAG_BITS>();  // a narrow field is cleared by SFPAND, not SFPLOADI LOWER 0
    }

    LLK_ASSERT(dst_tile_index <= 1, "stamp_tile_rank_range expects dst tile 0 or 1");
    LLK_ASSERT((rank_base & 31u) == 0u, "stamp_tile_rank_range expects rank_base to be a multiple of 32");
    LLK_ASSERT(rank_base <= TAG_MASK - 31u, "stamp_tile_rank_range expects rank_base + 31 to fit in the tag field");
    set_dst_write_addr(dst_tile_index * 64);  // one 32-bit tile = 64 SFPLOAD address units
    TTI_SETRWC(p_setrwc::CLR_NONE, 0, 0, 0, 0, p_setrwc::SET_D);

    // Per-lane rank base: an SFPLOAD vector covers 4 consecutive Dst rows
    // (lane j reads row rwc + j/8), and consecutive rows within a 16-row face
    // are consecutive sequence positions. LTILEID = 2*j, so j>>3 = LTILEID>>4.
    TTI_SFPMOV(0, p_sfpu::LTILEID, p_sfpu::LREG2, 0);
    TTI_SFPSHFT((-4) & 0xFFF, 0, p_sfpu::LREG2, 1);
    if (rank_base != 0) {
        // Fold the runtime base into the iota register (disjoint bits: iota < 32).
        TT_SFPLOADI(p_sfpu::LREG1, sfpi::SFPLOADI_MOD0_USHORT, rank_base);
        TTI_SFPOR(0, p_sfpu::LREG1, p_sfpu::LREG2, 0);
    }

    for (int g = 0; g < 16; g++)  // 4-row groups across the tile
    {
        for (int parity = 0; parity < 2; parity++)  // even / odd Dst columns
        {
            TTI_SFPLOAD(p_sfpu::LREG0, InstrModLoadStore::INT32, ADDR_MOD_7, 0);
            if constexpr (TAG_BITS == 16) {
                TTI_SFPLOADI(p_sfpu::LREG0, sfpi::SFPLOADI_MOD0_LOWER, 0);  // clear stale lo16 -> [bf16|0]
            } else {
                TTI_SFPAND(0, p_sfpu::LREG14, p_sfpu::LREG0, 0);  // clear the stale tag field only
            }
            // -0.0 -> +0.0: (w << 1) == 0 exactly for the two zero encodings.
            TTI_SFPMOV(0, p_sfpu::LREG0, p_sfpu::LREG1, 0);
            TTI_SFPSHFT(1, 0, p_sfpu::LREG1, 1);
            TTI_SFPSETCC(0, p_sfpu::LREG1, 0, sfpi::SFPSETCC_MOD1_LREG_EQ0);
            TTI_SFPLOADI(p_sfpu::LREG0, sfpi::SFPLOADI_MOD0_UPPER, 0);  // zero lanes -> +0.0
            TOPK_SFPENCC_ALL_LANES_ON();
            // Tag with the sequence position, sign-conditioned.
            TTI_SFPOR(0, p_sfpu::LREG2, p_sfpu::LREG0, 0);
            TTI_SFPSETCC(0, p_sfpu::LREG0, 0, largest ? sfpi::SFPSETCC_MOD1_LREG_GTE0 : sfpi::SFPSETCC_MOD1_LREG_LT0);
            TTI_SFPXOR(0, p_sfpu::LREG12, p_sfpu::LREG0, 0);
            TOPK_SFPENCC_ALL_LANES_ON();
            TTI_SFPSTORE(p_sfpu::LREG0, InstrModLoadStore::INT32, ADDR_MOD_7, 0);
            TTI_INCRWC(0, 2, 0, 0);
        }
        // Advance the rank base to the next 4-row group: +4 within a face;
        // when the group crosses into the paired face of the SAME sequence
        // positions (rows 16..31 hold positions 0..15 of the other column
        // half), rewind by 12 instead.
        if ((g & 7) == 3) {
            TTI_SFPIADD(
                (-12) & 0xFFF, p_sfpu::LREG2, p_sfpu::LREG2, sfpi::SFPIADD_MOD1_ARG_IMM | sfpi::SFPIADD_MOD1_CC_NONE);
        } else {
            TTI_SFPIADD(4, p_sfpu::LREG2, p_sfpu::LREG2, sfpi::SFPIADD_MOD1_ARG_IMM | sfpi::SFPIADD_MOD1_CC_NONE);
        }
    }

    set_dst_write_addr(0);
    TTI_SETRWC(p_setrwc::CLR_NONE, 0, 0, 0, 0, p_setrwc::SET_D);
}

// Stamp the 2-tile slab's value words with their sign-conditioned sequence
// position (rank 0..63 per 64-datum column), clearing any stale low bits, and
// fold -0.0 into the +0.0 tie class on the way (torch treats +-0 as ONE tie
// class broken by index; the raw sign-magnitude compare would otherwise order
// all -0.0 strictly below all +0.0). Every datum enters the sort through
// exactly one local-sort call, so this single sweep canonicalizes the whole
// sort. Clobbers LREG0..2 and the lane enables (left fully enabled).
template <bool largest, std::uint32_t TAG_BITS = 16>
inline void _topk_stamp_local_positions_() {
    _topk_stamp_tile_rank_range_<largest, TAG_BITS>(0 /*dst_tile_index*/, 0 /*rank_base*/);
    _topk_stamp_tile_rank_range_<largest, TAG_BITS>(1 /*dst_tile_index*/, 32 /*rank_base*/);
}

// Clear the low TAG_BITS bits (stale rank tags) of one value tile, leaving exact
// [bf16|0x0000] words so the following Float32->bf16 pack cannot RNE-round on
// tag bits. Runs on MATH while DEST is acquired, after the final transpose
// back to row layout has drained (same calling convention as
// _topk_uint16_move_dest_tile_to_pack_half_, and reusing its sweep with the
// complementary mask in LREG12). LREG4..7 are dead here, so nothing tracked
// is at risk. Leaves LREG12 holding the strip mask -- every stamp/merge/fuse
// entry reprograms LREG12 defensively.
template <std::uint32_t TAG_BITS = 16>
inline void _topk_strip_rank_tags_(std::uint32_t dst_tile_index) {
    TOPK_SFPENCC_ALL_LANES_ON();
    sfpi::vConstIntPrgm0 = ~topk_tag_mask<TAG_BITS>();  // keep the value bits, clear the rank tag field
    TTI_STALLWAIT(p_stall::STALL_SFPU, p_stall::MATH);
    set_dst_write_addr(0);
    TTI_SETRWC(p_setrwc::CLR_NONE, 0, 0, 0, 0, p_setrwc::SET_D);
    if (dst_tile_index == 0) {
        topk_uint16_strip_tile<0, static_cast<std::uint32_t>(InstrModLoadStore::INT32)>();
    } else {
        LLK_ASSERT(dst_tile_index == 1, "strip_rank_tags expects dst tile 0 or 1");
        topk_uint16_strip_tile<1, static_cast<std::uint32_t>(InstrModLoadStore::INT32)>();
    }
    set_dst_write_addr(0);
}

// uint16 index tile in 32-bit DEST: rotate the [0|idx] integer into the high half the packer reads.
inline void _topk_finalize_hi16_index_tile_(std::uint32_t dst_tile_index) {
    TOPK_SFPENCC_ALL_LANES_ON();
    TTI_STALLWAIT(p_stall::STALL_SFPU, p_stall::MATH);
    set_dst_write_addr(0);
    TTI_SETRWC(p_setrwc::CLR_NONE, 0, 0, 0, 0, p_setrwc::SET_D);
    const std::uint32_t base = dst_tile_index * 64;
    for (std::uint32_t off = base; off < base + 64; off += 2) {
        TT_SFPLOAD(p_sfpu::LREG0, InstrModLoadStore::INT32, ADDR_MOD_7, off);
        TT_SFPSTORE(p_sfpu::LREG0, TOPK_SFPSTORE_MODE_PACK_UINT16, ADDR_MOD_7, off);
    }
    set_dst_write_addr(0);
    TTI_SETRWC(p_setrwc::CLR_NONE, 0, 0, 0, 0, p_setrwc::SET_D);
}

// DEST row holding run position `pos`. Rows are contiguous within a face (FACE_R_DIM of them)
// and the next face starts 32 rows on, so a flat position splits into an in-face row and a face
// stride. The merge's run-to-run re-base maps its run origin through here too.
inline std::uint32_t topk_dest_row_of_pos(std::uint32_t pos) {
    constexpr std::uint32_t rows_per_face_pair = 32;  // two 16-row faces of the tile pair
    return (pos & (FACE_R_DIM - 1)) + (pos / FACE_R_DIM) * rows_per_face_pair;
}

// Loads one 8-datum group: two value registers `dist` DEST rows apart, plus the paired index
// registers when the indices live in their own tiles. Addresses are Imm10 + RWC.Dst, so the
// caller positions the group by walking RWC.Dst.
template <bool is_fp32_dest_acc_en, bool FUSED = false, bool RANK_STAMPED = false>
inline void bitonic_topk_load8(std::uint32_t dist) {
    constexpr std::uint32_t dst_indices_offset = 128;  // 2 tile x 64 rows per tile
    constexpr InstrModLoadStore instr_mod_index =
        is_fp32_dest_acc_en ? InstrModLoadStore::INT32 : InstrModLoadStore::UINT16;
    constexpr InstrModLoadStore instr_mod_value =
        (TOPK_UINT16_IN_FP32_DEST || FUSED || RANK_STAMPED) ? InstrModLoadStore::INT32 : InstrModLoadStore::DEFAULT;

    // Load 16 consecutive numbers
    TTI_SFPLOAD(p_sfpu::LREG0, instr_mod_value, ADDR_MOD_7, 0);
    TT_SFPLOAD(p_sfpu::LREG1, instr_mod_value, ADDR_MOD_7, dist);

    if constexpr (!FUSED) {
        // Load 16 consecutive indices
        TTI_SFPLOAD(p_sfpu::LREG4, instr_mod_index, ADDR_MOD_7, dst_indices_offset);
        TT_SFPLOAD(p_sfpu::LREG5, instr_mod_index, ADDR_MOD_7, dst_indices_offset + dist);
    }
}

// Stores the group bitonic_topk_load8 loaded, to the same rows. alt_addr_mod puts the last
// store on ADDR_MOD_6 so its dest increment walks RWC.Dst onto the next group, saving the
// separate INCRWC; the caller owns ADDR_MOD_6's increment and must restore the dest += 2
// invariant on the way out.
template <bool is_fp32_dest_acc_en, bool FUSED = false, bool RANK_STAMPED = false, bool alt_addr_mod = false>
inline void bitonic_topk_store8(std::uint32_t dist) {
    constexpr std::uint32_t dst_indices_offset = 128;  // 2 tile x 64 rows per tile
    constexpr InstrModLoadStore instr_mod_index =
        is_fp32_dest_acc_en ? InstrModLoadStore::INT32 : InstrModLoadStore::UINT16;
    constexpr InstrModLoadStore instr_mod_value =
        (TOPK_UINT16_IN_FP32_DEST || FUSED || RANK_STAMPED) ? InstrModLoadStore::INT32 : InstrModLoadStore::DEFAULT;

    // The walk rides the last store of the group: LREG1 when fused, LREG5 otherwise.
    constexpr std::uint32_t last_value_mod = (FUSED && alt_addr_mod) ? ADDR_MOD_6 : ADDR_MOD_7;
    constexpr std::uint32_t last_index_mod = alt_addr_mod ? ADDR_MOD_6 : ADDR_MOD_7;

    // Store 16 consecutive numbers
    TTI_SFPSTORE(p_sfpu::LREG0, instr_mod_value, ADDR_MOD_7, 0);
    TT_SFPSTORE(p_sfpu::LREG1, instr_mod_value, last_value_mod, dist);

    if constexpr (!FUSED) {
        // Store 16 consecutive indices
        TTI_SFPSTORE(p_sfpu::LREG4, instr_mod_index, ADDR_MOD_7, dst_indices_offset);
        TT_SFPSTORE(p_sfpu::LREG5, instr_mod_index, last_index_mod, dst_indices_offset + dist);
    }
}

// Instructions issued by bitonic_topk_load8 / bitonic_topk_store8 each.
template <bool FUSED>
constexpr int bitonic_topk_ldst8_count = FUSED ? 2 : 4;

template <bool is_fp32_dest_acc_en, bool FUSED = false, bool RANK_STAMPED = false>
inline void bitonic_topk_load16(std::uint32_t dist0, std::uint32_t dist1) {
    constexpr std::uint32_t dst_indices_offset = 128;  // 2 tile x 64 rows per tile
    constexpr InstrModLoadStore instr_mod_index =
        is_fp32_dest_acc_en ? InstrModLoadStore::INT32 : InstrModLoadStore::UINT16;
    constexpr InstrModLoadStore instr_mod_value =
        (TOPK_UINT16_IN_FP32_DEST || FUSED || RANK_STAMPED) ? InstrModLoadStore::INT32 : InstrModLoadStore::DEFAULT;

    // Load 16 consecutive numbers
    TTI_SFPLOAD(p_sfpu::LREG0, instr_mod_value, ADDR_MOD_7, 0);
    if ((dist0 == 4) && (dist1 == 8)) {
        TTI_SFPLOAD(p_sfpu::LREG1, instr_mod_value, ADDR_MOD_7, 4);
        TTI_SFPLOAD(p_sfpu::LREG2, instr_mod_value, ADDR_MOD_7, 8);
        TTI_SFPLOAD(p_sfpu::LREG3, instr_mod_value, ADDR_MOD_7, 12);
    } else {
        TT_SFPLOAD(p_sfpu::LREG1, instr_mod_value, ADDR_MOD_7, 0 + dist0);
        TT_SFPLOAD(p_sfpu::LREG2, instr_mod_value, ADDR_MOD_7, dist1);
        TT_SFPLOAD(p_sfpu::LREG3, instr_mod_value, ADDR_MOD_7, dist1 + dist0);
    }

    if constexpr (!FUSED) {
        // Load 16 consecutive indices
        TTI_SFPLOAD(p_sfpu::LREG4, instr_mod_index, ADDR_MOD_7, dst_indices_offset + 0);
        if ((dist0 == 4) && (dist1 == 8)) {
            TTI_SFPLOAD(p_sfpu::LREG5, instr_mod_index, ADDR_MOD_7, dst_indices_offset + 4);
            TTI_SFPLOAD(p_sfpu::LREG6, instr_mod_index, ADDR_MOD_7, dst_indices_offset + 8);
            TTI_SFPLOAD(p_sfpu::LREG7, instr_mod_index, ADDR_MOD_7, dst_indices_offset + 12);
        } else {
            TT_SFPLOAD(p_sfpu::LREG5, instr_mod_index, ADDR_MOD_7, dst_indices_offset + 0 + dist0);
            TT_SFPLOAD(p_sfpu::LREG6, instr_mod_index, ADDR_MOD_7, dst_indices_offset + dist1);
            TT_SFPLOAD(p_sfpu::LREG7, instr_mod_index, ADDR_MOD_7, dst_indices_offset + dist1 + dist0);
        }
    }
}

template <bool is_fp32_dest_acc_en, bool alt_addr_mod = false, bool FUSED = false, bool RANK_STAMPED = false>
inline void bitonic_topk_store16(std::uint32_t dist0, std::uint32_t dist1) {
    constexpr std::uint32_t dst_indices_offset = 128;  // 2 tile x 64 rows per tile
    constexpr InstrModLoadStore instr_mod_index =
        is_fp32_dest_acc_en ? InstrModLoadStore::INT32 : InstrModLoadStore::UINT16;
    constexpr InstrModLoadStore instr_mod_value =
        (TOPK_UINT16_IN_FP32_DEST || FUSED || RANK_STAMPED) ? InstrModLoadStore::INT32 : InstrModLoadStore::DEFAULT;

    // Load 16 consecutive numbers
    TTI_SFPSTORE(p_sfpu::LREG0, instr_mod_value, ADDR_MOD_7, 0);
    if ((dist0 == 4) && (dist1 == 8)) {
        TTI_SFPSTORE(p_sfpu::LREG1, instr_mod_value, ADDR_MOD_7, 4);
        TTI_SFPSTORE(p_sfpu::LREG2, instr_mod_value, ADDR_MOD_7, 8);
        TTI_SFPSTORE(p_sfpu::LREG3, instr_mod_value, (FUSED && alt_addr_mod) ? ADDR_MOD_6 : ADDR_MOD_7, 12);
    } else {
        TT_SFPSTORE(p_sfpu::LREG1, instr_mod_value, ADDR_MOD_7, 0 + dist0);
        TT_SFPSTORE(p_sfpu::LREG2, instr_mod_value, ADDR_MOD_7, dist1);
        TT_SFPSTORE(p_sfpu::LREG3, instr_mod_value, (FUSED && alt_addr_mod) ? ADDR_MOD_6 : ADDR_MOD_7, dist1 + dist0);
    }

    if constexpr (!FUSED) {
        // Load 16 consecutive indices
        TTI_SFPSTORE(p_sfpu::LREG4, instr_mod_index, ADDR_MOD_7, dst_indices_offset + 0);
        if ((dist0 == 4) && (dist1 == 8)) {
            TTI_SFPSTORE(p_sfpu::LREG5, instr_mod_index, ADDR_MOD_7, dst_indices_offset + 4);
            TTI_SFPSTORE(p_sfpu::LREG6, instr_mod_index, ADDR_MOD_7, dst_indices_offset + 8);
            TTI_SFPSTORE(
                p_sfpu::LREG7, instr_mod_index, alt_addr_mod ? ADDR_MOD_6 : ADDR_MOD_7, dst_indices_offset + 12);
        } else {
            TT_SFPSTORE(p_sfpu::LREG5, instr_mod_index, ADDR_MOD_7, dst_indices_offset + 0 + dist0);
            TT_SFPSTORE(p_sfpu::LREG6, instr_mod_index, ADDR_MOD_7, dst_indices_offset + dist1);
            TT_SFPSTORE(
                p_sfpu::LREG7,
                instr_mod_index,
                alt_addr_mod ? ADDR_MOD_6 : ADDR_MOD_7,
                dst_indices_offset + dist1 + dist0);
        }
    }
}

// Phase-0 load/store windows. Replay slot 0 holds bitonic_topk_load16(4, 8) and slot 8 the
// matching alt-addr-mod bitonic_topk_store16; fused packed keys halve the footprint, so slots
// 4-7 / 12-15 simply go unused there. Two sites record them -- the stock phase-0 pass and the
// fused 32-datum window -- and every TTI_REPLAY(0, ...) / TTI_REPLAY(8, ...) in this file
// (local sort phases 0-2, the phase-5 tail, rebuild) replays exactly these bodies, so the two
// records must not drift: record through these helpers, never by hand.
// EXEC = Exec issues the body while recording it; NoExec records without issuing.
// Blackhole records only through load_replay_buf, which brackets the window with instruction
// gathering disabled.
template <ExecBool EXEC, bool is_fp32_dest_acc_en, bool FUSED, bool RANK_STAMPED>
inline void topk_record_ld16_window() {
    constexpr int ldst_count = FUSED ? 4 : 8;
    load_replay_buf<EXEC>(0 /*start*/, ldst_count, [] {
        bitonic_topk_load16<is_fp32_dest_acc_en, FUSED, RANK_STAMPED>(4 /*dist0*/, 8 /*dist1*/);
    });
}

template <ExecBool EXEC, bool is_fp32_dest_acc_en, bool FUSED, bool RANK_STAMPED>
inline void topk_record_st16_window() {
    constexpr int ldst_count = FUSED ? 4 : 8;
    load_replay_buf<EXEC>(8 /*start*/, ldst_count, [] {
        bitonic_topk_store16<is_fp32_dest_acc_en, true /*alt_addr_mod*/, FUSED, RANK_STAMPED>(4 /*dist0*/, 8 /*dist1*/);
    });
}

// Stable compare-exchange for one register pair. Values are the primary key; on exact value
// ties the paired index registers (LREG4+n tracks LREGn) are compare-exchanged so ties resolve
// by index. VD ^= VC leaves 0 only in tied lanes, providing the tie predicate; the second XOR
// restores VD. INDEX_MIN_TO_VD selects the index-swap operand order to match the sort direction.
template <std::uint32_t VC, std::uint32_t VD, std::uint32_t MODE, bool INDEX_MIN_TO_VD>
TT_ALWAYS_INLINE void topk_cmp_swap_stable_directional() {
    constexpr std::uint32_t IDX_VC = p_sfpu::LREG4 + (VC & 0x3);
    constexpr std::uint32_t IDX_VD = p_sfpu::LREG4 + (VD & 0x3);

    // Primary key: value compare-exchange.
    TTI_SFPSWAP(0, VC, VD, MODE);

    // Predicate lanes where compared values are exactly equal. Lanes-on/flags-true CC state
    // is an entry invariant established once per LLK entry point (see the STABLE_SORT branch
    // of _bitonic_topk_{phases_steps,merge,rebuild}) and re-established by the trailing
    // SFPENCC of every comparator body.
    TTI_SFPXOR(0, VC, VD, 0);
    TTI_SFPSETCC(0, VD, 0, sfpi::SFPSETCC_MOD1_LREG_EQ0);

    // Secondary key: index compare-exchange under the tie mask.
    if constexpr (INDEX_MIN_TO_VD) {
        TTI_SFPSWAP(0, IDX_VC, IDX_VD, MODE);
    } else {
        TTI_SFPSWAP(0, IDX_VD, IDX_VC, MODE);
    }
    TOPK_SFPENCC_ALL_LANES_ON();

    // Restore values after the XOR scratch operation.
    TTI_SFPXOR(0, VC, VD, 0);
}

// Instructions issued by topk_cmp_swap_stable_directional.
constexpr int topk_cmp_swap_stable_count = 6;

// Runtime-polarity wrapper for stable compare sites shared by ascending and descending sorts.
template <std::uint32_t VC, std::uint32_t VD, std::uint32_t MODE, TopkTieOrder TIE_ORDER = TopkTieOrder::Unset>
TT_ALWAYS_INLINE void topk_cmp_swap_stable_min_to_vd() {
    topk_cmp_swap_stable_directional<VC, VD, MODE, TIE_ORDER != TopkTieOrder::Descending>();
}

// Unstable ph3 body (steps 4 and 3 of one direction); replayed twice per 16-datum group.
constexpr int bitonic_topk_ph3_body_count = 5;

inline void bitonic_topk_ph3_body() {
    // Step 4
    TTI_SFPSWAP(0, p_sfpu::LREG0, p_sfpu::LREG2, p_sfpswap::ALL_ROWS_MAX);
    TTI_SFPSWAP(0, p_sfpu::LREG1, p_sfpu::LREG3, p_sfpswap::ALL_ROWS_MAX);

    // Step 3
    TTI_SFPSWAP(0, p_sfpu::LREG0, p_sfpu::LREG1, p_sfpswap::ALL_ROWS_MAX);
    TTI_SFPSWAP(0, p_sfpu::LREG2, p_sfpu::LREG3, p_sfpswap::ALL_ROWS_MAX);

    TTI_SFPTRANSP(0, 0, 0, 0);
}

template <bool STABLE_SORT, bool FUSED = false, TopkTieOrder TIE_ORDER = TopkTieOrder::Unset>
inline void bitonic_topk_ph3_st4_to_1(bool dir, bool& init_replay, int replay_start) {
    if (dir == static_cast<bool>(SortDir::ArgMin)) {
        // Full-register immediate write: 0x104 = swap reversal (bit 8) + index tracking (bit 2).
        // Fused mode has tracking OFF and must keep it off: write 0x100 / restore 0x000.
        TTI_SFPCONFIG(FUSED ? 0x100 : 0x104, 0xF, 1);  // Reverse the max/min behaviour of SWAP
        TTI_SFPNOP;
        TTI_SFPNOP;
    }

    if constexpr (STABLE_SORT) {
        // The stable sequence exceeds the replay window, so issue inline; two passes to match
        // the unstable path's record + trailing replay. Direction is handled by the SFPCONFIG
        // reversal above, so one body serves both directions.
        topk_cmp_swap_stable_min_to_vd<p_sfpu::LREG0, p_sfpu::LREG2, p_sfpswap::ALL_ROWS_MAX, TIE_ORDER>();
        topk_cmp_swap_stable_min_to_vd<p_sfpu::LREG1, p_sfpu::LREG3, p_sfpswap::ALL_ROWS_MAX, TIE_ORDER>();
        topk_cmp_swap_stable_min_to_vd<p_sfpu::LREG0, p_sfpu::LREG1, p_sfpswap::ALL_ROWS_MAX, TIE_ORDER>();
        topk_cmp_swap_stable_min_to_vd<p_sfpu::LREG2, p_sfpu::LREG3, p_sfpswap::ALL_ROWS_MAX, TIE_ORDER>();
        TTI_SFPTRANSP(0, 0, 0, 0);

        // Second pass.
        topk_cmp_swap_stable_min_to_vd<p_sfpu::LREG0, p_sfpu::LREG2, p_sfpswap::ALL_ROWS_MAX, TIE_ORDER>();
        topk_cmp_swap_stable_min_to_vd<p_sfpu::LREG1, p_sfpu::LREG3, p_sfpswap::ALL_ROWS_MAX, TIE_ORDER>();
        topk_cmp_swap_stable_min_to_vd<p_sfpu::LREG0, p_sfpu::LREG1, p_sfpswap::ALL_ROWS_MAX, TIE_ORDER>();
        topk_cmp_swap_stable_min_to_vd<p_sfpu::LREG2, p_sfpu::LREG3, p_sfpswap::ALL_ROWS_MAX, TIE_ORDER>();
        TTI_SFPTRANSP(0, 0, 0, 0);

        init_replay = false;
    } else {
        constexpr int replay_count = bitonic_topk_ph3_body_count;
        if (init_replay) {
            load_replay_buf<Exec>(replay_start, replay_count, [] { bitonic_topk_ph3_body(); });
            init_replay = false;
        } else {
            TTI_REPLAY(replay_start, replay_count, 0, 0);
        }
        TTI_REPLAY(replay_start, replay_count, 0, 0);
    }

    if (dir == static_cast<bool>(SortDir::ArgMin)) {
        TTI_SFPCONFIG(FUSED ? 0x000 : 0x004, 0xF, 1);  // Restore the max/min behaviour of SWAP
        TTI_SFPNOP;
        TTI_SFPNOP;
    }
}

template <bool STABLE_SORT, TopkTieOrder TIE_ORDER = TopkTieOrder::Unset>
inline void bitonic_topk_ph2_st3_to_1() {
    if constexpr (STABLE_SORT) {
        // Step 3
        topk_cmp_swap_stable_min_to_vd<p_sfpu::LREG0, p_sfpu::LREG1, p_sfpswap::ALL_ROWS_MAX, TIE_ORDER>();
        topk_cmp_swap_stable_min_to_vd<p_sfpu::LREG3, p_sfpu::LREG2, p_sfpswap::ALL_ROWS_MAX, TIE_ORDER>();

        TTI_SFPTRANSP(0, 0, 0, 0);

        // Step 2
        topk_cmp_swap_stable_min_to_vd<p_sfpu::LREG0, p_sfpu::LREG2, p_sfpswap::ROWS_01_MAX, TIE_ORDER>();
        topk_cmp_swap_stable_min_to_vd<p_sfpu::LREG1, p_sfpu::LREG3, p_sfpswap::ROWS_01_MAX, TIE_ORDER>();

        // Step 1
        topk_cmp_swap_stable_min_to_vd<p_sfpu::LREG0, p_sfpu::LREG1, p_sfpswap::ROWS_01_MAX, TIE_ORDER>();
        topk_cmp_swap_stable_min_to_vd<p_sfpu::LREG2, p_sfpu::LREG3, p_sfpswap::ROWS_01_MAX, TIE_ORDER>();

        TTI_SFPTRANSP(0, 0, 0, 0);
    } else {
        // Step 3
        TTI_SFPSWAP(0, p_sfpu::LREG0, p_sfpu::LREG1, p_sfpswap::ALL_ROWS_MAX);
        TTI_SFPSWAP(0, p_sfpu::LREG2, p_sfpu::LREG3, p_sfpswap::ALL_ROWS_MAX);
        TTI_SFPSWAP(0, p_sfpu::LREG2, p_sfpu::LREG3, p_sfpswap::UNCONDITIONALLY);

        TTI_SFPTRANSP(0, 0, 0, 0);

        // Step 2
        TTI_SFPSWAP(0, p_sfpu::LREG0, p_sfpu::LREG2, p_sfpswap::ROWS_01_MAX);
        TTI_SFPSWAP(0, p_sfpu::LREG1, p_sfpu::LREG3, p_sfpswap::ROWS_01_MAX);

        // Step 1
        TTI_SFPSWAP(0, p_sfpu::LREG0, p_sfpu::LREG1, p_sfpswap::ROWS_01_MAX);
        TTI_SFPSWAP(0, p_sfpu::LREG2, p_sfpu::LREG3, p_sfpswap::ROWS_01_MAX);

        TTI_SFPTRANSP(0, 0, 0, 0);
    }
}

// LEAD_TRANSP = false drops the leading SFPTRANSP for callers that already hold the
// transposed layout in LREGs (the fused phase 0..3 group of the local sort).
template <bool STABLE_SORT, TopkTieOrder TIE_ORDER = TopkTieOrder::Unset, bool LEAD_TRANSP = true>
inline void bitonic_topk_ph1_st2_to_1() {
    if constexpr (STABLE_SORT) {
        if constexpr (LEAD_TRANSP) {
            TTI_SFPTRANSP(0, 0, 0, 0);
        }

        // Step 2
        topk_cmp_swap_stable_min_to_vd<p_sfpu::LREG0, p_sfpu::LREG2, p_sfpswap::ROWS_02_MAX, TIE_ORDER>();
        topk_cmp_swap_stable_min_to_vd<p_sfpu::LREG1, p_sfpu::LREG3, p_sfpswap::ROWS_02_MAX, TIE_ORDER>();

        // Step 1
        topk_cmp_swap_stable_min_to_vd<p_sfpu::LREG0, p_sfpu::LREG1, p_sfpswap::ROWS_02_MAX, TIE_ORDER>();
        topk_cmp_swap_stable_min_to_vd<p_sfpu::LREG2, p_sfpu::LREG3, p_sfpswap::ROWS_02_MAX, TIE_ORDER>();

        TTI_SFPTRANSP(0, 0, 0, 0);
    } else {
        if constexpr (LEAD_TRANSP) {
            TTI_SFPTRANSP(0, 0, 0, 0);
        }

        // Step 2
        TTI_SFPSWAP(0, p_sfpu::LREG0, p_sfpu::LREG2, p_sfpswap::ROWS_02_MAX);
        TTI_SFPSWAP(0, p_sfpu::LREG1, p_sfpu::LREG3, p_sfpswap::ROWS_02_MAX);

        // Step 1
        TTI_SFPSWAP(0, p_sfpu::LREG0, p_sfpu::LREG1, p_sfpswap::ROWS_02_MAX);
        TTI_SFPSWAP(0, p_sfpu::LREG2, p_sfpu::LREG3, p_sfpswap::ROWS_02_MAX);

        TTI_SFPTRANSP(0, 0, 0, 0);
    }
}

// TRAIL_TRANSP = false drops the trailing SFPTRANSP when phase 1 follows in LREGs
// (its leading SFPTRANSP would undo it: Transpose4 is an involution with all lanes on).
template <bool STABLE_SORT, TopkTieOrder TIE_ORDER = TopkTieOrder::Unset, bool TRAIL_TRANSP = true>
inline void bitonic_topk_ph0_st1_to_1() {
    if constexpr (STABLE_SORT) {
        TTI_SFPTRANSP(0, 0, 0, 0);

        // Step 1
        topk_cmp_swap_stable_min_to_vd<p_sfpu::LREG0, p_sfpu::LREG1, p_sfpswap::ALL_ROWS_MAX, TIE_ORDER>();
        topk_cmp_swap_stable_min_to_vd<p_sfpu::LREG3, p_sfpu::LREG2, p_sfpswap::ALL_ROWS_MAX, TIE_ORDER>();

        if constexpr (TRAIL_TRANSP) {
            TTI_SFPTRANSP(0, 0, 0, 0);
        }
    } else {
        TTI_SFPTRANSP(0, 0, 0, 0);

        // Step 1
        TTI_SFPSWAP(0, p_sfpu::LREG0, p_sfpu::LREG1, p_sfpswap::ALL_ROWS_MAX);
        TTI_SFPSWAP(0, p_sfpu::LREG3, p_sfpu::LREG2, p_sfpswap::ALL_ROWS_MAX);

        if constexpr (TRAIL_TRANSP) {
            TTI_SFPTRANSP(0, 0, 0, 0);
        }
    }
}

template <bool STABLE_SORT, TopkTieOrder TIE_ORDER = TopkTieOrder::Unset>
inline void bitonic_topk_step_N(bool dir) {
    if constexpr (STABLE_SORT) {
        // Step N
        if (dir == static_cast<bool>(SortDir::ArgMax)) {
            topk_cmp_swap_stable_min_to_vd<p_sfpu::LREG0, p_sfpu::LREG2, p_sfpswap::ALL_ROWS_MAX, TIE_ORDER>();
            topk_cmp_swap_stable_min_to_vd<p_sfpu::LREG1, p_sfpu::LREG3, p_sfpswap::ALL_ROWS_MAX, TIE_ORDER>();
        } else {
            topk_cmp_swap_stable_min_to_vd<p_sfpu::LREG2, p_sfpu::LREG0, p_sfpswap::ALL_ROWS_MAX, TIE_ORDER>();
            topk_cmp_swap_stable_min_to_vd<p_sfpu::LREG3, p_sfpu::LREG1, p_sfpswap::ALL_ROWS_MAX, TIE_ORDER>();
        }
    } else {
        // Step N
        if (dir == static_cast<bool>(SortDir::ArgMax)) {
            TTI_SFPSWAP(0, p_sfpu::LREG0, p_sfpu::LREG2, p_sfpswap::ALL_ROWS_MAX);
            TTI_SFPSWAP(0, p_sfpu::LREG1, p_sfpu::LREG3, p_sfpswap::ALL_ROWS_MAX);
        } else {
            // Min
            TTI_SFPSWAP(0, p_sfpu::LREG2, p_sfpu::LREG0, p_sfpswap::ALL_ROWS_MAX);
            TTI_SFPSWAP(0, p_sfpu::LREG3, p_sfpu::LREG1, p_sfpswap::ALL_ROWS_MAX);
        }
    }
}

inline void bitonic_topk_inc_x8_dest(std::uint32_t inc, bool cr) {
    std::uint32_t inc_grp8 = inc >> 3;
    if (cr) {
        for (std::uint32_t i = 0; i < inc_grp8; i++) {
            TTI_INCRWC(0b100, 8, 0, 0);
        }
    } else {
        for (std::uint32_t i = 0; i < inc_grp8; i++) {
            TTI_INCRWC(0, 8, 0, 0);
        }
    }
}

inline void bitonic_topk_inc_x4_dest(std::uint32_t inc, bool cr) {
    std::uint32_t inc_grp4 = inc >> 2;
    if (cr) {
        for (std::uint32_t i = 0; i < inc_grp4; i++) {
            TTI_INCRWC(0b100, 4, 0, 0);
        }
    } else {
        for (std::uint32_t i = 0; i < inc_grp4; i++) {
            TTI_INCRWC(0, 4, 0, 0);
        }
    }
}

// -0.0 canonicalization for the comparator-stable network in 32-bit DEST. The SFPU
// compare-exchange orders values in sign-magnitude space, where -0.0 (0x80000000) sorts
// strictly below +0.0 -- but the stable contract follows torch, which treats them as ONE
// tie class broken by index. Rewrite -0.0 -> +0.0 in the two freshly loaded value tiles: the kernel
// runs this once per fresh 2-tile slab before that slab's first local sort, and the fp32
// pack/unpack transport is a bit identity, so later local sorts and merges see canonical data. The 16-bit-DEST
// engines need no sweep (their bf16 SrcA datacopy already canonicalizes +-0, silicon-
// probed), uint16-in-fp32-dest values carry no live sign bit after their own strip, and
// fused packed keys never take the comparator-stable path (their bf16 slab is widened into
// 32-bit DEST by the same SrcA datacopy, which canonicalizes +-0 before the fuse -- silicon-probed).
// Predicate: (x & 0x7FFFFFFF) == 0 (zero magnitude); action: x &= 0x7FFFFFFF (-> +0.0).
inline void _topk_canonicalize_negzero_value_tiles_() {
    TOPK_SFPENCC_ALL_LANES_ON();
    sfpi::vConstIntPrgm0 = 0x7FFFFFFF;
    set_dst_write_addr(0);
    TTI_SETRWC(p_setrwc::CLR_NONE, 0, 0, 0, 0, p_setrwc::SET_D);
    for (std::uint32_t off = 0; off < 128; off += 2) {
        TT_SFPLOAD(p_sfpu::LREG0, InstrModLoadStore::INT32, ADDR_MOD_7, off);
        TTI_SFPMOV(0, p_sfpu::LREG0, p_sfpu::LREG1, 0);
        TTI_SFPAND(0, p_sfpu::LREG12, p_sfpu::LREG1, 0);
        TTI_SFPSETCC(0, p_sfpu::LREG1, 0, sfpi::SFPSETCC_MOD1_LREG_EQ0);
        TTI_SFPAND(0, p_sfpu::LREG12, p_sfpu::LREG0, 0);
        TOPK_SFPENCC_ALL_LANES_ON();
        TT_SFPSTORE(p_sfpu::LREG0, InstrModLoadStore::INT32, ADDR_MOD_7, off);
    }
    set_dst_write_addr(0);
    TTI_SETRWC(p_setrwc::CLR_NONE, 0, 0, 0, 0, p_setrwc::SET_D);
}

// ---- Fused-key local sort: phases 0..4 in a 32-datum register window ----
// Fused keys carry their index inside the packed word, so the index bank L4-L7 is free. One
// window holds two consecutive 16-datum groups (group d in L0-L3, group d+1 in L4-L7, 32 DEST
// rows apart). SFPTRANSP transposes L0-3 and L4-7 independently (one instruction serves both
// halves), phases 0..3 sort each half in place, and phase 4's step 5 (distance 16) is
// SWAP(L0,L4)..SWAP(L3,L7), so phases 0..4 run on one load32/store32 instead of five
// store/load round trips, the ph4 step-5 pass and the steps-4..1 reload. The comparators are
// the stock ones (same register pairs, same modes, same order within a half; the halves are
// disjoint, so interleaving them does not change any result), ph0's trailing SFPTRANSP cancels
// ph1's leading one (involution, all lanes enabled), and ArgMin is expressed by operand order
// instead of the SFPSWAP reversal in SFPU_CONTROL_REG: with index tracking off both leave
// VD = max / VC = min on every bit pattern (ties included), so the output is bit-identical.
// Requires index tracking off (ENABLE_DEST_INDEX = 0, set by _init_topk_fused_): with it on,
// SWAP(L0..L3) would also permute L4-L7, which hold group d+1 here.

TT_ALWAYS_INLINE void topk_fused_load32() {
    constexpr InstrModLoadStore M = InstrModLoadStore::INT32;
    TTI_SFPLOAD(p_sfpu::LREG0, M, ADDR_MOD_7, 0);
    TTI_SFPLOAD(p_sfpu::LREG1, M, ADDR_MOD_7, 4);
    TTI_SFPLOAD(p_sfpu::LREG2, M, ADDR_MOD_7, 8);
    TTI_SFPLOAD(p_sfpu::LREG3, M, ADDR_MOD_7, 12);
    TTI_SFPLOAD(p_sfpu::LREG4, M, ADDR_MOD_7, 32);
    TTI_SFPLOAD(p_sfpu::LREG5, M, ADDR_MOD_7, 36);
    TTI_SFPLOAD(p_sfpu::LREG6, M, ADDR_MOD_7, 40);
    TTI_SFPLOAD(p_sfpu::LREG7, M, ADDR_MOD_7, 44);
}

// The two ADDR_MOD_6 stores (dest incr 32, as the stock alt-store) move the RWC past both groups.
TT_ALWAYS_INLINE void topk_fused_store32() {
    constexpr InstrModLoadStore M = InstrModLoadStore::INT32;
    TTI_SFPSTORE(p_sfpu::LREG0, M, ADDR_MOD_7, 0);
    TTI_SFPSTORE(p_sfpu::LREG1, M, ADDR_MOD_7, 4);
    TTI_SFPSTORE(p_sfpu::LREG2, M, ADDR_MOD_7, 8);
    TTI_SFPSTORE(p_sfpu::LREG3, M, ADDR_MOD_6, 12);
    TTI_SFPSTORE(p_sfpu::LREG4, M, ADDR_MOD_7, 0);
    TTI_SFPSTORE(p_sfpu::LREG5, M, ADDR_MOD_7, 4);
    TTI_SFPSTORE(p_sfpu::LREG6, M, ADDR_MOD_7, 8);
    TTI_SFPSTORE(p_sfpu::LREG7, M, ADDR_MOD_6, 12);
}

// Phases 0..2 (direction-free) on both halves.
TT_ALWAYS_INLINE void topk_fused_ph0_to_2_pair() {
    // Phase 0, step 1 (its trailing SFPTRANSP cancels phase 1's leading one).
    TTI_SFPTRANSP(0, 0, 0, 0);
    TTI_SFPSWAP(0, p_sfpu::LREG0, p_sfpu::LREG1, p_sfpswap::ALL_ROWS_MAX);
    TTI_SFPSWAP(0, p_sfpu::LREG3, p_sfpu::LREG2, p_sfpswap::ALL_ROWS_MAX);
    TTI_SFPSWAP(0, p_sfpu::LREG4, p_sfpu::LREG5, p_sfpswap::ALL_ROWS_MAX);
    TTI_SFPSWAP(0, p_sfpu::LREG7, p_sfpu::LREG6, p_sfpswap::ALL_ROWS_MAX);

    // Phase 1, steps 2 and 1.
    TTI_SFPSWAP(0, p_sfpu::LREG0, p_sfpu::LREG2, p_sfpswap::ROWS_02_MAX);
    TTI_SFPSWAP(0, p_sfpu::LREG1, p_sfpu::LREG3, p_sfpswap::ROWS_02_MAX);
    TTI_SFPSWAP(0, p_sfpu::LREG4, p_sfpu::LREG6, p_sfpswap::ROWS_02_MAX);
    TTI_SFPSWAP(0, p_sfpu::LREG5, p_sfpu::LREG7, p_sfpswap::ROWS_02_MAX);
    TTI_SFPSWAP(0, p_sfpu::LREG0, p_sfpu::LREG1, p_sfpswap::ROWS_02_MAX);
    TTI_SFPSWAP(0, p_sfpu::LREG2, p_sfpu::LREG3, p_sfpswap::ROWS_02_MAX);
    TTI_SFPSWAP(0, p_sfpu::LREG4, p_sfpu::LREG5, p_sfpswap::ROWS_02_MAX);
    TTI_SFPSWAP(0, p_sfpu::LREG6, p_sfpu::LREG7, p_sfpswap::ROWS_02_MAX);
    TTI_SFPTRANSP(0, 0, 0, 0);

    // Phase 2, step 3. The stock SWAP(L2,L3,MAX) + SWAP(L2,L3,UNCONDITIONALLY) pair is one SWAP
    // with the operands reversed (bit-identical: the compare is a total order on bit patterns).
    TTI_SFPSWAP(0, p_sfpu::LREG0, p_sfpu::LREG1, p_sfpswap::ALL_ROWS_MAX);
    TTI_SFPSWAP(0, p_sfpu::LREG3, p_sfpu::LREG2, p_sfpswap::ALL_ROWS_MAX);
    TTI_SFPSWAP(0, p_sfpu::LREG4, p_sfpu::LREG5, p_sfpswap::ALL_ROWS_MAX);
    TTI_SFPSWAP(0, p_sfpu::LREG7, p_sfpu::LREG6, p_sfpswap::ALL_ROWS_MAX);
    TTI_SFPTRANSP(0, 0, 0, 0);

    // Phase 2, steps 2 and 1.
    TTI_SFPSWAP(0, p_sfpu::LREG0, p_sfpu::LREG2, p_sfpswap::ROWS_01_MAX);
    TTI_SFPSWAP(0, p_sfpu::LREG1, p_sfpu::LREG3, p_sfpswap::ROWS_01_MAX);
    TTI_SFPSWAP(0, p_sfpu::LREG4, p_sfpu::LREG6, p_sfpswap::ROWS_01_MAX);
    TTI_SFPSWAP(0, p_sfpu::LREG5, p_sfpu::LREG7, p_sfpswap::ROWS_01_MAX);
    TTI_SFPSWAP(0, p_sfpu::LREG0, p_sfpu::LREG1, p_sfpswap::ROWS_01_MAX);
    TTI_SFPSWAP(0, p_sfpu::LREG2, p_sfpu::LREG3, p_sfpswap::ROWS_01_MAX);
    TTI_SFPSWAP(0, p_sfpu::LREG4, p_sfpu::LREG5, p_sfpswap::ROWS_01_MAX);
    TTI_SFPSWAP(0, p_sfpu::LREG6, p_sfpu::LREG7, p_sfpswap::ROWS_01_MAX);
    TTI_SFPTRANSP(0, 0, 0, 0);
}

// Half of the stock ph3 body (two steps of a sorted-16 run) on bank B (0 or 4); ARGMIN by
// operand order (VD = max / VC = min in both forms).
template <std::uint32_t B, bool ARGMIN>
TT_ALWAYS_INLINE void topk_fused_two_steps_half() {
    constexpr std::uint32_t R0 = p_sfpu::LREG0 + B;
    constexpr std::uint32_t R1 = p_sfpu::LREG1 + B;
    constexpr std::uint32_t R2 = p_sfpu::LREG2 + B;
    constexpr std::uint32_t R3 = p_sfpu::LREG3 + B;
    if constexpr (ARGMIN) {
        TTI_SFPSWAP(0, R2, R0, p_sfpswap::ALL_ROWS_MAX);
        TTI_SFPSWAP(0, R3, R1, p_sfpswap::ALL_ROWS_MAX);
        TTI_SFPSWAP(0, R1, R0, p_sfpswap::ALL_ROWS_MAX);
        TTI_SFPSWAP(0, R3, R2, p_sfpswap::ALL_ROWS_MAX);
    } else {
        TTI_SFPSWAP(0, R0, R2, p_sfpswap::ALL_ROWS_MAX);
        TTI_SFPSWAP(0, R1, R3, p_sfpswap::ALL_ROWS_MAX);
        TTI_SFPSWAP(0, R0, R1, p_sfpswap::ALL_ROWS_MAX);
        TTI_SFPSWAP(0, R2, R3, p_sfpswap::ALL_ROWS_MAX);
    }
}

// Steps 4..1 on both halves, A in ARGMIN_A, B in ARGMIN_B (the stock 5-slot ph3 window twice).
template <bool ARGMIN_A, bool ARGMIN_B>
TT_ALWAYS_INLINE void topk_fused_st4_to_1_pair() {
    topk_fused_two_steps_half<0, ARGMIN_A>();
    topk_fused_two_steps_half<4, ARGMIN_B>();
    TTI_SFPTRANSP(0, 0, 0, 0);
    topk_fused_two_steps_half<0, ARGMIN_A>();
    topk_fused_two_steps_half<4, ARGMIN_B>();
    TTI_SFPTRANSP(0, 0, 0, 0);
}

// Phase 4: step 5 (distance 16, group d against group d+1 lane-wise) then steps 4..1.
template <bool ARGMIN>
TT_ALWAYS_INLINE void topk_fused_ph4_pair() {
    if constexpr (ARGMIN) {
        TTI_SFPSWAP(0, p_sfpu::LREG4, p_sfpu::LREG0, p_sfpswap::ALL_ROWS_MAX);
        TTI_SFPSWAP(0, p_sfpu::LREG5, p_sfpu::LREG1, p_sfpswap::ALL_ROWS_MAX);
        TTI_SFPSWAP(0, p_sfpu::LREG6, p_sfpu::LREG2, p_sfpswap::ALL_ROWS_MAX);
        TTI_SFPSWAP(0, p_sfpu::LREG7, p_sfpu::LREG3, p_sfpswap::ALL_ROWS_MAX);
    } else {
        TTI_SFPSWAP(0, p_sfpu::LREG0, p_sfpu::LREG4, p_sfpswap::ALL_ROWS_MAX);
        TTI_SFPSWAP(0, p_sfpu::LREG1, p_sfpu::LREG5, p_sfpswap::ALL_ROWS_MAX);
        TTI_SFPSWAP(0, p_sfpu::LREG2, p_sfpu::LREG6, p_sfpswap::ALL_ROWS_MAX);
        TTI_SFPSWAP(0, p_sfpu::LREG3, p_sfpu::LREG7, p_sfpswap::ALL_ROWS_MAX);
    }
    topk_fused_st4_to_1_pair<ARGMIN, ARGMIN>();
}

// One 32-datum window (groups d, d+1 at the RWC): phases 0..4. Phase 3 sorts group d in idir
// and group d+1 in !idir (the bitonic pair), phase 4 merges them in pair_argmin (idir for the
// first pair of a 64-run, !idir for the second). Not inlined: the loop-invariant direction
// branches would otherwise be unswitched into per-direction copies of the caller's loops.
[[gnu::noinline]] inline void topk_fused_ph0_to_4_pair(bool argmin, bool pair_argmin) {
    topk_fused_load32();
    topk_fused_ph0_to_2_pair();
    if (argmin) {
        topk_fused_st4_to_1_pair<true, false>();
    } else {
        topk_fused_st4_to_1_pair<false, true>();
    }
    if (pair_argmin) {
        topk_fused_ph4_pair<true>();
    } else {
        topk_fused_ph4_pair<false>();
    }
    topk_fused_store32();
}

// Phase 5, step 6 (distance 32) on groups at O and O + 64 (group d against d+2); same operand
// order as phase 4's step 5. RWC stays put.
template <std::uint32_t O, bool ARGMIN>
TT_ALWAYS_INLINE void topk_fused_ph5_st6_half() {
    constexpr InstrModLoadStore M = InstrModLoadStore::INT32;
    TTI_SFPLOAD(p_sfpu::LREG0, M, ADDR_MOD_7, O + 0);
    TTI_SFPLOAD(p_sfpu::LREG1, M, ADDR_MOD_7, O + 4);
    TTI_SFPLOAD(p_sfpu::LREG2, M, ADDR_MOD_7, O + 8);
    TTI_SFPLOAD(p_sfpu::LREG3, M, ADDR_MOD_7, O + 12);
    TTI_SFPLOAD(p_sfpu::LREG4, M, ADDR_MOD_7, O + 64);
    TTI_SFPLOAD(p_sfpu::LREG5, M, ADDR_MOD_7, O + 68);
    TTI_SFPLOAD(p_sfpu::LREG6, M, ADDR_MOD_7, O + 72);
    TTI_SFPLOAD(p_sfpu::LREG7, M, ADDR_MOD_7, O + 76);
    if constexpr (ARGMIN) {
        TTI_SFPSWAP(0, p_sfpu::LREG4, p_sfpu::LREG0, p_sfpswap::ALL_ROWS_MAX);
        TTI_SFPSWAP(0, p_sfpu::LREG5, p_sfpu::LREG1, p_sfpswap::ALL_ROWS_MAX);
        TTI_SFPSWAP(0, p_sfpu::LREG6, p_sfpu::LREG2, p_sfpswap::ALL_ROWS_MAX);
        TTI_SFPSWAP(0, p_sfpu::LREG7, p_sfpu::LREG3, p_sfpswap::ALL_ROWS_MAX);
    } else {
        TTI_SFPSWAP(0, p_sfpu::LREG0, p_sfpu::LREG4, p_sfpswap::ALL_ROWS_MAX);
        TTI_SFPSWAP(0, p_sfpu::LREG1, p_sfpu::LREG5, p_sfpswap::ALL_ROWS_MAX);
        TTI_SFPSWAP(0, p_sfpu::LREG2, p_sfpu::LREG6, p_sfpswap::ALL_ROWS_MAX);
        TTI_SFPSWAP(0, p_sfpu::LREG3, p_sfpu::LREG7, p_sfpswap::ALL_ROWS_MAX);
    }
    TTI_SFPSTORE(p_sfpu::LREG0, M, ADDR_MOD_7, O + 0);
    TTI_SFPSTORE(p_sfpu::LREG1, M, ADDR_MOD_7, O + 4);
    TTI_SFPSTORE(p_sfpu::LREG2, M, ADDR_MOD_7, O + 8);
    TTI_SFPSTORE(p_sfpu::LREG3, M, ADDR_MOD_7, O + 12);
    TTI_SFPSTORE(p_sfpu::LREG4, M, ADDR_MOD_7, O + 64);
    TTI_SFPSTORE(p_sfpu::LREG5, M, ADDR_MOD_7, O + 68);
    TTI_SFPSTORE(p_sfpu::LREG6, M, ADDR_MOD_7, O + 72);
    TTI_SFPSTORE(p_sfpu::LREG7, M, ADDR_MOD_7, O + 76);
}

// Phase 5 of one column at the RWC (one 64-run, every compare in ARGMIN): step 6 on groups
// 0/2 and 1/3, then steps 5..1 per 32-datum window, i.e. the phase-4 body in one direction.
// Leaves the RWC 128 rows on (two store32).
template <bool ARGMIN>
[[gnu::noinline]] void topk_fused_ph5_col() {
    topk_fused_ph5_st6_half<0, ARGMIN>();
    topk_fused_ph5_st6_half<32, ARGMIN>();
#pragma GCC unroll 0
    for (int w = 0; w < 2; w++) {
        topk_fused_load32();
        topk_fused_ph4_pair<ARGMIN>();
        topk_fused_store32();
    }
}

// Local-sort replay layout: load16 at 0..7 and store16 at 8..15 (shared with the step passes),
// the ph2 body at 16..24 and the ph3 body at 25..29. ph0/ph1 (8 slots together) do not fit next
// to them and are issued inline. The fused-key 32-datum window (topk_fused_ph0_to_4_pair) uses
// no replay slots.
// Blackhole divergence: the phase >= 4 step loop replays its own load16/store16 out of
// TOPK_STEP_LOAD_REPLAY_START (16) and TOPK_STEP_STORE_REPLAY_START (24), which Wormhole issues
// inline, so a step pass overwrites both bodies. The group pass therefore re-records them on the
// first group of every column instead of once per call, and the steps-4..1 tail re-records the
// ph3 body per phase. Three extra 14-instruction records per call, against a step loop that
// stays replayed.
constexpr int topk_ls_ph2_replay_start = 16;
constexpr int topk_ls_ph2_replay_count = 9;  // unstable bitonic_topk_ph2_st3_to_1
constexpr int topk_ls_ph3_replay_start = topk_ls_ph2_replay_start + topk_ls_ph2_replay_count;
static_assert(
    topk_ls_ph3_replay_start + bitonic_topk_ph3_body_count <= 32, "local-sort replay slots exceed the buffer");

// One 16-datum group of the local sort's fused phase 0..3 pass: the phases [PH_LO, PH_HI]
// (0 <= PH_LO <= PH_HI <= 3) run back to back on the 16 datums held in LREGs (values LREG0..3,
// indices LREG4..7). Phases 0..3 sort runs of 2/4/8/16 datums, i.e. entirely inside one
// load16 group, and each ends in the transposed layout the next expects, so the per-phase
// store16/load16 round trip is an identity for in-format data and ph0's trailing SFPTRANSP
// cancels ph1's leading one (all lanes enabled: unstable mode throughout, stable mode by the
// trailing SFPENCC of every comparator). One exception: a float-mode store16 flushes fp32
// denormals to zero, so keeping them in LREGs across phases can change their tie order
// against zeros (the values themselves are unchanged).
// One straight-line body per phase range, dispatched per column (bitonic_topk_run_ph0_to_3_group):
// the group loop is RISC-issue-bound, so it carries no runtime phase-range branches.
// `record` is set on the first group of a column; see the slot note above.
template <bool STABLE_SORT, bool FUSED, TopkTieOrder TIE_ORDER, int PH_LO, int PH_HI>
inline void bitonic_topk_ph0_to_3_group_body(bool dir, bool record) {
    static_assert(0 <= PH_LO && PH_LO <= PH_HI && PH_HI <= 3, "group pass covers phases 0..3");
    if constexpr (PH_LO == 0) {
        bitonic_topk_ph0_st1_to_1<STABLE_SORT, TIE_ORDER, (PH_HI == 0) /*TRAIL_TRANSP*/>();
    }
    if constexpr (PH_LO <= 1 && PH_HI >= 1) {
        bitonic_topk_ph1_st2_to_1<STABLE_SORT, TIE_ORDER, (PH_LO != 0) /*LEAD_TRANSP*/>();
    }
    if constexpr (PH_LO <= 2 && PH_HI >= 2) {
        if constexpr (STABLE_SORT) {
            // Stable sequence exceeds the replay window; issue inline.
            bitonic_topk_ph2_st3_to_1<STABLE_SORT, TIE_ORDER>();
        } else if (record) {
            load_replay_buf<Exec>(topk_ls_ph2_replay_start, topk_ls_ph2_replay_count, [] {
                bitonic_topk_ph2_st3_to_1<STABLE_SORT, TIE_ORDER>();
            });
        } else {
            TTI_REPLAY(topk_ls_ph2_replay_start, topk_ls_ph2_replay_count, 0, 0);
        }
    }
    if constexpr (PH_HI == 3) {
        bool recorded = record;  // first group of this column re-records the ph3 window
        bitonic_topk_ph3_st4_to_1<STABLE_SORT, FUSED, TIE_ORDER>(dir, recorded, topk_ls_ph3_replay_start);
    }
}

// The 4 groups of one column (load16 / phases / store16 each): one indirect call per column.
// noinline: inlined, each phase range would carry its own copy of the group loop.
template <bool STABLE_SORT, bool FUSED, TopkTieOrder TIE_ORDER, int PH_LO, int PH_HI>
[[gnu::noinline]] void bitonic_topk_ph0_to_3_group(bool dir, bool record) {
    constexpr int ldst_count = FUSED ? 4 : 8;
#pragma GCC unroll 0
    for (int d = 0; d < 4; d++) {
        // Groups of 16 datums being sorted at the same time
        TTI_REPLAY(0, ldst_count, 0, 0);
        bitonic_topk_ph0_to_3_group_body<STABLE_SORT, FUSED, TIE_ORDER, PH_LO, PH_HI>(dir, record);
        record = false;
        if constexpr (PH_HI == 3) {
            dir = !dir;
        }
        TTI_REPLAY(8, ldst_count, 0, 0);
    }
}

// Direct calls only: a table of function addresses lands in .rodata as one absolute R_RISCV_32
// per entry, kernel ELFs are linked with -Wl,--emit-relocs, and the loader rejects any segment
// that still carries relocations (tt_metal/llrt/tt_memory.cpp). A switch of direct calls lowers
// to a PC-relative jump table, which the loader accepts. Wormhole hit this (#69088, fixed by
// #69109); the lowering is identical on every Tensix target, so keep this form.
template <bool STABLE_SORT, bool FUSED, TopkTieOrder TIE_ORDER>
inline void bitonic_topk_run_ph0_to_3_group(int ph_lo, int ph_hi, bool dir, bool record) {
    switch (ph_lo * 4 + ph_hi) {
        case 0: bitonic_topk_ph0_to_3_group<STABLE_SORT, FUSED, TIE_ORDER, 0, 0>(dir, record); break;
        case 1: bitonic_topk_ph0_to_3_group<STABLE_SORT, FUSED, TIE_ORDER, 0, 1>(dir, record); break;
        case 2: bitonic_topk_ph0_to_3_group<STABLE_SORT, FUSED, TIE_ORDER, 0, 2>(dir, record); break;
        case 3: bitonic_topk_ph0_to_3_group<STABLE_SORT, FUSED, TIE_ORDER, 0, 3>(dir, record); break;
        case 5: bitonic_topk_ph0_to_3_group<STABLE_SORT, FUSED, TIE_ORDER, 1, 1>(dir, record); break;
        case 6: bitonic_topk_ph0_to_3_group<STABLE_SORT, FUSED, TIE_ORDER, 1, 2>(dir, record); break;
        case 7: bitonic_topk_ph0_to_3_group<STABLE_SORT, FUSED, TIE_ORDER, 1, 3>(dir, record); break;
        case 10: bitonic_topk_ph0_to_3_group<STABLE_SORT, FUSED, TIE_ORDER, 2, 2>(dir, record); break;
        case 11: bitonic_topk_ph0_to_3_group<STABLE_SORT, FUSED, TIE_ORDER, 2, 3>(dir, record); break;
        default: bitonic_topk_ph0_to_3_group<STABLE_SORT, FUSED, TIE_ORDER, 3, 3>(dir, record); break;
    }
}

// Mode-combination rules shared by the three network entry points (local sort, merge, rebuild).
template <bool is_fp32_dest_acc_en, bool STABLE_SORT, bool FUSED, bool RANK_STAMPED, TopkTieOrder TIE_ORDER>
inline void topk_validate_mode_combo() {
    static_assert(!(FUSED && STABLE_SORT), "fused and comparator-stable modes are mutually exclusive");
    static_assert(
        !STABLE_SORT || TIE_ORDER != TopkTieOrder::Unset, "comparator-stable topk requires an explicit tie order");
    static_assert(!FUSED || is_fp32_dest_acc_en, "fused packed keys require 32-bit DEST");
    static_assert(!(FUSED && TOPK_UINT16_IN_FP32_DEST), "fused keys and uint16-in-fp32-dest are mutually exclusive");
    static_assert(!(RANK_STAMPED && STABLE_SORT), "rank-stamped and comparator-stable modes are mutually exclusive");
    static_assert(!(RANK_STAMPED && FUSED), "rank-stamped and fused-key modes are mutually exclusive");
    static_assert(!RANK_STAMPED || is_fp32_dest_acc_en, "rank-stamped tagged keys require 32-bit DEST");
    static_assert(
        !(RANK_STAMPED && TOPK_UINT16_IN_FP32_DEST),
        "rank-stamped keys and uint16-in-fp32-dest are mutually exclusive");
}

template <
    bool APPROXIMATION_MODE,
    bool is_fp32_dest_acc_en,
    bool STABLE_SORT = false,
    bool FUSED = false,
    bool RANK_STAMPED = false,
    TopkTieOrder TIE_ORDER = TopkTieOrder::Unset>
inline void _bitonic_topk_phases_steps(
    const int idir, const int i_end_phase, const int i_start_phase, const int i_end_step, const int i_start_step) {
    // The alternate stores advance dest through ADDR_MOD_6 by 32 rows.
    addr_mod_t{.srca = {.incr = 0}, .srcb = {.incr = 0}, .dest = {.incr = 32}}.set(ADDR_MOD_6);
    // NOTE (stable sort): TIE_ORDER is the GLOBAL sort order, not this call's idir. Callers may run
    // this network with a flipped idir to build bitonic sequences; the tie polarity must not follow it.
    // If more than 1 phase is requested, do all the steps from all phases
    // If 1 phase is requested, use i_start_step/i_end_step parameters

    // UInt16-in-32b-DEST: clear garbage high bits before compare-swap (#50215).
    topk_uint16_clear_value_tiles_high_bits();

    topk_validate_mode_combo<is_fp32_dest_acc_en, STABLE_SORT, FUSED, RANK_STAMPED, TIE_ORDER>();
    // Fused packed keys halve the load/store footprint; replay window bases stay put
    // (slots 4-7 / 12-15 simply go unused in fused mode).
    constexpr int ldst_count = FUSED ? 4 : 8;

    if constexpr (STABLE_SORT) {
        // Establish the lanes-on/flags-true CC entry invariant once; every stable comparator
        // body re-establishes it via its trailing SFPENCC, and the intervening loads/stores/
        // transposes/SFPCONFIG writes preserve CC state.
        TOPK_SFPENCC_ALL_LANES_ON();
    }

    // Record the load/store replay windows once for every path below (recorded, not executed);
    // see the layout above topk_ls_ph2_replay_start. They survive across local sorts, so a pass
    // that starts above phase 3 -- the split-phase callers -- finds them live even when it runs
    // no group pass of its own. The ph2/ph3 bodies are not recorded here: the group pass
    // re-records them per column, because the step passes reuse slots 16..31.
    if (topk_replay_init >= 0) {
        topk_record_ld16_window<NoExec, is_fp32_dest_acc_en, FUSED, RANK_STAMPED>();
        topk_record_st16_window<NoExec, is_fp32_dest_acc_en, FUSED, RANK_STAMPED>();
    }

    // Fused keys: phases 0..4 run in the 32-datum register window (topk_fused_ph0_to_4_pair), then
    // phase 5 (if requested) per column (topk_fused_ph5_col); other end phases take the stock path.
    if constexpr (FUSED) {
        if (i_start_phase == 0 && (i_end_phase == 4 || i_end_phase == 5)) {
            // Index tracking (SFPU_CONTROL_REG bit 2) must be 0 for the window: it keeps group
            // d+1 live in L4-L7, and with tracking on every SWAP(L0..L3) would also permute them.
            // _init_topk_fused_ clears the bit, but a kernel that ran a tracked-mode init
            // (_init_topk / _init_topk_rank_stamped_) after it would leak the bit back in with no
            // SFPU re-init in between, so re-assert it on entry -- the same defensive
            // re-programming the fuse/defuse/stamp/merge entries already do for LREG12. Three
            // instructions once per call, not per window. 0x000 is also the fused resting value
            // of the swap-reversal bit, which bitonic_topk_ph3_st4_to_1 restores.
            TTI_SFPCONFIG(0x000 /*Imm*/, 0xF /*Index*/, 1 /*Mod1*/);
            TTI_SFPNOP;
            TTI_SFPNOP;
            const bool argmin = (static_cast<bool>(idir) == static_cast<bool>(SortDir::ArgMin));
            std::uint32_t win_addr_offset = 0;
            for (int face = 0; face < 2; face++) {
                for (int col = 0; col < 2; col++) {
                    TTI_SETRWC(p_setrwc::CLR_NONE, 0, 0, 0, 0, p_setrwc::SET_D);
                    topk_fused_ph0_to_4_pair(argmin, argmin);
                    topk_fused_ph0_to_4_pair(argmin, !argmin);
                    win_addr_offset += 2;
                    set_dst_write_addr(win_addr_offset);
                }
                win_addr_offset = 16;
                set_dst_write_addr(win_addr_offset);
            }
            // Neither the window nor the phase-5 leg below uses a replay slot -- both run in
            // registers. The load/store windows recorded above this branch are for the
            // split-phase callers that resume at phase 5. Clear the flag so no later pass
            // re-records them.
            topk_replay_init = -1;
            if (i_end_phase == 5) {
                // Phase 5 sorts each column as one 64-run in idir, in registers too.
                win_addr_offset = 0;
                set_dst_write_addr(win_addr_offset);
                for (int face = 0; face < 2; face++) {
                    for (int col = 0; col < 2; col++) {
                        TTI_SETRWC(p_setrwc::CLR_NONE, 0, 0, 0, 0, p_setrwc::SET_D);
                        if (argmin) {
                            topk_fused_ph5_col<true>();
                        } else {
                            topk_fused_ph5_col<false>();
                        }
                        win_addr_offset += 2;
                        set_dst_write_addr(win_addr_offset);
                    }
                    win_addr_offset = 16;
                    set_dst_write_addr(win_addr_offset);
                }
            }
            // Restore the ADDR_MOD_6 invariant (dest += 2) for the next op, as the stock exit does.
            addr_mod_t{.srca = {.incr = 0}, .srcb = {.incr = 0}, .dest = {.incr = 2}}.set(ADDR_MOD_6);
            return;
        }
    }

    std::uint32_t dst_addr_offset = 0;
    for (int face = 0; face < 2; face++) {
        for (int col = 0; col < 2; col++) {
            bool dir = idir;
            int ph = i_start_phase;
            if (ph <= 3 && ph <= i_end_phase) {
                // Phases 0..3 run back to back in LREGs per 16-datum group (see
                // bitonic_topk_ph0_to_3_group): one load16/store16 per group instead of one per phase.
                const int ph_hi = (i_end_phase < 3) ? i_end_phase : 3;
                TTI_SETRWC(p_setrwc::CLR_NONE, 0, 0, 0, 0, p_setrwc::SET_D);
                // The step passes below reuse slots 16..31, so every column re-records the
                // ph2/ph3 bodies on its first group.
                bitonic_topk_run_ph0_to_3_group<STABLE_SORT, FUSED, TIE_ORDER>(ph, ph_hi, dir, true /*record*/);
                ph = 4;
            }
            for (; ph <= i_end_phase; ph++) {
                bool init_phase = true;  // the step passes clobbered the ph3 window; re-record it
                TTI_SETRWC(p_setrwc::CLR_NONE, 0, 0, 0, 0, p_setrwc::SET_D);
                std::uint32_t num_steps = ph + 1;
                std::uint32_t start_step = (i_start_phase == i_end_phase) ? i_start_step : num_steps;
                std::uint32_t end_step = (i_start_phase == i_end_phase) ? i_end_step : 4;
                std::uint32_t sorted_seq_length = 1 << num_steps;
                std::uint32_t datums_compared = 0;
                std::uint32_t total_datums_to_compare = 64;
                for (std::uint32_t ss = start_step; ss > end_step; ss--) {
                    // Steps N to 5
                    TTI_SETRWC(p_setrwc::CLR_NONE, 0, 0, 0, 0, p_setrwc::SET_D);
                    dir = idir;
                    std::uint32_t dist = (ss == 5) ? 16 : 32;
                    std::uint32_t inner_d =
                        dist >> 3;  // How many loops to sort the sequence of length (2^ss / 16). Each loop sorts 16
                    datums_compared = 0;
                    std::uint32_t dst_offset = 0;
                    // Record this step's load16/store16 on the first
                    // iteration (which also executes them), replay after.
                    bool init_step_replay = true;
                    while (datums_compared < total_datums_to_compare) {
                        for (std::uint32_t ii = 0; ii < inner_d; ii++) {
                            // FUSED elides the four index loads/stores, so the recorded
                            // sequence is half as long.
                            constexpr int step_io_replay_count = FUSED ? 4 : 8;
                            if (init_step_replay) {
                                load_replay_buf<Exec>(TOPK_STEP_LOAD_REPLAY_START, step_io_replay_count, [dist] {
                                    bitonic_topk_load16<is_fp32_dest_acc_en, FUSED, RANK_STAMPED>(4, 2 * dist);
                                });
                            } else {
                                TTI_REPLAY(TOPK_STEP_LOAD_REPLAY_START, step_io_replay_count, 0, 0);
                            }
                            bitonic_topk_step_N<STABLE_SORT, TIE_ORDER>(dir);
                            if (init_step_replay) {
                                load_replay_buf<Exec>(TOPK_STEP_STORE_REPLAY_START, step_io_replay_count, [dist] {
                                    bitonic_topk_store16<is_fp32_dest_acc_en, false, FUSED, RANK_STAMPED>(4, 2 * dist);
                                });
                                init_step_replay = false;
                            } else {
                                TTI_REPLAY(TOPK_STEP_STORE_REPLAY_START, step_io_replay_count, 0, 0);
                            }
                            std::uint32_t dst_inc = 8;
                            dst_offset += dst_inc;
                            bool dst_cr = false;
                            if (ii == (inner_d - 1)) {
                                dst_cr = true;
                                dst_inc = 4 * dist;
                                dst_offset = 2 * dist;
                            } else if (dst_offset == 16) {
                                dst_cr = true;
                                dst_inc = 32;
                            }
                            bitonic_topk_inc_x8_dest(dst_inc, dst_cr);
                            datums_compared += 16;
                        }
                        dir = (datums_compared == sorted_seq_length) ? !dir : dir;
                    }
                }
                // steps 4 to 1
                dir = idir;
                TTI_SETRWC(p_setrwc::CLR_NONE, 0, 0, 0, 0, p_setrwc::SET_D);
                datums_compared = 0;
                while (datums_compared < total_datums_to_compare) {
                    TTI_REPLAY(0, ldst_count, 0, 0);
                    bitonic_topk_ph3_st4_to_1<STABLE_SORT, FUSED, TIE_ORDER>(dir, init_phase, topk_ls_ph3_replay_start);
                    TTI_REPLAY(8, ldst_count, 0, 0);
                    datums_compared += 16;
                    dir = (datums_compared == sorted_seq_length) ? !dir : dir;
                }
            }
            dst_addr_offset += 2;
            set_dst_write_addr(dst_addr_offset);
        }
        dst_addr_offset = 16;
        set_dst_write_addr(dst_addr_offset);
    }
    topk_replay_init = -1;

    // Restore the ADDR_MOD_6 invariant (dest += 2) for the next op.
    addr_mod_t{.srca = {.incr = 0}, .srcb = {.incr = 0}, .dest = {.incr = 2}}.set(ADDR_MOD_6);
}

// Instructions bitonic_topk_merge_head issues for the left run's rank stamp, RANK_STAMPED only:
// SFPAND, SFPOR, SFPSETCC, SFPXOR, SFPENCC. Keep in sync with the body below -- the recorded
// window length is counted from these constants, and the static_assert on merge_body only bounds
// it from above, so a miscount silently records or replays the wrong number of instructions.
constexpr int topk_merge_left_stamp_count = 5;

// Instructions bitonic_topk_merge_tail issues for the compare-exchange: SFPIADD + SFPSWAP when
// rank-stamped, the stable comparator otherwise, else a bare SFPSWAP. Keep in sync with the body
// below and with topk_cmp_swap_stable_count.
template <bool STABLE_SORT, bool RANK_STAMPED>
constexpr int topk_merge_cmp_count = RANK_STAMPED ? 2 : (STABLE_SORT ? topk_cmp_swap_stable_count : 1);

// The Dst walk onto the next group rides the last store of bitonic_topk_store8 through
// ADDR_MOD_6, so it costs no instruction of its own.
constexpr int topk_merge_walk_count = 0;

// Head of the recorded merge group body: load8, plus the left run's rank stamp when rank-stamped.
// Issues bitonic_topk_ldst8_count<FUSED> instructions, + topk_merge_left_stamp_count when
// RANK_STAMPED.
template <bool is_fp32_dest_acc_en, bool top_min, bool FUSED, bool RANK_STAMPED>
TT_ALWAYS_INLINE void bitonic_topk_merge_head(std::uint32_t ld_dist) {
    bitonic_topk_load8<is_fp32_dest_acc_en, FUSED, RANK_STAMPED>(ld_dist);
    if constexpr (RANK_STAMPED) {
        // largest = !top_min: complement the lanes whose sign matches the kept extreme,
        // exactly as the fused-key conditioning does. The true indices are live in LREG4/5
        // from the load above: from here to the swap, ALU-only writes to LREG0..3 (TEN-2932).
        constexpr int stamp_cc = top_min ? sfpi::SFPSETCC_MOD1_LREG_LT0 : sfpi::SFPSETCC_MOD1_LREG_GTE0;
        // Left run: global direction, lower rank range.
        TTI_SFPAND(0, p_sfpu::LREG14, p_sfpu::LREG0, 0);
        TTI_SFPOR(0, p_sfpu::LREG2, p_sfpu::LREG0, 0);
        TTI_SFPSETCC(0, p_sfpu::LREG0, 0, stamp_cc);
        TTI_SFPXOR(0, p_sfpu::LREG12, p_sfpu::LREG0, 0);
        TOPK_SFPENCC_ALL_LANES_ON();
    }
}

// Tail of the recorded merge group body: [rank advance,] compare-exchange, and store8, whose
// last store walks Dst onto the next group through ADDR_MOD_6. Issues
// topk_merge_cmp_count<STABLE_SORT, RANK_STAMPED> (2 rank-stamped / 6 stable / 1 otherwise) +
// bitonic_topk_ldst8_count<FUSED> instructions.
template <
    bool is_fp32_dest_acc_en,
    bool top_min,
    bool STABLE_SORT,
    bool FUSED,
    bool RANK_STAMPED,
    TopkTieOrder TIE_ORDER>
TT_ALWAYS_INLINE void bitonic_topk_merge_tail(std::uint32_t ld_dist) {
    if constexpr (RANK_STAMPED) {
        // Advance to the next 4 run positions.
        TTI_SFPIADD(4, p_sfpu::LREG2, p_sfpu::LREG2, sfpi::SFPIADD_MOD1_ARG_IMM | sfpi::SFPIADD_MOD1_CC_NONE);
    }
    if constexpr (STABLE_SORT) {
        // top_min selects the value operand order (which run receives the minima), exactly as
        // in the unstable arm below. The tie-break polarity comes from TIE_ORDER -- the GLOBAL
        // sort order. Anchoring the tie routing to the operand order (the index minimum rides
        // with the value minimum or maximum per the global mode) makes every merge a comparator
        // on ONE fixed total order [value, then index], so callers may issue merges with
        // per-block alternating directions (ttnn.sort's bitonic merge network, which always
        // binds top_min=false and routes the outputs afterwards) or in the global direction (the
        // ttnn topk kernels, which bind top_min = !largest; the LLK/quasar test kernels, which
        // bind TOPK_SORT_DIRECTION). For every global-direction caller this compiles to the
        // pre-existing selection, since they program the runtime mode from the same flag they
        // derive top_min from.
        if constexpr (top_min) {
            topk_cmp_swap_stable_min_to_vd<p_sfpu::LREG1, p_sfpu::LREG0, p_sfpswap::ALL_ROWS_MAX, TIE_ORDER>();
        } else {
            topk_cmp_swap_stable_min_to_vd<p_sfpu::LREG0, p_sfpu::LREG1, p_sfpswap::ALL_ROWS_MAX, TIE_ORDER>();
        }
    } else {
        TTI_SFPSWAP(
            0,
            top_min ? p_sfpu::LREG1 : p_sfpu::LREG0,
            top_min ? p_sfpu::LREG0 : p_sfpu::LREG1,
            p_sfpswap::ALL_ROWS_MAX);
    }
    bitonic_topk_store8<is_fp32_dest_acc_en, FUSED, RANK_STAMPED, true /*alt_addr_mod*/>(ld_dist);
}

template <
    bool APPROXIMATION_MODE,
    bool is_fp32_dest_acc_en,
    bool top_min,
    bool STABLE_SORT = false,
    bool FUSED = false,
    bool RANK_STAMPED = false,
    TopkTieOrder TIE_ORDER = TopkTieOrder::Unset,
    std::uint32_t TAG_BITS = 16>
inline void _bitonic_topk_merge(const int m_iter, const int k) {
    static_assert(RANK_STAMPED || TAG_BITS == 16, "TAG_BITS applies to the rank-stamped mode only");
    // UInt16-in-32b-DEST: clear garbage high bits before compare-swap (#50215).
    topk_uint16_clear_value_tiles_high_bits();

    topk_validate_mode_combo<is_fp32_dest_acc_en, STABLE_SORT, FUSED, RANK_STAMPED, TIE_ORDER>();

    if constexpr (STABLE_SORT) {
        // Establish the lanes-on/flags-true CC entry invariant once, before the quadrant
        // loops, so it dominates every per-iteration comparator execution; each comparator
        // body re-establishes it via its trailing SFPENCC, and the intervening loads/stores
        // preserve CC state.
        TOPK_SFPENCC_ALL_LANES_ON();
    }

    if constexpr (RANK_STAMPED) {
        // Lanes-on FIRST -- the constant programming below goes through the lane-PREDICATED
        // SFPCONFIG path and transiently clobbers LREG0 (see _topk_fuse_tile_), so it must
        // run before any load and under fully enabled lanes.
        constexpr std::uint32_t TAG_MASK = topk_tag_mask<TAG_BITS>();
        TOPK_SFPENCC_ALL_LANES_ON();
        sfpi::vConstIntPrgm0 = TAG_MASK;  // LREG12: tag complement operand
        _topk_load_tag_clear_mask_<TAG_BITS>();
        const std::uint32_t rank_span = 2 * static_cast<std::uint32_t>(k) - 1;
        LLK_ASSERT(rank_span <= TAG_MASK, "merge rank span 2K-1 exceeds the tag field");
        _sfpu_load_config32_(p_sfpu::LREG13, rank_span >> 16, rank_span & 0xFFFF);  // right-run complement (2K-1)
    }

    // One recorded group body (load8 / [rank stamp] / compare-exchange / store8 / INCRWC Dst += 4)
    // serves every group: SFPLOAD/SFPSTORE address Imm10 + RWC.Dst, so walking RWC.Dst by the
    // group stride reaches each group's rows. The rank-stamped body does not fit the SFPU replay
    // slots, so it replays two windows around an inline right-run stamp.
    // Window lengths must match the instructions recorded below.
    // The group body's last store walks Dst onto the next group (+4 rows) through ADDR_MOD_6,
    // instead of a separate INCRWC inside the replayed window. Restored to the dest += 2
    // invariant on the way out, as phases_steps and rebuild do.
    addr_mod_t{.srca = {.incr = 0}, .srcb = {.incr = 0}, .dest = {.incr = 4}}.set(ADDR_MOD_6);

    constexpr int merge_ldst = bitonic_topk_ldst8_count<FUSED>;
    constexpr int merge_left_stamp = RANK_STAMPED ? topk_merge_left_stamp_count : 0;
    constexpr int merge_cmp = topk_merge_cmp_count<STABLE_SORT, RANK_STAMPED>;
    constexpr int merge_head = merge_ldst + merge_left_stamp;  // slots [0, merge_head)
    constexpr int merge_body = merge_head + merge_cmp + merge_ldst + topk_merge_walk_count;
    static_assert(
        merge_body <= static_cast<int>(ckernel::math::replay_buf_offset),
        "merge replay windows must stay in the SFPU half of the replay buffer");
    // The tail window: for RANK_STAMPED it is recorded separately after the inline right-run
    // stamp; otherwise it is the trailing part of the single window opened at slot 0.
    constexpr int merge_tail = merge_body - merge_head;
    bool record_body = true;

    std::uint32_t dst_addr_offset = 0;
    for (int face = 0; face < 2; face++) {
        for (int col = 0; col < 2; col++) {
            TTI_SETRWC(p_setrwc::CLR_NONE, 0, 0, 0, 0, p_setrwc::SET_D);
            int k_max = k > 32 ? 32 : k;
            std::uint32_t inner_d = k_max >> 2;  // inner loop comparisons to sort len=K sequence;
            std::uint32_t total_datums_to_compare =
                ((64 >> m_iter) < 2 * k_max) ? 2 * k_max
                                             : (64 >> m_iter);  // max(2, max(64, 64/(2^m))) total datums to compare;
                                                                // there's always at least 2*K datums
            std::uint32_t dist = (k_max << m_iter) > 32 ? 32 : (k_max << m_iter);  // min(32, k*2^k)
            std::uint32_t ld_dist = (dist < 16) ? dist : 2 * dist;  // Accounts for face offsets within a tile
            // Recorded twice: at the end of the single non-rank-stamped window, and as its own
            // window after the inline right-run stamp.
            const auto emit_tail = [ld_dist] {
                bitonic_topk_merge_tail<is_fp32_dest_acc_en, top_min, STABLE_SORT, FUSED, RANK_STAMPED, TIE_ORDER>(
                    ld_dist);
            };
            std::uint32_t datums_compared = 0;
            std::uint32_t dst_offset = 0;
            std::uint32_t dst_cr = 0;

            while (datums_compared < total_datums_to_compare) {
                for (std::uint32_t ii = 0; ii < inner_d; ii++) {
                    if constexpr (RANK_STAMPED) {
                        if (ii == 0) {
                            // Fresh per-pair rank iota: rank = 4*ii + (j>>3) (each load covers 4
                            // consecutive run positions per lane group; LTILEID = 2*j). Left-run
                            // base is 0 for every in-tree caller -- one merge call per tile pair.
                            // Issued outside the window; load8 leaves LREG2 intact.
                            TTI_SFPMOV(0, p_sfpu::LTILEID, p_sfpu::LREG2, 0);
                            TTI_SFPSHFT((-4) & 0xFFF, 0, p_sfpu::LREG2, 1);
                        }
                    }
                    // Head window: load8 (+ the left run's stamp when rank-stamped). For every
                    // other mode the same window carries the whole body, so it runs to merge_body.
                    constexpr int head_win = RANK_STAMPED ? merge_head : merge_body;
                    if (record_body) {
                        // Blackhole records only through load_replay_buf: it brackets the window
                        // with instruction gathering disabled (raw TT_REPLAY would drop slots).
                        // It is gnu::flatten, so emit_tail and everything it calls are inlined
                        // into the window rather than left as a call.
                        load_replay_buf<Exec>(0 /*start_idx*/, head_win /*len*/, [ld_dist, &emit_tail] {
                            bitonic_topk_merge_head<is_fp32_dest_acc_en, top_min, FUSED, RANK_STAMPED>(ld_dist);
                            if constexpr (!RANK_STAMPED) {
                                emit_tail();
                            }
                        });
                    } else {
                        TTI_REPLAY(0 /*start_idx*/, head_win /*len*/, 0 /*execute_while_loading*/, 0 /*load_mode*/);
                    }
                    if constexpr (RANK_STAMPED) {
                        // Right run: mirror direction, upper range -- rank' = (2K-1) - rank, a
                        // single XOR because 2K is a power of two and rank < 2K. Issued inline:
                        // the whole stamped body exceeds the SFPU half of the replay buffer.
                        constexpr int stamp_cc = top_min ? sfpi::SFPSETCC_MOD1_LREG_LT0 : sfpi::SFPSETCC_MOD1_LREG_GTE0;
                        TTI_SFPMOV(0, p_sfpu::LREG2, p_sfpu::LREG3, 0);
                        TTI_SFPXOR(0, p_sfpu::LREG13, p_sfpu::LREG3, 0);
                        TTI_SFPAND(0, p_sfpu::LREG14, p_sfpu::LREG1, 0);
                        TTI_SFPOR(0, p_sfpu::LREG3, p_sfpu::LREG1, 0);
                        TTI_SFPSETCC(0, p_sfpu::LREG1, 0, stamp_cc);
                        TTI_SFPXOR(0, p_sfpu::LREG12, p_sfpu::LREG1, 0);
                        TOPK_SFPENCC_ALL_LANES_ON();
                        if (record_body) {
                            load_replay_buf<Exec>(merge_head /*start_idx*/, merge_tail /*len*/, emit_tail);
                        } else {
                            TTI_REPLAY(
                                merge_head /*start_idx*/,
                                merge_tail /*len*/,
                                0 /*execute_while_loading*/,
                                0 /*load_mode*/);
                        }
                    }
                    record_body = false;
                    datums_compared += 8;
                    if (ii == (inner_d - 1)) {
                        dst_cr += 2 * dist;
                        dst_offset = dst_cr;
                        if (datums_compared < total_datums_to_compare) {
                            // Run-to-run jump: re-base the Dst pointer at the next run's first row.
                            set_dst_write_addr(dst_addr_offset + topk_dest_row_of_pos(dst_offset));
                            TTI_SETRWC(p_setrwc::CLR_NONE, 0, 0, 0, 0, p_setrwc::SET_D);
                        }
                    } else {
                        dst_offset += 4;
                        if ((dst_offset % FACE_R_DIM) == 0) {
                            // Face skip inside a run: +16 rows beyond the body's +4. rwc_d is a
                            // 4-bit field, so the 16-row step takes two INCRWCs of 8.
                            TTI_INCRWC(0 /*rwc_cr*/, 8 /*rwc_d*/, 0 /*rwc_b*/, 0 /*rwc_a*/);
                            TTI_INCRWC(0 /*rwc_cr*/, 8 /*rwc_d*/, 0 /*rwc_b*/, 0 /*rwc_a*/);
                        }
                    }
                }
            }
            dst_addr_offset += 2;
            set_dst_write_addr(dst_addr_offset);
        }
        dst_addr_offset = 16;
        set_dst_write_addr(dst_addr_offset);
    }
    // Restore the ADDR_MOD_6 invariant (dest += 2) for the next op.
    addr_mod_t{.srca = {.incr = 0}, .srcb = {.incr = 0}, .dest = {.incr = 2}}.set(ADDR_MOD_6);
    topk_replay_init = 0;  // slots 0..merge_body-1 hold the merge body: the next local sort / rebuild re-records
}

template <
    bool APPROXIMATION_MODE,
    bool is_fp32_dest_acc_en,
    bool STABLE_SORT = false,
    bool FUSED = false,
    bool RANK_STAMPED = false,
    TopkTieOrder TIE_ORDER = TopkTieOrder::Unset>
inline void _bitonic_topk_rebuild(
    const bool idir, const int m_iter, const int k, const int logk, const int skip_second) {
    // The alternate stores advance dest through ADDR_MOD_6 by 32 rows.
    addr_mod_t{.srca = {.incr = 0}, .srcb = {.incr = 0}, .dest = {.incr = 32}}.set(ADDR_MOD_6);
    // NOTE (stable sort): tie-break polarity comes from TIE_ORDER, NOT from idir. The multi-core topk deliberately
    // rebuilds with an alternating per-core idir so adjacent cores emit opposite-sorted sequences;
    // deriving the tie polarity from idir here would make those flipped cores emit ties in
    // (index-ascending) order instead of the mirror (index-descending) order the global bitonic
    // merge requires, misordering equal values on wide multi-core shapes.
    // UInt16-in-32b-DEST: clear garbage high bits before compare-swap (#50215).
    topk_uint16_clear_value_tiles_high_bits();

    topk_validate_mode_combo<is_fp32_dest_acc_en, STABLE_SORT, FUSED, RANK_STAMPED, TIE_ORDER>();
    // Fused packed keys halve the load/store parts of the composite replay windows.
    constexpr int ldst_count = FUSED ? 4 : 8;         // bare load16/store16 windows
    constexpr int rebuild_win_ld8 = FUSED ? 18 : 22;  // load8 + ph1 body + store8 + 8x INCRWC
    constexpr int rebuild_win_ph1 = FUSED ? 18 : 26;  // load16 + ph1 body + store16 + 4x INCRWC
    constexpr int rebuild_win_ph2 = FUSED ? 21 : 29;  // load16 + ph2 body + store16 + 4x INCRWC
    constexpr int rebuild_win_st12 = FUSED ? 8 : 12;  // store16 + 4x INCRWC at base 13

    if constexpr (STABLE_SORT) {
        // Establish the lanes-on/flags-true CC entry invariant once; every stable comparator
        // body re-establishes it via its trailing SFPENCC, and the intervening loads/stores/
        // transposes/SFPCONFIG writes preserve CC state.
        TOPK_SFPENCC_ALL_LANES_ON();
    }

    // init replay buffer for rebuild iteration 'm_iter' if uninitialized
    bool init_rebuild = (topk_replay_init != m_iter + 1) ? true : false;

    std::uint32_t dst_addr_offset = 0;
    for (int face = 0; face < 2; face++) {
        for (int col = 0; col < 2; col++) {
            std::uint32_t total_datums_shift = (skip_second & 0x1);
            TTI_SETRWC(p_setrwc::CLR_NONE, 0, 0, 0, 0, p_setrwc::SET_D);
            std::uint32_t rebuild_m = m_iter + 1;
            std::uint32_t total_datums_to_compare =
                ((64 >> rebuild_m) < 2 * k)
                    ? 2 * k
                    : (64 >>
                       rebuild_m);  // max(2*k, 64/(2^m)) total datums to compare; there's always at least 2*K datums
            total_datums_to_compare = total_datums_to_compare >> total_datums_shift;  // Reduce by 2 if skipping last
            std::uint32_t dist = (k << rebuild_m) > 32 ? 32 : (k << rebuild_m);       // min(32, k*2^k)
            std::uint32_t ld_offset = (dist >> 4) * 32 + (dist & 0xF);
            std::uint32_t ld_dist;
            int ph = logk - 1;
            bool dir = idir;
            std::uint32_t datums_compared = 0;

            switch (ph) {
                case 0: break;
                case 1:
                    if (m_iter >= 2) {
                        while (datums_compared < total_datums_to_compare) {
                            // Groups of 8 datums being sorted at the same time
                            if constexpr (STABLE_SORT) {
                                bitonic_topk_load8<is_fp32_dest_acc_en, FUSED, RANK_STAMPED>(ld_offset);
                                bitonic_topk_ph1_st2_to_1<STABLE_SORT, TIE_ORDER>();
                                bitonic_topk_store8<is_fp32_dest_acc_en, FUSED, RANK_STAMPED>(ld_offset);
                                bitonic_topk_inc_x8_dest(64, false);
                            } else {
                                if (init_rebuild) {
                                    load_replay_buf<Exec>(0, rebuild_win_ld8, [ld_offset] {
                                        bitonic_topk_load8<is_fp32_dest_acc_en, FUSED, RANK_STAMPED>(ld_offset);
                                        bitonic_topk_ph1_st2_to_1<STABLE_SORT, TIE_ORDER>();
                                        bitonic_topk_store8<is_fp32_dest_acc_en, FUSED, RANK_STAMPED>(ld_offset);
                                        bitonic_topk_inc_x8_dest(64, false);
                                    });
                                    init_rebuild = false;
                                } else {
                                    TTI_REPLAY(0, rebuild_win_ld8, 0, 0);
                                }
                            }
                            datums_compared += 16;
                        }
                        break;
                    } else {
                        ld_dist = (ld_offset < 16) ? 4 * ld_offset : 2 * ld_offset;
                        while (datums_compared < total_datums_to_compare) {
                            if constexpr (STABLE_SORT) {
                                bitonic_topk_load16<is_fp32_dest_acc_en, FUSED, RANK_STAMPED>(ld_offset, ld_dist);
                                bitonic_topk_ph1_st2_to_1<STABLE_SORT, TIE_ORDER>();
                                bitonic_topk_store16<is_fp32_dest_acc_en, true, FUSED, RANK_STAMPED>(
                                    ld_offset, ld_dist);
                                TTI_INCRWC(0, 8, 0, 0);
                                TTI_INCRWC(0, 8, 0, 0);
                                TTI_INCRWC(0, 8, 0, 0);
                                TTI_INCRWC(0, 8, 0, 0);
                            } else {
                                // Groups of 16 datums being sorted at the same time
                                if (init_rebuild) {
                                    load_replay_buf<Exec>(0, rebuild_win_ph1, [ld_offset, ld_dist] {
                                        bitonic_topk_load16<is_fp32_dest_acc_en, FUSED, RANK_STAMPED>(
                                            ld_offset, ld_dist);
                                        bitonic_topk_ph1_st2_to_1<STABLE_SORT, TIE_ORDER>();
                                        bitonic_topk_store16<is_fp32_dest_acc_en, true, FUSED, RANK_STAMPED>(
                                            ld_offset, ld_dist);
                                        TTI_INCRWC(0, 8, 0, 0);
                                        TTI_INCRWC(0, 8, 0, 0);
                                        TTI_INCRWC(0, 8, 0, 0);
                                        TTI_INCRWC(0, 8, 0, 0);
                                    });
                                    init_rebuild = false;
                                } else {
                                    TTI_REPLAY(0, rebuild_win_ph1, 0, 0);
                                }
                            }
                            datums_compared += 16;
                        }
                        break;
                    }
                case 2:
                    while (datums_compared < total_datums_to_compare) {
                        if constexpr (STABLE_SORT) {
                            bitonic_topk_load16<is_fp32_dest_acc_en, FUSED, RANK_STAMPED>(4, ld_offset);
                            bitonic_topk_ph2_st3_to_1<STABLE_SORT, TIE_ORDER>();
                            bitonic_topk_store16<is_fp32_dest_acc_en, true, FUSED, RANK_STAMPED>(4, ld_offset);
                            TTI_INCRWC(0, 8, 0, 0);
                            TTI_INCRWC(0, 8, 0, 0);
                            TTI_INCRWC(0, 8, 0, 0);
                            TTI_INCRWC(0, 8, 0, 0);
                        } else {
                            // Groups of 16 datums being sorted at the same time
                            if (init_rebuild) {
                                load_replay_buf<Exec>(0, rebuild_win_ph2, [ld_offset] {
                                    bitonic_topk_load16<is_fp32_dest_acc_en, FUSED, RANK_STAMPED>(4, ld_offset);
                                    bitonic_topk_ph2_st3_to_1<STABLE_SORT, TIE_ORDER>();
                                    bitonic_topk_store16<is_fp32_dest_acc_en, true, FUSED, RANK_STAMPED>(4, ld_offset);
                                    TTI_INCRWC(0, 8, 0, 0);
                                    TTI_INCRWC(0, 8, 0, 0);
                                    TTI_INCRWC(0, 8, 0, 0);
                                    TTI_INCRWC(0, 8, 0, 0);
                                });
                                init_rebuild = false;
                            } else {
                                TTI_REPLAY(0, rebuild_win_ph2, 0, 0);
                            }
                        }
                        datums_compared += 16;
                    }
                    break;
                case 3:
                    while (datums_compared < total_datums_to_compare) {
                        if constexpr (STABLE_SORT) {
                            bitonic_topk_load16<is_fp32_dest_acc_en, FUSED, RANK_STAMPED>(4, 8);
                            bitonic_topk_ph3_st4_to_1<STABLE_SORT, FUSED, TIE_ORDER>(dir, init_rebuild, 8);
                            bitonic_topk_store16<is_fp32_dest_acc_en, true, FUSED, RANK_STAMPED>(4, 8);
                            TTI_INCRWC(0, 8, 0, 0);
                            TTI_INCRWC(0, 8, 0, 0);
                            TTI_INCRWC(0, 8, 0, 0);
                            TTI_INCRWC(0, 8, 0, 0);
                        } else {
                            // Groups of 16 datums being sorted at the same time
                            if (init_rebuild) {
                                load_replay_buf<Exec>(0, ldst_count, [] {
                                    bitonic_topk_load16<is_fp32_dest_acc_en, FUSED, RANK_STAMPED>(4, 8);
                                });
                                bitonic_topk_ph3_st4_to_1<STABLE_SORT, FUSED, TIE_ORDER>(dir, init_rebuild, 8);
                                load_replay_buf<Exec>(13, rebuild_win_st12, [] {
                                    bitonic_topk_store16<is_fp32_dest_acc_en, true, FUSED, RANK_STAMPED>(4, 8);
                                    TTI_INCRWC(0, 8, 0, 0);
                                    TTI_INCRWC(0, 8, 0, 0);
                                    TTI_INCRWC(0, 8, 0, 0);
                                    TTI_INCRWC(0, 8, 0, 0);
                                });
                            } else {
                                TTI_REPLAY(0, ldst_count, 0, 0);
                                bitonic_topk_ph3_st4_to_1<STABLE_SORT, FUSED, TIE_ORDER>(dir, init_rebuild, 8);
                                TTI_REPLAY(13, rebuild_win_st12, 0, 0);
                            }
                        }
                        datums_compared += 16;
                        dir = !dir;
                    }
                    break;
                default:
                    std::uint32_t num_steps = ph + 1;
                    std::uint32_t start_step = num_steps;
                    std::uint32_t end_step = 4;
                    std::uint32_t sorted_seq_length = 1 << num_steps;
                    std::uint32_t total_datums_to_compare = 64;
                    for (std::uint32_t ss = start_step; ss > end_step; ss--) {
                        // Steps N to 5
                        TTI_SETRWC(p_setrwc::CLR_NONE, 0, 0, 0, 0, p_setrwc::SET_D);
                        dir = idir;
                        datums_compared = 0;
                        std::uint32_t dist = (ss == 5) ? 16 : 32;
                        std::uint32_t inner_d =
                            dist >> 3;  // How many loops to sort the sequence of length (2^ss / 16). Each loop sorts 16
                        std::uint32_t dst_offset = 0;
                        while (datums_compared < total_datums_to_compare) {
                            for (std::uint32_t ii = 0; ii < inner_d; ii++) {
                                bitonic_topk_load16<is_fp32_dest_acc_en, FUSED, RANK_STAMPED>(
                                    4, 2 * dist);  // load/store with offset of face 1 (in row major face layout)
                                bitonic_topk_step_N<STABLE_SORT, TIE_ORDER>(dir);
                                bitonic_topk_store16<is_fp32_dest_acc_en, false, FUSED, RANK_STAMPED>(
                                    4, 2 * dist);  // load/store with offset of face 1 (in row major face layout)
                                std::uint32_t dst_inc = 8;
                                dst_offset += dst_inc;
                                bool dst_cr = false;
                                if (ii == (inner_d - 1)) {
                                    dst_cr = true;
                                    dst_inc = 4 * dist;
                                    dst_offset = 2 * dist;
                                } else if (dst_offset == 16) {
                                    dst_cr = true;
                                    dst_inc = 32;
                                }
                                bitonic_topk_inc_x8_dest(dst_inc, dst_cr);
                                datums_compared += 16;
                            }
                            dir = (datums_compared == sorted_seq_length)
                                      ? !dir
                                      : dir;  // total_sorted = total_loops * 16; if total_sorted == sorted_seq_length
                        }
                    }
                    // steps 4 to 1
                    dir = idir;
                    datums_compared = 0;
                    TTI_SETRWC(p_setrwc::CLR_NONE, 0, 0, 0, 0, p_setrwc::SET_D);
                    while (datums_compared < total_datums_to_compare) {
                        if (init_rebuild) {
                            load_replay_buf<Exec>(0, ldst_count, [] {
                                bitonic_topk_load16<is_fp32_dest_acc_en, FUSED, RANK_STAMPED>(4, 8);
                            });
                            bitonic_topk_ph3_st4_to_1<STABLE_SORT, FUSED, TIE_ORDER>(dir, init_rebuild, 8);
                            load_replay_buf<Exec>(17, ldst_count, [] {
                                bitonic_topk_store16<is_fp32_dest_acc_en, true, FUSED, RANK_STAMPED>(4, 8);
                            });
                        } else {
                            TTI_REPLAY(0, ldst_count, 0, 0);
                            bitonic_topk_ph3_st4_to_1<STABLE_SORT, FUSED, TIE_ORDER>(dir, init_rebuild, 8);
                            TTI_REPLAY(17, ldst_count, 0, 0);
                        }
                        datums_compared += 16;
                        dir = (datums_compared == sorted_seq_length) ? !dir : dir;
                    }
            }

            dst_addr_offset += 2;
            set_dst_write_addr(dst_addr_offset);
        }
        dst_addr_offset = 16;
        set_dst_write_addr(dst_addr_offset);
    }
    topk_replay_init = m_iter + 1;

    // Restore the ADDR_MOD_6 invariant (dest += 2) for the next op.
    addr_mod_t{.srca = {.incr = 0}, .srcb = {.incr = 0}, .dest = {.incr = 2}}.set(ADDR_MOD_6);
}

inline void _init_topk() {
    topk_replay_init = 0;
    _sfpu_load_config32_(0xF, 0x0, 0x4);  // Set bit [2] of the SFPU_CONTROL_REG to enable index tracking mode
    if constexpr (TOPK_UINT16_IN_FP32_DEST) {
        // Mask used to clear garbage high bits when loading UInt16 from 32-bit DEST (LREG12 / vConstIntPrgm0).
        sfpi::vConstIntPrgm0 = TOPK_LO16_MASK;
    }
}

// Rank-stamped init: index tracking ON (the true u32 indices ride the tracked
// swaps at DEST offset 128, as in the plain unfused modes) plus the tag
// complement constant. Written as an explicit set so a preceding fused-mode
// topk in the same kernel cannot leak tracking OFF. The merge programs the
// remaining stamp constants (LREG12/13/14) at each entry, since K and the
// rank base are runtime values there.
template <std::uint32_t TAG_BITS = 16>
inline void _init_topk_rank_stamped_() {
    topk_replay_init = 0;
    _sfpu_load_config32_(0xF, 0x0, 0x4);               // SFPU_CONTROL_REG: ENABLE_DEST_INDEX (bit 2) = 1
    sfpi::vConstIntPrgm0 = topk_tag_mask<TAG_BITS>();  // LREG12: tag complement operand
}

// Fused-key init: index tracking stays OFF (the packed key carries the index; there is no
// L4-7 bank to mirror). Written as an explicit clear rather than a skip so a preceding
// tracked-mode topk in the same kernel cannot leak the bit in. Programs the fuse/defuse
// mask constant; the sweeps re-program it defensively at each entry as well.
inline void _init_topk_fused_() {
    topk_replay_init = 0;
    _sfpu_load_config32_(0xF, 0x0, 0x0);    // SFPU_CONTROL_REG: ENABLE_DEST_INDEX (bit 2) = 0
    sfpi::vConstIntPrgm0 = TOPK_LO16_MASK;  // LREG12: #50215 mask + tie-complement operand
}

template <
    bool APPROXIMATION_MODE,
    bool is_fp32_dest_acc_en,
    bool STABLE_SORT = false,
    bool FUSED = false,
    bool RANK_STAMPED = false,
    ckernel::sfpu::TopkTieOrder TIE_ORDER = ckernel::sfpu::TopkTieOrder::Unset>
inline void calculate_bitonic_topk_phases_steps(
    std::uint32_t idir,
    std::uint32_t i_end_phase,
    std::uint32_t i_start_phase,
    std::uint32_t i_end_step,
    std::uint32_t i_start_step) {
    _bitonic_topk_phases_steps<APPROXIMATION_MODE, is_fp32_dest_acc_en, STABLE_SORT, FUSED, RANK_STAMPED, TIE_ORDER>(
        idir, i_end_phase, i_start_phase, i_end_step, i_start_step);
}

template <
    bool APPROXIMATION_MODE,
    bool is_fp32_dest_acc_en,
    bool idir = false,
    bool STABLE_SORT = false,
    bool FUSED = false,
    bool RANK_STAMPED = false,
    ckernel::sfpu::TopkTieOrder TIE_ORDER = ckernel::sfpu::TopkTieOrder::Unset,
    std::uint32_t TAG_BITS = 16>
inline void calculate_bitonic_topk_merge(std::uint32_t m_iter, std::uint32_t k) {
    _bitonic_topk_merge<
        APPROXIMATION_MODE,
        is_fp32_dest_acc_en,
        idir,
        STABLE_SORT,
        FUSED,
        RANK_STAMPED,
        TIE_ORDER,
        TAG_BITS>(m_iter, k);
}

template <
    bool APPROXIMATION_MODE,
    bool is_fp32_dest_acc_en,
    bool STABLE_SORT = false,
    bool FUSED = false,
    bool RANK_STAMPED = false,
    ckernel::sfpu::TopkTieOrder TIE_ORDER = ckernel::sfpu::TopkTieOrder::Unset>
inline void calculate_bitonic_topk_rebuild(
    std::uint32_t idir, std::uint32_t m_iter, std::uint32_t k, std::uint32_t logk, std::uint32_t skip_second) {
    _bitonic_topk_rebuild<APPROXIMATION_MODE, is_fp32_dest_acc_en, STABLE_SORT, FUSED, RANK_STAMPED, TIE_ORDER>(
        idir, m_iter, k, logk, skip_second);
}

// Fused-key stable topk sweeps (see _topk_fuse_tile_/_topk_defuse_tile_).
// largest is the op's GLOBAL sort order; fuse runs once per fresh 2-tile slab, defuse once on the
// final output tiles.
template <bool APPROXIMATION_MODE, bool largest>
inline void calculate_topk_fuse() {
    _topk_fuse_tile_<largest>();
}

template <
    bool APPROXIMATION_MODE,
    bool largest,
    std::uint32_t index_store_mode = static_cast<std::uint32_t>(InstrModLoadStore::INT32)>
inline void calculate_topk_defuse(std::uint32_t num_tiles) {
    _topk_defuse_tile_<largest, index_store_mode>(num_tiles);
}

// Rank-stamped stable topk stamp sweep (see _topk_stamp_local_positions_).
// The stamp runs once per freshly transposed 2-tile slab, before every local-sort call.
// largest is the op's GLOBAL sort order; TAG_BITS the tag field width (16 for bf16 values).
template <bool APPROXIMATION_MODE, bool largest, std::uint32_t TAG_BITS = 16>
inline void calculate_topk_stamp_local_positions() {
    _topk_stamp_local_positions_<largest, TAG_BITS>();
}

// Single-tile stamp with a runtime rank base: the k>32 insertion cascade's chain-position stamp
// (accumulator tile at level p gets [32p, 32p+32); the fresh chunk gets the top range once, at
// level 0; loser-tile tags ride). See _topk_stamp_tile_rank_range_.
template <bool APPROXIMATION_MODE, bool largest, std::uint32_t TAG_BITS = 16>
inline void calculate_topk_stamp_tile_rank_range(std::uint32_t dst_tile_index, std::uint32_t rank_base) {
    _topk_stamp_tile_rank_range_<largest, TAG_BITS>(dst_tile_index, rank_base);
}

template <bool APPROXIMATION_MODE, bool is_fp32_dest_acc_en>
inline void calculate_topk_canonicalize_negzero() {
    if constexpr (is_fp32_dest_acc_en && !TOPK_UINT16_IN_FP32_DEST) {
        _topk_canonicalize_negzero_value_tiles_();
    }
}

template <bool APPROXIMATION_MODE, bool FUSED = false, bool RANK_STAMPED = false, std::uint32_t TAG_BITS = 16>
inline void topk_init() {
    static_assert(!(FUSED && RANK_STAMPED), "fused and rank-stamped modes are mutually exclusive");
    static_assert(RANK_STAMPED || TAG_BITS == 16, "TAG_BITS applies to the rank-stamped mode only");
    math::reset_counters(p_setrwc::SET_ABD_F);
    if constexpr (FUSED) {
        _init_topk_fused_();
    } else if constexpr (RANK_STAMPED) {
        _init_topk_rank_stamped_<TAG_BITS>();
    } else {
        _init_topk();
    }
}

}  // namespace sfpu
}  // namespace ckernel
