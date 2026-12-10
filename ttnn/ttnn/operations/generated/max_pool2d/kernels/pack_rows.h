// SPDX-FileCopyrightText: © 2026 Tenstorrent Inc.
// SPDX-License-Identifier: Apache-2.0

// max_pool2d flat_rows, the pack to the result shard: a pack of rows [r0, r0 + n)
// of one 32x32 DEST tile to n consecutive sticks of L1 (a stick: one tile row, 32 datums), nothing written outside
// them. The NEO's packer writes each real row segment of a unit straight into the cluster's result shard.
//
// Raw LLK. The library's pack-untilize (pack_untilize_dest / _llk_pack_untilize_, PACR_UNTILIZE for a 32x32 tile)
// writes whole tiles: 32 sticks from a tile's row 0, so a unit whose real rows are two or three segments with gap rows
// between them had to be packed into a frame and copied out by a data-movement thread. The library has no pack of a row
// range of a tile and no pack-untilize on a named descriptor at an L1 address. This is the strided pack the library
// keeps for tiles other than 32x32 (_llk_pack_untilize_strided_mop_config_: PACR_STRIDE moves one group of 4 rows x 16
// columns of DEST to 4 L1 rows PACK_STRIDE_OFFSET_0 apart), issued without its MOP on a 32x32 DEST tile:
//   - the descriptor is the strided one (L1AccessMode::Strided: y = 1, z = 1, an L1 "tile" is 16 datums), so a stick is
//     two L1 tiles and PACK_STRIDE_OFFSET_0 = 2 (what _llk_pack_untilize_init_<1, 1> leaves there for 32x32 tiles);
//   - tile row r is DEST rows r (columns 0..15) and r + 16 (columns 16..31) for r < 16, r + 16 and r + 32 from 16 on:
//     a group of 4 tile rows is two PACR_STRIDE, one a half, each with its DEST row in the instruction (a multiple of
//     4: the simulator refuses any other, "stride dest_row is not a multiple of 4") and its L1 tile from the packer's
//     tile counter;
//   - a segment that starts or ends inside a group of 4 packs that group under PACK_STRIDE_ROW_MASK with
//     PACK_STRIDE_NO_WRITE (a masked row is skipped, not written: llk_pack_dummy's use of the pair), the mask changed
//     by an instruction of the packer's own stream (RMWCIB, as the library's cfg_rmw before a PACR_STRIDE).
// Exact for every (r0, n) of a tile from both DEST banks and both DEST widths, nothing written outside the n sticks
// (checked on the simulator for all 528 row ranges a bank, into sentinel-filled slots). A group of 4 rows (two
// PACR_STRIDE) is a fraction of a whole-tile PACR_UNTILIZE; a change of the row mask costs nothing that shows unless
// it waits behind a STALLWAIT on the packer.

#pragma once

#include <cstdint>

#include "api/compute/common_globals.h"

namespace p2s {
constexpr std::uint32_t GROUP = 4;  // tile rows a PACR_STRIDE moves (ckernel::pack::PACR_STRIDE_ROWS)
constexpr std::uint32_t LEAD_STICKS = GROUP;  // sticks the descriptor's base lies before the first stick packed
}  // namespace p2s

#ifdef TRISC_PACK
namespace p2s {

static_assert(GROUP == ckernel::pack::PACR_STRIDE_ROWS);
// Byte 0 of THCON_PACKER0_REG3: RELU_MODE (bits 0-1), PACK_STRIDE_VAL_SOURCE (2), PACK_STRIDE_NO_WRITE (3),
// PACK_STRIDE_ROW_MASK (4-7).
constexpr std::uint32_t MASK_BITS =
    (THCON_PACKER0_REG3_PACK_STRIDE_ROW_MASK_MASK | THCON_PACKER0_REG3_PACK_STRIDE_NO_WRITE_MASK) & 0xffu;
constexpr std::uint32_t NO_WRITE_BIT = THCON_PACKER0_REG3_PACK_STRIDE_NO_WRITE_MASK;
static_assert(THCON_PACKER0_REG3_PACK_STRIDE_ROW_MASK_SHAMT == 4 && MASK_BITS == 0xf8u && NO_WRITE_BIT == 0x8u);

// The row mask the packer's stream last set (a NEO's packer is one stream).
struct Rows {
    std::uint32_t mask = 0;
    std::uint32_t base_rows = 0;  // DEST row of the tile's row 0 (the DEST bank the section packs from)
};

// The strided pack's registers, once: no column mask, row k of a group at L1 tile start + k * PACK_STRIDE_OFFSET_0,
// a masked row skipped. After _llk_pack_untilize_init_<1, 1> (PACK_STRIDE_OFFSET_0 = 2: a stick).
inline void rows_init() {
    cfg_rmw(THCON_PACKER0_REG3_PACK_STRIDE_VAL_SOURCE_RMW, 0);
    cfg_rmw(THCON_PACKER0_REG3_PACK_STRIDE_COL_MASK_RMW, 0);
    TTI_RMWCIB0(THCON_PACKER0_REG3_PACK_STRIDE_ROW_MASK_ADDR32, MASK_BITS, NO_WRITE_BIT);
}

// The DEST tile the next packs read: slot dest_idx of the bank the pack thread holds. A PACR_STRIDE reads DEST at
// THCON_PACKER0_REG0_SRC_ADDR_OFFSET (the bank: the section's release programs it, _set_packer_dest_registers_) plus
// the packer's source tile counter, in rows; PACR_UNTILIZE does not (pip_pack_untilize adds the bank to its Z counter,
// the face counter, which is therefore cleared here: the simulator refuses a strided pack with a face index).
inline void rows_source(Rows& st, const std::uint32_t dest_idx) {
    st.base_rows = dest_idx * 64;
    TTI_SET_SRC_TILE_FACE_ROW_IDX(p_set_inc_sel::FACE_SEL, p_pacr::PACK0, 0);
    TT_SET_SRC_TILE_FACE_ROW_IDX(p_set_inc_sel::TILE_SEL, p_pacr::PACK0, st.base_rows);
}

template <bool STALL>
inline void rows_mask(Rows& st, const std::uint32_t mask) {
    if (st.mask != mask) {
        st.mask = mask;
        if constexpr (STALL) {  // the packer drained before its mask changes
            TTI_STALLWAIT(p_stall::STALL_CFG, p_stall::NOTHING, p_stall::NOTHING, p_stall::PACK0);
        }
        TT_RMWCIB0(THCON_PACKER0_REG3_PACK_STRIDE_ROW_MASK_ADDR32, MASK_BITS, (mask << 4) | NO_WRITE_BIT);
    }
}

// DEST row (from the tile's row 0) of columns 0..15 of tile row g; columns 16..31 are 16 rows on.
constexpr std::uint32_t left_row(const std::uint32_t g) { return g < 16 ? g : g + 16; }

// Groups [g0, g1) of 4 tile rows (g0, g1 multiples of 4) under the mask set, group g0's row 0 at L1 stick `stick` of
// descriptor bfd (sticks from the descriptor's base): the left halves, then the right halves, the L1 tile counter
// stepping 4 sticks (8 tiles of 16 datums) a pack.
inline void rows_groups(const std::uint32_t bfd, const std::uint32_t g0, const std::uint32_t g1, const std::uint32_t stick) {
    for (std::uint32_t half = 0; half < 2; ++half) {
        TT_SET_DST_TILE_FACE_ROW_IDX(p_set_inc_sel::TILE_SEL, p_pacr::PACK0, 2 * stick + half);
        for (std::uint32_t g = g0; g < g1; g += GROUP) {
            TT_PACR_STRIDE((left_row(g) + 16 * half) / GROUP /*Src_Row_Idx_or_Inc_Mul4*/, 0 /*Src_Row_Idx_Inc*/,
                           3 /*L1_Tile_Idx_or_Tile_Idx_Inc: +8*/, 1 /*Tile_Idx_Inc*/, 0 /*L1_16datums_Row_Index*/, bfd,
                           0 /*PackerSel*/, 0 /*ClrDatValid*/);
        }
    }
}

// Tile rows [r0, r0 + n) of the source tile -> sticks [stick, stick + n) of descriptor bfd, whose base lies LEAD_STICKS
// sticks before stick 0 (a group that starts before the segment addresses, and skips, up to GROUP - 1 sticks before
// it). PART bit 0: the whole groups of the segment; bit 1: its first and last group where the segment covers them in
// part (under a row mask). A caller with several segments packs every segment's whole groups first: one mask change a
// distinct partial group.
template <std::uint32_t PART, bool STALL>
inline void pack_rows(Rows& st, const std::uint32_t bfd, const std::uint32_t r0, const std::uint32_t n,
                      const std::uint32_t stick) {
    constexpr std::uint32_t ALL = (1u << GROUP) - 1;
    const std::uint32_t end = r0 + n;
    std::uint32_t g0 = r0 & ~(GROUP - 1);          // the first group
    std::uint32_t g1 = (end + GROUP - 1) & ~(GROUP - 1);  // past the last group
    const std::uint32_t lead = r0 - g0;            // rows of the first group before the segment
    const std::uint32_t trail = g1 - end;          // rows of the last group past it
    const std::uint32_t at = stick + LEAD_STICKS - r0;  // the stick of tile row 0, from the descriptor's base
    const std::uint32_t lead_mask = (1u << lead) - 1;
    const std::uint32_t trail_mask = (ALL << (GROUP - trail)) & ALL;
    if (g1 - g0 == GROUP) {  // one group
        const std::uint32_t mask = lead_mask | trail_mask;
        if (mask == 0 ? (PART & 1u) != 0 : (PART & 2u) != 0) {
            rows_mask<STALL>(st, mask);
            rows_groups(bfd, g0, g1, at + g0);
        }
        return;
    }
    if constexpr ((PART & 2u) != 0) {
        if (lead != 0) {
            rows_mask<STALL>(st, lead_mask);
            rows_groups(bfd, g0, g0 + GROUP, at + g0);
        }
        if (trail != 0) {
            rows_mask<STALL>(st, trail_mask);
            rows_groups(bfd, g1 - GROUP, g1, at + g1 - GROUP);
        }
    }
    if constexpr ((PART & 1u) != 0) {
        g0 += lead != 0 ? GROUP : 0;
        g1 -= trail != 0 ? GROUP : 0;
        if (g0 < g1) {
            rows_mask<STALL>(st, 0);
            rows_groups(bfd, g0, g1, at + g0);
        }
    }
}

}  // namespace p2s
#endif
