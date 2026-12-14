// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

// Blackhole row-select packing for the indexer packer gate: tile packs write only selected rows and zero
// the others. Uses the packer edge masks: edge mask 0 keeps a whole row, edge mask 1 zeroes it, and each
// face reads its rows' mask choice from a row-set mapping (faces 0/1 hold tile rows 0-15, faces 2/3 rows
// 16-31). Two complementary selections are loaded at once (face-set tables 0 and 1) and the packer switches
// between them without reloading the row mappings. Default pack mode, four 16x16 faces.
//
// Every call waits for the packer to go idle first: edge masks are read as data flows through the packer,
// so a write straight after a PACR could change that PACR's output. Pair pack_row_select_init with
// pack_row_select_uninit before any unmasked pack.
#pragma once

#include <cstdint>
#include "api/compute/common.h"

#ifdef TRISC_PACK
#include "ckernel.h"
#include "ckernel_ops.h"
#include "cpack_common.h"
#include "llk_pack_common.h"
#include "sanitizer/api.h"

namespace indexer_pack_row_select {

// Row-set mapping value: two bits per face row (row r at bits 2r+1:2r) naming the edge mask that row uses.
// Spreads the 16 row bits of `zero_rows` so a set bit selects edge mask 1 (zero the row).
inline std::uint32_t row_set_mapping(std::uint32_t zero_rows) {
    std::uint32_t x = zero_rows & 0xffff;
    x = (x | (x << 8)) & 0x00ff00ff;
    x = (x | (x << 4)) & 0x0f0f0f0f;
    x = (x | (x << 2)) & 0x33333333;
    x = (x | (x << 1)) & 0x55555555;
    return x;
}

// Face-set table: two bits per face naming its row-set mapping. Faces 0/1 use `top`, faces 2/3 `bottom`.
constexpr std::uint32_t face_set_mapping(std::uint32_t top, std::uint32_t bottom) {
    return top | (top << 2) | (bottom << 4) | (bottom << 6);
}

constexpr std::uint32_t face_set_select_enable = 0x100;

inline void init() {
    SAN_HOOK(unsupported());  // the LLK sanitizer does not model these packer config writes
    using namespace ckernel;
    using namespace ckernel::packer;
    pck_edge_offset_u keep = {.val = 0};
    keep.f.mask = 0xffff;
    TTI_STALLWAIT(p_stall::STALL_CFG, p_stall::PACK);
    // The tile position steps through 16 rows per face, so the face index selects the row-set mapping.
    cfg_reg_rmw_tensix<PACK_COUNTERS_SEC0_pack_reads_per_xy_plane_RMW>(FACE_R_DIM);
    cfg_reg_rmw_tensix<PCK_EDGE_OFFSET_SEC0_mask_ADDR32, 0, 0xffffffff>(keep.val);
    cfg_reg_rmw_tensix<PCK_EDGE_OFFSET_SEC1_mask_ADDR32, 0, 0xffffffff>(0);
    cfg_reg_rmw_tensix<TILE_FACE_SET_MAPPING_0_face_set_mapping_0_ADDR32, 0, 0xffffffff>(face_set_mapping(0, 1));
    cfg_reg_rmw_tensix<TILE_FACE_SET_MAPPING_1_face_set_mapping_0_ADDR32, 0, 0xffffffff>(face_set_mapping(2, 3));
    cfg_reg_rmw_tensix<PCK_EDGE_TILE_FACE_SET_SELECT_select_ADDR32, 0, 0x1ff>(face_set_select_enable);
}

inline void load(std::uint32_t table0_zero_rows) {
    SAN_HOOK(unsupported());  // the LLK sanitizer does not model these packer config writes
    using namespace ckernel;
    // Table 1 zeroes the complementary rows: only the low bit of each two-bit row field is set, so the
    // complement mapping is an XOR with that bit in every field.
    constexpr std::uint32_t every_row = 0x55555555;
    const std::uint32_t top = row_set_mapping(table0_zero_rows);
    const std::uint32_t bottom = row_set_mapping(table0_zero_rows >> 16);
    TTI_STALLWAIT(p_stall::STALL_CFG, p_stall::PACK);
    cfg_reg_rmw_tensix<TILE_ROW_SET_MAPPING_0_row_set_mapping_0_ADDR32, 0, 0xffffffff>(top);
    cfg_reg_rmw_tensix<TILE_ROW_SET_MAPPING_1_row_set_mapping_0_ADDR32, 0, 0xffffffff>(bottom);
    cfg_reg_rmw_tensix<TILE_ROW_SET_MAPPING_2_row_set_mapping_0_ADDR32, 0, 0xffffffff>(top ^ every_row);
    cfg_reg_rmw_tensix<TILE_ROW_SET_MAPPING_3_row_set_mapping_0_ADDR32, 0, 0xffffffff>(bottom ^ every_row);
}

inline void use(std::uint32_t table) {
    SAN_HOOK(unsupported());  // the LLK sanitizer does not model these packer config writes
    using namespace ckernel;
    TTI_STALLWAIT(p_stall::STALL_CFG, p_stall::PACK);
    cfg_reg_rmw_tensix<PCK_EDGE_TILE_FACE_SET_SELECT_select_ADDR32, 0, 0x1ff>(face_set_select_enable | table);
}

inline void uninit() {
    SAN_HOOK(unsupported());  // the LLK sanitizer does not model these packer config writes
    using namespace ckernel;
    _llk_pack_reduce_mask_clear_();
    TTI_WRCFG(p_gpr::ZERO, p_cfg::WRCFG_32b, TILE_ROW_SET_MAPPING_2_row_set_mapping_0_ADDR32);
    TTI_WRCFG(p_gpr::ZERO, p_cfg::WRCFG_32b, TILE_ROW_SET_MAPPING_3_row_set_mapping_0_ADDR32);
    TTI_NOP;
    TTI_NOP;
}

}  // namespace indexer_pack_row_select
#endif

// Enable row-select packing: edge mask 0 keeps a row, edge mask 1 zeroes it; face-set table 0 maps faces to
// row-set mappings 0 (rows 0-15) and 1 (rows 16-31), table 1 to mappings 2 and 3.
ALWI void pack_row_select_init() { PACK((indexer_pack_row_select::init())); }

// Bit r set = tile row r packs as zero under table 0; table 1 zeroes the other rows.
ALWI void pack_row_select_load(std::uint32_t table0_zero_rows) {
    PACK((indexer_pack_row_select::load(table0_zero_rows)));
}

// Select which loaded row selection (0 or 1) the following packs use.
ALWI void pack_row_select_use(std::uint32_t table) { PACK((indexer_pack_row_select::use(table))); }

// Restore pass-through packing.
ALWI void pack_row_select_uninit() { PACK((indexer_pack_row_select::uninit())); }
