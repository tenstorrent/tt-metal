// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

// Row-select packing for the indexer packer gate: tile packs write only selected rows and zero the others.
// Faces 0/1 (rows 0-15) and 2/3 (rows 16-31) use row-set mappings 0 and 1: through face-set table 0 on
// Blackhole, and on Wormhole, where each packer packs one face, through the per-packer selectors in the
// upper half of PCK_EDGE_OFFSET_SEC0. Each row selects one of two edge masks. Swapping those masks
// complements the selection without changing the row mappings. This uses the same packer registers as the
// LLK reduce masks.
//
// Wait for THCON to finish the GPR writes before WRCFG reads them. Wait for PACK to go idle as well,
// since a mask write straight after a PACR could change its output. Pair pack_row_select_init with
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
// Spreads the 16 row bits of `zero_rows` so a set bit selects edge mask 1.
inline std::uint32_t row_set_mapping(std::uint32_t zero_rows) {
    std::uint32_t x = zero_rows & 0xffff;
    x = (x | (x << 8)) & 0x00ff00ff;
    x = (x | (x << 4)) & 0x0f0f0f0f;
    x = (x | (x << 2)) & 0x33333333;
    x = (x | (x << 1)) & 0x55555555;
    return x;
}

#ifndef ARCH_BLACKHOLE
// PCK_EDGE_OFFSET_SEC0 above its mask: packers 2 and 3 (faces 2 and 3) use row-set mapping 1.
constexpr std::uint32_t packer_row_set_select = [] {
    ckernel::packer::pck_edge_offset_u offset = {.val = 0};
    offset.f.tile_row_set_select_pack2 = 1;
    offset.f.tile_row_set_select_pack3 = 1;
    return offset.val;
}();
#endif

// TMP_LO has a zero upper halfword. Reload it because other pack operations use it as scratch.
inline void use(bool invert) {
    SAN_HOOK(unsupported());  // the LLK sanitizer does not model these packer config writes
    using namespace ckernel;
    TTI_SETDMAREG(0, 0xffff, 0, LO_16(p_gpr_pack::TMP_LO));
#ifndef ARCH_BLACKHOLE
    // SEC0 also holds the packer selectors, so it takes a full word of its own.
    TT_SETDMAREG(0, invert ? 0 : 0xffff, 0, LO_16(p_gpr_pack::TMP0));
    TTI_SETDMAREG(0, UPPER_HALFWORD(packer_row_set_select), 0, HI_16(p_gpr_pack::TMP0));
#endif
    TTI_STALLWAIT(p_stall::STALL_CFG, p_stall::PACK | p_stall::THCON);
#ifdef ARCH_BLACKHOLE
    if (invert) {
        TTI_WRCFG(p_gpr::ZERO, p_cfg::WRCFG_32b, PCK_EDGE_OFFSET_SEC0_mask_ADDR32);
        TTI_WRCFG(p_gpr_pack::TMP_LO, p_cfg::WRCFG_32b, PCK_EDGE_OFFSET_SEC1_mask_ADDR32);
    } else {
        TTI_WRCFG(p_gpr_pack::TMP_LO, p_cfg::WRCFG_32b, PCK_EDGE_OFFSET_SEC0_mask_ADDR32);
        TTI_WRCFG(p_gpr::ZERO, p_cfg::WRCFG_32b, PCK_EDGE_OFFSET_SEC1_mask_ADDR32);
    }
#else
    TTI_WRCFG(p_gpr_pack::TMP0, p_cfg::WRCFG_32b, PCK_EDGE_OFFSET_SEC0_mask_ADDR32);
    if (invert) {
        TTI_WRCFG(p_gpr_pack::TMP_LO, p_cfg::WRCFG_32b, PCK_EDGE_OFFSET_SEC1_mask_ADDR32);
    } else {
        TTI_WRCFG(p_gpr::ZERO, p_cfg::WRCFG_32b, PCK_EDGE_OFFSET_SEC1_mask_ADDR32);
    }
#endif
    TTI_NOP;
    TTI_NOP;
}

inline void init() {
    using namespace ckernel;
    use(false);
#ifdef ARCH_BLACKHOLE
    // Two bits per face. Faces 2 and 3 use row-set mapping 1.
    constexpr std::uint32_t face_set_mapping = (1u << 4) | (1u << 6);
    constexpr std::uint32_t face_set_select_enable = 0x100;
    cfg_reg_rmw_tensix<PACK_COUNTERS_SEC0_pack_reads_per_xy_plane_RMW>(FACE_R_DIM);
    cfg_reg_rmw_tensix<TILE_FACE_SET_MAPPING_0_face_set_mapping_0_ADDR32, 0, 0xffffffff>(face_set_mapping);
    cfg_reg_rmw_tensix<PCK_EDGE_TILE_FACE_SET_SELECT_select_ADDR32, 0, 0x1ff>(face_set_select_enable);
#else
    cfg_reg_rmw_tensix<PACK_COUNTERS_SEC0_pack_reads_per_xy_plane_RMW>(FACE_R_DIM);
    cfg_reg_rmw_tensix<PACK_COUNTERS_SEC1_pack_reads_per_xy_plane_RMW>(FACE_R_DIM);
    cfg_reg_rmw_tensix<PACK_COUNTERS_SEC2_pack_reads_per_xy_plane_RMW>(FACE_R_DIM);
    cfg_reg_rmw_tensix<PACK_COUNTERS_SEC3_pack_reads_per_xy_plane_RMW>(FACE_R_DIM);
#endif
}

inline void load(std::uint32_t zero_rows) {
    SAN_HOOK(unsupported());  // the LLK sanitizer does not model these packer config writes
    using namespace ckernel;
    const std::uint32_t top = row_set_mapping(zero_rows);
    const std::uint32_t bottom = row_set_mapping(zero_rows >> 16);
    TT_SETDMAREG(0, LOWER_HALFWORD(top), 0, LO_16(p_gpr_pack::TMP0));
    TT_SETDMAREG(0, UPPER_HALFWORD(top), 0, HI_16(p_gpr_pack::TMP0));
    TT_SETDMAREG(0, LOWER_HALFWORD(bottom), 0, LO_16(p_gpr_pack::TMP1));
    TT_SETDMAREG(0, UPPER_HALFWORD(bottom), 0, HI_16(p_gpr_pack::TMP1));
    TTI_STALLWAIT(p_stall::STALL_CFG, p_stall::PACK | p_stall::THCON);
    TTI_WRCFG(p_gpr_pack::TMP0, p_cfg::WRCFG_32b, TILE_ROW_SET_MAPPING_0_row_set_mapping_0_ADDR32);
    TTI_WRCFG(p_gpr_pack::TMP1, p_cfg::WRCFG_32b, TILE_ROW_SET_MAPPING_1_row_set_mapping_0_ADDR32);
    TTI_NOP;
    TTI_NOP;
}

inline void uninit() {
    SAN_HOOK(unsupported());  // the LLK sanitizer does not model these packer config writes
    _llk_pack_reduce_mask_clear_();
}

}  // namespace indexer_pack_row_select
#endif

// Start with edge mask 0 keeping rows and edge mask 1 zeroing them.
// Call pack_row_select_load before the first pack to initialize both row mappings.
ALWI void pack_row_select_init() { PACK((indexer_pack_row_select::init())); }

// A set bit zeroes that row in the initial selection. Loading preserves the current inversion.
ALWI void pack_row_select_load(std::uint32_t zero_rows) { PACK((indexer_pack_row_select::load(zero_rows))); }

// Set invert to pack the complement of the loaded selection.
ALWI void pack_row_select_use(bool invert) { PACK((indexer_pack_row_select::use(invert))); }

// Restore pass-through packing.
ALWI void pack_row_select_uninit() { PACK((indexer_pack_row_select::uninit())); }
