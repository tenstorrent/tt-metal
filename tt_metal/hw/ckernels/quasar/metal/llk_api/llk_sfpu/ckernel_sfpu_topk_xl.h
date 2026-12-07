// SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
//
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <cstdint>
#include <type_traits>
#include <utility>

#include "ckernel.h"
#include "ckernel_addrmod.h"
#include "ckernel_ops.h"
#include "ckernel_trisc_common.h"
#include "cmath_common.h"
#include "llk_assert.h"
#include "sfpi.h"

namespace ckernel {
namespace sfpu {

/** @brief Phase run by @ref calculate_topk_xl. */
enum class TopkXlOp : std::uint32_t {
    LocalSort,                          // arg = ascending
    LocalSortEarlyExit,                 // arg = ascending; K >= 1024
    Merge,                              // arg unused
    Rebuild,                            // arg = ascending
    RebuildColumns,                     // arg = ascending; K == 1024, fused
    Stamp,                              // TPARAM = core_id (column-major)
    StampRowMajor,                      // TPARAM = core_id (row-major numbering)
    StampRt,                            // arg = chunk_id (< 32)
    SeparateIndices,                    // TPARAM = group_id (shift in LREG12)
    SeparateIndicesRowMajor,            // chunk base in LREG12
    SeparateIndicesRowMajorGlobal,      // field mask in LREG12
    SeparateIndicesRowMajorGlobalBase,  // arg = seg_base
    AdvanceChunkBase,                   // dst_index unused; LREG12 += K
    RemoveMsbValues,
    MarkNegInfIndices,
    MoveSegmentResult,  // K == 2048
};

/** @brief State programmed by @ref init_topk_xl. */
enum class TopkXlInit : std::uint32_t {
    Sort,                           // no-op beyond the base SFPU init
    SeparateIndices,                // arg = group_id_bit_shift -> LREG12
    SeparateIndicesRowMajor,        // arg = chunk_base -> LREG12; LREG13 = 0xF; LREG14 = 1
    SeparateIndicesRowMajorGlobal,  // LREG12 = 0xF800; LREG13 = 0xF; LREG14 = 1
};

namespace topk_xl {

// Dest row offsets. A Tile32x32 is 64 rows of 16 columns; address bit 1 selects the odd columns.
constexpr std::uint32_t FACE_INC = 16;
constexpr std::uint32_t HALF_FACE_INC = FACE_INC / 2;      // 8
constexpr std::uint32_t QUARTER_FACE_INC = FACE_INC / 4;   // 4
constexpr std::uint32_t EIGHTH_FACE_INC = FACE_INC / 8;    // 2
constexpr std::uint32_t TWO_FACE_INC = 2 * FACE_INC;       // 32
constexpr std::uint32_t THREE_FACE_INC = 3 * FACE_INC;     // 48
constexpr std::uint32_t TILE_ROWS = 4 * FACE_INC;          // 64
constexpr std::uint32_t ODD_COLUMN_RWC = EIGHTH_FACE_INC;  // 2: Dest RWC base of the odd columns

constexpr std::uint32_t REPLAY_BANK_DEPTH = 32;

// SFPSWAP imm12 bit 0: 0 = two's-complement int32 compare (fused keys), 1 = fp32 compare (unfused values).
constexpr std::uint32_t TOPK_XL_SWAP_IMM12_INT32 = 0x0;
constexpr std::uint32_t TOPK_XL_SWAP_IMM12_FP32 = 0x1;

// SFPU control register bits and SFPCONFIG modes.
constexpr std::uint32_t SFPU_CTRL_INDEX_TRACKING = 0x0004;  // bit 2: SFPSWAP moves LREG(4+VC) <-> LREG(4+VD) too
constexpr std::uint32_t SFPU_CTRL_SWAP_INVERT = 0x0100;     // bit 8: reverse the SFPSWAP direction
constexpr std::uint32_t SFPU_CTRL_REG = p_sfpconfig::SFPU_CTRL;
constexpr std::uint32_t SFPCFG_IMM16 = 0x1;                   // value from imm16, all columns
constexpr std::uint32_t SFPCFG_FROM_LREG0 = 0x0;              // value from LREG0 row 0
constexpr std::uint32_t SFPCFG_COLUMN_MASK_FROM_LREG0 = 0x8;  // imm16 = column mask, value from LREG0

// SFPCONFIG column masks for SFPU_CTRL_SWAP_INVERT; bit 2c is column c.
enum class LaneFlip : std::uint32_t {
    EVERY_LANE = 0x4444,     // columns 1, 3, 5, 7
    EVERY_2_LANES = 0x5050,  // columns 2-3, 6-7
    EVERY_4_LANES = 0x5500,  // columns 4-7
};

constexpr std::uint32_t SFPIADD_MOD1_IMM_NO_CC = sfpi::SFPIADD_MOD1_ARG_IMM | sfpi::SFPIADD_MOD1_CC_NONE;  // 5
constexpr std::uint32_t SFPIADD_MOD1_REG_NO_CC = sfpi::SFPIADD_MOD1_CC_NONE;                               // 4
constexpr std::uint32_t SFPSHFT_MOD1_IMM_LOGICAL = 1;                      // shift VD by imm12, logical
constexpr std::uint32_t SFPSHFT_MOD1_REG_LOGICAL = 0;                      // shift VD by RG[VC], logical
constexpr std::uint32_t SFPSETCC_MOD1_EQ0 = sfpi::SFPSETCC_MOD1_LREG_EQ0;  // 6
constexpr std::uint32_t SFPSETCC_IMM12_INT = 0;                            // imm12 bit 11 clear: test src_c as int32
constexpr std::uint32_t SFPMOV_MOD1_COPY = 0;

constexpr std::uint32_t FP32_NEG_INF_HI16 = 0xFF80;        // -inf upper half
constexpr std::uint32_t FP32_NEG_INF_LO16 = 0x0000;        // -inf lower half
constexpr std::uint32_t TOPK_INVALID_INDEX_HALF = 0xFFFF;  // both halves of the invalid-index marker
constexpr std::uint32_t HALF_WORD_ZERO = 0x0000;           // clears one half of an LREG

// Index stamp layout: bits [15:11] chunk / core id, [10:0] position in the chunk.
constexpr std::uint32_t CHUNK_ID_SHIFT = 11;
constexpr std::uint32_t CHUNK_ID_LIMIT = 32;
constexpr std::uint32_t CHUNK_ID_FIELD_MASK = 0xF800;
constexpr std::uint32_t CHUNK_INDEX_BITS = 5;  // seg_base must be a multiple of 2^5 * K
constexpr std::uint32_t MAX_GROUP_ID = 0xFFFF;
constexpr std::uint32_t MAX_GROUP_ID_SHIFT = 16;

// Row-major decode constants held in LREG13 / LREG14.
constexpr std::uint32_t ROW_DECODE_MASK4 = 0x000F;
constexpr std::uint32_t ROW_DECODE_BIT_MASK1 = 0x0001;

// Programmable constant LREG12-14, read as SFPU operands: chunk base / field mask / group shift, decode masks.
constexpr std::uint32_t PROG_LREG12 = p_sfpconfig::PROG_CONST_LREG12;
constexpr std::uint32_t PROG_LREG13 = p_sfpconfig::PROG_CONST_LREG13;
constexpr std::uint32_t PROG_LREG14 = p_sfpconfig::PROG_CONST_LREG14;

// LREG15 (sfpi::CREG_IDX_TILEID) holds 2 * (8 * row + slice) = 16 * row + 2 * slice for each lane, the Blackhole
// LTILEID pattern (lanes 0, 2, ..., 62); measured on ttsim, where 8 * slice + row scrambled the stamp.
constexpr std::uint32_t LANE_ID_LREG = sfpi::CREG_IDX_TILEID;
constexpr std::uint32_t LANE_COLUMN_MASK = 0x000F;            // 2 * slice: the lane's even Dest column
constexpr std::uint32_t LANE_ROW_SHIFT_RIGHT = (-4) & 0xFFF;  // row

// Column-major stamp: index = col << 6 | tile << 5 | row; lane column = 2 * slice + parity.
constexpr std::uint32_t COLMAJOR_COLUMN_SHIFT = 6;             // (2 * slice) << 6
constexpr std::uint32_t COLMAJOR_ODD_COLUMN_STEP = 1 << 6;     // 64: odd column
constexpr std::uint32_t COLMAJOR_FACE_STEP = FACE_INC << 6;    // 1024: next face, 16 columns on
constexpr std::uint32_t COLMAJOR_ROW_STEP = QUARTER_FACE_INC;  // 4: next 4 rows
constexpr std::uint32_t COLMAJOR_FACE_PAIR_STEP = 0;           // the row field carries into the tile bit

// Row-major stamp: index = Dest offset in the chunk = 16 * Dest row + column.
constexpr std::uint32_t ROWMAJOR_ROW_SHIFT = 4;  // 16 * row
constexpr std::uint32_t ROWMAJOR_ODD_COLUMN_STEP = 1;
constexpr std::uint32_t ROWMAJOR_FACE_STEP = 16 * FACE_INC;         // 256
constexpr std::uint32_t ROWMAJOR_ROW_STEP = 16 * QUARTER_FACE_INC;  // 64
constexpr std::uint32_t ROWMAJOR_FACE_PAIR_STEP = 16 * FACE_INC;    // 256: skips the face the odd group covered

// Right shifts of the row-major decode, as 12-bit two's-complement SFPSHFT immediates.
constexpr std::uint32_t DECODE_SHIFT_R6 = (-6) & 0xFFF;
constexpr std::uint32_t DECODE_SHIFT_R10 = (-10) & 0xFFF;
constexpr std::uint32_t DECODE_SHIFT_R4 = (-4) & 0xFFF;
constexpr std::uint32_t DECODE_SHIFT_R5 = (-5) & 0xFFF;

constexpr std::uint32_t MOVE_SEGMENT_TILES = 4;

enum class Stride : std::uint32_t {
    ONE = 1,
    TWO = 2,
    FOUR = 4,
    EIGHT = 8,
    SIXTEEN = 16,
};

enum class WindowSize : std::uint32_t {
    TWO = 2,
    FOUR = 4,
    EIGHT = 8,
    SIXTEEN = 16,
    THIRTY_TWO = 32,
};

enum class Order : std::uint32_t {
    DESCENDING,
    ASCENDING,
};

enum class Fused : std::uint32_t {
    No,
    Yes,
};

enum class EarlyExit : std::uint32_t {
    No,
    Yes,
};

enum class Transposes : std::uint32_t {
    BOTH,
    NO_LEADING,
    NO_TRAILING,
    NONE,
};

enum class ReplayMode : std::uint32_t {
    RECORD,
    REPLAY,
};

enum class GroupOffset : std::uint32_t {
    ODD_COLUMNS = EIGHTH_FACE_INC,
    HALF_FACE = HALF_FACE_INC,
    ONE_FACE = FACE_INC,
    TWO_FACES = TWO_FACE_INC,
    FOUR_FACES = 4 * FACE_INC,
};

enum class IndicesOffset : std::uint32_t {
    NONE = 0,
    ONE_TILE = 4 * FACE_INC,
    TWO_TILES = 8 * FACE_INC,
};

enum class DstAdvance : std::uint32_t {
    NONE = 0,
    HALF_FACE = HALF_FACE_INC,
    ONE_FACE = FACE_INC,
    TWO_FACES = TWO_FACE_INC,
    THREE_FACES = THREE_FACE_INC,
};

// ADDR_MOD_6 fold of the sort, rebuild and fused merge calls.
constexpr std::uint32_t SORT_ADDR_MOD6_INC = FACE_INC;

template <std::uint32_t K>
struct Geometry {
    static_assert(K == 512 || K == 1024 || K == 2048, "K must be 512, 1024 or 2048");
    static constexpr std::uint32_t rsf = K / 512;
    static constexpr std::uint32_t tps = K == 2048 ? 2 : 1;
    static constexpr std::uint32_t indices_offset = TILE_ROWS * tps;
    static constexpr std::uint32_t row_pair_iterations = rsf * 16;
};

template <std::uint32_t INC>
inline void set_addr_mod6() {
    addr_mod_t{
        .srca = {.incr = 0},
        .srcb = {.incr = 0},
        .dest = {.incr = INC},
    }
        .set(ADDR_MOD_6);
}

template <std::uint32_t ROW>
inline void set_dest_rwc() {
    TTI_SETRWC(p_setrwc::CLR_NONE, 0 /*rwc_cr*/, ROW, p_setrwc::SET_D);
}

// Reset the Dest RWC to the base of the current column (0 even, ODD_COLUMN_RWC odd).
inline void reset_dest_rwc(const std::uint32_t col_rwc) {
    if (col_rwc == 0) {
        set_dest_rwc<0>();
    } else {
        set_dest_rwc<ODD_COLUMN_RWC>();
    }
}

template <std::uint32_t START, std::uint32_t LEN>
inline void replay() {
    static_assert(START + LEN <= REPLAY_BANK_DEPTH, "replay range must fit the 32-slot bank");
    TTI_REPLAY(START, LEN, 0 /*last*/, 0 /*set_mutex*/, 0 /*execute_while_loading*/, 0 /*load_mode*/);
}

template <std::uint32_t CTRL>
inline void set_sfpu_ctrl() {
    TTI_SFPCONFIG(CTRL, SFPU_CTRL_REG, SFPCFG_IMM16);
}

template <Fused FUSED>
constexpr std::uint32_t sort_sfpu_ctrl() {
    if constexpr (FUSED == Fused::Yes) {
        return 0;
    } else {
        return SFPU_CTRL_INDEX_TRACKING;
    }
}

template <Fused FUSED>
constexpr std::uint32_t swap_imm12() {
    if constexpr (FUSED == Fused::Yes) {
        return TOPK_XL_SWAP_IMM12_INT32;
    } else {
        return TOPK_XL_SWAP_IMM12_FP32;
    }
}

template <std::uint32_t DEST>
inline void config_from_lreg0() {
    TTI_SFPNOP(
        0 /*srcs_wr_done*/,
        0 /*srcs_rd_done*/,
        0 /*dest_done*/);  // TEN-4605: SFPCONFIG reading LREG0 right after a write to LREG0
    TTI_SFPCONFIG(0 /*imm16_math*/, DEST, SFPCFG_FROM_LREG0);
}

template <std::uint32_t DEST>
inline void load_config32(const std::uint32_t upper16, const std::uint32_t lower16) {
    TT_SFPLOADI(p_sfpu::LREG0, sfpi::SFPLOADI_MOD0_LOWER, lower16);
    TT_SFPLOADI(p_sfpu::LREG0, sfpi::SFPLOADI_MOD0_UPPER, upper16);
    config_from_lreg0<DEST>();
}

template <std::uint32_t DEST, std::uint32_t UPPER16, std::uint32_t LOWER16>
inline void load_config32() {
    TTI_SFPLOADI(p_sfpu::LREG0, sfpi::SFPLOADI_MOD0_LOWER, LOWER16);
    TTI_SFPLOADI(p_sfpu::LREG0, sfpi::SFPLOADI_MOD0_UPPER, UPPER16);
    config_from_lreg0<DEST>();
}

template <LaneFlip FLIP>
inline void set_lane_flip() {
    TTI_SFPLOADI(p_sfpu::LREG0, sfpi::SFPLOADI_MOD0_USHORT, SFPU_CTRL_SWAP_INVERT);
    TTI_SFPNOP(
        0 /*srcs_wr_done*/,
        0 /*srcs_rd_done*/,
        0 /*dest_done*/);  // TEN-4605: SFPCONFIG reading LREG0 right after a write to LREG0
    TTI_SFPCONFIG(static_cast<std::uint32_t>(FLIP), SFPU_CTRL_REG, SFPCFG_COLUMN_MASK_FROM_LREG0);
}

inline void clear_lane_flip() { set_sfpu_ctrl<0>(); }

// =============================================================================
//  Compare-exchange layer
// =============================================================================

constexpr bool is_after_transpose(Stride stride) { return stride == Stride::ONE || stride == Stride::TWO; }

constexpr std::uint32_t lreg_stride(Stride stride) {
    const std::uint32_t positions = static_cast<std::uint32_t>(stride);
    return is_after_transpose(stride) ? positions : positions / 4;
}

constexpr std::uint32_t lreg_flip_bit(Stride stride, WindowSize window) {
    if (window == WindowSize::TWO || (window == WindowSize::EIGHT && !is_after_transpose(stride))) {
        return 2;
    }
    if (window == WindowSize::SIXTEEN) {
        return 4;
    }
    return 0;
}

constexpr std::uint32_t swap_mode(Stride stride, WindowSize window) {
    if (is_after_transpose(stride) && window == WindowSize::FOUR) {
        return p_sfpswap::ROWS_02_MAX;
    }
    if (is_after_transpose(stride) && window == WindowSize::EIGHT) {
        return p_sfpswap::ROWS_01_MAX;
    }
    return p_sfpswap::ALL_ROWS_MAX;
}

template <Stride STRIDE, WindowSize WINDOW_SIZE, Order ORDER, Fused FUSED, std::uint32_t PAIR>
inline __attribute__((always_inline)) void element_swap_pair() {
    constexpr std::uint32_t stride = lreg_stride(STRIDE);
    constexpr std::uint32_t lo = (PAIR / stride) * 2 * stride + PAIR % stride;
    constexpr std::uint32_t hi = lo + stride;
    constexpr std::uint32_t flip = lreg_flip_bit(STRIDE, WINDOW_SIZE);
    constexpr bool lo_is_vd = (ORDER == Order::ASCENDING) != ((lo & flip) != 0);
    constexpr std::uint32_t vc = lo_is_vd ? hi : lo;
    constexpr std::uint32_t vd = lo_is_vd ? lo : hi;
    TTI_SFPSWAP(swap_imm12<FUSED>(), vc, vd, swap_mode(STRIDE, WINDOW_SIZE));
}

template <Stride STRIDE, WindowSize WINDOW_SIZE, Order ORDER, Fused FUSED, std::uint32_t... PAIRS>
inline __attribute__((always_inline)) void element_swap_pairs(std::integer_sequence<std::uint32_t, PAIRS...>) {
    (element_swap_pair<STRIDE, WINDOW_SIZE, ORDER, FUSED, PAIRS>(), ...);
}

template <Stride STRIDE, WindowSize WINDOW_SIZE, Order ORDER, Fused FUSED = Fused::Yes>
inline __attribute__((always_inline)) void element_swap() {
    static_assert(
        2 * static_cast<std::uint32_t>(STRIDE) <= static_cast<std::uint32_t>(WINDOW_SIZE),
        "STRIDE must be at most half of WINDOW_SIZE");
    static_assert(FUSED == Fused::Yes || lreg_stride(STRIDE) < 4, "unfused swaps stay within LREG0-3");
    constexpr std::uint32_t pairs = FUSED == Fused::Yes ? 4 : 2;
    element_swap_pairs<STRIDE, WINDOW_SIZE, ORDER, FUSED>(std::make_integer_sequence<std::uint32_t, pairs>{});
}

// =============================================================================
//  Load / store helpers
// =============================================================================

// Last store of a helper: ADDR_MOD_6 when ADV is the call's ADDR_MOD_6 fold, otherwise ADDR_MOD_7 and an INCRWC.
template <std::uint32_t LREG, std::uint32_t MODE, std::uint32_t ADDR, std::uint32_t ADV, std::uint32_t FOLD>
inline void store_advancing() {
    if constexpr (ADV == 0) {
        TTI_SFPSTORE(LREG, MODE, ADDR_MOD_7, 0 /*done*/, ADDR);
    } else if constexpr (ADV == FOLD) {
        TTI_SFPSTORE(LREG, MODE, ADDR_MOD_6, 0 /*done*/, ADDR);
    } else {
        TTI_SFPSTORE(LREG, MODE, ADDR_MOD_7, 0 /*done*/, ADDR);
        TTI_INCRWC(0 /*rwc_cr*/, 0 /*rwc_a*/, 0 /*rwc_b*/, ADV);
    }
}

template <std::uint32_t ADV, std::uint32_t FOLD>
constexpr std::uint32_t store_advancing_len() {
    return (ADV == 0 || ADV == FOLD) ? 1 : 2;
}

template <std::uint32_t G = FACE_INC>
inline void load16_rows_x2() {
    TTI_SFPLOAD(p_sfpu::LREG0, p_sfpu::sfpmem::INT32, ADDR_MOD_7, 0 /*done*/, 0 /*dest_reg_addr*/);
    TTI_SFPLOAD(p_sfpu::LREG1, p_sfpu::sfpmem::INT32, ADDR_MOD_7, 0 /*done*/, 4 /*dest_reg_addr*/);
    TTI_SFPLOAD(p_sfpu::LREG2, p_sfpu::sfpmem::INT32, ADDR_MOD_7, 0 /*done*/, 8 /*dest_reg_addr*/);
    TTI_SFPLOAD(p_sfpu::LREG3, p_sfpu::sfpmem::INT32, ADDR_MOD_7, 0 /*done*/, 12 /*dest_reg_addr*/);
    TTI_SFPLOAD(p_sfpu::LREG4, p_sfpu::sfpmem::INT32, ADDR_MOD_7, 0 /*done*/, G + 0 /*dest_reg_addr*/);
    TTI_SFPLOAD(p_sfpu::LREG5, p_sfpu::sfpmem::INT32, ADDR_MOD_7, 0 /*done*/, G + 4 /*dest_reg_addr*/);
    TTI_SFPLOAD(p_sfpu::LREG6, p_sfpu::sfpmem::INT32, ADDR_MOD_7, 0 /*done*/, G + 8 /*dest_reg_addr*/);
    TTI_SFPLOAD(p_sfpu::LREG7, p_sfpu::sfpmem::INT32, ADDR_MOD_7, 0 /*done*/, G + 12 /*dest_reg_addr*/);
}

template <std::uint32_t G = FACE_INC>
inline void store_first_7_rows_x2() {
    TTI_SFPSTORE(p_sfpu::LREG0, p_sfpu::sfpmem::INT32, ADDR_MOD_7, 0 /*done*/, 0 /*dest_reg_addr*/);
    TTI_SFPSTORE(p_sfpu::LREG1, p_sfpu::sfpmem::INT32, ADDR_MOD_7, 0 /*done*/, 4 /*dest_reg_addr*/);
    TTI_SFPSTORE(p_sfpu::LREG2, p_sfpu::sfpmem::INT32, ADDR_MOD_7, 0 /*done*/, 8 /*dest_reg_addr*/);
    TTI_SFPSTORE(p_sfpu::LREG3, p_sfpu::sfpmem::INT32, ADDR_MOD_7, 0 /*done*/, 12 /*dest_reg_addr*/);
    TTI_SFPSTORE(p_sfpu::LREG4, p_sfpu::sfpmem::INT32, ADDR_MOD_7, 0 /*done*/, G + 0 /*dest_reg_addr*/);
    TTI_SFPSTORE(p_sfpu::LREG5, p_sfpu::sfpmem::INT32, ADDR_MOD_7, 0 /*done*/, G + 4 /*dest_reg_addr*/);
    TTI_SFPSTORE(p_sfpu::LREG6, p_sfpu::sfpmem::INT32, ADDR_MOD_7, 0 /*done*/, G + 8 /*dest_reg_addr*/);
}

template <std::uint32_t G = FACE_INC, std::uint32_t ADV = 0, std::uint32_t FOLD = SORT_ADDR_MOD6_INC>
inline void store16_rows_x2() {
    store_first_7_rows_x2<G>();
    store_advancing<p_sfpu::LREG7, p_sfpu::sfpmem::INT32, G + 12, ADV, FOLD>();
}

template <std::uint32_t ADV, std::uint32_t FOLD = SORT_ADDR_MOD6_INC>
inline void store4_rows_top_only() {
    TTI_SFPSTORE(p_sfpu::LREG0, p_sfpu::sfpmem::INT32, ADDR_MOD_7, 0 /*done*/, 0 /*dest_reg_addr*/);
    TTI_SFPSTORE(p_sfpu::LREG1, p_sfpu::sfpmem::INT32, ADDR_MOD_7, 0 /*done*/, 4 /*dest_reg_addr*/);
    TTI_SFPSTORE(p_sfpu::LREG2, p_sfpu::sfpmem::INT32, ADDR_MOD_7, 0 /*done*/, 8 /*dest_reg_addr*/);
    store_advancing<p_sfpu::LREG3, p_sfpu::sfpmem::INT32, 12, ADV, FOLD>();
}

template <std::uint32_t IDX, std::uint32_t G>
inline void load8_rows_x2_unfused() {
    TTI_SFPLOAD(p_sfpu::LREG0, p_sfpu::sfpmem::FP32, ADDR_MOD_7, 0 /*done*/, 0 /*dest_reg_addr*/);
    TTI_SFPLOAD(p_sfpu::LREG1, p_sfpu::sfpmem::FP32, ADDR_MOD_7, 0 /*done*/, 4 /*dest_reg_addr*/);
    TTI_SFPLOAD(p_sfpu::LREG2, p_sfpu::sfpmem::FP32, ADDR_MOD_7, 0 /*done*/, G + 0 /*dest_reg_addr*/);
    TTI_SFPLOAD(p_sfpu::LREG3, p_sfpu::sfpmem::FP32, ADDR_MOD_7, 0 /*done*/, G + 4 /*dest_reg_addr*/);
    TTI_SFPLOAD(p_sfpu::LREG4, p_sfpu::sfpmem::INT32, ADDR_MOD_7, 0 /*done*/, IDX + 0 /*dest_reg_addr*/);
    TTI_SFPLOAD(p_sfpu::LREG5, p_sfpu::sfpmem::INT32, ADDR_MOD_7, 0 /*done*/, IDX + 4 /*dest_reg_addr*/);
    TTI_SFPLOAD(p_sfpu::LREG6, p_sfpu::sfpmem::INT32, ADDR_MOD_7, 0 /*done*/, IDX + G + 0 /*dest_reg_addr*/);
    TTI_SFPLOAD(p_sfpu::LREG7, p_sfpu::sfpmem::INT32, ADDR_MOD_7, 0 /*done*/, IDX + G + 4 /*dest_reg_addr*/);
}

template <std::uint32_t IDX, std::uint32_t G>
inline void store_first_7_rows_x2_unfused() {
    TTI_SFPSTORE(p_sfpu::LREG0, p_sfpu::sfpmem::FP32, ADDR_MOD_7, 0 /*done*/, 0 /*dest_reg_addr*/);
    TTI_SFPSTORE(p_sfpu::LREG1, p_sfpu::sfpmem::FP32, ADDR_MOD_7, 0 /*done*/, 4 /*dest_reg_addr*/);
    TTI_SFPSTORE(p_sfpu::LREG2, p_sfpu::sfpmem::FP32, ADDR_MOD_7, 0 /*done*/, G + 0 /*dest_reg_addr*/);
    TTI_SFPSTORE(p_sfpu::LREG3, p_sfpu::sfpmem::FP32, ADDR_MOD_7, 0 /*done*/, G + 4 /*dest_reg_addr*/);
    TTI_SFPSTORE(p_sfpu::LREG4, p_sfpu::sfpmem::INT32, ADDR_MOD_7, 0 /*done*/, IDX + 0 /*dest_reg_addr*/);
    TTI_SFPSTORE(p_sfpu::LREG5, p_sfpu::sfpmem::INT32, ADDR_MOD_7, 0 /*done*/, IDX + 4 /*dest_reg_addr*/);
    TTI_SFPSTORE(p_sfpu::LREG6, p_sfpu::sfpmem::INT32, ADDR_MOD_7, 0 /*done*/, IDX + G + 0 /*dest_reg_addr*/);
}

template <std::uint32_t IDX, std::uint32_t G, std::uint32_t ADV, std::uint32_t FOLD = SORT_ADDR_MOD6_INC>
inline void store8_rows_x2_unfused() {
    store_first_7_rows_x2_unfused<IDX, G>();
    store_advancing<p_sfpu::LREG7, p_sfpu::sfpmem::INT32, IDX + G + 4, ADV, FOLD>();
}

// =============================================================================
//  Window sort
// =============================================================================

constexpr std::uint32_t log2_u32(std::uint32_t x) { return x <= 1 ? 0 : 1 + log2_u32(x >> 1); }

constexpr bool skips_leading(Transposes transposes) {
    return transposes == Transposes::NO_LEADING || transposes == Transposes::NONE;
}

constexpr bool skips_trailing(Transposes transposes) {
    return transposes == Transposes::NO_TRAILING || transposes == Transposes::NONE;
}

template <WindowSize WINDOW, Stride FROM, Stride TO, Transposes TRANSPOSES, Fused FUSED>
struct WindowSortShape {
    static constexpr std::uint32_t window = static_cast<std::uint32_t>(WINDOW);
    static constexpr std::uint32_t from = static_cast<std::uint32_t>(FROM);
    static constexpr std::uint32_t to = static_cast<std::uint32_t>(TO);

    static_assert(2 * from <= window, "FROM must be at most half of WINDOW");
    static_assert(to <= from, "TO must not exceed FROM");

    static constexpr bool has_leading = from <= 2;
    static constexpr bool has_trailing = to <= 2;
    static_assert(
        has_leading || !skips_leading(TRANSPOSES), "NO_LEADING / NONE need a call that starts at stride 2 or 1");
    static_assert(
        has_trailing || !skips_trailing(TRANSPOSES), "NO_TRAILING / NONE need a call that ends at stride 2 or 1");

    static constexpr std::uint32_t steps = log2_u32(from) - log2_u32(to) + 1;
    static constexpr std::uint32_t transposes = (to <= 2 ? 1u : 0u) -
                                                (has_leading && skips_leading(TRANSPOSES) ? 1u : 0u) +
                                                (has_trailing && !skips_trailing(TRANSPOSES) ? 1u : 0u);
    static constexpr std::uint32_t length = steps * (FUSED == Fused::Yes ? 4u : 2u) + transposes;
};

template <WindowSize WINDOW, Order ORDER, Transposes TRANSPOSES, Fused FUSED, std::uint32_t FROM, std::uint32_t S>
inline void window_sort_step() {
    if constexpr (S == 2 || (S == 1 && FROM == 1)) {
        if constexpr (!(S == FROM && skips_leading(TRANSPOSES))) {
            TTI_SFPTRANSP;
        }
    }
    element_swap<static_cast<Stride>(S), WINDOW, ORDER, FUSED>();
}

template <WindowSize WINDOW, Order ORDER, Transposes TRANSPOSES, Fused FUSED, std::uint32_t FROM, std::uint32_t... STEP>
inline void window_sort_steps(std::integer_sequence<std::uint32_t, STEP...>) {
    (window_sort_step<WINDOW, ORDER, TRANSPOSES, FUSED, FROM, (FROM >> STEP)>(), ...);
}

template <
    WindowSize WINDOW,
    Stride FROM,
    Stride TO,
    Order ORDER,
    Transposes TRANSPOSES = Transposes::BOTH,
    Fused FUSED = Fused::Yes>
inline void window_sort() {
    using shape = WindowSortShape<WINDOW, FROM, TO, TRANSPOSES, FUSED>;
    window_sort_steps<WINDOW, ORDER, TRANSPOSES, FUSED, shape::from>(
        std::make_integer_sequence<std::uint32_t, shape::steps>{});
    if constexpr (shape::has_trailing && !skips_trailing(TRANSPOSES)) {
        TTI_SFPTRANSP;
    }
}

template <WindowSize WINDOW, Stride FROM, Stride TO, Transposes TRANSPOSES = Transposes::BOTH, Fused FUSED = Fused::Yes>
inline void window_sort(const bool ascending) {
    if (ascending) {
        window_sort<WINDOW, FROM, TO, Order::ASCENDING, TRANSPOSES, FUSED>();
    } else {
        window_sort<WINDOW, FROM, TO, Order::DESCENDING, TRANSPOSES, FUSED>();
    }
}

template <WindowSize WINDOW, Stride FROM, Stride TO, Transposes TRANSPOSES = Transposes::BOTH, Fused FUSED = Fused::Yes>
constexpr std::uint32_t window_sort_len() {
    return WindowSortShape<WINDOW, FROM, TO, TRANSPOSES, FUSED>::length;
}

// Sort the next 32 rows of 8 lanes into one run in `dir`, then advance Dest by 32 rows.
template <ReplayMode MODE>
inline void sort_32_rows(const bool ascending, const bool dir) {
    constexpr std::uint32_t w8_len = window_sort_len<WindowSize::EIGHT, Stride::FOUR, Stride::ONE>();
    constexpr std::uint32_t w16_half = window_sort_len<WindowSize::SIXTEEN, Stride::EIGHT, Stride::FOUR>() + 1;
    constexpr std::uint32_t w32_half = window_sort_len<WindowSize::THIRTY_TWO, Stride::EIGHT, Stride::FOUR>() + 1;
    constexpr std::uint32_t w16_slot = w8_len;
    constexpr std::uint32_t w32_slot = w16_slot + w16_half;
    static_assert(w32_slot + w32_half <= REPLAY_BANK_DEPTH, "the W8 sort and the W16 / W32 halves must fit 32 slots");

    load16_rows_x2<FACE_INC>();
    window_sort<WindowSize::TWO, Stride::ONE, Stride::ONE, Order::DESCENDING, Transposes::NO_TRAILING>();
    window_sort<WindowSize::FOUR, Stride::TWO, Stride::ONE, Transposes::NO_LEADING>(ascending);
    if constexpr (MODE == ReplayMode::RECORD) {
        load_replay_buf<0, w32_slot>([ascending] {
            window_sort<WindowSize::EIGHT, Stride::FOUR, Stride::ONE>(ascending);
            window_sort<WindowSize::SIXTEEN, Stride::EIGHT, Stride::FOUR, Order::DESCENDING>();
            TTI_SFPTRANSP;
        });
    }
    replay<0, w32_slot>();
    replay<w16_slot, w16_half>();  // second W16 half
    window_sort<WindowSize::THIRTY_TWO, Stride::SIXTEEN, Stride::SIXTEEN>(dir);
    load_replay_buf<w32_slot, w32_half>([dir] {
        window_sort<WindowSize::THIRTY_TWO, Stride::EIGHT, Stride::FOUR>(dir);
        TTI_SFPTRANSP;
    });
    replay<w32_slot, w32_half>();
    replay<w32_slot, w32_half>();  // second W32 half
    store16_rows_x2<FACE_INC, TWO_FACE_INC>();
}

template <WindowSize WINDOW, Stride FROM, Stride TO>
constexpr bool has_repeated_half =
    static_cast<std::uint32_t>(WINDOW) >= 16 && static_cast<std::uint32_t>(FROM) >= 8 && TO == Stride::ONE;

// Run `iterations` x (load · window_sort<WINDOW, FROM, TO>(dir) · store) from the replay buffer.
template <
    WindowSize WINDOW,
    Stride FROM,
    Stride TO,
    std::uint32_t LOAD_LEN,
    std::uint32_t STORE_LEN,
    Fused FUSED,
    ReplayMode MODE,
    typename Load,
    typename Store>
inline void window_sort_replay_loop(const std::uint32_t iterations, const bool dir, Load load, Store store) {
    constexpr std::uint32_t whole = LOAD_LEN + window_sort_len<WINDOW, FROM, TO, Transposes::BOTH, FUSED>() + STORE_LEN;
    if constexpr (whole <= REPLAY_BANK_DEPTH) {
        if constexpr (MODE == ReplayMode::RECORD) {
            load_replay_buf<0, whole>([&] {
                load();
                window_sort<WINDOW, FROM, TO, Transposes::BOTH, FUSED>(dir);
                store();
            });
        }
        for (std::uint32_t i = 0; i < iterations; i++) {
            replay<0, whole>();
        }
    } else {
        static_assert(has_repeated_half<WINDOW, FROM, TO>, "the body does not fit 32 slots and has no repeated half");
        constexpr std::uint32_t half =
            window_sort_len<WINDOW, Stride::EIGHT, Stride::FOUR, Transposes::BOTH, FUSED>() + 1;
        constexpr std::uint32_t first =
            LOAD_LEN + window_sort_len<WINDOW, FROM, Stride::FOUR, Transposes::BOTH, FUSED>() + 1;
        constexpr std::uint32_t half_slot = first - half;
        static_assert(
            first + STORE_LEN <= REPLAY_BANK_DEPTH, "load, the sort up to its first half and store must fit 32 slots");
        if constexpr (MODE == ReplayMode::RECORD) {
            load_replay_buf<0, first>([&] {
                load();
                window_sort<WINDOW, FROM, Stride::FOUR, Transposes::BOTH, FUSED>(dir);
                TTI_SFPTRANSP;
            });
            load_replay_buf<first, STORE_LEN>([&] { store(); });
        }
        for (std::uint32_t i = 0; i < iterations; i++) {
            replay<0, first>();
            replay<half_slot, half + STORE_LEN>();
        }
    }
}

template <
    WindowSize WINDOW,
    Stride FROM,
    Stride TO,
    GroupOffset GROUP_OFFSET,
    DstAdvance ADVANCE,
    Fused FUSED,
    IndicesOffset INDICES = IndicesOffset::NONE,
    ReplayMode MODE = ReplayMode::RECORD>
inline void window_sort_rows(const std::uint32_t iterations, const bool dir) {
    static_assert(
        (FUSED == Fused::Yes) == (INDICES == IndicesOffset::NONE), "only the unfused layout has an index region");
    constexpr std::uint32_t group = static_cast<std::uint32_t>(GROUP_OFFSET);
    constexpr std::uint32_t adv = static_cast<std::uint32_t>(ADVANCE);
    [[maybe_unused]] constexpr std::uint32_t idx = static_cast<std::uint32_t>(INDICES);
    constexpr std::uint32_t rows_x2_len = 8;
    constexpr std::uint32_t store_len = 7 + store_advancing_len<adv, SORT_ADDR_MOD6_INC>();
    if constexpr (FUSED == Fused::Yes) {
        window_sort_replay_loop<WINDOW, FROM, TO, rows_x2_len, store_len, FUSED, MODE>(
            iterations, dir, [] { load16_rows_x2<group>(); }, [] { store16_rows_x2<group, adv>(); });
    } else {
        window_sort_replay_loop<WINDOW, FROM, TO, rows_x2_len, store_len, FUSED, MODE>(
            iterations,
            dir,
            [] { load8_rows_x2_unfused<idx, group>(); },
            [] { store8_rows_x2_unfused<idx, group, adv>(); });
    }
}

// Stride-32 compare of the lower and upper row groups (bitonic_sort_len_k).
template <Fused FUSED>
inline void sort_len_k(const bool ascending) {
    if constexpr (FUSED == Fused::Yes) {
        window_sort<WindowSize::THIRTY_TWO, Stride::SIXTEEN, Stride::SIXTEEN, Transposes::BOTH, FUSED>(ascending);
    } else {
        window_sort<WindowSize::THIRTY_TWO, Stride::EIGHT, Stride::EIGHT, Transposes::BOTH, FUSED>(ascending);
    }
}

// `groups` x G / 8 unfused stride-G bodies, each advancing 8 rows; the last body of a group advances G + 8.
template <IndicesOffset INDICES, GroupOffset GROUP_OFFSET>
inline void unfused_step_groups(const std::uint32_t groups, const bool dir) {
    static_assert(
        GROUP_OFFSET == GroupOffset::ONE_FACE || GROUP_OFFSET == GroupOffset::TWO_FACES,
        "unfused step groups are 16 or 32 rows");
    constexpr std::uint32_t idx = static_cast<std::uint32_t>(INDICES);
    constexpr std::uint32_t group = static_cast<std::uint32_t>(GROUP_OFFSET);
    constexpr std::uint32_t bodies_per_group = group / HALF_FACE_INC;
    constexpr std::uint32_t tail_len = store_advancing_len<HALF_FACE_INC, SORT_ADDR_MOD6_INC>();
    constexpr std::uint32_t body_len =
        8 + window_sort_len<WindowSize::THIRTY_TWO, Stride::EIGHT, Stride::EIGHT, Transposes::BOTH, Fused::No>() + 7 +
        tail_len;
    static_assert(body_len <= REPLAY_BANK_DEPTH, "the body must fit 32 slots");

    load_replay_buf<0, body_len>([dir] {
        load8_rows_x2_unfused<idx, group>();
        sort_len_k<Fused::No>(dir);
        store8_rows_x2_unfused<idx, group, HALF_FACE_INC>();
    });
    for (std::uint32_t g = 0; g < groups; g++) {
        for (std::uint32_t b = 0; b < bodies_per_group - 1; b++) {
            replay<0, body_len>();
        }
        replay<0, body_len - tail_len>();
        store_advancing<
            p_sfpu::LREG7,
            p_sfpu::sfpmem::INT32,
            idx + group + 4,
            group + HALF_FACE_INC,
            SORT_ADDR_MOD6_INC>();
    }
}

template <std::uint32_t G, std::uint32_t ADV>
inline void fused_step_group(const bool ascending) {
    load16_rows_x2<G>();
    sort_len_k<Fused::Yes>(ascending);
    store16_rows_x2<G, ADV>();
}

// =============================================================================
//  Dest face transpose (FPU MOVD2B / MOVB2D)
// =============================================================================

constexpr std::uint32_t FACE_MOVES = ckernel::FACE_R_DIM / ckernel::math::ELTWISE_MATH_ROWS;
constexpr std::uint32_t FACE_TRANSPOSE_LEN = 4 * FACE_MOVES + 1;
static_assert(FACE_TRANSPOSE_LEN <= REPLAY_BANK_DEPTH, "the face transpose body must fit 32 slots");

// Transpose the 32-bit face at the Dest RWC through SrcB, then step the RWC one face on.
inline void face_transpose_32b() {
#pragma GCC unroll 4
    for (const auto row : ckernel::math::fpu_row_offsets<ckernel::FACE_R_DIM>()) {
        TTI_MOVD2B(p_mov::DEST_NORM, row, ADDR_MOD_7, ckernel::math::FPU_MOV_ROWS, p_movd2b::TRANSPOSE_ON, row);
    }
#pragma GCC unroll 4
    for (const auto row : ckernel::math::fpu_row_offsets<ckernel::FACE_R_DIM>()) {
        TTI_MOVD2B(
            p_mov::DEST_32B_LOW,
            ckernel::FACE_R_DIM + row /*src*/,
            ADDR_MOD_7,
            ckernel::math::FPU_MOV_ROWS,
            p_movd2b::TRANSPOSE_ON,
            row);
    }
#pragma GCC unroll 4
    for (const auto row : ckernel::math::fpu_row_offsets<ckernel::FACE_R_DIM>()) {
        TTI_MOVB2D(p_mov::DEST_NORM, row, ADDR_MOD_7, ckernel::math::FPU_MOV_ROWS, p_movb2d::BCAST_OFF, row);
    }
#pragma GCC unroll 4
    for (const auto row : ckernel::math::fpu_row_offsets<ckernel::FACE_R_DIM>()) {
        TTI_MOVB2D(
            p_mov::DEST_32B_LOW,
            ckernel::FACE_R_DIM + row /*src*/,
            ADDR_MOD_7,
            ckernel::math::FPU_MOV_ROWS,
            p_movb2d::BCAST_OFF,
            row);
    }
    TTI_INCRWC(0 /*rwc_cr*/, 0 /*rwc_a*/, 0 /*rwc_b*/, FACE_INC);
}

// Transpose N value faces (and, unfused, N index faces at IDX) in place, leaving the Dest RWC at 0.
template <std::uint32_t N, Fused FUSED, std::uint32_t IDX>
inline void transpose_faces() {
    // MOVD2B does not wait for SrcB; WAIT_SFPU drains the SFPU stores before the face moves read Dest.
    TTI_STALLWAIT(p_stall::STALL_MATH, p_stall::MATH, p_stall::WAIT_SFPU, p_stall::SRCB_VLD);
    set_dest_rwc<0>();
    load_replay_buf<0, FACE_TRANSPOSE_LEN>([] { face_transpose_32b(); });
    for (std::uint32_t face = 0; face < N; face++) {
        replay<0, FACE_TRANSPOSE_LEN>();
    }
    if constexpr (FUSED == Fused::No) {
        set_dest_rwc<IDX>();
        for (std::uint32_t face = 0; face < N; face++) {
            replay<0, FACE_TRANSPOSE_LEN>();
        }
    }
    set_dest_rwc<0>();
    TTI_STALLWAIT(
        p_stall::STALL_SFPU,
        0 /*wait_res_idx_2*/,
        0 /*wait_res_idx_1*/,
        p_stall::MATH);  // face moves land before the next SFPLOAD
}

// =============================================================================
//  Fused column-pair sort and canonical big block
// =============================================================================

// iterations x (load16<ODD_COLUMNS> · window_sort<32, 8, 1>(dir) · store16<ODD_COLUMNS, +16>); 34 instructions, so
// the two SFPTRANSPs are issued between three replay ranges.
inline void sort_column_pairs(const std::uint32_t iterations, const bool dir) {
    constexpr std::uint32_t group = static_cast<std::uint32_t>(GroupOffset::ODD_COLUMNS);
    constexpr std::uint32_t head_len = 8 + window_sort_len<WindowSize::THIRTY_TWO, Stride::EIGHT, Stride::FOUR>();
    constexpr std::uint32_t mid_len =
        window_sort_len<WindowSize::THIRTY_TWO, Stride::TWO, Stride::ONE, Transposes::NONE>();
    constexpr std::uint32_t store_len = 7 + store_advancing_len<FACE_INC, SORT_ADDR_MOD6_INC>();
    constexpr std::uint32_t mid_slot = head_len;
    constexpr std::uint32_t store_slot = mid_slot + mid_len;
    static_assert(store_slot + store_len <= REPLAY_BANK_DEPTH, "the column-pair body must fit 32 slots");

    load_replay_buf<0, head_len>([dir] {
        load16_rows_x2<group>();
        window_sort<WindowSize::THIRTY_TWO, Stride::EIGHT, Stride::FOUR>(dir);
    });
    load_replay_buf<mid_slot, mid_len>(
        [dir] { window_sort<WindowSize::THIRTY_TWO, Stride::TWO, Stride::ONE, Transposes::NONE>(dir); });
    load_replay_buf<store_slot, store_len>([] { store16_rows_x2<group, FACE_INC>(); });
    for (std::uint32_t i = 0; i < iterations; i++) {
        replay<0, head_len>();
        TTI_SFPTRANSP;
        replay<mid_slot, mid_len>();
        TTI_SFPTRANSP;
        replay<store_slot, store_len>();
    }
}

// Stride-64 / stride-32 / stride-16 cascade down one Dest column, starting at that column's RWC base.
template <std::uint32_t RSF>
inline NOINLINE void canonical_big_block(const std::uint32_t col_rwc, const bool dir) {
    if constexpr (RSF >= 4) {
        window_sort_rows<
            WindowSize::THIRTY_TWO,
            Stride::SIXTEEN,
            Stride::SIXTEEN,
            GroupOffset::FOUR_FACES,
            DstAdvance::ONE_FACE,
            Fused::Yes>(RSF, dir);
        reset_dest_rwc(col_rwc);
    }
    if constexpr (RSF >= 2) {
        for (std::uint32_t i = 0; i < RSF / 2; i++) {
            fused_step_group<TWO_FACE_INC, FACE_INC>(dir);
            fused_step_group<TWO_FACE_INC, THREE_FACE_INC>(dir);
        }
        reset_dest_rwc(col_rwc);
        window_sort_rows<
            WindowSize::THIRTY_TWO,
            Stride::SIXTEEN,
            Stride::ONE,
            GroupOffset::ONE_FACE,
            DstAdvance::TWO_FACES,
            Fused::Yes>(RSF, dir);
        reset_dest_rwc(col_rwc);
    } else {
        load16_rows_x2<FACE_INC>();
        window_sort<WindowSize::THIRTY_TWO, Stride::SIXTEEN, Stride::ONE>(dir);
        store16_rows_x2<FACE_INC, TWO_FACE_INC>();
        reset_dest_rwc(col_rwc);
    }
}

// The big block on the even, then the odd Dest columns; leaves the RWC at 0.
template <std::uint32_t RSF>
inline void canonical_big_block_columns(const bool dir) {
    set_dest_rwc<0>();
    canonical_big_block<RSF>(0, dir);
    set_dest_rwc<ODD_COLUMN_RWC>();
    canonical_big_block<RSF>(ODD_COLUMN_RWC, dir);
    set_dest_rwc<0>();
}

template <std::uint32_t RSF, WindowSize WINDOW, Stride FROM>
inline void sort_transposed_column_pairs(const bool dir) {
    constexpr std::uint32_t faces = 2 * RSF;
    transpose_faces<faces, Fused::Yes, 0>();
    window_sort_rows<WINDOW, FROM, Stride::ONE, GroupOffset::ODD_COLUMNS, DstAdvance::ONE_FACE, Fused::Yes>(faces, dir);
    set_dest_rwc<0>();
    transpose_faces<faces, Fused::Yes, 0>();
}

// Runs of 32, 64 and 128 down each Dest column, then (unless EARLY_EXIT) runs of 256 across even/odd columns.
template <std::uint32_t K, EarlyExit EARLY_EXIT>
inline bool local_sort_head(const bool ascending) {
    constexpr std::uint32_t rsf = Geometry<K>::rsf;
    constexpr bool early_exit = EARLY_EXIT == EarlyExit::Yes;
    constexpr bool flip_per_round = !early_exit || (rsf >> 1) > 1;
    bool dir = ascending;

    for (std::uint32_t col = 0; col < 2; col++) {
        const std::uint32_t col_rwc = col * ODD_COLUMN_RWC;
        sort_32_rows<ReplayMode::RECORD>(ascending, dir);
        if constexpr (rsf > 1) {
            dir = !dir;
        }
        for (std::uint32_t i = 1; i < rsf; i++) {
            sort_32_rows<ReplayMode::REPLAY>(ascending, dir);
            dir = !dir;
        }
        reset_dest_rwc(col_rwc);

        if constexpr (rsf >= 2) {
            for (std::uint32_t i = 0; i < (rsf >> 1); i++) {
                fused_step_group<TWO_FACE_INC, FACE_INC>(dir);
                fused_step_group<TWO_FACE_INC, THREE_FACE_INC>(dir);
                if constexpr (flip_per_round) {
                    dir = !dir;
                }
            }
            reset_dest_rwc(col_rwc);

            for (std::uint32_t i = 0; i < (rsf >> 1); i++) {
                window_sort_rows<
                    WindowSize::THIRTY_TWO,
                    Stride::SIXTEEN,
                    Stride::ONE,
                    GroupOffset::ONE_FACE,
                    DstAdvance::TWO_FACES,
                    Fused::Yes>(2 /*iterations*/, dir);
                if constexpr (flip_per_round) {
                    dir = !dir;
                }
            }
            reset_dest_rwc(col_rwc);
        }

        if constexpr (rsf >= 4 && !early_exit) {
            canonical_big_block<rsf>(col_rwc, dir);
        }
        reset_dest_rwc(ODD_COLUMN_RWC - col_rwc);  // next column's base; 0 after the odd column
        if constexpr (!early_exit) {
            dir = !dir;
        }
    }

    if constexpr (!early_exit) {
        set_lane_flip<LaneFlip::EVERY_LANE>();
        window_sort_rows<
            WindowSize::THIRTY_TWO,
            Stride::SIXTEEN,
            Stride::SIXTEEN,
            GroupOffset::ODD_COLUMNS,
            DstAdvance::ONE_FACE,
            Fused::Yes>(2 * rsf, dir);
        set_dest_rwc<0>();
        canonical_big_block_columns<rsf>(dir);
        clear_lane_flip();
    }
    return dir;
}

// =============================================================================
//  Sort phases
// =============================================================================

template <std::uint32_t K, EarlyExit EARLY_EXIT>
inline void local_sort(const bool ascending) {
    static_assert(EARLY_EXIT == EarlyExit::No || K >= 1024, "the early exit needs K >= 1024");
    constexpr std::uint32_t rsf = Geometry<K>::rsf;
    set_addr_mod6<SORT_ADDR_MOD6_INC>();
    set_sfpu_ctrl<sort_sfpu_ctrl<Fused::Yes>()>();
    set_dest_rwc<0>();

    const bool dir = local_sort_head<K, EARLY_EXIT>(ascending);
    if constexpr (EARLY_EXIT == EarlyExit::No) {
        sort_transposed_column_pairs<rsf, WindowSize::FOUR, Stride::TWO>(dir);
        set_lane_flip<LaneFlip::EVERY_2_LANES>();
        canonical_big_block_columns<rsf>(dir);
        clear_lane_flip();

        sort_transposed_column_pairs<rsf, WindowSize::EIGHT, Stride::FOUR>(dir);
        set_lane_flip<LaneFlip::EVERY_4_LANES>();
        canonical_big_block_columns<rsf>(dir);
        clear_lane_flip();

        sort_transposed_column_pairs<rsf, WindowSize::THIRTY_TWO, Stride::EIGHT>(dir);
        canonical_big_block_columns<rsf>(dir);

        TTI_CLEARDVALID(
            p_cleardvalid::CLR_SRCB_VLD,
            0 /*cleardvalid_S*/,
            0 /*dest_dvalid_reset*/,
            0 /*dest_dvalid_client_bank_reset*/,
            0 /*dest_pulse_last*/,
            0 /*reset*/);  // consume the dummy SrcB valid
    }
    set_sfpu_ctrl<0>();
}

template <std::uint32_t K, Fused FUSED>
inline void merge() {
    using geometry = Geometry<K>;
    constexpr std::uint32_t distance = (FUSED == Fused::Yes ? TILE_ROWS : 2 * TILE_ROWS) * geometry::tps;
    [[maybe_unused]] constexpr std::uint32_t idx = geometry::indices_offset;
    constexpr std::uint32_t n_iters = (FUSED == Fused::Yes ? 2 : 4) * geometry::rsf;
    constexpr std::uint32_t fold = FUSED == Fused::Yes ? FACE_INC : HALF_FACE_INC;
    constexpr std::uint32_t body_len =
        FUSED == Fused::Yes
            ? 8 + window_sort_len<WindowSize::THIRTY_TWO, Stride::SIXTEEN, Stride::SIXTEEN>() + 4
            : 8 + window_sort_len<WindowSize::THIRTY_TWO, Stride::EIGHT, Stride::EIGHT, Transposes::BOTH, Fused::No>() +
                  8;
    static_assert(body_len <= REPLAY_BANK_DEPTH, "the merge body must fit 32 slots");

    set_addr_mod6<fold>();
    set_sfpu_ctrl<sort_sfpu_ctrl<FUSED>()>();
    set_dest_rwc<0>();
    if constexpr (FUSED == Fused::Yes) {
        load_replay_buf<0, body_len>([] {
            load16_rows_x2<distance>();
            window_sort<WindowSize::THIRTY_TWO, Stride::SIXTEEN, Stride::SIXTEEN, Order::DESCENDING>();
            store4_rows_top_only<FACE_INC, fold>();
        });
    } else {
        load_replay_buf<0, body_len>([] {
            load8_rows_x2_unfused<idx, distance>();
            window_sort<
                WindowSize::THIRTY_TWO,
                Stride::EIGHT,
                Stride::EIGHT,
                Order::DESCENDING,
                Transposes::BOTH,
                Fused::No>();
            store8_rows_x2_unfused<idx, distance, HALF_FACE_INC, fold>();
        });
    }
    for (std::uint32_t col = 0; col < 2; col++) {
        reset_dest_rwc(col * ODD_COLUMN_RWC);
        for (std::uint32_t i = 0; i < n_iters; i++) {
            replay<0, body_len>();
        }
    }
    set_dest_rwc<0>();
    set_sfpu_ctrl<0>();
}

template <std::uint32_t K, Fused FUSED>
inline void rebuild(const bool dir) {
    using geometry = Geometry<K>;
    constexpr std::uint32_t rsf = geometry::rsf;
    constexpr std::uint32_t n_iters_column_pairs = 2 * rsf;
    set_addr_mod6<SORT_ADDR_MOD6_INC>();
    set_sfpu_ctrl<sort_sfpu_ctrl<FUSED>()>();
    set_dest_rwc<0>();

    if constexpr (FUSED == Fused::Yes) {
        transpose_faces<n_iters_column_pairs, Fused::Yes, 0>();
        sort_column_pairs(n_iters_column_pairs, dir);
        set_dest_rwc<0>();
        transpose_faces<n_iters_column_pairs, Fused::Yes, 0>();
        canonical_big_block_columns<rsf>(dir);
    } else {
        constexpr IndicesOffset indices = geometry::tps == 2 ? IndicesOffset::TWO_TILES : IndicesOffset::ONE_TILE;
        constexpr std::uint32_t idx = static_cast<std::uint32_t>(indices);
        transpose_faces<n_iters_column_pairs, Fused::No, idx>();

        window_sort_rows<
            WindowSize::THIRTY_TWO,
            Stride::EIGHT,
            Stride::ONE,
            GroupOffset::HALF_FACE,
            DstAdvance::ONE_FACE,
            Fused::No,
            indices>(n_iters_column_pairs, dir);
        set_dest_rwc<ODD_COLUMN_RWC>();
        window_sort_rows<
            WindowSize::THIRTY_TWO,
            Stride::EIGHT,
            Stride::ONE,
            GroupOffset::HALF_FACE,
            DstAdvance::ONE_FACE,
            Fused::No,
            indices,
            ReplayMode::REPLAY>(n_iters_column_pairs, dir);
        set_dest_rwc<0>();

        transpose_faces<n_iters_column_pairs, Fused::No, idx>();

        for (std::uint32_t col = 0; col < 2; col++) {
            const std::uint32_t col_rwc = col * ODD_COLUMN_RWC;
            if constexpr (rsf >= 4) {
                window_sort_rows<
                    WindowSize::THIRTY_TWO,
                    Stride::EIGHT,
                    Stride::EIGHT,
                    GroupOffset::FOUR_FACES,
                    DstAdvance::HALF_FACE,
                    Fused::No,
                    indices>(8 /*iterations*/, dir);
                reset_dest_rwc(col_rwc);
            }
            if constexpr (rsf >= 2) {
                unfused_step_groups<indices, GroupOffset::TWO_FACES>(rsf >> 1, dir);
                reset_dest_rwc(col_rwc);
            }
            unfused_step_groups<indices, GroupOffset::ONE_FACE>(rsf, dir);
            reset_dest_rwc(col_rwc);
            window_sort_rows<
                WindowSize::THIRTY_TWO,
                Stride::EIGHT,
                Stride::ONE,
                GroupOffset::HALF_FACE,
                DstAdvance::ONE_FACE,
                Fused::No,
                indices>(n_iters_column_pairs, dir);
            reset_dest_rwc(ODD_COLUMN_RWC - col_rwc);  // next column's base; 0 after the odd column
        }
    }

    TTI_CLEARDVALID(
        p_cleardvalid::CLR_SRCB_VLD,
        0 /*cleardvalid_S*/,
        0 /*dest_dvalid_reset*/,
        0 /*dest_dvalid_client_bank_reset*/,
        0 /*dest_pulse_last*/,
        0 /*reset*/);  // consume the dummy SrcB valid
    set_sfpu_ctrl<0>();
}

template <std::uint32_t K>
inline void rebuild_columns(const bool ascending) {
    static_assert(K == 1024, "the column rebuild sorts the 64-row columns of one K = 1024 tile");
    set_addr_mod6<SORT_ADDR_MOD6_INC>();
    set_sfpu_ctrl<sort_sfpu_ctrl<Fused::Yes>()>();
    canonical_big_block_columns<Geometry<K>::rsf>(ascending);
    set_sfpu_ctrl<0>();
}

// =============================================================================
//  Index stamp
// =============================================================================

template <bool ROW_MAJOR>
struct StampLayout;

template <>
struct StampLayout<false> {
    static constexpr std::uint32_t odd_column_step = COLMAJOR_ODD_COLUMN_STEP;
    static constexpr std::uint32_t face_step = COLMAJOR_FACE_STEP;
    static constexpr std::uint32_t row_step = COLMAJOR_ROW_STEP;
    static constexpr std::uint32_t face_pair_step = COLMAJOR_FACE_PAIR_STEP;
};

template <>
struct StampLayout<true> {
    static constexpr std::uint32_t odd_column_step = ROWMAJOR_ODD_COLUMN_STEP;
    static constexpr std::uint32_t face_step = ROWMAJOR_FACE_STEP;
    static constexpr std::uint32_t row_step = ROWMAJOR_ROW_STEP;
    static constexpr std::uint32_t face_pair_step = ROWMAJOR_FACE_PAIR_STEP;
};

constexpr std::uint32_t STAMP_BLOCK_LEN = 20;

// OR LREG0-3 into the four row groups at +0 / +2 (odd columns) / +16 / +18 (next face), key-encode, store, step.
template <std::uint32_t ROW_STEP>
inline void stamp_block() {
    TTI_SFPLOAD(p_sfpu::LREG4, p_sfpu::sfpmem::INT32, ADDR_MOD_7, 0 /*done*/, 0 /*dest_reg_addr*/);
    TTI_SFPLOAD(p_sfpu::LREG5, p_sfpu::sfpmem::INT32, ADDR_MOD_7, 0 /*done*/, 2 /*dest_reg_addr*/);
    TTI_SFPLOAD(p_sfpu::LREG6, p_sfpu::sfpmem::INT32, ADDR_MOD_7, 0 /*done*/, 16 /*dest_reg_addr*/);
    TTI_SFPLOAD(p_sfpu::LREG7, p_sfpu::sfpmem::INT32, ADDR_MOD_7, 0 /*done*/, 18 /*dest_reg_addr*/);

    TTI_SFPOR(p_sfpu::LREG0, p_sfpu::LREG4);
    TTI_SFPOR(p_sfpu::LREG1, p_sfpu::LREG5);
    TTI_SFPOR(p_sfpu::LREG2, p_sfpu::LREG6);
    TTI_SFPOR(p_sfpu::LREG3, p_sfpu::LREG7);

    // Sign-magnitude [bf16 | u16] -> two's-complement sort key
    TTI_SFPCAST(p_sfpu::LREG4, p_sfpu::LREG4, p_sfpu::sfp_sfpcast_mod::SM32_TO_2SC);
    TTI_SFPCAST(p_sfpu::LREG5, p_sfpu::LREG5, p_sfpu::sfp_sfpcast_mod::SM32_TO_2SC);
    TTI_SFPCAST(p_sfpu::LREG6, p_sfpu::LREG6, p_sfpu::sfp_sfpcast_mod::SM32_TO_2SC);
    TTI_SFPCAST(p_sfpu::LREG7, p_sfpu::LREG7, p_sfpu::sfp_sfpcast_mod::SM32_TO_2SC);

    TTI_SFPSTORE(p_sfpu::LREG4, p_sfpu::sfpmem::INT32, ADDR_MOD_7, 0 /*done*/, 0 /*dest_reg_addr*/);
    TTI_SFPSTORE(p_sfpu::LREG5, p_sfpu::sfpmem::INT32, ADDR_MOD_7, 0 /*done*/, 2 /*dest_reg_addr*/);
    TTI_SFPSTORE(p_sfpu::LREG6, p_sfpu::sfpmem::INT32, ADDR_MOD_7, 0 /*done*/, 16 /*dest_reg_addr*/);
    TTI_SFPSTORE(p_sfpu::LREG7, p_sfpu::sfpmem::INT32, ADDR_MOD_6, 0 /*done*/, 18 /*dest_reg_addr*/);  // +4 rows

    TTI_SFPIADD(ROW_STEP, p_sfpu::LREG0, p_sfpu::LREG0, SFPIADD_MOD1_IMM_NO_CC);
    TTI_SFPIADD(ROW_STEP, p_sfpu::LREG1, p_sfpu::LREG1, SFPIADD_MOD1_IMM_NO_CC);
    TTI_SFPIADD(ROW_STEP, p_sfpu::LREG2, p_sfpu::LREG2, SFPIADD_MOD1_IMM_NO_CC);
    TTI_SFPIADD(ROW_STEP, p_sfpu::LREG3, p_sfpu::LREG3, SFPIADD_MOD1_IMM_NO_CC);
}

template <std::uint32_t STEP>
inline void add_to_stamp_lregs() {
    TTI_SFPIADD(STEP, p_sfpu::LREG0, p_sfpu::LREG0, SFPIADD_MOD1_IMM_NO_CC);
    TTI_SFPIADD(STEP, p_sfpu::LREG1, p_sfpu::LREG1, SFPIADD_MOD1_IMM_NO_CC);
    TTI_SFPIADD(STEP, p_sfpu::LREG2, p_sfpu::LREG2, SFPIADD_MOD1_IMM_NO_CC);
    TTI_SFPIADD(STEP, p_sfpu::LREG3, p_sfpu::LREG3, SFPIADD_MOD1_IMM_NO_CC);
}

// Stamp each element's index into the low 16 bits of its word, then key-encode it. `load_id` puts the id in LREG1.
template <std::uint32_t K, bool ROW_MAJOR, typename LoadId>
inline void stamp(LoadId load_id) {
    using layout = StampLayout<ROW_MAJOR>;
    set_addr_mod6<QUARTER_FACE_INC>();
    set_dest_rwc<0>();

    // Lane coordinate from LREG15 = 16 * row + 2 * slice: LREG0 = row, LREG1 = even column 2 * slice.
    TTI_SFPMOV(LANE_ID_LREG, p_sfpu::LREG0, SFPMOV_MOD1_COPY);
    TTI_SFPMOV(LANE_ID_LREG, p_sfpu::LREG1, SFPMOV_MOD1_COPY);
    TTI_SFPLOADI(p_sfpu::LREG2, sfpi::SFPLOADI_MOD0_USHORT, LANE_COLUMN_MASK);
    TTI_SFPAND(p_sfpu::LREG2, p_sfpu::LREG1);
    TTI_SFPSHFT(LANE_ROW_SHIFT_RIGHT, 0 /*lreg_c*/, p_sfpu::LREG0, SFPSHFT_MOD1_IMM_LOGICAL);
    if constexpr (ROW_MAJOR) {
        TTI_SFPSHFT(ROWMAJOR_ROW_SHIFT, 0 /*lreg_c*/, p_sfpu::LREG0, SFPSHFT_MOD1_IMM_LOGICAL);  // 16 * row
    } else {
        TTI_SFPSHFT(COLMAJOR_COLUMN_SHIFT, 0 /*lreg_c*/, p_sfpu::LREG1, SFPSHFT_MOD1_IMM_LOGICAL);  // column at bit 6
    }
    TTI_SFPOR(p_sfpu::LREG1, p_sfpu::LREG0);

    // Id into bits [15:11]
    load_id();
    TTI_SFPSHFT(CHUNK_ID_SHIFT, 0 /*lreg_c*/, p_sfpu::LREG1, SFPSHFT_MOD1_IMM_LOGICAL);
    TTI_SFPOR(p_sfpu::LREG1, p_sfpu::LREG0);

    // LREG1-3: the odd-column, next-face and next-face odd-column groups
    TTI_SFPIADD(layout::odd_column_step, p_sfpu::LREG0, p_sfpu::LREG1, SFPIADD_MOD1_IMM_NO_CC);
    TTI_SFPIADD(layout::face_step, p_sfpu::LREG0, p_sfpu::LREG2, SFPIADD_MOD1_IMM_NO_CC);
    TTI_SFPIADD(layout::face_step + layout::odd_column_step, p_sfpu::LREG0, p_sfpu::LREG3, SFPIADD_MOD1_IMM_NO_CC);

    load_replay_buf<0, STAMP_BLOCK_LEN>([] { stamp_block<layout::row_step>(); });
    for (std::uint32_t pair = 0; pair < Geometry<K>::rsf; pair++) {
        if (pair > 0) {
            // Skip the face the +16 group already covered
            TTI_INCRWC(0 /*rwc_cr*/, 0 /*rwc_a*/, 0 /*rwc_b*/, FACE_INC);
            if constexpr (layout::face_pair_step != 0) {
                add_to_stamp_lregs<layout::face_pair_step>();
            }
        }
        for (std::uint32_t block = 0; block < 4; block++) {
            replay<0, STAMP_BLOCK_LEN>();
        }
    }
}

// =============================================================================
//  Index extraction
// =============================================================================

// Load a fused word and decode it: LREG1 = value word (bf16 << 16), LREG0 = raw u16 index.
// Instruction counts of the split helpers, for the replay bodies below. Each is asserted against the
// emitted stream by the replay-length static_asserts; keep them in step when a helper changes.
constexpr std::uint32_t SPLIT_FUSED_WORD_LEN = 5;
constexpr std::uint32_t STORE_SPLIT_WORD_LEN = 2;

// decode_row_major emits one 5-instruction group per coordinate field, and K = 2048 carries the extra
// tile-in-sequence field: col_low4 (3) + row_low4 (4) + row_hi (5) + [tile (5)] + the final MOV (1).
template <std::uint32_t K>
constexpr std::uint32_t decode_row_major_len() {
    return K == 2048 ? 23 : 18;
}

inline void split_fused_word() {
    TTI_SFPLOAD(p_sfpu::LREG0, p_sfpu::sfpmem::INT32, ADDR_MOD_7, 0 /*done*/, 0 /*dest_reg_addr*/);
    TTI_SFPCAST(p_sfpu::LREG0, p_sfpu::LREG0, p_sfpu::sfp_sfpcast_mod::TWO_SC_TO_SM);  // key -> [bf16 | u16]
    TTI_SFPMOV(p_sfpu::LREG0, p_sfpu::LREG1, SFPMOV_MOD1_COPY);
    TTI_SFPLOADI(p_sfpu::LREG1, sfpi::SFPLOADI_MOD0_LOWER, HALF_WORD_ZERO);  // keep the value half
    TTI_SFPLOADI(p_sfpu::LREG0, sfpi::SFPLOADI_MOD0_UPPER, HALF_WORD_ZERO);  // keep the index half
}

template <std::uint32_t IDX>
inline void store_split_word() {
    TTI_SFPSTORE(p_sfpu::LREG1, p_sfpu::sfpmem::INT32, ADDR_MOD_7, 0 /*done*/, 0 /*dest_reg_addr*/);
    TTI_SFPSTORE(p_sfpu::LREG0, p_sfpu::sfpmem::INT32, ADDR_MOD_6, 0 /*done*/, IDX);  // +2 rows
}

// LREG0 raw [col 10:6 | tile 5 | row 4:0] -> row-major position in the chunk.
template <std::uint32_t K>
inline void decode_row_major() {
    // col_low4
    TTI_SFPMOV(p_sfpu::LREG0, p_sfpu::LREG2, SFPMOV_MOD1_COPY);
    TTI_SFPSHFT(DECODE_SHIFT_R6, p_sfpu::LREG2, p_sfpu::LREG2, SFPSHFT_MOD1_IMM_LOGICAL);
    TTI_SFPAND(PROG_LREG13, p_sfpu::LREG2);

    // row_low4 << 4
    TTI_SFPMOV(p_sfpu::LREG0, p_sfpu::LREG3, SFPMOV_MOD1_COPY);
    TTI_SFPAND(PROG_LREG13, p_sfpu::LREG3);
    TTI_SFPSHFT(4 /*imm12_math*/, p_sfpu::LREG3, p_sfpu::LREG3, SFPSHFT_MOD1_IMM_LOGICAL);
    TTI_SFPOR(p_sfpu::LREG3, p_sfpu::LREG2);

    // col_hi << 8
    TTI_SFPMOV(p_sfpu::LREG0, p_sfpu::LREG3, SFPMOV_MOD1_COPY);
    TTI_SFPSHFT(DECODE_SHIFT_R10, p_sfpu::LREG3, p_sfpu::LREG3, SFPSHFT_MOD1_IMM_LOGICAL);
    TTI_SFPAND(PROG_LREG14, p_sfpu::LREG3);
    TTI_SFPSHFT(8 /*imm12_math*/, p_sfpu::LREG3, p_sfpu::LREG3, SFPSHFT_MOD1_IMM_LOGICAL);
    TTI_SFPOR(p_sfpu::LREG3, p_sfpu::LREG2);

    // row_hi << 9
    TTI_SFPMOV(p_sfpu::LREG0, p_sfpu::LREG3, SFPMOV_MOD1_COPY);
    TTI_SFPSHFT(DECODE_SHIFT_R4, p_sfpu::LREG3, p_sfpu::LREG3, SFPSHFT_MOD1_IMM_LOGICAL);
    TTI_SFPAND(PROG_LREG14, p_sfpu::LREG3);
    TTI_SFPSHFT(9 /*imm12_math*/, p_sfpu::LREG3, p_sfpu::LREG3, SFPSHFT_MOD1_IMM_LOGICAL);
    TTI_SFPOR(p_sfpu::LREG3, p_sfpu::LREG2);

    if constexpr (K == 2048) {
        // tile_in_sequence << 10
        TTI_SFPMOV(p_sfpu::LREG0, p_sfpu::LREG3, SFPMOV_MOD1_COPY);
        TTI_SFPSHFT(DECODE_SHIFT_R5, p_sfpu::LREG3, p_sfpu::LREG3, SFPSHFT_MOD1_IMM_LOGICAL);
        TTI_SFPAND(PROG_LREG14, p_sfpu::LREG3);
        TTI_SFPSHFT(10 /*imm12_math*/, p_sfpu::LREG3, p_sfpu::LREG3, SFPSHFT_MOD1_IMM_LOGICAL);
        TTI_SFPOR(p_sfpu::LREG3, p_sfpu::LREG2);
    }

    TTI_SFPMOV(p_sfpu::LREG2, p_sfpu::LREG0, SFPMOV_MOD1_COPY);
}

template <std::uint32_t K, std::uint32_t GROUP_ID>
inline void separate_indices() {
    using geometry = Geometry<K>;
    constexpr std::uint32_t body_len = 10;
    set_addr_mod6<EIGHTH_FACE_INC>();
    set_dest_rwc<0>();
    load_replay_buf<0, body_len>([] {
        split_fused_word();
        TTI_SFPLOADI(p_sfpu::LREG2, sfpi::SFPLOADI_MOD0_USHORT, GROUP_ID);
        TTI_SFPSHFT(0 /*imm12_math*/, PROG_LREG12, p_sfpu::LREG2, SFPSHFT_MOD1_REG_LOGICAL);  // group_id << LREG12
        TTI_SFPOR(p_sfpu::LREG2, p_sfpu::LREG0);
        store_split_word<geometry::indices_offset>();
    });
    for (std::uint32_t i = 0; i < geometry::row_pair_iterations; i++) {
        replay<0, body_len>();
    }
}

template <std::uint32_t K>
inline void separate_indices_row_major() {
    using geometry = Geometry<K>;
    constexpr std::uint32_t body_len =
        SPLIT_FUSED_WORD_LEN + decode_row_major_len<K>() + 1 /*chunk-base OR*/ + STORE_SPLIT_WORD_LEN;
    static_assert(body_len <= REPLAY_BANK_DEPTH, "the row-major split body must fit the replay bank");
    set_addr_mod6<EIGHTH_FACE_INC>();
    set_dest_rwc<0>();
    load_replay_buf<0, body_len>([] {
        split_fused_word();
        decode_row_major<K>();
        TTI_SFPOR(PROG_LREG12, p_sfpu::LREG0);  // + chunk base
        store_split_word<geometry::indices_offset>();
    });
    for (std::uint32_t i = 0; i < geometry::row_pair_iterations; i++) {
        replay<0, body_len>();
    }
}

template <std::uint32_t K, bool OR_SEGMENT_BASE>
inline void separate_indices_global() {
    using geometry = Geometry<K>;
    // Chunk id sits at [15:11] = chunk_id * 2048; rescale to chunk_id * K.
    constexpr std::uint32_t chunk_field_shift = (static_cast<int>(log2_u32(K)) - 11) & 0xFFF;
    // The chunk-id tail does not fit beside the decode at K = 2048, so there the recorded body stops after
    // the decode and the tail issues inline; at K < 2048 the decode is 5 shorter and the whole body fits.
    constexpr std::uint32_t prefix_len = SPLIT_FUSED_WORD_LEN + 1 /*MOV*/ + decode_row_major_len<K>();
    constexpr std::uint32_t tail_len =
        1 /*AND*/ + (K != 2048 ? 1u : 0u) /*SHFT*/ + 1 /*OR*/ + (OR_SEGMENT_BASE ? 1u : 0u) + STORE_SPLIT_WORD_LEN;
    constexpr bool whole_fits = prefix_len + tail_len <= REPLAY_BANK_DEPTH;
    constexpr std::uint32_t body_len = whole_fits ? prefix_len + tail_len : prefix_len;
    static_assert(body_len <= REPLAY_BANK_DEPTH, "the global split prefix must fit the replay bank");

    const auto tail = [] {
        TTI_SFPAND(PROG_LREG12, p_sfpu::LREG4);  // chunk id field
        if constexpr (K != 2048) {
            TTI_SFPSHFT(chunk_field_shift, p_sfpu::LREG4, p_sfpu::LREG4, SFPSHFT_MOD1_IMM_LOGICAL);
        }
        TTI_SFPOR(p_sfpu::LREG4, p_sfpu::LREG0);
        if constexpr (OR_SEGMENT_BASE) {
            TTI_SFPOR(p_sfpu::LREG5, p_sfpu::LREG0);
        }
        store_split_word<geometry::indices_offset>();
    };

    set_addr_mod6<EIGHTH_FACE_INC>();
    set_dest_rwc<0>();
    load_replay_buf<0, body_len>([&] {
        split_fused_word();
        TTI_SFPMOV(p_sfpu::LREG0, p_sfpu::LREG4, SFPMOV_MOD1_COPY);
        decode_row_major<K>();
        if constexpr (whole_fits) {
            tail();
        }
    });
    for (std::uint32_t i = 0; i < geometry::row_pair_iterations; i++) {
        replay<0, body_len>();
        if constexpr (!whole_fits) {
            tail();
        }
    }
}

template <std::uint32_t K>
inline void advance_chunk_base() {
    TTI_SFPMOV(PROG_LREG12, p_sfpu::LREG0, SFPMOV_MOD1_COPY);
    TTI_SFPLOADI(p_sfpu::LREG2, sfpi::SFPLOADI_MOD0_USHORT, K);
    TTI_SFPIADD(0 /*imm12_math*/, p_sfpu::LREG2, p_sfpu::LREG0, SFPIADD_MOD1_REG_NO_CC);
    config_from_lreg0<p_sfpconfig::PROG_CONST_LREG12>();
}

template <std::uint32_t K>
inline void remove_msb_values() {
    constexpr std::uint32_t body_len = 4;
    set_addr_mod6<EIGHTH_FACE_INC>();
    set_dest_rwc<0>();
    load_replay_buf<0, body_len>([] {
        TTI_SFPLOAD(p_sfpu::LREG0, p_sfpu::sfpmem::INT32, ADDR_MOD_7, 0 /*done*/, 0 /*dest_reg_addr*/);
        TTI_SFPCAST(p_sfpu::LREG0, p_sfpu::LREG0, p_sfpu::sfp_sfpcast_mod::TWO_SC_TO_SM);  // key -> [bf16 | u16]
        TTI_SFPLOADI(p_sfpu::LREG0, sfpi::SFPLOADI_MOD0_UPPER, HALF_WORD_ZERO);            // [0 | u16]
        TTI_SFPSTORE(p_sfpu::LREG0, p_sfpu::sfpmem::INT32, ADDR_MOD_6, 0 /*done*/, 0 /*dest_reg_addr*/);  // +2 rows
    });
    for (std::uint32_t i = 0; i < Geometry<K>::row_pair_iterations; i++) {
        replay<0, body_len>();
    }
}

template <std::uint32_t K>
inline void mark_neginf_indices() {
    using geometry = Geometry<K>;
    set_addr_mod6<EIGHTH_FACE_INC>();
    set_dest_rwc<0>();
    TTI_SFPLOADI(p_sfpu::LREG2, sfpi::SFPLOADI_MOD0_LOWER, FP32_NEG_INF_LO16);
    TTI_SFPLOADI(p_sfpu::LREG2, sfpi::SFPLOADI_MOD0_UPPER, FP32_NEG_INF_HI16);
    TTI_SFPLOADI(p_sfpu::LREG3, sfpi::SFPLOADI_MOD0_LOWER, TOPK_INVALID_INDEX_HALF);
    TTI_SFPLOADI(p_sfpu::LREG3, sfpi::SFPLOADI_MOD0_UPPER, TOPK_INVALID_INDEX_HALF);
    constexpr std::uint32_t body_len = 5;
    load_replay_buf<0, body_len>([] {
        TTI_SFPLOAD(p_sfpu::LREG0, p_sfpu::sfpmem::INT32, ADDR_MOD_7, 0 /*done*/, 0 /*dest_reg_addr*/);
        TTI_SFPXOR(p_sfpu::LREG2, p_sfpu::LREG0);
        TTI_SFPSETCC(SFPSETCC_IMM12_INT, p_sfpu::LREG0, SFPSETCC_MOD1_EQ0);  // lanes holding exactly -inf
        TTI_SFPSTORE(p_sfpu::LREG3, p_sfpu::sfpmem::INT32, ADDR_MOD_6, 0 /*done*/, geometry::indices_offset);
        TTI_SFPENCC(0 /*imm12_math*/, 0 /*instr_mod1*/);
    });
    for (std::uint32_t i = 0; i < geometry::row_pair_iterations; i++) {
        replay<0, body_len>();
    }
}

inline void move_segment_result() {
    constexpr std::uint32_t destination_offset = MOVE_SEGMENT_TILES * TILE_ROWS;
    constexpr std::uint32_t iterations = MOVE_SEGMENT_TILES * TILE_ROWS / EIGHTH_FACE_INC;
    set_addr_mod6<EIGHTH_FACE_INC>();
    set_dest_rwc<0>();
    constexpr std::uint32_t pairs_per_body = 8;
    constexpr std::uint32_t body_len = 2 * pairs_per_body;
    static_assert(iterations % pairs_per_body == 0, "the move must be a whole number of recorded bodies");
    load_replay_buf<0, body_len>([] {
#pragma GCC unroll 8
        for (std::uint32_t p = 0; p < pairs_per_body; p++) {
            TTI_SFPLOAD(p_sfpu::LREG0, p_sfpu::sfpmem::INT32, ADDR_MOD_7, 0 /*done*/, 0 /*dest_reg_addr*/);
            TTI_SFPSTORE(p_sfpu::LREG0, p_sfpu::sfpmem::INT32, ADDR_MOD_6, 0 /*done*/, destination_offset);
        }
    });
    for (std::uint32_t i = 0; i < iterations / pairs_per_body; i++) {
        replay<0, body_len>();
    }
}

}  // namespace topk_xl

/**
 * @brief Program the LREG12-14 constants a Top-K XL index split reads.
 *
 * @tparam INIT: State to program, values = <Sort/SeparateIndices/SeparateIndicesRowMajor/SeparateIndicesRowMajorGlobal>
 * @tparam K: Elements per sequence, values = <512/1024/2048>; Sort only
 * @tparam FUSED: Fused or unfused layout; Sort only
 * @param arg: group_id_bit_shift (SeparateIndices, <= 16) or chunk_base (SeparateIndicesRowMajor)
 * @note Call after the base SFPU init. Sort programs nothing: every sort phase programs its own ADDR_MOD_6 and
 *       SFPU control register.
 */
template <TopkXlInit INIT, std::uint32_t K = 512, bool FUSED = true>
inline void init_topk_xl(const std::uint32_t arg = 0) {
    static_assert(K == 512 || K == 1024 || K == 2048, "K must be 512, 1024 or 2048");
    static_assert(INIT == TopkXlInit::Sort || (K == 512 && FUSED), "K and FUSED select nothing outside the Sort init");
    using namespace topk_xl;
    if constexpr (INIT == TopkXlInit::SeparateIndices) {
        LLK_ASSERT(arg <= MAX_GROUP_ID_SHIFT, "group_id_bit_shift must keep a 16-bit group_id inside 32 bits");
        load_config32<p_sfpconfig::PROG_CONST_LREG12>(0 /*upper16*/, arg & 0xFFFF);
    } else if constexpr (INIT == TopkXlInit::SeparateIndicesRowMajor) {
        load_config32<p_sfpconfig::PROG_CONST_LREG12>(arg >> 16, arg & 0xFFFF);
        load_config32<p_sfpconfig::PROG_CONST_LREG13, 0, ROW_DECODE_MASK4>();
        load_config32<p_sfpconfig::PROG_CONST_LREG14, 0, ROW_DECODE_BIT_MASK1>();
    } else if constexpr (INIT == TopkXlInit::SeparateIndicesRowMajorGlobal) {
        load_config32<p_sfpconfig::PROG_CONST_LREG12, 0, CHUNK_ID_FIELD_MASK>();
        load_config32<p_sfpconfig::PROG_CONST_LREG13, 0, ROW_DECODE_MASK4>();
        load_config32<p_sfpconfig::PROG_CONST_LREG14, 0, ROW_DECODE_BIT_MASK1>();
    }
}

/**
 * @brief Run one Top-K XL phase in place on the K-element sequence at the current Dest section base.
 *
 * Fused words are `[bf16 value | u16 index]`, key-encoded between a Stamp and a Separate / RemoveMsbValues so the
 * two's-complement SFPSWAP compare orders them as sign-magnitude. Unfused sequences hold FP32 values and, one sequence
 * further on, INT32 indices.
 *
 * @tparam OP: Phase to run, see @ref TopkXlOp
 * @tparam K: Elements per sequence, values = <512/1024/2048>
 * @tparam FUSED: Fused or unfused layout; Merge and Rebuild only, values = <true/false>
 * @tparam TPARAM: core_id (Stamp / StampRowMajor, <= 31) or group_id (SeparateIndices, <= 0xFFFF)
 * @param dst_index: Unused; the params layer has set the section base to this tile
 * @param arg: ascending (LocalSort*, Rebuild*), chunk_id (StampRt, < 32) or seg_base (...GlobalBase)
 * @note Owns ADDR_MOD_6 and the replay buffer for the call. Rebuild ends ascending when `arg` is set and descending
 *       otherwise; Merge writes the descending top half into the first run and leaves the second run's slots dead.
 *       LocalSort and Rebuild consume one dummy SrcB valid, which the unpack thread must post per call.
 */
template <TopkXlOp OP, std::uint32_t K, bool FUSED = true, std::uint32_t TPARAM = 0>
inline void calculate_topk_xl(
    [[maybe_unused]] const std::uint32_t dst_index, [[maybe_unused]] const std::uint32_t arg = 0) {
    using namespace topk_xl;
    static_assert(K == 512 || K == 1024 || K == 2048, "K must be 512, 1024 or 2048");
    constexpr bool takes_fused = OP == TopkXlOp::Merge || OP == TopkXlOp::Rebuild;
    static_assert(takes_fused || FUSED, "only Merge and Rebuild have an unfused form");
    constexpr bool takes_tparam =
        OP == TopkXlOp::Stamp || OP == TopkXlOp::StampRowMajor || OP == TopkXlOp::SeparateIndices;
    static_assert(takes_tparam || TPARAM == 0, "TPARAM is used by Stamp, StampRowMajor and SeparateIndices only");
    constexpr Fused fused = static_cast<Fused>(FUSED);

    if constexpr (OP == TopkXlOp::LocalSort) {
        local_sort<K, EarlyExit::No>(arg != 0);
    } else if constexpr (OP == TopkXlOp::LocalSortEarlyExit) {
        static_assert(K >= 1024, "the early-exit local sort needs K >= 1024");
        local_sort<K, EarlyExit::Yes>(arg != 0);
    } else if constexpr (OP == TopkXlOp::Merge) {
        merge<K, fused>();
    } else if constexpr (OP == TopkXlOp::Rebuild) {
        rebuild<K, fused>(arg != 0);
    } else if constexpr (OP == TopkXlOp::RebuildColumns) {
        rebuild_columns<K>(arg != 0);
    } else if constexpr (OP == TopkXlOp::Stamp || OP == TopkXlOp::StampRowMajor) {
        static_assert(TPARAM < CHUNK_ID_LIMIT, "core_id must fit the 5-bit id field");
        stamp<K, OP == TopkXlOp::StampRowMajor>(
            [] { TTI_SFPLOADI(p_sfpu::LREG1, sfpi::SFPLOADI_MOD0_USHORT, TPARAM); });
    } else if constexpr (OP == TopkXlOp::StampRt) {
        LLK_ASSERT(arg < CHUNK_ID_LIMIT, "chunk_id must fit the 5-bit id field");
        stamp<K, false>([arg] { TT_SFPLOADI(p_sfpu::LREG1, sfpi::SFPLOADI_MOD0_USHORT, arg); });
    } else if constexpr (OP == TopkXlOp::SeparateIndices) {
        static_assert(TPARAM <= MAX_GROUP_ID, "group_id must fit 16 bits");
        separate_indices<K, TPARAM>();
    } else if constexpr (OP == TopkXlOp::SeparateIndicesRowMajor) {
        separate_indices_row_major<K>();
    } else if constexpr (OP == TopkXlOp::SeparateIndicesRowMajorGlobal) {
        separate_indices_global<K, false>();
    } else if constexpr (OP == TopkXlOp::SeparateIndicesRowMajorGlobalBase) {
        LLK_ASSERT(arg % ((1u << CHUNK_INDEX_BITS) * K) == 0, "seg_base must be a multiple of 32 * K");
        TT_SFPLOADI(p_sfpu::LREG5, sfpi::SFPLOADI_MOD0_UPPER, arg >> 16);
        TT_SFPLOADI(p_sfpu::LREG5, sfpi::SFPLOADI_MOD0_LOWER, arg & 0xFFFF);
        separate_indices_global<K, true>();
    } else if constexpr (OP == TopkXlOp::AdvanceChunkBase) {
        advance_chunk_base<K>();
    } else if constexpr (OP == TopkXlOp::RemoveMsbValues) {
        remove_msb_values<K>();
    } else if constexpr (OP == TopkXlOp::MarkNegInfIndices) {
        mark_neginf_indices<K>();
    } else if constexpr (OP == TopkXlOp::MoveSegmentResult) {
        static_assert(K == 2048, "the segment-result move is a K = 2048 operation");
        move_segment_result();
    }
}

}  // namespace sfpu
}  // namespace ckernel
