// SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
//
// SPDX-License-Identifier: Apache-2.0

// Top-K XL on Quasar: the SFPU bitonic sort, merge and rebuild for K = 512, 1024 and 2048, and the index stamp and
// split phases around them. The Public API section at the bottom holds the entry points the
// llk_math_eltwise_unary_sfpu_topk_xl_* wrappers call; the topk_xl namespace above it holds their helpers.
//
// A fused word is [bf16 value | u16 index]. The stamp key-encodes it so the two's-complement SFPSWAP compare orders it
// as sign-magnitude; the split phases and remove_msb_values decode it again. An unfused sequence holds FP32 values
// and, one sequence further on, INT32 indices.

#pragma once

#include <cstdint>
#include <utility>

#include "ckernel.h"
#include "ckernel_addrmod.h"
#include "ckernel_ops.h"
#include "ckernel_trisc_common.h"
#include "cmath_common.h"
#include "llk_assert.h"
#include "sfpi.h"

// Keep outlined sort helpers to a single copy in TRISC's I-cache (GCC's -fipa-cp-clone otherwise duplicates
// NOINLINE functions per constant argument, pushing K >= 1024 / 2048 kernels past the 8 KB I-cache).
#define TOPK_XL_NOINLINE __attribute__((noinline, noclone))

namespace ckernel {
namespace sfpu {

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
// The *_LEN constants and *_len() helpers count the instructions a helper emits, for the replay range that records
// it. Nothing checks them against the emitted stream (the static_asserts only bound a range by REPLAY_BANK_DEPTH),
// so keep each in step with its helper.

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
constexpr std::uint32_t LANE_FLIP_ALL_COLUMNS = 0x5555;  // all 8 columns (bit 2c = column c)

constexpr std::uint32_t SFPIADD_MOD1_IMM_NO_CC = sfpi::SFPIADD_MOD1_ARG_IMM | sfpi::SFPIADD_MOD1_CC_NONE;  // 5
constexpr std::uint32_t SFPIADD_MOD1_REG_NO_CC = sfpi::SFPIADD_MOD1_CC_NONE;                               // 4
constexpr std::uint32_t SFPSHFT_MOD1_IMM_LOGICAL = 1;                      // shift VD by imm12, logical
constexpr std::uint32_t SFPSHFT_MOD1_IMM_FROM_C_LOGICAL = 5;               // VD = VC << imm12, logical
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
constexpr std::uint32_t MAX_GROUP_ID_SHIFT = 31;

// Row-major decode constants: LREG13 = 4-bit nibble mask, LREG14 = col[4] at output bit 8;
// LREG4 (preloaded per call for K >= 1024) masks [tile | row[4]] at output bits [10:9].
constexpr std::uint32_t ROW_DECODE_MASK4 = 0x000F;
constexpr std::uint32_t ROW_DECODE_ROW_LO_MASK = 0x00F0;
constexpr std::uint32_t ROW_DECODE_COL_HI_MASK = 0x0100;
constexpr std::uint32_t ROW_DECODE_ROW_HI_MASK = 0x0200;
constexpr std::uint32_t ROW_DECODE_ROW_TILE_MASK = 0x0600;

// Programmable constant LREG12-14, read as SFPU operands: chunk base / field mask / group shift, decode masks.
constexpr std::uint32_t PROG_LREG12 = p_sfpconfig::PROG_CONST_LREG12;
constexpr std::uint32_t PROG_LREG13 = p_sfpconfig::PROG_CONST_LREG13;
constexpr std::uint32_t PROG_LREG14 = p_sfpconfig::PROG_CONST_LREG14;

// LREG15 (sfpi::CREG_IDX_TILEID) holds 2 * (8 * row + slice) = 16 * row + 2 * slice for each lane, the Blackhole
// LTILEID pattern (lanes 0, 2, ..., 62).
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
constexpr std::uint32_t ROWMAJOR_ODD_COLUMN_STEP = 1;
constexpr std::uint32_t ROWMAJOR_FACE_STEP = 16 * FACE_INC;         // 256
constexpr std::uint32_t ROWMAJOR_ROW_STEP = 16 * QUARTER_FACE_INC;  // 64
constexpr std::uint32_t ROWMAJOR_FACE_PAIR_STEP = 16 * FACE_INC;    // 256: skips the face the odd group covered

// Shifts of the row-major decode (right shifts as 12-bit two's-complement SFPSHFT immediates).
constexpr std::uint32_t DECODE_SHIFT_R6 = (-6) & 0xFFF;
constexpr std::uint32_t DECODE_SHIFT_R2 = (-2) & 0xFFF;
constexpr std::uint32_t DECODE_SHIFT_L4 = 4;
constexpr std::uint32_t DECODE_SHIFT_L5 = 5;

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
    RECORD,  // record the body, then replay it
    REPLAY,  // replay what an earlier call recorded
    INLINE,  // issue the body from this thread every time
};

#ifdef DISABLE_SFPLOADMACRO
constexpr bool STEP_GROUP_MACROS = false;
#else
constexpr bool STEP_GROUP_MACROS = true;
#endif

// Recording a body costs a cycle per instruction, while replaying streams at 1 TTI/cycle without TRISC fetch
// overhead. With step-group macros enabled, Bank 0 holds the persistent len32 macro replay body and inline wins for
// the few remaining unmacro'd bodies; without macros, K = 512 (RSF == 1) records and replays.
template <std::uint32_t RSF>
constexpr ReplayMode body_mode() {
    return (STEP_GROUP_MACROS || RSF >= 2) ? ReplayMode::INLINE : ReplayMode::RECORD;
}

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
    HALF_FACE = HALF_FACE_INC,
    ONE_FACE = FACE_INC,
    TWO_FACES = TWO_FACE_INC,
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
inline void set_lane_flip(const bool invert = false) {
    TTI_SFPLOADI(p_sfpu::LREG0, sfpi::SFPLOADI_MOD0_USHORT, SFPU_CTRL_SWAP_INVERT);
    TTI_SFPNOP(
        0 /*srcs_wr_done*/,
        0 /*srcs_rd_done*/,
        0 /*dest_done*/);  // TEN-4605: SFPCONFIG reading LREG0 right after a write to LREG0
    if (invert) {
        TTI_SFPCONFIG(
            static_cast<std::uint32_t>(FLIP) ^ LANE_FLIP_ALL_COLUMNS, SFPU_CTRL_REG, SFPCFG_COLUMN_MASK_FROM_LREG0);
    } else {
        TTI_SFPCONFIG(static_cast<std::uint32_t>(FLIP), SFPU_CTRL_REG, SFPCFG_COLUMN_MASK_FROM_LREG0);
    }
}

inline void clear_lane_flip() { set_sfpu_ctrl<0>(); }

inline void set_swap_invert(const bool invert) {
    if (invert) {
        set_sfpu_ctrl<SFPU_CTRL_SWAP_INVERT>();
    } else {
        set_sfpu_ctrl<0>();
    }
}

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

constexpr std::uint32_t LOAD16_ROWS_X2_LEN = 8;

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

constexpr std::uint32_t STORE_FIRST_7_ROWS_X2_LEN = 7;

template <std::uint32_t G = FACE_INC, std::uint32_t ADV = 0, std::uint32_t FOLD = SORT_ADDR_MOD6_INC>
inline void store16_rows_x2() {
    store_first_7_rows_x2<G>();
    store_advancing<p_sfpu::LREG7, p_sfpu::sfpmem::INT32, G + 12, ADV, FOLD>();
}

template <std::uint32_t ADV, std::uint32_t FOLD = SORT_ADDR_MOD6_INC>
constexpr std::uint32_t store16_rows_x2_len() {
    return STORE_FIRST_7_ROWS_X2_LEN + store_advancing_len<ADV, FOLD>();
}

template <std::uint32_t ADV, std::uint32_t FOLD = SORT_ADDR_MOD6_INC>
inline void store4_rows_top_only() {
    TTI_SFPSTORE(p_sfpu::LREG0, p_sfpu::sfpmem::INT32, ADDR_MOD_7, 0 /*done*/, 0 /*dest_reg_addr*/);
    TTI_SFPSTORE(p_sfpu::LREG1, p_sfpu::sfpmem::INT32, ADDR_MOD_7, 0 /*done*/, 4 /*dest_reg_addr*/);
    TTI_SFPSTORE(p_sfpu::LREG2, p_sfpu::sfpmem::INT32, ADDR_MOD_7, 0 /*done*/, 8 /*dest_reg_addr*/);
    store_advancing<p_sfpu::LREG3, p_sfpu::sfpmem::INT32, 12, ADV, FOLD>();
}

template <std::uint32_t ADV, std::uint32_t FOLD = SORT_ADDR_MOD6_INC>
constexpr std::uint32_t store4_rows_top_only_len() {
    return 3 /*LREG0-2 stores*/ + store_advancing_len<ADV, FOLD>();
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

constexpr std::uint32_t LOAD8_ROWS_X2_UNFUSED_LEN = 8;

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

constexpr std::uint32_t STORE_FIRST_7_ROWS_X2_UNFUSED_LEN = 7;

template <std::uint32_t IDX, std::uint32_t G, std::uint32_t ADV, std::uint32_t FOLD = SORT_ADDR_MOD6_INC>
inline void store8_rows_x2_unfused() {
    store_first_7_rows_x2_unfused<IDX, G>();
    store_advancing<p_sfpu::LREG7, p_sfpu::sfpmem::INT32, IDX + G + 4, ADV, FOLD>();
}

template <std::uint32_t ADV, std::uint32_t FOLD = SORT_ADDR_MOD6_INC>
constexpr std::uint32_t store8_rows_x2_unfused_len() {
    return STORE_FIRST_7_ROWS_X2_UNFUSED_LEN + store_advancing_len<ADV, FOLD>();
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

// Store two faces starting at Dest RWC and Dest RWC + FACE_INC, advancing Dest RWC by TWO_FACE_INC (+32) via two
// ADDR_MOD_6 (+16) stores (zero INCRWC). Assumes ADDR_MOD_6 == FACE_INC.
inline void store16_rows_x2_adv_two_faces() {
    TTI_SFPSTORE(p_sfpu::LREG0, p_sfpu::sfpmem::INT32, ADDR_MOD_7, 0 /*done*/, 0 /*dest_reg_addr*/);
    TTI_SFPSTORE(p_sfpu::LREG1, p_sfpu::sfpmem::INT32, ADDR_MOD_7, 0 /*done*/, 4 /*dest_reg_addr*/);
    TTI_SFPSTORE(p_sfpu::LREG2, p_sfpu::sfpmem::INT32, ADDR_MOD_7, 0 /*done*/, 8 /*dest_reg_addr*/);
    TTI_SFPSTORE(p_sfpu::LREG3, p_sfpu::sfpmem::INT32, ADDR_MOD_7, 0 /*done*/, 12 /*dest_reg_addr*/);
    TTI_SFPSTORE(p_sfpu::LREG4, p_sfpu::sfpmem::INT32, ADDR_MOD_6, 0 /*done*/, FACE_INC /*dest_reg_addr*/);  // +16
    TTI_SFPSTORE(p_sfpu::LREG5, p_sfpu::sfpmem::INT32, ADDR_MOD_7, 0 /*done*/, 4 /*dest_reg_addr*/);
    TTI_SFPSTORE(p_sfpu::LREG6, p_sfpu::sfpmem::INT32, ADDR_MOD_7, 0 /*done*/, 8 /*dest_reg_addr*/);
    TTI_SFPSTORE(p_sfpu::LREG7, p_sfpu::sfpmem::INT32, ADDR_MOD_6, 0 /*done*/, 12 /*dest_reg_addr*/);  // +16 -> +32
}

// Bank-0 replay layout for fused step-group macros (len32_macro_body + sort_32_rows W32 half).
constexpr std::uint32_t LEN32_LOAD_SWAP_LEN = 9;
constexpr std::uint32_t LEN32_W32_HALF_SLOT = LEN32_LOAD_SWAP_LEN;
constexpr std::uint32_t LEN32_W32_HALF_LEN = window_sort_len<WindowSize::THIRTY_TWO, Stride::EIGHT, Stride::FOUR>() + 1;
constexpr std::uint32_t LEN32_W32_STRIDE8_LEN = window_sort_len<WindowSize::THIRTY_TWO, Stride::EIGHT, Stride::EIGHT>();
constexpr std::uint32_t LEN32_W32_STRIDE4_SLOT = LEN32_W32_HALF_SLOT + LEN32_W32_STRIDE8_LEN;
constexpr std::uint32_t LEN32_W32_STRIDE4_LEN =
    window_sort_len<WindowSize::THIRTY_TWO, Stride::FOUR, Stride::FOUR>() + 1;
static_assert(
    LEN32_W32_STRIDE8_LEN + LEN32_W32_STRIDE4_LEN == LEN32_W32_HALF_LEN,
    "W32 half must split cleanly into Stride::EIGHT swaps + (Stride::FOUR swaps + SFPTRANSP)");
constexpr std::uint32_t LEN32_STORE_SLOT = LEN32_W32_HALF_SLOT + LEN32_W32_HALF_LEN;
constexpr std::uint32_t LEN32_STORE_LEN = 8;
constexpr std::uint32_t LEN32_REPLAY_TOTAL = LEN32_STORE_SLOT + LEN32_STORE_LEN;
static_assert(LEN32_REPLAY_TOTAL <= REPLAY_BANK_DEPTH, "len32 macro replay body must fit the 32-slot replay bank");

// Per-Neo Replay Bank 0 readiness flag (Bank 0 is private to each Neo).
#ifdef ENV_LLK_INFRA
inline bool len32_replay_ready = false;
#else
inline thread_local bool len32_replay_ready = false;
#endif

// sort_32_rows issued by this thread; out of line, so its 2 * K / 512 calls share one copy.
inline TOPK_XL_NOINLINE void sort_32_rows_inline(const bool ascending, const bool dir) {
    load16_rows_x2<FACE_INC>();
    window_sort<WindowSize::TWO, Stride::ONE, Stride::ONE, Order::DESCENDING, Transposes::NO_TRAILING>();
    window_sort<WindowSize::FOUR, Stride::TWO, Stride::ONE, Transposes::NO_LEADING>(ascending);
    window_sort<WindowSize::EIGHT, Stride::FOUR, Stride::ONE>(ascending);
    window_sort<WindowSize::SIXTEEN, Stride::EIGHT, Stride::FOUR, Order::DESCENDING>();
    TTI_SFPTRANSP;
    window_sort<WindowSize::SIXTEEN, Stride::EIGHT, Stride::FOUR, Order::DESCENDING>();
    // Set SWAP_INVERT before the trailing W16 SFPTRANSP so SFPTRANSP separates SFPCONFIG from W32's first SFPSWAP.
    if (dir) {
        set_sfpu_ctrl<SFPU_CTRL_SWAP_INVERT>();
    }
    TTI_SFPTRANSP;
    window_sort<WindowSize::THIRTY_TWO, Stride::SIXTEEN, Stride::SIXTEEN, Order::DESCENDING>();
    if constexpr (STEP_GROUP_MACROS) {
        replay<LEN32_W32_HALF_SLOT, LEN32_W32_HALF_LEN>();
        replay<LEN32_W32_HALF_SLOT, LEN32_W32_HALF_LEN>();
    } else {
#pragma GCC unroll 1
        for (std::uint32_t half = 0; half < 2; half++) {
            window_sort<WindowSize::THIRTY_TWO, Stride::EIGHT, Stride::FOUR, Order::DESCENDING>();
            TTI_SFPTRANSP;
        }
    }
    if (dir) {
        set_sfpu_ctrl<0>();
    }
    store16_rows_x2_adv_two_faces();
}

// Replay-backed sort_32_rows for K = 512 (rsf == 1); out of line so both columns share one copy.
// Packs W8 (14) + W16 swaps (8) + W32 half+SFPTRANSP (9) = 31 slots into Bank 0 on col 0 and replays on col 1.
inline TOPK_XL_NOINLINE void sort_32_rows_replayed(const bool ascending, const bool dir, const bool record) {
    constexpr std::uint32_t w8_len = window_sort_len<WindowSize::EIGHT, Stride::FOUR, Stride::ONE>();
    constexpr std::uint32_t w16_swaps = window_sort_len<WindowSize::SIXTEEN, Stride::EIGHT, Stride::FOUR>();
    constexpr std::uint32_t w32_half = window_sort_len<WindowSize::THIRTY_TWO, Stride::EIGHT, Stride::FOUR>() + 1;
    constexpr std::uint32_t w16_slot = w8_len;
    constexpr std::uint32_t w32_slot = w16_slot + w16_swaps;
    constexpr std::uint32_t total_len = w32_slot + w32_half;
    static_assert(total_len <= REPLAY_BANK_DEPTH, "W8 + W16 swaps + W32 half must fit 32 slots");

    load16_rows_x2<FACE_INC>();
    window_sort<WindowSize::TWO, Stride::ONE, Stride::ONE, Order::DESCENDING, Transposes::NO_TRAILING>();
    window_sort<WindowSize::FOUR, Stride::TWO, Stride::ONE, Transposes::NO_LEADING>(ascending);
    if (record) {
        len32_replay_ready = false;
        load_replay_buf<0, total_len>([ascending] {
            window_sort<WindowSize::EIGHT, Stride::FOUR, Stride::ONE>(ascending);
            window_sort<WindowSize::SIXTEEN, Stride::EIGHT, Stride::FOUR, Order::DESCENDING>();
            window_sort<WindowSize::THIRTY_TWO, Stride::EIGHT, Stride::FOUR, Order::DESCENDING>();
            TTI_SFPTRANSP;
        });
    }
    replay<0, w8_len + w16_swaps>();
    TTI_SFPTRANSP;
    replay<w16_slot, w16_swaps>();  // second W16 half
    // Set SWAP_INVERT before the trailing W16 SFPTRANSP so SFPTRANSP separates SFPCONFIG from W32's first SFPSWAP.
    if (dir) {
        set_sfpu_ctrl<SFPU_CTRL_SWAP_INVERT>();
    }
    TTI_SFPTRANSP;
    window_sort<WindowSize::THIRTY_TWO, Stride::SIXTEEN, Stride::SIXTEEN, Order::DESCENDING>();
    replay<w32_slot, w32_half>();
    replay<w32_slot, w32_half>();
    if (dir) {
        set_sfpu_ctrl<0>();
    }
    store16_rows_x2_adv_two_faces();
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
    if constexpr (MODE == ReplayMode::INLINE) {
#pragma GCC unroll 1
        for (std::uint32_t i = 0; i < iterations; i++) {
            load();
            window_sort<WINDOW, FROM, TO, Transposes::BOTH, FUSED>(dir);
            store();
        }
        return;
    }
    constexpr std::uint32_t whole = LOAD_LEN + window_sort_len<WINDOW, FROM, TO, Transposes::BOTH, FUSED>() + STORE_LEN;
    if constexpr (whole <= REPLAY_BANK_DEPTH) {
        if constexpr (MODE == ReplayMode::RECORD) {
            len32_replay_ready = false;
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
            len32_replay_ready = false;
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
    if constexpr (FUSED == Fused::Yes) {
        window_sort_replay_loop<WINDOW, FROM, TO, LOAD16_ROWS_X2_LEN, store16_rows_x2_len<adv>(), FUSED, MODE>(
            iterations, dir, [] { load16_rows_x2<group>(); }, [] { store16_rows_x2<group, adv>(); });
    } else {
        window_sort_replay_loop<
            WINDOW,
            FROM,
            TO,
            LOAD8_ROWS_X2_UNFUSED_LEN,
            store8_rows_x2_unfused_len<adv>(),
            FUSED,
            MODE>(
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
template <IndicesOffset INDICES, GroupOffset GROUP_OFFSET, ReplayMode MODE = ReplayMode::RECORD>
inline void unfused_step_groups(const std::uint32_t groups, const bool dir) {
    static_assert(
        GROUP_OFFSET == GroupOffset::ONE_FACE || GROUP_OFFSET == GroupOffset::TWO_FACES,
        "unfused step groups are 16 or 32 rows");
    constexpr std::uint32_t idx = static_cast<std::uint32_t>(INDICES);
    constexpr std::uint32_t group = static_cast<std::uint32_t>(GROUP_OFFSET);
    constexpr std::uint32_t bodies_per_group = group / HALF_FACE_INC;
    if constexpr (MODE == ReplayMode::INLINE) {
#pragma GCC unroll 1
        for (std::uint32_t g = 0; g < groups; g++) {
#pragma GCC unroll 1
            for (std::uint32_t b = 0; b < bodies_per_group; b++) {
                load8_rows_x2_unfused<idx, group>();
                sort_len_k<Fused::No>(dir);
                store_first_7_rows_x2_unfused<idx, group>();
                if (b < bodies_per_group - 1) {
                    store_advancing<
                        p_sfpu::LREG7,
                        p_sfpu::sfpmem::INT32,
                        idx + group + 4,
                        HALF_FACE_INC,
                        SORT_ADDR_MOD6_INC>();
                } else {
                    store_advancing<
                        p_sfpu::LREG7,
                        p_sfpu::sfpmem::INT32,
                        idx + group + 4,
                        group + HALF_FACE_INC,
                        SORT_ADDR_MOD6_INC>();
                }
            }
        }
        return;
    }
    constexpr std::uint32_t tail_len = store_advancing_len<HALF_FACE_INC, SORT_ADDR_MOD6_INC>();
    constexpr std::uint32_t body_len =
        LOAD8_ROWS_X2_UNFUSED_LEN +
        window_sort_len<WindowSize::THIRTY_TWO, Stride::EIGHT, Stride::EIGHT, Transposes::BOTH, Fused::No>() +
        store8_rows_x2_unfused_len<HALF_FACE_INC>();
    static_assert(body_len <= REPLAY_BANK_DEPTH, "the body must fit 32 slots");

    len32_replay_ready = false;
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
//  SFPLOADMACRO step groups
// =============================================================================
//
// A fused step group (load16_rows_x2 · the stride-16 W32 layer · store16_rows_x2) issues 16 loads and stores and four
// SFPSWAPs, each of which blocks the next SFPU instruction for a cycle: 24 cycles. Here every load is an SFPLOADMACRO
// that also stores its LREG back, and three of the four swaps run inside the macros: 9 instructions.
//
// While a macro's store is pending Quasar holds every other Dest write, and the macros count their
// delays in issued SFPU instructions, so an explicit SFPSTORE inside a group would stall the stream for good: the group
// issues none. Four sequence registers fit three swap macros and the store-only one, so pair 3 swaps explicitly.
//
//   slot  instruction                    macro swap   macro stores
//   0     store-only   LREG0 <- near+0
//   1     swap 0       LREG4 <- far+0
//   2     store-only   LREG1 <- near+4    (0, 4)
//   3     swap 1       LREG5 <- far+4
//   4     store-only   LREG2 <- near+8    (1, 5)       LREG4
//   5     swap 2       LREG6 <- far+8                  LREG0
//   6     store-only   LREG3 <- near+12   (2, 6)       LREG5
//   7     store-only   LREG7 <- far+12                 LREG1
//   8     SFPSWAP(3, 7)                                LREG6
//   9-12  the next group (0-3), or drain               LREG2, -, LREG3, LREG7
//
// An operation delayed d after a macro at slot t runs at slot t + d + 1. Every store runs at least two slots after the
// swap that wrote its LREG, each in its own slot mod 9 (zero store collisions across back-to-back groups); no macro
// swap runs in the slot after another swap, which the Simple unit spends on the first. A group's LREGs are stored
// before the next group reloads them, with zero SFPNOP bubble before SFPSWAP(3, 7).

// _topk_xl_init_ programs the requested step-group macro layout (fused or unfused) for every K when STEP_GROUP_MACROS
// is enabled; _topk_xl_reinit_macros_ switches to the other layout on a mode change. When fused, _topk_xl_init_ also
// records the 26-slot len32 macro body into Replay Bank 0 so even K = 512 avoids per-tile replay recording overhead
// across sort_32_rows, ODD_COLUMNS, W8/W16, len32, and merge.

namespace macro {

// Sequence word: one byte per unit, Simple [7:0], MAD [15:8], Round [23:16], Store [31:24]. Each byte selects an
// instruction [2:0] (3 = SFPSTORE of the loaded LREG to its load address, 4 + m = template m), delays it [5:3] issued
// SFPU instructions after the SFPLOADMACRO, and with bit 7 has the loaded LREG stand in for VB.
constexpr std::uint32_t SELECT_STORE = 3;
constexpr std::uint32_t SELECT_TEMPLATE0 = 4;
constexpr std::uint32_t LOADED_LREG_AS_VB = 0x80;

constexpr std::uint32_t unit_byte(
    const std::uint32_t select, const std::uint32_t delay, const std::uint32_t flags = 0) {
    return flags | (delay << 3) | select;
}

// Minimum swap-to-store delay shared by fused step groups, fused merge SEQ3, and unfused step groups.
constexpr std::uint32_t SWAP_STORE_DELAY = 2;
constexpr std::uint32_t STORE_ONLY = 3;
constexpr std::uint32_t STORE_ONLY_DELAY = 4;

constexpr std::uint32_t sequence_word(const std::uint32_t seq) {
    if (seq == STORE_ONLY) {
        return unit_byte(SELECT_STORE, STORE_ONLY_DELAY) << 24;
    }
    return (unit_byte(SELECT_STORE, SWAP_STORE_DELAY) << 24) |
           unit_byte(SELECT_TEMPLATE0 + seq, 0 /*delay*/, LOADED_LREG_AS_VB);
}

// Fused merge overrides only SEQ3: swap 3 (template 3, LREG3 vs LREG7) at delay 0, store LREG7 at delay 2.
// With SFPU_CTRL_SWAP_INVERT set, each swap writes max(LREG m, LREG 4+m) into LREG 4+m (the winning half loaded from
// near), while LREG 0-3 (far) are plain SFPLOADs that never store: 8 cycles per group, 0 stalls, 0 dead stores.
//
//   slot  instruction                        macro swap   macro stores
//   0     SFPLOAD       LREG0 <- far+0
//   1     SEQ0          LREG4 <- near+0
//   2     SFPLOAD       LREG1 <- far+4       (0, 4)
//   3     SEQ1          LREG5 <- near+4
//   4     SFPLOAD       LREG2 <- far+8       (1, 5)       LREG4
//   5     SEQ2          LREG6 <- near+8
//   6     SFPLOAD       LREG3 <- far+12      (2, 6)       LREG5
//   7     SEQ3          LREG7 <- near+12
//   8-10  next group (0-2), or 3-NOP drain   (3, 7) @8    LREG6 @8, LREG7 @10
constexpr std::uint32_t MERGE_SEQ3_WORD =
    (unit_byte(SELECT_STORE, SWAP_STORE_DELAY) << 24) | unit_byte(SELECT_TEMPLATE0 + 3, 0 /*delay*/, LOADED_LREG_AS_VB);
constexpr std::uint32_t MERGE_DRAIN_SLOTS = 3;

// Unfused step groups (FP32 values in LREG0-3, INT32 indices in LREG4-7, INDEX_TRACKING enabled):
// sequences 0-1 run FP32 SWAP(0, 2) / SWAP(1, 3) at delay 0 and store at delay 2; sequence 2 only stores at delay 6.
// Because CTRL_WORD enables store format inheritance [7:4], INT32 index loads store as INT32 and FP32 value loads
// store as FP32. All 8 stores land conflict-free on slots 6-13 (next group 14-21): 8 cycles per group.
//
//   slot  instruction                        macro swap      macro stores
//   0     SEQ2(d=6)     LREG4 <- idx+near+0
//   1     SEQ2(d=6)     LREG6 <- idx+far+0
//   2     SEQ2(d=6)     LREG0 <- near+0
//   3     SEQ0(s=0,d=2) LREG2 <- far+0
//   4     SEQ2(d=6)     LREG5 <- idx+near+4  (0,2; 4,6)
//   5     SEQ2(d=6)     LREG7 <- idx+far+4
//   6     SEQ2(d=6)     LREG1 <- near+4                      LREG2
//   7     SEQ1(s=0,d=2) LREG3 <- far+4                       LREG4
//   8-13  next group, or 6-NOP drain         (1,3; 5,7) @8   LREG6 @8, LREG0 @9, LREG3 @10, LREG5 @11, LREG7 @12, LREG1
//   @13
constexpr std::uint32_t UNFUSED_STORE_ONLY = 2;
constexpr std::uint32_t UNFUSED_STORE_ONLY_DELAY = 6;
constexpr std::uint32_t UNFUSED_DRAIN_SLOTS = 6;

constexpr std::uint32_t unfused_sequence_word(const std::uint32_t seq) {
    if (seq == UNFUSED_STORE_ONLY) {
        return unit_byte(SELECT_STORE, UNFUSED_STORE_ONLY_DELAY) << 24;
    }
    return (unit_byte(SELECT_STORE, SWAP_STORE_DELAY) << 24) |
           unit_byte(SELECT_TEMPLATE0 + seq, 0 /*delay*/, LOADED_LREG_AS_VB);
}

// MACRO_CTRL: the stores take their load's format [7:4]; the Simple and Store units count their delays in issued SFPU
// instructions [11:8], so a bubble in the stream cannot move a store ahead of its swap.
constexpr std::uint32_t CTRL_WORD = 0x9F0;

// Shadow of the SFPLOADMACRO layout last programmed by _topk_xl_init_ / _topk_xl_reinit_macros_.
// _topk_xl_init_ always reprograms unconditionally (for callers returning from an unrelated SFPLOADMACRO user);
// _topk_xl_reinit_macros_ skips reprogramming when the requested layout is already active.
enum class Mode : std::uint8_t {
    NONE = 0,
    FUSED = 1,
    UNFUSED = 2,
};

// Per-Neo shadow (SFPLOADMACRO SEQ/INSTR registers are private to each Neo).
#ifdef ENV_LLK_INFRA
inline Mode programmed_mode = Mode::NONE;
#else
inline thread_local Mode programmed_mode = Mode::NONE;
#endif

// Stamp macro sequence (SEQ0 + INSTR4): SFPCAST(SM32_TO_2SC) on Simple at delay 1 -> staging register,
// SELECT_STORE from staging register at delay 2. Lets stamp_block overlap all 4 casts and all 4 stores with
// loads and ORs (13 cycles/block instead of 20).
constexpr std::uint32_t LOADMACRO_STG = 0x40;
constexpr std::uint32_t STAMP_SEQ0_WORD = (unit_byte(SELECT_STORE, 2 /*delay*/, LOADMACRO_STG) << 24) |
                                          unit_byte(SELECT_TEMPLATE0, 1 /*delay*/, LOADMACRO_STG);

}  // namespace macro

// Restore MACRO_SEQ0 and INSTR4 after stamp() temporarily reuses SEQ0 for SFPLOADMACRO.
inline void restore_macro_seq0_if_active() {
    if constexpr (STEP_GROUP_MACROS) {
        if (macro::programmed_mode == macro::Mode::FUSED) {
            TTI_SFPLOADI(p_sfpu::LREG0, sfpi::SFPLOADI_MOD0_LOWER, macro::sequence_word(0) & 0xFFFF);
            TTI_SFPLOADI(p_sfpu::LREG0, sfpi::SFPLOADI_MOD0_UPPER, macro::sequence_word(0) >> 16);
            TTI_SFPSWAP(swap_imm12<Fused::Yes>(), p_sfpu::LREG0, p_sfpu::MACRO_CAPTURE_INSTR4, p_sfpswap::ALL_ROWS_MAX);
            TTI_SFPCONFIG(0 /*imm16_math*/, p_sfpconfig::MACRO_SEQ0, SFPCFG_FROM_LREG0);
            return;
        }
    }
    if (macro::programmed_mode == macro::Mode::UNFUSED) {
        TTI_SFPLOADI(p_sfpu::LREG0, sfpi::SFPLOADI_MOD0_LOWER, macro::unfused_sequence_word(0) & 0xFFFF);
        TTI_SFPLOADI(p_sfpu::LREG0, sfpi::SFPLOADI_MOD0_UPPER, macro::unfused_sequence_word(0) >> 16);
        TTI_SFPSWAP(swap_imm12<Fused::No>(), p_sfpu::LREG0, p_sfpu::MACRO_CAPTURE_INSTR4, p_sfpswap::ALL_ROWS_MAX);
        TTI_SFPCONFIG(0 /*imm16_math*/, p_sfpconfig::MACRO_SEQ0, SFPCFG_FROM_LREG0);
    }
}

// Program the fused step-group macros (and template 3 for fused merge). Clobbers LREG0.
// Interleaves template captures between SFPLOADI(LREG0) and SFPCONFIG(MACRO_SEQ*) to separate
// writing LREG0 from SFPCONFIG reading LREG0 with zero SFPNOPs.
template <bool TRAILING_NOPS = true>
inline TOPK_XL_NOINLINE void configure_step_group_macros() {
    set_sfpu_ctrl<sort_sfpu_ctrl<Fused::Yes>()>();  // template capture needs the backdoor load enabled
    // Template m: SWAP(VC = LREG m, VD = the macro's LREG4+m); a VD of 12 + m captures it instead of running it.
    TTI_SFPLOADI(p_sfpu::LREG0, sfpi::SFPLOADI_MOD0_LOWER, macro::sequence_word(0) & 0xFFFF);
    TTI_SFPLOADI(p_sfpu::LREG0, sfpi::SFPLOADI_MOD0_UPPER, macro::sequence_word(0) >> 16);
    TTI_SFPSWAP(swap_imm12<Fused::Yes>(), p_sfpu::LREG0, p_sfpu::MACRO_CAPTURE_INSTR4, p_sfpswap::ALL_ROWS_MAX);
    TTI_SFPCONFIG(0 /*imm16_math*/, p_sfpconfig::MACRO_SEQ0, SFPCFG_FROM_LREG0);

    TTI_SFPLOADI(p_sfpu::LREG0, sfpi::SFPLOADI_MOD0_LOWER, macro::sequence_word(1) & 0xFFFF);
    TTI_SFPLOADI(p_sfpu::LREG0, sfpi::SFPLOADI_MOD0_UPPER, macro::sequence_word(1) >> 16);
    TTI_SFPSWAP(swap_imm12<Fused::Yes>(), p_sfpu::LREG1, p_sfpu::MACRO_CAPTURE_INSTR5, p_sfpswap::ALL_ROWS_MAX);
    TTI_SFPCONFIG(0 /*imm16_math*/, p_sfpconfig::MACRO_SEQ1, SFPCFG_FROM_LREG0);

    TTI_SFPLOADI(p_sfpu::LREG0, sfpi::SFPLOADI_MOD0_LOWER, macro::sequence_word(2) & 0xFFFF);
    TTI_SFPLOADI(p_sfpu::LREG0, sfpi::SFPLOADI_MOD0_UPPER, macro::sequence_word(2) >> 16);
    TTI_SFPSWAP(swap_imm12<Fused::Yes>(), p_sfpu::LREG2, p_sfpu::MACRO_CAPTURE_INSTR6, p_sfpswap::ALL_ROWS_MAX);
    TTI_SFPCONFIG(0 /*imm16_math*/, p_sfpconfig::MACRO_SEQ2, SFPCFG_FROM_LREG0);

    TTI_SFPLOADI(p_sfpu::LREG0, sfpi::SFPLOADI_MOD0_LOWER, macro::sequence_word(3) & 0xFFFF);
    TTI_SFPLOADI(p_sfpu::LREG0, sfpi::SFPLOADI_MOD0_UPPER, macro::sequence_word(3) >> 16);
    TTI_SFPSWAP(swap_imm12<Fused::Yes>(), p_sfpu::LREG3, p_sfpu::MACRO_CAPTURE_INSTR7, p_sfpswap::ALL_ROWS_MAX);
    TTI_SFPCONFIG(0 /*imm16_math*/, p_sfpconfig::MACRO_SEQ3, SFPCFG_FROM_LREG0);

    TTI_SFPCONFIG(macro::CTRL_WORD, p_sfpconfig::MACRO_CTRL, SFPCFG_IMM16);
    if constexpr (TRAILING_NOPS) {
        // An SFPLOADMACRO issued right after the last SFPCONFIG could read the old sequence or control word.
        TTI_SFPNOP(0 /*srcs_wr_done*/, 0 /*srcs_rd_done*/, 0 /*dest_done*/);
        TTI_SFPNOP(0 /*srcs_wr_done*/, 0 /*srcs_rd_done*/, 0 /*dest_done*/);
    }
}

// Program the unfused step-group macros (FP32 compare, index tracking enabled at run time via SFPU_CTRL). Clobbers
// LREG0.
inline TOPK_XL_NOINLINE void configure_unfused_step_group_macros() {
    set_sfpu_ctrl<0>();  // template capture needs the backdoor load enabled
    TTI_SFPLOADI(p_sfpu::LREG0, sfpi::SFPLOADI_MOD0_LOWER, macro::unfused_sequence_word(0) & 0xFFFF);
    TTI_SFPLOADI(p_sfpu::LREG0, sfpi::SFPLOADI_MOD0_UPPER, macro::unfused_sequence_word(0) >> 16);
    TTI_SFPSWAP(swap_imm12<Fused::No>(), p_sfpu::LREG0, p_sfpu::MACRO_CAPTURE_INSTR4, p_sfpswap::ALL_ROWS_MAX);
    TTI_SFPCONFIG(0 /*imm16_math*/, p_sfpconfig::MACRO_SEQ0, SFPCFG_FROM_LREG0);

    TTI_SFPLOADI(p_sfpu::LREG0, sfpi::SFPLOADI_MOD0_LOWER, macro::unfused_sequence_word(1) & 0xFFFF);
    TTI_SFPLOADI(p_sfpu::LREG0, sfpi::SFPLOADI_MOD0_UPPER, macro::unfused_sequence_word(1) >> 16);
    TTI_SFPSWAP(swap_imm12<Fused::No>(), p_sfpu::LREG1, p_sfpu::MACRO_CAPTURE_INSTR5, p_sfpswap::ALL_ROWS_MAX);
    TTI_SFPCONFIG(0 /*imm16_math*/, p_sfpconfig::MACRO_SEQ1, SFPCFG_FROM_LREG0);

    load_config32<
        p_sfpconfig::MACRO_SEQ2,
        (macro::unfused_sequence_word(2) >> 16),
        (macro::unfused_sequence_word(2) & 0xFFFF)>();
    TTI_SFPCONFIG(macro::CTRL_WORD, p_sfpconfig::MACRO_CTRL, SFPCFG_IMM16);
    TTI_SFPNOP(0 /*srcs_wr_done*/, 0 /*srcs_rd_done*/, 0 /*dest_done*/);
    TTI_SFPNOP(0 /*srcs_wr_done*/, 0 /*srcs_rd_done*/, 0 /*dest_done*/);
}

// SFPLOADMACRO takes the row address [10:1] and the LREG index bit 2 in bit 0.
template <
    std::uint32_t SEQ,
    std::uint32_t LREG,
    std::uint32_t ROW,
    std::uint32_t ADDR_MOD = ADDR_MOD_7,
    std::uint32_t MODE = p_sfpu::sfpmem::INT32>
inline void macro_load() {
    static_assert(ROW % 2 == 0, "macro loads address even rows");
    TTI_SFPLOADMACRO(SEQ, LREG & 3 /*lreg_ind_lo*/, MODE, ADDR_MOD, 0 /*done*/, ROW >> 1, LREG >> 2);
}

template <std::uint32_t SLOTS>
inline void drain_macros() {
#pragma GCC unroll 6
    for (std::uint32_t slot = 0; slot < SLOTS; slot++) {
        TTI_SFPNOP(0 /*srcs_wr_done*/, 0 /*srcs_rd_done*/, 0 /*dest_done*/);
    }
}

// fused_step_group<G, ADV>, all eight stores scheduled by the loads; see the table above. Direction is controlled by
// the caller via SFPU_CTRL_SWAP_INVERT.
template <std::uint32_t G, std::uint32_t ADV>
inline void macro_step_group() {
    constexpr std::uint32_t last_addr_mod = ADV == SORT_ADDR_MOD6_INC ? ADDR_MOD_6 : ADDR_MOD_7;
    macro_load<macro::STORE_ONLY, p_sfpu::LREG0, 0>();
    macro_load<0, p_sfpu::LREG4, G + 0>();
    macro_load<macro::STORE_ONLY, p_sfpu::LREG1, 4>();
    macro_load<1, p_sfpu::LREG5, G + 4>();
    macro_load<macro::STORE_ONLY, p_sfpu::LREG2, 8>();
    macro_load<2, p_sfpu::LREG6, G + 8>();
    macro_load<macro::STORE_ONLY, p_sfpu::LREG3, 12>();
    macro_load<macro::STORE_ONLY, p_sfpu::LREG7, G + 12, last_addr_mod>();
    TTI_SFPSWAP(swap_imm12<Fused::Yes>(), p_sfpu::LREG3, p_sfpu::LREG7, p_sfpswap::ALL_ROWS_MAX);
    if constexpr (ADV != 0 && ADV != SORT_ADDR_MOD6_INC) {
        TTI_INCRWC(0 /*rwc_cr*/, 0 /*rwc_a*/, 0 /*rwc_b*/, ADV);
    }
}

// Descending fused merge group: stores only the winning half (near, LREG4-7) with SFPU_CTRL_SWAP_INVERT enabled and
// SEQ3 set to MERGE_SEQ3_WORD. Assumes ADDR_MOD_6 == FACE_INC.
template <std::uint32_t DISTANCE>
inline void macro_merge_step_group() {
    TTI_SFPLOAD(p_sfpu::LREG0, p_sfpu::sfpmem::INT32, ADDR_MOD_7, 0 /*done*/, DISTANCE + 0 /*dest_reg_addr*/);
    macro_load<0, p_sfpu::LREG4, 0>();
    TTI_SFPLOAD(p_sfpu::LREG1, p_sfpu::sfpmem::INT32, ADDR_MOD_7, 0 /*done*/, DISTANCE + 4 /*dest_reg_addr*/);
    macro_load<1, p_sfpu::LREG5, 4>();
    TTI_SFPLOAD(p_sfpu::LREG2, p_sfpu::sfpmem::INT32, ADDR_MOD_7, 0 /*done*/, DISTANCE + 8 /*dest_reg_addr*/);
    macro_load<2, p_sfpu::LREG6, 8>();
    TTI_SFPLOAD(p_sfpu::LREG3, p_sfpu::sfpmem::INT32, ADDR_MOD_7, 0 /*done*/, DISTANCE + 12 /*dest_reg_addr*/);
    macro_load<3, p_sfpu::LREG7, 12, ADDR_MOD_6>();
}

// Unfused step group, all 8 stores scheduled by the loads; expects ADDR_MOD_6 == FOLD.
// Direction is controlled via SFPU_CTRL_SWAP_INVERT by caller.
template <std::uint32_t IDX, std::uint32_t G, std::uint32_t ADV, std::uint32_t FOLD = HALF_FACE_INC>
inline void unfused_macro_step_group() {
    constexpr std::uint32_t near = 0;
    constexpr std::uint32_t far = G;
    constexpr std::uint32_t last_addr_mod = ADV == FOLD ? ADDR_MOD_6 : ADDR_MOD_7;
    macro_load<macro::UNFUSED_STORE_ONLY, p_sfpu::LREG4, IDX + near + 0, ADDR_MOD_7, p_sfpu::sfpmem::INT32>();
    macro_load<macro::UNFUSED_STORE_ONLY, p_sfpu::LREG6, IDX + far + 0, ADDR_MOD_7, p_sfpu::sfpmem::INT32>();
    macro_load<macro::UNFUSED_STORE_ONLY, p_sfpu::LREG0, near + 0, ADDR_MOD_7, p_sfpu::sfpmem::FP32>();
    macro_load<0, p_sfpu::LREG2, far + 0, ADDR_MOD_7, p_sfpu::sfpmem::FP32>();
    macro_load<macro::UNFUSED_STORE_ONLY, p_sfpu::LREG5, IDX + near + 4, ADDR_MOD_7, p_sfpu::sfpmem::INT32>();
    macro_load<macro::UNFUSED_STORE_ONLY, p_sfpu::LREG7, IDX + far + 4, ADDR_MOD_7, p_sfpu::sfpmem::INT32>();
    macro_load<macro::UNFUSED_STORE_ONLY, p_sfpu::LREG1, near + 4, ADDR_MOD_7, p_sfpu::sfpmem::FP32>();
    macro_load<1, p_sfpu::LREG3, far + 4, last_addr_mod, p_sfpu::sfpmem::FP32>();
    if constexpr (ADV != 0 && ADV != FOLD) {
        TTI_INCRWC(0 /*rwc_cr*/, 0 /*rwc_a*/, 0 /*rwc_b*/, ADV);
    }
}

// Unfused step-group cascade over both Dest columns (direction controlled via SFPU_CTRL_SWAP_INVERT by caller).
// Expects ADDR_MOD_6 == HALF_FACE_INC and SFPU_CTRL_INDEX_TRACKING enabled.
template <std::uint32_t IDX, std::uint32_t G>
inline void unfused_macro_step_groups_columns(const std::uint32_t groups) {
    constexpr std::uint32_t bodies_per_group = G / HALF_FACE_INC;
    for (std::uint32_t col = 0; col < 2; col++) {
        reset_dest_rwc(col * ODD_COLUMN_RWC);
#pragma GCC unroll 1
        for (std::uint32_t g = 0; g < groups; g++) {
            if constexpr (bodies_per_group == 2) {
                unfused_macro_step_group<IDX, G, HALF_FACE_INC, HALF_FACE_INC>();
                unfused_macro_step_group<IDX, G, G + HALF_FACE_INC, HALF_FACE_INC>();
            } else {
#pragma GCC unroll 1
                for (std::uint32_t b = 0; b < bodies_per_group - 1; b++) {
                    unfused_macro_step_group<IDX, G, HALF_FACE_INC, HALF_FACE_INC>();
                }
                unfused_macro_step_group<IDX, G, G + HALF_FACE_INC, HALF_FACE_INC>();
            }
        }
    }
}

// `count` fused step groups (direction controlled via SFPU_CTRL_SWAP_INVERT by caller), each ADV rows after the last;
// needs configure_step_group_macros. Pending stores (slots +0..+3) drain cleanly into a following macro_step_group or
// len32_macro_rows on disjoint rows.
template <std::uint32_t G, std::uint32_t ADV>
inline void macro_step_groups(const std::uint32_t count) {
#pragma GCC unroll 1
    for (std::uint32_t i = 0; i < count; i++) {
        macro_step_group<G, ADV>();
    }
}

// `pairs` x (the stride-32 group advancing one face, then the one advancing three), as fused_step_group pairs.
// Direction is controlled via SFPU_CTRL_SWAP_INVERT by caller.
// Pending stores (slots +0..+3) drain cleanly into a following step_group_pairs or len32_macro_rows on disjoint rows.
template <bool MACROS>
inline void step_group_pairs(const std::uint32_t pairs) {
    if constexpr (MACROS) {
#pragma GCC unroll 1
        for (std::uint32_t i = 0; i < pairs; i++) {
            macro_step_group<TWO_FACE_INC, FACE_INC>();
            macro_step_group<TWO_FACE_INC, THREE_FACE_INC>();
        }
    } else {
        for (std::uint32_t i = 0; i < pairs; i++) {
            fused_step_group<TWO_FACE_INC, FACE_INC>(false /*dir*/);
            fused_step_group<TWO_FACE_INC, THREE_FACE_INC>(false /*dir*/);
        }
    }
}

// `count` stride-16 W32 layers on row groups GROUP_OFFSET apart, each advancing ADVANCE: window_sort_rows<THIRTY_TWO,
// SIXTEEN, SIXTEEN>, through the macros when MACROS. Direction is controlled via SFPU_CTRL_SWAP_INVERT by caller.
template <bool MACROS, GroupOffset GROUP_OFFSET, DstAdvance ADVANCE>
inline void sort_len_k_rows(const std::uint32_t count) {
    if constexpr (MACROS) {
        macro_step_groups<static_cast<std::uint32_t>(GROUP_OFFSET), static_cast<std::uint32_t>(ADVANCE)>(count);
    } else {
        window_sort_rows<WindowSize::THIRTY_TWO, Stride::SIXTEEN, Stride::SIXTEEN, GROUP_OFFSET, ADVANCE, Fused::Yes>(
            count, false /*dir*/);
    }
}

// Record the 26-slot len32_macro_body (9 load+macro+swap + 9 W32 half + 8 stores) into Replay Bank 0 so both
// len32_macro_rows and sort_32_rows_inline stream W32 halves from replay at 1 TTI/cycle with zero I-cache misses.
inline TOPK_XL_NOINLINE void record_len32_macro_replay() {
    load_replay_buf<0, LEN32_REPLAY_TOTAL>([] {
        // Slots 0..8: loads + macro_load<0..2> + SFPSWAP(3, 7)
        TTI_SFPLOAD(p_sfpu::LREG0, p_sfpu::sfpmem::INT32, ADDR_MOD_7, 0 /*done*/, 0 /*dest_reg_addr*/);
        macro_load<0, p_sfpu::LREG4, FACE_INC + 0>();
        TTI_SFPLOAD(p_sfpu::LREG1, p_sfpu::sfpmem::INT32, ADDR_MOD_7, 0 /*done*/, 4 /*dest_reg_addr*/);
        macro_load<1, p_sfpu::LREG5, FACE_INC + 4>();
        TTI_SFPLOAD(p_sfpu::LREG2, p_sfpu::sfpmem::INT32, ADDR_MOD_7, 0 /*done*/, 8 /*dest_reg_addr*/);
        macro_load<2, p_sfpu::LREG6, FACE_INC + 8>();
        TTI_SFPLOAD(p_sfpu::LREG3, p_sfpu::sfpmem::INT32, ADDR_MOD_7, 0 /*done*/, 12 /*dest_reg_addr*/);
        TTI_SFPLOAD(p_sfpu::LREG7, p_sfpu::sfpmem::INT32, ADDR_MOD_7, 0 /*done*/, FACE_INC + 12 /*dest_reg_addr*/);
        TTI_SFPSWAP(swap_imm12<Fused::Yes>(), p_sfpu::LREG3, p_sfpu::LREG7, p_sfpswap::ALL_ROWS_MAX);

        // Slots 9..17: W32 Stride::EIGHT -> FOUR + SFPTRANSP (shared with sort_32_rows_inline)
        window_sort<WindowSize::THIRTY_TWO, Stride::EIGHT, Stride::FOUR, Order::DESCENDING>();
        TTI_SFPTRANSP;

        // Slots 18..25: store low face (0..12), then high face (16..28), folding both +16 advances into ADDR_MOD_6.
        TTI_SFPSTORE(p_sfpu::LREG0, p_sfpu::sfpmem::INT32, ADDR_MOD_7, 0 /*done*/, 0 /*dest_reg_addr*/);
        TTI_SFPSTORE(p_sfpu::LREG1, p_sfpu::sfpmem::INT32, ADDR_MOD_7, 0 /*done*/, 4 /*dest_reg_addr*/);
        TTI_SFPSTORE(p_sfpu::LREG2, p_sfpu::sfpmem::INT32, ADDR_MOD_7, 0 /*done*/, 8 /*dest_reg_addr*/);
        TTI_SFPSTORE(p_sfpu::LREG3, p_sfpu::sfpmem::INT32, ADDR_MOD_7, 0 /*done*/, 12 /*dest_reg_addr*/);
        TTI_SFPSTORE(
            p_sfpu::LREG4, p_sfpu::sfpmem::INT32, ADDR_MOD_6, 0 /*done*/, FACE_INC /*dest_reg_addr*/);  // +16 -> high
        TTI_SFPSTORE(p_sfpu::LREG5, p_sfpu::sfpmem::INT32, ADDR_MOD_7, 0 /*done*/, 4 /*dest_reg_addr*/);
        TTI_SFPSTORE(p_sfpu::LREG6, p_sfpu::sfpmem::INT32, ADDR_MOD_7, 0 /*done*/, 8 /*dest_reg_addr*/);
        TTI_SFPSTORE(p_sfpu::LREG7, p_sfpu::sfpmem::INT32, ADDR_MOD_6, 0 /*done*/, 12 /*dest_reg_addr*/);  // +16 -> +32
    });
    len32_replay_ready = true;
}

// Fused W32 Stride::SIXTEEN -> Stride::ONE body using the already-programmed step-group macros (SEQ0-2, INSTR4-6) and
// Bank-0 replay recorded by record_len32_macro_replay(): 2 REPLAY instructions expand all 35 TTIs at 1 TTI/cycle.
// Direction is controlled via SFPU_CTRL_SWAP_INVERT by caller.
template <std::uint32_t ADV>
inline void len32_macro_body() {
    static_assert(ADV == TWO_FACE_INC, "len32_macro_body folds TWO_FACE_INC via two ADDR_MOD_6 (+16) stores");
    replay<0, LEN32_LOAD_SWAP_LEN + LEN32_W32_HALF_LEN>();
    replay<LEN32_W32_HALF_SLOT, LEN32_W32_HALF_LEN + LEN32_STORE_LEN>();
}

inline TOPK_XL_NOINLINE void len32_macro_rows(const std::uint32_t count) {
#pragma GCC unroll 1
    for (std::uint32_t i = 0; i < count; i++) {
        len32_macro_body<TWO_FACE_INC>();
    }
}

// Transposed column-pair len16 (W32, Stride::EIGHT -> ONE, LaneFlip = 0): reprogram only INSTR6 (LREG4), handle
// ascending via SFPU_CTRL_SWAP_INVERT, overlap swaps (0,2), (1,3), (4,6) with loads via SEQ0-2, then restore INSTR6.
inline TOPK_XL_NOINLINE void len16_column_pair_macro_rows(const std::uint32_t faces, const bool dir) {
    TTI_SFPSWAP(swap_imm12<Fused::Yes>(), p_sfpu::LREG4, p_sfpu::MACRO_CAPTURE_INSTR6, p_sfpswap::ALL_ROWS_MAX);
    if (dir) {
        set_sfpu_ctrl<SFPU_CTRL_SWAP_INVERT>();
    }

#pragma GCC unroll 1
    for (std::uint32_t f = 0; f < faces; f++) {
        TTI_SFPLOAD(p_sfpu::LREG0, p_sfpu::sfpmem::INT32, ADDR_MOD_7, 0 /*done*/, 0 /*dest_reg_addr*/);
        macro_load<0, p_sfpu::LREG2, 8>();
        TTI_SFPLOAD(p_sfpu::LREG1, p_sfpu::sfpmem::INT32, ADDR_MOD_7, 0 /*done*/, 4 /*dest_reg_addr*/);
        macro_load<1, p_sfpu::LREG3, 12>();
        TTI_SFPLOAD(
            p_sfpu::LREG4, p_sfpu::sfpmem::INT32, ADDR_MOD_7, 0 /*done*/, EIGHTH_FACE_INC + 0 /*dest_reg_addr*/);
        macro_load<2, p_sfpu::LREG6, EIGHTH_FACE_INC + 8>();
        TTI_SFPLOAD(
            p_sfpu::LREG5, p_sfpu::sfpmem::INT32, ADDR_MOD_7, 0 /*done*/, EIGHTH_FACE_INC + 4 /*dest_reg_addr*/);
        TTI_SFPLOAD(
            p_sfpu::LREG7, p_sfpu::sfpmem::INT32, ADDR_MOD_7, 0 /*done*/, EIGHTH_FACE_INC + 12 /*dest_reg_addr*/);
        TTI_SFPSWAP(swap_imm12<Fused::Yes>(), p_sfpu::LREG5, p_sfpu::LREG7, p_sfpswap::ALL_ROWS_MAX);

        // W32 Stride::FOUR -> ONE (4 swaps + SFPTRANSP + 8 swaps + SFPTRANSP) is identical to Bank-0 slots
        // [LEN32_W32_STRIDE4_SLOT .. +LEN32_W32_STRIDE4_LEN) followed by [LEN32_W32_HALF_SLOT .. +LEN32_W32_HALF_LEN)
        // recorded by record_len32_macro_replay.
        replay<LEN32_W32_STRIDE4_SLOT, LEN32_W32_STRIDE4_LEN>();
        replay<LEN32_W32_HALF_SLOT, LEN32_W32_HALF_LEN>();
        store16_rows_x2<EIGHTH_FACE_INC, FACE_INC>();
    }

    if (dir) {
        set_sfpu_ctrl<0>();
    }
    TTI_SFPSWAP(swap_imm12<Fused::Yes>(), p_sfpu::LREG2, p_sfpu::MACRO_CAPTURE_INSTR6, p_sfpswap::ALL_ROWS_MAX);
}

// Transposed column-pair len8 (W8, Stride::FOUR -> ONE, LaneFlip = 0): reprogram INSTR5 (LREG3) and INSTR6 (LREG4),
// handle ascending via SFPU_CTRL_SWAP_INVERT, overlap swaps (0,1), (3,2), (4,5) with loads via SEQ0-2, then restore.
inline TOPK_XL_NOINLINE void len8_column_pair_macro_rows(const std::uint32_t faces, const bool dir) {
    TTI_SFPSWAP(swap_imm12<Fused::Yes>(), p_sfpu::LREG3, p_sfpu::MACRO_CAPTURE_INSTR5, p_sfpswap::ALL_ROWS_MAX);
    TTI_SFPSWAP(swap_imm12<Fused::Yes>(), p_sfpu::LREG4, p_sfpu::MACRO_CAPTURE_INSTR6, p_sfpswap::ALL_ROWS_MAX);
    if (dir) {
        set_sfpu_ctrl<SFPU_CTRL_SWAP_INVERT>();
    }

#pragma GCC unroll 1
    for (std::uint32_t f = 0; f < faces; f++) {
        TTI_SFPLOAD(p_sfpu::LREG0, p_sfpu::sfpmem::INT32, ADDR_MOD_7, 0 /*done*/, 0 /*dest_reg_addr*/);
        macro_load<0, p_sfpu::LREG1, 4>();
        TTI_SFPLOAD(p_sfpu::LREG3, p_sfpu::sfpmem::INT32, ADDR_MOD_7, 0 /*done*/, 12 /*dest_reg_addr*/);
        macro_load<1, p_sfpu::LREG2, 8>();
        TTI_SFPLOAD(
            p_sfpu::LREG4, p_sfpu::sfpmem::INT32, ADDR_MOD_7, 0 /*done*/, EIGHTH_FACE_INC + 0 /*dest_reg_addr*/);
        macro_load<2, p_sfpu::LREG5, EIGHTH_FACE_INC + 4>();
        TTI_SFPLOAD(
            p_sfpu::LREG7, p_sfpu::sfpmem::INT32, ADDR_MOD_7, 0 /*done*/, EIGHTH_FACE_INC + 12 /*dest_reg_addr*/);
        TTI_SFPLOAD(
            p_sfpu::LREG6, p_sfpu::sfpmem::INT32, ADDR_MOD_7, 0 /*done*/, EIGHTH_FACE_INC + 8 /*dest_reg_addr*/);
        TTI_SFPSWAP(swap_imm12<Fused::Yes>(), p_sfpu::LREG7, p_sfpu::LREG6, p_sfpswap::ALL_ROWS_MAX);

        window_sort<WindowSize::EIGHT, Stride::TWO, Stride::ONE, Order::DESCENDING>();
        store16_rows_x2<EIGHTH_FACE_INC, FACE_INC>();
    }

    if (dir) {
        set_sfpu_ctrl<0>();
    }
    TTI_SFPSWAP(swap_imm12<Fused::Yes>(), p_sfpu::LREG1, p_sfpu::MACRO_CAPTURE_INSTR5, p_sfpswap::ALL_ROWS_MAX);
    TTI_SFPSWAP(swap_imm12<Fused::Yes>(), p_sfpu::LREG2, p_sfpu::MACRO_CAPTURE_INSTR6, p_sfpswap::ALL_ROWS_MAX);
}

// Unfused W32 Stride::EIGHT -> ONE over both Dest columns using the already-programmed unfused SEQ0 macro
// (SWAP(0, 2; 4, 6)) to hide the first swap behind the remaining 4 loads. Caller sets SFPU_CTRL_INDEX_TRACKING
// (plus SFPU_CTRL_SWAP_INVERT when ascending) and ADDR_MOD_6 == FACE_INC.
template <std::uint32_t IDX, ReplayMode MODE = ReplayMode::RECORD>
inline TOPK_XL_NOINLINE void unfused_len16_macro_rows_columns(const std::uint32_t faces) {
    constexpr std::uint32_t body_len =
        8 /*loads (incl. macro_load<0>)*/ + 1 /*SWAP(1,3)*/ +
        window_sort_len<WindowSize::THIRTY_TWO, Stride::FOUR, Stride::ONE, Transposes::BOTH, Fused::No>() +
        store8_rows_x2_unfused_len<FACE_INC>();
    static_assert(body_len <= REPLAY_BANK_DEPTH, "unfused len16 body must fit the 32-slot replay bank");
    if constexpr (MODE == ReplayMode::RECORD) {
        len32_replay_ready = false;
        load_replay_buf<0, body_len>([] {
            TTI_SFPLOAD(p_sfpu::LREG4, p_sfpu::sfpmem::INT32, ADDR_MOD_7, 0 /*done*/, IDX + 0 /*dest_reg_addr*/);
            TTI_SFPLOAD(p_sfpu::LREG6, p_sfpu::sfpmem::INT32, ADDR_MOD_7, 0 /*done*/, IDX + 8 /*dest_reg_addr*/);
            TTI_SFPLOAD(p_sfpu::LREG0, p_sfpu::sfpmem::FP32, ADDR_MOD_7, 0 /*done*/, 0 /*dest_reg_addr*/);
            macro_load<0, p_sfpu::LREG2, 8, ADDR_MOD_7, p_sfpu::sfpmem::FP32>();
            TTI_SFPLOAD(p_sfpu::LREG5, p_sfpu::sfpmem::INT32, ADDR_MOD_7, 0 /*done*/, IDX + 4 /*dest_reg_addr*/);
            TTI_SFPLOAD(p_sfpu::LREG7, p_sfpu::sfpmem::INT32, ADDR_MOD_7, 0 /*done*/, IDX + 12 /*dest_reg_addr*/);
            TTI_SFPLOAD(p_sfpu::LREG1, p_sfpu::sfpmem::FP32, ADDR_MOD_7, 0 /*done*/, 4 /*dest_reg_addr*/);
            TTI_SFPLOAD(p_sfpu::LREG3, p_sfpu::sfpmem::FP32, ADDR_MOD_7, 0 /*done*/, 12 /*dest_reg_addr*/);
            TTI_SFPSWAP(swap_imm12<Fused::No>(), p_sfpu::LREG1, p_sfpu::LREG3, p_sfpswap::ALL_ROWS_MAX);

            window_sort<
                WindowSize::THIRTY_TWO,
                Stride::FOUR,
                Stride::ONE,
                Order::DESCENDING,
                Transposes::BOTH,
                Fused::No>();
            store8_rows_x2_unfused<IDX, HALF_FACE_INC, FACE_INC>();
        });
    }
    for (std::uint32_t col = 0; col < 2; col++) {
        reset_dest_rwc(col * ODD_COLUMN_RWC);
        for (std::uint32_t f = 0; f < faces; f++) {
            replay<0, body_len>();
        }
    }
    set_dest_rwc<0>();
}

// =============================================================================
//  Dest face transpose (FPU MOVD2B / MOVB2D)
// =============================================================================

// Transpose two consecutive 32-bit faces at Dest RWC and Dest RWC + 16 through SrcB (face 0 in SrcB rows 0..31,
// face 1 in SrcB rows 32..63), stepping Dest RWC by 32 via ADDR_MOD_6 (+16 twice, zero INCRWC).
inline void face_transpose_32b_pair() {
    // Face 0 (Dest RWC + 0..15) -> SrcB 0..31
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
    // Face 1 (Dest RWC + 16..31) -> SrcB 32..63
#pragma GCC unroll 4
    for (const auto row : ckernel::math::fpu_row_offsets<ckernel::FACE_R_DIM>()) {
        TTI_MOVD2B(
            p_mov::DEST_NORM,
            2 * ckernel::FACE_R_DIM + row /*src*/,
            ADDR_MOD_7,
            ckernel::math::FPU_MOV_ROWS,
            p_movd2b::TRANSPOSE_ON,
            ckernel::FACE_R_DIM + row);
    }
#pragma GCC unroll 4
    for (const auto row : ckernel::math::fpu_row_offsets<ckernel::FACE_R_DIM>()) {
        TTI_MOVD2B(
            p_mov::DEST_32B_LOW,
            3 * ckernel::FACE_R_DIM + row /*src*/,
            ADDR_MOD_7,
            ckernel::math::FPU_MOV_ROWS,
            p_movd2b::TRANSPOSE_ON,
            ckernel::FACE_R_DIM + row);
    }
    // SrcB 0..31 -> Face 0; last move steps Dest RWC by +16 via ADDR_MOD_6.
#pragma GCC unroll 4
    for (const auto row : ckernel::math::fpu_row_offsets<ckernel::FACE_R_DIM>()) {
        TTI_MOVB2D(p_mov::DEST_NORM, row, ADDR_MOD_7, ckernel::math::FPU_MOV_ROWS, p_movb2d::BCAST_OFF, row);
    }
#pragma GCC unroll 4
    for (const auto row : ckernel::math::fpu_row_offsets<ckernel::FACE_R_DIM>()) {
        const std::uint8_t addr_mod =
            (row + ckernel::math::ELTWISE_MATH_ROWS == ckernel::FACE_R_DIM) ? ADDR_MOD_6 : ADDR_MOD_7;
        TTI_MOVB2D(
            p_mov::DEST_32B_LOW,
            ckernel::FACE_R_DIM + row /*src*/,
            addr_mod,
            ckernel::math::FPU_MOV_ROWS,
            p_movb2d::BCAST_OFF,
            row);
    }
    // SrcB 32..63 -> Face 1 (now at Dest RWC); last move steps Dest RWC by +16 via ADDR_MOD_6.
#pragma GCC unroll 4
    for (const auto row : ckernel::math::fpu_row_offsets<ckernel::FACE_R_DIM>()) {
        TTI_MOVB2D(
            p_mov::DEST_NORM,
            2 * ckernel::FACE_R_DIM + row /*src*/,
            ADDR_MOD_7,
            ckernel::math::FPU_MOV_ROWS,
            p_movb2d::BCAST_OFF,
            row);
    }
#pragma GCC unroll 4
    for (const auto row : ckernel::math::fpu_row_offsets<ckernel::FACE_R_DIM>()) {
        const std::uint8_t addr_mod =
            (row + ckernel::math::ELTWISE_MATH_ROWS == ckernel::FACE_R_DIM) ? ADDR_MOD_6 : ADDR_MOD_7;
        TTI_MOVB2D(
            p_mov::DEST_32B_LOW,
            3 * ckernel::FACE_R_DIM + row /*src*/,
            addr_mod,
            ckernel::math::FPU_MOV_ROWS,
            p_movb2d::BCAST_OFF,
            row);
    }
}

inline TOPK_XL_NOINLINE void transpose_face_pairs(const std::uint32_t pairs) {
#pragma GCC unroll 1
    for (std::uint32_t p = 0; p < pairs; p++) {
        face_transpose_32b_pair();
    }
}

// Transpose N value faces (and, unfused, N index faces at IDX) in place, leaving the Dest RWC at 0.
// Assumes ADDR_MOD_6 == FACE_INC (16) and N is even (2, 4 or 8).
template <std::uint32_t N, Fused FUSED, std::uint32_t IDX>
inline void transpose_faces() {
    static_assert(N % 2 == 0, "transpose_faces pairs consecutive faces through SrcB");
    constexpr std::uint32_t pairs = N / 2;
    // A lone pair is issued here: the call overhead of transpose_face_pairs would stall the FPU between the MOVD2B /
    // MOVB2D bursts, and with one pair there is no loop body to share.
    const auto transpose_region = [] {
        if constexpr (pairs == 1) {
            face_transpose_32b_pair();
        } else {
            transpose_face_pairs(pairs);
        }
    };
    // MOVD2B does not wait for SrcB; WAIT_SFPU drains the SFPU stores before the face moves read Dest.
    TTI_STALLWAIT(p_stall::STALL_MATH, p_stall::MATH, p_stall::WAIT_SFPU, p_stall::SRCB_VLD);
    set_dest_rwc<0>();
    transpose_region();
    if constexpr (FUSED == Fused::No) {
        set_dest_rwc<IDX>();
        transpose_region();
    }
    set_dest_rwc<0>();
    TTI_STALLWAIT(
        p_stall::STALL_SFPU,
        0 /*wait_res_idx_2*/,
        0 /*wait_res_idx_1*/,
        p_stall::MATH);  // face moves land before the next SFPLOAD
}

// =============================================================================
//  Fused canonical big block
// =============================================================================

// Stride-64 / stride-32 / stride-16 cascade down one Dest column, starting at that column's RWC base.
// Caller resets Dest RWC afterwards; direction (and any LaneFlip column mask) is programmed in SFPU_CTRL by caller.
template <std::uint32_t RSF>
inline TOPK_XL_NOINLINE void canonical_big_block(const std::uint32_t col_rwc) {
    constexpr bool macros = STEP_GROUP_MACROS;
    if constexpr (RSF >= 4) {
        sort_len_k_rows<macros, GroupOffset::FOUR_FACES, DstAdvance::ONE_FACE>(RSF);
        reset_dest_rwc(col_rwc);
    }
    if constexpr (RSF >= 2) {
        step_group_pairs<macros>(RSF / 2);
        reset_dest_rwc(col_rwc);
        if constexpr (macros) {
            len32_macro_rows(RSF);
        } else {
            window_sort_rows<
                WindowSize::THIRTY_TWO,
                Stride::SIXTEEN,
                Stride::ONE,
                GroupOffset::ONE_FACE,
                DstAdvance::TWO_FACES,
                Fused::Yes,
                IndicesOffset::NONE,
                body_mode<RSF>()>(RSF, false /*dir*/);
        }
    } else if constexpr (macros) {
        len32_macro_body<TWO_FACE_INC>();
    } else {
        load16_rows_x2<FACE_INC>();
        window_sort<WindowSize::THIRTY_TWO, Stride::SIXTEEN, Stride::ONE, Order::DESCENDING>();
        store16_rows_x2_adv_two_faces();
    }
}

// The big block on the even, then the odd Dest columns; leaves the RWC at 0.
// Direction (and any LaneFlip column mask) is programmed in SFPU_CTRL by caller.
template <std::uint32_t RSF>
inline void canonical_big_block_columns() {
    set_dest_rwc<0>();
    if constexpr (RSF == 1 && STEP_GROUP_MACROS) {
        len32_macro_body<TWO_FACE_INC>();
        set_dest_rwc<ODD_COLUMN_RWC>();
        len32_macro_body<TWO_FACE_INC>();
    } else {
        canonical_big_block<RSF>(0);
        set_dest_rwc<ODD_COLUMN_RWC>();
        canonical_big_block<RSF>(ODD_COLUMN_RWC);
    }
    set_dest_rwc<0>();
}

template <std::uint32_t RSF, WindowSize WINDOW, Stride FROM>
inline void sort_transposed_column_pairs(const bool dir) {
    constexpr std::uint32_t faces = 2 * RSF;
    constexpr bool macros = STEP_GROUP_MACROS;
    transpose_faces<faces, Fused::Yes, 0>();
    if constexpr (macros && WINDOW == WindowSize::THIRTY_TWO && FROM == Stride::EIGHT) {
        len16_column_pair_macro_rows(faces, dir);
    } else if constexpr (macros && WINDOW == WindowSize::EIGHT && FROM == Stride::FOUR) {
        len8_column_pair_macro_rows(faces, dir);
    } else {
        // LaneFlip is 0 here, so SFPU_CTRL_SWAP_INVERT handles ascending with one descending body (halving code size).
        if (dir) {
            set_sfpu_ctrl<SFPU_CTRL_SWAP_INVERT>();
        }
        window_sort_rows<
            WINDOW,
            FROM,
            Stride::ONE,
            GroupOffset::ODD_COLUMNS,
            DstAdvance::ONE_FACE,
            Fused::Yes,
            IndicesOffset::NONE,
            body_mode<RSF>()>(faces, false /*dir*/);
        if (dir) {
            set_sfpu_ctrl<0>();
        }
    }
    set_dest_rwc<0>();
    transpose_faces<faces, Fused::Yes, 0>();
}

// Runs of 32, 64 and 128 down each Dest column, then (unless EARLY_EXIT) runs of 256 across even/odd columns.
template <std::uint32_t K, EarlyExit EARLY_EXIT>
inline bool local_sort_head(const bool ascending) {
    constexpr std::uint32_t rsf = Geometry<K>::rsf;
    constexpr bool early_exit = EARLY_EXIT == EarlyExit::Yes;
    constexpr bool flip_per_round = !early_exit || (rsf >> 1) > 1;
    constexpr bool macros = STEP_GROUP_MACROS;
    bool dir = ascending;

    for (std::uint32_t col = 0; col < 2; col++) {
        const std::uint32_t col_rwc = col * ODD_COLUMN_RWC;
        if constexpr (body_mode<rsf>() == ReplayMode::INLINE) {
            sort_32_rows_inline(ascending, dir);
            if constexpr (rsf > 1) {
                dir = !dir;
            }
            for (std::uint32_t i = 1; i < rsf; i++) {
                sort_32_rows_inline(ascending, dir);
                dir = !dir;
            }
        } else {
            // With one block per column (rsf == 1) nothing records between the columns' blocks, so the odd column
            // replays the W8 / W16 / W32 bodies the even column recorded.
            sort_32_rows_replayed(ascending, dir, col == 0 /*record*/);
            if constexpr (rsf > 1) {
                dir = !dir;
            }
            for (std::uint32_t i = 1; i < rsf; i++) {
                sort_32_rows_replayed(ascending, dir, false /*record*/);
                dir = !dir;
            }
        }
        reset_dest_rwc(col_rwc);

        if constexpr (rsf >= 2) {
            for (std::uint32_t i = 0; i < (rsf >> 1); i++) {
                set_swap_invert(dir);
                step_group_pairs<macros>(1);
                if constexpr (flip_per_round) {
                    dir = !dir;
                }
            }
            reset_dest_rwc(col_rwc);

            for (std::uint32_t i = 0; i < (rsf >> 1); i++) {
                set_swap_invert(dir);
                if constexpr (macros) {
                    len32_macro_rows(2 /*iterations*/);
                } else {
                    window_sort_rows<
                        WindowSize::THIRTY_TWO,
                        Stride::SIXTEEN,
                        Stride::ONE,
                        GroupOffset::ONE_FACE,
                        DstAdvance::TWO_FACES,
                        Fused::Yes,
                        IndicesOffset::NONE,
                        body_mode<rsf>()>(2 /*iterations*/, false /*dir*/);
                }
                if constexpr (flip_per_round) {
                    dir = !dir;
                }
            }
            set_sfpu_ctrl<0>();
            reset_dest_rwc(col_rwc);
        }

        if constexpr (rsf >= 4 && !early_exit) {
            set_swap_invert(dir);
            canonical_big_block<rsf>(col_rwc);
            set_sfpu_ctrl<0>();
        }
        reset_dest_rwc(ODD_COLUMN_RWC - col_rwc);  // next column's base; 0 after the odd column
        if constexpr (!early_exit) {
            dir = !dir;
        }
    }

    if constexpr (!early_exit) {
        set_lane_flip<LaneFlip::EVERY_LANE>(dir);
        sort_len_k_rows<macros, GroupOffset::ODD_COLUMNS, DstAdvance::ONE_FACE>(2 * rsf);
        canonical_big_block_columns<rsf>();
        clear_lane_flip();
    }
    return dir;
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

// OR LREG0-3 into the four row groups at +0 / +2 (odd columns) / +16 / +18 (next face), key-encode, store, step.
// With SFPLOADMACRO (SEQ0 = SFPCAST(SM32_TO_2SC) -> STG @delay 1, SELECT_STORE(STG) @delay 2), all 4 casts and all
// 4 stores overlap with the loads, ORs and SFPIADDs (13 cycles/block instead of 20, zero drain NOPs).
template <std::uint32_t ROW_STEP>
inline void stamp_block() {
    if constexpr (STEP_GROUP_MACROS) {
        macro_load<0, p_sfpu::LREG4, 0>();
        TTI_SFPOR(p_sfpu::LREG0, p_sfpu::LREG4);
        macro_load<0, p_sfpu::LREG5, 2>();
        TTI_SFPOR(p_sfpu::LREG1, p_sfpu::LREG5);
        macro_load<0, p_sfpu::LREG6, 16>();
        TTI_SFPOR(p_sfpu::LREG2, p_sfpu::LREG6);
        macro_load<0, p_sfpu::LREG7, 18, ADDR_MOD_6>();  // +4 rows
        TTI_SFPOR(p_sfpu::LREG3, p_sfpu::LREG7);
        TTI_SFPNOP(0 /*srcs_wr_done*/, 0 /*srcs_rd_done*/, 0 /*dest_done*/);          // Simple runs CAST(L7)
        TTI_SFPIADD(ROW_STEP, p_sfpu::LREG0, p_sfpu::LREG0, SFPIADD_MOD1_IMM_NO_CC);  // Store runs STORE(L7)
        TTI_SFPIADD(ROW_STEP, p_sfpu::LREG1, p_sfpu::LREG1, SFPIADD_MOD1_IMM_NO_CC);
        TTI_SFPIADD(ROW_STEP, p_sfpu::LREG2, p_sfpu::LREG2, SFPIADD_MOD1_IMM_NO_CC);
        TTI_SFPIADD(ROW_STEP, p_sfpu::LREG3, p_sfpu::LREG3, SFPIADD_MOD1_IMM_NO_CC);
    } else {
        TTI_SFPLOAD(p_sfpu::LREG4, p_sfpu::sfpmem::INT32, ADDR_MOD_7, 0 /*done*/, 0 /*dest_reg_addr*/);
        TTI_SFPLOAD(p_sfpu::LREG5, p_sfpu::sfpmem::INT32, ADDR_MOD_7, 0 /*done*/, 2 /*dest_reg_addr*/);
        TTI_SFPLOAD(p_sfpu::LREG6, p_sfpu::sfpmem::INT32, ADDR_MOD_7, 0 /*done*/, 16 /*dest_reg_addr*/);
        TTI_SFPLOAD(p_sfpu::LREG7, p_sfpu::sfpmem::INT32, ADDR_MOD_7, 0 /*done*/, 18 /*dest_reg_addr*/);

        TTI_SFPOR(p_sfpu::LREG0, p_sfpu::LREG4);
        TTI_SFPOR(p_sfpu::LREG1, p_sfpu::LREG5);
        TTI_SFPOR(p_sfpu::LREG2, p_sfpu::LREG6);
        TTI_SFPOR(p_sfpu::LREG3, p_sfpu::LREG7);

        // Sign-magnitude [bf16 | u16] -> two's-complement sort key. SM32_TO_2SC maps -0 to 0, so the one word
        // 0x80000000 (-0.0 at coordinate 0 with id 0) decodes as +0.0; its index is kept.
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
}

template <std::uint32_t STEP>
inline void add_to_stamp_lregs() {
    TTI_SFPIADD(STEP, p_sfpu::LREG0, p_sfpu::LREG0, SFPIADD_MOD1_IMM_NO_CC);
    TTI_SFPIADD(STEP, p_sfpu::LREG1, p_sfpu::LREG1, SFPIADD_MOD1_IMM_NO_CC);
    TTI_SFPIADD(STEP, p_sfpu::LREG2, p_sfpu::LREG2, SFPIADD_MOD1_IMM_NO_CC);
    TTI_SFPIADD(STEP, p_sfpu::LREG3, p_sfpu::LREG3, SFPIADD_MOD1_IMM_NO_CC);
}

template <std::uint32_t K, bool ROW_MAJOR>
inline TOPK_XL_NOINLINE void stamp_from_lreg0() {
    using layout = StampLayout<ROW_MAJOR>;
    // LREG1-3: the odd-column, next-face and next-face odd-column groups
    TTI_SFPIADD(layout::odd_column_step, p_sfpu::LREG0, p_sfpu::LREG1, SFPIADD_MOD1_IMM_NO_CC);
    TTI_SFPIADD(layout::face_step, p_sfpu::LREG0, p_sfpu::LREG2, SFPIADD_MOD1_IMM_NO_CC);
    TTI_SFPIADD(layout::face_step + layout::odd_column_step, p_sfpu::LREG0, p_sfpu::LREG3, SFPIADD_MOD1_IMM_NO_CC);

    for (std::uint32_t pair = 0; pair < Geometry<K>::rsf; pair++) {
        if (pair > 0) {
            // Skip the face the +16 group already covered
            TTI_INCRWC(0 /*rwc_cr*/, 0 /*rwc_a*/, 0 /*rwc_b*/, FACE_INC);
            if constexpr (layout::face_pair_step != 0) {
                add_to_stamp_lregs<layout::face_pair_step>();
            }
        }
#pragma GCC unroll 1
        for (std::uint32_t block = 0; block < 4; block++) {
            stamp_block<layout::row_step>();
        }
    }
}

// Stamp each element's index into the low 16 bits of its word, then key-encode it. `load_id` puts the id in LREG1.
template <std::uint32_t K, bool ROW_MAJOR, typename LoadId>
inline void stamp(LoadId load_id) {
    set_addr_mod6<QUARTER_FACE_INC>();
    set_dest_rwc<0>();

    if constexpr (STEP_GROUP_MACROS) {
        // Program only INSTR4 + SEQ0 (+ MACRO_CTRL) before building LREG0; the coordinate setup below separates
        // SFPCONFIG from the first SFPLOADMACRO in stamp_from_lreg0 with zero SFPNOPs.
        set_sfpu_ctrl<0>();
        TTI_SFPLOADI(p_sfpu::LREG0, sfpi::SFPLOADI_MOD0_LOWER, macro::STAMP_SEQ0_WORD & 0xFFFF);
        TTI_SFPLOADI(p_sfpu::LREG0, sfpi::SFPLOADI_MOD0_UPPER, macro::STAMP_SEQ0_WORD >> 16);
        TTI_SFPCAST(0 /*lreg_c*/, p_sfpu::MACRO_CAPTURE_INSTR4, p_sfpu::sfp_sfpcast_mod::SM32_TO_2SC);
        TTI_SFPCONFIG(0 /*imm16_math*/, p_sfpconfig::MACRO_SEQ0, SFPCFG_FROM_LREG0);
        TTI_SFPCONFIG(macro::CTRL_WORD, p_sfpconfig::MACRO_CTRL, SFPCFG_IMM16);
    }

    // Lane coordinate from LREG15 = 16 * row + 2 * slice: LREG0 = row, LREG1 = even column 2 * slice.
    if constexpr (ROW_MAJOR) {
        // LREG15 is already 16 * row + 2 * slice.
        TTI_SFPMOV(LANE_ID_LREG, p_sfpu::LREG0, SFPMOV_MOD1_COPY);
    } else {
        TTI_SFPSHFT(LANE_ROW_SHIFT_RIGHT, LANE_ID_LREG, p_sfpu::LREG0, SFPSHFT_MOD1_IMM_FROM_C_LOGICAL);
        TTI_SFPMOV(LANE_ID_LREG, p_sfpu::LREG1, SFPMOV_MOD1_COPY);
        TTI_SFPLOADI(p_sfpu::LREG2, sfpi::SFPLOADI_MOD0_USHORT, LANE_COLUMN_MASK);
        TTI_SFPAND(p_sfpu::LREG2, p_sfpu::LREG1);
        TTI_SFPSHFT(COLMAJOR_COLUMN_SHIFT, 0 /*lreg_c*/, p_sfpu::LREG1, SFPSHFT_MOD1_IMM_LOGICAL);  // column at bit 6
        TTI_SFPOR(p_sfpu::LREG1, p_sfpu::LREG0);
    }

    // Id into bits [15:11]
    load_id();
    TTI_SFPSHFT(CHUNK_ID_SHIFT, 0 /*lreg_c*/, p_sfpu::LREG1, SFPSHFT_MOD1_IMM_LOGICAL);
    TTI_SFPOR(p_sfpu::LREG1, p_sfpu::LREG0);

    stamp_from_lreg0<K, ROW_MAJOR>();

    if constexpr (STEP_GROUP_MACROS) {
        restore_macro_seq0_if_active();
    }
}

// =============================================================================
//  Index extraction
// =============================================================================

// Instruction counts of the split helpers, for the replay bodies below.
constexpr std::uint32_t SPLIT_FUSED_WORD_LEN = 4;
constexpr std::uint32_t STORE_SPLIT_WORD_LEN = 2;

// decode_row_major: col_low4 (2) + col_hi (3) + row_low4 (3), and for K >= 1024 [tile | row_hi] (3).
template <std::uint32_t K>
constexpr std::uint32_t decode_row_major_len() {
    return K >= 1024 ? 11u : 8u;
}

// Load a fused word and decode it: LREG1 = value word (bf16 << 16), LREG0 = decoded [bf16 | u16] (LREG0 retains the
// upper bf16 bits because every caller masks the index fields it extracts from LREG0).
inline void split_fused_word() {
    TTI_SFPLOAD(p_sfpu::LREG0, p_sfpu::sfpmem::INT32, ADDR_MOD_7, 0 /*done*/, 0 /*dest_reg_addr*/);
    TTI_SFPCAST(p_sfpu::LREG0, p_sfpu::LREG0, p_sfpu::sfp_sfpcast_mod::TWO_SC_TO_SM);  // key -> [bf16 | u16]
    TTI_SFPMOV(p_sfpu::LREG0, p_sfpu::LREG1, SFPMOV_MOD1_COPY);
    TTI_SFPLOADI(p_sfpu::LREG1, sfpi::SFPLOADI_MOD0_LOWER, HALF_WORD_ZERO);  // keep the value half
}

template <std::uint32_t IDX, std::uint32_t IDX_LREG = p_sfpu::LREG0>
inline void store_split_word() {
    TTI_SFPSTORE(p_sfpu::LREG1, p_sfpu::sfpmem::INT32, ADDR_MOD_7, 0 /*done*/, 0 /*dest_reg_addr*/);
    TTI_SFPSTORE(IDX_LREG, p_sfpu::sfpmem::INT32, ADDR_MOD_6, 0 /*done*/, IDX);  // +2 rows
}

// Preload LREG6 = 0x00F0 (row_low4 << 4 mask) and, for K >= 1024, LREG4 = [tile | row_hi] mask at output bits [10:9].
template <std::uint32_t K>
inline void load_row_decode_loop_masks() {
    TTI_SFPLOADI(p_sfpu::LREG6, sfpi::SFPLOADI_MOD0_USHORT, ROW_DECODE_ROW_LO_MASK);
    if constexpr (K >= 1024) {
        constexpr std::uint32_t high_mask = (K == 2048) ? ROW_DECODE_ROW_TILE_MASK : ROW_DECODE_ROW_HI_MASK;
        TTI_SFPLOADI(p_sfpu::LREG4, sfpi::SFPLOADI_MOD0_USHORT, high_mask);
    }
}

// LREG0 raw [col 10:6 | tile 5 | row 4:0] -> LREG2 = row-major position in the chunk. Uses SFPSHFT mod1 = 5
// (VD = VC << imm12) to shift directly from LREG0 without copies, preserving LREG0. Reads LREG6 (and LREG4 for
// K >= 1024), preloaded by load_row_decode_loop_masks<K>(). Clobbers LREG3.
template <std::uint32_t K>
inline void decode_row_major() {
    // col_low4 ([9:6] >> 6) -> [3:0]
    TTI_SFPSHFT(DECODE_SHIFT_R6, p_sfpu::LREG0, p_sfpu::LREG2, SFPSHFT_MOD1_IMM_FROM_C_LOGICAL);
    TTI_SFPAND(PROG_LREG13, p_sfpu::LREG2);

    // col_hi (bit 10 >> 2) -> bit 8
    TTI_SFPSHFT(DECODE_SHIFT_R2, p_sfpu::LREG0, p_sfpu::LREG3, SFPSHFT_MOD1_IMM_FROM_C_LOGICAL);
    TTI_SFPAND(PROG_LREG14, p_sfpu::LREG3);
    TTI_SFPOR(p_sfpu::LREG3, p_sfpu::LREG2);

    // row_low4 ([3:0] << 4) -> [7:4]
    TTI_SFPSHFT(DECODE_SHIFT_L4, p_sfpu::LREG0, p_sfpu::LREG3, SFPSHFT_MOD1_IMM_FROM_C_LOGICAL);
    TTI_SFPAND(p_sfpu::LREG6, p_sfpu::LREG3);
    TTI_SFPOR(p_sfpu::LREG3, p_sfpu::LREG2);

    // [tile (bit 5) | row_hi (bit 4)] << 5 -> [10:9] (at K = 512, row is 0..15 and tile is 0).
    if constexpr (K >= 1024) {
        TTI_SFPSHFT(DECODE_SHIFT_L5, p_sfpu::LREG0, p_sfpu::LREG3, SFPSHFT_MOD1_IMM_FROM_C_LOGICAL);
        TTI_SFPAND(p_sfpu::LREG4, p_sfpu::LREG3);
        TTI_SFPOR(p_sfpu::LREG3, p_sfpu::LREG2);
    }
}

// LREG13 / LREG14 masks of decode_row_major.
inline void load_row_decode_masks() {
    load_config32<p_sfpconfig::PROG_CONST_LREG13, 0, ROW_DECODE_MASK4>();
    load_config32<p_sfpconfig::PROG_CONST_LREG14, 0, ROW_DECODE_COL_HI_MASK>();
}

template <std::uint32_t K, bool OR_SEGMENT_BASE>
inline void separate_indices_global() {
    using geometry = Geometry<K>;
    set_addr_mod6<EIGHTH_FACE_INC>();
    set_dest_rwc<0>();
    len32_replay_ready = false;
    if constexpr (K == 512) {
        // At K = 512, chunk_id [15:11] -> [13:9] and col_hi [10] -> [8] share the exact same >> 2 shift; extract both
        // together via (LREG0 >> 2) & 0x3F00.
        constexpr std::uint32_t chunk_and_col_hi_mask = 0x3F00;
        constexpr std::uint32_t body_len = SPLIT_FUSED_WORD_LEN + 2 /*col_low4*/ + 3 /*row_low4*/ + 3 /*chunk|col_hi*/ +
                                           (OR_SEGMENT_BASE ? 1u : 0u) + STORE_SPLIT_WORD_LEN;
        static_assert(body_len <= REPLAY_BANK_DEPTH, "the K=512 global split body must fit the replay bank");
        TTI_SFPLOADI(p_sfpu::LREG6, sfpi::SFPLOADI_MOD0_USHORT, ROW_DECODE_ROW_LO_MASK);
        TTI_SFPLOADI(p_sfpu::LREG4, sfpi::SFPLOADI_MOD0_USHORT, chunk_and_col_hi_mask);
        load_replay_buf<0, body_len>([] {
            split_fused_word();
            // col_low4 -> [3:0]
            TTI_SFPSHFT(DECODE_SHIFT_R6, p_sfpu::LREG0, p_sfpu::LREG2, SFPSHFT_MOD1_IMM_FROM_C_LOGICAL);
            TTI_SFPAND(PROG_LREG13, p_sfpu::LREG2);
            // row_low4 << 4 -> [7:4]
            TTI_SFPSHFT(DECODE_SHIFT_L4, p_sfpu::LREG0, p_sfpu::LREG3, SFPSHFT_MOD1_IMM_FROM_C_LOGICAL);
            TTI_SFPAND(p_sfpu::LREG6, p_sfpu::LREG3);
            TTI_SFPOR(p_sfpu::LREG3, p_sfpu::LREG2);
            // [chunk_id (bits 15:11) | col_hi (bit 10)] >> 2 -> [13:8]
            TTI_SFPSHFT(DECODE_SHIFT_R2, p_sfpu::LREG0, p_sfpu::LREG0, SFPSHFT_MOD1_IMM_LOGICAL);
            TTI_SFPAND(p_sfpu::LREG4, p_sfpu::LREG0);
            TTI_SFPOR(p_sfpu::LREG2, p_sfpu::LREG0);
            if constexpr (OR_SEGMENT_BASE) {
                TTI_SFPOR(p_sfpu::LREG5, p_sfpu::LREG0);
            }
            store_split_word<geometry::indices_offset>();
        });
        for (std::uint32_t i = 0; i < geometry::row_pair_iterations; i++) {
            replay<0, body_len>();
        }
    } else {
        // Chunk id sits at [15:11] = chunk_id * 2048; rescale to chunk_id * K.
        constexpr std::uint32_t chunk_field_shift = (static_cast<int>(log2_u32(K)) - 11) & 0xFFF;
        constexpr std::uint32_t body_len = SPLIT_FUSED_WORD_LEN + decode_row_major_len<K>() + 1 /*AND*/ +
                                           (K != 2048 ? 1u : 0u) /*SHFT*/ + 1 /*OR*/ + (OR_SEGMENT_BASE ? 1u : 0u) +
                                           STORE_SPLIT_WORD_LEN;
        static_assert(body_len <= REPLAY_BANK_DEPTH, "the global split body must fit the replay bank");
        load_row_decode_loop_masks<K>();
        load_replay_buf<0, body_len>([] {
            split_fused_word();
            decode_row_major<K>();
            // LREG0 still holds the raw index (and upper bf16 bits, masked off by PROG_LREG12 = 0xF800).
            TTI_SFPAND(PROG_LREG12, p_sfpu::LREG0);
            if constexpr (K != 2048) {
                TTI_SFPSHFT(chunk_field_shift, p_sfpu::LREG0, p_sfpu::LREG0, SFPSHFT_MOD1_IMM_LOGICAL);
            }
            TTI_SFPOR(p_sfpu::LREG2, p_sfpu::LREG0);
            if constexpr (OR_SEGMENT_BASE) {
                TTI_SFPOR(p_sfpu::LREG5, p_sfpu::LREG0);
            }
            store_split_word<geometry::indices_offset>();
        });
        for (std::uint32_t i = 0; i < geometry::row_pair_iterations; i++) {
            replay<0, body_len>();
        }
    }
}

}  // namespace topk_xl

// =============================================================================
//  Public API
// =============================================================================
//
//  Entry points of the llk_math_eltwise_unary_sfpu_topk_xl_* wrappers. Each runs once on the whole sequence at the
//  Dest section base its wrapper opened, and owns ADDR_MOD_6 and the replay buffer for the call.

// =============================================================================
//  Sort phases
// =============================================================================

template <bool fused>
inline void _topk_xl_reinit_macros_() {
    using namespace topk_xl;
    if constexpr (fused) {
        if constexpr (STEP_GROUP_MACROS) {
            if (macro::programmed_mode != macro::Mode::FUSED) {
                configure_step_group_macros();
                macro::programmed_mode = macro::Mode::FUSED;
            }
            if (!len32_replay_ready) {
                record_len32_macro_replay();
            }
        }
    } else {
        if constexpr (STEP_GROUP_MACROS) {
            if (macro::programmed_mode != macro::Mode::UNFUSED) {
                configure_unfused_step_group_macros();
                macro::programmed_mode = macro::Mode::UNFUSED;
            }
        }
    }
}

template <bool fused>
inline void _topk_xl_init_() {
    using namespace topk_xl;
    len32_replay_ready = false;
    if constexpr (fused) {
        if constexpr (STEP_GROUP_MACROS) {
            // record_len32_macro_replay immediately follows (26 non-executing recording cycles), so no trailing NOPs.
            configure_step_group_macros<false /*TRAILING_NOPS*/>();
            macro::programmed_mode = macro::Mode::FUSED;
            record_len32_macro_replay();
        }
    } else {
        if constexpr (STEP_GROUP_MACROS) {
            configure_unfused_step_group_macros();
            macro::programmed_mode = macro::Mode::UNFUSED;
        }
    }
}

template <std::uint32_t K, bool early_exit_K64>
inline void local_sort_generic_impl(const bool ascending) {
    using namespace topk_xl;
    static_assert(!early_exit_K64 || K >= 1024, "the early exit needs K >= 1024");
    constexpr EarlyExit EARLY_EXIT = early_exit_K64 ? EarlyExit::Yes : EarlyExit::No;
    constexpr std::uint32_t rsf = Geometry<K>::rsf;
    _topk_xl_reinit_macros_<true>();
    set_addr_mod6<SORT_ADDR_MOD6_INC>();
    set_sfpu_ctrl<sort_sfpu_ctrl<Fused::Yes>()>();
    set_dest_rwc<0>();

    const bool dir = local_sort_head<K, EARLY_EXIT>(ascending);
    if constexpr (!early_exit_K64) {
        sort_transposed_column_pairs<rsf, WindowSize::FOUR, Stride::TWO>(dir);
        set_lane_flip<LaneFlip::EVERY_2_LANES>(dir);
        canonical_big_block_columns<rsf>();
        clear_lane_flip();

        sort_transposed_column_pairs<rsf, WindowSize::EIGHT, Stride::FOUR>(dir);
        set_lane_flip<LaneFlip::EVERY_4_LANES>(dir);
        canonical_big_block_columns<rsf>();
        clear_lane_flip();

        sort_transposed_column_pairs<rsf, WindowSize::THIRTY_TWO, Stride::EIGHT>(dir);
        set_swap_invert(dir);
        canonical_big_block_columns<rsf>();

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

template <std::uint32_t K, bool early_exit_K64>
inline TOPK_XL_NOINLINE void local_sort_generic_outlined(const bool ascending) {
    local_sort_generic_impl<K, early_exit_K64>(ascending);
}

// With early_exit_K64 each 64-row Dest column is sorted on its own and nothing crosses a column; only the full sort
// consumes a dummy SrcB valid.
template <std::uint32_t K, bool early_exit_K64 = false>
inline void _topk_xl_local_sort_generic_(const bool ascending) {
    if constexpr (K >= 1024) {
        local_sort_generic_outlined<K, early_exit_K64>(ascending);
    } else {
        local_sort_generic_impl<K, early_exit_K64>(ascending);
    }
}

template <std::uint32_t K>
inline void _topk_xl_local_sort_(const bool ascending) {
    _topk_xl_local_sort_generic_<K, false>(ascending);
}

// Bitonic-merge the descending run at the section base with the ascending run one sequence further on (fused) or
// past the value and index regions (unfused): the merged top K replaces the first run, the second run's slots die.
template <std::uint32_t K, bool fused>
inline void merge_impl() {
    using namespace topk_xl;
    constexpr Fused FUSED = fused ? Fused::Yes : Fused::No;
    using geometry = Geometry<K>;
    constexpr std::uint32_t distance = (fused ? TILE_ROWS : 2 * TILE_ROWS) * geometry::tps;
    [[maybe_unused]] constexpr std::uint32_t idx = geometry::indices_offset;
    constexpr std::uint32_t n_iters = (fused ? 2 : 4) * geometry::rsf;
    constexpr std::uint32_t fold = fused ? FACE_INC : HALF_FACE_INC;

    _topk_xl_reinit_macros_<fused>();
    set_addr_mod6<fold>();
    if constexpr (fused && STEP_GROUP_MACROS) {
        // Reprogram only SEQ3 for the 4th swap (templates 0-3 and SEQ0-2 are guaranteed in fused mode above);
        // SWAP_INVERT puts max(far, near) into LREG4-7 (near) so only the winning half is stored.
        // SEQ3 is not read until slot 7 of the first group (and swap 0 is at slot 2), so no SFPNOPs are needed.
        load_config32<p_sfpconfig::MACRO_SEQ3, (macro::MERGE_SEQ3_WORD >> 16), (macro::MERGE_SEQ3_WORD & 0xFFFF)>();
        set_sfpu_ctrl<topk_xl::SFPU_CTRL_SWAP_INVERT>();
        for (std::uint32_t col = 0; col < 2; col++) {
            reset_dest_rwc(col * ODD_COLUMN_RWC);
#pragma GCC unroll 1
            for (std::uint32_t i = 0; i < n_iters; i++) {
                macro_merge_step_group<distance>();
            }
        }
        drain_macros<macro::MERGE_DRAIN_SLOTS>();
        // Restore SEQ3 to STORE_ONLY so a following rebuild / local_sort needs no macro reconfiguration.
        load_config32<
            p_sfpconfig::MACRO_SEQ3,
            (macro::sequence_word(macro::STORE_ONLY) >> 16),
            (macro::sequence_word(macro::STORE_ONLY) & 0xFFFF)>();
        set_sfpu_ctrl<0>();
        set_dest_rwc<0>();
        return;
    }

    set_sfpu_ctrl<sort_sfpu_ctrl<FUSED>()>();
    if constexpr (!fused && STEP_GROUP_MACROS) {
        for (std::uint32_t col = 0; col < 2; col++) {
            reset_dest_rwc(col * ODD_COLUMN_RWC);
#pragma GCC unroll 1
            for (std::uint32_t i = 0; i < n_iters; i++) {
                unfused_macro_step_group<idx, distance, HALF_FACE_INC, fold>();
            }
        }
        drain_macros<macro::UNFUSED_DRAIN_SLOTS>();
    } else {
        constexpr std::uint32_t body_len =
            fused ? LOAD16_ROWS_X2_LEN + window_sort_len<WindowSize::THIRTY_TWO, Stride::SIXTEEN, Stride::SIXTEEN>() +
                        store4_rows_top_only_len<FACE_INC, fold>()
                  : LOAD8_ROWS_X2_UNFUSED_LEN +
                        window_sort_len<
                            WindowSize::THIRTY_TWO,
                            Stride::EIGHT,
                            Stride::EIGHT,
                            Transposes::BOTH,
                            Fused::No>() +
                        store8_rows_x2_unfused_len<HALF_FACE_INC, fold>();
        static_assert(body_len <= REPLAY_BANK_DEPTH, "the merge body must fit 32 slots");

        const auto body = [] {
            if constexpr (fused) {
                load16_rows_x2<distance>();
                window_sort<WindowSize::THIRTY_TWO, Stride::SIXTEEN, Stride::SIXTEEN, Order::DESCENDING>();
                store4_rows_top_only<FACE_INC, fold>();
            } else {
                load8_rows_x2_unfused<idx, distance>();
                window_sort<
                    WindowSize::THIRTY_TWO,
                    Stride::EIGHT,
                    Stride::EIGHT,
                    Order::DESCENDING,
                    Transposes::BOTH,
                    Fused::No>();
                store8_rows_x2_unfused<idx, distance, HALF_FACE_INC, fold>();
            }
        };

        if constexpr (body_mode<geometry::rsf>() == ReplayMode::INLINE) {
            for (std::uint32_t col = 0; col < 2; col++) {
                reset_dest_rwc(col * ODD_COLUMN_RWC);
#pragma GCC unroll 1
                for (std::uint32_t i = 0; i < n_iters; i++) {
                    body();
                }
            }
        } else {
            len32_replay_ready = false;
            set_dest_rwc<0>();
            load_replay_buf<0, body_len>(body);
            for (std::uint32_t col = 0; col < 2; col++) {
                reset_dest_rwc(col * ODD_COLUMN_RWC);
                for (std::uint32_t i = 0; i < n_iters; i++) {
                    replay<0, body_len>();
                }
            }
        }
    }
    set_dest_rwc<0>();
    set_sfpu_ctrl<0>();
}

template <std::uint32_t K, bool fused>
inline TOPK_XL_NOINLINE void merge_outlined() {
    merge_impl<K, fused>();
}

template <std::uint32_t K, bool fused>
inline void _topk_xl_merge_() {
    if constexpr (K >= 1024) {
        merge_outlined<K, fused>();
    } else {
        merge_impl<K, fused>();
    }
}

template <std::uint32_t K, bool fused>
inline void rebuild_impl(const bool ascending) {
    using namespace topk_xl;
    constexpr Fused FUSED = fused ? Fused::Yes : Fused::No;
    using geometry = Geometry<K>;
    constexpr std::uint32_t rsf = geometry::rsf;
    constexpr std::uint32_t n_iters_column_pairs = 2 * rsf;
    _topk_xl_reinit_macros_<fused>();
    set_addr_mod6<SORT_ADDR_MOD6_INC>();
    set_sfpu_ctrl<sort_sfpu_ctrl<FUSED>()>();
    set_dest_rwc<0>();

    if constexpr (fused) {
        sort_transposed_column_pairs<rsf, WindowSize::THIRTY_TWO, Stride::EIGHT>(ascending);
        set_swap_invert(ascending);
        canonical_big_block_columns<rsf>();
    } else {
        constexpr IndicesOffset indices = geometry::tps == 2 ? IndicesOffset::TWO_TILES : IndicesOffset::ONE_TILE;
        constexpr std::uint32_t idx = static_cast<std::uint32_t>(indices);
        constexpr ReplayMode mode = body_mode<rsf>();
        constexpr ReplayMode again = mode == ReplayMode::INLINE ? ReplayMode::INLINE : ReplayMode::REPLAY;
        if constexpr (STEP_GROUP_MACROS) {
            // Set SWAP_INVERT once for the whole unfused rebuild so all cascades and len16 passes share one body.
            if (ascending) {
                set_sfpu_ctrl<topk_xl::SFPU_CTRL_INDEX_TRACKING | topk_xl::SFPU_CTRL_SWAP_INVERT>();
            }
            transpose_faces<n_iters_column_pairs, Fused::No, idx>();
            unfused_len16_macro_rows_columns<idx, ReplayMode::RECORD>(n_iters_column_pairs);
            transpose_faces<n_iters_column_pairs, Fused::No, idx>();

            // Run each step-group cascade across both disjoint columns under ADDR_MOD_6 == HALF_FACE_INC; each
            // cascade's odd-column pending stores (slots +0..+5) drain cleanly into the next cascade's (and finally
            // the trailing len16 pass's) even-column loads with zero drains.
            set_addr_mod6<HALF_FACE_INC>();
            if constexpr (rsf >= 4) {
                for (std::uint32_t col = 0; col < 2; col++) {
                    reset_dest_rwc(col * ODD_COLUMN_RWC);
#pragma GCC unroll 1
                    for (std::uint32_t i = 0; i < 8; i++) {
                        unfused_macro_step_group<idx, 4 * FACE_INC, HALF_FACE_INC, HALF_FACE_INC>();
                    }
                }
            }
            if constexpr (rsf >= 2) {
                unfused_macro_step_groups_columns<idx, TWO_FACE_INC>(rsf >> 1);
            }
            unfused_macro_step_groups_columns<idx, FACE_INC>(rsf);

            set_addr_mod6<SORT_ADDR_MOD6_INC>();
            unfused_len16_macro_rows_columns<idx, ReplayMode::REPLAY>(n_iters_column_pairs);
        } else {
            transpose_faces<n_iters_column_pairs, Fused::No, idx>();
            window_sort_rows<
                WindowSize::THIRTY_TWO,
                Stride::EIGHT,
                Stride::ONE,
                GroupOffset::HALF_FACE,
                DstAdvance::ONE_FACE,
                Fused::No,
                indices,
                mode>(n_iters_column_pairs, ascending);
            set_dest_rwc<ODD_COLUMN_RWC>();
            window_sort_rows<
                WindowSize::THIRTY_TWO,
                Stride::EIGHT,
                Stride::ONE,
                GroupOffset::HALF_FACE,
                DstAdvance::ONE_FACE,
                Fused::No,
                indices,
                again>(n_iters_column_pairs, ascending);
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
                        indices,
                        mode>(8 /*iterations*/, ascending);
                    reset_dest_rwc(col_rwc);
                }
                if constexpr (rsf >= 2) {
                    unfused_step_groups<indices, GroupOffset::TWO_FACES, mode>(rsf >> 1, ascending);
                    reset_dest_rwc(col_rwc);
                }
                unfused_step_groups<indices, GroupOffset::ONE_FACE, mode>(rsf, ascending);
                reset_dest_rwc(col_rwc);
                window_sort_rows<
                    WindowSize::THIRTY_TWO,
                    Stride::EIGHT,
                    Stride::ONE,
                    GroupOffset::HALF_FACE,
                    DstAdvance::ONE_FACE,
                    Fused::No,
                    indices,
                    mode>(n_iters_column_pairs, ascending);
                reset_dest_rwc(ODD_COLUMN_RWC - col_rwc);  // next column's base; 0 after the odd column
            }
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

template <std::uint32_t K, bool fused>
inline TOPK_XL_NOINLINE void rebuild_outlined(const bool ascending) {
    rebuild_impl<K, fused>(ascending);
}

template <std::uint32_t K, bool fused>
inline void _topk_xl_rebuild_(const bool ascending) {
    if constexpr (K >= 1024) {
        rebuild_outlined<K, fused>(ascending);
    } else {
        rebuild_impl<K, fused>(ascending);
    }
}

template <std::uint32_t K>
inline void _topk_xl_rebuild_columns_(const bool ascending) {
    using namespace topk_xl;
    static_assert(K == 1024, "the column rebuild sorts the 64-row columns of one K = 1024 tile");
    _topk_xl_reinit_macros_<true>();
    set_addr_mod6<SORT_ADDR_MOD6_INC>();
    set_swap_invert(ascending);
    canonical_big_block_columns<Geometry<K>::rsf>();
    set_sfpu_ctrl<0>();
}

// =============================================================================
//  Index stamp
// =============================================================================

template <std::uint32_t K, std::uint32_t core_id, bool row_major = false>
inline void _topk_xl_add_lsb_indices_() {
    using namespace topk_xl;
    static_assert(core_id < CHUNK_ID_LIMIT, "core_id must fit the 5-bit id field");
    stamp<K, row_major>([] { TTI_SFPLOADI(p_sfpu::LREG1, sfpi::SFPLOADI_MOD0_USHORT, core_id); });
}

template <std::uint32_t K>
inline void _topk_xl_add_lsb_indices_rt_(const std::uint32_t chunk_id) {
    using namespace topk_xl;
    LLK_ASSERT(chunk_id < CHUNK_ID_LIMIT, "chunk_id must fit the 5-bit id field");
    // Masked so that, without LLK asserts, an out-of-range id wraps inside the id field instead of reaching the value.
    stamp<K, false>(
        [chunk_id] { TT_SFPLOADI(p_sfpu::LREG1, sfpi::SFPLOADI_MOD0_USHORT, chunk_id & (CHUNK_ID_LIMIT - 1)); });
}

// =============================================================================
//  Index extraction
// =============================================================================

inline void _topk_xl_separate_indices_init_(const std::uint32_t group_id_bit_shift) {
    using namespace topk_xl;
    LLK_ASSERT(group_id_bit_shift <= MAX_GROUP_ID_SHIFT, "group_id_bit_shift must be a shift within 32 bits");
    load_config32<p_sfpconfig::PROG_CONST_LREG12>(0 /*upper16*/, group_id_bit_shift & 0xFFFF);
}

template <std::uint32_t K, std::uint32_t group_id>
inline void _topk_xl_separate_indices_() {
    using namespace topk_xl;
    static_assert(group_id <= MAX_GROUP_ID, "group_id must fit 16 bits");
    using geometry = Geometry<K>;
    set_addr_mod6<QUARTER_FACE_INC>();
    set_dest_rwc<0>();
    // Hoist the loop-invariant group_id << LREG12 into LREG2 once before the loop.
    TTI_SFPLOADI(p_sfpu::LREG2, sfpi::SFPLOADI_MOD0_USHORT, group_id);
    TTI_SFPSHFT(0 /*imm12_math*/, PROG_LREG12, p_sfpu::LREG2, SFPSHFT_MOD1_REG_LOGICAL);
#pragma GCC unroll 1
    for (std::uint32_t i = 0; i < geometry::row_pair_iterations / 2; i++) {
        // Interleave two row-pairs (+0 in LREG0/1, +2 in LREG3/4) to eliminate back-to-back LREG RAW stalls.
        TTI_SFPLOAD(p_sfpu::LREG0, p_sfpu::sfpmem::INT32, ADDR_MOD_7, 0 /*done*/, 0 /*dest_reg_addr*/);
        TTI_SFPLOAD(p_sfpu::LREG3, p_sfpu::sfpmem::INT32, ADDR_MOD_7, 0 /*done*/, 2 /*dest_reg_addr*/);
        TTI_SFPCAST(p_sfpu::LREG0, p_sfpu::LREG0, p_sfpu::sfp_sfpcast_mod::TWO_SC_TO_SM);
        TTI_SFPCAST(p_sfpu::LREG3, p_sfpu::LREG3, p_sfpu::sfp_sfpcast_mod::TWO_SC_TO_SM);
        TTI_SFPMOV(p_sfpu::LREG0, p_sfpu::LREG1, SFPMOV_MOD1_COPY);
        TTI_SFPMOV(p_sfpu::LREG3, p_sfpu::LREG4, SFPMOV_MOD1_COPY);
        TTI_SFPLOADI(p_sfpu::LREG1, sfpi::SFPLOADI_MOD0_LOWER, HALF_WORD_ZERO);
        TTI_SFPLOADI(p_sfpu::LREG4, sfpi::SFPLOADI_MOD0_LOWER, HALF_WORD_ZERO);
        TTI_SFPLOADI(p_sfpu::LREG0, sfpi::SFPLOADI_MOD0_UPPER, HALF_WORD_ZERO);
        TTI_SFPLOADI(p_sfpu::LREG3, sfpi::SFPLOADI_MOD0_UPPER, HALF_WORD_ZERO);
        TTI_SFPOR(p_sfpu::LREG2, p_sfpu::LREG0);
        TTI_SFPOR(p_sfpu::LREG2, p_sfpu::LREG3);
        TTI_SFPSTORE(p_sfpu::LREG1, p_sfpu::sfpmem::INT32, ADDR_MOD_7, 0 /*done*/, 0 /*dest_reg_addr*/);
        TTI_SFPSTORE(p_sfpu::LREG4, p_sfpu::sfpmem::INT32, ADDR_MOD_7, 0 /*done*/, 2 /*dest_reg_addr*/);
        TTI_SFPSTORE(p_sfpu::LREG0, p_sfpu::sfpmem::INT32, ADDR_MOD_7, 0 /*done*/, geometry::indices_offset);
        TTI_SFPSTORE(p_sfpu::LREG3, p_sfpu::sfpmem::INT32, ADDR_MOD_6, 0 /*done*/, geometry::indices_offset + 2);
    }
}

inline void _topk_xl_separate_indices_row_major_init_(const std::uint32_t chunk_base) {
    using namespace topk_xl;
    load_config32<p_sfpconfig::PROG_CONST_LREG12>(chunk_base >> 16, chunk_base & 0xFFFF);
    load_row_decode_masks();
}

template <std::uint32_t K>
inline TOPK_XL_NOINLINE void _topk_xl_separate_indices_row_major_() {
    using namespace topk_xl;
    using geometry = Geometry<K>;
    constexpr std::uint32_t body_len =
        SPLIT_FUSED_WORD_LEN + decode_row_major_len<K>() + 1 /*chunk-base OR*/ + STORE_SPLIT_WORD_LEN;
    static_assert(body_len <= REPLAY_BANK_DEPTH, "the row-major split body must fit the replay bank");
    set_addr_mod6<EIGHTH_FACE_INC>();
    set_dest_rwc<0>();
    len32_replay_ready = false;
    load_row_decode_loop_masks<K>();
    load_replay_buf<0, body_len>([] {
        split_fused_word();
        decode_row_major<K>();
        TTI_SFPOR(PROG_LREG12, p_sfpu::LREG2);  // + chunk base
        store_split_word<geometry::indices_offset, p_sfpu::LREG2>();
    });
    for (std::uint32_t i = 0; i < geometry::row_pair_iterations; i++) {
        replay<0, body_len>();
    }
}

template <std::uint32_t K>
inline void _topk_xl_separate_indices_row_major_advance_chunk_base_() {
    using namespace topk_xl;
    TTI_SFPMOV(PROG_LREG12, p_sfpu::LREG0, SFPMOV_MOD1_COPY);
    TTI_SFPLOADI(p_sfpu::LREG2, sfpi::SFPLOADI_MOD0_USHORT, K);
    TTI_SFPIADD(0 /*imm12_math*/, p_sfpu::LREG2, p_sfpu::LREG0, SFPIADD_MOD1_REG_NO_CC);
    config_from_lreg0<p_sfpconfig::PROG_CONST_LREG12>();
}

inline void _topk_xl_separate_indices_row_major_global_init_() {
    using namespace topk_xl;
    load_config32<p_sfpconfig::PROG_CONST_LREG12, 0, CHUNK_ID_FIELD_MASK>();
    load_row_decode_masks();
}

template <std::uint32_t K>
inline void _topk_xl_separate_indices_row_major_global_() {
    topk_xl::separate_indices_global<K, false>();
}

template <std::uint32_t K>
inline void _topk_xl_separate_indices_row_major_global_base_(const std::uint32_t seg_base) {
    using namespace topk_xl;
    LLK_ASSERT(seg_base % ((1u << CHUNK_INDEX_BITS) * K) == 0, "seg_base must be a multiple of 32 * K");
    TT_SFPLOADI(p_sfpu::LREG5, sfpi::SFPLOADI_MOD0_UPPER, seg_base >> 16);
    TT_SFPLOADI(p_sfpu::LREG5, sfpi::SFPLOADI_MOD0_LOWER, seg_base & 0xFFFF);
    separate_indices_global<K, true>();
}

template <std::uint32_t K>
inline void _topk_xl_remove_msb_values_() {
    using namespace topk_xl;
    using geometry = Geometry<K>;
    set_addr_mod6<HALF_FACE_INC>();
    set_dest_rwc<0>();
#pragma GCC unroll 1
    for (std::uint32_t i = 0; i < geometry::row_pair_iterations / 4; i++) {
        // Interleave four row-pairs (+0, +2, +4, +6 in LREG0..3) to eliminate RAW hazards and replay-record bubbles.
        TTI_SFPLOAD(p_sfpu::LREG0, p_sfpu::sfpmem::INT32, ADDR_MOD_7, 0 /*done*/, 0 /*dest_reg_addr*/);
        TTI_SFPLOAD(p_sfpu::LREG1, p_sfpu::sfpmem::INT32, ADDR_MOD_7, 0 /*done*/, 2 /*dest_reg_addr*/);
        TTI_SFPLOAD(p_sfpu::LREG2, p_sfpu::sfpmem::INT32, ADDR_MOD_7, 0 /*done*/, 4 /*dest_reg_addr*/);
        TTI_SFPLOAD(p_sfpu::LREG3, p_sfpu::sfpmem::INT32, ADDR_MOD_7, 0 /*done*/, 6 /*dest_reg_addr*/);
        TTI_SFPCAST(p_sfpu::LREG0, p_sfpu::LREG0, p_sfpu::sfp_sfpcast_mod::TWO_SC_TO_SM);
        TTI_SFPCAST(p_sfpu::LREG1, p_sfpu::LREG1, p_sfpu::sfp_sfpcast_mod::TWO_SC_TO_SM);
        TTI_SFPCAST(p_sfpu::LREG2, p_sfpu::LREG2, p_sfpu::sfp_sfpcast_mod::TWO_SC_TO_SM);
        TTI_SFPCAST(p_sfpu::LREG3, p_sfpu::LREG3, p_sfpu::sfp_sfpcast_mod::TWO_SC_TO_SM);
        TTI_SFPLOADI(p_sfpu::LREG0, sfpi::SFPLOADI_MOD0_UPPER, HALF_WORD_ZERO);
        TTI_SFPLOADI(p_sfpu::LREG1, sfpi::SFPLOADI_MOD0_UPPER, HALF_WORD_ZERO);
        TTI_SFPLOADI(p_sfpu::LREG2, sfpi::SFPLOADI_MOD0_UPPER, HALF_WORD_ZERO);
        TTI_SFPLOADI(p_sfpu::LREG3, sfpi::SFPLOADI_MOD0_UPPER, HALF_WORD_ZERO);
        TTI_SFPSTORE(p_sfpu::LREG0, p_sfpu::sfpmem::INT32, ADDR_MOD_7, 0 /*done*/, 0 /*dest_reg_addr*/);
        TTI_SFPSTORE(p_sfpu::LREG1, p_sfpu::sfpmem::INT32, ADDR_MOD_7, 0 /*done*/, 2 /*dest_reg_addr*/);
        TTI_SFPSTORE(p_sfpu::LREG2, p_sfpu::sfpmem::INT32, ADDR_MOD_7, 0 /*done*/, 4 /*dest_reg_addr*/);
        TTI_SFPSTORE(p_sfpu::LREG3, p_sfpu::sfpmem::INT32, ADDR_MOD_6, 0 /*done*/, 6 /*dest_reg_addr*/);  // +8 rows
    }
}

// =============================================================================
//  Survivor epilogue
// =============================================================================

template <std::uint32_t K>
inline void _topk_large_indices_mark_neginf_indices_() {
    using namespace topk_xl;
    using geometry = Geometry<K>;
    // One pair per body: 5 SFPU instructions already hide the 3-cycle RISC-V replay loop.
    constexpr std::uint32_t body_len = 5;
    set_addr_mod6<EIGHTH_FACE_INC>();
    set_dest_rwc<0>();
    len32_replay_ready = false;
    TTI_SFPLOADI(p_sfpu::LREG2, sfpi::SFPLOADI_MOD0_LOWER, FP32_NEG_INF_LO16);
    TTI_SFPLOADI(p_sfpu::LREG2, sfpi::SFPLOADI_MOD0_UPPER, FP32_NEG_INF_HI16);
    TTI_SFPLOADI(p_sfpu::LREG3, sfpi::SFPLOADI_MOD0_LOWER, TOPK_INVALID_INDEX_HALF);
    TTI_SFPLOADI(p_sfpu::LREG3, sfpi::SFPLOADI_MOD0_UPPER, TOPK_INVALID_INDEX_HALF);
    load_replay_buf<0, body_len>([] {
        TTI_SFPLOAD(p_sfpu::LREG0, p_sfpu::sfpmem::INT32, ADDR_MOD_7, 0 /*done*/, 0 /*dest_reg_addr*/);
        TTI_SFPXOR(p_sfpu::LREG2, p_sfpu::LREG0);
        TTI_SFPSETCC(SFPSETCC_IMM12_INT, p_sfpu::LREG0, SFPSETCC_MOD1_EQ0);  // lanes holding exactly -inf
        TTI_SFPSTORE(p_sfpu::LREG3, p_sfpu::sfpmem::INT32, ADDR_MOD_6, 0 /*done*/, geometry::indices_offset);
        TTI_SFPENCC(0 /*imm12_math*/, 0 /*instr_mod1*/);
    });
#pragma GCC unroll 1
    for (std::uint32_t i = 0; i < geometry::row_pair_iterations; i++) {
        replay<0, body_len>();
    }
}

inline void _topk_large_indices_move_segment_result_() {
    using namespace topk_xl;
    constexpr std::uint32_t destination_offset = MOVE_SEGMENT_TILES * TILE_ROWS;
    constexpr std::uint32_t iterations = MOVE_SEGMENT_TILES * TILE_ROWS / HALF_FACE_INC;
    set_addr_mod6<HALF_FACE_INC>();
    set_dest_rwc<0>();
#pragma GCC unroll 1
    for (std::uint32_t i = 0; i < iterations / 2; i++) {
#pragma GCC unroll 2
        for (std::uint32_t p = 0; p < 2; p++) {
            TTI_SFPLOAD(p_sfpu::LREG0, p_sfpu::sfpmem::INT32, ADDR_MOD_7, 0 /*done*/, 0 /*dest_reg_addr*/);
            TTI_SFPLOAD(p_sfpu::LREG1, p_sfpu::sfpmem::INT32, ADDR_MOD_7, 0 /*done*/, 2 /*dest_reg_addr*/);
            TTI_SFPLOAD(p_sfpu::LREG2, p_sfpu::sfpmem::INT32, ADDR_MOD_7, 0 /*done*/, 4 /*dest_reg_addr*/);
            TTI_SFPLOAD(p_sfpu::LREG3, p_sfpu::sfpmem::INT32, ADDR_MOD_7, 0 /*done*/, 6 /*dest_reg_addr*/);
            TTI_SFPSTORE(p_sfpu::LREG0, p_sfpu::sfpmem::INT32, ADDR_MOD_7, 0 /*done*/, destination_offset + 0);
            TTI_SFPSTORE(p_sfpu::LREG1, p_sfpu::sfpmem::INT32, ADDR_MOD_7, 0 /*done*/, destination_offset + 2);
            TTI_SFPSTORE(p_sfpu::LREG2, p_sfpu::sfpmem::INT32, ADDR_MOD_7, 0 /*done*/, destination_offset + 4);
            TTI_SFPSTORE(p_sfpu::LREG3, p_sfpu::sfpmem::INT32, ADDR_MOD_6, 0 /*done*/, destination_offset + 6);
        }
    }
}

}  // namespace sfpu
}  // namespace ckernel
