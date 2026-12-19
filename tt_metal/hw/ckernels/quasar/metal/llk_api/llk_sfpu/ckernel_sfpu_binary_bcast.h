// SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
//
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <cstdint>

#include "ckernel_defs.h"
#include "ckernel_instr_params.h"
#include "ckernel_ops.h"
#include "ckernel_trisc_common.h"
#include "cmath_common.h"
#include "llk_defs.h"
#include "sfpi.h"

namespace ckernel {
namespace sfpu {

// One SFPLOAD covers four face rows x 8 datums; address bit 1 picks the even or odd columns.
constexpr std::uint32_t BCAST_DEST_TILE_STRIDE = 1U << trisc::get_dest_tile_size_log2(trisc::DstTileShape::Tile32x32);
constexpr std::uint32_t BCAST_FACE_STRIDE = FACE_R_DIM;
constexpr std::uint32_t BCAST_FACE_PAIR_STRIDE = 2 * FACE_R_DIM;
constexpr std::uint32_t BCAST_ROW_BAND_STRIDE = 4;  // face rows per SFPLOAD
constexpr std::uint32_t BCAST_BANDS_PER_FACE_PAIR = FACE_R_DIM / BCAST_ROW_BAND_STRIDE;
constexpr std::uint32_t BCAST_FACE_PAIRS = 2;

constexpr std::uint32_t BCAST_LEFT_EVEN = p_sfpu::col_offset::EVEN_COL;
constexpr std::uint32_t BCAST_LEFT_ODD = p_sfpu::col_offset::ODD_COL;
constexpr std::uint32_t BCAST_RIGHT_EVEN = BCAST_FACE_STRIDE + p_sfpu::col_offset::EVEN_COL;
constexpr std::uint32_t BCAST_RIGHT_ODD = BCAST_FACE_STRIDE + p_sfpu::col_offset::ODD_COL;

constexpr std::uint32_t BCAST_SFPSHFT2_MOD1_ROTATE_COLS = 3;           // SFPU col X -> X+1, col 7 wraps to col 0
constexpr std::uint32_t BCAST_SFPSHFT2_MOD1_SHIFT_COLS_ZERO_FILL = 4;  // SFPU col X -> X+1, col 0 <- 0
constexpr std::uint32_t BCAST_MAD_MOD1_NEGATE_C = 0x2;

constexpr std::uint32_t BCAST_COL_LREG_BCAST = p_sfpu::LREG0;
constexpr std::uint32_t BCAST_COL_LREG_TMP = p_sfpu::LREG2;
constexpr std::uint32_t BCAST_COL_LREG_MASK = p_sfpu::LREG6;
constexpr std::uint32_t BCAST_COL_LREG_DATA0 = p_sfpu::LREG1;
constexpr std::uint32_t BCAST_COL_LREG_DATA1 = p_sfpu::LREG3;
constexpr std::uint32_t BCAST_COL_LREG_DATA2 = p_sfpu::LREG4;
constexpr std::uint32_t BCAST_COL_LREG_DATA3 = p_sfpu::LREG5;
constexpr std::uint32_t BCAST_COL_LREG_SCRATCH = p_sfpu::LREG7;

// ROW: hoisted bcast rows in LREG4-7; only LREG4 is read after the transpose
constexpr std::uint32_t BCAST_ROW_LREG_DATA = p_sfpu::LREG0;
constexpr std::uint32_t BCAST_ROW_LREG_BCAST = p_sfpu::LREG4;

template <BinaryOp BINOP, std::uint32_t DST, std::uint32_t BCAST>
inline void binary_bcast_op_() {
    static_assert(
        BINOP == BinaryOp::ADD || BINOP == BinaryOp::SUB || BINOP == BinaryOp::MUL,
        "binary_bcast only supports ADD, SUB and MUL");

    if constexpr (BINOP == BinaryOp::ADD) {
        TTI_SFPADD(p_sfpu::LCONST_1, DST, BCAST, DST, 0 /*instr_mod1*/);
    } else if constexpr (BINOP == BinaryOp::SUB) {
        TTI_SFPADD(p_sfpu::LCONST_1, DST, BCAST, DST, BCAST_MAD_MOD1_NEGATE_C);
    } else {
        TTI_SFPMUL(DST, BCAST, p_sfpu::LCONST_0, DST, 0 /*instr_mod1*/);
    }
}

// Col-0 bit mask. Isolating col 0 bitwise (not by multiplying by 0) keeps Inf/NaN in the other
// columns out of the broadcast (0 * Inf = NaN) and keeps the sign of a -0.0 in col 0.
inline void binary_bcast_build_col0_mask_() {
    TTI_SFPLOADI(BCAST_COL_LREG_TMP, sfpi::SFPLOADI_MOD0_SHORT, 0xFFFF);
    TTI_SFPSHFT2(0 /*imm12*/, BCAST_COL_LREG_TMP, BCAST_COL_LREG_MASK, BCAST_SFPSHFT2_MOD1_SHIFT_COLS_ZERO_FILL);
    TTI_SFPNOP(0 /*srcs_wr_done*/, 0 /*srcs_rd_done*/, 0 /*dest_done*/);  // 2-cycle global shift
    TTI_SFPNOT(BCAST_COL_LREG_MASK, BCAST_COL_LREG_MASK);
}

// Replay slots: COL and ROW never run in the same call, so both start at slot 0
constexpr std::uint32_t BCAST_REPLAY_DEPTH = 32;
constexpr std::uint32_t BCAST_COL_FOLD_REPLAY_SLOT = 0;
constexpr std::uint32_t BCAST_COL_FOLD_REPLAY_LEN = 9;
constexpr std::uint32_t BCAST_COL_OP_REPLAY_SLOT = BCAST_COL_FOLD_REPLAY_SLOT + BCAST_COL_FOLD_REPLAY_LEN;
constexpr std::uint32_t BCAST_COL_OP_REPLAY_LEN = 5;
constexpr std::uint32_t BCAST_ROW_OP_REPLAY_SLOT = 0;
constexpr std::uint32_t BCAST_ROW_OP_REPLAY_LEN = 6;
constexpr std::uint32_t BCAST_COL_REPLAY_SLOTS_USED = BCAST_COL_OP_REPLAY_SLOT + BCAST_COL_OP_REPLAY_LEN;
constexpr std::uint32_t BCAST_ROW_REPLAY_SLOTS_USED = BCAST_ROW_OP_REPLAY_SLOT + BCAST_ROW_OP_REPLAY_LEN;
static_assert(BCAST_COL_REPLAY_SLOTS_USED <= BCAST_REPLAY_DEPTH, "COL replay bodies must fit");
static_assert(BCAST_ROW_REPLAY_SLOTS_USED <= BCAST_REPLAY_DEPTH, "ROW replay body must fit");
static_assert(
    BCAST_COL_REPLAY_SLOTS_USED == 14 && BCAST_ROW_REPLAY_SLOTS_USED == 6,
    "update the replay-slot ranges in the init_binary_bcast doc");

template <std::uint32_t SLOT, std::uint32_t LEN>
inline void binary_bcast_replay_() {
    TTI_REPLAY(SLOT, LEN, 0 /*last*/, 0 /*set_mutex*/, 0 /*execute_while_loading*/, 0 /*load_mode*/);
}

// Mask + fold stages 1-2 (distances 1, 2). Cols 1..7 are bit zero after the AND, so each OR copies
// col 0 bit-exactly.
template <std::uint32_t B, std::uint32_t T, std::uint32_t M>
inline void binary_bcast_col_fold_regs_() {
    constexpr std::uint32_t ROT = BCAST_SFPSHFT2_MOD1_ROTATE_COLS;

    TTI_SFPAND(M, B);

    TTI_SFPSHFT2(0 /*imm12*/, B, T, ROT);
    TTI_SFPNOP(0 /*srcs_wr_done*/, 0 /*srcs_rd_done*/, 0 /*dest_done*/);
    TTI_SFPOR(T, B);

    TTI_SFPSHFT2(0 /*imm12*/, B, T, ROT);
    TTI_SFPNOP(0 /*srcs_wr_done*/, 0 /*srcs_rd_done*/, 0 /*dest_done*/);
    TTI_SFPSHFT2(0 /*imm12*/, T, T, ROT);
    TTI_SFPNOP(0 /*srcs_wr_done*/, 0 /*srcs_rd_done*/, 0 /*dest_done*/);
    TTI_SFPOR(T, B);
}

inline void binary_bcast_col_fold_() {
    binary_bcast_col_fold_regs_<BCAST_COL_LREG_BCAST, BCAST_COL_LREG_TMP, BCAST_COL_LREG_MASK>();
}

// Last fold OR of stage 3, then the binop on all four data slots
template <BinaryOp BINOP>
inline void binary_bcast_col_op_() {
    constexpr std::uint32_t B = BCAST_COL_LREG_BCAST;

    TTI_SFPOR(BCAST_COL_LREG_TMP, B);  // B = bcast[row][0] in all 8 cols

    binary_bcast_op_<BINOP, BCAST_COL_LREG_DATA0, B>();
    binary_bcast_op_<BINOP, BCAST_COL_LREG_DATA1, B>();
    binary_bcast_op_<BINOP, BCAST_COL_LREG_DATA2, B>();
    binary_bcast_op_<BINOP, BCAST_COL_LREG_DATA3, B>();
}

inline void binary_bcast_col_load_band_(const std::uint32_t addr) {
    TT_SFPLOAD(
        BCAST_COL_LREG_DATA0,
        p_sfpu::sfpmem::DEFAULT,
        ADDR_MOD_7,
        0 /*done*/,
        addr + BCAST_LEFT_EVEN /*dest_reg_addr*/);
    TT_SFPLOAD(
        BCAST_COL_LREG_DATA1, p_sfpu::sfpmem::DEFAULT, ADDR_MOD_7, 0 /*done*/, addr + BCAST_LEFT_ODD /*dest_reg_addr*/);
    TT_SFPLOAD(
        BCAST_COL_LREG_DATA2,
        p_sfpu::sfpmem::DEFAULT,
        ADDR_MOD_7,
        0 /*done*/,
        addr + BCAST_RIGHT_EVEN /*dest_reg_addr*/);
    TT_SFPLOAD(
        BCAST_COL_LREG_DATA3,
        p_sfpu::sfpmem::DEFAULT,
        ADDR_MOD_7,
        0 /*done*/,
        addr + BCAST_RIGHT_ODD /*dest_reg_addr*/);
}

inline void binary_bcast_col_store_band_(const std::uint32_t addr) {
    TT_SFPSTORE(
        BCAST_COL_LREG_DATA0,
        p_sfpu::sfpmem::DEFAULT,
        ADDR_MOD_7,
        0 /*done*/,
        addr + BCAST_LEFT_EVEN /*dest_reg_addr*/);
    TT_SFPSTORE(
        BCAST_COL_LREG_DATA1, p_sfpu::sfpmem::DEFAULT, ADDR_MOD_7, 0 /*done*/, addr + BCAST_LEFT_ODD /*dest_reg_addr*/);
    TT_SFPSTORE(
        BCAST_COL_LREG_DATA2,
        p_sfpu::sfpmem::DEFAULT,
        ADDR_MOD_7,
        0 /*done*/,
        addr + BCAST_RIGHT_EVEN /*dest_reg_addr*/);
    TT_SFPSTORE(
        BCAST_COL_LREG_DATA3,
        p_sfpu::sfpmem::DEFAULT,
        ADDR_MOD_7,
        0 /*done*/,
        addr + BCAST_RIGHT_ODD /*dest_reg_addr*/);
}

inline void binary_bcast_col_stage3_prefetch_(const std::uint32_t data_addr) {
    constexpr std::uint32_t B = BCAST_COL_LREG_BCAST;
    constexpr std::uint32_t T = BCAST_COL_LREG_TMP;
    constexpr std::uint32_t ROT = BCAST_SFPSHFT2_MOD1_ROTATE_COLS;

    TTI_SFPSHFT2(0 /*imm12*/, B, T, ROT);
    TT_SFPLOAD(
        BCAST_COL_LREG_DATA0,
        p_sfpu::sfpmem::DEFAULT,
        ADDR_MOD_7,
        0 /*done*/,
        data_addr + BCAST_LEFT_EVEN /*dest_reg_addr*/);
    TTI_SFPSHFT2(0 /*imm12*/, T, T, ROT);
    TT_SFPLOAD(
        BCAST_COL_LREG_DATA1,
        p_sfpu::sfpmem::DEFAULT,
        ADDR_MOD_7,
        0 /*done*/,
        data_addr + BCAST_LEFT_ODD /*dest_reg_addr*/);
    TTI_SFPSHFT2(0 /*imm12*/, T, T, ROT);
    TT_SFPLOAD(
        BCAST_COL_LREG_DATA2,
        p_sfpu::sfpmem::DEFAULT,
        ADDR_MOD_7,
        0 /*done*/,
        data_addr + BCAST_RIGHT_EVEN /*dest_reg_addr*/);
    TTI_SFPSHFT2(0 /*imm12*/, T, T, ROT);
    TT_SFPLOAD(
        BCAST_COL_LREG_DATA3,
        p_sfpu::sfpmem::DEFAULT,
        ADDR_MOD_7,
        0 /*done*/,
        data_addr + BCAST_RIGHT_ODD /*dest_reg_addr*/);
}

template <std::uint32_t B, std::uint32_t T>
inline void binary_bcast_col_stage3_nops_() {
    constexpr std::uint32_t ROT = BCAST_SFPSHFT2_MOD1_ROTATE_COLS;

    TTI_SFPSHFT2(0 /*imm12*/, B, T, ROT);
    TTI_SFPNOP(0 /*srcs_wr_done*/, 0 /*srcs_rd_done*/, 0 /*dest_done*/);
    TTI_SFPSHFT2(0 /*imm12*/, T, T, ROT);
    TTI_SFPNOP(0 /*srcs_wr_done*/, 0 /*srcs_rd_done*/, 0 /*dest_done*/);
    TTI_SFPSHFT2(0 /*imm12*/, T, T, ROT);
    TTI_SFPNOP(0 /*srcs_wr_done*/, 0 /*srcs_rd_done*/, 0 /*dest_done*/);
    TTI_SFPSHFT2(0 /*imm12*/, T, T, ROT);
    TTI_SFPNOP(0 /*srcs_wr_done*/, 0 /*srcs_rd_done*/, 0 /*dest_done*/);
}

inline void binary_bcast_col_band_(
    const std::uint32_t bcast_addr, const std::uint32_t data_addr, const std::uint32_t out_addr) {
    // SFPU col 0 = tile col 0 of the band's 4 rows
    TT_SFPLOAD(
        BCAST_COL_LREG_BCAST,
        p_sfpu::sfpmem::DEFAULT,
        ADDR_MOD_7,
        0 /*done*/,
        bcast_addr + BCAST_LEFT_EVEN /*dest_reg_addr*/);
    // binary_bcast_col_fold_
    binary_bcast_replay_<BCAST_COL_FOLD_REPLAY_SLOT, BCAST_COL_FOLD_REPLAY_LEN>();

    // Stage 3: fold distance 4; the data loads fill each shift's latency slot
    binary_bcast_col_stage3_prefetch_(data_addr);

    // binary_bcast_col_op_
    binary_bcast_replay_<BCAST_COL_OP_REPLAY_SLOT, BCAST_COL_OP_REPLAY_LEN>();

    binary_bcast_col_store_band_(out_addr);
}

// Transpose to row order, binop against hoisted bcast row 0, transpose back
template <BinaryOp BINOP>
inline void binary_bcast_row_op_() {
    constexpr std::uint32_t D = BCAST_ROW_LREG_DATA;
    constexpr std::uint32_t B = BCAST_ROW_LREG_BCAST;

    TTI_SFPTRANSP;

    // Never write LREG4-7 so the next transpose restores the hoisted bcast rows
    binary_bcast_op_<BINOP, D + 0 /*DST*/, B>();
    binary_bcast_op_<BINOP, D + 1 /*DST*/, B>();
    binary_bcast_op_<BINOP, D + 2 /*DST*/, B>();
    binary_bcast_op_<BINOP, D + 3 /*DST*/, B>();

    TTI_SFPTRANSP;
}

// Bcast rows 0-3 into LREG4-7, hoisted for the whole tile
inline void binary_bcast_row_hoist_(const std::uint32_t bcast_addr) {
    constexpr std::uint32_t B0 = BCAST_ROW_LREG_BCAST + 0;
    constexpr std::uint32_t B1 = BCAST_ROW_LREG_BCAST + 1;
    constexpr std::uint32_t B2 = BCAST_ROW_LREG_BCAST + 2;
    constexpr std::uint32_t B3 = BCAST_ROW_LREG_BCAST + 3;

    TT_SFPLOAD(B0, p_sfpu::sfpmem::DEFAULT, ADDR_MOD_7, 0 /*done*/, bcast_addr + BCAST_LEFT_EVEN /*dest_reg_addr*/);
    TT_SFPLOAD(B1, p_sfpu::sfpmem::DEFAULT, ADDR_MOD_7, 0 /*done*/, bcast_addr + BCAST_LEFT_ODD /*dest_reg_addr*/);
    TT_SFPLOAD(B2, p_sfpu::sfpmem::DEFAULT, ADDR_MOD_7, 0 /*done*/, bcast_addr + BCAST_RIGHT_EVEN /*dest_reg_addr*/);
    TT_SFPLOAD(B3, p_sfpu::sfpmem::DEFAULT, ADDR_MOD_7, 0 /*done*/, bcast_addr + BCAST_RIGHT_ODD /*dest_reg_addr*/);
}

inline void binary_bcast_row_band_(const std::uint32_t data_addr, const std::uint32_t out_addr) {
    constexpr std::uint32_t D0 = BCAST_ROW_LREG_DATA + 0;
    constexpr std::uint32_t D1 = BCAST_ROW_LREG_DATA + 1;
    constexpr std::uint32_t D2 = BCAST_ROW_LREG_DATA + 2;
    constexpr std::uint32_t D3 = BCAST_ROW_LREG_DATA + 3;

    TT_SFPLOAD(D0, p_sfpu::sfpmem::DEFAULT, ADDR_MOD_7, 0 /*done*/, data_addr + BCAST_LEFT_EVEN /*dest_reg_addr*/);
    TT_SFPLOAD(D1, p_sfpu::sfpmem::DEFAULT, ADDR_MOD_7, 0 /*done*/, data_addr + BCAST_LEFT_ODD /*dest_reg_addr*/);
    TT_SFPLOAD(D2, p_sfpu::sfpmem::DEFAULT, ADDR_MOD_7, 0 /*done*/, data_addr + BCAST_RIGHT_EVEN /*dest_reg_addr*/);
    TT_SFPLOAD(D3, p_sfpu::sfpmem::DEFAULT, ADDR_MOD_7, 0 /*done*/, data_addr + BCAST_RIGHT_ODD /*dest_reg_addr*/);

    // binary_bcast_row_op_
    binary_bcast_replay_<BCAST_ROW_OP_REPLAY_SLOT, BCAST_ROW_OP_REPLAY_LEN>();

    TT_SFPSTORE(D0, p_sfpu::sfpmem::DEFAULT, ADDR_MOD_7, 0 /*done*/, out_addr + BCAST_LEFT_EVEN /*dest_reg_addr*/);
    TT_SFPSTORE(D1, p_sfpu::sfpmem::DEFAULT, ADDR_MOD_7, 0 /*done*/, out_addr + BCAST_LEFT_ODD /*dest_reg_addr*/);
    TT_SFPSTORE(D2, p_sfpu::sfpmem::DEFAULT, ADDR_MOD_7, 0 /*done*/, out_addr + BCAST_RIGHT_EVEN /*dest_reg_addr*/);
    TT_SFPSTORE(D3, p_sfpu::sfpmem::DEFAULT, ADDR_MOD_7, 0 /*done*/, out_addr + BCAST_RIGHT_ODD /*dest_reg_addr*/);
}

/**
 * @brief Records the per-band replay bodies once (and, for COL, builds the col-0 mask in LREG6).
 *
 * @note Re-run after any op that records into math replay bank 0 slots 0..13 (COL) / 0..5 (ROW) or,
 *       for COL, writes LREG6 (a ROW binary_bcast call does both).
 */
template <BinaryOp BINOP, BroadcastType DIM>
inline void init_binary_bcast() {
    static_assert(DIM == BroadcastType::COL || DIM == BroadcastType::ROW, "binary_bcast only supports COL and ROW");

    if constexpr (DIM == BroadcastType::COL) {
        binary_bcast_build_col0_mask_();
        load_replay_buf<BCAST_COL_FOLD_REPLAY_SLOT, BCAST_COL_FOLD_REPLAY_LEN>([] { binary_bcast_col_fold_(); });
        load_replay_buf<BCAST_COL_OP_REPLAY_SLOT, BCAST_COL_OP_REPLAY_LEN>([] { binary_bcast_col_op_<BINOP>(); });
    } else {
        load_replay_buf<BCAST_ROW_OP_REPLAY_SLOT, BCAST_ROW_OP_REPLAY_LEN>([] { binary_bcast_row_op_<BINOP>(); });
    }
}

/**
 * @brief out = data OP bcast[r][0] (COL) or data OP bcast[0][c] (ROW) over one whole 32x32 Dest tile.
 *
 * @tparam BINOP ADD/SUB/MUL, float operands only.
 * @note Call once per tile under VectorMode::None, after @ref init_binary_bcast with the same template
 *       args. Overwrites LREG0-5 (COL) or LREG0-7 (ROW); the output tile may alias either input.
 */
template <BinaryOp BINOP, BroadcastType DIM>
inline void calculate_binary_bcast(
    const std::uint32_t dst_index_data, const std::uint32_t dst_index_bcast, const std::uint32_t dst_index_out) {
    static_assert(DIM == BroadcastType::COL || DIM == BroadcastType::ROW, "binary_bcast only supports COL and ROW");

    const std::uint32_t data_base = dst_index_data * BCAST_DEST_TILE_STRIDE;
    const std::uint32_t bcast_base = dst_index_bcast * BCAST_DEST_TILE_STRIDE;
    const std::uint32_t out_base = dst_index_out * BCAST_DEST_TILE_STRIDE;

    if constexpr (DIM == BroadcastType::COL) {
        for (std::uint32_t face_pair = 0; face_pair < BCAST_FACE_PAIRS; face_pair++) {
            for (std::uint32_t band = 0; band < BCAST_BANDS_PER_FACE_PAIR; band++) {
                const std::uint32_t offset = face_pair * BCAST_FACE_PAIR_STRIDE + band * BCAST_ROW_BAND_STRIDE;
                binary_bcast_col_band_(
                    bcast_base + offset /*bcast_addr*/,
                    data_base + offset /*data_addr*/,
                    out_base + offset /*out_addr*/);
            }
        }
    } else {
        binary_bcast_row_hoist_(bcast_base);

        for (std::uint32_t face_pair = 0; face_pair < BCAST_FACE_PAIRS; face_pair++) {
            for (std::uint32_t band = 0; band < BCAST_BANDS_PER_FACE_PAIR; band++) {
                const std::uint32_t offset = face_pair * BCAST_FACE_PAIR_STRIDE + band * BCAST_ROW_BAND_STRIDE;
                binary_bcast_row_band_(data_base + offset /*data_addr*/, out_base + offset /*out_addr*/);
            }
        }
    }
}

// Compute API entry points (sfpu_{add,sub,mul}_bcast_{col,row}, as named on Blackhole / Wormhole).
// There one init per broadcast dim serves ADD, SUB and MUL; here the binop is recorded into the
// replay body, so each call records it (init_binary_bcast) before running the tile.

template <BroadcastType DIM>
inline void _sfpu_binary_bcast_init_() {
    static_assert(DIM == BroadcastType::COL || DIM == BroadcastType::ROW, "binary_bcast only supports COL and ROW");
}

template <BinaryOp BINOP, BroadcastType DIM>
inline void _calculate_sfpu_binary_bcast_full_tile_(
    const std::uint32_t dst_index_data, const std::uint32_t dst_index_bcast, const std::uint32_t dst_index_out) {
    init_binary_bcast<BINOP, DIM>();
    calculate_binary_bcast<BINOP, DIM>(dst_index_data, dst_index_bcast, dst_index_out);
}

// ============================================================================
// Partial-tile column broadcast
// ============================================================================

/**
 * @brief out = data OP bcast[r][0] over tile rows 0..15 (the Compute API's VectorMode::R).
 *
 * @tparam BINOP ADD/SUB/MUL, float operands only.
 * @note Rows 16..31 of all three tiles are neither read nor written. Call once per tile under
 *       VectorMode::None; records its own replay bodies, so no separate init is needed.
 *       Overwrites LREG0-6.
 */
template <BinaryOp BINOP>
inline void _calculate_sfpu_binary_bcast_col_rows_0_15_(
    const std::uint32_t dst_index_data, const std::uint32_t dst_index_bcast, const std::uint32_t dst_index_out) {
    init_binary_bcast<BINOP, BroadcastType::COL>();

    const std::uint32_t data_base = dst_index_data * BCAST_DEST_TILE_STRIDE;
    const std::uint32_t bcast_base = dst_index_bcast * BCAST_DEST_TILE_STRIDE;
    const std::uint32_t out_base = dst_index_out * BCAST_DEST_TILE_STRIDE;

    // Face pair 0 alone: faces 0 and 1 hold tile rows 0..15.
    for (std::uint32_t band = 0; band < BCAST_BANDS_PER_FACE_PAIR; band++) {
        const std::uint32_t offset = band * BCAST_ROW_BAND_STRIDE;
        binary_bcast_col_band_(
            bcast_base + offset /*bcast_addr*/, data_base + offset /*data_addr*/, out_base + offset /*out_addr*/);
    }
}

/**
 * @brief out = data OP bcast[r][0] over one 4-row band: data rows 4 * data_band .. +3, all 32
 *        columns, combined with column 0 rows 4 * bcast_band .. +3 of the bcast tile.
 *
 * @tparam BINOP ADD/SUB/MUL, float operands only.
 * @note Bands are 0..3 (faces 0 and 1, i.e. tile rows 0..15); the caller range-checks them.
 *       Nothing outside the band is read or written, so one column tile can carry several 4-row
 *       scalars for one data band. Call under VectorMode::None; overwrites LREG0-6.
 */
template <BinaryOp BINOP>
inline void _calculate_sfpu_binary_bcast_col_band_(
    const std::uint32_t dst_index_data,
    const std::uint32_t dst_index_bcast,
    const std::uint32_t dst_index_out,
    const std::uint32_t data_band,
    const std::uint32_t bcast_band) {
    init_binary_bcast<BINOP, BroadcastType::COL>();

    const std::uint32_t data_offset = data_band * BCAST_ROW_BAND_STRIDE;

    binary_bcast_col_band_(
        dst_index_bcast * BCAST_DEST_TILE_STRIDE + bcast_band * BCAST_ROW_BAND_STRIDE /*bcast_addr*/,
        dst_index_data * BCAST_DEST_TILE_STRIDE + data_offset /*data_addr*/,
        dst_index_out * BCAST_DEST_TILE_STRIDE + data_offset /*out_addr*/);
}

// ============================================================================
// Fused normalisation against column-vector statistics
// ============================================================================
//
// Every form ends in "centre, then scale", so they all run with BinaryOp::MUL recorded in the op
// replay body: its leading SFPOR closes the inverse-standard-deviation broadcast and its four
// SFPMULs are the scaling step. Per band the mean is broadcast first and parked in
// BCAST_COL_LREG_SCRATCH, because the second broadcast overwrites BCAST_COL_LREG_BCAST.

/**
 * @brief Broadcasts the band's mean column into BCAST_COL_LREG_SCRATCH.
 *
 * @tparam PREFETCH_DATA Load the band's four data slots into the data LREGs inside the fold's
 *         stage-3 rotate chain. False when those LREGs already hold live values, which leaves the
 *         chain's latency slots as SFPNOPs.
 */
template <bool PREFETCH_DATA>
inline void normalize_bcast_col_mean_(const std::uint32_t mean_addr, [[maybe_unused]] const std::uint32_t data_addr) {
    constexpr std::uint32_t B = BCAST_COL_LREG_BCAST;
    constexpr std::uint32_t T = BCAST_COL_LREG_TMP;
    constexpr std::uint32_t S = BCAST_COL_LREG_SCRATCH;

    TT_SFPLOAD(B, p_sfpu::sfpmem::DEFAULT, ADDR_MOD_7, 0 /*done*/, mean_addr + BCAST_LEFT_EVEN /*dest_reg_addr*/);
    // binary_bcast_col_fold_
    binary_bcast_replay_<BCAST_COL_FOLD_REPLAY_SLOT, BCAST_COL_FOLD_REPLAY_LEN>();

    if constexpr (PREFETCH_DATA) {
        binary_bcast_col_stage3_prefetch_(data_addr);
    } else {
        binary_bcast_col_stage3_nops_<B, T>();
    }

    TTI_SFPOR(T, B);  // B = mean[row][0] in all 8 cols
    TTI_SFPMOV(B, S, 0 /*instr_mod1*/);
}

/**
 * @brief Finishes a band: (data LREGs - mean) * inv_std[row][0], stored to @p out_addr.
 *
 * @note Expects the band's centred-to-be values in the data LREGs and the broadcast mean in
 *       BCAST_COL_LREG_SCRATCH. Leaves the broadcast inverse standard deviation in
 *       BCAST_COL_LREG_BCAST and the mean in BCAST_COL_LREG_SCRATCH, so a second data tile of the
 *       same band can reuse both.
 */
inline void normalize_bcast_col_centre_and_scale_(const std::uint32_t inv_std_addr, const std::uint32_t out_addr) {
    constexpr std::uint32_t B = BCAST_COL_LREG_BCAST;
    constexpr std::uint32_t T = BCAST_COL_LREG_TMP;
    constexpr std::uint32_t S = BCAST_COL_LREG_SCRATCH;
    constexpr std::uint32_t D0 = BCAST_COL_LREG_DATA0;
    constexpr std::uint32_t D1 = BCAST_COL_LREG_DATA1;
    constexpr std::uint32_t D2 = BCAST_COL_LREG_DATA2;
    constexpr std::uint32_t D3 = BCAST_COL_LREG_DATA3;
    constexpr std::uint32_t ROT = BCAST_SFPSHFT2_MOD1_ROTATE_COLS;
    constexpr std::uint32_t NEG_C = BCAST_MAD_MOD1_NEGATE_C;

    TT_SFPLOAD(B, p_sfpu::sfpmem::DEFAULT, ADDR_MOD_7, 0 /*done*/, inv_std_addr + BCAST_LEFT_EVEN /*dest_reg_addr*/);
    // binary_bcast_col_fold_
    binary_bcast_replay_<BCAST_COL_FOLD_REPLAY_SLOT, BCAST_COL_FOLD_REPLAY_LEN>();

    // Stage 3 of the inverse-standard-deviation broadcast; the four centring subtractions fill the
    // rotate chain's latency slots.
    TTI_SFPSHFT2(0 /*imm12*/, B, T, ROT);
    TTI_SFPADD(p_sfpu::LCONST_1, D0, S, D0, NEG_C);
    TTI_SFPSHFT2(0 /*imm12*/, T, T, ROT);
    TTI_SFPADD(p_sfpu::LCONST_1, D1, S, D1, NEG_C);
    TTI_SFPSHFT2(0 /*imm12*/, T, T, ROT);
    TTI_SFPADD(p_sfpu::LCONST_1, D2, S, D2, NEG_C);
    TTI_SFPSHFT2(0 /*imm12*/, T, T, ROT);
    TTI_SFPADD(p_sfpu::LCONST_1, D3, S, D3, NEG_C);

    // binary_bcast_col_op_<BinaryOp::MUL>: close the broadcast, then scale all four slots
    binary_bcast_replay_<BCAST_COL_OP_REPLAY_SLOT, BCAST_COL_OP_REPLAY_LEN>();

    binary_bcast_col_store_band_(out_addr);
}

/**
 * @brief out = (data - mean[r][0]) * inv_std[r][0] over one whole 32x32 Dest tile.
 *
 * @note Call once per tile under VectorMode::None; records its own replay bodies and lane mask, so
 *       no separate init is needed. Overwrites LREG0-7; the output tile may alias the data tile.
 */
inline void _calculate_sfpu_normalize_bcast_col_full_tile_(
    const std::uint32_t dst_index_data,
    const std::uint32_t dst_index_mean,
    const std::uint32_t dst_index_out,
    const std::uint32_t dst_index_inv_std) {
    init_binary_bcast<BinaryOp::MUL, BroadcastType::COL>();

    const std::uint32_t data_base = dst_index_data * BCAST_DEST_TILE_STRIDE;
    const std::uint32_t mean_base = dst_index_mean * BCAST_DEST_TILE_STRIDE;
    const std::uint32_t inv_std_base = dst_index_inv_std * BCAST_DEST_TILE_STRIDE;
    const std::uint32_t out_base = dst_index_out * BCAST_DEST_TILE_STRIDE;

    for (std::uint32_t face_pair = 0; face_pair < BCAST_FACE_PAIRS; face_pair++) {
        for (std::uint32_t band = 0; band < BCAST_BANDS_PER_FACE_PAIR; band++) {
            const std::uint32_t offset = face_pair * BCAST_FACE_PAIR_STRIDE + band * BCAST_ROW_BAND_STRIDE;

            normalize_bcast_col_mean_<true /*PREFETCH_DATA*/>(mean_base + offset, data_base + offset);
            normalize_bcast_col_centre_and_scale_(inv_std_base + offset, out_base + offset);
        }
    }
}

/**
 * @brief (data - mean[r][0]) * inv_std[r][0] applied in place to two whole 32x32 Dest tiles, with
 *        each band's two statistic broadcasts computed once and reused.
 *
 * @note Both data tiles are written in place; @p dst_index_out is unused, as on Blackhole. Call
 *       once per tile pair under VectorMode::None; records its own replay bodies and lane mask.
 *       Overwrites LREG0-7.
 */
inline void _calculate_sfpu_normalize_bcast_col_two_tiles_(
    const std::uint32_t dst_index_data,
    const std::uint32_t dst_index_second_data,
    [[maybe_unused]] const std::uint32_t dst_index_out,
    const std::uint32_t dst_index_mean,
    const std::uint32_t dst_index_inv_std) {
    constexpr std::uint32_t B = BCAST_COL_LREG_BCAST;
    constexpr std::uint32_t S = BCAST_COL_LREG_SCRATCH;
    constexpr std::uint32_t D0 = BCAST_COL_LREG_DATA0;
    constexpr std::uint32_t D1 = BCAST_COL_LREG_DATA1;
    constexpr std::uint32_t D2 = BCAST_COL_LREG_DATA2;
    constexpr std::uint32_t D3 = BCAST_COL_LREG_DATA3;
    constexpr std::uint32_t NEG_C = BCAST_MAD_MOD1_NEGATE_C;

    init_binary_bcast<BinaryOp::MUL, BroadcastType::COL>();

    const std::uint32_t first_base = dst_index_data * BCAST_DEST_TILE_STRIDE;
    const std::uint32_t second_base = dst_index_second_data * BCAST_DEST_TILE_STRIDE;
    const std::uint32_t mean_base = dst_index_mean * BCAST_DEST_TILE_STRIDE;
    const std::uint32_t inv_std_base = dst_index_inv_std * BCAST_DEST_TILE_STRIDE;

    for (std::uint32_t face_pair = 0; face_pair < BCAST_FACE_PAIRS; face_pair++) {
        for (std::uint32_t band = 0; band < BCAST_BANDS_PER_FACE_PAIR; band++) {
            const std::uint32_t offset = face_pair * BCAST_FACE_PAIR_STRIDE + band * BCAST_ROW_BAND_STRIDE;

            normalize_bcast_col_mean_<true /*PREFETCH_DATA*/>(mean_base + offset, first_base + offset);
            normalize_bcast_col_centre_and_scale_(inv_std_base + offset, first_base + offset);

            // Both broadcasts are still live: the mean in S, the inverse standard deviation in B.
            binary_bcast_col_load_band_(second_base + offset);
            TTI_SFPADD(p_sfpu::LCONST_1, D0, S, D0, NEG_C);
            TTI_SFPADD(p_sfpu::LCONST_1, D1, S, D1, NEG_C);
            TTI_SFPADD(p_sfpu::LCONST_1, D2, S, D2, NEG_C);
            TTI_SFPADD(p_sfpu::LCONST_1, D3, S, D3, NEG_C);
            TTI_SFPMUL(D0, B, p_sfpu::LCONST_0, D0, 0 /*instr_mod1*/);
            TTI_SFPMUL(D1, B, p_sfpu::LCONST_0, D1, 0 /*instr_mod1*/);
            TTI_SFPMUL(D2, B, p_sfpu::LCONST_0, D2, 0 /*instr_mod1*/);
            TTI_SFPMUL(D3, B, p_sfpu::LCONST_0, D3, 0 /*instr_mod1*/);
            binary_bcast_col_store_band_(second_base + offset);
        }
    }
}

/**
 * @brief out = (data + residual - mean[r][0]) * inv_std[r][0] over one whole 32x32 Dest tile.
 *
 * @note Call once per tile under VectorMode::None; records its own replay bodies and lane mask.
 *       Overwrites LREG0-7; the output tile may alias either input.
 */
inline void _calculate_sfpu_residual_normalize_bcast_col_full_tile_(
    const std::uint32_t dst_index_data,
    const std::uint32_t dst_index_residual,
    const std::uint32_t dst_index_out,
    const std::uint32_t dst_index_mean,
    const std::uint32_t dst_index_inv_std) {
    constexpr std::uint32_t B = BCAST_COL_LREG_BCAST;
    constexpr std::uint32_t T = BCAST_COL_LREG_TMP;
    constexpr std::uint32_t S = BCAST_COL_LREG_SCRATCH;
    constexpr std::uint32_t D0 = BCAST_COL_LREG_DATA0;
    constexpr std::uint32_t D1 = BCAST_COL_LREG_DATA1;
    constexpr std::uint32_t D2 = BCAST_COL_LREG_DATA2;
    constexpr std::uint32_t D3 = BCAST_COL_LREG_DATA3;

    init_binary_bcast<BinaryOp::MUL, BroadcastType::COL>();

    const std::uint32_t data_base = dst_index_data * BCAST_DEST_TILE_STRIDE;
    const std::uint32_t residual_base = dst_index_residual * BCAST_DEST_TILE_STRIDE;
    const std::uint32_t mean_base = dst_index_mean * BCAST_DEST_TILE_STRIDE;
    const std::uint32_t inv_std_base = dst_index_inv_std * BCAST_DEST_TILE_STRIDE;
    const std::uint32_t out_base = dst_index_out * BCAST_DEST_TILE_STRIDE;

    for (std::uint32_t face_pair = 0; face_pair < BCAST_FACE_PAIRS; face_pair++) {
        for (std::uint32_t band = 0; band < BCAST_BANDS_PER_FACE_PAIR; band++) {
            const std::uint32_t offset = face_pair * BCAST_FACE_PAIR_STRIDE + band * BCAST_ROW_BAND_STRIDE;
            const std::uint32_t residual_addr = residual_base + offset;

            binary_bcast_col_load_band_(data_base + offset);

            // Only three LREGs are free beside the data, so the fourth residual slot reloads B after
            // the add that reads it.
            TT_SFPLOAD(
                B, p_sfpu::sfpmem::DEFAULT, ADDR_MOD_7, 0 /*done*/, residual_addr + BCAST_LEFT_EVEN /*dest_reg_addr*/);
            TT_SFPLOAD(
                T, p_sfpu::sfpmem::DEFAULT, ADDR_MOD_7, 0 /*done*/, residual_addr + BCAST_LEFT_ODD /*dest_reg_addr*/);
            TT_SFPLOAD(
                S, p_sfpu::sfpmem::DEFAULT, ADDR_MOD_7, 0 /*done*/, residual_addr + BCAST_RIGHT_EVEN /*dest_reg_addr*/);
            TTI_SFPADD(p_sfpu::LCONST_1, D0, B, D0, 0 /*instr_mod1*/);
            TT_SFPLOAD(
                B, p_sfpu::sfpmem::DEFAULT, ADDR_MOD_7, 0 /*done*/, residual_addr + BCAST_RIGHT_ODD /*dest_reg_addr*/);
            TTI_SFPADD(p_sfpu::LCONST_1, D1, T, D1, 0 /*instr_mod1*/);
            TTI_SFPADD(p_sfpu::LCONST_1, D2, S, D2, 0 /*instr_mod1*/);
            TTI_SFPADD(p_sfpu::LCONST_1, D3, B, D3, 0 /*instr_mod1*/);

            normalize_bcast_col_mean_<false /*PREFETCH_DATA*/>(mean_base + offset, 0 /*data_addr*/);
            normalize_bcast_col_centre_and_scale_(inv_std_base + offset, out_base + offset);
        }
    }
}

// ============================================================================
// Fused normalisation against scalar statistics
// ============================================================================
//
// Element [0][0] of a statistics tile reaches all 32 lanes in two steps:
//   1. the column fold replicates SFPU col 0 across the 8 columns of each 4-lane sub-row, leaving
//      sub-row i holding tile[i][0];
//   2. SFPTRANSP swaps the LREG index with the sub-row index inside {LREG0-3} and {LREG4-7}, so
//      filling a whole group with copies of one register leaves that group's first register holding
//      the register's sub-row 0 - tile[0][0] - in all 32 lanes.
// The fold's bitwise mask is what keeps an Inf or NaN in the statistics tile's unused columns out of
// the result; multiplying by a 0/1 mask would turn one into a NaN and then spread it.
//
// Both scalars are broadcast under one SFPTRANSP by filling {LREG0-3} with the mean and {LREG4-7}
// with the inverse standard deviation, which is also what retires the col-0 lane mask in LREG6.

constexpr std::uint32_t BCAST_SCALAR_LREG_MEAN = p_sfpu::LREG6;
constexpr std::uint32_t BCAST_SCALAR_LREG_INV_STD = p_sfpu::LREG7;

/**
 * @brief Broadcasts column 0 of the tile at @p addr into every lane of SRC.
 *
 * The fold, the stage-3 rotate and the final OR that the mean and the inverse standard deviation
 * each run; only the register pair and the address differ. SRC and TMP must sit in the same
 * transpose group.
 *
 * @note Inlined: the register indices are instruction immediates, so an out-of-line copy fails to
 *       build. @ref binary_bcast_build_col0_mask_ must have run, leaving the mask in MASK.
 */
template <std::uint32_t SRC, std::uint32_t TMP, std::uint32_t MASK>
inline __attribute__((always_inline)) void broadcast_col0_(const std::uint32_t addr) {
    TT_SFPLOAD(SRC, p_sfpu::sfpmem::DEFAULT, ADDR_MOD_7, 0 /*done*/, addr + BCAST_LEFT_EVEN /*dest_reg_addr*/);
    binary_bcast_col_fold_regs_<SRC, TMP, MASK>();
    binary_bcast_col_stage3_nops_<SRC, TMP>();
    TTI_SFPOR(TMP, SRC);
}

/**
 * @brief Parks mean[0][0] in BCAST_SCALAR_LREG_MEAN and inv_std[0][0] in BCAST_SCALAR_LREG_INV_STD,
 *        each replicated to all 32 lanes.
 *
 * @note Overwrites LREG0-7, the col-0 lane mask included.
 */
inline void normalize_bcast_scalar_load_(const std::uint32_t mean_addr, const std::uint32_t inv_std_addr) {
    constexpr std::uint32_t M = BCAST_COL_LREG_MASK;
    // Group {LREG0-3} carries the mean through the transpose, group {LREG4-7} the inverse standard
    // deviation; each fold scratches inside its own group.
    constexpr std::uint32_t MEAN_SRC = p_sfpu::LREG0;
    constexpr std::uint32_t MEAN_TMP = p_sfpu::LREG2;
    constexpr std::uint32_t INV_STD_SRC = p_sfpu::LREG4;
    constexpr std::uint32_t INV_STD_TMP = p_sfpu::LREG5;

    binary_bcast_build_col0_mask_();

    broadcast_col0_<MEAN_SRC, MEAN_TMP, M>(mean_addr);
    broadcast_col0_<INV_STD_SRC, INV_STD_TMP, M>(inv_std_addr);

    // Fill each transpose group with its statistic. This retires the lane mask in LREG6.
    TTI_SFPMOV(MEAN_SRC, p_sfpu::LREG1, 0 /*instr_mod1*/);
    TTI_SFPMOV(MEAN_SRC, p_sfpu::LREG2, 0 /*instr_mod1*/);
    TTI_SFPMOV(MEAN_SRC, p_sfpu::LREG3, 0 /*instr_mod1*/);
    TTI_SFPMOV(INV_STD_SRC, p_sfpu::LREG5, 0 /*instr_mod1*/);
    TTI_SFPMOV(INV_STD_SRC, p_sfpu::LREG6, 0 /*instr_mod1*/);
    TTI_SFPMOV(INV_STD_SRC, p_sfpu::LREG7, 0 /*instr_mod1*/);
    TTI_SFPTRANSP;

    TTI_SFPMOV(MEAN_SRC, BCAST_SCALAR_LREG_MEAN, 0 /*instr_mod1*/);
    TTI_SFPMOV(INV_STD_SRC, BCAST_SCALAR_LREG_INV_STD, 0 /*instr_mod1*/);
}

inline void normalize_bcast_scalar_band_(const std::uint32_t data_addr, const std::uint32_t out_addr) {
    constexpr std::uint32_t D0 = BCAST_COL_LREG_DATA0;
    constexpr std::uint32_t D1 = BCAST_COL_LREG_DATA1;
    constexpr std::uint32_t D2 = BCAST_COL_LREG_DATA2;
    constexpr std::uint32_t D3 = BCAST_COL_LREG_DATA3;
    constexpr std::uint32_t MEAN = BCAST_SCALAR_LREG_MEAN;
    constexpr std::uint32_t INV_STD = BCAST_SCALAR_LREG_INV_STD;
    constexpr std::uint32_t NEG_C = BCAST_MAD_MOD1_NEGATE_C;

    binary_bcast_col_load_band_(data_addr);

    TTI_SFPADD(p_sfpu::LCONST_1, D0, MEAN, D0, NEG_C);
    TTI_SFPADD(p_sfpu::LCONST_1, D1, MEAN, D1, NEG_C);
    TTI_SFPADD(p_sfpu::LCONST_1, D2, MEAN, D2, NEG_C);
    TTI_SFPADD(p_sfpu::LCONST_1, D3, MEAN, D3, NEG_C);

    TTI_SFPMUL(D0, INV_STD, p_sfpu::LCONST_0, D0, 0 /*instr_mod1*/);
    TTI_SFPMUL(D1, INV_STD, p_sfpu::LCONST_0, D1, 0 /*instr_mod1*/);
    TTI_SFPMUL(D2, INV_STD, p_sfpu::LCONST_0, D2, 0 /*instr_mod1*/);
    TTI_SFPMUL(D3, INV_STD, p_sfpu::LCONST_0, D3, 0 /*instr_mod1*/);

    binary_bcast_col_store_band_(out_addr);
}

/**
 * @brief out = (data - mean[0][0]) * inv_std[0][0] over one whole 32x32 Dest tile.
 *
 * @note Only element [0][0] of each statistics tile is read. Call once per tile under
 *       VectorMode::None; uses no replay buffer. Overwrites LREG0-7 including the col-0 lane mask,
 *       which every Quasar column-broadcast call rebuilds for itself. The output tile may alias the
 *       data tile, but not either statistics tile.
 */
inline void _calculate_sfpu_normalize_bcast_scalar_full_tile_(
    const std::uint32_t dst_index_data,
    const std::uint32_t dst_index_mean,
    const std::uint32_t dst_index_out,
    const std::uint32_t dst_index_inv_std) {
    const std::uint32_t data_base = dst_index_data * BCAST_DEST_TILE_STRIDE;
    const std::uint32_t out_base = dst_index_out * BCAST_DEST_TILE_STRIDE;

    // The statistics are invariant across all eight row bands, so broadcast them once.
    normalize_bcast_scalar_load_(
        dst_index_mean * BCAST_DEST_TILE_STRIDE /*mean_addr*/,
        dst_index_inv_std * BCAST_DEST_TILE_STRIDE /*inv_std_addr*/);

    for (std::uint32_t face_pair = 0; face_pair < BCAST_FACE_PAIRS; face_pair++) {
        for (std::uint32_t band = 0; band < BCAST_BANDS_PER_FACE_PAIR; band++) {
            const std::uint32_t offset = face_pair * BCAST_FACE_PAIR_STRIDE + band * BCAST_ROW_BAND_STRIDE;
            normalize_bcast_scalar_band_(data_base + offset /*data_addr*/, out_base + offset /*out_addr*/);
        }
    }
}

// ============================================================================
// Pre-broadcast column-fill and normalisation stubs (unsupported on Quasar)
// ============================================================================
//
// The pre-broadcast column-fill and fused normalisation helpers (sfpu_bcast_col_fill and
// sfpu_*normalize_prebcast_col*) are not ported to Quasar. The Compute API keeps their entry
// points on every arch; a kernel that calls one fails to build.
[[gnu::error("sfpu_*normalize_prebcast_col* is not supported on Quasar")]] void
sfpu_normalize_prebcast_col_is_not_supported_on_quasar();

[[gnu::error("sfpu_bcast_col_fill is not supported on Quasar")]] void sfpu_bcast_col_fill_is_not_supported_on_quasar();

template <bool NEGATE = false>
inline void _calculate_sfpu_bcast_col_fill_(
    [[maybe_unused]] const std::uint32_t dst_index_col,
    [[maybe_unused]] const std::uint32_t unused_in1,
    [[maybe_unused]] const std::uint32_t unused_out) {
    sfpu_bcast_col_fill_is_not_supported_on_quasar();
}

inline void _calculate_sfpu_normalize_prebcast_col_full_tile_(
    [[maybe_unused]] const std::uint32_t dst_index_data,
    [[maybe_unused]] const std::uint32_t dst_index_neg_mean,
    [[maybe_unused]] const std::uint32_t dst_index_out,
    [[maybe_unused]] const std::uint32_t dst_index_inv_std) {
    sfpu_normalize_prebcast_col_is_not_supported_on_quasar();
}

inline void _calculate_sfpu_normalize_prebcast_col_two_tiles_(
    [[maybe_unused]] const std::uint32_t dst_index_data,
    [[maybe_unused]] const std::uint32_t dst_index_second_data,
    [[maybe_unused]] const std::uint32_t dst_index_out,
    [[maybe_unused]] const std::uint32_t dst_index_neg_mean,
    [[maybe_unused]] const std::uint32_t dst_index_inv_std) {
    sfpu_normalize_prebcast_col_is_not_supported_on_quasar();
}

inline void _calculate_sfpu_residual_normalize_prebcast_col_full_tile_(
    [[maybe_unused]] const std::uint32_t dst_index_data,
    [[maybe_unused]] const std::uint32_t dst_index_residual,
    [[maybe_unused]] const std::uint32_t dst_index_out,
    [[maybe_unused]] const std::uint32_t dst_index_neg_mean,
    [[maybe_unused]] const std::uint32_t dst_index_inv_std) {
    sfpu_normalize_prebcast_col_is_not_supported_on_quasar();
}

}  // namespace sfpu
}  // namespace ckernel
