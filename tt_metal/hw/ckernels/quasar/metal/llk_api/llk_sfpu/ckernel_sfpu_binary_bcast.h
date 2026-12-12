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
inline void binary_bcast_col_fold_() {
    constexpr std::uint32_t B = BCAST_COL_LREG_BCAST;
    constexpr std::uint32_t T = BCAST_COL_LREG_TMP;
    constexpr std::uint32_t M = BCAST_COL_LREG_MASK;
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

inline void binary_bcast_col_band_(
    const std::uint32_t bcast_addr, const std::uint32_t data_addr, const std::uint32_t out_addr) {
    constexpr std::uint32_t B = BCAST_COL_LREG_BCAST;
    constexpr std::uint32_t T = BCAST_COL_LREG_TMP;
    constexpr std::uint32_t D0 = BCAST_COL_LREG_DATA0;
    constexpr std::uint32_t D1 = BCAST_COL_LREG_DATA1;
    constexpr std::uint32_t D2 = BCAST_COL_LREG_DATA2;
    constexpr std::uint32_t D3 = BCAST_COL_LREG_DATA3;
    constexpr std::uint32_t ROT = BCAST_SFPSHFT2_MOD1_ROTATE_COLS;

    // SFPU col 0 = tile col 0 of the band's 4 rows
    TT_SFPLOAD(B, p_sfpu::sfpmem::DEFAULT, ADDR_MOD_7, 0 /*done*/, bcast_addr + BCAST_LEFT_EVEN /*dest_reg_addr*/);
    // binary_bcast_col_fold_
    binary_bcast_replay_<BCAST_COL_FOLD_REPLAY_SLOT, BCAST_COL_FOLD_REPLAY_LEN>();

    // Stage 3: fold distance 4; the data loads fill each shift's latency slot
    TTI_SFPSHFT2(0 /*imm12*/, B, T, ROT);
    TT_SFPLOAD(D0, p_sfpu::sfpmem::DEFAULT, ADDR_MOD_7, 0 /*done*/, data_addr + BCAST_LEFT_EVEN /*dest_reg_addr*/);
    TTI_SFPSHFT2(0 /*imm12*/, T, T, ROT);
    TT_SFPLOAD(D1, p_sfpu::sfpmem::DEFAULT, ADDR_MOD_7, 0 /*done*/, data_addr + BCAST_LEFT_ODD /*dest_reg_addr*/);
    TTI_SFPSHFT2(0 /*imm12*/, T, T, ROT);
    TT_SFPLOAD(D2, p_sfpu::sfpmem::DEFAULT, ADDR_MOD_7, 0 /*done*/, data_addr + BCAST_RIGHT_EVEN /*dest_reg_addr*/);
    TTI_SFPSHFT2(0 /*imm12*/, T, T, ROT);
    TT_SFPLOAD(D3, p_sfpu::sfpmem::DEFAULT, ADDR_MOD_7, 0 /*done*/, data_addr + BCAST_RIGHT_ODD /*dest_reg_addr*/);
    // binary_bcast_col_op_
    binary_bcast_replay_<BCAST_COL_OP_REPLAY_SLOT, BCAST_COL_OP_REPLAY_LEN>();

    TT_SFPSTORE(D0, p_sfpu::sfpmem::DEFAULT, ADDR_MOD_7, 0 /*done*/, out_addr + BCAST_LEFT_EVEN /*dest_reg_addr*/);
    TT_SFPSTORE(D1, p_sfpu::sfpmem::DEFAULT, ADDR_MOD_7, 0 /*done*/, out_addr + BCAST_LEFT_ODD /*dest_reg_addr*/);
    TT_SFPSTORE(D2, p_sfpu::sfpmem::DEFAULT, ADDR_MOD_7, 0 /*done*/, out_addr + BCAST_RIGHT_EVEN /*dest_reg_addr*/);
    TT_SFPSTORE(D3, p_sfpu::sfpmem::DEFAULT, ADDR_MOD_7, 0 /*done*/, out_addr + BCAST_RIGHT_ODD /*dest_reg_addr*/);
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
template <BinaryOp BINOP, BroadcastType BCAST_DIM>
inline void init_binary_bcast() {
    static_assert(
        BCAST_DIM == BroadcastType::COL || BCAST_DIM == BroadcastType::ROW, "binary_bcast only supports COL and ROW");

    if constexpr (BCAST_DIM == BroadcastType::COL) {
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
template <BinaryOp BINOP, BroadcastType BCAST_DIM>
inline void calculate_binary_bcast(
    const std::uint32_t dst_index_data, const std::uint32_t dst_index_bcast, const std::uint32_t dst_index_out) {
    static_assert(
        BCAST_DIM == BroadcastType::COL || BCAST_DIM == BroadcastType::ROW, "binary_bcast only supports COL and ROW");

    const std::uint32_t data_base = dst_index_data * BCAST_DEST_TILE_STRIDE;
    const std::uint32_t bcast_base = dst_index_bcast * BCAST_DEST_TILE_STRIDE;
    const std::uint32_t out_base = dst_index_out * BCAST_DEST_TILE_STRIDE;

    if constexpr (BCAST_DIM == BroadcastType::COL) {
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

template <BroadcastType BCAST_DIM>
inline void _sfpu_binary_bcast_init_() {
    static_assert(
        BCAST_DIM == BroadcastType::COL || BCAST_DIM == BroadcastType::ROW, "binary_bcast only supports COL and ROW");
}

template <BinaryOp BINOP, BroadcastType BCAST_DIM>
inline void _calculate_sfpu_binary_bcast_full_tile_(
    const std::uint32_t dst_index_data, const std::uint32_t dst_index_bcast, const std::uint32_t dst_index_out) {
    init_binary_bcast<BINOP, BCAST_DIM>();
    calculate_binary_bcast<BINOP, BCAST_DIM>(dst_index_data, dst_index_bcast, dst_index_out);
}

// The fused normalisation kernels (sfpu_*normalize_bcast_*) are not ported to Quasar. The Compute API
// keeps their entry points on every arch; a kernel that calls one fails to build.
[[gnu::error("sfpu_*normalize_bcast_* is not supported on Quasar")]] void
sfpu_normalize_bcast_is_not_supported_on_quasar();

inline void _calculate_sfpu_normalize_bcast_col_full_tile_(
    [[maybe_unused]] const std::uint32_t dst_index_data,
    [[maybe_unused]] const std::uint32_t dst_index_mean,
    [[maybe_unused]] const std::uint32_t dst_index_out,
    [[maybe_unused]] const std::uint32_t dst_index_inv_std) {
    sfpu_normalize_bcast_is_not_supported_on_quasar();
}

inline void _calculate_sfpu_normalize_bcast_col_two_tiles_(
    [[maybe_unused]] const std::uint32_t dst_index_data,
    [[maybe_unused]] const std::uint32_t dst_index_second_data,
    [[maybe_unused]] const std::uint32_t dst_index_out,
    [[maybe_unused]] const std::uint32_t dst_index_mean,
    [[maybe_unused]] const std::uint32_t dst_index_inv_std) {
    sfpu_normalize_bcast_is_not_supported_on_quasar();
}

inline void _calculate_sfpu_residual_normalize_bcast_col_full_tile_(
    [[maybe_unused]] const std::uint32_t dst_index_data,
    [[maybe_unused]] const std::uint32_t dst_index_residual,
    [[maybe_unused]] const std::uint32_t dst_index_out,
    [[maybe_unused]] const std::uint32_t dst_index_mean,
    [[maybe_unused]] const std::uint32_t dst_index_inv_std) {
    sfpu_normalize_bcast_is_not_supported_on_quasar();
}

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
    sfpu_normalize_bcast_is_not_supported_on_quasar();
}

inline void _calculate_sfpu_normalize_prebcast_col_two_tiles_(
    [[maybe_unused]] const std::uint32_t dst_index_data,
    [[maybe_unused]] const std::uint32_t dst_index_second_data,
    [[maybe_unused]] const std::uint32_t dst_index_out,
    [[maybe_unused]] const std::uint32_t dst_index_neg_mean,
    [[maybe_unused]] const std::uint32_t dst_index_inv_std) {
    sfpu_normalize_bcast_is_not_supported_on_quasar();
}

inline void _calculate_sfpu_residual_normalize_prebcast_col_full_tile_(
    [[maybe_unused]] const std::uint32_t dst_index_data,
    [[maybe_unused]] const std::uint32_t dst_index_residual,
    [[maybe_unused]] const std::uint32_t dst_index_out,
    [[maybe_unused]] const std::uint32_t dst_index_neg_mean,
    [[maybe_unused]] const std::uint32_t dst_index_inv_std) {
    sfpu_normalize_bcast_is_not_supported_on_quasar();
}

inline void _calculate_sfpu_normalize_bcast_scalar_full_tile_(
    [[maybe_unused]] const std::uint32_t dst_index_data,
    [[maybe_unused]] const std::uint32_t dst_index_mean,
    [[maybe_unused]] const std::uint32_t dst_index_out,
    [[maybe_unused]] const std::uint32_t dst_index_inv_std) {
    sfpu_normalize_bcast_is_not_supported_on_quasar();
}

// The partial-tile column-broadcast entries (VectorMode::R and the 4-row band of sfpu_*_bcast_col_band) are not
// ported to Quasar either; the Compute API keeps their entry points, a kernel that calls one fails to build.
// sfpu_*_bcast_col reaches the VectorMode::R entry through a run-time comparison, so the error fires unless the
// compiler folds it: on Quasar, vector_mode must be a compile-time constant.
[[gnu::error("sfpu_*_bcast_col with VectorMode::R and sfpu_*_bcast_col_band are not supported on Quasar")]] void
sfpu_bcast_col_partial_is_not_supported_on_quasar();

template <BinaryOp BINOP>
inline void _calculate_sfpu_binary_bcast_col_rows_0_15_(
    [[maybe_unused]] const std::uint32_t dst_index_data,
    [[maybe_unused]] const std::uint32_t dst_index_bcast,
    [[maybe_unused]] const std::uint32_t dst_index_out) {
    sfpu_bcast_col_partial_is_not_supported_on_quasar();
}

template <BinaryOp BINOP>
inline void _calculate_sfpu_binary_bcast_col_band_(
    [[maybe_unused]] const std::uint32_t dst_index_data,
    [[maybe_unused]] const std::uint32_t dst_index_bcast,
    [[maybe_unused]] const std::uint32_t dst_index_out,
    [[maybe_unused]] const std::uint32_t data_band,
    [[maybe_unused]] const std::uint32_t bcast_band) {
    sfpu_bcast_col_partial_is_not_supported_on_quasar();
}

}  // namespace sfpu
}  // namespace ckernel
