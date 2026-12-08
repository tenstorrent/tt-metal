// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0

// bcast_col_top.hpp — Perf 2 (face_scoped_unpack_pack, option "bt"). bcast_col_top<ROWS>: the column broadcast of a
// float32 (UnpackToDestFp32) col-0 stats tile, scoped to the TOP ROWS rows: DEST rows 0..ROWS-1 of faces 0 and 1 get
// the stat of their row; faces 2, 3 (rows 16..31) and rows ROWS..15 keep whatever DEST held. ROWS = 16: faces 0, 1 (the
// face-scoped broadcast); ROWS = 4: rows 0..3 (h <= 4: decode). ROWS = 32: the stock unary_bcast<COL> (all four faces).
//
// Raw-LLK justification (helper bypassed: unary_bcast_init / unary_bcast<COL>, i.e. the eltwise_chain UnaryBcast<Col>
// element): the stock 32-bit column broadcast is hardcoded to the whole tile — the unpack MOP unpacks faces 0 AND 2
// to DEST (_llk_unpack_A_mop_config_: COL to dest, outerloop 2; _llk_unpack_A_init_ asserts num_faces == 4 for COL)
// and the math thread broadcasts both face pairs (_llk_math_eltwise_unary_datacopy_ COL branch: 2 x (8 MOVD2B +
// 16 MOVB2D + 4 format RMWs)); a CB face_geometry does not reach either. This mirrors that sequence for face 0 /
// face pair 0 only, and for the first ROWS rows of it.
// Mechanism: unpack face 0's first ROWS rows (x_end = ROWS rows, MOP outer loop 1) to DEST rows 0..ROWS-1; the math
// thread moves those rows' column-0 datums through SrcB (MOVD2B hi16 / lo16, 4 rows each) and broadcasts them across
// the 16 columns of face 0 and face 1 (MOVB2D MOV_4_ROWS_D0_BRCST), with the stock Tf32 / Fp32_enabled dance for
// the two 16-bit halves.
// Measured (whole op, Blackhole p150b, medians of 3, bit-identical): (1,151936) bf16 softmax 51.4 -> 48.6 us,
// (256,8,512) bf16 48.9 -> 47.4 us, (64,8,2048) f32 78.1 -> 76.0 us; float32 vocab / (256,8,1024) flat. Used by the
// resident / split windows (stats_tile.hpp load_stats_tile_rows); the streamed passes hold their stats in DEST
// (streamed_block_ops.hpp) and broadcast nothing per tile.

#pragma once

#include <cstdint>

#include "api/compute/bcast.h"

namespace aten_softmax::stats_bcast {

template <uint32_t ROWS>
ALWI void bcast_col_top_init(uint32_t cb) {
    unary_bcast_init<BroadcastType::COL>(cb);  // formats, address mods, the math init: unchanged
    if constexpr (ROWS < 32) {
#ifdef TRISC_UNPACK
        // face 0 only (stock: faces 0 and 2), ROWS rows of it
        ckernel::unpacker::config_unpacker_x_end<p_setadc::UNP_A>(ROWS);
        ckernel::ckernel_template tmp(
            1, 1, TT_OP_UNPACR(SrcA, 0b00100010, 0, 0, 0, 1, 0, p_unpacr::RAREFYB_DISABLE, 0, 0, 0, 0, 1));
        tmp.program();
#endif
    }
}

#ifdef TRISC_MATH
template <uint32_t ROWS>
inline void bcast_col_top_math(uint32_t dst_index) {
    using namespace ckernel;
    using namespace ckernel::math;
    static_assert(ROWS == 4 || ROWS == 8 || ROWS == 16, "bcast_col_top: ROWS in {4, 8, 16} (unpacker x_end)");
    constexpr uint32_t G = ROWS / 4;
    math_unpack_to_dest_math_ready();
    math::set_dst_write_addr<DstTileShape::Tile32x32, UnpackDestination::DestReg>(dst_index);
    math::math_unpack_to_dest_tile_ready();
    TT_SETC16(DEST_TARGET_REG_CFG_MATH_Offset_ADDR32, ckernel::get_dest_buffer_base());
    const uint32_t local_tile = dst_index & 3;  // float32 DEST: 4 tiles per bank
    // budabackend#2730: re-clear the zero flags of the faces this tile touches (faces 0, 1)
    TT_ZEROACC(p_zeroacc::CLR_16, 1, 1 /*clear zero flags*/, ADDR_MOD_3, get_dest_index_in_faces(local_tile, 0));
    TT_ZEROACC(p_zeroacc::CLR_16, 1, 1 /*clear zero flags*/, ADDR_MOD_3, get_dest_index_in_faces(local_tile, 1));
    TTI_SETC16(DISABLE_IMPLIED_SRCA_FMT_Base_ADDR32, 1);
    cfg_reg_rmw_tensix<ALU_FORMAT_SPEC_REG0_SrcA_RMW>(to_underlying(DataFormat::Float32));
    cfg_reg_rmw_tensix<ALU_ACC_CTRL_Zero_Flag_disabled_src_RMW>(1);

    const uint32_t b = dst_index * 64;  // face 0 (left) at b, face 1 (right) at b + 16
    TTI_SETDVALID(0b10);
#pragma GCC unroll 4
    for (uint32_t g = 0; g < G; ++g) {
        TT_MOVD2B(p_mov::DEST_NORM, p_movd2b::SRC_ROW16_OFFSET + 4 * g, ADDR_MOD_3, p_movd2b::MOV_4_ROWS, b + 4 * g);
    }
#pragma GCC unroll 4
    for (uint32_t g = 0; g < G; ++g) {
        TT_MOVD2B(p_mov::DEST_32B_LOW, p_movd2b::SRC_ZERO_OFFSET + 4 * g, ADDR_MOD_3, p_movd2b::MOV_4_ROWS, b + 4 * g);
    }
    cfg_reg_rmw_tensix<ALU_FORMAT_SPEC_REG0_SrcA_RMW>(to_underlying(DataFormat::Tf32));
#pragma GCC unroll 4
    for (uint32_t g = 0; g < G; ++g) {
        TT_MOVB2D(
            p_mov::DEST_NORM, p_movb2d::SRC_ROW16_OFFSET + 4 * g, ADDR_MOD_3, p_movb2d::MOV_4_ROWS_D0_BRCST, b + 4 * g);
    }
#pragma GCC unroll 4
    for (uint32_t g = 0; g < G; ++g) {
        TT_MOVB2D(
            p_mov::DEST_NORM,
            p_movb2d::SRC_ROW16_OFFSET + 4 * g,
            ADDR_MOD_3,
            p_movb2d::MOV_4_ROWS_D0_BRCST,
            b + 16 + 4 * g);
    }
    cfg_reg_rmw_tensix<ALU_ACC_CTRL_Fp32_enabled_RMW>(0);  // BH: MOVB2D DEST_32B_LOW ignored while Fp32 is on
    cfg_reg_rmw_tensix<ALU_FORMAT_SPEC_REG0_SrcA_RMW>(to_underlying(DataFormat::Float32));
#pragma GCC unroll 4
    for (uint32_t g = 0; g < G; ++g) {
        TT_MOVB2D(
            p_mov::DEST_32B_LOW,
            p_movb2d::SRC_ZERO_OFFSET + 4 * g,
            ADDR_MOD_3,
            p_movb2d::MOV_4_ROWS_D0_BRCST,
            b + 4 * g);
    }
#pragma GCC unroll 4
    for (uint32_t g = 0; g < G; ++g) {
        TT_MOVB2D(
            p_mov::DEST_32B_LOW,
            p_movb2d::SRC_ZERO_OFFSET + 4 * g,
            ADDR_MOD_3,
            p_movb2d::MOV_4_ROWS_D0_BRCST,
            b + 16 + 4 * g);
    }
    cfg_reg_rmw_tensix<ALU_ACC_CTRL_Fp32_enabled_RMW>(1);
    TTI_CLEARDVALID(0b10, 0);
    TTI_SETC16(DISABLE_IMPLIED_SRCA_FMT_Base_ADDR32, 0);
    math::_invalidate_src_zero_flag_state_();
}
#endif

template <uint32_t ROWS>
ALWI void bcast_col_top(uint32_t cb, uint32_t tile, uint32_t dst) {
    if constexpr (ROWS >= 32) {
        unary_bcast<BroadcastType::COL>(cb, tile, dst);
    } else {
        UNPACK((llk_unpack_A<BroadcastType::COL, false, EltwiseBinaryReuseDestType::NONE, true>(cb, tile)));
        MATH((bcast_col_top_math<ROWS>(dst)));
    }
}

}  // namespace aten_softmax::stats_bcast

namespace aten_softmax::stats_bcast {

// The broadcast rows a tile with h valid rows needs (bcast_col_top's ROWS; 32: the stock whole-tile broadcast).
constexpr uint32_t top_rows(uint32_t h) { return h <= 4 ? 4 : (h <= 8 ? 8 : (h <= 16 ? 16 : 32)); }

}  // namespace aten_softmax::stats_bcast
