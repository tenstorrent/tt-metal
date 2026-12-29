// SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
//
// SPDX-License-Identifier: Apache-2.0
#pragma once

#include <cstdint>

#include "ckernel_addrmod.h"
#include "ckernel_trisc_common.h"
#include "cmath_common.h"
#include "llk_math_eltwise_sfpu_common.h"
#include "sfpi.h"

namespace ckernel {
namespace sfpu {

// imm12 bit 11 = 1: SFPSETCC interprets src_c as FP32/SMAG32 (bit 11 = 0 selects two's-complement INT32), per
// SFPSETCC in instructions/assembly.yaml and cc::FP32_SM32_EN in ckernel_instr_params.h. With LT0 this tests the
// sign bit (bit 31) of the word.
constexpr std::uint32_t SFPSETCC_INT32_SIGNBIT = 0x800;

// 9-instruction recorded body: 2 loads + SFPSWAP + SFPNOP + 2 SFPSETCC + SFPSWAP + SFPENCC + SFPSTORE.
constexpr std::uint32_t BINARY_MAX_MIN_REPLAY_LEN = 9;

// Programs ADDR_MOD_6 with dest.incr=4 (2 * SFP_ROWS) so the SFPSTORE in the replayed body
// auto-advances the dest counter by one SFP-row pair per iteration. Quasar's
// shared SFPU init only programs ADDR_MOD_7 (incr=0); this is additive.
inline void _init_binary_max_min_() {
    addr_mod_t{
        .srca = {.incr = 0},
        .srcb = {.incr = 0},
        .dest = {.incr = 2 * ckernel::math::SFP_ROWS},
    }
        .set(ADDR_MOD_6);
}

// Unified element-wise max/min over two Dest tile regions.
//
// Default path (ITERATIONS * SFP_ROWS == FACE_R_DIM, ITERATIONS even): records a 16-instruction interleaved
// 2-row body (no SFPNOPs) once into replay slots 0..15; each REPLAY re-executes it verbatim. Otherwise the
// 9-instruction single-row fallback body is recorded into slots 0..8.
// ADDR_MOD_6's dest.incr=4 (2 * SFP_ROWS) on SFPSTORE (programmed by _init_binary_max_min_)
// advances the dest counter by one SFP-row pair after each replay so the per-row offsets
// stay constant in the recorded instructions and the replay buffer can re-issue them
// unchanged across iterations.
//
// FMT controls the SFPLOAD/SFPSTORE sfpmem mode:
//   DataFormat::Int32                                         → sfpmem::INT32
//   Float16 / Float16_b / Float32 / Tf32 / MxFp8R / MxFp8P  → sfpmem::DEFAULT
//
// SFPSWAP_VEC_MIN_MAX on Quasar uses an unsigned 32-bit compare on the LReg bits
// instead of the documented sign-magnitude (SignMagIsSmaller) compare. For (neg, neg)
// pairs that inverts the ordering for both FP32 sign-magnitude and INT32 sign-magnitude.
// The CC-guarded correction swap (SFPSETCC-on-LT0 for both operands, then SFPSWAP) fixes
// those rows. The correction is a no-op for unsigned-origin lanes (bit 31 always 0).
//
// @tparam FMT           Math-side DataFormat.
// @tparam IS_MAX_OP     true → store max(in0, in1); false → store min.
// @tparam ITERATIONS    Number of SFP-row pairs per face (8 for a 32×16 face).
// @tparam TILE_SHAPE    Destination tile shape used to calculate operand offsets.
// @param dst_index_in0  Dest tile index of input 0 (in tile units, relative to DST_INDEX).
// @param dst_index_in1  Dest tile index of input 1 (in tile units, relative to DST_INDEX).
// @param dst_index_out  Dest tile index where the result is written (in tile units, relative to DST_INDEX).
template <
    DataFormat FMT,
    bool IS_MAX_OP = true,
    int ITERATIONS = SFPU_ITERATIONS,
    trisc::DstTileShape TILE_SHAPE = trisc::DstTileShape::Tile32x32>
inline void calculate_binary_max_min(
    const std::uint32_t dst_index_in0,
    const std::uint32_t dst_index_in1,
    const std::uint32_t dst_index_out,
    const VectorMode vector_mode = VectorMode::None) {
    static_assert(
        FMT == DataFormat::Float16 || FMT == DataFormat::Float16_b || FMT == DataFormat::Float32 ||
            FMT == DataFormat::Tf32 || FMT == DataFormat::MxFp8R || FMT == DataFormat::MxFp8P ||
            FMT == DataFormat::Int32,
        "Unsupported DataFormat for calculate_binary_max_min().");

    constexpr std::uint32_t SFPMEM_MODE = trisc::sfpu_dest_sfpmem_mode<FMT>();
    constexpr std::uint32_t tile_stride = 1U << trisc::get_dest_tile_size_log2(TILE_SHAPE);
    const std::uint32_t offset0 = dst_index_in0 * tile_stride;
    const std::uint32_t offset1 = dst_index_in1 * tile_stride;
    const std::uint32_t offset2 = dst_index_out * tile_stride;

    if constexpr (ITERATIONS * ckernel::math::SFP_ROWS == ckernel::FACE_R_DIM && (ITERATIONS % 2 == 0)) {
        constexpr std::uint32_t ROW_PAIR_STEP = ckernel::math::SFP_ROWS;
        constexpr std::uint32_t TWO_ROW_LEN = 16;
        TTI_REPLAY(0, TWO_ROW_LEN, 0, 0, 0, 1);
        TT_SFPLOAD(p_sfpu::LREG0, SFPMEM_MODE, ADDR_MOD_7, 0 /* done */, offset0);
        TT_SFPLOAD(p_sfpu::LREG1, SFPMEM_MODE, ADDR_MOD_7, 0 /* done */, offset1);
        TTI_SFPSWAP(0 /* imm12 */, p_sfpu::LREG1, p_sfpu::LREG0, sfpi::SFPSWAP_MOD1_VEC_MIN_MAX);
        TT_SFPLOAD(p_sfpu::LREG2, SFPMEM_MODE, ADDR_MOD_7, 0 /* done */, offset0 + ROW_PAIR_STEP);
        TT_SFPLOAD(p_sfpu::LREG3, SFPMEM_MODE, ADDR_MOD_7, 0 /* done */, offset1 + ROW_PAIR_STEP);
        TTI_SFPSWAP(0 /* imm12 */, p_sfpu::LREG3, p_sfpu::LREG2, sfpi::SFPSWAP_MOD1_VEC_MIN_MAX);
        TTI_SFPSETCC(SFPSETCC_INT32_SIGNBIT, p_sfpu::LREG0, sfpi::SFPSETCC_MOD1_LREG_LT0);
        TTI_SFPSETCC(SFPSETCC_INT32_SIGNBIT, p_sfpu::LREG1, sfpi::SFPSETCC_MOD1_LREG_LT0);
        TTI_SFPSWAP(0 /* imm12 */, p_sfpu::LREG1, p_sfpu::LREG0, sfpi::SFPSWAP_MOD1_SWAP);
        TTI_SFPENCC(0 /* imm12 */, 0 /* mod1: clear CC */);
        TTI_SFPSETCC(SFPSETCC_INT32_SIGNBIT, p_sfpu::LREG2, sfpi::SFPSETCC_MOD1_LREG_LT0);
        TTI_SFPSETCC(SFPSETCC_INT32_SIGNBIT, p_sfpu::LREG3, sfpi::SFPSETCC_MOD1_LREG_LT0);
        TTI_SFPSWAP(0 /* imm12 */, p_sfpu::LREG3, p_sfpu::LREG2, sfpi::SFPSWAP_MOD1_SWAP);
        TTI_SFPENCC(0 /* imm12 */, 0 /* mod1: clear CC */);
        TT_SFPSTORE(IS_MAX_OP ? p_sfpu::LREG1 : p_sfpu::LREG0, SFPMEM_MODE, ADDR_MOD_7, 0 /* done */, offset2);
        TT_SFPSTORE(IS_MAX_OP ? p_sfpu::LREG3 : p_sfpu::LREG2, SFPMEM_MODE, ADDR_MOD_6, 0 /* done */, offset2 + ROW_PAIR_STEP);
        _llk_math_eltwise_sfpu_replay_faces_<ITERATIONS / 2, 0, TWO_ROW_LEN, 2 * ROW_PAIR_STEP>(vector_mode);
    } else {
        addr_mod_t{.srca = {.incr = 0}, .srcb = {.incr = 0}, .dest = {.incr = ckernel::math::SFP_ROWS}}.set(ADDR_MOD_6);
        TTI_REPLAY(0, BINARY_MAX_MIN_REPLAY_LEN, 0, 0, 0, 1);
        TT_SFPLOAD(p_sfpu::LREG0, SFPMEM_MODE, ADDR_MOD_7, 0 /* done */, offset0);
        TT_SFPLOAD(p_sfpu::LREG1, SFPMEM_MODE, ADDR_MOD_7, 0 /* done */, offset1);
        TTI_SFPSWAP(0 /* imm12 */, p_sfpu::LREG1, p_sfpu::LREG0, sfpi::SFPSWAP_MOD1_VEC_MIN_MAX);
        TTI_SFPNOP(0 /* srcs_wr_done */, 0 /* srcs_rd_done */, 0 /* dest_done */);
        TTI_SFPSETCC(SFPSETCC_INT32_SIGNBIT, p_sfpu::LREG0, sfpi::SFPSETCC_MOD1_LREG_LT0);
        TTI_SFPSETCC(SFPSETCC_INT32_SIGNBIT, p_sfpu::LREG1, sfpi::SFPSETCC_MOD1_LREG_LT0);
        TTI_SFPSWAP(0 /* imm12 */, p_sfpu::LREG1, p_sfpu::LREG0, sfpi::SFPSWAP_MOD1_SWAP);
        TTI_SFPENCC(0 /* imm12 */, 0 /* mod1: clear CC */);
        TT_SFPSTORE(IS_MAX_OP ? p_sfpu::LREG1 : p_sfpu::LREG0, SFPMEM_MODE, ADDR_MOD_6, 0 /* done */, offset2);
        auto run_face = [&]() {
#pragma GCC unroll 8
            for (int d = 0; d < ITERATIONS; d++) {
                TTI_REPLAY(0, BINARY_MAX_MIN_REPLAY_LEN, 0, 0, 0, 0);
            }
        };
        _llk_math_eltwise_sfpu_apply_vector_mode_(run_face, vector_mode);
        // Restore the 2-pass stride programmed by binary_max_min_init after draining the partial replay.
        TTI_STALLWAIT(p_stall::STALL_CFG, p_stall::NOTHING, p_stall::NOTHING, p_stall::WAIT_SFPU);
        addr_mod_t{.srca = {.incr = 0}, .srcb = {.incr = 0}, .dest = {.incr = 2 * ckernel::math::SFP_ROWS}}.set(ADDR_MOD_6);
    }
}

}  // namespace sfpu
}  // namespace ckernel
