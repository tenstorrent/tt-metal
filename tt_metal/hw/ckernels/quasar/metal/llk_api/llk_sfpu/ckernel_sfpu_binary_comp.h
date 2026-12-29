// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <cstdint>

#include "ckernel_addrmod.h"
#include "ckernel_instr_params.h"
#include "ckernel_trisc_common.h"
#include "cmath_common.h"
#include "llk_defs.h"
#include "llk_math_eltwise_sfpu_common.h"

namespace ckernel {
namespace sfpu {

inline void binary_comp_init() {
    addr_mod_t{
        .srca = {.incr = 0},
        .srcb = {.incr = 0},
        .dest = {.incr = ckernel::math::SFP_ROWS},
    }
        .set(ADDR_MOD_5);
}

// Int32 binary comparison (signed), face-walking Quasar replay schedule.
// The relational ops reduce to LT(X, Y) with optional operand swap and result inversion;
// eq/ne test X ^ Y against zero:
//   lt(A,B) = LT(A,B)           gt(A,B) = LT(B,A)
//   ge(A,B) = NOT LT(A,B)       le(A,B) = NOT LT(B,A)
//   ne(A,B) = (A ^ B) != 0      eq(A,B) = NOT ne(A,B)
// Two's-complement LT(X, Y) is branchless via bit 31 of d ^ ((x ^ y) & (x ^ d)), where d = x - y.
template <
    bool APPROXIMATION_MODE,
    int ITERATIONS,
    SfpuType RELATIONAL_OP,
    bool SIGN_MAGNITUDE_FORMAT = false,
    trisc::DstTileShape TILE_SHAPE = trisc::DstTileShape::Tile32x32>
inline void calculate_binary_comp_int32(
    const std::uint32_t dst_index_in0,
    const std::uint32_t dst_index_in1,
    const std::uint32_t dst_index_out,
    const VectorMode vector_mode = VectorMode::None) {
    static_assert(
        RELATIONAL_OP == SfpuType::lt || RELATIONAL_OP == SfpuType::gt || RELATIONAL_OP == SfpuType::le ||
            RELATIONAL_OP == SfpuType::ge || RELATIONAL_OP == SfpuType::eq || RELATIONAL_OP == SfpuType::ne,
        "Supported operation types: lt, gt, le, ge, eq, ne");

    constexpr bool is_equality = (RELATIONAL_OP == SfpuType::eq || RELATIONAL_OP == SfpuType::ne);
    constexpr bool swap_operands = (RELATIONAL_OP == SfpuType::gt || RELATIONAL_OP == SfpuType::le);
    constexpr bool invert_result =
        (RELATIONAL_OP == SfpuType::le || RELATIONAL_OP == SfpuType::ge || RELATIONAL_OP == SfpuType::eq);

    if constexpr (invert_result || is_equality) {
        TTI_SFPLOADI(p_sfpu::LREG7, sfpi::SFPLOADI_MOD0_USHORT, 0x01);
    }

    constexpr std::uint32_t tile_stride = 1U << trisc::get_dest_tile_size_log2(TILE_SHAPE);
    const std::uint32_t idx_x = (swap_operands ? dst_index_in1 : dst_index_in0) * tile_stride;
    const std::uint32_t idx_y = (swap_operands ? dst_index_in0 : dst_index_in1) * tile_stride;
    const std::uint32_t out_offset = dst_index_out * tile_stride;

    constexpr std::uint32_t ROW_STEP = ckernel::math::SFP_ROWS;
    constexpr std::uint32_t REPLAY_START = 0;
    constexpr std::uint32_t REPLAY_LEN =
        is_equality
            ? (2u + (SIGN_MAGNITUDE_FORMAT ? 2u : 0u) + 6u + (invert_result ? 1u : 0u) + 1u)
            : (SIGN_MAGNITUDE_FORMAT
                   ? (2u + 2u + 2u + (invert_result ? 1u : 0u) + 1u + 1u)
                   : (2u + 7u + (invert_result ? 1u : 0u) + 1u));

    TTI_REPLAY(REPLAY_START, REPLAY_LEN, 0 /*last*/, 0 /*set_mutex*/, 0 /*execute_while_loading*/, 1 /*load_mode*/);
    TT_SFPLOAD(p_sfpu::LREG0, p_sfpu::sfpmem::INT32, ADDR_MOD_7, 0, idx_x);
    TT_SFPLOAD(p_sfpu::LREG1, p_sfpu::sfpmem::INT32, ADDR_MOD_7, 0, idx_y);

    if constexpr (is_equality) {
        if constexpr (SIGN_MAGNITUDE_FORMAT) {
            TTI_SFPCAST(p_sfpu::LREG0, p_sfpu::LREG0, p_sfpu::sfp_sfpcast_mod::SM32_TO_2SC);
            TTI_SFPCAST(p_sfpu::LREG1, p_sfpu::LREG1, p_sfpu::sfp_sfpcast_mod::SM32_TO_2SC);
        }
        TTI_SFPXOR(p_sfpu::LREG0, p_sfpu::LREG1);
        TTI_SFPSHFT((-1) & 0xfff, p_sfpu::LREG1, p_sfpu::LREG2, 5);
        TTI_SFPOR(p_sfpu::LREG2, p_sfpu::LREG1);
        TTI_SFPSETCC(0, p_sfpu::LREG1, sfpi::SFPSETCC_MOD1_LREG_NE0);
        TTI_SFPMOV(p_sfpu::LREG7, p_sfpu::LREG1, 0);
        TTI_SFPENCC(0, 0);
        if constexpr (invert_result) {
            TTI_SFPXOR(p_sfpu::LREG7, p_sfpu::LREG1);
        }
    } else if constexpr (SIGN_MAGNITUDE_FORMAT) {
        TTI_SFPCAST(p_sfpu::LREG0, p_sfpu::LREG0, p_sfpu::sfp_sfpcast_mod::SM32_TO_2SC);
        TTI_SFPCAST(p_sfpu::LREG1, p_sfpu::LREG1, p_sfpu::sfp_sfpcast_mod::SM32_TO_2SC);
        TTI_SFPIADD(0, p_sfpu::LREG0, p_sfpu::LREG1, 6);
        TTI_SFPSHFT((-31) & 0xfff, p_sfpu::LREG1, p_sfpu::LREG1, 1);
        if constexpr (invert_result) {
            TTI_SFPXOR(p_sfpu::LREG7, p_sfpu::LREG1);
        }
        TTI_SFPCAST(p_sfpu::LREG1, p_sfpu::LREG1, p_sfpu::sfp_sfpcast_mod::TWO_SC_TO_SM);
    } else {
        // Branchless signed 32-bit x < y: bit 31 of d ^ ((x ^ y) & (x ^ d)), where d = x - y.
        TTI_SFPMOV(p_sfpu::LREG1, p_sfpu::LREG2, 0);          // L2 = y
        TTI_SFPXOR(p_sfpu::LREG0, p_sfpu::LREG2);             // L2 = x ^ y
        TTI_SFPIADD(0, p_sfpu::LREG0, p_sfpu::LREG1, 6);      // L1 = d = x - y
        TTI_SFPXOR(p_sfpu::LREG1, p_sfpu::LREG0);             // L0 = x ^ d
        TTI_SFPAND(p_sfpu::LREG2, p_sfpu::LREG0);             // L0 = (x ^ y) & (x ^ d)
        TTI_SFPXOR(p_sfpu::LREG0, p_sfpu::LREG1);             // L1 = d ^ ((x ^ y) & (x ^ d))
        TTI_SFPSHFT((-31) & 0xfff, p_sfpu::LREG1, p_sfpu::LREG1, 1); // L1 = sign bit (0 or 1)
        if constexpr (invert_result) {
            TTI_SFPXOR(p_sfpu::LREG7, p_sfpu::LREG1);
        }
    }

    TT_SFPSTORE(p_sfpu::LREG1, p_sfpu::sfpmem::INT32, ADDR_MOD_5, 0, out_offset);
    _llk_math_eltwise_sfpu_replay_faces_<ITERATIONS, REPLAY_START, REPLAY_LEN, ROW_STEP>(vector_mode);
}

}  // namespace sfpu
}  // namespace ckernel
