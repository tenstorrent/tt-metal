// SPDX-FileCopyrightText: © 2025 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <cstdint>
#include <type_traits>

#include "ckernel_addrmod.h"
#include "ckernel_defs.h"
#include "llk_math_eltwise_sfpu_common.h"
#include "sfpi.h"

namespace ckernel::sfpu {

/**
 * @brief Program ADDR_MOD_6 (dest.incr = 4) for @ref calculate_rsub_int two-row-pair replay.
 */
inline void rsub_int_init() {
    addr_mod_t{.srca = {.incr = 0}, .srcb = {.incr = 0}, .dest = {.incr = 2 * ckernel::math::SFP_ROWS}}.set(ADDR_MOD_6);
}

template <bool APPROXIMATION_MODE, InstrModLoadStore INSTRUCTION_MODE, int ITERATIONS>
inline void calculate_rsub_int(
    const std::uint32_t dst_index_in0,
    const std::uint32_t dst_index_in1,
    const std::uint32_t dst_index_out,
    const VectorMode vector_mode = VectorMode::None) {
    static_assert(
        is_valid_instruction_mode(INSTRUCTION_MODE), "INSTRUCTION_MODE must be one of: INT32_2S_COMP, INT32, UINT16.");

    if constexpr (ITERATIONS * ckernel::math::SFP_ROWS == ckernel::FACE_R_DIM && (ITERATIONS % 2 == 0)) {
        constexpr std::uint32_t SFPMEM_MODE =
            (INSTRUCTION_MODE == InstrModLoadStore::UINT16) ? p_sfpu::sfpmem::UINT16 : p_sfpu::sfpmem::INT32;
        constexpr std::uint32_t tile_stride = 1U << trisc::get_dest_tile_size_log2(trisc::DstTileShape::Tile32x32);
        constexpr std::uint32_t ROW_PAIR_STEP = ckernel::math::SFP_ROWS;
        constexpr std::uint32_t IADD_SUB_MOD =
            sfpi::SFPIADD_MOD1_ARG_2SCOMP_LREG_DST | p_sfpu::sfp_binary_mod::SFPIADD_DISABLE_CC;
        const std::uint32_t off_a = dst_index_in0 * tile_stride;
        const std::uint32_t off_b = dst_index_in1 * tile_stride;
        const std::uint32_t off_out = dst_index_out * tile_stride;

        constexpr std::uint32_t RSUB_INT_REPLAY_START = 0;
        constexpr std::uint32_t RSUB_INT_REPLAY_LEN = 8;
        TTI_REPLAY(RSUB_INT_REPLAY_START, RSUB_INT_REPLAY_LEN, 0 /*last*/, 0 /*set_mutex*/, 0 /*execute_while_loading*/, 1 /*load_mode*/);
        TT_SFPLOAD(p_sfpu::LREG0, SFPMEM_MODE, ADDR_MOD_7, 0 /*done*/, off_a);
        TT_SFPLOAD(p_sfpu::LREG1, SFPMEM_MODE, ADDR_MOD_7, 0 /*done*/, off_b);
        TT_SFPLOAD(p_sfpu::LREG2, SFPMEM_MODE, ADDR_MOD_7, 0 /*done*/, off_a + ROW_PAIR_STEP);
        TT_SFPLOAD(p_sfpu::LREG3, SFPMEM_MODE, ADDR_MOD_7, 0 /*done*/, off_b + ROW_PAIR_STEP);
        TTI_SFPIADD(0, p_sfpu::LREG1, p_sfpu::LREG0, IADD_SUB_MOD);
        TTI_SFPIADD(0, p_sfpu::LREG3, p_sfpu::LREG2, IADD_SUB_MOD);
        TT_SFPSTORE(p_sfpu::LREG0, SFPMEM_MODE, ADDR_MOD_7, 0 /*done*/, off_out);
        TT_SFPSTORE(p_sfpu::LREG2, SFPMEM_MODE, ADDR_MOD_6, 0 /*done*/, off_out + ROW_PAIR_STEP);
        _llk_math_eltwise_sfpu_replay_faces_<ITERATIONS / 2, RSUB_INT_REPLAY_START, RSUB_INT_REPLAY_LEN, 2 * ROW_PAIR_STEP>(vector_mode);
    } else {
        constexpr sfpi::DataLayout layout =
            (INSTRUCTION_MODE == InstrModLoadStore::UINT16) ? sfpi::DataLayout::U16 : sfpi::DataLayout::I32;
        using vType = std::conditional_t<layout == sfpi::DataLayout::U16, sfpi::vUInt, sfpi::vInt>;
        constexpr std::uint32_t dst_tile_size_sfpi = 32;
        auto run_face = [&]() {
#pragma GCC unroll 8
            for (int d = 0; d < ITERATIONS; d++) {
                vType a = sfpi::dst_reg[dst_index_in0 * dst_tile_size_sfpi].mode<layout>();
                vType b = sfpi::dst_reg[dst_index_in1 * dst_tile_size_sfpi].mode<layout>();
                sfpi::dst_reg[dst_index_out * dst_tile_size_sfpi].mode<layout>() = b - a;
                sfpi::dst_reg++;
            }
        };
        _llk_math_eltwise_sfpu_apply_vector_mode_(run_face, vector_mode);
    }
}

template <bool APPROXIMATION_MODE, int ITERATIONS>
void calculate_rsub_scalar_int32(std::uint32_t scalar) {
    const sfpi::vInt s = static_cast<int>(scalar);
#pragma GCC unroll 8
    for (int d = 0; d < ITERATIONS; d++) {
        sfpi::vInt a = sfpi::dst_reg[0].mode<sfpi::DataLayout::I32>();
        sfpi::dst_reg[0].mode<sfpi::DataLayout::I32>() = s - a;
        sfpi::dst_reg++;
    }
}

}  // namespace ckernel::sfpu
