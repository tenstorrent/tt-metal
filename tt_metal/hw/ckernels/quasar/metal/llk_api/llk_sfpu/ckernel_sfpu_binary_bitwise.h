// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <cstdint>
#include <type_traits>

#include "ckernel_addrmod.h"
#include "ckernel_ops.h"
#include "cmath_common.h"
#include "llk_defs.h"
#include "llk_math_eltwise_sfpu_common.h"
#include "sfpi.h"

namespace ckernel {
namespace sfpu {

enum class BinaryBitwiseOp : std::uint8_t {
    AND = 0,
    OR = 1,
    XOR = 2,
};

inline void binary_bitwise_init() {
    addr_mod_t{
        .srca = {.incr = 0},
        .srcb = {.incr = 0},
        .dest = {.incr = 2 * ckernel::math::SFP_ROWS},
    }
        .set(ADDR_MOD_6);
}

template <
    bool APPROXIMATION_MODE,
    BinaryBitwiseOp BITWISE_OP,
    InstrModLoadStore INSTRUCTION_MODE = InstrModLoadStore::INT32,
    int ITERATIONS = 8>
inline void calculate_sfpu_binary_bitwise(
    const std::uint32_t dst_index_in0,
    const std::uint32_t dst_index_in1,
    const std::uint32_t dst_index_out,
    const VectorMode vector_mode = VectorMode::None) {
    constexpr std::uint32_t SFPMEM_MODE =
        (INSTRUCTION_MODE == InstrModLoadStore::UINT16) ? p_sfpu::sfpmem::UINT16 : p_sfpu::sfpmem::INT32;
    constexpr std::uint32_t tile_stride = 1U << trisc::get_dest_tile_size_log2(trisc::DstTileShape::Tile32x32);
    const std::uint32_t off_a = dst_index_in0 * tile_stride;
    const std::uint32_t off_b = dst_index_in1 * tile_stride;
    const std::uint32_t off_out = dst_index_out * tile_stride;

    if constexpr (ITERATIONS * ckernel::math::SFP_ROWS == ckernel::FACE_R_DIM && (ITERATIONS % 2 == 0)) {
        constexpr std::uint32_t ROW_PAIR_STEP = ckernel::math::SFP_ROWS;
        constexpr std::uint32_t BITWISE_REPLAY_START = 0;
        constexpr std::uint32_t BITWISE_REPLAY_LEN = 8;
        TTI_REPLAY(BITWISE_REPLAY_START, BITWISE_REPLAY_LEN, 0 /*last*/, 0 /*set_mutex*/, 0 /*execute_while_loading*/, 1 /*load_mode*/);
        TT_SFPLOAD(p_sfpu::LREG0, SFPMEM_MODE, ADDR_MOD_7, 0 /*done*/, off_a);
        TT_SFPLOAD(p_sfpu::LREG1, SFPMEM_MODE, ADDR_MOD_7, 0 /*done*/, off_b);
        TT_SFPLOAD(p_sfpu::LREG2, SFPMEM_MODE, ADDR_MOD_7, 0 /*done*/, off_a + ROW_PAIR_STEP);
        TT_SFPLOAD(p_sfpu::LREG3, SFPMEM_MODE, ADDR_MOD_7, 0 /*done*/, off_b + ROW_PAIR_STEP);
        if constexpr (BITWISE_OP == BinaryBitwiseOp::AND) {
            TTI_SFPAND(p_sfpu::LREG1, p_sfpu::LREG0);
            TTI_SFPAND(p_sfpu::LREG3, p_sfpu::LREG2);
        } else if constexpr (BITWISE_OP == BinaryBitwiseOp::OR) {
            TTI_SFPOR(p_sfpu::LREG1, p_sfpu::LREG0);
            TTI_SFPOR(p_sfpu::LREG3, p_sfpu::LREG2);
        } else {
            TTI_SFPXOR(p_sfpu::LREG1, p_sfpu::LREG0);
            TTI_SFPXOR(p_sfpu::LREG3, p_sfpu::LREG2);
        }
        TT_SFPSTORE(p_sfpu::LREG0, SFPMEM_MODE, ADDR_MOD_7, 0 /*done*/, off_out);
        TT_SFPSTORE(p_sfpu::LREG2, SFPMEM_MODE, ADDR_MOD_6, 0 /*done*/, off_out + ROW_PAIR_STEP);
        _llk_math_eltwise_sfpu_replay_faces_<ITERATIONS / 2, BITWISE_REPLAY_START, BITWISE_REPLAY_LEN, 2 * ROW_PAIR_STEP>(vector_mode);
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
                vType result;
                if constexpr (BITWISE_OP == BinaryBitwiseOp::AND) {
                    result = a & b;
                } else if constexpr (BITWISE_OP == BinaryBitwiseOp::OR) {
                    result = a | b;
                } else {
                    result = a ^ b;
                }
                sfpi::dst_reg[dst_index_out * dst_tile_size_sfpi].mode<layout>() = result;
                sfpi::dst_reg++;
            }
        };
        _llk_math_eltwise_sfpu_apply_vector_mode_(run_face, vector_mode);
    }
}

}  // namespace sfpu
}  // namespace ckernel
