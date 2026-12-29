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

inline void binary_shift_init() {
    addr_mod_t{
        .srca = {.incr = 0},
        .srcb = {.incr = 0},
        .dest = {.incr = ckernel::math::SFP_ROWS},
    }
        .set(ADDR_MOD_5);
}

template <InstrModLoadStore INSTRUCTION_MODE>
inline constexpr sfpi::DataLayout shift_layout() {
    return (INSTRUCTION_MODE == InstrModLoadStore::UINT16) ? sfpi::DataLayout::U16 : sfpi::DataLayout::I32;
}

template <sfpi::DataLayout LAYOUT>
using shift_vtype = std::conditional_t<LAYOUT == sfpi::DataLayout::U16, sfpi::vUInt, sfpi::vInt>;

constexpr std::uint32_t dst_tile_size_sfpi = 32;
constexpr int shift_out_of_range_mask = ~31;

template <InstrModLoadStore INSTRUCTION_MODE>
inline constexpr std::uint32_t shift_sfpmem_mode() {
    return (INSTRUCTION_MODE == InstrModLoadStore::UINT16) ? p_sfpu::sfpmem::UINT16 : p_sfpu::sfpmem::INT32;
}

// Replay-buffered, face-walking binary shift kernel for Quasar.
// RIGHT_SHIFT=false: logical left shift. RIGHT_SHIFT=true: right shift (ARITHMETIC selects mod1=2 vs 0).
template <
    int ITERATIONS,
    InstrModLoadStore INSTRUCTION_MODE,
    bool SIGN_MAGNITUDE_FORMAT,
    bool RIGHT_SHIFT,
    bool ARITHMETIC>
inline void _calculate_binary_shift_replay_(
    const std::uint32_t dst_index_in0,
    const std::uint32_t dst_index_in1,
    const std::uint32_t dst_index_out,
    const VectorMode vector_mode) {
    static_assert(
        is_valid_instruction_mode(INSTRUCTION_MODE), "INSTRUCTION_MODE must be one of: INT32_2S_COMP, INT32, UINT16.");

    constexpr InstrModLoadStore sfpload_instr_mod =
        SIGN_MAGNITUDE_FORMAT ? InstrModLoadStore::INT32_2S_COMP : INSTRUCTION_MODE;
    constexpr std::uint32_t SFPMEM_MODE = shift_sfpmem_mode<sfpload_instr_mod>();
    constexpr std::uint32_t tile_stride = 1U << trisc::get_dest_tile_size_log2(trisc::DstTileShape::Tile32x32);
    const std::uint32_t off_a = dst_index_in0 * tile_stride;
    const std::uint32_t off_s = dst_index_in1 * tile_stride;
    const std::uint32_t off_out = dst_index_out * tile_stride;

    // Load out_of_range mask (~31 = 0xFFFFFFE0) into LREG7 once per tile.
    TTI_SFPLOADI(p_sfpu::LREG7, sfpi::SFPLOADI_MOD0_USHORT, 0xFFE0);
    TTI_SFPLOADI(p_sfpu::LREG7, sfpi::SFPLOADI_MOD0_UPPER, 0xFFFF);
    if constexpr (RIGHT_SHIFT) {
        TTI_SFPLOADI(p_sfpu::LREG6, sfpi::SFPLOADI_MOD0_USHORT, 0);
    }

    constexpr std::uint32_t ROW_STEP = ckernel::math::SFP_ROWS;
    constexpr std::uint32_t REPLAY_START = 0;
    // Left:  load a, load s, shft(a,s), and(s,mask), setcc(ne0), mov(0->a), encc, store = 8 insns!
    // Wait: SFPAND overwrites dst (s), so do shft BEFORE and on Left; on Right: load a, load s, mov(s->tmp), and(tmp,mask), setcc(ne0), mov(0->a), encc, neg(s), shft(a,s), store = 10 insns!
    constexpr std::uint32_t REPLAY_LEN = RIGHT_SHIFT ? 10u : 8u;

    TTI_REPLAY(REPLAY_START, REPLAY_LEN, 0 /*last*/, 0 /*set_mutex*/, 0 /*execute_while_loading*/, 1 /*load_mode*/);
    TT_SFPLOAD(p_sfpu::LREG0, SFPMEM_MODE, ADDR_MOD_7, 0, off_a);
    TT_SFPLOAD(p_sfpu::LREG1, SFPMEM_MODE, ADDR_MOD_7, 0, off_s);
    if constexpr (!RIGHT_SHIFT) {
        TTI_SFPSHFT(0, p_sfpu::LREG1, p_sfpu::LREG0, 0);                  // L0 = L0 << L1 (logical)
        TTI_SFPAND(p_sfpu::LREG7, p_sfpu::LREG1);                         // L1 = shift & ~31
        TTI_SFPSETCC(0, p_sfpu::LREG1, sfpi::SFPSETCC_MOD1_LREG_NE0);     // out of [0, 32)?
        TTI_SFPLOADI(p_sfpu::LREG0, sfpi::SFPLOADI_MOD0_USHORT, 0);       // L0 = 0
        TTI_SFPENCC(0, 0);
    } else {
        TTI_SFPMOV(p_sfpu::LREG1, p_sfpu::LREG2, 0);                      // L2 = shift
        TTI_SFPAND(p_sfpu::LREG7, p_sfpu::LREG2);                         // L2 = shift & ~31
        TTI_SFPSETCC(0, p_sfpu::LREG2, sfpi::SFPSETCC_MOD1_LREG_NE0);     // out of [0, 32)?
        TTI_SFPLOADI(p_sfpu::LREG0, sfpi::SFPLOADI_MOD0_USHORT, 0);       // L0 = 0
        TTI_SFPENCC(0, 0);
        // Negate L1 = 0 - L1 (LREG6 holds 0; mod1 = 2 | SFPIADD_DISABLE_CC computes lreg_c - lreg_dest).
        TTI_SFPIADD(0, p_sfpu::LREG6, p_sfpu::LREG1, 0x2 | p_sfpu::sfp_binary_mod::SFPIADD_DISABLE_CC);
        TTI_SFPSHFT(0, p_sfpu::LREG1, p_sfpu::LREG0, ARITHMETIC ? 2 : 0); // L0 = L0 >> shift
    }
    TT_SFPSTORE(p_sfpu::LREG0, SFPMEM_MODE, ADDR_MOD_5, 0, off_out);
    _llk_math_eltwise_sfpu_replay_faces_<ITERATIONS, REPLAY_START, REPLAY_LEN, ROW_STEP>(vector_mode);
}

template <bool APPROXIMATION_MODE, int ITERATIONS, InstrModLoadStore INSTRUCTION_MODE, bool SIGN_MAGNITUDE_FORMAT>
inline void calculate_binary_left_shift(
    const std::uint32_t dst_index_in0,
    const std::uint32_t dst_index_in1,
    const std::uint32_t dst_index_out,
    const VectorMode vector_mode = VectorMode::None) {
    _calculate_binary_shift_replay_<ITERATIONS, INSTRUCTION_MODE, SIGN_MAGNITUDE_FORMAT, false, false>(
        dst_index_in0, dst_index_in1, dst_index_out, vector_mode);
}

template <bool APPROXIMATION_MODE, int ITERATIONS, InstrModLoadStore INSTRUCTION_MODE, bool SIGN_MAGNITUDE_FORMAT>
inline void calculate_binary_right_shift(
    const std::uint32_t dst_index_in0,
    const std::uint32_t dst_index_in1,
    const std::uint32_t dst_index_out,
    const VectorMode vector_mode = VectorMode::None) {
    _calculate_binary_shift_replay_<ITERATIONS, INSTRUCTION_MODE, SIGN_MAGNITUDE_FORMAT, true, true>(
        dst_index_in0, dst_index_in1, dst_index_out, vector_mode);
}

template <bool APPROXIMATION_MODE, int ITERATIONS, InstrModLoadStore INSTRUCTION_MODE, bool SIGN_MAGNITUDE_FORMAT>
inline void calculate_logical_right_shift(
    const std::uint32_t dst_index_in0,
    const std::uint32_t dst_index_in1,
    const std::uint32_t dst_index_out,
    const VectorMode vector_mode = VectorMode::None) {
    _calculate_binary_shift_replay_<ITERATIONS, INSTRUCTION_MODE, SIGN_MAGNITUDE_FORMAT, true, false>(
        dst_index_in0, dst_index_in1, dst_index_out, vector_mode);
}

template <bool APPROXIMATION_MODE, int ITERATIONS, InstrModLoadStore INSTRUCTION_MODE, bool SIGN_MAGNITUDE_FORMAT>
inline void calculate_clamped_logical_right_shift(
    const std::uint32_t dst_index_in0, const std::uint32_t dst_index_in1, const std::uint32_t dst_index_out) {
    static_assert(
        INSTRUCTION_MODE == InstrModLoadStore::INT32,
        "Clamped logical right shift is only used for UInt32 operands in INT32 mode.");

    const sfpi::vInt out_of_range = shift_out_of_range_mask;

#pragma GCC unroll 8
    for (int d = 0; d < ITERATIONS; d++) {
        sfpi::vInt a = sfpi::dst_reg[dst_index_in0 * dst_tile_size_sfpi];
        sfpi::vInt shift = sfpi::dst_reg[dst_index_in1 * dst_tile_size_sfpi];
        sfpi::vUInt value = sfpi::as<sfpi::vUInt>(a);

        v_if((shift & out_of_range) != 0) { shift = 31; }
        v_endif

        sfpi::vUInt result = sfpi::shft(value, -shift, sfpi::ShiftMode::Logical);
        sfpi::dst_reg[dst_index_out * dst_tile_size_sfpi] = sfpi::as<sfpi::vInt>(result);
        sfpi::dst_reg++;
    }
}

}  // namespace sfpu
}  // namespace ckernel
