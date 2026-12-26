// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <cstdint>

#include "ckernel_addrmod.h"
#include "ckernel_ops.h"
#include "sfpi.h"

namespace ckernel {
namespace sfpu {

// The load/store format of a row. UINT16 moves the 16-bit Dest view. INT32 moves the raw 32 bits, and so does
// INT32_2S_COMP on Blackhole -- the sign-magnitude conversion its name implies has no effect there (see
// _add_int_) -- so both use INT32, as does a SIGN_MAGNITUDE_FORMAT request.
template <InstrModLoadStore INSTRUCTION_MODE, bool SIGN_MAGNITUDE_FORMAT>
inline constexpr InstrModLoadStore shift_load_store_mode =
    (!SIGN_MAGNITUDE_FORMAT && INSTRUCTION_MODE == InstrModLoadStore::UINT16) ? InstrModLoadStore::UINT16
                                                                              : InstrModLoadStore::INT32;

// A tile is 64 Dest rows of the address a raw SFPLOAD / SFPSTORE takes.
constexpr std::uint32_t shift_tile_offset(const std::uint32_t dst_index) { return (dst_index * 32) << 1; }

// The rows below are raw instructions on three registers. Every one of them writes its result in the cycle it
// executes, so no instruction waits for the one before it. The row is recorded while its first copy executes and
// replayed for the other rows; the store advances Dest through ADDR_MOD_6 (dest += 2), which the hw configure sets.
namespace shift_reg {
constexpr std::uint32_t value = p_sfpu::LREG0;   // the shifted operand, then the result
constexpr std::uint32_t amount = p_sfpu::LREG1;  // the shift amount
constexpr std::uint32_t range = p_sfpu::LREG2;   // amount >> 5, then the mask made of it
}  // namespace shift_reg

// range = (0 <= amount < 32) ? all ones : 0, without touching the lane flags.
// A shift amount is in range exactly when it has no bit set outside [0, 32), which covers the negative amounts
// too: amount >> 5 (logical) is zero for those and positive for every other amount, so the comparison with zero
// sees no negative value.
sfpi_inline void shift_amount_in_range_mask() {
    TTI_SFPSHFT((-5) & 0xFFF, shift_reg::amount, shift_reg::range, 5);  // range = amount >> 5
    TTI_SFPLE(0, p_sfpu::LCONST_0, shift_reg::range, 8);  // SFPLE_MOD1_SET_VD: range = (range <= 0) ? -1 : 0
}

template <bool APPROXIMATION_MODE, int ITERATIONS, InstrModLoadStore INSTRUCTION_MODE, bool SIGN_MAGNITUDE_FORMAT>
inline void calculate_binary_left_shift(
    const std::uint32_t dst_index_in0, const std::uint32_t dst_index_in1, const std::uint32_t dst_index_out) {
    static_assert(
        is_valid_instruction_mode(INSTRUCTION_MODE), "INSTRUCTION_MODE must be one of: INT32_2S_COMP, INT32, UINT16.");

    constexpr InstrModLoadStore mod0 = shift_load_store_mode<INSTRUCTION_MODE, SIGN_MAGNITUDE_FORMAT>;
    const std::uint32_t offset0 = shift_tile_offset(dst_index_in0);
    const std::uint32_t offset1 = shift_tile_offset(dst_index_in1);
    const std::uint32_t offset2 = shift_tile_offset(dst_index_out);

    constexpr std::uint32_t row_len = 7;
    load_replay_buf<Exec>(0, row_len, [offset0, offset1, offset2] {
        TT_SFPLOAD(shift_reg::value, mod0, ADDR_MOD_7, offset0);
        TT_SFPLOAD(shift_reg::amount, mod0, ADDR_MOD_7, offset1);

        // A positive shift amount shifts left.
        TTI_SFPSHFT(0, shift_reg::amount, shift_reg::value, 0);

        // A shift amount outside [0, 32) produces 0.
        shift_amount_in_range_mask();
        TTI_SFPAND(shift_reg::value, shift_reg::range, shift_reg::value, 1);  // value &= range

        TT_SFPSTORE(shift_reg::value, mod0, ADDR_MOD_6, offset2);
    });
#pragma GCC unroll 8
    for (int d = 1; d < ITERATIONS; d++) {
        TTI_REPLAY(0, row_len, 0, 0);
    }
}

// The row of the two right shifts that produce 0 for a shift amount outside [0, 32). SHIFT_MOD1 is 2 for the
// arithmetic shift (Blackhole's SFPSHFT fills the vacated high bits from the sign bit in that mode, so a negative
// operand needs no hand-rolled mask of 1's) and 0 for the logical one.
template <int ITERATIONS, InstrModLoadStore MOD0, std::uint32_t SHIFT_MOD1>
inline void calculate_zeroing_right_shift(
    const std::uint32_t dst_index_in0, const std::uint32_t dst_index_in1, const std::uint32_t dst_index_out) {
    const std::uint32_t offset0 = shift_tile_offset(dst_index_in0);
    const std::uint32_t offset1 = shift_tile_offset(dst_index_in1);
    const std::uint32_t offset2 = shift_tile_offset(dst_index_out);

    constexpr std::uint32_t row_len = 8;
    load_replay_buf<Exec>(0, row_len, [offset0, offset1, offset2] {
        TT_SFPLOAD(shift_reg::value, MOD0, ADDR_MOD_7, offset0);
        TT_SFPLOAD(shift_reg::amount, MOD0, ADDR_MOD_7, offset1);

        // A shift amount outside [0, 32) produces 0, not the -1 an unbounded arithmetic shift of a negative
        // operand would give. Zeroing the operand rather than the result keeps the single shift below correct for
        // those lanes.
        shift_amount_in_range_mask();
        TTI_SFPAND(shift_reg::value, shift_reg::range, shift_reg::value, 1);  // value &= range

        // A negative amount shifts right.
        TTI_SFPIADD(
            0,
            p_sfpu::LCONST_0,
            shift_reg::amount,
            sfpi::SFPIADD_MOD1_ARG_2SCOMP_LREG_DST | sfpi::SFPIADD_MOD1_CC_NONE);
        TTI_SFPSHFT(0, shift_reg::amount, shift_reg::value, SHIFT_MOD1);

        TT_SFPSTORE(shift_reg::value, MOD0, ADDR_MOD_6, offset2);
    });
#pragma GCC unroll 8
    for (int d = 1; d < ITERATIONS; d++) {
        TTI_REPLAY(0, row_len, 0, 0);
    }
}

template <bool APPROXIMATION_MODE, int ITERATIONS, InstrModLoadStore INSTRUCTION_MODE, bool SIGN_MAGNITUDE_FORMAT>
inline void calculate_binary_right_shift(
    const std::uint32_t dst_index_in0, const std::uint32_t dst_index_in1, const std::uint32_t dst_index_out) {
    static_assert(
        is_valid_instruction_mode(INSTRUCTION_MODE), "INSTRUCTION_MODE must be one of: INT32_2S_COMP, INT32, UINT16.");

    calculate_zeroing_right_shift<
        ITERATIONS,
        shift_load_store_mode<INSTRUCTION_MODE, SIGN_MAGNITUDE_FORMAT>,
        2 /* arithmetic */>(dst_index_in0, dst_index_in1, dst_index_out);
}

template <bool APPROXIMATION_MODE, int ITERATIONS, InstrModLoadStore INSTRUCTION_MODE, bool SIGN_MAGNITUDE_FORMAT>
inline void calculate_logical_right_shift(
    const std::uint32_t dst_index_in0, const std::uint32_t dst_index_in1, const std::uint32_t dst_index_out) {
    static_assert(
        is_valid_instruction_mode(INSTRUCTION_MODE), "INSTRUCTION_MODE must be one of: INT32_2S_COMP, INT32, UINT16.");

    calculate_zeroing_right_shift<
        ITERATIONS,
        shift_load_store_mode<INSTRUCTION_MODE, SIGN_MAGNITUDE_FORMAT>,
        0 /* logical */>(dst_index_in0, dst_index_in1, dst_index_out);
}

template <bool APPROXIMATION_MODE, int ITERATIONS, InstrModLoadStore INSTRUCTION_MODE, bool SIGN_MAGNITUDE_FORMAT>
inline void calculate_clamped_logical_right_shift(
    const std::uint32_t dst_index_in0, const std::uint32_t dst_index_in1, const std::uint32_t dst_index_out) {
    static_assert(
        INSTRUCTION_MODE == InstrModLoadStore::INT32,
        "Clamped logical right shift is only used for UInt32 operands in INT32 mode.");

    const std::uint32_t offset0 = shift_tile_offset(dst_index_in0);
    const std::uint32_t offset1 = shift_tile_offset(dst_index_in1);
    const std::uint32_t offset2 = shift_tile_offset(dst_index_out);

    constexpr std::uint32_t row_len = 9;
    load_replay_buf<Exec>(0, row_len, [offset0, offset1, offset2] {
        TT_SFPLOAD(shift_reg::value, InstrModLoadStore::INT32, ADDR_MOD_7, offset0);
        TT_SFPLOAD(shift_reg::amount, InstrModLoadStore::INT32, ADDR_MOD_7, offset1);

        // A shift amount outside [0, 32) shifts by 31. amount >> 5 (logical) is non-zero exactly for those.
        TTI_SFPSHFT((-5) & 0xFFF, shift_reg::amount, shift_reg::range, 5);
        TTI_SFPSETCC(0, shift_reg::range, 0, sfpi::SFPSETCC_MOD1_LREG_NE0);
        TTI_SFPLOADI(shift_reg::amount, sfpi::SFPLOADI_MOD0_USHORT, 31);
        TTI_SFPENCC(3, 0, 0, 10);

        // A negative amount shifts right.
        TTI_SFPIADD(
            0,
            p_sfpu::LCONST_0,
            shift_reg::amount,
            sfpi::SFPIADD_MOD1_ARG_2SCOMP_LREG_DST | sfpi::SFPIADD_MOD1_CC_NONE);
        TTI_SFPSHFT(0, shift_reg::amount, shift_reg::value, 0);

        TT_SFPSTORE(shift_reg::value, InstrModLoadStore::INT32, ADDR_MOD_6, offset2);
    });
#pragma GCC unroll 8
    for (int d = 1; d < ITERATIONS; d++) {
        TTI_REPLAY(0, row_len, 0, 0);
    }
}

}  // namespace sfpu
}  // namespace ckernel
