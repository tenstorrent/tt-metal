// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <cstdint>
#include <type_traits>

#include "ckernel_addrmod.h"
#include "ckernel_ops.h"
#include "sfpi.h"
#include "ckernel_sfpu_operand.h"

namespace ckernel {
namespace sfpu {

// The sfpi DataLayout whose load/store format byte matches the InstrModLoadStore the caller asked
// for: UINT16 (6) is sfpi's U16, INT32 (4) is sfpi's I32. On Blackhole INT32_2S_COMP loads the same
// raw bits as INT32 -- the sign-magnitude conversion its name implies has no effect there (see
// _add_int_) -- so it maps to I32 as well. Mapping it to SM32 instead would make sfpi wrap every
// load and store in a sign-magnitude conversion.
template <InstrModLoadStore INSTRUCTION_MODE>
inline constexpr sfpi::DataLayout shift_layout() {
    return (INSTRUCTION_MODE == InstrModLoadStore::UINT16) ? sfpi::DataLayout::U16 : sfpi::DataLayout::I32;
}

// The in-register value type the layout can load and store: U16 holds unsigned lanes, I32 holds
// signed (2's-complement) lanes.
template <sfpi::DataLayout LAYOUT>
using shift_vtype = std::conditional_t<LAYOUT == sfpi::DataLayout::U16, sfpi::vUInt, sfpi::vInt>;

// sfpi walks Dest in units of SFP_DESTREG_STRIDE, so a tile is 32 rows here rather than the 64
// rows a raw TT_SFPLOAD dest-row immediate counts.
constexpr std::uint32_t dst_tile_size_sfpi = 32;

// A shift amount is in range exactly when it has no bit set outside [0, 32), which covers the
// negative amounts too. Testing the mask costs one SFPAND against a loop-invariant register,
// where `shift < 0 || shift >= 32` costs an SFPSETCC/SFPIADD/SFPCOMPC triple.
constexpr int shift_out_of_range_mask = ~31;

// The out-of-range mask, kept in a register across the rows.
struct ShiftSetup {
    sfpi::vInt out_of_range;
};

/** @brief Left shift math policy (inputs: value, amount). SIGN_MAGNITUDE_FORMAT: sign-magnitude Int32 operands. */
template <typename VALUE = sfpi::vInt, bool SIGN_MAGNITUDE_FORMAT = false>
struct BinaryLeftShiftMath {
    static_assert(
        !SIGN_MAGNITUDE_FORMAT || std::is_same_v<VALUE, sfpi::vInt>, "SIGN_MAGNITUDE_FORMAT applies to Int32 only.");

    using value_type = VALUE;

    using Setup = ShiftSetup;

    sfpi_inline static Setup setup() { return {shift_out_of_range_mask}; }

    sfpi_inline static VALUE apply(const Setup& setup, VALUE a, VALUE s) {
        if constexpr (SIGN_MAGNITUDE_FORMAT) {
            a = sfpi::convert<sfpi::vInt>(sfpi::as<sfpi::vSMag>(a));
            s = sfpi::convert<sfpi::vInt>(sfpi::as<sfpi::vSMag>(s));
        }
        sfpi::vInt shift = sfpi::as<sfpi::vInt>(s);

        // A positive shift amount shifts left.
        sfpi::vUInt result = sfpi::shft(sfpi::as<sfpi::vUInt>(a), shift, sfpi::ShiftMode::Logical);

        // A shift amount outside [0, 32) produces 0.
        v_if((shift & setup.out_of_range) != 0) { result = 0; }
        v_endif;

        if constexpr (SIGN_MAGNITUDE_FORMAT) {
            return sfpi::as<VALUE>(sfpi::convert<sfpi::vSMag>(sfpi::as<sfpi::vInt>(result)));
        } else {
            return sfpi::as<VALUE>(result);
        }
    }
};

/** @brief Math of op::BinaryLeftShift: I32 and U16 two's complement, SM32 sign-magnitude (Dest after the FPU). */
template <sfpi::DataLayout LAYOUT>
struct math_for<op::BinaryLeftShift, LAYOUT> {
    using type = std::conditional_t<
        LAYOUT == sfpi::DataLayout::SM32,
        BinaryLeftShiftMath<sfpi::vInt, true /*SIGN_MAGNITUDE_FORMAT*/>,
        std::conditional_t<
            LAYOUT == sfpi::DataLayout::I32,
            BinaryLeftShiftMath<sfpi::vInt>,
            std::conditional_t<LAYOUT == sfpi::DataLayout::U16, BinaryLeftShiftMath<sfpi::vUInt>, NoMath>>>;
};

template <bool APPROXIMATION_MODE, int ITERATIONS, InstrModLoadStore INSTRUCTION_MODE, bool SIGN_MAGNITUDE_FORMAT>
inline void calculate_binary_left_shift(
    const std::uint32_t dst_index_in0, const std::uint32_t dst_index_in1, const std::uint32_t dst_index_out) {
    static_assert(
        is_valid_instruction_mode(INSTRUCTION_MODE), "INSTRUCTION_MODE must be one of: INT32_2S_COMP, INT32, UINT16.");

    constexpr InstrModLoadStore sfpload_instr_mod =
        SIGN_MAGNITUDE_FORMAT ? InstrModLoadStore::INT32_2S_COMP : INSTRUCTION_MODE;
    constexpr sfpi::DataLayout layout = shift_layout<sfpload_instr_mod>();
    using vType = shift_vtype<layout>;

    const sfpi::vInt out_of_range = shift_out_of_range_mask;

#pragma GCC unroll 8
    for (int d = 0; d < ITERATIONS; d++) {
        vType a = sfpi::dst_reg[dst_index_in0 * dst_tile_size_sfpi].mode<layout>();
        vType s = sfpi::dst_reg[dst_index_in1 * dst_tile_size_sfpi].mode<layout>();
        sfpi::vInt shift = sfpi::as<sfpi::vInt>(s);

        // A positive shift amount shifts left.
        sfpi::vUInt result = sfpi::shft(sfpi::as<sfpi::vUInt>(a), shift, sfpi::ShiftMode::Logical);

        // A shift amount outside [0, 32) produces 0.
        v_if((shift & out_of_range) != 0) { result = 0; }
        v_endif;

        sfpi::dst_reg[dst_index_out * dst_tile_size_sfpi].mode<layout>() = sfpi::as<vType>(result);
        sfpi::dst_reg++;
    }
}

/** @brief Arithmetic right shift math policy (inputs: value, amount). SIGN_MAGNITUDE_FORMAT: sign-magnitude Int32. */
template <typename VALUE = sfpi::vInt, bool SIGN_MAGNITUDE_FORMAT = false>
struct BinaryRightShiftMath {
    static_assert(
        !SIGN_MAGNITUDE_FORMAT || std::is_same_v<VALUE, sfpi::vInt>, "SIGN_MAGNITUDE_FORMAT applies to Int32 only.");

    using value_type = VALUE;

    using Setup = ShiftSetup;

    sfpi_inline static Setup setup() { return {shift_out_of_range_mask}; }

    sfpi_inline static VALUE apply(const Setup& setup, VALUE a, VALUE s) {
        if constexpr (SIGN_MAGNITUDE_FORMAT) {
            a = sfpi::convert<sfpi::vInt>(sfpi::as<sfpi::vSMag>(a));
            s = sfpi::convert<sfpi::vInt>(sfpi::as<sfpi::vSMag>(s));
        }
        sfpi::vInt value = sfpi::as<sfpi::vInt>(a);
        sfpi::vInt shift = sfpi::as<sfpi::vInt>(s);

        // A shift amount outside [0, 32) produces 0, not the -1 an unbounded arithmetic shift of a
        // negative operand would give. Zeroing the operand rather than the result keeps the single
        // shift below correct for those lanes and lets the negation happen in place.
        v_if((shift & setup.out_of_range) != 0) { value = 0; }
        v_endif;

        // Blackhole's SFPSHFT fills the vacated high bits from the sign bit in arithmetic mode, so
        // a negative operand needs no hand-rolled mask of 1's. A negative amount shifts right.
        sfpi::vInt result = sfpi::shft(value, -shift, sfpi::ShiftMode::Arithmetic);

        if constexpr (SIGN_MAGNITUDE_FORMAT) {
            result = sfpi::as<sfpi::vInt>(sfpi::convert<sfpi::vSMag>(result));
        }
        return sfpi::as<VALUE>(result);
    }
};

/** @brief Math of op::BinaryRightShift: I32 and U16 two's complement, SM32 sign-magnitude (Dest after the FPU). */
template <sfpi::DataLayout LAYOUT>
struct math_for<op::BinaryRightShift, LAYOUT> {
    using type = std::conditional_t<
        LAYOUT == sfpi::DataLayout::SM32,
        BinaryRightShiftMath<sfpi::vInt, true /*SIGN_MAGNITUDE_FORMAT*/>,
        std::conditional_t<
            LAYOUT == sfpi::DataLayout::I32,
            BinaryRightShiftMath<sfpi::vInt>,
            std::conditional_t<LAYOUT == sfpi::DataLayout::U16, BinaryRightShiftMath<sfpi::vUInt>, NoMath>>>;
};

template <bool APPROXIMATION_MODE, int ITERATIONS, InstrModLoadStore INSTRUCTION_MODE, bool SIGN_MAGNITUDE_FORMAT>
inline void calculate_binary_right_shift(
    const std::uint32_t dst_index_in0, const std::uint32_t dst_index_in1, const std::uint32_t dst_index_out) {
    static_assert(
        is_valid_instruction_mode(INSTRUCTION_MODE), "INSTRUCTION_MODE must be one of: INT32_2S_COMP, INT32, UINT16.");

    constexpr InstrModLoadStore sfpload_instr_mod =
        SIGN_MAGNITUDE_FORMAT ? InstrModLoadStore::INT32_2S_COMP : INSTRUCTION_MODE;
    constexpr sfpi::DataLayout layout = shift_layout<sfpload_instr_mod>();
    using vType = shift_vtype<layout>;

    const sfpi::vInt out_of_range = shift_out_of_range_mask;

#pragma GCC unroll 8
    for (int d = 0; d < ITERATIONS; d++) {
        vType a = sfpi::dst_reg[dst_index_in0 * dst_tile_size_sfpi].mode<layout>();
        vType s = sfpi::dst_reg[dst_index_in1 * dst_tile_size_sfpi].mode<layout>();
        sfpi::vInt value = sfpi::as<sfpi::vInt>(a);
        sfpi::vInt shift = sfpi::as<sfpi::vInt>(s);

        // A shift amount outside [0, 32) produces 0, not the -1 an unbounded arithmetic shift of a
        // negative operand would give. Zeroing the operand rather than the result keeps the single
        // shift below correct for those lanes and lets the negation happen in place.
        v_if((shift & out_of_range) != 0) { value = 0; }
        v_endif;

        // Blackhole's SFPSHFT fills the vacated high bits from the sign bit in arithmetic mode, so
        // a negative operand needs no hand-rolled mask of 1's. A negative amount shifts right.
        sfpi::vInt result = sfpi::shft(value, -shift, sfpi::ShiftMode::Arithmetic);

        sfpi::dst_reg[dst_index_out * dst_tile_size_sfpi].mode<layout>() = sfpi::as<vType>(result);
        sfpi::dst_reg++;
    }
}

/** @brief Logical right shift math policy (inputs: value, amount). SIGN_MAGNITUDE_FORMAT: sign-magnitude Int32. */
template <typename VALUE = sfpi::vInt, bool SIGN_MAGNITUDE_FORMAT = false>
struct LogicalRightShiftMath {
    static_assert(
        !SIGN_MAGNITUDE_FORMAT || std::is_same_v<VALUE, sfpi::vInt>, "SIGN_MAGNITUDE_FORMAT applies to Int32 only.");

    using value_type = VALUE;

    using Setup = ShiftSetup;

    sfpi_inline static Setup setup() { return {shift_out_of_range_mask}; }

    sfpi_inline static VALUE apply(const Setup& setup, VALUE a, VALUE s) {
        if constexpr (SIGN_MAGNITUDE_FORMAT) {
            a = sfpi::convert<sfpi::vInt>(sfpi::as<sfpi::vSMag>(a));
            s = sfpi::convert<sfpi::vInt>(sfpi::as<sfpi::vSMag>(s));
        }
        sfpi::vUInt value = sfpi::as<sfpi::vUInt>(a);
        sfpi::vInt shift = sfpi::as<sfpi::vInt>(s);

        // A shift amount outside [0, 32) produces 0. Zeroing the operand rather than the result
        // keeps the single shift below correct for those lanes and lets the negation happen in
        // place.
        v_if((shift & setup.out_of_range) != 0) { value = 0; }
        v_endif;

        // A negative amount shifts right.
        sfpi::vUInt result = sfpi::shft(value, -shift, sfpi::ShiftMode::Logical);

        if constexpr (SIGN_MAGNITUDE_FORMAT) {
            return sfpi::as<VALUE>(sfpi::convert<sfpi::vSMag>(sfpi::as<sfpi::vInt>(result)));
        } else {
            return sfpi::as<VALUE>(result);
        }
    }
};

/** @brief Math of op::LogicalRightShift: I32 and U16 two's complement, SM32 sign-magnitude (Dest after the FPU). */
template <sfpi::DataLayout LAYOUT>
struct math_for<op::LogicalRightShift, LAYOUT> {
    using type = std::conditional_t<
        LAYOUT == sfpi::DataLayout::SM32,
        LogicalRightShiftMath<sfpi::vInt, true /*SIGN_MAGNITUDE_FORMAT*/>,
        std::conditional_t<
            LAYOUT == sfpi::DataLayout::I32,
            LogicalRightShiftMath<sfpi::vInt>,
            std::conditional_t<LAYOUT == sfpi::DataLayout::U16, LogicalRightShiftMath<sfpi::vUInt>, NoMath>>>;
};

template <bool APPROXIMATION_MODE, int ITERATIONS, InstrModLoadStore INSTRUCTION_MODE, bool SIGN_MAGNITUDE_FORMAT>
inline void calculate_logical_right_shift(
    const std::uint32_t dst_index_in0, const std::uint32_t dst_index_in1, const std::uint32_t dst_index_out) {
    static_assert(
        is_valid_instruction_mode(INSTRUCTION_MODE), "INSTRUCTION_MODE must be one of: INT32_2S_COMP, INT32, UINT16.");

    constexpr InstrModLoadStore sfpload_instr_mod =
        SIGN_MAGNITUDE_FORMAT ? InstrModLoadStore::INT32_2S_COMP : INSTRUCTION_MODE;
    constexpr sfpi::DataLayout layout = shift_layout<sfpload_instr_mod>();
    using vType = shift_vtype<layout>;

    const sfpi::vInt out_of_range = shift_out_of_range_mask;

#pragma GCC unroll 8
    for (int d = 0; d < ITERATIONS; d++) {
        vType a = sfpi::dst_reg[dst_index_in0 * dst_tile_size_sfpi].mode<layout>();
        vType s = sfpi::dst_reg[dst_index_in1 * dst_tile_size_sfpi].mode<layout>();
        sfpi::vUInt value = sfpi::as<sfpi::vUInt>(a);
        sfpi::vInt shift = sfpi::as<sfpi::vInt>(s);

        // A shift amount outside [0, 32) produces 0. Zeroing the operand rather than the result
        // keeps the single shift below correct for those lanes and lets the negation happen in
        // place.
        v_if((shift & out_of_range) != 0) { value = 0; }
        v_endif;

        // A negative amount shifts right.
        sfpi::vUInt result = sfpi::shft(value, -shift, sfpi::ShiftMode::Logical);

        sfpi::dst_reg[dst_index_out * dst_tile_size_sfpi].mode<layout>() = sfpi::as<vType>(result);
        sfpi::dst_reg++;
    }
}

/** @brief Logical right shift math policy for UInt32 held as Int32 bits; an amount outside [0, 32) shifts by 31. */
template <bool SIGN_MAGNITUDE_FORMAT = false>
struct ClampedLogicalRightShiftMath {
    using value_type = sfpi::vInt;

    using Setup = ShiftSetup;

    sfpi_inline static Setup setup() { return {shift_out_of_range_mask}; }

    sfpi_inline static sfpi::vInt apply(const Setup& setup, sfpi::vInt a, sfpi::vInt shift) {
        if constexpr (SIGN_MAGNITUDE_FORMAT) {
            a = sfpi::convert<sfpi::vInt>(sfpi::as<sfpi::vSMag>(a));
            shift = sfpi::convert<sfpi::vInt>(sfpi::as<sfpi::vSMag>(shift));
        }
        sfpi::vUInt value = sfpi::as<sfpi::vUInt>(a);

        v_if((shift & setup.out_of_range) != 0) { shift = 31; }
        v_endif;

        sfpi::vUInt result = sfpi::shft(value, -shift, sfpi::ShiftMode::Logical);
        if constexpr (SIGN_MAGNITUDE_FORMAT) {
            return sfpi::as<sfpi::vInt>(sfpi::convert<sfpi::vSMag>(sfpi::as<sfpi::vInt>(result)));
        } else {
            return sfpi::as<sfpi::vInt>(result);
        }
    }
};

/** @brief Math of op::ClampedLogicalRightShift: I32 two's complement, SM32 sign-magnitude (Dest after the FPU). */
template <sfpi::DataLayout LAYOUT>
struct math_for<op::ClampedLogicalRightShift, LAYOUT> {
    using type = std::conditional_t<
        LAYOUT == sfpi::DataLayout::SM32,
        ClampedLogicalRightShiftMath<true /*SIGN_MAGNITUDE_FORMAT*/>,
        std::conditional_t<LAYOUT == sfpi::DataLayout::I32, ClampedLogicalRightShiftMath<>, NoMath>>;
};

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
        v_endif;

        sfpi::vUInt result = sfpi::shft(value, -shift, sfpi::ShiftMode::Logical);
        sfpi::dst_reg[dst_index_out * dst_tile_size_sfpi] = sfpi::as<sfpi::vInt>(result);
        sfpi::dst_reg++;
    }
}

}  // namespace sfpu
}  // namespace ckernel
