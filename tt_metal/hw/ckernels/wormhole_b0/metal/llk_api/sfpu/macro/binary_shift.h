// SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
//
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <cstdint>
#include <type_traits>

#include "ckernel.h"
#include "ckernel_defs.h"
#include "cmath_common.h"
#include "sanitizer/api.h"
#include "sfpi.h"
#include "sfpu/eltwise.h"
#include "sfpu/operation.h"
#include "tensor_shape.h"
#include "tensor_shape_coverage_math.h"

namespace llk::sfpu {

/// Shift @ref BinaryShift applies to each element a of one tile, by the element b of another.
enum class BinaryShiftMode {
    Left,          ///< a << b
    Right,         ///< a >> b: arithmetic for Int32, logical for UInt32 and UInt16
    LogicalRight,  ///< a >> b, logical for every format
};

class BinaryShift : public Operation {
private:
    static constexpr bool is_supported(::DataFormat format) {
        return format == ::DataFormat::Int32 || format == ::DataFormat::UInt32 || format == ::DataFormat::UInt16;
    }

    template <::DataFormat format>
    using vector_type = std::conditional_t<format == ::DataFormat::UInt16, sfpi::vUInt, sfpi::vInt>;

    // The shifts work on two's complement lanes, which I32 loads and stores on both architectures.
    static constexpr sfpi::DataLayout layout(::DataFormat format) {
        return format == ::DataFormat::UInt16 ? sfpi::DataLayout::U16 : sfpi::DataLayout::I32;
    }

    /// False for every @p mode. A static_assert on it fires only in the branch that is instantiated.
    template <BinaryShiftMode>
    static constexpr bool always_false = false;

    // Bits in a lane: a shift amount in [0, shift_lane_bits) is in range.
    static constexpr int shift_lane_bits = 32;

    // Right on UInt32 shifts by this when the amount is out of range, as the scalar right_shift_tile does.
    static constexpr int clamped_shift = shift_lane_bits - 1;

    // Architecture: Wormhole has no arithmetic SFPSHFT, and tests the shift amount's range with no constant.

    /// Wormhole's range tests hold no constant in a register.
    struct Constants {};

    static Constants constants() { return {}; }

    // log2 of the 32-bit lane width: (unsigned)shift >> shift_range_log2 != 0 exactly when shift is outside [0, 32).
    static constexpr int shift_range_log2 = 5;
    static_assert((1 << shift_range_log2) == shift_lane_bits);

    // The sign bit of a 32-bit lane.
    static constexpr std::uint32_t sign_bit_mask = 0x80000000u;

    /**
     * Lanes whose shift amount is outside [0, 32), negative amounts included.
     *
     * LogicalRight and Right on UInt32 read the amount again after the test, so it is compared. Left and Right on
     * Int32 read it for the last time here and shift its in-range bits out in place. UInt16 zero-extends the amount on
     * load, so for Left and Right one compare does.
     */
    template <BinaryShiftMode mode, ::DataFormat format>
    [[gnu::always_inline]] static sfpi::vBool out_of_range(const Constants&, const sfpi::vInt shift) {
        if constexpr (
            mode == BinaryShiftMode::LogicalRight ||
            (mode == BinaryShiftMode::Right && format == ::DataFormat::UInt32)) {
            return shift < 0 || shift >= shift_lane_bits;
        } else if constexpr (format == ::DataFormat::UInt16) {
            return shift >= shift_lane_bits;
        } else {
            return sfpi::shft(sfpi::as<sfpi::vUInt>(shift), -shift_range_log2, sfpi::ShiftMode::Logical) != 0;
        }
    }

    /// value >> shift, arithmetic, for Right on Int32 and UInt16; 0 for an amount outside [0, 32).
    template <::DataFormat format>
    [[gnu::always_inline]] static sfpi::vUInt arithmetic_right(
        const Constants& constants, sfpi::vUInt value, const sfpi::vInt shift) {
        if constexpr (format == ::DataFormat::UInt16) {
            // U16 zero-extends the value on load, so the logical shift is the arithmetic one. Zeroing the operand
            // rather than the result keeps the single shift right for those lanes.
            v_if((out_of_range<BinaryShiftMode::Right, format>(constants, shift))) { value = 0; }
            v_endif;
            return sfpi::shft(value, -shift, sfpi::ShiftMode::Logical);
        } else {
            const sfpi::vInt neg_shift = -shift;
            sfpi::vUInt result = sfpi::shft(value, neg_shift, sfpi::ShiftMode::Logical);
            // With b = 2^31 >> shift, logical, (result ^ b) - b sign-extends result from bit 31 - shift.
            const sfpi::vUInt b = sfpi::shft(sfpi::vUInt(sign_bit_mask), neg_shift, sfpi::ShiftMode::Logical);
            result = (result ^ b) - b;
            v_if((out_of_range<BinaryShiftMode::Right, format>(constants, shift))) { result = 0; }
            v_endif;
            return result;
        }
    }

public:
    /**
     * @brief Reset the SFPU config and the read/write counters for @ref execute.
     *
     * @note Call before @ref execute, and again after an op that changes either.
     */
    static void init() {
        SAN_HOOK(unsupported());
        reset_sfpu_config();
        // execute walks from wherever the Dest counter is, and a hand-written SFPU walk can leave it moved.
        ckernel::math::reset_counters(ckernel::p_setrwc::SET_ABD_F);
    }

    /**
     * @brief output = left << right or left >> right, as mode selects, over shape. A shift amount outside [0, 32)
     *        gives 0, except for Right on UInt32, which shifts by 31. Any operand may be the same tile as another.
     *
     * @tparam mode: Shift to apply
     * @tparam format: Format Dest holds: Int32, UInt32 or UInt16
     * @tparam sync: Dest sync mode, values = <SyncHalf/SyncFull>
     * @tparam shape: Region of the output and input tiles to process
     * @tparam padding: Whether the call may compute on lanes outside shape. See @ref PaddingAgnostic.
     * @param output: Dest tile the result is written to
     * @param left: Dest tile of the values to shift
     * @param right: Dest tile of the shift amounts
     * @note Call @ref init before this function.
     */
    template <
        BinaryShiftMode mode,
        ::DataFormat format,
        ckernel::DstSync sync,
        ckernel::TensorShape shape,
        PaddingAgnostic padding = PaddingAgnostic::Yes>
    [[gnu::always_inline]] static void execute(
        const std::uint32_t output, const std::uint32_t left, const std::uint32_t right) {
        static_assert(is_supported(format), "BinaryShift: Dest format must be Int32, UInt32 or UInt16");
        assert_shape_walkable<shape>();
        assert_walk_agnostic<shape, padding>();
        LLK_VALIDATE_TENSOR_SHAPE_MATH("llk::sfpu::BinaryShift::execute", shape);
        assert_dest_index_valid<sync>(output);
        assert_dest_index_valid<sync>(left);
        assert_dest_index_valid<sync>(right);
        SAN_HOOK(unsupported());

        using vType = vector_type<format>;

        const Constants consts = constants();

        eltwise_binary<shape, padding>(
            output,
            left,
            right,
            [consts](const DestRegister& out, const DestRegister& a, const DestRegister& b)
                __attribute__((always_inline)) {
                    const vType x = a.mode<layout(format)>();
                    const vType y = b.mode<layout(format)>();
                    sfpi::vUInt value = sfpi::as<sfpi::vUInt>(x);
                    sfpi::vInt shift = sfpi::as<sfpi::vInt>(y);
                    sfpi::vUInt result;
                    if constexpr (mode == BinaryShiftMode::Left) {
                        result = sfpi::shft(value, shift, sfpi::ShiftMode::Logical);
                        v_if((out_of_range<mode, format>(consts, shift))) { result = 0; }
                        v_endif;
                    } else if constexpr (mode == BinaryShiftMode::Right && format == ::DataFormat::UInt32) {
                        v_if((out_of_range<mode, format>(consts, shift))) { shift = clamped_shift; }
                        v_endif;
                        result = sfpi::shft(value, -shift, sfpi::ShiftMode::Logical);
                    } else if constexpr (mode == BinaryShiftMode::Right) {
                        result = arithmetic_right<format>(consts, value, shift);
                    } else if constexpr (mode == BinaryShiftMode::LogicalRight) {
                        // Zeroing the operand rather than the result keeps the single shift below right for those
                        // lanes.
                        v_if((out_of_range<mode, format>(consts, shift))) { value = 0; }
                        v_endif;
                        result = sfpi::shft(value, -shift, sfpi::ShiftMode::Logical);
                    } else {
                        static_assert(always_false<mode>, "BinaryShift: unhandled BinaryShiftMode");
                    }
                    // Outside the v_if: every lane must be written, and the store is what advances Dest.
                    out.mode<layout(format)>() = sfpi::as<vType>(result);
                });
    }

    /// @brief No-op: BinaryShift leaves nothing to restore.
    static void uninit() {}
};

}  // namespace llk::sfpu
