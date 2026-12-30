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

/// Operation @ref BinaryBitwise applies between the elements a and b of two tiles.
enum class BinaryBitwiseMode {
    And,  ///< a & b
    Or,   ///< a | b
    Xor,  ///< a ^ b
};

class BinaryBitwise : public Operation {
private:
    static constexpr bool is_supported(::DataFormat format) {
        return format == ::DataFormat::Int32 || format == ::DataFormat::UInt32 || format == ::DataFormat::UInt16;
    }

    template <::DataFormat format>
    using vector_type = std::conditional_t<format == ::DataFormat::UInt16, sfpi::vUInt, sfpi::vInt>;

    // 32-bit integers are two's complement in Dest; Wormhole's default int layout is sign-magnitude.
    static constexpr sfpi::DataLayout layout(::DataFormat format) {
        return format == ::DataFormat::UInt16 ? sfpi::DataLayout::U16 : sfpi::DataLayout::I32;
    }

    /// False for every @p mode. A static_assert on it fires only in the branch that is instantiated.
    template <BinaryBitwiseMode>
    static constexpr bool always_false = false;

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
     * @brief output = left <mode> right, bit by bit, over shape. Any operand may be the same tile as another.
     *
     * @tparam mode: Operation between the two inputs
     * @tparam format: Format Dest holds: Int32, UInt32 or UInt16
     * @tparam sync: Dest sync mode, values = <SyncHalf/SyncFull>
     * @tparam shape: Region of the output and input tiles to process
     * @tparam padding: Whether the call may compute on lanes outside shape. See @ref PaddingAgnostic.
     * @param output: Dest tile the result is written to
     * @param left: Dest tile of the first input
     * @param right: Dest tile of the second input
     * @note Call @ref init before this function.
     */
    template <
        BinaryBitwiseMode mode,
        ::DataFormat format,
        ckernel::DstSync sync,
        ckernel::TensorShape shape,
        PaddingAgnostic padding = PaddingAgnostic::Yes>
    [[gnu::always_inline]] static void execute(
        const std::uint32_t output, const std::uint32_t left, const std::uint32_t right) {
        static_assert(is_supported(format), "BinaryBitwise: Dest format must be Int32, UInt32 or UInt16");
        assert_shape_walkable<shape>();
        assert_walk_agnostic<shape, padding>();
        LLK_VALIDATE_TENSOR_SHAPE_MATH("llk::sfpu::BinaryBitwise::execute", shape);
        assert_dest_index_valid<sync>(output);
        assert_dest_index_valid<sync>(left);
        assert_dest_index_valid<sync>(right);
        SAN_HOOK(unsupported());

        using vType = vector_type<format>;

        eltwise_binary<shape, padding>(
            output,
            left,
            right,
            [](const DestRegister& out, const DestRegister& a, const DestRegister& b) __attribute__((always_inline)) {
                const vType x = a.mode<layout(format)>();
                const vType y = b.mode<layout(format)>();
                vType result;
                if constexpr (mode == BinaryBitwiseMode::And) {
                    result = x & y;
                } else if constexpr (mode == BinaryBitwiseMode::Or) {
                    result = x | y;
                } else if constexpr (mode == BinaryBitwiseMode::Xor) {
                    result = x ^ y;
                } else {
                    static_assert(always_false<mode>, "BinaryBitwise: unhandled BinaryBitwiseMode");
                }
                out.mode<layout(format)>() = result;
            });
    }

    /// @brief No-op: BinaryBitwise leaves nothing to restore.
    static void uninit() {}
};

}  // namespace llk::sfpu
