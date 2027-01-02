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

/// Operation @ref UnaryBitwise applies between each element x and the scalar s.
enum class UnaryBitwiseMode {
    And,  ///< x & s
    Or,   ///< x | s
    Xor,  ///< x ^ s
};

class UnaryBitwise : public Operation {
private:
    static constexpr bool is_supported(::DataFormat format) {
        return format == ::DataFormat::Int32 || format == ::DataFormat::UInt32 || format == ::DataFormat::UInt16;
    }

    /// False for every @p mode, so a static_assert on it fires only in the branch that is instantiated.
    template <UnaryBitwiseMode>
    static constexpr bool always_false = false;

    template <::DataFormat format>
    using vector_type = std::conditional_t<format == ::DataFormat::UInt16, sfpi::vUInt, sfpi::vInt>;

    // Int32 and UInt32 are read as raw 32-bit words, UInt16 as raw 16-bit words.
    static constexpr sfpi::DataLayout layout(::DataFormat format) {
        return format == ::DataFormat::UInt16 ? sfpi::DataLayout::U16 : sfpi::DataLayout::I32;
    }

    template <::DataFormat format>
    static vector_type<format> scalar_value(const std::uint32_t scalar) {
        if constexpr (format == ::DataFormat::UInt16) {
            return static_cast<unsigned>(scalar);
        } else {
            return static_cast<int>(scalar);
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
     * @brief output = input <mode> scalar, over shape. Out of place; pass output == input to operate in place.
     *
     * @tparam mode: Operation between each element and the scalar
     * @tparam format: Format Dest holds: Int32, UInt32 or UInt16
     * @tparam sync: Dest sync mode, values = <SyncHalf/SyncFull>
     * @tparam shape: Region of the output and input tiles to process
     * @tparam padding: Whether the call may compute on lanes outside shape. See @ref PaddingAgnostic.
     * @param output: Dest tile the result is written to
     * @param input: Dest tile read
     * @param scalar: The scalar's bits. For UInt16, only the low 16 bits reach the result.
     * @note Call @ref init before this function.
     */
    template <
        UnaryBitwiseMode mode,
        ::DataFormat format,
        ckernel::DstSync sync,
        ckernel::TensorShape shape,
        PaddingAgnostic padding = PaddingAgnostic::Yes>
    [[gnu::always_inline]] static void execute(
        const std::uint32_t output, const std::uint32_t input, const std::uint32_t scalar) {
        static_assert(is_supported(format), "UnaryBitwise: Dest format must be Int32, UInt32 or UInt16");
        assert_shape_walkable<shape>();
        assert_walk_agnostic<shape, padding>();
        LLK_VALIDATE_TENSOR_SHAPE_MATH("llk::sfpu::UnaryBitwise::execute", shape);
        assert_dest_index_valid<sync>(output);
        assert_dest_index_valid<sync>(input);
        SAN_HOOK(unsupported());

        using vType = vector_type<format>;
        const vType value = scalar_value<format>(scalar);

        eltwise_unary<shape, padding>(
            output, input, [value](const DestRegister& out, const DestRegister& in) __attribute__((always_inline)) {
                const vType x = in.mode<layout(format)>();
                vType result;
                if constexpr (mode == UnaryBitwiseMode::And) {
                    result = x & value;
                } else if constexpr (mode == UnaryBitwiseMode::Or) {
                    result = x | value;
                } else if constexpr (mode == UnaryBitwiseMode::Xor) {
                    result = x ^ value;
                } else {
                    static_assert(always_false<mode>, "UnaryBitwise: unhandled UnaryBitwiseMode");
                }
                out.mode<layout(format)>() = result;
            });
    }

    /// @brief No-op: UnaryBitwise leaves nothing to restore.
    static void uninit() {}
};

}  // namespace llk::sfpu
