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

class LogicalNot : public Operation {
private:
    static constexpr bool is_floating(::DataFormat format) {
        return format == ::DataFormat::Float32 || format == ::DataFormat::Float16_b || format == ::DataFormat::Bfp8_b ||
               format == ::DataFormat::Bfp4_b;
    }

    static constexpr bool is_integral(::DataFormat format) {
        return format == ::DataFormat::Int32 || format == ::DataFormat::UInt32 || format == ::DataFormat::UInt16;
    }

    template <::DataFormat format>
    using vector_type = std::conditional_t<
        format == ::DataFormat::UInt16,
        sfpi::vUInt,
        std::conditional_t<is_integral(format), sfpi::vInt, sfpi::vFloat>>;

    static constexpr sfpi::DataLayout layout(::DataFormat format) {
        return format == ::DataFormat::UInt16 ? sfpi::DataLayout::U16
               : is_integral(format)          ? sfpi::DataLayout::I32
                                              : sfpi::DataLayout::Default;
    }

    // As the legacy kernel: each face's row loop stays rolled.
    static constexpr EltwiseOptions::Struct OPTIONS = EltwiseOptions().unroll_vectors(0).create();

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
     * @brief output = input == 0 ? 1 : 0, over shape. Out of place; pass output == input to operate in place.
     *
     * @tparam format: Data format of the tiles: Float32, Float16_b, Bfp8_b, Bfp4_b, Int32, UInt32 or UInt16.
     *         The float formats are read from Dest as floats.
     * @tparam sync: Dest sync mode, values = <SyncHalf/SyncFull>
     * @tparam shape: Region of the output and input tiles to process
     * @tparam padding: Whether the call may compute on lanes outside shape. See @ref PaddingAgnostic.
     * @param output: Dest tile the result is written to
     * @param input: Dest tile read
     * @note Call @ref init before this function.
     */
    template <
        ::DataFormat format,
        ckernel::DstSync sync,
        ckernel::TensorShape shape,
        PaddingAgnostic padding = PaddingAgnostic::Yes>
    [[gnu::always_inline]] static void execute(const std::uint32_t output, const std::uint32_t input) {
        static_assert(
            is_floating(format) || is_integral(format),
            "LogicalNot: format must be Float32, Float16_b, Bfp8_b, Bfp4_b, Int32, UInt32 or UInt16");
        assert_shape_walkable<shape>();
        assert_walk_agnostic<shape, padding>();
        LLK_VALIDATE_TENSOR_SHAPE_MATH("llk::sfpu::LogicalNot::execute", shape);
        assert_dest_index_valid<sync>(output);
        assert_dest_index_valid<sync>(input);
        SAN_HOOK(unsupported());

        using vType = vector_type<format>;

        eltwise_unary<shape, padding, OPTIONS>(
            output, input, [](const DestRegister& out, const DestRegister& in) __attribute__((always_inline)) {
                vType x = in.mode<layout(format)>();
                if constexpr (is_floating(format)) {
                    // x == 0 compares all 32 bits, so -0.0 needs its sign cleared to count as zero.
                    x = sfpi::setsgn(x, 0 /*sgn*/);
                }
                vType result = 0;
                v_if(x == 0) { result = 1; }
                v_endif;
                // Outside the v_if: every lane must be written, and the store is what advances Dest.
                out.mode<layout(format)>() = result;
            });
    }

    /// @brief No-op: LogicalNot leaves nothing to restore.
    static void uninit() {}
};

}  // namespace llk::sfpu
