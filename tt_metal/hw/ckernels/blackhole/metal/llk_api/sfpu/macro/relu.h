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
#include "sfpu/ckernel_sfpu_converter.h"
#include "sfpu/eltwise.h"
#include "sfpu/operation.h"
#include "tensor_shape.h"
#include "tensor_shape_coverage_math.h"

namespace llk::sfpu {

/// Bound Relu applies to each element x with the threshold t.
enum class ReluMode {
    Min,  ///< max(x, t): relu is Min at t = 0
    Max,  ///< max(min(x, t), 0), which is min(x, t) on an unsigned format
};

class Relu : public Operation {
private:
    /// False for every mode, so a static_assert on it fires only in the branch that is instantiated.
    template <ReluMode>
    static constexpr bool always_false = false;

    /// Dest layout of the format. Int32 is two's complement on both architectures.
    static constexpr sfpi::DataLayout layout(const ::DataFormat format) {
        switch (format) {
            case ::DataFormat::Int32: return sfpi::DataLayout::I32;
            case ::DataFormat::UInt32: return sfpi::DataLayout::U32;
            case ::DataFormat::UInt16: return sfpi::DataLayout::U16;
            default: return sfpi::DataLayout::Default;
        }
    }

    template <::DataFormat format>
    using vector_type = std::conditional_t<format == ::DataFormat::Int32, sfpi::vInt, sfpi::vUInt>;

    template <ckernel::TensorShape shape, PaddingAgnostic padding>
    [[gnu::always_inline]] static void store_zero(const std::uint32_t output) {
        eltwise<shape, padding>(output, [](const DestRegister& out) __attribute__((always_inline)) {
            out.mode<layout(::DataFormat::Int32)>() = sfpi::vInt(0);
        });
    }

    /// max (picks_max) or min of x and the threshold, with SFPSWAP on the raw bits. SFPSWAP orders them by sign
    /// and magnitude, which is the integer order while bit 31 is clear. complements runs it on ~x and ~threshold,
    /// for operands that are only in order that way.
    template <
        bool complements,
        bool picks_max,
        ::DataFormat format,
        ckernel::TensorShape shape,
        PaddingAgnostic padding>
    [[gnu::always_inline]] static void bound(
        const std::uint32_t output, const std::uint32_t input, const std::uint32_t threshold) {
        const sfpi::vSMag t = sfpi::as<sfpi::vSMag>(sfpi::vUInt(complements ? ~threshold : threshold));

        eltwise_unary<shape, padding>(
            output, input, [t](const DestRegister& out, const DestRegister& in) __attribute__((always_inline)) {
                using vType = vector_type<format>;
                vType x = in.mode<layout(format)>();
                if constexpr (complements) {
                    x = ~x;
                }
                const sfpi::vSMag bits = sfpi::as<sfpi::vSMag>(x);
                vType result = sfpi::as<vType>(picks_max ? sfpi::max(bits, t) : sfpi::min(bits, t));
                if constexpr (complements) {
                    result = ~result;
                }
                out.mode<layout(format)>() = result;
            });
    }

    /// max(x, t) for Min, max(min(x, t), 0) for Max. Split on the threshold's sign: the signed compare
    /// subtracts, so it is only right on operands less than 2^31 apart.
    template <ReluMode mode, ckernel::TensorShape shape, PaddingAgnostic padding>
    [[gnu::always_inline]] static void bound_int32(
        const std::uint32_t output, const std::uint32_t input, const std::uint32_t threshold) {
        constexpr sfpi::DataLayout I32 = layout(::DataFormat::Int32);
        const int scalar = static_cast<int>(threshold);
        const sfpi::vInt t = scalar;

        if constexpr (mode == ReluMode::Min) {
            if (scalar == 0) {
                eltwise_unary<shape, padding>(
                    output, input, [](const DestRegister& out, const DestRegister& in) __attribute__((always_inline)) {
                        sfpi::vInt x = in.mode<I32>();
                        v_if(x < 0) { x = 0; }
                        v_endif;
                        out.mode<I32>() = x;
                    });
            } else if (scalar > 0) {
                eltwise_unary<shape, padding>(
                    output, input, [t](const DestRegister& out, const DestRegister& in) __attribute__((always_inline)) {
                        sfpi::vInt x = in.mode<I32>();
                        v_if(x < 0) { x = t; }
                        v_endif;
                        v_if(x < t) { x = t; }
                        v_endif;
                        out.mode<I32>() = x;
                    });
            } else {
                eltwise_unary<shape, padding>(
                    output, input, [t](const DestRegister& out, const DestRegister& in) __attribute__((always_inline)) {
                        sfpi::vInt x = in.mode<I32>();
                        v_if(x < 0) {
                            v_if(x < t) { x = t; }
                            v_endif;
                        }
                        v_endif;
                        out.mode<I32>() = x;
                    });
            }
        } else {
            if (scalar >= 0) {
                eltwise_unary<shape, padding>(
                    output, input, [t](const DestRegister& out, const DestRegister& in) __attribute__((always_inline)) {
                        sfpi::vInt x = in.mode<I32>();
                        v_if(x < 0) { x = 0; }
                        v_endif;
                        v_if(x > t) { x = t; }
                        v_endif;
                        out.mode<I32>() = x;
                    });
            } else {
                store_zero<shape, padding>(output);
            }
        }
    }

    /// max(x, t) for Min, min(x, t) for Max. The operands are below 2^16, so the compare can't overflow.
    template <ReluMode mode, ckernel::TensorShape shape, PaddingAgnostic padding>
    [[gnu::always_inline]] static void bound_uint16(
        const std::uint32_t output, const std::uint32_t input, const std::uint32_t threshold) {
        constexpr sfpi::DataLayout U16 = layout(::DataFormat::UInt16);
        const sfpi::vUInt t = threshold;

        eltwise_unary<shape, padding>(
            output, input, [t](const DestRegister& out, const DestRegister& in) __attribute__((always_inline)) {
                sfpi::vUInt x = in.mode<U16>();
                if constexpr (mode == ReluMode::Min) {
                    v_if(x < t) { x = t; }
                    v_endif;
                } else {
                    v_if(x > t) { x = t; }
                    v_endif;
                }
                out.mode<U16>() = x;
            });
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
     * @brief output = mode(input, threshold), over shape. Out of place; pass output == input to operate in place.
     *
     * Floats are ordered by sign and magnitude: -NaN < -Inf < ... < -0 < +0 < ... < +Inf < +NaN.
     *
     * @tparam mode: Bound to apply. See @ref ReluMode.
     * @tparam format: Format of the data in Dest, values = <Float32/Int32/UInt32/UInt16>. Float32 covers every float
     *                 format.
     * @tparam sync: Dest sync mode, values = <SyncHalf/SyncFull>
     * @tparam shape: Region of the output and input tiles to process
     * @tparam padding: Whether the call may compute on lanes outside shape. See @ref PaddingAgnostic.
     * @param output: Dest tile the result is written to
     * @param input: Dest tile read
     * @param threshold: The threshold's bits: fp32 for a float format, the integer itself otherwise
     * @note Call @ref init before this function. ReluMode::Max on Float32 overwrites vConstFloatPrgm1.
     */
    template <
        ReluMode mode,
        ::DataFormat format,
        ckernel::DstSync sync,
        ckernel::TensorShape shape,
        PaddingAgnostic padding = PaddingAgnostic::Yes>
    [[gnu::always_inline]] static void execute(
        const std::uint32_t output, const std::uint32_t input, const std::uint32_t threshold) {
        assert_shape_walkable<shape>();
        assert_walk_agnostic<shape, padding>();
        LLK_VALIDATE_TENSOR_SHAPE_MATH("llk::sfpu::Relu::execute", shape);
        assert_dest_index_valid<sync>(output);
        assert_dest_index_valid<sync>(input);
        SAN_HOOK(unsupported());
        static_assert(
            format == ::DataFormat::Float32 || format == ::DataFormat::Int32 || format == ::DataFormat::UInt32 ||
                format == ::DataFormat::UInt16,
            "Relu: format must be Float32, Int32, UInt32 or UInt16");

        if constexpr (format == ::DataFormat::Int32) {
            bound_int32<mode, shape, padding>(output, input, threshold);
        } else if constexpr (format == ::DataFormat::UInt32) {
            // Bit 31 of the threshold picks the form that is in order.
            constexpr bool is_min = mode == ReluMode::Min;
            if (static_cast<int>(threshold) >= 0) {
                bound<true, is_min, format, shape, padding>(output, input, threshold);
            } else {
                bound<false, !is_min, format, shape, padding>(output, input, threshold);
            }
        } else if constexpr (format == ::DataFormat::UInt16) {
            bound_uint16<mode, shape, padding>(output, input, threshold);
        } else if constexpr (mode == ReluMode::Min) {
            const sfpi::vFloat lower = ckernel::sfpu::Converter::as_float(threshold);

            eltwise_unary<shape, padding>(
                output, input, [lower](const DestRegister& out, const DestRegister& in) __attribute__((always_inline)) {
                    out = sfpi::max(sfpi::vFloat(in), lower);
                });
        } else if constexpr (mode == ReluMode::Max) {
            // SFPSWAP writes both operands but can't write a constant register, which saves a copy per vector.
            sfpi::vConstFloatPrgm1 = ckernel::sfpu::Converter::as_float(threshold);

            eltwise_unary<shape, padding>(
                output, input, [](const DestRegister& out, const DestRegister& in) __attribute__((always_inline)) {
                    // The threshold first: a negative one gives 0, and a NaN is gone before the clamp at 0.
                    out = sfpi::max(sfpi::min(sfpi::vFloat(in), sfpi::vFloat(sfpi::vConstFloatPrgm1)), 0.0f);
                });
        } else {
            static_assert(always_false<mode>, "Relu: unhandled ReluMode");
        }
    }

    /// @brief No-op: Relu leaves nothing to restore.
    static void uninit() {}
};

}  // namespace llk::sfpu
