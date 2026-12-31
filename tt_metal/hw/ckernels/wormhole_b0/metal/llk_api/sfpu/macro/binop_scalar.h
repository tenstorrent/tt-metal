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
#include "sfpu/macro/binop_scalar_mode.h"
#include "sfpu/micro/bf16_rne.h"
#include "sfpu/operation.h"
#include "tensor_shape.h"
#include "tensor_shape_coverage_math.h"

namespace llk::sfpu {

class BinopScalar : public Operation {
private:
    static constexpr bool is_integral(::DataFormat format) {
        return format == ::DataFormat::Int32 || format == ::DataFormat::UInt32;
    }

    static constexpr bool is_floating(::DataFormat format) {
        return format == ::DataFormat::Float32 || format == ::DataFormat::Float16_b;
    }

    template <BinopScalarMode mode, ::DataFormat format>
    static constexpr bool multiplies_integers = mode == BinopScalarMode::Mul && is_integral(format);

    /// False for every mode, so a static_assert on it fires only in the branch that is instantiated.
    template <BinopScalarMode>
    static constexpr bool always_false = false;

    template <::DataFormat format>
    using vector_type = std::conditional_t<is_integral(format), sfpi::vInt, sfpi::vFloat>;

    // Integers are two's complement in Dest; Wormhole's default int layout is sign-magnitude.
    static constexpr sfpi::DataLayout layout(::DataFormat format) {
        return is_integral(format) ? sfpi::DataLayout::I32 : sfpi::DataLayout::Default;
    }

    // An integer product goes through fp32, in chunks small enough to stay exact.
    static constexpr std::uint32_t CHUNK_BITS = 11;
    static constexpr std::uint32_t CHUNK_MASK = (1u << CHUNK_BITS) - 1;
    static constexpr float CHUNK_SUM_BIAS = 8388608.0f;  // 2**23

    /// The chunks of an integer scalar, (s2 << 22) | (s1 << 11) | s0.
    struct IntegerFactor {
        sfpi::vFloat s0;
        sfpi::vFloat s1;
        sfpi::vFloat s2;
    };

    [[gnu::always_inline]] static sfpi::vFloat chunk_to_float(const sfpi::vUInt chunk) {
        return sfpi::convert<sfpi::vFloat>(sfpi::as<sfpi::vMag>(chunk), sfpi::RoundMode::Nearest);
    }

    [[gnu::always_inline]] static IntegerFactor integer_factor(const std::uint32_t scalar) {
        return {
            chunk_to_float(scalar & CHUNK_MASK),
            chunk_to_float((scalar >> CHUNK_BITS) & CHUNK_MASK),
            chunk_to_float(scalar >> (2 * CHUNK_BITS))};
    }

    // x * factor modulo 2^32, which is the same for signed and unsigned operands:
    //   (top << 22) + (mid << 11) + low, with top = x0*s2 + x1*s1 + x2*s0, mid = x0*s1 + x1*s0, low = x0*s0
    // Each sum is below 2^23, so adding 2^23 leaves it exact in the mantissa.
    [[gnu::always_inline]] static sfpi::vInt multiply(const sfpi::vUInt x, const IntegerFactor& factor) {
        const sfpi::vFloat x2 = chunk_to_float(x >> (2 * CHUNK_BITS));
        const sfpi::vFloat x1 = chunk_to_float((x >> CHUNK_BITS) & sfpi::vConstIntPrgm0);
        const sfpi::vFloat x0 = chunk_to_float(x & sfpi::vConstIntPrgm0);

        sfpi::vFloat top = x0 * factor.s2 + sfpi::vConstFloatPrgm2;
        top = x1 * factor.s1 + top;
        top = x2 * factor.s0 + top;
        sfpi::vFloat mid = x0 * factor.s1 + sfpi::vConstFloatPrgm2;
        mid = x1 * factor.s0 + mid;
        const sfpi::vFloat low = x0 * factor.s0 + sfpi::vConstFloatPrgm2;

        // The shifts push the sign and exponent bits of mid and top past bit 31, so only low needs exman.
        sfpi::vUInt result = sfpi::exman(low);
        result += sfpi::as<sfpi::vUInt>(mid) << CHUNK_BITS;
        result += sfpi::as<sfpi::vUInt>(top) << (2 * CHUNK_BITS);
        return sfpi::as<sfpi::vInt>(result);
    }

    template <BinopScalarMode mode, ::DataFormat format>
    [[gnu::always_inline]] static auto scalar_value(const std::uint32_t scalar) {
        if constexpr (multiplies_integers<mode, format>) {
            return integer_factor(scalar);
        } else if constexpr (is_integral(format)) {
            return sfpi::vInt(static_cast<int>(scalar));
        } else {
            return sfpi::vFloat(ckernel::sfpu::Converter::as_float(scalar));
        }
    }

    /// Rounds to bf16 with the constants bound once per call.
    struct Bf16Rounding {
        sfpi::vUInt bias = kBf16RneBias;
        sfpi::vUInt mask = kBf16RneMask;

        [[gnu::always_inline]] sfpi::vFloat operator()(const sfpi::vFloat value) const {
            return float32_to_bf16_rne(value, bias, mask);
        }
    };

    struct NoRounding {
        template <typename Vector>
        [[gnu::always_inline]] Vector operator()(const Vector value) const {
            return value;
        }
    };

    // A 16-bit Dest truncates on store, while torch rounds rsub to nearest even.
    template <BinopScalarMode mode, ::DataFormat format>
    using rounding_type = std::
        conditional_t<mode == BinopScalarMode::Rsub && format == ::DataFormat::Float16_b, Bf16Rounding, NoRounding>;

    // Apart from execute because with DPRINT on the macro declares a format(), which can't shadow a template parameter.
    template <ckernel::TensorShape shape>
    [[gnu::always_inline]] static void validate_shape_coverage() {
        LLK_VALIDATE_TENSOR_SHAPE_MATH("llk::sfpu::BinopScalar::execute", shape);
    }

public:
    /**
     * @brief Reset the SFPU config and the read/write counters for @ref execute.
     *
     * @note Call before @ref execute, and again after an op that changes either. Mul on an integer format needs the
     *       overload that names both.
     */
    static void init() {
        SAN_HOOK(unsupported());
        reset_sfpu_config();
        // execute walks from wherever the Dest counter is, and a hand-written SFPU walk can leave it moved.
        ckernel::math::reset_counters(ckernel::p_setrwc::SET_ABD_F);
    }

    /**
     * @brief As @ref init, plus the constants Mul on an integer format reads.
     *
     * @tparam mode: Mode @ref execute is called with
     * @tparam format: Format @ref execute is called with
     * @note Call before @ref execute, and again after an op that writes the programmable constants.
     */
    template <BinopScalarMode mode, ::DataFormat format>
    static void init() {
        init();
        if constexpr (multiplies_integers<mode, format>) {
            sfpi::vConstIntPrgm0 = CHUNK_MASK;
            sfpi::vConstFloatPrgm2 = CHUNK_SUM_BIAS;
        }
    }

    /**
     * @brief Apply mode to input and scalar over shape. Out of place; pass output == input to operate in place.
     *
     * @tparam mode: Operation between each element and the scalar
     * @tparam format: Format Dest holds: Float32, Float16_b, Int32 or UInt32. An integer format has no Div and wraps
     *         modulo 2^32.
     * @tparam sync: Dest sync mode, values = <SyncHalf/SyncFull>
     * @tparam shape: Region of the output and input tiles to process
     * @tparam padding: Whether the call may compute on lanes outside shape. See @ref PaddingAgnostic.
     * @param output: Dest tile the result is written to
     * @param input: Dest tile read
     * @param scalar: The scalar's bits: an fp32 value, or an integer for an integer format
     * @note Call @ref init before this function.
     */
    template <
        BinopScalarMode mode,
        ::DataFormat format,
        ckernel::DstSync sync,
        ckernel::TensorShape shape,
        PaddingAgnostic padding = PaddingAgnostic::Yes>
    [[gnu::always_inline]] static void execute(
        const std::uint32_t output, const std::uint32_t input, const std::uint32_t scalar) {
        static_assert(
            is_integral(format) || is_floating(format),
            "BinopScalar: Dest format must be Float32, Float16_b, Int32 or UInt32");
        static_assert(
            !(is_integral(format) && mode == BinopScalarMode::Div), "BinopScalar: Div needs a floating-point format");
        assert_shape_walkable<shape>();
        assert_walk_agnostic<shape, padding>();
        validate_shape_coverage<shape>();
        assert_dest_index_valid<sync>(output);
        assert_dest_index_valid<sync>(input);
        SAN_HOOK(unsupported());

        using vType = vector_type<format>;
        const auto value = scalar_value<mode, format>(scalar);
        const rounding_type<mode, format> round{};

        eltwise_unary<shape, padding>(
            output,
            input,
            [value, round](const DestRegister& out, const DestRegister& in) __attribute__((always_inline)) {
                const vType x = in.mode<layout(format)>();
                vType result;
                if constexpr (mode == BinopScalarMode::Add) {
                    result = x + value;
                } else if constexpr (mode == BinopScalarMode::Sub) {
                    result = x - value;
                } else if constexpr (mode == BinopScalarMode::Rsub) {
                    result = value - x;
                } else if constexpr (multiplies_integers<mode, format>) {
                    result = multiply(sfpi::as<sfpi::vUInt>(x), value);
                } else if constexpr (mode == BinopScalarMode::Mul || mode == BinopScalarMode::Div) {
                    // Div multiplies: the caller inverts the divisor.
                    result = x * value;
                } else {
                    static_assert(always_false<mode>, "BinopScalar: unhandled BinopScalarMode");
                }
                out.mode<layout(format)>() = round(result);
            });
    }

    /// @brief No-op: BinopScalar leaves nothing to restore.
    static void uninit() {}
};

}  // namespace llk::sfpu
