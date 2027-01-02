// SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
//
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <cstddef>
#include <cstdint>
#include <limits>
#include <type_traits>

#include "ckernel.h"
#include "ckernel_defs.h"
#include "cmath_common.h"
#include "sanitizer/api.h"
#include "sfpi.h"
#include "sfpu/eltwise.h"
#include "sfpu/operation.h"
#include "sfpu/traverse.h"
#include "tensor_shape.h"
#include "tensor_shape_coverage_math.h"

namespace llk::sfpu {

/// The comparison of each element x against zero that @ref CompareZero makes: 1 where it holds, 0 elsewhere.
enum class CompareZeroMode {
    Eq,  ///< x == 0
    Ne,  ///< x != 0
    Lt,  ///< x < 0
    Gt,  ///< x > 0
    Le,  ///< x <= 0
    Ge,  ///< x >= 0
};

class CompareZero : public Operation {
private:
    static constexpr bool is_floating(::DataFormat format) {
        return format == ::DataFormat::Float32 || format == ::DataFormat::Float16_b || format == ::DataFormat::Bfp8_b ||
               format == ::DataFormat::Bfp4_b;
    }

    static constexpr bool is_unsigned(::DataFormat format) {
        return format == ::DataFormat::UInt32 || format == ::DataFormat::UInt16;
    }

    static constexpr bool is_integral(::DataFormat format) {
        return format == ::DataFormat::Int32 || is_unsigned(format);
    }

    /// False for every @p mode, so a static_assert on it fires only in the branch that is instantiated.
    template <CompareZeroMode>
    static constexpr bool always_false = false;

    template <::DataFormat format>
    using vector_type = std::conditional_t<
        is_unsigned(format),
        sfpi::vUInt,
        std::conditional_t<is_integral(format), sfpi::vInt, sfpi::vFloat>>;

    // Int32 stays in the architecture's default integer layout: sign-magnitude on Wormhole, where INT32_MIN reads
    // as 0 (tt-metal #60989), two's complement on Blackhole.
    static constexpr sfpi::DataLayout layout(::DataFormat format) {
        return format == ::DataFormat::UInt16   ? sfpi::DataLayout::U16
               : format == ::DataFormat::UInt32 ? sfpi::DataLayout::U32
                                                : sfpi::DataLayout::Default;
    }

    // A lane mask ANDed with the bits of 1.0 gives one store per row, with no default store or SFPENCC. SFPGT / SFPLE
    // order sign-magnitude words, a NaN beyond the infinity of its sign: Gt / Lt compare 0 - v against a bound and
    // Ge / Le add a compare against +inf, to keep NaN out.
    template <CompareZeroMode mode, ckernel::TensorShape shape, PaddingAgnostic padding>
    [[gnu::always_inline]] static void compare_float(const std::uint32_t output, const std::uint32_t input) {
        constexpr float NEG_FLT_MIN = -std::numeric_limits<float>::min();  // 0x80800000, the largest negative normal
        constexpr float INF = std::numeric_limits<float>::infinity();
        constexpr int MAX_DENORM_BITS = 0x007FFFFF;  // the largest positive denormal

        const sfpi::vUInt one_bits = sfpi::as<sfpi::vUInt>(sfpi::vFloat(1.0f));
        sfpi::vFloat bound = 0.0f;
        if constexpr (mode == CompareZeroMode::Gt) {
            bound = NEG_FLT_MIN;
        } else if constexpr (mode == CompareZeroMode::Lt) {
            bound = sfpi::as<sfpi::vFloat>(sfpi::vInt(MAX_DENORM_BITS));
        } else if constexpr (mode == CompareZeroMode::Le || mode == CompareZeroMode::Ge) {
            bound = INF;
        }

        eltwise_unary<shape, padding>(
            output,
            input,
            [one_bits, bound](const DestRegister& out, const DestRegister& in) __attribute__((always_inline)) {
                const sfpi::vFloat x = in;
                const sfpi::vFloat zero = 0.0f;
                sfpi::vUInt m;
                if constexpr (mode == CompareZeroMode::Eq) {
                    m = sfpi::mask(sfpi::setsgn(x, 0) <= zero);
                } else if constexpr (mode == CompareZeroMode::Ne) {
                    m = sfpi::mask(sfpi::setsgn(x, 0) > zero);
                } else if constexpr (mode == CompareZeroMode::Gt) {
                    m = sfpi::mask(sfpi::as<sfpi::vFloat>(sfpi::vInt(0) - sfpi::as<sfpi::vInt>(x)) <= bound);
                } else if constexpr (mode == CompareZeroMode::Lt) {
                    m = sfpi::mask(sfpi::as<sfpi::vFloat>(sfpi::vInt(0) - sfpi::as<sfpi::vInt>(x)) > bound);
                } else if constexpr (mode == CompareZeroMode::Ge) {
                    const sfpi::vFloat neg_x = -x;
                    m = sfpi::mask(neg_x <= zero) & sfpi::mask(x <= bound);
                } else if constexpr (mode == CompareZeroMode::Le) {
                    const sfpi::vFloat neg_x = -x;
                    m = sfpi::mask(x <= zero) & sfpi::mask(neg_x <= bound);
                } else {
                    static_assert(always_false<mode>, "CompareZero: unhandled CompareZeroMode");
                }
                // All ones or all zeros -> the bits of 1.0 or 0.0.
                out = sfpi::as<sfpi::vFloat>(m & one_bits);
            });
    }

    // Shifts of a lane mask, the sign bit or the leading-zero count, so no mode needs a predicated select. The
    // sign-magnitude compare in Gt / Le agrees with two's complement on the side of zero, INT32_MIN included.
    template <CompareZeroMode mode, ckernel::TensorShape shape, PaddingAgnostic padding>
    [[gnu::always_inline]] static void compare_int32(const std::uint32_t output, const std::uint32_t input) {
        constexpr unsigned SIGN_BIT_SHIFT = 31;  // moves bit 31 to bit 0
        constexpr int LZ_OF_ZERO = 32;           // sfpi::lz of the all-zero word
        constexpr unsigned LOG2_LZ_OF_ZERO = 5;  // moves bit 5 of the count, set only for 32, to bit 0

        eltwise_unary<shape, padding>(
            output, input, [](const DestRegister& out, const DestRegister& in) __attribute__((always_inline)) {
                const sfpi::vInt x = in.mode<layout(::DataFormat::Int32)>();
                const sfpi::vSMag zero = 0;
                sfpi::vUInt r;
                if constexpr (mode == CompareZeroMode::Gt) {
                    r = sfpi::as<sfpi::vUInt>(sfpi::mask(sfpi::as<sfpi::vSMag>(x) > zero)) >> SIGN_BIT_SHIFT;
                } else if constexpr (mode == CompareZeroMode::Le) {
                    r = sfpi::as<sfpi::vUInt>(sfpi::mask(sfpi::as<sfpi::vSMag>(x) <= zero)) >> SIGN_BIT_SHIFT;
                } else if constexpr (mode == CompareZeroMode::Lt) {
                    r = sfpi::as<sfpi::vUInt>(x) >> SIGN_BIT_SHIFT;
                } else if constexpr (mode == CompareZeroMode::Ge) {
                    r = ~sfpi::as<sfpi::vUInt>(x) >> SIGN_BIT_SHIFT;
                } else if constexpr (mode == CompareZeroMode::Eq) {
                    r = sfpi::as<sfpi::vUInt>(sfpi::lz(x)) >> LOG2_LZ_OF_ZERO;
                } else if constexpr (mode == CompareZeroMode::Ne) {
                    r = sfpi::as<sfpi::vUInt>(sfpi::as<sfpi::vInt>(sfpi::lz(x)) - LZ_OF_ZERO) >> SIGN_BIT_SHIFT;
                } else {
                    static_assert(always_false<mode>, "CompareZero: unhandled CompareZeroMode");
                }
                out.mode<layout(::DataFormat::Int32)>() = sfpi::as<sfpi::vInt>(r);
            });
    }

    /// UInt32 and UInt16: a predicated write of 1 or 0.
    template <CompareZeroMode mode, ::DataFormat format, ckernel::TensorShape shape, PaddingAgnostic padding>
    [[gnu::always_inline]] static void compare_predicated(const std::uint32_t output, const std::uint32_t input) {
        using vType = vector_type<format>;

        eltwise_unary<shape, padding>(
            output, input, [](const DestRegister& out, const DestRegister& in) __attribute__((always_inline)) {
                const vType x = in.mode<layout(format)>();
                // The default is what the untaken side writes, so only the taken one needs the predicate.
                vType result = mode == CompareZeroMode::Ne ? 1 : 0;
                if constexpr (mode == CompareZeroMode::Eq) {
                    v_if(x == 0) { result = 1; }
                    v_endif;
                } else if constexpr (mode == CompareZeroMode::Ne) {
                    v_if(x == 0) { result = 0; }
                    v_endif;
                } else {
                    static_assert(always_false<mode>, "CompareZero: unhandled CompareZeroMode");
                }
                // Outside the v_if: every lane must be written, and the store is what advances Dest.
                out.mode<layout(format)>() = result;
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
     * @brief output = (input <mode> 0) ? 1 : 0, over shape. Out of place; pass output == input to operate in place.
     *
     * @tparam mode: Comparison against zero
     * @tparam format: Data format of the tiles: Float32, Float16_b, Bfp8_b or Bfp4_b (read from Dest as floats),
     *         Int32, or UInt32 and UInt16 (Eq and Ne only)
     * @tparam sync: Dest sync mode, values = <SyncHalf/SyncFull>
     * @tparam shape: Region of the output and input tiles to process
     * @tparam padding: Whether the call may compute on lanes outside shape. See @ref PaddingAgnostic.
     * @param output: Dest tile the result is written to
     * @param input: Dest tile read
     * @note Call @ref init before this function.
     */
    template <
        CompareZeroMode mode,
        ::DataFormat format,
        ckernel::DstSync sync,
        ckernel::TensorShape shape,
        PaddingAgnostic padding = PaddingAgnostic::Yes>
    [[gnu::always_inline]] static void execute(const std::uint32_t output, const std::uint32_t input) {
        static_assert(
            is_floating(format) || is_integral(format),
            "CompareZero: Dest format must be Float32, Float16_b, Bfp8_b, Bfp4_b, Int32, UInt32 or UInt16");
        static_assert(
            !is_unsigned(format) || (mode != CompareZeroMode::Lt && mode != CompareZeroMode::Gt &&
                                     mode != CompareZeroMode::Le && mode != CompareZeroMode::Ge),
            "CompareZero: UInt32 and UInt16 support Eq and Ne only");
        assert_shape_walkable<shape>();
        assert_walk_agnostic<shape, padding>();
        LLK_VALIDATE_TENSOR_SHAPE_MATH("llk::sfpu::CompareZero::execute", shape);
        assert_dest_index_valid<sync>(output);
        assert_dest_index_valid<sync>(input);
        SAN_HOOK(unsupported());

        if constexpr (is_floating(format)) {
            compare_float<mode, shape, padding>(output, input);
        } else if constexpr (format == ::DataFormat::Int32) {
            compare_int32<mode, shape, padding>(output, input);
        } else {
            compare_predicated<mode, format, shape, padding>(output, input);
        }
    }

    /// @brief No-op: CompareZero leaves nothing to restore.
    static void uninit() {}
};

}  // namespace llk::sfpu
