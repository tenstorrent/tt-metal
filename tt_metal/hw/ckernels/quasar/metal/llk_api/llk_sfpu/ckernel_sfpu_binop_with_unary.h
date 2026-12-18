// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <cstdint>
#include <type_traits>

#include "ckernel.h"
#include "ckernel_defs.h"
#include "ckernel_sfpu_conversions.h"
#include "sfpi.h"
#include "ckernel_sfpu_dest.h"
#include "ckernel_sfpu_operand.h"
#include "ckernel_sfpu_ops.h"

namespace ckernel::sfpu {

/** @brief Float binop with a scalar math policy: binop(x, scalar), or scalar - x for RSUB; shared by Dest and SrcS. */
template <int BINOP_MODE, bool IS_FP32>
struct BinopWithScalarMath {
    static_assert(
        BINOP_MODE == ADD || BINOP_MODE == SUB || BINOP_MODE == MUL || BINOP_MODE == DIV || BINOP_MODE == RSUB,
        "BinopWithScalarMath supports ADD, SUB, MUL, DIV and RSUB");
    using value_type = sfpi::vFloat;

    // SFPSTORE truncates to bf16 and logit's log amplifies that, so RSUB rounds to nearest even as torch does.
    static constexpr bool round_to_bf16_rne = BINOP_MODE == RSUB && !IS_FP32;

    // The scalar, kept in a register across the rows.
    struct Setup {
        sfpi::vFloat parameter;
    };

    // param: the scalar as an fp32 bit pattern.
    sfpi_inline static Setup setup(const std::uint32_t param) { return {__builtin_bit_cast(float, param)}; }

    sfpi_inline static sfpi::vFloat apply(const Setup& setup, sfpi::vFloat val) {
        sfpi::vFloat result;

        if constexpr (BINOP_MODE == ADD) {
            result = val + setup.parameter;
        } else if constexpr (BINOP_MODE == SUB) {
            result = val - setup.parameter;
        } else if constexpr (BINOP_MODE == MUL || BINOP_MODE == DIV) {
            result = val * setup.parameter;
        } else if constexpr (BINOP_MODE == RSUB) {
            result = setup.parameter - val;
            if constexpr (round_to_bf16_rne) {
                result = sfpi::convert<sfpi::vFloat16b>(result, sfpi::RoundMode::Nearest);
            }
        }

        return result;
    }
};

/**
 * @brief Elementwise float binop with a scalar on the Dest tile: y = binop(x, scalar), or scalar - x for RSUB.
 *
 * @tparam APPROXIMATION_MODE: unused, preserved to match the BH metal signature
 * @tparam BINOP_MODE: ADD, SUB, MUL, DIV or RSUB; DIV expects the host to pass the reciprocal of the scalar
 * @tparam ITERATIONS: number of sfpi rows to process (one call per face)
 * @tparam is_fp32_dest_acc_en: with a 16-bit Dest, RSUB rounds its result to bf16 nearest-even, as on BH
 * @param param: fp32 scalar encoded as uint32
 */
template <bool APPROXIMATION_MODE, int BINOP_MODE, int ITERATIONS, bool is_fp32_dest_acc_en>
void calculate_binop_with_scalar(std::uint32_t param) {
    const sfpi::vFloat parameter = __builtin_bit_cast(float, param);
    // SFPSTORE truncates to bf16 and logit's log amplifies that, so RSUB rounds to nearest even as torch does.
    constexpr bool round_to_bf16_rne = BINOP_MODE == RSUB && !is_fp32_dest_acc_en;
    for (int d = 0; d < ITERATIONS; d++) {
        sfpi::vFloat val = sfpi::dst_reg[0];
        sfpi::vFloat result;

        if constexpr (BINOP_MODE == ADD) {
            result = val + parameter;
        } else if constexpr (BINOP_MODE == SUB) {
            result = val - parameter;
        } else if constexpr (BINOP_MODE == MUL || BINOP_MODE == DIV) {
            result = val * parameter;
        } else if constexpr (BINOP_MODE == RSUB) {
            result = parameter - val;
            if constexpr (round_to_bf16_rne) {
                result = sfpi::convert<sfpi::vFloat16b>(result, sfpi::RoundMode::Nearest);
            }
        }

        sfpi::dst_reg[0] = result;
        sfpi::dst_reg++;
    }
}

template <bool APPROXIMATION_MODE, int ITERATIONS, bool is_fp32_dest_acc_en>
void calculate_mul(std::uint32_t param) {
    calculate_binop_with_scalar<APPROXIMATION_MODE, MUL, ITERATIONS, is_fp32_dest_acc_en>(param);
}

/** @brief Int32 x + scalar or x - scalar math policy; a sign-magnitude operand is cast around it, the scalar never. */
template <int BINOP_MODE, bool SIGN_MAGNITUDE_FORMAT = false>
struct BinopWithScalarIntMath {
    static_assert(BINOP_MODE == ADD || BINOP_MODE == SUB, "BinopWithScalarIntMath supports ADD and SUB");
    using value_type = sfpi::vInt;

    // The scalar, kept in a register across the rows.
    struct Setup {
        sfpi::vInt s;
    };

    // scalar: int32 scalar encoded as uint32.
    sfpi_inline static Setup setup(const std::uint32_t scalar) { return {static_cast<int>(scalar)}; }

    sfpi_inline static sfpi::vInt apply(const Setup& setup, sfpi::vInt a) {
        if constexpr (SIGN_MAGNITUDE_FORMAT) {
            a = sfpi::convert<sfpi::vInt>(sfpi::as<sfpi::vSMag>(a));
        }
        sfpi::vInt result;
        if constexpr (BINOP_MODE == ADD) {
            result = a + setup.s;
        } else {
            result = a - setup.s;
        }
        if constexpr (SIGN_MAGNITUDE_FORMAT) {
            result = sfpi::as<sfpi::vInt>(sfpi::convert<sfpi::vSMag>(result));
        }
        return result;
    }
};

// Math of op::BinopWithScalar: float layouts (RSUB rounds to bf16 on a 16-bit one), and ADD / SUB on I32 and SM32.
template <int BINOP_MODE, sfpi::DataLayout LAYOUT>
struct math_for<op::BinopWithScalar<BINOP_MODE>, LAYOUT> {
    using type = std::conditional_t<
        LAYOUT == sfpi::DataLayout::I32 || LAYOUT == sfpi::DataLayout::SM32,
        std::conditional_t<
            BINOP_MODE == ADD || BINOP_MODE == SUB,
            BinopWithScalarIntMath<BINOP_MODE, LAYOUT == sfpi::DataLayout::SM32>,
            NoMath>,
        BinopWithScalarMath<BINOP_MODE, LAYOUT == sfpi::DataLayout::F32>>;
};

/**
 * @brief Int32 add with a scalar on the Dest tile, in two's complement: y = x + scalar.
 *
 * @tparam APPROXIMATION_MODE: unused, preserved to match the BH metal signature
 * @tparam ITERATIONS: number of sfpi rows to process (one call per face)
 * @param scalar: int32 scalar encoded as uint32
 */
template <bool APPROXIMATION_MODE, int ITERATIONS>
void calculate_add_int32(std::uint32_t scalar) {
    // The scalar is materialised into a vInt once; `a + s` lowers to a single SFPIADD per row.
    const sfpi::vInt s = static_cast<int>(scalar);
#pragma GCC unroll 8
    for (int d = 0; d < ITERATIONS; d++) {
        sfpi::vInt a = sfpi::dst_reg[0].mode<sfpi::DataLayout::I32>();
        sfpi::dst_reg[0].mode<sfpi::DataLayout::I32>() = a + s;
        sfpi::dst_reg++;
    }
}

/**
 * @brief Int32 subtract of a scalar on the Dest tile, in two's complement: y = x - scalar.
 *
 * @tparam APPROXIMATION_MODE: unused, preserved to match the BH metal signature
 * @tparam ITERATIONS: number of sfpi rows to process (one call per face)
 * @param scalar: int32 scalar encoded as uint32
 */
template <bool APPROXIMATION_MODE, int ITERATIONS>
void calculate_sub_int32(std::uint32_t scalar) {
    // Scalar hoisted once, as in calculate_add_int32; `a - s` lowers to a single SFPIADD per row.
    const sfpi::vInt s = static_cast<int>(scalar);
#pragma GCC unroll 8
    for (int d = 0; d < ITERATIONS; d++) {
        sfpi::vInt a = sfpi::dst_reg[0].mode<sfpi::DataLayout::I32>();
        sfpi::dst_reg[0].mode<sfpi::DataLayout::I32>() = a - s;
        sfpi::dst_reg++;
    }
}

}  // namespace ckernel::sfpu
