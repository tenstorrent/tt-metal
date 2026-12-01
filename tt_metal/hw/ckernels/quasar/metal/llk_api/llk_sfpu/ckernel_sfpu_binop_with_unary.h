// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <cstdint>

#include "ckernel.h"
#include "ckernel_defs.h"
#include "ckernel_sfpu_conversions.h"
#include "sfpi.h"

namespace ckernel::sfpu {

// BINOP_MODE values, as on Blackhole. The Compute API passes its ADD_UNARY .. RSUB_UNARY, which have the same values.
enum {
    ADD = 0,
    SUB = 1,
    MUL = 2,
    DIV = 3,  // the host passes 1 / scalar, so DIV multiplies
    RSUB = 4,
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
    // The RNE constants are bound once, not per row. Unassigned unless the rounding below uses them.
    sfpi::vUInt rne_bias;
    sfpi::vUInt rne_mask;
    if constexpr (round_to_bf16_rne) {
        rne_bias = kBf16RneBias;
        rne_mask = kBf16RneMask;
    }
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
                result = float32_to_bf16_rne(result, rne_bias, rne_mask);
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

// Quasar has no UInt32 data format. The Compute API keeps add_unary_tile_uint32 / sub_unary_tile_uint32 on every
// arch so binop_with_scalar.h stays includable; a kernel that calls one fails to build.
[[gnu::error("add_unary_tile_uint32 / sub_unary_tile_uint32 are not supported on Quasar")]] void
unary_uint32_binop_with_scalar_is_not_supported_on_quasar();

template <bool APPROXIMATION_MODE, int ITERATIONS>
inline void calculate_add_uint32([[maybe_unused]] std::uint32_t scalar) {
    unary_uint32_binop_with_scalar_is_not_supported_on_quasar();
}

template <bool APPROXIMATION_MODE, int ITERATIONS>
inline void calculate_sub_uint32([[maybe_unused]] std::uint32_t scalar) {
    unary_uint32_binop_with_scalar_is_not_supported_on_quasar();
}

// Integer multiply by a scalar is not implemented on Quasar. As above, the Compute API keeps mul_unary_tile_int32 /
// mul_unary_tile_uint32 on every arch; a kernel that calls one fails to build.
[[gnu::error("mul_unary_tile_int32 / mul_unary_tile_uint32 are not supported on Quasar")]] void
unary_int_mul_with_scalar_is_not_supported_on_quasar();

template <bool APPROXIMATION_MODE>
inline void mul_int32_unary_init() {}

template <bool APPROXIMATION_MODE, int ITERATIONS>
inline void calculate_mul_int32([[maybe_unused]] std::uint32_t scalar) {
    unary_int_mul_with_scalar_is_not_supported_on_quasar();
}

template <bool APPROXIMATION_MODE, int ITERATIONS>
inline void calculate_mul_uint32([[maybe_unused]] std::uint32_t scalar) {
    unary_int_mul_with_scalar_is_not_supported_on_quasar();
}

}  // namespace ckernel::sfpu
