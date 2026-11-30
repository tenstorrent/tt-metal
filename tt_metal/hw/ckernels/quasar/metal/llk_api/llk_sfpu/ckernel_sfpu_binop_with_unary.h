// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <cstdint>

#include "ckernel.h"
#include "ckernel_defs.h"
#include "ckernel_sfpu_conversions.h"
#include "sfpi.h"
#include "ckernel_sfpu_operand.h"
#include "ckernel_sfpu_srcs.h"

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
 * @brief Float binop with a scalar math policy: binop(x, scalar), or scalar - x for RSUB; shared by Dest and SrcS.
 *
 * @tparam BINOP_MODE: ADD, SUB, MUL, DIV or RSUB; DIV expects the reciprocal of the scalar.
 * @tparam IS_FP32: 32-bit register; on a 16-bit one RSUB rounds its result to bf16 nearest-even, as on BH.
 */
template <int BINOP_MODE, bool IS_FP32>
struct BinopWithScalarMath {
    using value_type = sfpi::vFloat;

    // SFPSTORE truncates to bf16 and logit's log amplifies that, so RSUB rounds to nearest even as torch does.
    static constexpr bool round_to_bf16_rne = BINOP_MODE == RSUB && !IS_FP32;

    // The scalar and the RNE constants, kept in registers across the rows.
    struct Setup {
        sfpi::vFloat parameter;
        // Unassigned unless round_to_bf16_rne.
        sfpi::vUInt rne_bias;
        sfpi::vUInt rne_mask;
    };

    // param: the scalar as an fp32 bit pattern.
    sfpi_inline static Setup setup(const std::uint32_t param) {
        Setup values{__builtin_bit_cast(float, param), {}, {}};
        if constexpr (round_to_bf16_rne) {
            values.rne_bias = kBf16RneBias;
            values.rne_mask = kBf16RneMask;
        }
        return values;
    }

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
                result = float32_to_bf16_rne(result, setup.rne_bias, setup.rne_mask);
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
 * @tparam LAYOUT: SFPLOAD/SFPSTORE format; Default lets the HW derive it from the ALU config.
 * @param param: fp32 scalar encoded as uint32
 */
template <
    bool APPROXIMATION_MODE,
    int BINOP_MODE,
    int ITERATIONS,
    bool is_fp32_dest_acc_en,
    sfpi::DataLayout LAYOUT = sfpi::DataLayout::Default>
void calculate_binop_with_scalar(std::uint32_t param) {
    using Math = BinopWithScalarMath<BINOP_MODE, is_fp32_dest_acc_en>;
    using Operand = SfpuOperand<SfpuReg::Dest, SfpiFormat<LAYOUT, sfpi::vFloat>>;
    const auto setup = math_setup<Math>(param);
    for (int d = 0; d < ITERATIONS; d++) {
        calculate_unary_operands<Math, 1 /*ITERATIONS*/>(setup, Operand{}, Operand{});
        sfpi::dst_reg++;
    }
}

/** @brief SrcS float binop-with-scalar op type, run(num_tiles, param); Sfpi only. */
template <int BINOP_MODE, sfpi::DataLayout LAYOUT, SfpuImpl IMPL = SfpuImpl::Sfpi>
using BinopWithScalarSrcs = SrcsUnary<
    BinopWithScalarMath<BINOP_MODE, SrcsLayout<LAYOUT>::is_32bit>,
    LAYOUT,
    resolve_sfpu_impl<IMPL, false /*HAS_LOADMACRO*/>()>;

/**
 * @brief y = x * scalar on the Dest tile: @ref calculate_binop_with_scalar with MUL.
 *
 * @tparam LAYOUT: SFPLOAD/SFPSTORE format; Default lets the HW derive it from the ALU config.
 */
template <
    bool APPROXIMATION_MODE,
    int ITERATIONS,
    bool is_fp32_dest_acc_en,
    sfpi::DataLayout LAYOUT = sfpi::DataLayout::Default>
void calculate_mul(std::uint32_t param) {
    calculate_binop_with_scalar<APPROXIMATION_MODE, MUL, ITERATIONS, is_fp32_dest_acc_en, LAYOUT>(param);
}

/**
 * @brief Int32 add or subtract of a scalar math policy, in two's complement: x + scalar or x - scalar; shared by
 * Dest and SrcS.
 *
 * @tparam BINOP_MODE: ADD or SUB.
 * @tparam SIGN_MAGNITUDE_FORMAT: The operand and the result are sign-magnitude; cast to 2's complement around the
 *         add or subtract. The scalar stays 2's complement.
 */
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
    using Math = BinopWithScalarIntMath<ADD>;
    using Operand = SfpuOperand<SfpuReg::Dest, SfpiFormat<sfpi::DataLayout::I32, sfpi::vInt>>;
    const auto setup = math_setup<Math>(scalar);
#pragma GCC unroll 8
    for (int d = 0; d < ITERATIONS; d++) {
        calculate_unary_operands<Math, 1 /*ITERATIONS*/>(setup, Operand{}, Operand{});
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
    using Math = BinopWithScalarIntMath<SUB>;
    using Operand = SfpuOperand<SfpuReg::Dest, SfpiFormat<sfpi::DataLayout::I32, sfpi::vInt>>;
    const auto setup = math_setup<Math>(scalar);
#pragma GCC unroll 8
    for (int d = 0; d < ITERATIONS; d++) {
        calculate_unary_operands<Math, 1 /*ITERATIONS*/>(setup, Operand{}, Operand{});
        sfpi::dst_reg++;
    }
}

/**
 * @brief SrcS Int32 add / subtract of a scalar op type (BINOP_MODE: ADD or SUB), run(num_tiles, scalar) with a 2's
 *        complement scalar; SrcS holds sign-magnitude Int32. Sfpi only.
 */
template <int BINOP_MODE, sfpi::DataLayout LAYOUT, SfpuImpl IMPL = SfpuImpl::Sfpi>
using BinopWithScalarIntSrcs = SrcsUnary<
    BinopWithScalarIntMath<BINOP_MODE, true /*SIGN_MAGNITUDE_FORMAT*/>,
    LAYOUT,
    resolve_sfpu_impl<IMPL, false /*HAS_LOADMACRO*/>()>;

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

}  // namespace ckernel::sfpu
