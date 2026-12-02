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
#include "ckernel_sfpu_srcs.h"

namespace ckernel::sfpu {

// The BINOP_MODE values (ADD, SUB, MUL, DIV, RSUB) are in ckernel_sfpu_ops.h, with the op tag that takes them.

/** @brief Float binop with a scalar math policy: binop(x, scalar), or scalar - x for RSUB; shared by Dest and SrcS. */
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

// Float binop with a scalar on a Dest span in place; param: the scalar as an fp32 bit pattern (its reciprocal for DIV).
template <
    bool APPROXIMATION_MODE,
    int BINOP_MODE,
    int ITERATIONS,
    bool is_fp32_dest_acc_en,
    sfpi::DataLayout LAYOUT = sfpi::DataLayout::Default>
void calculate_binop_with_scalar(std::uint32_t param) {
    SfpuDestOp<BinopWithScalarMath<BINOP_MODE, is_fp32_dest_acc_en>, LAYOUT, ITERATIONS>::calculate(param);
}

// y = x * scalar on a Dest span in place: calculate_binop_with_scalar with MUL.
template <
    bool APPROXIMATION_MODE,
    int ITERATIONS,
    bool is_fp32_dest_acc_en,
    sfpi::DataLayout LAYOUT = sfpi::DataLayout::Default>
void calculate_mul(std::uint32_t param) {
    calculate_binop_with_scalar<APPROXIMATION_MODE, MUL, ITERATIONS, is_fp32_dest_acc_en, LAYOUT>(param);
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

// Math of op::BinopWithScalar on Dest and SrcS: float layouts (RSUB rounds to bf16 on a 16-bit one), and ADD / SUB on
// I32 (two's complement) and SM32 (sign-magnitude). Values: the scalar's bits.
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

// y = x + scalar on a Dest span in place, two's-complement Int32; scalar: int32 encoded as uint32.
template <bool APPROXIMATION_MODE, int ITERATIONS>
void calculate_add_int32(std::uint32_t scalar) {
    SfpuDestOp<BinopWithScalarIntMath<ADD>, sfpi::DataLayout::I32, ITERATIONS>::calculate(scalar);
}

// y = x - scalar on a Dest span in place, two's-complement Int32; scalar: int32 encoded as uint32.
template <bool APPROXIMATION_MODE, int ITERATIONS>
void calculate_sub_int32(std::uint32_t scalar) {
    SfpuDestOp<BinopWithScalarIntMath<SUB>, sfpi::DataLayout::I32, ITERATIONS>::calculate(scalar);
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

}  // namespace ckernel::sfpu
