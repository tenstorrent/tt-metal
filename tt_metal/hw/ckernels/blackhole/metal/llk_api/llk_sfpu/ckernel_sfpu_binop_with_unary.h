// SPDX-FileCopyrightText: © 2023 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <limits>
#include <cstdint>

#include "ckernel.h"
#include "ckernel_defs.h"
#include "sfpi.h"
#include "ckernel_sfpu_conversions.h"
#include "sfpu/ckernel_sfpu_converter.h"
#include "sfpu/ckernel_sfpu_load_config.h"

namespace ckernel::sfpu {

enum {
    ADD = 0,
    SUB = 1,
    MUL = 2,
    DIV = 3,
    RSUB = 4,
};  // BINOP_MODE

template <bool APPROXIMATION_MODE, int BINOP_MODE, int ITERATIONS, bool is_fp32_dest_acc_en>
void calculate_binop_with_scalar(std::uint32_t param) {
    const sfpi::vFloat parameter = Converter::as_float(param);
    // RSUB's RNE constants bound once per face, not re-materialised on every row.
    // Unassigned unless round_to_bf16_rne, which also gates their use.
    constexpr bool round_to_bf16_rne = BINOP_MODE == RSUB && !is_fp32_dest_acc_en;
    sfpi::vUInt rne_bias;
    sfpi::vUInt rne_mask;
    if constexpr (round_to_bf16_rne) {
        rne_bias = kBf16RneBias;
        rne_mask = kBf16RneMask;
    }

    for (int d = 0; d < ITERATIONS; d++) {
        sfpi::vFloat val = sfpi::dst_reg[0];
        sfpi::vFloat result = 0.0f;

        if constexpr (BINOP_MODE == ADD) {
            result = val + parameter;
        } else if constexpr (BINOP_MODE == SUB) {
            result = val - parameter;
        } else if constexpr (BINOP_MODE == MUL) {
            result = val * parameter;
        } else if constexpr (BINOP_MODE == DIV) {
            // inversion is carried out on host side and passed down
            result = val * parameter;
        } else if constexpr (BINOP_MODE == RSUB) {
            result = parameter - val;

            // This correction is added for logit(x) = log(x/(1-x)) since bf16 dest stores
            // truncate fp32->bf16 by default, but torch computes rsub result in bf16 with IEEE
            // round-to-nearest-even. The resulting small error is amplified by the log operation.
            if constexpr (round_to_bf16_rne) {
                result = float32_to_bf16_rne(result, rne_bias, rne_mask);
            }
        }

        sfpi::dst_reg[0] = result;
        sfpi::dst_reg++;
    }
}

template <bool APPROXIMATION_MODE, int ITERATIONS, bool is_fp32_dest_acc_en>
void calculate_add(std::uint32_t param) {
    calculate_binop_with_scalar<APPROXIMATION_MODE, ADD, ITERATIONS, is_fp32_dest_acc_en>(param);
    return;
}
template <bool APPROXIMATION_MODE, int ITERATIONS, bool is_fp32_dest_acc_en>
void calculate_sub(std::uint32_t param) {
    calculate_binop_with_scalar<APPROXIMATION_MODE, SUB, ITERATIONS, is_fp32_dest_acc_en>(param);
    return;
}
template <bool APPROXIMATION_MODE, int ITERATIONS, bool is_fp32_dest_acc_en>
void calculate_mul(std::uint32_t param) {
    calculate_binop_with_scalar<APPROXIMATION_MODE, MUL, ITERATIONS, is_fp32_dest_acc_en>(param);
    return;
}
template <bool APPROXIMATION_MODE, int ITERATIONS, bool is_fp32_dest_acc_en>
void calculate_div(std::uint32_t param) {
    calculate_binop_with_scalar<APPROXIMATION_MODE, DIV, ITERATIONS, is_fp32_dest_acc_en>(param);
    return;
}
template <bool APPROXIMATION_MODE, int ITERATIONS, bool is_fp32_dest_acc_en>
void calculate_rsub(std::uint32_t param) {
    calculate_binop_with_scalar<APPROXIMATION_MODE, RSUB, ITERATIONS, is_fp32_dest_acc_en>(param);
    return;
}

template <bool APPROXIMATION_MODE, int ITERATIONS>
void calculate_add_int32(std::uint32_t scalar) {
    // out = dst + scalar. The scalar is hoisted into a vInt once; the compiler keeps it live across
    // the (unrolled) loop, so there is no per-iteration SFPMOV to re-preserve it as in the raw
    // _sfpu_load_imm32_ + TTI_SFPMOV path. `a + s` lowers to the same single SFPIADD.
    const sfpi::vInt s = static_cast<int>(scalar);
#pragma GCC unroll 8
    for (int d = 0; d < ITERATIONS; d++) {
        sfpi::vInt a = sfpi::dst_reg[0].mode<sfpi::DataLayout::I32>();
        sfpi::dst_reg[0].mode<sfpi::DataLayout::I32>() = a + s;
        sfpi::dst_reg++;
    }
}

template <bool APPROXIMATION_MODE, int ITERATIONS>
void calculate_sub_int32(std::uint32_t scalar) {
    // out = dst - scalar. Scalar hoisted once (see calculate_add_int32); `a - s` lowers to the same
    // single SFPIADD (2's-complement of the scalar operand) the raw path emitted with imod 6.
    const sfpi::vInt s = static_cast<int>(scalar);
#pragma GCC unroll 8
    for (int d = 0; d < ITERATIONS; d++) {
        sfpi::vInt a = sfpi::dst_reg[0].mode<sfpi::DataLayout::I32>();
        sfpi::dst_reg[0].mode<sfpi::DataLayout::I32>() = a - s;
        sfpi::dst_reg++;
    }
}

// Two's-complement add/sub produces the same 32-bit result for signed and unsigned operands, so the uint32
// variants share the int32 kernels.
template <bool APPROXIMATION_MODE, int ITERATIONS>
void calculate_add_uint32(std::uint32_t scalar) {
    calculate_add_int32<APPROXIMATION_MODE, ITERATIONS>(scalar);
}

template <bool APPROXIMATION_MODE, int ITERATIONS>
void calculate_sub_uint32(std::uint32_t scalar) {
    calculate_sub_int32<APPROXIMATION_MODE, ITERATIONS>(scalar);
}

template <bool APPROXIMATION_MODE>
inline void mul_int32_unary_init() {}

// SFPMUL24 reads the low MUL24_OPERAND_BITS bits of each operand.
constexpr std::uint32_t MUL24_OPERAND_BITS = 23;

// dst * scalar modulo 2^32. The low 32 bits of a product are the same for signed and unsigned operands, so this
// serves both int32 and uint32.
//
// With x = (xh << 23) + xl and s = (sh << 23) + sl, the xh*sh term is a multiple of 2^46 and drops out:
//   x * s = xl*sl + ((xh*sl + xl*sh) << 23)  (mod 2^32)
template <bool APPROXIMATION_MODE, int ITERATIONS>
void calculate_mul_int32(std::uint32_t scalar) {
    const sfpi::vUInt s = scalar;
    const sfpi::vUInt s_high = scalar >> MUL24_OPERAND_BITS;
#pragma GCC unroll 8
    for (int d = 0; d < ITERATIONS; d++) {
        sfpi::vUInt x = sfpi::dst_reg[0].mode<sfpi::DataLayout::U32>();
        sfpi::vUInt x_high = x >> MUL24_OPERAND_BITS;
        sfpi::vInt cross = sfpi::fractional_mul(x, s_high);
        sfpi::vInt hi = sfpi::fractional_mul(x, s, sfpi::FractionalHalf::High);
        cross += sfpi::fractional_mul(x_high, s);
        sfpi::vInt lo = sfpi::fractional_mul(x, s);
        sfpi::dst_reg[0].mode<sfpi::DataLayout::I32>() = lo + ((hi + cross) << MUL24_OPERAND_BITS);
        sfpi::dst_reg++;
    }
}

template <bool APPROXIMATION_MODE, int ITERATIONS>
void calculate_mul_uint32(std::uint32_t scalar) {
    calculate_mul_int32<APPROXIMATION_MODE, ITERATIONS>(scalar);
}

}  // namespace ckernel::sfpu
