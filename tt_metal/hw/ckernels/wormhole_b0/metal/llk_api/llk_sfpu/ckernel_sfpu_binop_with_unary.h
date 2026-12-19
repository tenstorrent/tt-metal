
// SPDX-FileCopyrightText: © 2023 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <cstdint>

#include "ckernel.h"
#include "ckernel_defs.h"
#include "sfpi.h"
#include "ckernel_sfpu_conversions.h"
#include "sfpu/ckernel_sfpu_converter.h"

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

#pragma GCC unroll 8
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
}
template <bool APPROXIMATION_MODE, int ITERATIONS, bool is_fp32_dest_acc_en>
void calculate_sub(std::uint32_t param) {
    calculate_binop_with_scalar<APPROXIMATION_MODE, SUB, ITERATIONS, is_fp32_dest_acc_en>(param);
}
template <bool APPROXIMATION_MODE, int ITERATIONS, bool is_fp32_dest_acc_en>
void calculate_mul(std::uint32_t param) {
    calculate_binop_with_scalar<APPROXIMATION_MODE, MUL, ITERATIONS, is_fp32_dest_acc_en>(param);
}
template <bool APPROXIMATION_MODE, int ITERATIONS, bool is_fp32_dest_acc_en>
void calculate_div(std::uint32_t param) {
    calculate_binop_with_scalar<APPROXIMATION_MODE, DIV, ITERATIONS, is_fp32_dest_acc_en>(param);
}
template <bool APPROXIMATION_MODE, int ITERATIONS, bool is_fp32_dest_acc_en>
void calculate_rsub(std::uint32_t param) {
    calculate_binop_with_scalar<APPROXIMATION_MODE, RSUB, ITERATIONS, is_fp32_dest_acc_en>(param);
}

template <bool APPROXIMATION_MODE, int ITERATIONS>
void calculate_add_int32(std::uint32_t scalar) {
    // dst (int32, 2's complement) + scalar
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
    // dst (int32, 2's complement) - scalar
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

sfpi_inline sfpi::vFloat u23_to_fp32(sfpi::vUInt x) {
    return sfpi::convert<sfpi::vFloat>(sfpi::as<sfpi::vMag>(x), sfpi::RoundMode::Nearest);
}

constexpr std::uint32_t MUL_INT32_CHUNK_BITS = 11;
constexpr std::uint32_t MUL_INT32_CHUNK_MASK = (1u << MUL_INT32_CHUNK_BITS) - 1;

template <bool APPROXIMATION_MODE>
inline void mul_int32_unary_init() {
    sfpi::vConstIntPrgm0 = MUL_INT32_CHUNK_MASK;
    sfpi::vConstFloatPrgm2 = 8388608.0f;  // 2**23
}

// dst * scalar modulo 2^32. The low 32 bits of a product are the same for signed and unsigned operands, so this
// serves both int32 and uint32. Requires mul_int32_unary_init.
//
// As in mul_int32, both operands are split into 11-bit chunks, x = (x2 << 22) | (x1 << 11) | x0, which fp32 holds
// exactly, and
//   x * s = (top << 22) + (mid << 11) + low  (mod 2^32)
//   top = x0*s2 + x1*s1 + x2*s0,  mid = x0*s1 + x1*s0,  low = x0*s0
// Each partial sum is below 2^23, so adding 2^23 and taking the mantissa recovers it exactly.
template <bool APPROXIMATION_MODE, int ITERATIONS>
void calculate_mul_int32(std::uint32_t scalar) {
    const sfpi::vFloat s0 = u23_to_fp32(scalar & MUL_INT32_CHUNK_MASK);
    const sfpi::vFloat s1 = u23_to_fp32((scalar >> MUL_INT32_CHUNK_BITS) & MUL_INT32_CHUNK_MASK);
    const sfpi::vFloat s2 = u23_to_fp32(scalar >> (2 * MUL_INT32_CHUNK_BITS));
#pragma GCC unroll 8
    for (int d = 0; d < ITERATIONS; d++) {
        sfpi::vUInt x = sfpi::dst_reg[0].mode<sfpi::DataLayout::U32>();
        sfpi::vFloat x2 = u23_to_fp32(x >> (2 * MUL_INT32_CHUNK_BITS));
        sfpi::vFloat x1 = u23_to_fp32((x >> MUL_INT32_CHUNK_BITS) & sfpi::vConstIntPrgm0);
        sfpi::vFloat x0 = u23_to_fp32(x & sfpi::vConstIntPrgm0);

        sfpi::vFloat top = x0 * s2 + sfpi::vConstFloatPrgm2;
        top = x1 * s1 + top;
        top = x2 * s0 + top;
        sfpi::vFloat mid = x0 * s1 + sfpi::vConstFloatPrgm2;
        mid = x1 * s0 + mid;
        sfpi::vFloat low = x0 * s0 + sfpi::vConstFloatPrgm2;

        // The shifts push the sign and exponent bits of mid and top past bit 31, so only low needs exman.
        sfpi::vUInt result = sfpi::exman(low);
        result += sfpi::as<sfpi::vUInt>(mid) << MUL_INT32_CHUNK_BITS;
        result += sfpi::as<sfpi::vUInt>(top) << (2 * MUL_INT32_CHUNK_BITS);
        sfpi::dst_reg[0].mode<sfpi::DataLayout::U32>() = result;
        sfpi::dst_reg++;
    }
}

template <bool APPROXIMATION_MODE, int ITERATIONS>
void calculate_mul_uint32(std::uint32_t scalar) {
    calculate_mul_int32<APPROXIMATION_MODE, ITERATIONS>(scalar);
}

}  // namespace ckernel::sfpu
