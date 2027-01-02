// SPDX-FileCopyrightText: © 2023 Tenstorrent USA, Inc.
// SPDX-FileCopyrightText: © 2025 Tenstorrent AI ULC
//
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <cstdint>

#include "ckernel.h"
#include "ckernel_defs.h"
#include "cmath_common.h"
#include "sfpi.h"
#include "sfpu/ckernel_sfpu_load_config.h"

using namespace sfpi;

namespace ckernel {
namespace sfpu {

// relu_max(x) = max(min(x, threshold), 0): two SFPSWAP min/max folds in place of two predicated
// v_if blocks. On Wormhole each block was an SFPMAD subtract (+SFPNOP) and SFPSETCC, or a bare
// SFPSETCC, then SFPMOV/SFPENCC; the replayed row goes from 11 to 5 instructions (load, two
// SFPSWAPs, store, dst increment) when `threshold` is a literal or a constant register. A threshold
// in a general LReg costs one more SFPMOV per row: SFPSWAP writes both operands, so the compiler
// copies the threshold first.
//
// The order is the one the predicated chain had -- threshold first, then the relu clamp -- and
// it is not interchangeable with min(max(x, 0), threshold): for threshold < 0 this form returns
// +0.0 on every lane (min(x, t) <= t < 0, then the clamp), the other would return the threshold.
// SFPSWAP orders FP32 by sign-magnitude, -NaN < -Inf < ... < -0 < +0 < ... < +Inf < +NaN, so
//   +NaN -> threshold (outranks every value, the min lands on the threshold)
//   -NaN -> +0.0      (ranks below every value, survives the min, the clamp takes it)
//   -0.0 -> +0.0      (ranks below +0.0)
// which is what the predicated chain returned as well. On Wormhole silicon the output is
// bit-identical to the previous v_if implementation for every bf16 input pattern (±0, ±Inf, NaNs,
// subnormals) and for random fp32 inputs, at thresholds 6, 0.5 and -0.5; see also
// test_eltwise_unary_sfpu_relu_max_threshold.
sfpi_inline sfpi::vFloat _relu_max_body_(sfpi::vFloat val, sfpi::vFloat threshold) {
    return sfpi::max(sfpi::min(val, threshold), 0.0f);
}

// Int32 relu_min; the float one is llk::sfpu::Relu. Wormhole keeps its own rather than Blackhole's sfpi
// form: on Wormhole silicon the raw SFPSWAP body below is faster (204 vs 212 cycles/tile).
//
// Contract: the threshold is an implicit input in LREG2, not a parameter -- every caller must
// load it with _sfpu_load_imm32_ first, which the raw-TTI body cannot express in its signature.
// SFPLOAD_INSTR_MOD has to stay a template parameter because it feeds an immediate asm operand:
// as a runtime argument it compiles only while the optimiser folds it, and fails at -O0.
// See tenstorrent/tt-metal#67147.
template <bool APPROXIMATION_MODE, int ITERATIONS, InstrModLoadStore SFPLOAD_INSTR_MOD>
inline void _relu_min_impl_(const int iterations) {
    static_assert(SFPLOAD_INSTR_MOD == InstrModLoadStore::INT32_2S_COMP, "SFPLOAD_INSTR_MOD must be INT32_2S_COMP");

    for (int d = 0; d < iterations; d++) {
        // Load input tensor to lreg0
        TTI_SFPLOAD(p_sfpu::LREG0, SFPLOAD_INSTR_MOD, ADDR_MOD_3, 0);
        // Copy value param from lreg2 to lreg1
        TTI_SFPMOV(0, p_sfpu::LREG2, p_sfpu::LREG1, 0);
        // Swap and store maximum in lreg1, minimum in lreg0 (sign + magnitude format)
        TTI_SFPSWAP(0, p_sfpu::LREG1, p_sfpu::LREG0, 1);
        // Store the result
        TTI_SFPSTORE(p_sfpu::LREG1, SFPLOAD_INSTR_MOD, ADDR_MOD_3, 0);
        sfpi::dst_reg++;
    }
}

// Wrapper
template <typename VectorType, bool APPROXIMATION_MODE, int ITERATIONS, typename T>
inline void _relu_min_(T threshold) {
    static_assert(std::is_same_v<VectorType, sfpi::vInt>, "VectorType must be sfpi::vInt");
    static_assert(std::is_same_v<T, std::uint32_t>, "Threshold type must be uint32_t");

    // SFPSWAP orders its operands as sign+magnitude, and INT32_2S_COMP is the load mode that converts a
    // two's-complement DEST word into that form. The threshold does not arrive through a load, so it is
    // re-encoded by hand here to match.
    constexpr std::uint32_t SIGN_MAG_SIGN_BIT = 0x80000000u;
    constexpr std::uint32_t SIGN_MAG_MAX_MAGNITUDE = 0x7FFFFFFFu;

    const int scalar = static_cast<int>(threshold);
    std::uint32_t sign_mag = static_cast<std::uint32_t>(scalar);
    if (scalar < 0) {
        // Negate in unsigned: -INT_MIN is signed overflow. INT_MIN has no sign+magnitude form, so it
        // saturates to -(2^31 - 1); the clamp is what saturates it, where a mask would encode negative
        // zero and clamp at 0.
        const std::uint32_t magnitude = -static_cast<std::uint32_t>(scalar);
        sign_mag = SIGN_MAG_SIGN_BIT | (magnitude > SIGN_MAG_MAX_MAGNITUDE ? SIGN_MAG_MAX_MAGNITUDE : magnitude);
    }
    _sfpu_load_imm32_(p_sfpu::LREG2, sign_mag);

    _relu_min_impl_<APPROXIMATION_MODE, ITERATIONS, InstrModLoadStore::INT32_2S_COMP>(ITERATIONS);
}

// Full-range unsigned clamp against a threshold, shared by relu_min and relu_max/relu6.
// IS_LOWER_BOUND selects the path:
//   IS_LOWER_BOUND == true -> relu_min: result = max(x, threshold)
//   IS_LOWER_BOUND == false -> relu_max/relu6:  result = min(x, threshold)
//
// For U32 we can't do a plain vUInt compare (it subtracts and tests the sign, which overflows for
// operands >= 2^31 apart). Instead we use the hardware sign-magnitude min/max (SFPSWAP).
// When threshold MSB = 0, invert operands (~x, ~t) so that unsigned order maps to sign magnitude
// order, run min/max, then invert the result back.
// When threshold MSB = 1, raw bits already sort correctly under sign-magnitude with min/max roles swapped.
template <bool APPROXIMATION_MODE, bool IS_LOWER_BOUND, DataFormat FORMAT, int ITERATIONS = 8>
inline void relu_clamp_uint(uint threshold) {
    static_assert(
        FORMAT == DataFormat::UInt32 || FORMAT == DataFormat::UInt16,
        "relu_clamp_uint requires DataFormat::UInt32 or UInt16 (uint8 dispatches through UInt32)");
    constexpr sfpi::DataLayout LAYOUT = (FORMAT == DataFormat::UInt16) ? sfpi::DataLayout::U16 : sfpi::DataLayout::U32;
    if constexpr (LAYOUT == sfpi::DataLayout::U32) {
        // relu_min needs max(x, t) and relu_max/relu6 needs min(x, t)
        constexpr bool WANT_MAX = IS_LOWER_BOUND;
        const vUInt t = static_cast<unsigned>(threshold);
        if (static_cast<int>(threshold) >= 0) {
            // threshold MSB = 0: invert operands
            const vSMag nt = sfpi::as<vSMag>(~t);
#pragma GCC unroll 8
            for (int d = 0; d < ITERATIONS; d++) {
                vUInt raw = dst_reg[0].mode<LAYOUT>();
                vSMag x = sfpi::as<vSMag>(~raw);
                vUInt r = sfpi::as<vUInt>(WANT_MAX ? sfpi::max(x, nt) : sfpi::min(x, nt));
                dst_reg[0].mode<LAYOUT>() = ~r;  // invert the result back
                dst_reg++;
            }
        } else {
            // threshold MSB = 1: SM min/max applies directly
            const vSMag ts = sfpi::as<vSMag>(t);
#pragma GCC unroll 8
            for (int d = 0; d < ITERATIONS; d++) {
                vUInt raw = dst_reg[0].mode<LAYOUT>();
                vSMag x = sfpi::as<vSMag>(raw);
                dst_reg[0].mode<LAYOUT>() = sfpi::as<vUInt>(WANT_MAX ? sfpi::min(x, ts) : sfpi::max(x, ts));
                dst_reg++;
            }
        }
    } else {
        // U16: operands are < 2^16, so the direct vUInt compare cannot overflow.
        const vUInt t = static_cast<unsigned>(threshold);
#pragma GCC unroll 8
        for (int d = 0; d < ITERATIONS; d++) {
            vUInt x = dst_reg[0].mode<LAYOUT>();
            if constexpr (IS_LOWER_BOUND) {
                v_if(x < t) { x = t; }
                v_endif;
            } else {
                v_if(x > t) { x = t; }
                v_endif;
            }
            dst_reg[0].mode<LAYOUT>() = x;
            dst_reg++;
        }
    }
}

// Signed int32 clamp against a threshold, shared by relu_min and relu_max/relu6.
// IS_LOWER_BOUND selects the direction using the user-facing op's semantics:
//   IS_LOWER_BOUND == true  -> relu_min:       result = max(x, threshold)
//   IS_LOWER_BOUND == false -> relu_max/relu6: result = max(0, min(x, threshold))  (relu built in)
//
// Load/store as signed 2's complement (DataLayout::I32). Since the sign-magnitude SFPSWAP path cannot
// represent -2^31 (0x80000000 is -0), we use the plain int32 compare.
template <bool APPROXIMATION_MODE, bool IS_LOWER_BOUND, int ITERATIONS = 8>
inline void relu_clamp_int(uint threshold) {
    const vInt t = static_cast<int>(threshold);
    const bool is_pos_threshold = static_cast<int>(threshold) >= 0;
    if constexpr (IS_LOWER_BOUND) {
        // relu_min: max(x, threshold)
        if (is_pos_threshold) {
#pragma GCC unroll 8
            for (int d = 0; d < ITERATIONS; d++) {
                vInt x = dst_reg[0].mode<sfpi::DataLayout::I32>();
                // v_if(x < 0) is NOT redundant: the SFPU signed compare subtracts and tests the sign,
                // which overflows when x and t are >= 2^31 apart and wrongly gives x>=t. Lifting negatives
                // up to t first leaves only non-negative lanes for the x < t compare, which then cannot overflow.
                v_if(x < 0) { x = t; }
                v_endif;
                v_if(x < t) { x = t; }
                v_endif;
                dst_reg[0].mode<sfpi::DataLayout::I32>() = x;
                dst_reg++;
            }
        } else {
#pragma GCC unroll 8
            for (int d = 0; d < ITERATIONS; d++) {
                vInt x = dst_reg[0].mode<sfpi::DataLayout::I32>();
                v_if(x < 0) {
                    v_if(x < t) { x = t; }
                    v_endif;
                }
                v_endif;  // x >= 0 > t, so max is x (keep)
                dst_reg[0].mode<sfpi::DataLayout::I32>() = x;
                dst_reg++;
            }
        }
    } else {
        // relu_max/relu6: max(0, min(x, threshold))
        if (is_pos_threshold) {
#pragma GCC unroll 8
            for (int d = 0; d < ITERATIONS; d++) {
                vInt x = dst_reg[0].mode<sfpi::DataLayout::I32>();
                v_if(x < 0) { x = 0; }
                v_endif;
                v_if(x > t) { x = t; }
                v_endif;
                dst_reg[0].mode<sfpi::DataLayout::I32>() = x;
                dst_reg++;
            }
        } else {
            // threshold < 0: max(0, min(x, threshold)) == 0 for every lane
            const vInt zero = 0;
#pragma GCC unroll 8
            for (int d = 0; d < ITERATIONS; d++) {
                dst_reg[0].mode<sfpi::DataLayout::I32>() = zero;
                dst_reg++;
            }
        }
    }
}

}  // namespace sfpu
}  // namespace ckernel
