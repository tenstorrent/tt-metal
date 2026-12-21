// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <cstdint>
#include <limits>

#include "ckernel.h"
#include "ckernel_defs.h"
#include "ckernel_sfpu_add.h"
#include "ckernel_sfpu_conversions.h"
#include "ckernel_sfpu_recip.h"
#include "ckernel_sfpu_srcs.h"
#include "sfpi.h"

namespace ckernel {
namespace sfpu {

// Bits of |x| as an integer: 0 for ±0, inf_bits for ±inf and above it for NaN.
sfpi_inline sfpi::vInt sfpu_binary_magnitude_bits(const sfpi::vFloat x) {
    return sfpi::as<sfpi::vInt>(sfpi::setsgn(x, 0 /*sgn*/));
}

/**
 * @brief LLK caller for binary SFPU operations, currently supports ADD, SUB, MUL and DIV.
 *
 * @note DIV special cases (IEEE 754 for NaN and inf; zero results are always +0):
 *   - ±0 / ±0, ±inf / ±inf and any NaN operand -> NaN
 *   - x / ±0 and ±inf / x -> ±inf, sign of the dividend XOR sign of the divisor
 *   - x / ±x -> ±1.0 for finite nonzero x (forced exact, regardless of reciprocal rounding)
 *   - x / ±inf and ±0 / x -> +0, as in0 * recip(in1) gives (IEEE gives -0 for opposite signs)
 *
 * @tparam APPROXIMATION_MODE: unused, preserved to match the BH metal signature
 * @tparam BINOP: selects which binary op to compute (ADD, SUB, MUL or DIV)
 * @tparam is_fp32_dest_acc_en: enables FP32 DEST accumulation (skips bf16 RNE for DIV, ADD, SUB)
 * @tparam dst_rounding_mode: bf16 narrowing applied to ADD/SUB results (no-op if is_fp32_dest_acc_en).
 *         DIV ignores this and always rounds RNE, to match BH semantics.
 * @tparam ITERATIONS: number of sfpi rows to process (one call per face)
 * @tparam TILE_SHAPE: destination tile shape used to calculate operand offsets
 */
template <
    bool APPROXIMATION_MODE /*maybe_unused*/,
    BinaryOp BINOP,
    bool is_fp32_dest_acc_en,
    DstRoundingMode dst_rounding_mode = DstRoundingMode::Default,
    int ITERATIONS = SFPU_ITERATIONS,
    trisc::DstTileShape TILE_SHAPE = trisc::DstTileShape::Tile32x32>
inline void calculate_sfpu_binary(
    const std::uint32_t dst_index_in0, const std::uint32_t dst_index_in1, const std::uint32_t dst_index_out) {
    static_assert(
        BINOP == BinaryOp::ADD || BINOP == BinaryOp::SUB || BINOP == BinaryOp::MUL || BINOP == BinaryOp::DIV,
        "calculate_sfpu_binary only supports ADD, SUB, MUL and DIV");
    static_assert(
        dst_rounding_mode == DstRoundingMode::Default || BINOP == BinaryOp::ADD || BINOP == BinaryOp::SUB,
        "NearestEven rounding parameter is currently supported for ADD and SUB only");
    constexpr std::uint32_t dst_tile_size_sfpi = 1U << (trisc::get_dest_tile_size_log2(TILE_SHAPE) - 1);
#pragma GCC unroll 8
    for (int d = 0; d < ITERATIONS; d++) {
        if constexpr (BINOP == BinaryOp::ADD) {
            using Operand = SfpuOperand<SfpuReg::Dest, SfpiFormat<sfpi::DataLayout::Default, sfpi::vFloat>>;
            constexpr bool round_to_bf16 = !is_fp32_dest_acc_en && dst_rounding_mode == DstRoundingMode::NearestEven;
            using Output = SfpuOperand<SfpuReg::Dest, DestBf16RneFormat<round_to_bf16>>;
            calculate_add_operands<1>(
                Operand{static_cast<int>(dst_index_in0 * dst_tile_size_sfpi)},
                Operand{static_cast<int>(dst_index_in1 * dst_tile_size_sfpi)},
                Output{static_cast<int>(dst_index_out * dst_tile_size_sfpi)});
        } else {
            sfpi::vFloat in0 = sfpi::dst_reg[dst_index_in0 * dst_tile_size_sfpi];
            sfpi::vFloat in1 = sfpi::dst_reg[dst_index_in1 * dst_tile_size_sfpi];
            sfpi::vFloat result = 0.0f;

            if constexpr (BINOP == BinaryOp::MUL) {
                result = in0 * in1;
            } else if constexpr (BINOP == BinaryOp::SUB) {
                result = in0 - in1;
            } else if constexpr (BINOP == BinaryOp::DIV) {
                constexpr int reciprocal_iterations = 2;  // Two Newton-Raphson iterations
                result = in0 * _sfpu_reciprocal_<reciprocal_iterations>(in1);

                // SFPSETCC's zero test reads the raw bits, so classify on the magnitude bits:
                // that also matches -0.0. Above inf_bits is NaN.
                constexpr std::int32_t inf_bits = 0x7F800000;
                const sfpi::vInt mag0 = sfpu_binary_magnitude_bits(in0);
                const sfpi::vInt mag1 = sfpu_binary_magnitude_bits(in1);
                const sfpi::vFloat sign = sfpi::as<sfpi::vFloat>(sfpi::as<sfpi::vInt>(in0) ^ sfpi::as<sfpi::vInt>(in1));

                // The reciprocal flushes to ±0 for |in1| >= 2**126, so route an inf dividend here
                // rather than let inf * recip(in1) become NaN.
                v_if(mag1 == 0 || mag0 == inf_bits) {
                    result = sfpi::copysgn(sfpi::vFloat(std::numeric_limits<float>::infinity()), sign);
                }
                // Compare magnitudes so x / -x also takes the shortcut; the sign comes from the operands.
                v_elseif(mag0 == mag1) { result = sfpi::copysgn(sfpi::vFloat(1.0f), sign); }
                v_endif;

                // 0 / 0, inf / inf and NaN operands; overrides both shortcuts above. vInt min_max compares
                // as two's complement on Quasar, so a denormal magnitude sorts above 0 and a NaN above inf.
                const auto [mag_lo, mag_hi] = sfpi::min_max(mag0, mag1);
                v_if(mag_hi == 0 || mag_lo >= inf_bits || mag_hi > inf_bits) {
                    result = std::numeric_limits<float>::quiet_NaN();
                }
                v_endif;

                if constexpr (!is_fp32_dest_acc_en) {
                    // Software RNE conversion to match FPU bf16 rounding (Quasar SFPSTORE
                    // truncates by default).
                    result = float32_to_bf16_rne(result);
                }
            }

            if constexpr (
                BINOP == BinaryOp::SUB && !is_fp32_dest_acc_en && dst_rounding_mode == DstRoundingMode::NearestEven) {
                result = float32_to_bf16_rne(result);
            }

            sfpi::dst_reg[dst_index_out * dst_tile_size_sfpi] = result;
        }
        sfpi::dst_reg++;
    }
}

/**
 * @brief ADD over one SrcS slice (slots per @ref SrcsLayout).
 *
 * @tparam LAYOUT: Load and store layout, values = <F16a/F16b/F32>; unpack destination and pack
 *         source formats must match.
 * @note The caller runs unpack/pack and clears the SrcS valids after this call, as
 *       llk_sfpu_srcs_binary does.
 */
template <sfpi::DataLayout LAYOUT>
sfpi_inline void calculate_add_srcs() {
    using Layout = SrcsLayout<LAYOUT>;
    using Operand = SfpuOperand<SfpuReg::SrcS, SfpiFormat<LAYOUT, sfpi::vFloat>>;
    calculate_add_operands<Layout::ops>(Operand{Layout::in0}, Operand{Layout::in1}, Operand{Layout::out});
}

/**
 * @brief Initialisation hook for binary SFPU kernels.
 * For DIV, programs the Newton-Raphson reciprocal constant; no-op for MUL.
 *
 * @tparam APPROXIMATION_MODE: forwarded to the op-specific init
 * @tparam BINOP: selects which op's init to run
 */
template <bool APPROXIMATION_MODE /*maybe_unused*/, BinaryOp BINOP>
inline void sfpu_binary_init() {
    if constexpr (BINOP == BinaryOp::DIV) {
        // DIV always runs the Newton-refined _sfpu_reciprocal_<2>, so the Newton constant is
        // needed in every mode, not just the non-approximate one.
        _init_reciprocal_</*APPROXIMATION_MODE=*/false>();
    }
}

}  // namespace sfpu
}  // namespace ckernel
