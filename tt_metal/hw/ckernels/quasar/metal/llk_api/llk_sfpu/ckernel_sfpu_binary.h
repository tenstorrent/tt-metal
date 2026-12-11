// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <cstdint>
#include <limits>
#include <type_traits>

#include "ckernel.h"
#include "ckernel_defs.h"
#include "ckernel_sfpu_add.h"
#include "ckernel_sfpu_dest.h"
#include "ckernel_sfpu_recip.h"
#include "sfpi.h"
#include "ckernel_sfpu_operand.h"

namespace ckernel {
namespace sfpu {

/** @brief Float ADD, SUB, RSUB (b - a) or MUL math policy, shared by Dest and SrcS. */
template <BinaryOp BINOP>
struct BinaryFloatMath {
    static_assert(
        BINOP == BinaryOp::ADD || BINOP == BinaryOp::SUB || BINOP == BinaryOp::RSUB || BINOP == BinaryOp::MUL,
        "BinaryFloatMath supports ADD, SUB, RSUB and MUL");
    using value_type = sfpi::vFloat;
    static constexpr bool single_instruction = true;  // one SFPADD or SFPMUL
    sfpi_inline static sfpi::vFloat apply(sfpi::vFloat a, sfpi::vFloat b) {
        if constexpr (BINOP == BinaryOp::ADD) {
            return AddFloatMath<>::apply(a, b);
        } else if constexpr (BINOP == BinaryOp::SUB) {
            return a - b;
        } else if constexpr (BINOP == BinaryOp::RSUB) {
            return b - a;
        } else {
            return a * b;
        }
    }
};

/** @brief Float DIV (in0 / in1) math policy; a 16-bit register takes the result rounded to bf16 nearest-even. */
template <bool IS_FP32>
struct DivFloatMath {
    using value_type = sfpi::vFloat;

    // DIV always runs the Newton-refined _sfpu_reciprocal_<2>, so it programs the Newton constant whatever
    // APPROXIMATION_MODE the caller's init was given.
    static void init_op() { _init_reciprocal_<false /*APPROXIMATION_MODE*/>(); }

    // Special cases: 0 / 0 -> NaN, x / 0 -> +-inf with the sign of x (both as on BH), x / +-x -> +-1.0 exactly.
    sfpi_inline static sfpi::vFloat apply(sfpi::vFloat in0, sfpi::vFloat in1) {
        constexpr int reciprocal_iterations = 2;  // Two Newton-Raphson iterations
        sfpi::vFloat result = in0 * _sfpu_reciprocal_<reciprocal_iterations>(in1);

        v_if(in1 == 0) {
            v_if(in0 == 0) { result = std::numeric_limits<float>::quiet_NaN(); }
            v_else {
                result = std::numeric_limits<float>::infinity();
                result = sfpi::copysgn(result, in0);
            }
            v_endif;
        }
        // sfpi's vFloat equality subtracts the operands as integers and tests the
        // difference as sign-magnitude, so it matches x == -x as well as x == x. Take the
        // magnitude from the shortcut and the sign from the quotient, correct for both.
        v_elseif(in0 == in1) { result = sfpi::copysgn(sfpi::vFloat(1.0f), result); }
        v_endif;

        if constexpr (!IS_FP32) {
            // RNE to match FPU bf16 rounding (Quasar SFPSTORE truncates by default).
            result = sfpi::convert<sfpi::vFloat16b>(result, sfpi::RoundMode::Nearest);
        }
        return result;
    }
};

/** @brief Math of op::Sub, op::Rsub and op::Mul on Dest and SrcS. op::Add is in ckernel_sfpu_add.h. */
template <sfpi::DataLayout LAYOUT>
struct math_for<op::Sub, LAYOUT> {
    using type = BinaryFloatMath<BinaryOp::SUB>;
};
template <sfpi::DataLayout LAYOUT>
struct math_for<op::Rsub, LAYOUT> {
    using type = BinaryFloatMath<BinaryOp::RSUB>;
};
template <sfpi::DataLayout LAYOUT>
struct math_for<op::Mul, LAYOUT> {
    using type = BinaryFloatMath<BinaryOp::MUL>;
};

/** @brief Math of op::Div on Dest and SrcS; a 16-bit layout rounds the quotient to bf16. */
template <sfpi::DataLayout LAYOUT>
struct math_for<op::Div, LAYOUT> {
    using type = DivFloatMath<LAYOUT == sfpi::DataLayout::F32>;
};

// Float ADD/SUB/RSUB/MUL/DIV of two Dest tiles into a third. 16-bit Dest: NearestEven rounds ADD/SUB/RSUB, DIV always.
// Template parameters follow the BH order, so one Compute API call compiles on every arch; TILE_SHAPE last.
template <
    [[maybe_unused]] bool APPROXIMATION_MODE,
    BinaryOp BINOP,
    int ITERATIONS,
    bool is_fp32_dest_acc_en,
    DstRoundingMode dst_rounding_mode = DstRoundingMode::Default,
    trisc::DstTileShape TILE_SHAPE = trisc::DstTileShape::Tile32x32>
inline void calculate_sfpu_binary(
    const std::uint32_t dst_index_in0, const std::uint32_t dst_index_in1, const std::uint32_t dst_index_out) {
    static_assert(
        BINOP == BinaryOp::ADD || BINOP == BinaryOp::SUB || BINOP == BinaryOp::RSUB || BINOP == BinaryOp::MUL ||
            BINOP == BinaryOp::DIV,
        "calculate_sfpu_binary only supports ADD, SUB, RSUB, MUL and DIV");
    static_assert(
        dst_rounding_mode == DstRoundingMode::Default || BINOP == BinaryOp::ADD || BINOP == BinaryOp::SUB ||
            BINOP == BinaryOp::RSUB,
        "NearestEven rounding parameter is currently supported for ADD, SUB and RSUB only");
    // ADD/SUB/RSUB narrow to bf16 only under NearestEven on a 16-bit Dest; MUL never does.
    constexpr bool round_to_bf16_rne = !is_fp32_dest_acc_en && dst_rounding_mode == DstRoundingMode::NearestEven;
    if constexpr (BINOP == BinaryOp::ADD) {
        // Two rows per iteration when ITERATIONS is even and the sum is not rounded.
        SfpuDestOp<AddFloatMath<round_to_bf16_rne>, sfpi::DataLayout::Default, ITERATIONS, TILE_SHAPE>::calculate(
            dst_index_in0, dst_index_in1, dst_index_out);
    } else if constexpr (BINOP == BinaryOp::DIV) {
        SfpuDestOp<DivFloatMath<is_fp32_dest_acc_en>, sfpi::DataLayout::Default, ITERATIONS, TILE_SHAPE>::calculate(
            dst_index_in0, dst_index_in1, dst_index_out);
    } else if constexpr ((BINOP == BinaryOp::SUB || BINOP == BinaryOp::MUL) && !round_to_bf16_rne) {
        SfpuDestOp<BinaryFloatMath<BINOP>, sfpi::DataLayout::Default, ITERATIONS, TILE_SHAPE>::calculate(
            dst_index_in0, dst_index_in1, dst_index_out);
    } else {
        // One row per iteration: RSUB, and the bf16-rounded SUB / RSUB.
        constexpr std::uint32_t dst_tile_size_sfpi = 1U << (trisc::get_dest_tile_size_log2(TILE_SHAPE) - 1);
        using Math = BinaryFloatMath<BINOP>;
        using Operand = SfpuOperand<SfpuReg::Dest, SfpiFormat<sfpi::DataLayout::Default, sfpi::vFloat>>;
        const Operand operand_in0{static_cast<int>(dst_index_in0 * dst_tile_size_sfpi)};
        const Operand operand_in1{static_cast<int>(dst_index_in1 * dst_tile_size_sfpi)};
        const Operand operand_out{static_cast<int>(dst_index_out * dst_tile_size_sfpi)};
#pragma GCC unroll 8
        for (int d = 0; d < ITERATIONS; d++) {
            if constexpr (!round_to_bf16_rne) {
                calculate_operands<Math, 1 /*ITERATIONS*/>(math_setup<Math>(), operand_out, operand_in0, operand_in1);
            } else {
                // SFPSTORE truncates: round to bf16 nearest-even first.
                sfpi::vFloat in0 = operand_in0.load(0);
                sfpi::vFloat in1 = operand_in1.load(0);
                sfpi::vFloat result = Math::apply(in0, in1);
                operand_out.store(0, sfpi::convert<sfpi::vFloat16b>(result, sfpi::RoundMode::Nearest));
            }
            sfpi::dst_reg++;
        }
    }
}

// Float compare math: (a OP b) ? 1.0f : 0.0f, IEEE semantics (-0 == +0; a NaN operand makes only ne true).
template <SfpuType OP>
struct CompFloatMath {
    static_assert(
        OP == SfpuType::eq || OP == SfpuType::ne || OP == SfpuType::lt || OP == SfpuType::gt || OP == SfpuType::le ||
            OP == SfpuType::ge,
        "CompFloatMath supports eq, ne, lt, gt, le and ge");
    using value_type = sfpi::vFloat;
    sfpi_inline static sfpi::vFloat apply(sfpi::vFloat a, sfpi::vFloat b) {
        // gt/ge are lt/le with the operands swapped.
        if constexpr (OP == SfpuType::gt) {
            return CompFloatMath<SfpuType::lt>::apply(b, a);
        } else if constexpr (OP == SfpuType::ge) {
            return CompFloatMath<SfpuType::le>::apply(b, a);
        } else {
            constexpr std::int32_t kAbsMask = 0x7FFFFFFF;
            constexpr std::int32_t kInfBits = 0x7F800000;
            const sfpi::vInt mag_a = sfpi::as<sfpi::vInt>(a) & kAbsMask;
            const sfpi::vInt mag_b = sfpi::as<sfpi::vInt>(b) & kAbsMask;
            // Flat v_ifs: the sfpi predication pass does not survive || nested around && in one condition.
            sfpi::vFloat result = 0.0f;
            if constexpr (OP == SfpuType::eq || OP == SfpuType::ne) {
                v_if(a == b) { result = 1.0f; }
                v_endif;
            } else if constexpr (OP == SfpuType::lt) {
                v_if(a < b) { result = 1.0f; }
                v_endif;
            } else {
                v_if(a <= b) { result = 1.0f; }
                v_endif;
            }
            // -0 and +0 are equal: not ordered strictly, equal for eq / le.
            constexpr float both_zero_result = OP == SfpuType::lt ? 0.0f : 1.0f;
            v_if(mag_a == 0 && mag_b == 0) { result = both_zero_result; }
            v_endif;
            // A NaN operand is neither ordered nor equal; ne inverts after the guard.
            v_if(mag_a > kInfBits) { result = 0.0f; }
            v_endif;
            v_if(mag_b > kInfBits) { result = 0.0f; }
            v_endif;
            if constexpr (OP == SfpuType::ne) {
                result = 1.0f - result;
            }
            return result;
        }
    }
};

/** @brief Math of op::CompFloat on Dest and SrcS. */
template <SfpuType OP, sfpi::DataLayout LAYOUT>
struct math_for<op::CompFloat<OP>, LAYOUT> {
    using type = CompFloatMath<OP>;
};

// Float compare over two Dest tiles into a tile of 1.0f / 0.0f; the Default layout serves a 16-bit and a 32-bit Dest.
template <
    [[maybe_unused]] bool APPROXIMATION_MODE,
    int ITERATIONS,
    SfpuType OP,
    trisc::DstTileShape TILE_SHAPE = trisc::DstTileShape::Tile32x32>
inline void calculate_binary_comp_fp32(
    const std::uint32_t dst_index_in0, const std::uint32_t dst_index_in1, const std::uint32_t dst_index_out) {
    // gt/ge are lt/le with the operands swapped, so the second tile is loaded first.
    constexpr bool swap_operands = OP == SfpuType::gt || OP == SfpuType::ge;
    constexpr SfpuType ROW_OP = OP == SfpuType::gt ? SfpuType::lt : (OP == SfpuType::ge ? SfpuType::le : OP);
    SfpuDestOp<CompFloatMath<ROW_OP>, sfpi::DataLayout::Default, ITERATIONS, TILE_SHAPE>::calculate(
        swap_operands ? dst_index_in1 : dst_index_in0, swap_operands ? dst_index_in0 : dst_index_in1, dst_index_out);
}

/**
 * @brief MUL entry point with the BH name and signature, so mul_binary_tile is one call on every arch.
 *
 * @note Signature matches BH, arithmetic does not: on a 16-bit Dest BH rounds to bf16 with software
 *       RNE and forces 0 * x = 0, Quasar truncates and keeps the product (so 0 * inf is NaN here).
 *
 * @tparam BINOP: must be MUL; kept to match the BH signature
 */
template <
    bool APPROXIMATION_MODE,
    BinaryOp BINOP,
    int ITERATIONS,
    bool is_fp32_dest_acc_en,
    trisc::DstTileShape TILE_SHAPE = trisc::DstTileShape::Tile32x32>
inline void calculate_sfpu_binary_mul(
    const std::uint32_t dst_index_in0, const std::uint32_t dst_index_in1, const std::uint32_t dst_index_out) {
    static_assert(BINOP == BinaryOp::MUL, "calculate_sfpu_binary_mul computes MUL only");
    calculate_sfpu_binary<
        APPROXIMATION_MODE,
        BinaryOp::MUL,
        ITERATIONS,
        is_fp32_dest_acc_en,
        DstRoundingMode::Default,
        TILE_SHAPE>(dst_index_in0, dst_index_in1, dst_index_out);
}

/**
 * @brief DIV entry point with the BH name and signature, so div_binary_tile is one call on every arch.
 *
 * @note Unlike MUL this tracks BH on a 16-bit Dest (same two reciprocal iterations, 0/0 and x/0
 *       cases, bf16 RNE), except that Quasar forces x / x to ±1.0 and BH does not.
 *
 * @tparam BINOP: must be DIV; kept to match the BH signature
 */
template <
    bool APPROXIMATION_MODE,
    BinaryOp BINOP,
    int ITERATIONS,
    bool is_fp32_dest_acc_en,
    trisc::DstTileShape TILE_SHAPE = trisc::DstTileShape::Tile32x32>
inline void calculate_sfpu_binary_div(
    const std::uint32_t dst_index_in0, const std::uint32_t dst_index_in1, const std::uint32_t dst_index_out) {
    static_assert(BINOP == BinaryOp::DIV, "calculate_sfpu_binary_div computes DIV only");
    calculate_sfpu_binary<
        APPROXIMATION_MODE,
        BinaryOp::DIV,
        ITERATIONS,
        is_fp32_dest_acc_en,
        DstRoundingMode::Default,
        TILE_SHAPE>(dst_index_in0, dst_index_in1, dst_index_out);
}

// Init of the binary SFPU kernels: DIV programs the Newton-Raphson reciprocal constant, the other ops nothing.
template <[[maybe_unused]] bool APPROXIMATION_MODE, BinaryOp BINOP>
inline void sfpu_binary_init() {
    if constexpr (BINOP == BinaryOp::DIV) {
        // The constant does not depend on the register width.
        DivFloatMath<false /*IS_FP32*/>::init_op();
    }
}

}  // namespace sfpu
}  // namespace ckernel
