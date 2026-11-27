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
#include "ckernel_sfpu_conversions.h"
#include "ckernel_sfpu_recip.h"
#include "sfpi.h"
#include "ckernel_sfpu_operand.h"
#include "ckernel_sfpu_srcs.h"

namespace ckernel {
namespace sfpu {

/** @brief Float ADD, SUB, RSUB (b - a) or MUL math policy, shared by Dest and SrcS. */
template <BinaryOp BINOP>
struct BinaryFloatMath {
    static_assert(
        BINOP == BinaryOp::ADD || BINOP == BinaryOp::SUB || BINOP == BinaryOp::RSUB || BINOP == BinaryOp::MUL,
        "BinaryFloatMath supports ADD, SUB, RSUB and MUL");
    using value_type = sfpi::vFloat;
    sfpi_inline static sfpi::vFloat apply(sfpi::vFloat a, sfpi::vFloat b) {
        if constexpr (BINOP == BinaryOp::ADD) {
            return AddFloatMath::apply(a, b);
        } else if constexpr (BINOP == BinaryOp::SUB) {
            return a - b;
        } else if constexpr (BINOP == BinaryOp::RSUB) {
            return b - a;
        } else {
            return a * b;
        }
    }
};

/**
 * @brief Float DIV (in0 / in1) math policy with the special cases listed at @ref calculate_sfpu_binary; shared by
 * Dest and SrcS.
 *
 * @tparam IS_FP32: 32-bit register; a 16-bit one takes the result rounded to bf16 nearest-even.
 */
template <bool IS_FP32>
struct DivFloatMath {
    using value_type = sfpi::vFloat;

    // The bf16 RNE constants, kept in registers across the rows (two SFPLOADI per row otherwise).
    // Unassigned on a 32-bit register, which does not round.
    struct Setup {
        sfpi::vUInt rne_bias;
        sfpi::vUInt rne_mask;
    };

    // DIV always runs the Newton-refined _sfpu_reciprocal_<2>, so the Newton constant is
    // needed in every mode, not just the non-approximate one.
    static void init_op() { _init_reciprocal_</*APPROXIMATION_MODE=*/false>(); }

    sfpi_inline static Setup setup() {
        Setup values;
        if constexpr (!IS_FP32) {
            values.rne_bias = kBf16RneBias;
            values.rne_mask = kBf16RneMask;
        }
        return values;
    }

    sfpi_inline static sfpi::vFloat apply(const Setup& setup, sfpi::vFloat in0, sfpi::vFloat in1) {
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
            // Software RNE conversion to match FPU bf16 rounding (Quasar SFPSTORE
            // truncates by default).
            result = float32_to_bf16_rne(result, setup.rne_bias, setup.rne_mask);
        }
        return result;
    }
};

// True when calculate_sfpu_binary_two_row can serve the call: a single-instruction op with no
// software rounding after it, over an even row count. An odd ITERATIONS takes the one-row body
// instead; every caller passes 8 rows per face.
template <BinaryOp BINOP, bool software_rounding, int ITERATIONS>
inline constexpr bool use_two_row_binary =
    (BINOP == BinaryOp::ADD || BINOP == BinaryOp::SUB || BINOP == BinaryOp::MUL) && !software_rounding &&
    ITERATIONS % 2 == 0;

/**
 * @brief ADD/SUB/MUL over two Dest rows per iteration.
 *
 * A row that takes no software rounding is load, load, op, store, and the SFPU stalls on the
 * op -> store dependency on every row. Two rows per iteration, the pattern ckernel_sfpu_addcmul.h
 * uses, let the second row's op fill that stall: SFPLOAD x4, op x2, SFPSTORE x2 and one TTINCRWC
 * per two rows. Identical instructions on identical operands, only the issue order changes, so
 * the results are bit-identical to the one-row body.
 *
 * @tparam BINOP: ADD, SUB or MUL
 * @tparam ITERATIONS: number of sfpi rows to process (even)
 * @tparam TILE_SHAPE: destination tile shape used to calculate operand offsets
 * @tparam LAYOUT: SFPLOAD/SFPSTORE format; Default lets the HW derive it from the ALU config
 */
template <
    BinaryOp BINOP,
    int ITERATIONS,
    trisc::DstTileShape TILE_SHAPE,
    sfpi::DataLayout LAYOUT = sfpi::DataLayout::Default>
inline void calculate_sfpu_binary_two_row(
    const std::uint32_t dst_index_in0, const std::uint32_t dst_index_in1, const std::uint32_t dst_index_out) {
    static_assert(
        use_two_row_binary<BINOP, false /*software_rounding*/, ITERATIONS>,
        "two rows per iteration: ADD/SUB/MUL over an even row count");
    constexpr std::uint32_t dst_tile_size_sfpi = 1U << (trisc::get_dest_tile_size_log2(TILE_SHAPE) - 1);
    const std::uint32_t off_in0 = dst_index_in0 * dst_tile_size_sfpi;
    const std::uint32_t off_in1 = dst_index_in1 * dst_tile_size_sfpi;
    const std::uint32_t off_out = dst_index_out * dst_tile_size_sfpi;
    using Format = SfpiFormat<LAYOUT, sfpi::vFloat>;

#pragma GCC unroll 8
    for (int d = 0; d < ITERATIONS; d += 2) {
        const sfpi::vFloat a_in0 = Format::template load<SfpuReg::Dest>(off_in0);
        const sfpi::vFloat a_in1 = Format::template load<SfpuReg::Dest>(off_in1);
        const sfpi::vFloat b_in0 = Format::template load<SfpuReg::Dest>(off_in0 + 1);
        const sfpi::vFloat b_in1 = Format::template load<SfpuReg::Dest>(off_in1 + 1);
        const sfpi::vFloat a_res = BinaryFloatMath<BINOP>::apply(a_in0, a_in1);
        const sfpi::vFloat b_res = BinaryFloatMath<BINOP>::apply(b_in0, b_in1);
        Format::template store<SfpuReg::Dest>(off_out, a_res);
        Format::template store<SfpuReg::Dest>(off_out + 1, b_res);
        sfpi::dst_reg += 2;
    }
}

/**
 * @brief LLK caller for binary SFPU operations, currently supports ADD, SUB, RSUB, MUL and DIV.
 *
 * @note DIV special cases (matching BH semantics):
 *   - 0 / 0 -> NaN
 *   - x / 0 -> ±inf, sign of x
 *   - x / x -> 1.0 (forced exact, regardless of reciprocal rounding)
 *
 * @tparam APPROXIMATION_MODE: unused, preserved to match the BH metal signature
 * @tparam BINOP: selects which binary op to compute (ADD, SUB, RSUB, MUL or DIV)
 * @tparam is_fp32_dest_acc_en: enables FP32 DEST accumulation (skips bf16 RNE for DIV, ADD, SUB, RSUB)
 * @tparam dst_rounding_mode: bf16 narrowing applied to ADD/SUB/RSUB results (no-op if is_fp32_dest_acc_en).
 *         DIV ignores this and always rounds RNE, to match BH semantics.
 * @tparam ITERATIONS: number of sfpi rows to process (one call per face)
 * @tparam TILE_SHAPE: destination tile shape used to calculate operand offsets
 * @tparam LAYOUT: SFPLOAD/SFPSTORE format; Default lets the HW derive it from the ALU config
 */
template <
    [[maybe_unused]] bool APPROXIMATION_MODE,
    BinaryOp BINOP,
    bool is_fp32_dest_acc_en,
    DstRoundingMode dst_rounding_mode = DstRoundingMode::Default,
    int ITERATIONS = SFPU_ITERATIONS,
    trisc::DstTileShape TILE_SHAPE = trisc::DstTileShape::Tile32x32,
    sfpi::DataLayout LAYOUT = sfpi::DataLayout::Default>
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
    // ADD/SUB/RSUB narrow to bf16 in software only under NearestEven on a 16-bit Dest; MUL never does
    // (no narrowing), DIV always does on a 16-bit Dest and is excluded by use_two_row_binary.
    constexpr bool round_to_bf16_rne = !is_fp32_dest_acc_en && dst_rounding_mode == DstRoundingMode::NearestEven;
    if constexpr (use_two_row_binary<BINOP, round_to_bf16_rne, ITERATIONS>) {
        calculate_sfpu_binary_two_row<BINOP, ITERATIONS, TILE_SHAPE, LAYOUT>(
            dst_index_in0, dst_index_in1, dst_index_out);
        return;
    }
    constexpr std::uint32_t dst_tile_size_sfpi = 1U << (trisc::get_dest_tile_size_log2(TILE_SHAPE) - 1);
    // One row's math. DivFloatMath's setup holds DIV's bf16 RNE constants; the other ops have no setup.
    using Math = std::conditional_t<BINOP == BinaryOp::DIV, DivFloatMath<is_fp32_dest_acc_en>, BinaryFloatMath<BINOP>>;
    const auto setup = math_setup<Math>();
    // The bf16 RNE constants are bound once per face, not re-materialised on every row (two
    // SFPLOADI per row otherwise). Unassigned unless a path below rounds in software, which also
    // gates their use.
    sfpi::vUInt rne_bias;
    sfpi::vUInt rne_mask;
    if constexpr (round_to_bf16_rne) {
        rne_bias = kBf16RneBias;
        rne_mask = kBf16RneMask;
    }
    using Operand = SfpuOperand<SfpuReg::Dest, SfpiFormat<LAYOUT, sfpi::vFloat>>;
    const Operand operand_in0{static_cast<int>(dst_index_in0 * dst_tile_size_sfpi)};
    const Operand operand_in1{static_cast<int>(dst_index_in1 * dst_tile_size_sfpi)};
    const Operand operand_out{static_cast<int>(dst_index_out * dst_tile_size_sfpi)};
#pragma GCC unroll 8
    for (int d = 0; d < ITERATIONS; d++) {
        if constexpr (!round_to_bf16_rne) {
            calculate_binary_operands<Math, 1 /*ITERATIONS*/>(setup, operand_in0, operand_in1, operand_out);
        } else {
            // ADD, SUB or RSUB narrowed to bf16 in software.
            sfpi::vFloat in0 = operand_in0.load(0);
            sfpi::vFloat in1 = operand_in1.load(0);
            sfpi::vFloat result = float32_to_bf16_rne(BinaryFloatMath<BINOP>::apply(in0, in1), rne_bias, rne_mask);
            operand_out.store(0, result);
        }
        sfpi::dst_reg++;
    }
}

/**
 * @brief Float compare math policy: (a OP b) ? 1.0f : 0.0f, OP one of SfpuType::eq/ne/lt/gt/le/ge; shared by
 * Dest and SrcS.
 *
 * IEEE semantics: -0 and +0 compare equal, a NaN operand makes every ordering and eq false and ne true.
 */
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

/**
 * @brief Float binary compare on Dest: y = (x0 OP x1) ? 1.0f : 0.0f, OP one of SfpuType::eq/ne/lt/gt/le/ge.
 *
 * @tparam APPROXIMATION_MODE: unused, preserved to match the BH signature
 * @tparam ITERATIONS: number of sfpi rows to process (one call per face)
 * @tparam OP: the comparison
 * @tparam TILE_SHAPE: destination tile shape used to calculate operand offsets
 * @tparam LAYOUT: SFPLOAD/SFPSTORE format; Default lets the HW derive it from the ALU config, so it serves a
 *         16-bit and a 32-bit Dest alike
 */
template <
    [[maybe_unused]] bool APPROXIMATION_MODE,
    int ITERATIONS,
    SfpuType OP,
    trisc::DstTileShape TILE_SHAPE = trisc::DstTileShape::Tile32x32,
    sfpi::DataLayout LAYOUT = sfpi::DataLayout::Default>
inline void calculate_binary_comp_fp32(
    const std::uint32_t dst_index_in0, const std::uint32_t dst_index_in1, const std::uint32_t dst_index_out) {
    constexpr std::uint32_t dst_tile_size_sfpi = 1U << (trisc::get_dest_tile_size_log2(TILE_SHAPE) - 1);
    // gt/ge are lt/le with the operands swapped, so the second tile is loaded first.
    constexpr bool swap_operands = OP == SfpuType::gt || OP == SfpuType::ge;
    constexpr SfpuType ROW_OP = OP == SfpuType::gt ? SfpuType::lt : (OP == SfpuType::ge ? SfpuType::le : OP);
    const std::uint32_t idx_a = (swap_operands ? dst_index_in1 : dst_index_in0) * dst_tile_size_sfpi;
    const std::uint32_t idx_b = (swap_operands ? dst_index_in0 : dst_index_in1) * dst_tile_size_sfpi;
    const std::uint32_t idx_out = dst_index_out * dst_tile_size_sfpi;
    using Operand = SfpuOperand<SfpuReg::Dest, SfpiFormat<LAYOUT, sfpi::vFloat>>;
#pragma GCC unroll 8
    for (int d = 0; d < ITERATIONS; d++) {
        calculate_binary_operands<CompFloatMath<ROW_OP>, 1 /*ITERATIONS*/>(
            Operand{static_cast<int>(idx_a)}, Operand{static_cast<int>(idx_b)}, Operand{static_cast<int>(idx_out)});
        sfpi::dst_reg++;
    }
}

/**
 * @brief Initialisation hook for binary SFPU kernels.
 * For DIV, programs the Newton-Raphson reciprocal constant; no-op for MUL.
 *
 * @tparam APPROXIMATION_MODE: forwarded to the op-specific init
 * @tparam BINOP: selects which op's init to run
 */
template <[[maybe_unused]] bool APPROXIMATION_MODE, BinaryOp BINOP>
inline void sfpu_binary_init() {
    if constexpr (BINOP == BinaryOp::DIV) {
        // The constant does not depend on the register width.
        DivFloatMath<false /*IS_FP32*/>::init_op();
    }
}

/** @brief SrcS float SUB, RSUB and MUL op types; Sfpi only. ADD is @ref AddSrcs. */
template <sfpi::DataLayout LAYOUT, SfpuImpl IMPL = SfpuImpl::Sfpi>
using SubSrcs = SrcsBinary<BinaryFloatMath<BinaryOp::SUB>, LAYOUT, resolve_sfpu_impl<IMPL, false /*HAS_LOADMACRO*/>()>;
template <sfpi::DataLayout LAYOUT, SfpuImpl IMPL = SfpuImpl::Sfpi>
using RsubSrcs =
    SrcsBinary<BinaryFloatMath<BinaryOp::RSUB>, LAYOUT, resolve_sfpu_impl<IMPL, false /*HAS_LOADMACRO*/>()>;
template <sfpi::DataLayout LAYOUT, SfpuImpl IMPL = SfpuImpl::Sfpi>
using MulSrcs = SrcsBinary<BinaryFloatMath<BinaryOp::MUL>, LAYOUT, resolve_sfpu_impl<IMPL, false /*HAS_LOADMACRO*/>()>;

/** @brief SrcS float DIV op type; Sfpi only. */
template <sfpi::DataLayout LAYOUT, SfpuImpl IMPL = SfpuImpl::Sfpi>
using DivSrcs =
    SrcsBinary<DivFloatMath<SrcsLayout<LAYOUT>::is_32bit>, LAYOUT, resolve_sfpu_impl<IMPL, false /*HAS_LOADMACRO*/>()>;

/** @brief SrcS float compare op type (OP one of SfpuType::eq/ne/lt/gt/le/ge); Sfpi only. */
template <SfpuType OP, sfpi::DataLayout LAYOUT, SfpuImpl IMPL = SfpuImpl::Sfpi>
using CompFloatSrcs = SrcsBinary<CompFloatMath<OP>, LAYOUT, resolve_sfpu_impl<IMPL, false /*HAS_LOADMACRO*/>()>;

}  // namespace sfpu
}  // namespace ckernel
