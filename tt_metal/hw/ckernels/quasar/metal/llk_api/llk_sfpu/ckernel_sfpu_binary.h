// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <cstdint>
#include <limits>

#include "ckernel.h"
#include "ckernel_addrmod.h"
#include "ckernel_defs.h"
#include "ckernel_sfpu_conversions.h"
#include "ckernel_sfpu_log.h"
#include "ckernel_sfpu_recip.h"
#include "llk_defs.h"
#include "llk_math_eltwise_sfpu_common.h"
#include "sfpi.h"
#include "ckernel_sfpu_operand.h"

namespace ckernel {
namespace sfpu {

// ADD/SUB/RSUB/MUL 8-instruction body recorded once per call into slots 0..7 and replayed per two SFP row pairs: SFPLOAD x4, op x2, SFPSTORE x2.
constexpr std::uint32_t SFPU_BINARY_REPLAY_START = 0;
constexpr std::uint32_t SFPU_BINARY_REPLAY_LEN = 8;

// SFPADD instr_mod1 bit 1 negates lreg_c, so a - b is one SFPADD.
constexpr std::uint32_t SFPU_BINARY_MOD1_NEGATE_C = 0x2;

/**
 * @brief One face of a binary SFPU op: DIV, XLOGY, NEXTAFTER, NEXTAFTER_BF16, and ADD/SUB/RSUB with bf16 RNE narrowing.
 *
 * @note DIV special cases (matching BH semantics):
 *   - 0 / 0 -> NaN
 *   - x / 0 -> ±inf, sign of x
 *   - x / x -> 1.0 (forced exact, regardless of reciprocal rounding)
 * @note XLOGY is in0 * ln(in1): NaN for a negative (also negative denormal) or NaN in1, in0 * -inf for +-0 and
 *       positive denormal in1.
 * @note NEXTAFTER / NEXTAFTER_BF16 step in0 one fp32 / bfloat16 ULP toward in1 (in1 when they are equal); a
 *       subnormal result is flushed to zero by the store, and a NaN operand gives NaN.
 *
 * The template parameters follow the BH order, so one Compute API call compiles on every arch;
 * TILE_SHAPE is Quasar-only and comes last.
 *
 * @tparam APPROXIMATION_MODE: unused, preserved to match the BH metal signature
 * @tparam BINOP: selects which binary op to compute
 * @tparam ITERATIONS: number of sfpi rows to process (one face)
 * @tparam is_fp32_dest_acc_en: enables FP32 DEST accumulation (skips bf16 RNE for DIV, ADD, SUB, RSUB). NEXTAFTER
 *         requires it: a 16-bit Dest keeps only the high half of its fp32 step (NEXTAFTER_BF16 is that op).
 * @tparam dst_rounding_mode: bf16 narrowing applied to ADD/SUB/RSUB results (no-op if is_fp32_dest_acc_en).
 *         DIV ignores this and always rounds RNE, to match BH semantics.
 * @tparam TILE_SHAPE: destination tile shape used to calculate operand offsets
 */
template <
    [[maybe_unused]] bool APPROXIMATION_MODE,
    BinaryOp BINOP,
    int ITERATIONS,
    bool is_fp32_dest_acc_en,
    DstRoundingMode dst_rounding_mode = DstRoundingMode::Default,
    trisc::DstTileShape TILE_SHAPE = trisc::DstTileShape::Tile32x32>
inline void calculate_sfpu_binary_face(
    const std::uint32_t dst_index_in0, const std::uint32_t dst_index_in1, const std::uint32_t dst_index_out) {
    static_assert(
        BINOP == BinaryOp::ADD || BINOP == BinaryOp::SUB || BINOP == BinaryOp::RSUB || BINOP == BinaryOp::MUL ||
            BINOP == BinaryOp::DIV || BINOP == BinaryOp::XLOGY || BINOP == BinaryOp::NEXTAFTER ||
            BINOP == BinaryOp::NEXTAFTER_BF16,
        "calculate_sfpu_binary_face only supports ADD, SUB, RSUB, MUL, DIV, XLOGY, NEXTAFTER and NEXTAFTER_BF16");
    static_assert(
        dst_rounding_mode == DstRoundingMode::Default || BINOP == BinaryOp::ADD || BINOP == BinaryOp::SUB ||
            BINOP == BinaryOp::RSUB,
        "NearestEven rounding parameter is currently supported for ADD, SUB and RSUB only");
    static_assert(
        BINOP != BinaryOp::NEXTAFTER || is_fp32_dest_acc_en,
        "NEXTAFTER needs a 32-bit Dest (fp32_dest_acc_en); use NEXTAFTER_BF16 on a 16-bit Dest");
    // ADD/SUB/RSUB narrow to bf16 only under NearestEven on a 16-bit Dest; DIV always does on a 16-bit Dest.
    constexpr bool round_to_bf16_rne = !is_fp32_dest_acc_en && dst_rounding_mode == DstRoundingMode::NearestEven;
    constexpr std::uint32_t dst_tile_size_sfpi = 1U << (trisc::get_dest_tile_size_log2(TILE_SHAPE) - 1);
    constexpr bool round_div_to_bf16 = BINOP == BinaryOp::DIV && !is_fp32_dest_acc_en;
    [[maybe_unused]] constexpr float nan = std::numeric_limits<float>::quiet_NaN();
    [[maybe_unused]] constexpr std::int32_t kInfBits = 0x7F800000;
#pragma GCC unroll 8
    for (int d = 0; d < ITERATIONS; d++) {
        sfpi::vFloat in0 = sfpi::dst_reg[dst_index_in0 * dst_tile_size_sfpi];
        sfpi::vFloat in1 = sfpi::dst_reg[dst_index_in1 * dst_tile_size_sfpi];
        sfpi::vFloat result = 0.0f;

        if constexpr (BINOP == BinaryOp::ADD) {
            result = in0 + in1;
        } else if constexpr (BINOP == BinaryOp::MUL) {
            result = in0 * in1;
        } else if constexpr (BINOP == BinaryOp::SUB) {
            result = in0 - in1;
        } else if constexpr (BINOP == BinaryOp::RSUB) {
            result = in1 - in0;
        } else if constexpr (BINOP == BinaryOp::DIV) {
            constexpr int reciprocal_iterations = 2;  // Two Newton-Raphson iterations
            result = in0 * _sfpu_reciprocal_<reciprocal_iterations>(in1);

            v_if(in1 == 0) {
                v_if(in0 == 0) { result = std::numeric_limits<float>::quiet_NaN(); }
                v_else {
                    result = std::numeric_limits<float>::infinity();
                    result = sfpi::copysgn(result, in0);
                }
                v_endif
            }
            // sfpi's vFloat equality subtracts the operands as integers and tests the
            // difference as sign-magnitude, so it matches x == -x as well as x == x. Take the
            // magnitude from the shortcut and the sign from the quotient, correct for both.
            v_elseif(in0 == in1) { result = sfpi::copysgn(sfpi::vFloat(1.0f), result); }
            v_endif

            if constexpr (round_div_to_bf16) {
                // RNE to match FPU bf16 rounding (Quasar SFPSTORE truncates by default).
                result = sfpi::convert<sfpi::vFloat16b>(result, sfpi::RoundMode::Nearest);
            }
        } else if constexpr (BINOP == BinaryOp::XLOGY) {
            // ln(in1) on the register rather than through Dest, with the log op's body. Its 32-bit Dest
            // polynomial in both Dest modes: sfpu_binary_init does not know the Dest mode, and log_init
            // programs that polynomial's constants. Zero and denormal in1 give -inf. The log stays fp32
            // into the product on a 16-bit Dest too, so only the store truncates here.
            sfpi::vFloat log_in1 =
                calculate_log_body<false /*FAST_APPROX*/, false /*HAS_BASE_SCALING*/, true /*is_fp32_dest_acc_en*/>(
                    in1, 0 /*log_base_scale_factor*/);
            sfpi::vFloat log_product = log_in1 * in0;
            // NaN for a negative in1 and for a NaN in1, as on Blackhole. The log body already returns NaN
            // there, but it flushes a negative denormal to +0 (-inf); this guard reads in1's own sign. The
            // NaN test is on the bit pattern rather than `in1 == nan`, which sfpi lowers to an fp32 compare.
            // Written as the product under the two good conditions rather than NaN under the two bad ones:
            // nested v_ifs are an AND, which the CC does natively, where the OR of the bad conditions would
            // need both of them materialized. Inside the first the sign bit is known clear, so the NaN test
            // needs no magnitude of its own.
            result = nan;
            v_if(in1 >= 0.0f) {
                v_if(sfpi::as<sfpi::vInt>(in1) <= kInfBits) { result = log_product; }
                v_endif;
            }
            v_endif;
        } else if constexpr (BINOP == BinaryOp::NEXTAFTER || BINOP == BinaryOp::NEXTAFTER_BF16) {
            // One ULP at in0's own magnitude is one step of its bit pattern; bfloat16 keeps its mantissa in
            // the top 16 bits of the fp32 register, so one of its ULPs is 0x10000 there.
            constexpr int kUlpStep = (BINOP == BinaryOp::NEXTAFTER_BF16) ? 0x10000 : 1;
            // A float's bits read as sign-magnitude, so SFPCAST to two's complement gives a key that is
            // monotonic in the value: one step of the key is one step toward in1 whatever in0's sign, and
            // the zero crossing (-0 up to +ULP, +0 down to -ULP) falls out of the arithmetic.
            sfpi::vInt key_in0 = sfpi::convert<sfpi::vInt>(sfpi::as<sfpi::vSMag>(in0));
            // The direction is read off the operands rather than off their keys: the difference of two
            // keys of opposite sign overflows int32 (nextafter(-3, 5) alone does), and a NaN operand
            // leaves both compares false, which is the no-step the NaN guard below then overwrites.
            sfpi::vInt step = 0;  // in0 == in1 keeps in0
            v_if(in0 < in1) { step = kUlpStep; }
            v_endif;
            v_if(in1 < in0) { step = -kUlpStep; }
            v_endif;
            result = sfpi::as<sfpi::vFloat>(sfpi::convert<sfpi::vSMag>(key_in0 + step));
            // Only a zero result needs a sign of its own: it keeps in0's, except from a zero in0, where
            // both the step out of zero and nextafter(+0, -0) = -0 take in1's. Every other result already
            // carries in0's sign, so the copy is unconditional. The zero test is on the magnitude, so
            // that -0.0 follows the same path as +0.0.
            sfpi::vFloat mag_in0 = sfpi::abs(in0);
            sfpi::vFloat sign_src = in0;
            v_if(mag_in0 == 0.0f) { sign_src = in1; }
            v_endif;
            result = sfpi::copysgn(result, sign_src);
            // A NaN operand propagates. Both magnitudes are non-negative, so their sum overflows to
            // infinity at worst and is NaN exactly when one of the operands is.
            v_if(sfpi::as<sfpi::vInt>(mag_in0 + sfpi::abs(in1)) > kInfBits) { result = nan; }
            v_endif;
        }

        if constexpr (
            (BINOP == BinaryOp::ADD || BINOP == BinaryOp::SUB || BINOP == BinaryOp::RSUB) && round_to_bf16_rne) {
            result = sfpi::convert<sfpi::vFloat16b>(result, sfpi::RoundMode::Nearest);
        }

        sfpi::dst_reg[dst_index_out * dst_tile_size_sfpi] = result;
        sfpi::dst_reg++;
    }
}

/**
 * @brief LLK caller for binary SFPU operations: ADD, SUB, RSUB, MUL, DIV, XLOGY, NEXTAFTER and NEXTAFTER_BF16, over
 *        the faces selected by @p vector_mode.
 *
 * ADD/SUB/RSUB/MUL with no bf16 narrowing and a whole face of rows (ITERATIONS == 8) record an eight-instruction
 * body (4 loads, 2 ops, 2 stores covering two SFP row pairs) once per call into slots 0..7 and replay it through
 * @ref _llk_math_eltwise_sfpu_replay_faces_; the second SFPSTORE advances Dest through ADDR_MOD_6 (dest.incr = 4),
 * programmed by @ref sfpu_binary_init. DIV, XLOGY, NEXTAFTER,
 * NEXTAFTER_BF16, the NearestEven forms and any other row count run @ref calculate_sfpu_binary_face per face.
 *
 * The template parameters follow the BH order, so one Compute API call compiles on every arch;
 * TILE_SHAPE is Quasar-only and comes last.
 *
 * @tparam APPROXIMATION_MODE: unused, preserved to match the BH metal signature
 * @tparam BINOP: selects which binary op to compute
 * @tparam ITERATIONS: number of sfpi rows per face; the replayed forms need 8 (a whole face)
 * @tparam is_fp32_dest_acc_en: enables FP32 DEST accumulation (skips bf16 RNE for DIV, ADD, SUB, RSUB)
 * @tparam dst_rounding_mode: bf16 narrowing applied to ADD/SUB/RSUB results (no-op if is_fp32_dest_acc_en).
 *         DIV ignores this and always rounds RNE, to match BH semantics.
 * @tparam TILE_SHAPE: destination tile shape used to calculate operand offsets
 * @param vector_mode: faces to process (RC, R, C, or one face)
 */
template <
    [[maybe_unused]] bool APPROXIMATION_MODE,
    BinaryOp BINOP,
    int ITERATIONS,
    bool is_fp32_dest_acc_en,
    DstRoundingMode dst_rounding_mode = DstRoundingMode::Default,
    trisc::DstTileShape TILE_SHAPE = trisc::DstTileShape::Tile32x32>
inline void calculate_sfpu_binary_tile(
    const std::uint32_t dst_index_in0,
    const std::uint32_t dst_index_in1,
    const std::uint32_t dst_index_out,
    const VectorMode vector_mode) {
    static_assert(
        BINOP == BinaryOp::ADD || BINOP == BinaryOp::SUB || BINOP == BinaryOp::RSUB || BINOP == BinaryOp::MUL ||
            BINOP == BinaryOp::DIV || BINOP == BinaryOp::XLOGY || BINOP == BinaryOp::NEXTAFTER ||
            BINOP == BinaryOp::NEXTAFTER_BF16,
        "calculate_sfpu_binary only supports ADD, SUB, RSUB, MUL, DIV, XLOGY, NEXTAFTER and NEXTAFTER_BF16");
    static_assert(
        dst_rounding_mode == DstRoundingMode::Default || BINOP == BinaryOp::ADD || BINOP == BinaryOp::SUB ||
            BINOP == BinaryOp::RSUB,
        "NearestEven rounding parameter is currently supported for ADD, SUB and RSUB only");
    constexpr bool round_to_bf16_rne = !is_fp32_dest_acc_en && dst_rounding_mode == DstRoundingMode::NearestEven;
    // The replayed body walks whole faces; a partial count (the fuser passes iterations // 4) keeps the per-face path.
    if constexpr (
        BINOP == BinaryOp::DIV || BINOP == BinaryOp::XLOGY || BINOP == BinaryOp::NEXTAFTER ||
        BINOP == BinaryOp::NEXTAFTER_BF16 || round_to_bf16_rne ||
        ITERATIONS * ckernel::math::SFP_ROWS != ckernel::FACE_R_DIM) {
        _llk_math_eltwise_sfpu_apply_vector_mode_(
            calculate_sfpu_binary_face<
                APPROXIMATION_MODE,
                BINOP,
                ITERATIONS,
                is_fp32_dest_acc_en,
                dst_rounding_mode,
                TILE_SHAPE>,
            vector_mode,
            dst_index_in0,
            dst_index_in1,
            dst_index_out);
    } else {
        constexpr std::uint32_t tile_stride = 1U << trisc::get_dest_tile_size_log2(TILE_SHAPE);
        // RSUB is SUB with the operands swapped.
        constexpr bool swap_operands = BINOP == BinaryOp::RSUB;
        const std::uint32_t off_a = (swap_operands ? dst_index_in1 : dst_index_in0) * tile_stride;
        const std::uint32_t off_b = (swap_operands ? dst_index_in0 : dst_index_in1) * tile_stride;
        const std::uint32_t off_out = dst_index_out * tile_stride;

        constexpr std::uint32_t ROW_PAIR_STEP = ckernel::math::SFP_ROWS;
        TTI_REPLAY(SFPU_BINARY_REPLAY_START, SFPU_BINARY_REPLAY_LEN, 0 /*last*/, 0 /*set_mutex*/, 0 /*execute_while_loading*/, 1 /*load_mode*/);
        TT_SFPLOAD(p_sfpu::LREG0, p_sfpu::sfpmem::DEFAULT, ADDR_MOD_7, 0 /*done*/, off_a);
        TT_SFPLOAD(p_sfpu::LREG1, p_sfpu::sfpmem::DEFAULT, ADDR_MOD_7, 0 /*done*/, off_b);
        TT_SFPLOAD(p_sfpu::LREG2, p_sfpu::sfpmem::DEFAULT, ADDR_MOD_7, 0 /*done*/, off_a + ROW_PAIR_STEP);
        TT_SFPLOAD(p_sfpu::LREG3, p_sfpu::sfpmem::DEFAULT, ADDR_MOD_7, 0 /*done*/, off_b + ROW_PAIR_STEP);
        if constexpr (BINOP == BinaryOp::MUL) {
            TTI_SFPMUL(p_sfpu::LREG0, p_sfpu::LREG1, p_sfpu::LCONST_0, p_sfpu::LREG0, 0 /*instr_mod1*/);
            TTI_SFPMUL(p_sfpu::LREG2, p_sfpu::LREG3, p_sfpu::LCONST_0, p_sfpu::LREG2, 0 /*instr_mod1*/);
        } else {
            constexpr std::uint32_t add_mod = (BINOP == BinaryOp::ADD) ? 0u : SFPU_BINARY_MOD1_NEGATE_C;
            TTI_SFPADD(p_sfpu::LCONST_1, p_sfpu::LREG0, p_sfpu::LREG1, p_sfpu::LREG0, add_mod);
            TTI_SFPADD(p_sfpu::LCONST_1, p_sfpu::LREG2, p_sfpu::LREG3, p_sfpu::LREG2, add_mod);
        }
        TT_SFPSTORE(p_sfpu::LREG0, p_sfpu::sfpmem::DEFAULT, ADDR_MOD_7, 0 /*done*/, off_out);
        TT_SFPSTORE(p_sfpu::LREG2, p_sfpu::sfpmem::DEFAULT, ADDR_MOD_6, 0 /*done*/, off_out + ROW_PAIR_STEP);

        _llk_math_eltwise_sfpu_replay_faces_<ITERATIONS / 2, SFPU_BINARY_REPLAY_START, SFPU_BINARY_REPLAY_LEN, 2 * ckernel::math::SFP_ROWS>(vector_mode);
    }
}

/**
 * @brief Float binary compare on Dest: y = (x0 OP x1) ? 1.0f : 0.0f, OP one of SfpuType::eq/ne/lt/gt/le/ge.
 *
 * IEEE semantics: -0 and +0 compare equal, a NaN operand makes every ordering and eq false and ne true.
 * Width-agnostic (default sfpmem mode), so it serves a 16-bit and a 32-bit Dest alike.
 *
 * @tparam APPROXIMATION_MODE: unused, preserved to match the BH signature
 * @tparam ITERATIONS: number of sfpi rows to process (one call per face)
 * @tparam OP: the comparison
 * @tparam TILE_SHAPE: destination tile shape used to calculate operand offsets
 */
template <
    [[maybe_unused]] bool APPROXIMATION_MODE,
    int ITERATIONS,
    SfpuType OP,
    trisc::DstTileShape TILE_SHAPE = trisc::DstTileShape::Tile32x32>
inline void calculate_binary_comp_fp32(
    const std::uint32_t dst_index_in0, const std::uint32_t dst_index_in1, const std::uint32_t dst_index_out) {
    static_assert(
        OP == SfpuType::eq || OP == SfpuType::ne || OP == SfpuType::lt || OP == SfpuType::gt || OP == SfpuType::le ||
            OP == SfpuType::ge,
        "calculate_binary_comp_fp32 supports eq, ne, lt, gt, le and ge");
    constexpr std::uint32_t dst_tile_size_sfpi = 1U << (trisc::get_dest_tile_size_log2(TILE_SHAPE) - 1);
    // gt/ge are lt/le with the operands swapped.
    constexpr bool swap_operands = OP == SfpuType::gt || OP == SfpuType::ge;
    const std::uint32_t idx_a = (swap_operands ? dst_index_in1 : dst_index_in0) * dst_tile_size_sfpi;
    const std::uint32_t idx_b = (swap_operands ? dst_index_in0 : dst_index_in1) * dst_tile_size_sfpi;
    const std::uint32_t idx_out = dst_index_out * dst_tile_size_sfpi;
    constexpr std::int32_t kAbsMask = 0x7FFFFFFF;
    constexpr std::int32_t kInfBits = 0x7F800000;
#pragma GCC unroll 8
    for (int d = 0; d < ITERATIONS; d++) {
        const sfpi::vFloat a = sfpi::dst_reg[idx_a];
        const sfpi::vFloat b = sfpi::dst_reg[idx_b];
        const sfpi::vInt mag_a = sfpi::as<sfpi::vInt>(a) & kAbsMask;
        const sfpi::vInt mag_b = sfpi::as<sfpi::vInt>(b) & kAbsMask;
        // Flat v_ifs: the sfpi predication pass does not survive || nested around && in one condition.
        sfpi::vFloat result = 0.0f;
        if constexpr (OP == SfpuType::eq || OP == SfpuType::ne) {
            v_if(a == b) { result = 1.0f; }
            v_endif
        } else if constexpr (OP == SfpuType::lt || OP == SfpuType::gt) {
            v_if(a < b) { result = 1.0f; }
            v_endif
        } else {
            v_if(a <= b) { result = 1.0f; }
            v_endif
        }
        // -0 and +0 are equal: not ordered strictly, equal for eq / le / ge.
        constexpr float both_zero_result = (OP == SfpuType::lt || OP == SfpuType::gt) ? 0.0f : 1.0f;
        v_if(mag_a == 0 && mag_b == 0) { result = both_zero_result; }
        v_endif
        // A NaN operand is neither ordered nor equal; ne inverts after the guard.
        v_if(mag_a > kInfBits) { result = 0.0f; }
        v_endif
        v_if(mag_b > kInfBits) { result = 0.0f; }
        v_endif
        if constexpr (OP == SfpuType::ne) {
            result = 1.0f - result;
        }
        sfpi::dst_reg[idx_out] = result;
        sfpi::dst_reg++;
    }
}

/**
 * @brief Per-face 3-argument wrapper preserved for callers that pass @c calculate_sfpu_binary as a per-face callback.
 */
template <
    [[maybe_unused]] bool APPROXIMATION_MODE,
    BinaryOp BINOP,
    int ITERATIONS,
    bool is_fp32_dest_acc_en,
    DstRoundingMode dst_rounding_mode = DstRoundingMode::Default,
    trisc::DstTileShape TILE_SHAPE = trisc::DstTileShape::Tile32x32>
inline void calculate_sfpu_binary(
    const std::uint32_t dst_index_in0, const std::uint32_t dst_index_in1, const std::uint32_t dst_index_out) {
    calculate_sfpu_binary_face<
        APPROXIMATION_MODE,
        BINOP,
        ITERATIONS,
        is_fp32_dest_acc_en,
        dst_rounding_mode,
        TILE_SHAPE>(dst_index_in0, dst_index_in1, dst_index_out);
}

/**
 * @brief MUL entry point with the BH name and signature, so mul_binary_tile is one call on every arch.
 *
 * @note Signature matches BH, arithmetic does not: on a 16-bit Dest BH rounds to bf16 with software
 *       RNE and forces 0 * x = 0, Quasar truncates and keeps the product (so 0 * inf is NaN here).
 *
 * @tparam BINOP: must be MUL; kept to match the BH signature
 * @param vector_mode: faces to process (RC, R, C, or one face)
 */
template <
    bool APPROXIMATION_MODE,
    BinaryOp BINOP,
    int ITERATIONS,
    bool is_fp32_dest_acc_en,
    trisc::DstTileShape TILE_SHAPE = trisc::DstTileShape::Tile32x32>
inline void calculate_sfpu_binary_mul(
    const std::uint32_t dst_index_in0,
    const std::uint32_t dst_index_in1,
    const std::uint32_t dst_index_out,
    const VectorMode vector_mode) {
    static_assert(BINOP == BinaryOp::MUL, "calculate_sfpu_binary_mul computes MUL only");
    calculate_sfpu_binary_tile<
        APPROXIMATION_MODE,
        BinaryOp::MUL,
        ITERATIONS,
        is_fp32_dest_acc_en,
        DstRoundingMode::Default,
        TILE_SHAPE>(dst_index_in0, dst_index_in1, dst_index_out, vector_mode);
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
    calculate_sfpu_binary_face<
        APPROXIMATION_MODE,
        BinaryOp::DIV,
        ITERATIONS,
        is_fp32_dest_acc_en,
        DstRoundingMode::Default,
        TILE_SHAPE>(dst_index_in0, dst_index_in1, dst_index_out);
}

/**
 * @brief Initialisation hook for binary SFPU kernels.
 * For DIV, programs the Newton-Raphson reciprocal constant; for XLOGY, the 32-bit Dest log constants in
 * vConstFloatPrgm0-2 (log_init); for ADD, SUB, RSUB and MUL, ADDR_MOD_6 for the replayed store of
 * @ref calculate_sfpu_binary; no-op for the other ops.
 *
 * @note ADD, SUB, RSUB and MUL: ADDR_MOD_6 and replay slots 0..7 are shared, so run this init after any other SFPU
 *       init and right before the op.
 *
 * @tparam APPROXIMATION_MODE: forwarded to the op-specific init
 * @tparam BINOP: selects which op's init to run
 */
template <[[maybe_unused]] bool APPROXIMATION_MODE, BinaryOp BINOP>
inline void sfpu_binary_init() {
    if constexpr (BINOP == BinaryOp::DIV) {
        // DIV always runs the Newton-refined _sfpu_reciprocal_<2>, so the Newton constant is
        // needed in every mode, not just the non-approximate one.
        _init_reciprocal_</*APPROXIMATION_MODE=*/false>();
    } else if constexpr (BINOP == BinaryOp::XLOGY) {
        log_init<APPROXIMATION_MODE, false /*FAST_APPROX*/, true /*is_fp32_dest_acc_en*/>();
    } else if constexpr (
        BINOP == BinaryOp::ADD || BINOP == BinaryOp::SUB || BINOP == BinaryOp::RSUB || BINOP == BinaryOp::MUL) {
        addr_mod_t{.srca = {.incr = 0}, .srcb = {.incr = 0}, .dest = {.incr = 2 * ckernel::math::SFP_ROWS}}.set(ADDR_MOD_6);
    }
}

}  // namespace sfpu
}  // namespace ckernel
