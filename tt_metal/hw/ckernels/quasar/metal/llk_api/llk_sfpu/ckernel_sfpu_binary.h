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
#include "ckernel_sfpu_dest.h"
#include "ckernel_sfpu_log.h"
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


constexpr std::uint32_t SFPU_BINARY_MOD1_NEGATE_C = 0x2;

/// Replay slots 0..15 hold the recorded 4-row tile body (8 SFPLOAD, 4 op, 4 SFPSTORE); the INCRWC is issued after each replay.
constexpr std::uint32_t SFPU_BINARY_TILE_REPLAY_SLOT = 0;
constexpr std::uint32_t SFPU_BINARY_TILE_REPLAY_LEN = 16;
// The HiFi phase-major eltwise binary schedule records its phase 0 at slot 16 (broadcast_replay_base<2 * 8 - 1>()) on a 32x32 tile.
static_assert(
    SFPU_BINARY_TILE_REPLAY_SLOT + SFPU_BINARY_TILE_REPLAY_LEN <= 16,
    "the tile replay body must stay below the HiFi phase-major replay slots");

/// Explicit Dest format per float layout, so a replay loads and stores the same format DestLoop would.
template <sfpi::DataLayout LAYOUT>
constexpr std::uint32_t sfpu_binary_sfpmem_mode() {
    if constexpr (LAYOUT == sfpi::DataLayout::F32) {
        return p_sfpu::sfpmem::FP32;
    } else if constexpr (LAYOUT == sfpi::DataLayout::F16b) {
        return p_sfpu::sfpmem::FP16B;
    } else if constexpr (LAYOUT == sfpi::DataLayout::F16a) {
        return p_sfpu::sfpmem::FP16A;
    } else {
        return p_sfpu::sfpmem::DEFAULT;
    }
}

template <BinaryOp BINOP, std::uint32_t LREG_A, std::uint32_t LREG_B>
sfpi_inline void emit_sfpu_binary_single_op() {
    if constexpr (BINOP == BinaryOp::ADD) {
        TTI_SFPADD(p_sfpu::LCONST_1, LREG_A, LREG_B, LREG_A, 0 /*instr_mod1*/);
    } else if constexpr (BINOP == BinaryOp::SUB) {
        TTI_SFPADD(p_sfpu::LCONST_1, LREG_A, LREG_B, LREG_A, SFPU_BINARY_MOD1_NEGATE_C);
    } else if constexpr (BINOP == BinaryOp::RSUB) {
        TTI_SFPADD(p_sfpu::LCONST_1, LREG_B, LREG_A, LREG_A, SFPU_BINARY_MOD1_NEGATE_C);
    } else {
        static_assert(BINOP == BinaryOp::MUL, "emit_sfpu_binary_single_op supports ADD, SUB, RSUB, MUL");
        TTI_SFPMUL(LREG_A, LREG_B, p_sfpu::LCONST_0, LREG_A, 0 /*instr_mod1*/);
    }
}

/**
 * @brief Once-per-tile 4-row Replay for single-instruction float binary ops (ADD, SUB, RSUB, MUL).
 *
 * Records 16 Tensix instructions into replay slots 0..15 once per tile (8 SFPLOAD + 4 SFPADD/SFPMUL + 4 SFPSTORE).
 * A single INCRWC(dst += 4 * SFP_ROWS) follows each replay, outside the recorded body. Interleaving 4 rows leaves
 * a gap between every load->op and op->store, with zero ADDR_MOD modifications.
 *
 * Records replay slots 0..15 on every call, so an op that records into those slots at init time must be
 * re-initialised after this one. Only ITERATIONS == 8 is supported.
 *
 * VectorMode: RC runs all 4 faces, R faces 0 and 1, C faces 0 and 2, any other mode face 0 only.
 *
 * @tparam BINOP: ADD, SUB, RSUB or MUL
 * @tparam LAYOUT: Dest layout; selects the explicit SFPLOAD/SFPSTORE format (Default uses the implied format)
 * @tparam ITERATIONS: SFPU passes per face; must be 8
 * @tparam TILE_SHAPE: destination tile shape used to calculate operand offsets
 */
template <
    BinaryOp BINOP,
    sfpi::DataLayout LAYOUT = sfpi::DataLayout::Default,
    int ITERATIONS = SFPU_ITERATIONS,
    trisc::DstTileShape TILE_SHAPE = trisc::DstTileShape::Tile32x32>
inline void calculate_sfpu_binary_tile_replay(
    const std::uint32_t dst_index_in0,
    const std::uint32_t dst_index_in1,
    const std::uint32_t dst_index_out,
    const VectorMode vector_mode = VectorMode::RC) {
    static_assert(ITERATIONS == 8, "calculate_sfpu_binary_tile_replay expects 8 SFP row pairs per face");
    constexpr std::uint32_t SFPMEM_MODE = sfpu_binary_sfpmem_mode<LAYOUT>();
    constexpr std::uint32_t tile_stride = 1U << trisc::get_dest_tile_size_log2(TILE_SHAPE);
    const std::uint32_t in0 = dst_index_in0 * tile_stride;
    const std::uint32_t in1 = dst_index_in1 * tile_stride;
    const std::uint32_t out = dst_index_out * tile_stride;
    constexpr std::uint32_t S = ckernel::math::SFP_ROWS;

    _llk_math_eltwise_sfpu_start_<TILE_SHAPE>(0);
    TTI_REPLAY(SFPU_BINARY_TILE_REPLAY_SLOT, SFPU_BINARY_TILE_REPLAY_LEN, 0, 0, 0 /*execute_while_loading*/, 1 /*load_mode*/);
    TT_SFPLOAD(p_sfpu::LREG0, SFPMEM_MODE, ADDR_MOD_7, 0 /*done*/, in0);
    TT_SFPLOAD(p_sfpu::LREG1, SFPMEM_MODE, ADDR_MOD_7, 0 /*done*/, in1);
    TT_SFPLOAD(p_sfpu::LREG2, SFPMEM_MODE, ADDR_MOD_7, 0 /*done*/, in0 + S);
    TT_SFPLOAD(p_sfpu::LREG3, SFPMEM_MODE, ADDR_MOD_7, 0 /*done*/, in1 + S);
    TT_SFPLOAD(p_sfpu::LREG4, SFPMEM_MODE, ADDR_MOD_7, 0 /*done*/, in0 + 2 * S);
    TT_SFPLOAD(p_sfpu::LREG5, SFPMEM_MODE, ADDR_MOD_7, 0 /*done*/, in1 + 2 * S);
    TT_SFPLOAD(p_sfpu::LREG6, SFPMEM_MODE, ADDR_MOD_7, 0 /*done*/, in0 + 3 * S);
    TT_SFPLOAD(p_sfpu::LREG7, SFPMEM_MODE, ADDR_MOD_7, 0 /*done*/, in1 + 3 * S);
    emit_sfpu_binary_single_op<BINOP, p_sfpu::LREG0, p_sfpu::LREG1>();
    emit_sfpu_binary_single_op<BINOP, p_sfpu::LREG2, p_sfpu::LREG3>();
    emit_sfpu_binary_single_op<BINOP, p_sfpu::LREG4, p_sfpu::LREG5>();
    emit_sfpu_binary_single_op<BINOP, p_sfpu::LREG6, p_sfpu::LREG7>();
    TT_SFPSTORE(p_sfpu::LREG0, SFPMEM_MODE, ADDR_MOD_7, 0 /*done*/, out);
    TT_SFPSTORE(p_sfpu::LREG2, SFPMEM_MODE, ADDR_MOD_7, 0 /*done*/, out + S);
    TT_SFPSTORE(p_sfpu::LREG4, SFPMEM_MODE, ADDR_MOD_7, 0 /*done*/, out + 2 * S);
    TT_SFPSTORE(p_sfpu::LREG6, SFPMEM_MODE, ADDR_MOD_7, 0 /*done*/, out + 3 * S);
    _llk_math_eltwise_sfpu_replay_incr_faces_<
        ITERATIONS / 4,
        SFPU_BINARY_TILE_REPLAY_SLOT,
        SFPU_BINARY_TILE_REPLAY_LEN,
        4 * S>(vector_mode);
    _llk_math_eltwise_sfpu_done_();
}

// True when calculate_sfpu_binary_two_row can serve the call: a single-instruction op with no
// bf16 rounding after it, over an even row count. An odd ITERATIONS takes the one-row body
// instead; every caller passes 8 rows per face.
template <BinaryOp BINOP, bool bf16_rounding, int ITERATIONS>
inline constexpr bool use_two_row_binary =
    (BINOP == BinaryOp::ADD || BINOP == BinaryOp::SUB || BINOP == BinaryOp::MUL) && !bf16_rounding &&
    ITERATIONS % 2 == 0;

/**
 * @brief ADD/SUB/MUL over two Dest rows per iteration.
 *
 * A row that takes no bf16 rounding is load, load, op, store, and the SFPU stalls on the
 * op -> store dependency on every row. Two rows per iteration, the pattern ckernel_sfpu_addcmul.h
 * uses, let the second row's op fill that stall: SFPLOAD x4, op x2, SFPSTORE x2 and one TTINCRWC
 * per two rows. Identical instructions on identical operands, only the issue order changes, so
 * the results are bit-identical to the one-row body.
 *
 * @tparam BINOP: ADD, SUB or MUL
 * @tparam ITERATIONS: number of sfpi rows to process (even)
 * @tparam TILE_SHAPE: destination tile shape used to calculate operand offsets
 */
template <BinaryOp BINOP, int ITERATIONS, trisc::DstTileShape TILE_SHAPE>
inline void calculate_sfpu_binary_two_row(
    const std::uint32_t dst_index_in0, const std::uint32_t dst_index_in1, const std::uint32_t dst_index_out) {
    static_assert(
        use_two_row_binary<BINOP, false /*bf16_rounding*/, ITERATIONS>,
        "two rows per iteration: ADD/SUB/MUL over an even row count");
    constexpr std::uint32_t dst_tile_size_sfpi = 1U << (trisc::get_dest_tile_size_log2(TILE_SHAPE) - 1);
    const std::uint32_t off_in0 = dst_index_in0 * dst_tile_size_sfpi;
    const std::uint32_t off_in1 = dst_index_in1 * dst_tile_size_sfpi;
    const std::uint32_t off_out = dst_index_out * dst_tile_size_sfpi;

#pragma GCC unroll 8
    for (int d = 0; d < ITERATIONS; d += 2) {
        sfpi::vFloat a_in0 = sfpi::dst_reg[off_in0];
        sfpi::vFloat a_in1 = sfpi::dst_reg[off_in1];
        sfpi::vFloat b_in0 = sfpi::dst_reg[off_in0 + 1];
        sfpi::vFloat b_in1 = sfpi::dst_reg[off_in1 + 1];
        sfpi::vFloat a_res;
        sfpi::vFloat b_res;
        if constexpr (BINOP == BinaryOp::ADD) {
            a_res = a_in0 + a_in1;
            b_res = b_in0 + b_in1;
        } else if constexpr (BINOP == BinaryOp::SUB) {
            a_res = a_in0 - a_in1;
            b_res = b_in0 - b_in1;
        } else {
            a_res = a_in0 * a_in1;
            b_res = b_in0 * b_in1;
        }
        sfpi::dst_reg[off_out] = a_res;
        sfpi::dst_reg[off_out + 1] = b_res;
        sfpi::dst_reg += 2;
    }
}

/**
 * @brief LLK caller for binary SFPU operations: ADD, SUB, RSUB, MUL, DIV, XLOGY, NEXTAFTER and NEXTAFTER_BF16.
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
 * @tparam ITERATIONS: number of sfpi rows to process (one call per face)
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
inline void calculate_sfpu_binary(
    const std::uint32_t dst_index_in0, const std::uint32_t dst_index_in1, const std::uint32_t dst_index_out) {
    static_assert(
        BINOP == BinaryOp::ADD || BINOP == BinaryOp::SUB || BINOP == BinaryOp::RSUB || BINOP == BinaryOp::MUL ||
            BINOP == BinaryOp::DIV || BINOP == BinaryOp::XLOGY || BINOP == BinaryOp::NEXTAFTER ||
            BINOP == BinaryOp::NEXTAFTER_BF16,
        "calculate_sfpu_binary only supports ADD, SUB, RSUB, MUL, DIV, XLOGY, NEXTAFTER and NEXTAFTER_BF16");
    static_assert(
        dst_rounding_mode == DstRoundingMode::Default || BINOP == BinaryOp::ADD || BINOP == BinaryOp::SUB ||
            BINOP == BinaryOp::RSUB,
        "NearestEven rounding parameter is currently supported for ADD, SUB and RSUB only");
    static_assert(
        BINOP != BinaryOp::NEXTAFTER || is_fp32_dest_acc_en,
        "NEXTAFTER needs a 32-bit Dest (fp32_dest_acc_en); use NEXTAFTER_BF16 on a 16-bit Dest");
    // ADD/SUB/RSUB narrow to bf16 only under NearestEven on a 16-bit Dest; MUL never does
    // (no narrowing), DIV always does on a 16-bit Dest and is excluded by use_two_row_binary.
    constexpr bool round_to_bf16_rne = !is_fp32_dest_acc_en && dst_rounding_mode == DstRoundingMode::NearestEven;
    if constexpr (BINOP == BinaryOp::ADD && !round_to_bf16_rne) {
        // Through the op type, with the implied (Default) format; it walks two rows per iteration itself.
        SfpuDestOp<AddFloatMath<>, sfpi::DataLayout::Default, ITERATIONS, TILE_SHAPE>::calculate(
            dst_index_in0, dst_index_in1, dst_index_out);
        return;
    }
    if constexpr (use_two_row_binary<BINOP, round_to_bf16_rne, ITERATIONS>) {
        calculate_sfpu_binary_two_row<BINOP, ITERATIONS, TILE_SHAPE>(dst_index_in0, dst_index_in1, dst_index_out);
        return;
    }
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
 * @brief MUL entry point with the BH name and signature, kept so the Quasar BH-named entry point stays available (Quasar mul_binary_tile calls SfpuDestOp directly).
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

/**
 * @brief Initialisation hook for binary SFPU kernels.
 * For DIV, programs the Newton-Raphson reciprocal constant; for XLOGY, the 32-bit Dest log constants in
 * vConstFloatPrgm0-2 (log_init); no-op for the other ops.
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
    }
}


template <sfpi::DataLayout LAYOUT, trisc::DstTileShape TILE_SHAPE>
struct SfpuDestOp<AddFloatMath<false>, LAYOUT, SFPU_ITERATIONS, TILE_SHAPE>
    : SfpuDestOpBase<SfpuDestOp<AddFloatMath<false>, LAYOUT, SFPU_ITERATIONS, TILE_SHAPE>, 2 /*ARITY*/> {
    static constexpr trisc::DstTileShape tile_shape = TILE_SHAPE;
    static void calculate(
        const std::uint32_t dst_index_in0, const std::uint32_t dst_index_in1, const std::uint32_t dst_index_out) {
        detail::DestLoop<2, AddFloatMath<false>, LAYOUT, LAYOUT, SFPU_ITERATIONS, TILE_SHAPE>::calculate(
            dst_index_in0, dst_index_in1, dst_index_out);
    }
    template <DstSync DST_SYNC, bool DST_ACCUM>
    static void run(
        const std::uint32_t dst_index_in0,
        const std::uint32_t dst_index_in1,
        const std::uint32_t dst_index_out,
        const VectorMode vector_mode = VectorMode::RC) {
        _sfpu_binary_check_<DST_SYNC, DST_ACCUM, TILE_SHAPE>(dst_index_in0, dst_index_in1, dst_index_out, vector_mode);
        if (vector_mode == VectorMode::None) {
            _llk_math_eltwise_binary_sfpu_params_<TILE_SHAPE>(
                calculate, dst_index_in0, dst_index_in1, dst_index_out, vector_mode);
        } else {
            calculate_sfpu_binary_tile_replay<BinaryOp::ADD, LAYOUT, SFPU_ITERATIONS, TILE_SHAPE>(
                dst_index_in0, dst_index_in1, dst_index_out, vector_mode);
        }
    }
};

template <BinaryOp BINOP, sfpi::DataLayout LAYOUT, trisc::DstTileShape TILE_SHAPE>
struct SfpuDestOp<BinaryFloatMath<BINOP>, LAYOUT, SFPU_ITERATIONS, TILE_SHAPE>
    : SfpuDestOpBase<SfpuDestOp<BinaryFloatMath<BINOP>, LAYOUT, SFPU_ITERATIONS, TILE_SHAPE>, 2 /*ARITY*/> {
    static constexpr trisc::DstTileShape tile_shape = TILE_SHAPE;
    static void calculate(
        const std::uint32_t dst_index_in0, const std::uint32_t dst_index_in1, const std::uint32_t dst_index_out) {
        detail::DestLoop<2, BinaryFloatMath<BINOP>, LAYOUT, LAYOUT, SFPU_ITERATIONS, TILE_SHAPE>::calculate(
            dst_index_in0, dst_index_in1, dst_index_out);
    }
    template <DstSync DST_SYNC, bool DST_ACCUM>
    static void run(
        const std::uint32_t dst_index_in0,
        const std::uint32_t dst_index_in1,
        const std::uint32_t dst_index_out,
        const VectorMode vector_mode = VectorMode::RC) {
        _sfpu_binary_check_<DST_SYNC, DST_ACCUM, TILE_SHAPE>(dst_index_in0, dst_index_in1, dst_index_out, vector_mode);
        if (vector_mode == VectorMode::None) {
            _llk_math_eltwise_binary_sfpu_params_<TILE_SHAPE>(
                calculate, dst_index_in0, dst_index_in1, dst_index_out, vector_mode);
        } else {
            calculate_sfpu_binary_tile_replay<BINOP, LAYOUT, SFPU_ITERATIONS, TILE_SHAPE>(
                dst_index_in0, dst_index_in1, dst_index_out, vector_mode);
        }
    }
};

}  // namespace sfpu
}  // namespace ckernel
