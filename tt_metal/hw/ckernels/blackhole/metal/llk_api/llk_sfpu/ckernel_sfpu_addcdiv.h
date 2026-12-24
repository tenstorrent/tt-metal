// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include "ckernel_addrmod.h"
#include "llk_defs.h"
#include "sfpi.h"
#include "sfpu/ckernel_sfpu_converter.h"
#include "ckernel_sfpu_binary.h"
#include "ckernel_sfpu_recip.h"

namespace ckernel::sfpu {

// One row of calculate_addcdiv: result = in0 + (in1 * value) * (1 / in2), not yet stored. The row's store (and,
// for a 16-bit Dest, its rounding) is issued by the next row, or by the caller after the last row.
//
// The reciprocal is sfpu_reciprocal_iter<2>, written out here so that the other instructions of the row can go
// between its SFPMADs. An instruction that reads an SFPMAD result in the very next cycle is held for one cycle;
// one that does not read it uses the cycle. Order of a row:
//
//   load in2 | (16-bit Dest: round the row before) | y = reciprocal estimate | t = in2 * y - 2
//   load in1 | y1 = y * -t - 0 | in1 * value | 2 - in2 * y1
//   t < 0 ? | y = y1 * (2 - in2 * y1) - 0 | end of the condition
//   store the row before | load in0 | in1 * value * y + in0
//
// The first Newton-Raphson step is the helper's, with its -0.0 addend taken from neg_zero. The second one has its
// negation in the first multiply-add instead of the second (P0 is vConstFloatPrgm0 = 2.0):
//   here:   neg_t2 = P0 - in2 * y1;   y = y1 * neg_t2 + neg_zero
//   helper: t = x * y1 - P0;          y = y1 * -t - 0.0f
// Both give the same bits. SFPMAD rounds the magnitude of its sum once, to nearest even, so negating the product
// and the addend negates the result exactly unless the sum is exactly zero. In the lanes where t < 0, in2 * y is
// in [0, 2), so in2 * y1 = in2 * y * (2 - in2 * y) is at most 1 up to rounding and never 2: the sum is not zero
// there, and the other lanes do not take y from this step. sfpi 8.7.0 emits the helper's second step as the same
// two SFPMADs (negated VA in the first, no negation in the second).
// `P0 - in2 * y1`, the first SFPMAD of the second Newton-Raphson step, runs for every lane in this copy, ahead of
// the t < 0 check; sfpu_reciprocal_iter issues its `x * y1 - P0` under the condition. Only the SFPMAD behind it,
// which writes y, is under the condition here. The first one writes a temporary that nothing else reads, so
// issuing it for every lane changes no result and lets `in1 * value` separate it from y1.
// The store steps Dest to this row through ADDR_MOD_6 (dest += 2), which replaces the dst_reg++ of each row; in2
// and in1 are loaded before it, from one row ahead.
// neg_zero is the -0.0 addend of the Newton-Raphson steps. FIRST_ROW loads it, behind the first SFPMAD, and it
// stays in its LREG for the whole call.
template <bool is_fp32_dest_acc_en, bool FIRST_ROW>
sfpi_inline void _addcdiv_row_(
    const uint off_in0,
    const uint off_in1,
    const uint off_in2,
    const uint off_out,
    sfpi::vFloat& result,
    const sfpi::vFloat& value_float,
    sfpi::vFloat& neg_zero) {
    constexpr uint ahead = FIRST_ROW ? 0 : 1;

    const sfpi::vFloat in2 = sfpi::dst_reg[off_in2 + ahead];
    if constexpr (!FIRST_ROW && !is_fp32_dest_acc_en) {
        result = float32_to_bf16_rne(result);
    }
    sfpi::vFloat y = sfpi::approx_recip(in2);
    // See sfpu_reciprocal_iter for the negated t and the t < 0 check (t is NaN for in2 = 0 or in2 = inf).
    const sfpi::vFloat t = in2 * y - sfpi::vConstFloatPrgm0;
    const sfpi::vFloat in1 = sfpi::dst_reg[off_in1 + ahead];
    if constexpr (FIRST_ROW) {
        neg_zero = -0.0f;
    }
    const sfpi::vFloat y1 = y * -t + neg_zero;
    const sfpi::vFloat scaled = in1 * value_float;
    const sfpi::vFloat neg_t2 = sfpi::vConstFloatPrgm0 - in2 * y1;
    v_if(t < 0) { y = y1 * neg_t2 + neg_zero; }
    v_endif;
    if constexpr (!FIRST_ROW) {
        sfpi::dst_reg[off_out].mode(ADDR_MOD_6) = result;
    }
    const sfpi::vFloat in0 = sfpi::dst_reg[off_in0];
    result = scaled * y + in0;
}

template <bool APPROXIMATION_MODE, bool is_fp32_dest_acc_en, DataFormat data_format, int ITERATIONS>
inline void calculate_addcdiv(
    const uint dst_index_in0,  // input_a
    const uint dst_index_in1,  // input_b
    const uint dst_index_in2,  // input_c
    const uint dst_index_out,  // output
    const uint value) {        // scalar value to multiply with input_b
    static_assert(
        data_format == DataFormat::Float32 || data_format == DataFormat::Float16_b,
        "Unsupported data format for calculate_addcdiv(). Supported data formats are: Float32, Float16_b");
    static_assert(ITERATIONS >= 1, "calculate_addcdiv() handles the first row and the last store outside the loop");

    // size of each tile in Dest is 64/SFP_DESTREG_STRIDE = 32 rows when using sfpi to load/store
    constexpr uint dst_tile_size_sfpi = 32;
    const uint off_in0 = dst_index_in0 * dst_tile_size_sfpi;
    const uint off_in1 = dst_index_in1 * dst_tile_size_sfpi;
    const uint off_in2 = dst_index_in2 * dst_tile_size_sfpi;
    const uint off_out = dst_index_out * dst_tile_size_sfpi;
    const sfpi::vFloat value_float = Converter::as_float(value);

    // Rows are rotated by one store: row d's result is stored while row d + 1 is computed, and the last row's
    // result after the loop.
    sfpi::vFloat result;
    sfpi::vFloat neg_zero;
    _addcdiv_row_<is_fp32_dest_acc_en, true /*FIRST_ROW*/>(
        off_in0, off_in1, off_in2, off_out, result, value_float, neg_zero);
#pragma GCC unroll 8
    for (int d = 1; d < ITERATIONS; d++) {
        _addcdiv_row_<is_fp32_dest_acc_en, false /*FIRST_ROW*/>(
            off_in0, off_in1, off_in2, off_out, result, value_float, neg_zero);
    }
    if constexpr (!is_fp32_dest_acc_en) {
        result = float32_to_bf16_rne(result);
    }
    sfpi::dst_reg[off_out].mode(ADDR_MOD_6) = result;
}

template <bool APPROXIMATION_MODE>
void init_addcdiv() {
    // The body runs the steps of sfpu_reciprocal_iter<2> in every mode, so program its 2.0 constant in every mode:
    // sfpu_reciprocal_init<true> leaves vConstFloatPrgm0 to whichever init ran before.
    sfpu_reciprocal_init<false /*APPROXIMATE*/>();
}

}  // namespace ckernel::sfpu
