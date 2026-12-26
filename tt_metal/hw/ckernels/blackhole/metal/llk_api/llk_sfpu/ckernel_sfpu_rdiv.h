// SPDX-FileCopyrightText: © 2025 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include "ckernel.h"
#include "ckernel_addrmod.h"
#include "ckernel_defs.h"
#include "ckernel_sfpu_recip.h"
#include "cmath_common.h"
#include "ckernel_sfpu_rounding_ops.h"

namespace ckernel {
namespace sfpu {

// One row of calculate_rdiv without a rounding mode. It computes value / x for one row and leaves it in `result`;
// the row's store is issued by the next row, or by the caller after the last row.
//
// The reciprocal is sfpu_reciprocal_iter<0>, <2> (fp32 Dest) or <1> (16-bit Dest), written out here with the same
// instructions in the same order, so that another instruction can go right behind its first SFPMAD. An instruction
// that reads an SFPMAD result in the very next cycle is held for one cycle; one that does not read it uses the
// cycle:
//   - FIRST_ROW: the load of neg_zero, the -0.0 addend of the Newton-Raphson steps, which then stays in its
//     LREG for the whole call instead of being loaded for every step;
//   - the other rows: the store of the row before. It steps Dest to this row through ADDR_MOD_6 (dest += 2),
//     which replaces the dst_reg++ of each row, so this row is loaded from dst_reg[1].
template <bool APPROXIMATION_MODE, bool is_fp32_dest_acc_en, bool FIRST_ROW>
sfpi_inline void _rdiv_row_(sfpi::vFloat& result, const sfpi::vFloat& val, sfpi::vFloat& neg_zero) {
    const sfpi::vFloat x = sfpi::dst_reg[FIRST_ROW ? 0 : 1];
    sfpi::vFloat y = sfpi::approx_recip(x);

    if constexpr (APPROXIMATION_MODE) {
        if constexpr (!FIRST_ROW) {
            sfpi::dst_reg[0].mode(ADDR_MOD_6) = result;
        }
    } else {
        // See sfpu_reciprocal_iter for the negated t and the t < 0 check (t is NaN for x = 0 or x = inf).
        sfpi::vFloat t = x * y - sfpi::vConstFloatPrgm0;
        if constexpr (FIRST_ROW) {
            neg_zero = -0.0f;
        } else {
            sfpi::dst_reg[0].mode(ADDR_MOD_6) = result;
        }
        if constexpr (is_fp32_dest_acc_en) {
            const sfpi::vFloat y1 = y * -t + neg_zero;
            v_if(t < 0) {
                t = x * y1 - sfpi::vConstFloatPrgm0;
                y = y1 * -t + neg_zero;
            }
            v_endif;
        } else {
            v_if(t < 0) { y = y * -t + neg_zero; }
            v_endif;
            y = sfpi::convert<sfpi::vFloat16b>(y, sfpi::RoundMode::Nearest);
        }
    }

    result = y * val;
}

template <bool APPROXIMATION_MODE, bool is_fp32_dest_acc_en, RoundingMode rounding_mode, int ITERATIONS>
inline void calculate_rdiv(const uint value) {
    sfpi::vFloat val = Converter::as_float(value);
    if constexpr (rounding_mode == RoundingMode::None) {
        // Rows are rotated by one store: row d's result is stored while row d + 1 is computed, and the last
        // row's result after the loop.
        sfpi::vFloat result;
        sfpi::vFloat neg_zero;
        _rdiv_row_<APPROXIMATION_MODE, is_fp32_dest_acc_en, true>(result, val, neg_zero);
#pragma GCC unroll 8
        for (int d = 1; d < ITERATIONS; d++) {
            _rdiv_row_<APPROXIMATION_MODE, is_fp32_dest_acc_en, false>(result, val, neg_zero);
        }
        sfpi::dst_reg[0].mode(ADDR_MOD_6) = result;
    } else {
#pragma GCC unroll 8
        for (int d = 0; d < ITERATIONS; d++) {
            sfpi::vFloat in = sfpi::dst_reg[0];
            sfpi::vFloat recip;
            if constexpr (APPROXIMATION_MODE) {
                recip = sfpu_reciprocal_iter<0>(in);
            } else {
                if constexpr (is_fp32_dest_acc_en) {
                    recip = sfpu_reciprocal_iter<2>(in);
                } else {
                    recip = sfpu_reciprocal_iter<1>(in);
                    recip = sfpi::convert<sfpi::vFloat16b>(recip, sfpi::RoundMode::Nearest);
                }
            }
            sfpi::vFloat result = recip * val;

            if constexpr (rounding_mode == RoundingMode::Trunc) {
                result = _trunc_body_(result);
            } else {
                result = _floor_body_(result);
            }
            sfpi::dst_reg[0] = result;
            sfpi::dst_reg++;
        }
    }
}

template <bool APPROXIMATION_MODE>
void rdiv_init() {
    math::reset_counters(p_setrwc::SET_ABD_F);
    sfpu_reciprocal_init<APPROXIMATION_MODE>();
}

}  // namespace sfpu
}  // namespace ckernel
