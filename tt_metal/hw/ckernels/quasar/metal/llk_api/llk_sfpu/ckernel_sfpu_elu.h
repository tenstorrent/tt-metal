// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <cstdint>

#include "cmath_common.h"
#include "ckernel_sfpu_converter.h"
#include "ckernel_sfpu_expm1_cw.h"

namespace ckernel::sfpu {

inline void elu_init() { math::_reset_counters_<p_setrwc::SET_ABD_F>(); }

// The slope the generated elu kernel is fitted for, as FP32 bits; any other slope runs the stock kernel.
inline constexpr std::uint32_t elu_bf16_slope_bits = 0x3f800000u;
// Whether BF16 DEST runs the generated elu kernel as one call over the whole tile.
inline constexpr bool elu_bf16_whole_tile = false;

// Dest row ROW = x for x >= 0, else alpha * (t * p + tm1) (rounded to bf16 for bf16 Dest). The last
// SFPMAD runs only on the x < 0 lanes and writes x's register, so the select needs no move.
template <bool is_fp32_dest_acc_en, bool UNIT_SLOPE, int ROW>
sfpi_inline void elu_finish(sfpi::vFloat alpha, sfpi::vFloat t, sfpi::vFloat p, sfpi::vFloat tm1) {
    sfpi::vFloat x = sfpi::dst_reg[ROW];
    v_if(x < 0.0f) {
        if constexpr (UNIT_SLOPE) {
            x = expm1_cw_finish(t, p, tm1);
        } else {
            x = alpha * expm1_cw_finish(t, p, tm1);
        }
    }
    v_endif;
    if constexpr (!is_fp32_dest_acc_en) {
        x = sfpi::convert<sfpi::vFloat16b>(x, sfpi::RoundMode::Nearest);
    }
    sfpi::dst_reg[ROW] = x;
}

// elu of Dest row 0, and of row 1 too when TWO.
template <bool is_fp32_dest_acc_en, bool TWO, bool UNIT_SLOPE>
sfpi_inline void elu_rows(sfpi::vFloat inv_ln2, sfpi::vFloat alpha) {
    sfpi::vFloat x0 = sfpi::dst_reg[0];
    sfpi::vFloat x1 = 0.0f, t0, t1 = 0.0f, p0, p1 = 0.0f;
    if constexpr (TWO) {
        x1 = sfpi::dst_reg[1];
    }
    expm1_cw_clamp<TWO>(x0, x1);
    expm1_cw_rows<TWO>(inv_ln2, x0, x1, t0, t1, p0, p1);
    elu_finish<is_fp32_dest_acc_en, UNIT_SLOPE, 0 /*ROW*/>(alpha, t0, p0, x0);
    if constexpr (TWO) {
        elu_finish<is_fp32_dest_acc_en, UNIT_SLOPE, 1 /*ROW*/>(alpha, t1, p1, x1);
    }
}

template <bool is_fp32_dest_acc_en, bool UNIT_SLOPE, int ITERATIONS>
sfpi_inline void elu_loop(sfpi::vFloat alpha) {
    // 1/ln2 stays in an LReg when alpha needs none.
    const sfpi::vFloat inv_ln2 = CW_INV_LN2;
    constexpr bool TWO = EXPM1_CW_ROWS == 2;
    for (int d = 0; d < ITERATIONS / EXPM1_CW_ROWS; d++) {
        elu_rows<is_fp32_dest_acc_en, TWO, UNIT_SLOPE>(UNIT_SLOPE ? inv_ln2 : sfpi::vFloat(CW_INV_LN2), alpha);
        sfpi::dst_reg += EXPM1_CW_ROWS;
    }
    if constexpr (ITERATIONS % EXPM1_CW_ROWS) {
        elu_rows<is_fp32_dest_acc_en, false /*TWO*/, UNIT_SLOPE>(inv_ln2, alpha);
        sfpi::dst_reg++;
    }
}

template <bool APPROXIMATION_MODE, bool is_fp32_dest_acc_en, int ITERATIONS = 8>
inline void calculate_elu(uint slope) {
    // slope 1 (the default) skips the alpha multiply.
    if (slope == 0x3f800000u) {
        elu_loop<is_fp32_dest_acc_en, true /*UNIT_SLOPE*/, ITERATIONS>(1.0f /*alpha*/);
    } else {
        elu_loop<is_fp32_dest_acc_en, false /*UNIT_SLOPE*/, ITERATIONS>(Converter::as_float(slope));
    }
}

}  // namespace ckernel::sfpu
