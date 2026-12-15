// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <cstdint>

#include "cmath_common.h"
#include "ckernel_sfpu_converter.h"
#include "ckernel_sfpu_expm1_cw.h"

namespace ckernel::sfpu {

inline void celu_init() { math::_reset_counters_<p_setrwc::SET_ABD_F>(); }

// celu(x) = x for x>=0, alpha*(exp(x/alpha)-1) for x<0

// Dest row ROW = x for x >= 0, else alpha * (t * p + tm1) (rounded to bf16 for bf16 Dest). The last
// SFPMADs run only on the x < 0 lanes and write x's register, so the select needs no move.
template <bool is_fp32_dest_acc_en, int ROW>
sfpi_inline void celu_finish(sfpi::vFloat alpha, sfpi::vFloat t, sfpi::vFloat p, sfpi::vFloat tm1) {
    sfpi::vFloat x = sfpi::dst_reg[ROW];
    v_if(x < 0.0f) { x = alpha * expm1_cw_finish(t, p, tm1); }
    v_endif;
    if constexpr (!is_fp32_dest_acc_en) {
        x = sfpi::convert<sfpi::vFloat16b>(x, sfpi::RoundMode::Nearest);
    }
    sfpi::dst_reg[ROW] = x;
}

// celu of Dest row 0, and of row 1 too when TWO.
template <bool is_fp32_dest_acc_en, bool TWO>
sfpi_inline void celu_rows(sfpi::vFloat alpha, float alpha_recip) {
    sfpi::vFloat x0 = sfpi::dst_reg[0];
    sfpi::vFloat x1 = 0.0f, t0, t1 = 0.0f, p0, p1 = 0.0f;
    if constexpr (TWO) {
        x1 = sfpi::dst_reg[1];
    }
    {
        const sfpi::vFloat r = alpha_recip;
        x0 = r * x0;
        if constexpr (TWO) {
            x1 = r * x1;
        }
    }
    expm1_cw_clamp<TWO>(x0, x1);
    expm1_cw_rows<TWO>(CW_INV_LN2, x0, x1, t0, t1, p0, p1);
    celu_finish<is_fp32_dest_acc_en, 0 /*ROW*/>(alpha, t0, p0, x0);
    if constexpr (TWO) {
        celu_finish<is_fp32_dest_acc_en, 1 /*ROW*/>(alpha, t1, p1, x1);
    }
}

template <bool APPROXIMATION_MODE, bool is_fp32_dest_acc_en, int ITERATIONS = 8>
inline void calculate_celu(std::uint32_t param0, std::uint32_t param1) {
    // alpha_recip is rebuilt with SFPLOADI once a pass: in an LReg too it would not leave room for two rows.
    const sfpi::vFloat alpha = Converter::as_float(param0);
    const float alpha_recip = Converter::as_float(param1);
    constexpr bool TWO = EXPM1_CW_ROWS == 2;
    for (int d = 0; d < ITERATIONS / EXPM1_CW_ROWS; d++) {
        celu_rows<is_fp32_dest_acc_en, TWO>(alpha, alpha_recip);
        sfpi::dst_reg += EXPM1_CW_ROWS;
    }
    if constexpr (ITERATIONS % EXPM1_CW_ROWS) {
        celu_rows<is_fp32_dest_acc_en, false /*TWO*/>(alpha, alpha_recip);
        sfpi::dst_reg++;
    }
}

}  // namespace ckernel::sfpu
