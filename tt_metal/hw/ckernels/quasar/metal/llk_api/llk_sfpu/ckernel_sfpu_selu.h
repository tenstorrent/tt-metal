// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <cstdint>

#include "cmath_common.h"
#include "ckernel_sfpu_converter.h"
#include "ckernel_sfpu_expm1_cw.h"

namespace ckernel::sfpu {

// selu(x) = scale * x for x>=0, scale * alpha * (exp(x)-1) for x<0
// scale ≈ 1.0507, alpha ≈ 1.6733, scale*alpha ≈ 1.7581

inline void selu_init() { math::_reset_counters_<p_setrwc::SET_ABD_F>(); }

// Dest row ROW = scale * x for x >= 0, else scale_alpha * e (rounded to bf16 for bf16 Dest).
template <bool is_fp32_dest_acc_en, int ROW>
sfpi_inline void selu_finish(sfpi::vFloat scale, sfpi::vFloat scale_alpha, sfpi::vFloat e) {
    sfpi::vFloat x = sfpi::dst_reg[ROW];
    v_if(x < 0.0f) { x = scale_alpha * e; }
    v_else { x = scale * x; }
    v_endif;
    if constexpr (!is_fp32_dest_acc_en) {
        x = sfpi::convert<sfpi::vFloat16b>(x, sfpi::RoundMode::Nearest);
    }
    sfpi::dst_reg[ROW] = x;
}

// selu of Dest row 0, and of row 1 too when TWO.
template <bool is_fp32_dest_acc_en, bool TWO>
sfpi_inline void selu_rows(float scale, sfpi::vFloat scale_alpha) {
    sfpi::vFloat x0 = sfpi::dst_reg[0];
    sfpi::vFloat x1 = 0.0f, t0, t1 = 0.0f, p0, p1 = 0.0f;
    if constexpr (TWO) {
        x1 = sfpi::dst_reg[1];
    }
    expm1_cw_clamp<TWO>(x0, x1);
    expm1_cw_rows<TWO>(CW_INV_LN2, x0, x1, t0, t1, p0, p1);
    // Both rows' exp(x) - 1 first, so their t and p are free before scale and scale_alpha are loaded.
    x0 = expm1_cw_finish(t0, p0, x0);
    if constexpr (TWO) {
        x1 = expm1_cw_finish(t1, p1, x1);
    }
    const sfpi::vFloat s = scale;
    selu_finish<is_fp32_dest_acc_en, 0 /*ROW*/>(s, scale_alpha, x0);
    if constexpr (TWO) {
        selu_finish<is_fp32_dest_acc_en, 1 /*ROW*/>(s, scale_alpha, x1);
    }
}

template <bool APPROXIMATION_MODE, bool is_fp32_dest_acc_en, int ITERATIONS = 8>
inline void calculate_selu(uint32_t scale, uint32_t alpha) {
    // scale is rebuilt with SFPLOADI once a pass: in an LReg too it would not leave room for two rows.
    const float scale_val = Converter::as_float(scale);
    const sfpi::vFloat scale_alpha = Converter::as_float(scale) * Converter::as_float(alpha);
    constexpr bool TWO = EXPM1_CW_ROWS == 2;
    for (int d = 0; d < ITERATIONS / EXPM1_CW_ROWS; d++) {
        selu_rows<is_fp32_dest_acc_en, TWO>(scale_val, scale_alpha);
        sfpi::dst_reg += EXPM1_CW_ROWS;
    }
    if constexpr (ITERATIONS % EXPM1_CW_ROWS) {
        selu_rows<is_fp32_dest_acc_en, false /*TWO*/>(scale_val, scale_alpha);
        sfpi::dst_reg++;
    }
}

}  // namespace ckernel::sfpu
