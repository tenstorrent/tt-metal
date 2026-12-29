// SPDX-FileCopyrightText: © 2024 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include "ckernel.h"
#include "ckernel_defs.h"
#include "ckernel_sfpu_relu.h"
#include "cmath_common.h"
#include "sfpu/ckernel_sfpu_converter.h"

using namespace sfpi;

namespace ckernel {
namespace sfpu {

// prelu is the leaky_relu row with the slope as the parameter: it runs the SFPLOADMACRO program of
// _lrelu_loadmacro_ (ckernel_sfpu_relu.h), which prelu_init writes.
inline void prelu_init() {
    math::reset_counters(p_setrwc::SET_ABD_F);
#ifndef DISABLE_SFPLOADMACRO
    _lrelu_loadmacro_init_();
#endif
}

template <bool APPROXIMATION_MODE, int ITERATIONS = 8>
inline void calculate_prelu(const uint value) {
#ifndef DISABLE_SFPLOADMACRO
    _lrelu_loadmacro_(ITERATIONS, value);
#else
    // SFPU microcode
    vFloat init = Converter::as_float(value);

#pragma GCC unroll 0
    for (int d = 0; d < ITERATIONS; d++) {
        vFloat a = dst_reg[0];
        v_if(a < 0.0f) { a = a * init; }
        v_endif;
        dst_reg[0] = a;
        dst_reg++;
    }
#endif
}
}  // namespace sfpu
}  // namespace ckernel
