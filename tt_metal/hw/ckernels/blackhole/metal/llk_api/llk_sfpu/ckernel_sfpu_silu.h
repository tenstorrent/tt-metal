// SPDX-FileCopyrightText: © 2025 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include "cmath_common.h"  // math::reset_counters, p_setrwc
#include "ckernel_sfpu_sigmoid.h"
#include "ckernel_sfpu_recip.h"

namespace ckernel::sfpu {

template <bool is_fp32_dest_acc_en, int ITERATIONS, bool APPROXIMATION_MODE = false>
inline void calculate_silu() {
    if constexpr (APPROXIMATION_MODE) {
        sfpi::vLut16ss s01 = sfpi::l_reg[sfpi::LRegs::LReg0];
        sfpi::vLut16ss s23 = sfpi::l_reg[sfpi::LRegs::LReg1];
        sfpi::vLut16ss s45 = sfpi::l_reg[sfpi::LRegs::LReg2];
        sfpi::vLut16ii i01 = sfpi::l_reg[sfpi::LRegs::LReg4];
        sfpi::vLut16ii i23 = sfpi::l_reg[sfpi::LRegs::LReg5];
        sfpi::vLut16ii i45 = sfpi::l_reg[sfpi::LRegs::LReg6];

#pragma GCC unroll 8
        for (int d = 0; d < ITERATIONS; d++) {
            sfpi::vFloat x = sfpi::dst_reg[0];
            sfpi::vFloat half = sfpi::vConstFloatPrgm0;
            sfpi::vFloat u = x * half;
            sfpi::vFloat s = sfpi::lut(u, s01, i01, s23, i23, s45, i45, sfpi::LutSign::Retain);
            s = s + half;
            sfpi::vFloat result = x * s;

            if constexpr (!is_fp32_dest_acc_en) {
                result = sfpi::convert<sfpi::vFloat16b>(result, sfpi::RoundMode::Nearest);
            }

            sfpi::dst_reg[0] = result;
            sfpi::dst_reg++;
        }

        sfpi::l_reg[sfpi::LRegs::LReg0] = s01;
        sfpi::l_reg[sfpi::LRegs::LReg1] = s23;
        sfpi::l_reg[sfpi::LRegs::LReg2] = s45;
        sfpi::l_reg[sfpi::LRegs::LReg4] = i01;
        sfpi::l_reg[sfpi::LRegs::LReg5] = i23;
        sfpi::l_reg[sfpi::LRegs::LReg6] = i45;
    } else {
#pragma GCC unroll 8
        for (int d = 0; d < ITERATIONS; d++) {
            sfpi::vFloat x = sfpi::dst_reg[0];

            // silu(x) = x * sigmoid(x)
            sfpi::vFloat result = x * _sfpu_sigmoid_<is_fp32_dest_acc_en>(x);

            // Round to bfloat16 if not in fp32 accumulation mode
            if constexpr (!is_fp32_dest_acc_en) {
                result = sfpi::convert<sfpi::vFloat16b>(result, sfpi::RoundMode::Nearest);
            }

            sfpi::dst_reg[0] = result;
            sfpi::dst_reg++;
        }
    }
}

template <bool APPROXIMATION_MODE>
inline void silu_init() {
    math::reset_counters(p_setrwc::SET_ABD_F);
    if constexpr (APPROXIMATION_MODE) {
        sfpi::vConstFloatPrgm0 = 0.5f;
        // 6-segment SFPLUTFP32 TABLE1 fit to 0.5 * tanh(u) for u = 0.5 * x (pcc=0.9999987)
        sfpi::l_reg[sfpi::LRegs::LReg0] = sfpi::vLut16ss(0.462158f, 0.299561f);
        sfpi::l_reg[sfpi::LRegs::LReg4] = sfpi::vLut16ii(0.003531f, 0.087158f);
        sfpi::l_reg[sfpi::LRegs::LReg1] = sfpi::vLut16ss(0.143555f, 0.058868f);
        sfpi::l_reg[sfpi::LRegs::LReg5] = sfpi::vLut16ii(0.240967f, 0.365967f);
        sfpi::l_reg[sfpi::LRegs::LReg2] = sfpi::vLut16ss(0.015511f, 0.0f);
        sfpi::l_reg[sfpi::LRegs::LReg6] = sfpi::vLut16ii(0.452881f, 0.5f);
    } else {
        sigmoid_init<false>();
    }
}

}  // namespace ckernel::sfpu
