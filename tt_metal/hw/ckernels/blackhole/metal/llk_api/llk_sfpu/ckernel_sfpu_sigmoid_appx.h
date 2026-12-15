// SPDX-FileCopyrightText: © 2023 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <cstdint>
#include "ckernel.h"
#include "ckernel_defs.h"
#include "sfpi.h"

namespace ckernel {
namespace sfpu {

template <int ITERATIONS = 8>
inline void calculate_sigmoid_appx() {
    sfpi::vLut16ss s01 = sfpi::l_reg[sfpi::LRegs::LReg0];
    sfpi::vLut16ss s23 = sfpi::l_reg[sfpi::LRegs::LReg1];
    sfpi::vLut16ss s45 = sfpi::l_reg[sfpi::LRegs::LReg2];
    sfpi::vLut16ii i01 = sfpi::l_reg[sfpi::LRegs::LReg4];
    sfpi::vLut16ii i23 = sfpi::l_reg[sfpi::LRegs::LReg5];
    sfpi::vLut16ii i45 = sfpi::l_reg[sfpi::LRegs::LReg6];

#pragma GCC unroll 8
    for (int d = 0; d < ITERATIONS; d++) {
        sfpi::vFloat val = sfpi::dst_reg[0];
        sfpi::vFloat half = sfpi::vConstFloatPrgm0;
        sfpi::vFloat u = val * half;
        sfpi::dst_reg[0] = sfpi::lut(u, s01, i01, s23, i23, s45, i45, sfpi::LutSign::Retain) + half;

        sfpi::dst_reg++;
    }

    sfpi::l_reg[sfpi::LRegs::LReg0] = s01;
    sfpi::l_reg[sfpi::LRegs::LReg1] = s23;
    sfpi::l_reg[sfpi::LRegs::LReg2] = s45;
    sfpi::l_reg[sfpi::LRegs::LReg4] = i01;
    sfpi::l_reg[sfpi::LRegs::LReg5] = i23;
    sfpi::l_reg[sfpi::LRegs::LReg6] = i45;
}

inline void sigmoid_appx_init() {
    sfpi::vConstFloatPrgm0 = 0.5f;
    // 6-segment SFPLUTFP32 TABLE1 fit to 0.5 * tanh(0.5 * x) (pcc=0.999991, max_err=0.0059)
    sfpi::l_reg[sfpi::LRegs::LReg0] = sfpi::vLut16ss(0.462158f, 0.299561f);
    sfpi::l_reg[sfpi::LRegs::LReg4] = sfpi::vLut16ii(0.003531f, 0.087158f);
    sfpi::l_reg[sfpi::LRegs::LReg1] = sfpi::vLut16ss(0.143555f, 0.058868f);
    sfpi::l_reg[sfpi::LRegs::LReg5] = sfpi::vLut16ii(0.240967f, 0.365967f);
    sfpi::l_reg[sfpi::LRegs::LReg2] = sfpi::vLut16ss(0.015511f, 0.0f);
    sfpi::l_reg[sfpi::LRegs::LReg6] = sfpi::vLut16ii(0.452881f, 0.5f);
}

}  // namespace sfpu
}  // namespace ckernel
