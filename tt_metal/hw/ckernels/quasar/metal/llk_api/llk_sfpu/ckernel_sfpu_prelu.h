// SPDX-FileCopyrightText: © 2024 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <cstdint>

#include "ckernel.h"
#include "ckernel_defs.h"
#include "cmath_common.h"
#include "ckernel_sfpu_operand.h"
#include "ckernel_sfpu_relu.h"

using namespace sfpi;

namespace ckernel {
namespace sfpu {

inline void prelu_init() { math::_reset_counters_<p_setrwc::SET_ABD_F>(); }

// PReLU of a Dest span in place; value is the slope as an fp32 bit pattern. Own loop: it is not unrolled.
template <bool APPROXIMATION_MODE, int ITERATIONS = 8>
inline void calculate_prelu(const std::uint32_t value) {
    using Operand = SfpuOperand<SfpuReg::Dest, SfpiFormat<sfpi::DataLayout::Default, sfpi::vFloat>>;
    const auto setup = math_setup<LeakyReluMath>(value);

#pragma GCC unroll 0
    for (int d = 0; d < ITERATIONS; d++) {
        calculate_operands<LeakyReluMath, 1 /*ITERATIONS*/>(setup, Operand{}, Operand{});
        sfpi::dst_reg++;
    }
}

}  // namespace sfpu
}  // namespace ckernel
