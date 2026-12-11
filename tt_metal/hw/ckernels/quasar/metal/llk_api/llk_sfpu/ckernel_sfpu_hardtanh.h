// SPDX-FileCopyrightText: © 2025 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <cstdint>

#include "ckernel.h"
#include "ckernel_defs.h"
#include "cmath_common.h"
#include "sfpi.h"
#include "ckernel_sfpu_clamp.h"
#include "ckernel_sfpu_dest.h"

namespace ckernel::sfpu {

inline void hardtanh_init() { math::_reset_counters_<p_setrwc::SET_ABD_F>(); }

// Hardtanh of a Dest span in place; param0 / param1 are the lower / upper bound as fp32 bit patterns.
template <bool APPROXIMATION_MODE, int ITERATIONS>
inline void calculate_hardtanh(std::uint32_t param0, std::uint32_t param1) {
    SfpuDestOp<ClampMath, sfpi::DataLayout::Default, ITERATIONS>::calculate(param0, param1);
}

}  // namespace ckernel::sfpu
