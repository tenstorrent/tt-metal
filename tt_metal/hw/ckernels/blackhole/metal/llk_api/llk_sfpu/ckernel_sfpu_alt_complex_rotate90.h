// SPDX-FileCopyrightText: © 2025 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include "ckernel.h"
#include "ckernel_defs.h"
#include "cmath_common.h"

namespace ckernel {
namespace sfpu {

inline void alt_complex_rotate90_init() { math::reset_counters(p_setrwc::SET_ABD_F); }

}  // namespace sfpu
}  // namespace ckernel
