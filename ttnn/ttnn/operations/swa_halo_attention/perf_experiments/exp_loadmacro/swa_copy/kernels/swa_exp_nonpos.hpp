// SPDX-FileCopyrightText: © 2026 Tenstorrent Inc.
// SPDX-License-Identifier: Apache-2.0
// exp_loadmacro op copy: EXP_VARIANT 22 = the proposed replacement header (../../swa_exp_nonpos_splm.hpp); otherwise
// the variant from ../../exp_variants.hpp (6 = j6, the op today; 20 sp; 21 splm).
#pragma once
#ifndef EXP_VARIANT
#define EXP_VARIANT 6
#endif
#if EXP_VARIANT == 22
#include "../../swa_exp_nonpos_splm.hpp"
#else
#include "../../exp_variants.hpp"
namespace compute_kernel_lib {
template <uint32_t SCALE_BITS, Dst Slot = Dst::D0>
using ScaledExpNonPos = ScaledExpNonPosV<EXP_VARIANT, SCALE_BITS, Slot>;
}  // namespace compute_kernel_lib
#endif
