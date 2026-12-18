// SPDX-License-Identifier: Apache-2.0
#pragma once

#include "api/compute/matmul.h"

#ifdef NEMO_STRIPE_UNPACK
#include "api/compute/experimental/custom_mm.h"
static_assert(NEMO_EXPERT_PHASES == 2);
#endif

#ifdef NEMO_EXPERT_PHASES
#include "prompt/dual_math.hpp"
static_assert(NEMO_INPUT_GROUPS == 1);
#endif

// The format-only reconfiguration used between the high and low weights
// retains the MOP. Every full reinitialization must restore the phase stride.
inline void expert_init(uint32_t x, uint32_t w, uint32_t transpose) {
    matmul_init(x, w, transpose);
#ifdef NEMO_STRIPE_UNPACK
    // The unpacker advances both operands on its own for ct=1. Retain
    // the original two-pass math, source lifetimes and destination layout.
    UNPACK((llk_unpack_AB_custom_mm_init<true>(x, w)));
#endif
#ifdef NEMO_EXPERT_PHASES
    dual_math::init<NEMO_EXPERT_PHASES>(x, w);
#endif
}

inline void expert_tile(uint32_t x, uint32_t w, uint32_t row, uint32_t column) {
#ifdef NEMO_EXPERT_PHASES
    dual_math::tile<NEMO_EXPERT_PHASES>(x, w, row, column, 0);
#else
    matmul_tiles(x, w, row, column, 0);
#endif
}
