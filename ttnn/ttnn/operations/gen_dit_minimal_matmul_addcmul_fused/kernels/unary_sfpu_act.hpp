// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0

// Generic fused unary activation: any activation the stock API takes beyond the op's tuned ones.
//
// The host (unary_sfpu.py, a port of ttnn's unary get_defines) defines SFPU_OP_INIT_ACTIVATION and
// SFPU_OP_FUNC_ACTIVATION (DEST index variable `gen_act_dst`) plus the SFPU_OP_*_INCLUDE macros that
// sfpu_split_includes.h reads -- the mechanism stock minimal_matmul uses for its fused_activation. Everything here
// runs on the MATH thread on tiles already in DEST, before their pack. The init runs before every use (once per
// hook call / chain pass), as stock's fused binary kernels do, so no other init between two uses can leave the
// SFPU configured for something else.
#pragma once

#include <cstdint>
#include "api/compute/compute_kernel_api.h"
#ifdef SFPU_OP_INIT_ACTIVATION
#include "api/compute/eltwise_unary/sfpu_split_includes.h"
#endif

namespace gen_act {

#ifdef SFPU_OP_INIT_ACTIVATION
constexpr bool on = true;
#else
constexpr bool on = false;
#endif

ALWI void init(){
#ifdef SFPU_OP_INIT_ACTIVATION
    SFPU_OP_INIT_ACTIVATION
#endif
}

// The activation on DEST tiles [first, first + n).
ALWI void apply(uint32_t first, uint32_t n) {
#ifdef SFPU_OP_INIT_ACTIVATION
    for (uint32_t gen_act_dst = first; gen_act_dst < first + n; ++gen_act_dst) {
        SFPU_OP_FUNC_ACTIVATION
    }
#else
    (void)first;
    (void)n;
#endif
}

// matmul_block PostComputeFn / add_bias_bcast_rows PostBiasFn: the subblock's tiles sit in DEST[0, n).
struct PostHook {
    ALWI void operator()(uint32_t n) const {
        init();
        apply(0, n);
    }
};

}  // namespace gen_act
