// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0
// Hub 0 compute: row sums of the SUM tile -> 1 / sqrt(sum / 6656 + 1e-5).
#include <cstdint>

#include "api/compute/common.h"
#include "api/compute/compute_kernel_api.h"
#include "api/compute/compute_kernel_hw_startup.h"
#include "api/compute/eltwise_unary/binop_with_scalar.h"
#include "api/compute/eltwise_unary/rsqrt.h"
#include "api/compute/pack.h"
#include "api/compute/sfpu_row_sum.h"
#include "api/compute/tile_move_copy.h"
#define TALL
#include "models/autoports/meta_models_muse_glimmer_1_5_30b/tt/kernels/draft/compute.hpp"
void kernel_main() {
    const uint32_t n = get_arg_val<uint32_t>(0);
    compute_kernel_hw_startup(d::SUM, d::SUM, d::INV_OUT);
    copy_init(d::SUM);
    for (uint32_t it = 0; it < n; ++it) {
        c::take(d::T_EV);
        tile_regs_acquire();
        copy_tile(d::SUM, it & 1, 0);
        c::sum_rows(0);
        binop_with_scalar_tile_init();
        mul_unary_tile(0, 0x391D89D9);  // 1 / 6656
        add_unary_tile(0, 0x3727C5AC);
        rsqrt_tile_init();
        rsqrt_tile(0);
        tile_regs_commit();
        tile_regs_wait();
        cb_reserve_back(d::INV_OUT, 1);
        pack_tile(0, d::INV_OUT);
        cb_push_back(d::INV_OUT, 1);
        tile_regs_release();
    }
}
