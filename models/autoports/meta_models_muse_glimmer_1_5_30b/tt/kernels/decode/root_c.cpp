// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0
// Hub 0 compute: row sums of the SUM tile -> 1 / sqrt(sum / 6656 + eps). Even sums are pre norms (eps 1e-5), odd ones post
// norms (1e-8).
#include <cstdint>

#include "api/compute/common.h"
#include "api/compute/compute_kernel_api.h"
#include "api/compute/compute_kernel_hw_startup.h"
#include "api/compute/eltwise_unary/binop_with_scalar.h"
#include "api/compute/eltwise_unary/rsqrt.h"
#include "api/compute/pack.h"
#include "api/compute/sfpu_row_sum.h"
#include "api/compute/tile_move_copy.h"
#include "models/autoports/meta_models_muse_glimmer_1_5_30b/tt/kernels/decode/common.hpp"
#include "models/autoports/meta_models_muse_glimmer_1_5_30b/tt/kernels/decode/sum_rows.hpp"
void kernel_main() {
    const uint32_t n = get_arg_val<uint32_t>(0), k0 = get_arg_val<uint32_t>(1);
    compute_kernel_hw_startup(d::SUM, d::SUM, d::INV_OUT);
    copy_init(d::SUM);
    for (uint32_t it = 0; it < n; ++it) {
        cb_wait_front(d::T_SUM, 1);
        tile_regs_acquire();
        copy_tile(d::SUM, (k0 + it) & 1, 0);
        sum_rows(0);
        binop_with_scalar_tile_init();
        mul_unary_tile(0, 0x391D89D9);  // 1 / 6656
        add_unary_tile(0, it & 1 ? 0x322BCC77 : 0x3727C5AC);
        rsqrt_tile_init();
        rsqrt_tile(0);
        tile_regs_commit();
        tile_regs_wait();
        cb_reserve_back(d::INV_OUT, 1);
        pack_tile(0, d::INV_OUT);
        cb_push_back(d::INV_OUT, 1);
        tile_regs_release();
        cb_pop_front(d::T_SUM, 1);
    }
}
