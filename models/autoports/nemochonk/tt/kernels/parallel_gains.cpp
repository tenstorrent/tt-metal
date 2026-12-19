// SPDX-License-Identifier: Apache-2.0
// One of the three GDP TP output tiles. The residual products occupy DST
// 4..6 throughout projection and recurrence. Keep the mode 7 addition tree
// and gain rounding, with the unscaled update diagnostic still in DST 0.
#ifdef NEMO_FUSED_MIX
#include "b1_mix.hpp"
#else
#include "../terminal/readout.hpp"
#endif
#include "sum_gains.hpp"

void kernel_main() {
#ifdef NEMO_LOCAL_GAINS
#ifdef NEMO_FUSED_MIX
    mix_b1_input<true>();
#else
    normalize_residual<1, true>();
#endif
    cb_pop_front(6, 1);
    constexpr uint32_t stride = 3;
#else
    constexpr uint32_t stride = 1;
    cb_wait_front(3, 3);
#endif
    compute_kernel_hw_startup(3, 3, 13);
    cb_reserve_back(13, 1);
    cb_reserve_back(12, 1);
    cb_reserve_back(14, 1);
    cb_reserve_back(15, 1);
    tile_regs_acquire();
    copy_init(3);
    for (uint32_t i = 0; i < 3; ++i) {
        copy_tile(3, stride * i, 4 + i);
    }
    binop_with_scalar_tile_init();
    for (uint32_t i = 0; i < 3; ++i) {
        mul_unary_tile(4 + i, get_arg_val<uint32_t>(3 + i));
    }
    reconfig_data_format_srca(4);
    copy_init(4);
    cb_wait_front(4, 4 * stride);
    for (uint32_t i = 0; i < 4; ++i) {
        copy_tile(4, stride * i, i);
    }
    sum_gains();
    tile_regs_commit();
    tile_regs_wait();
    pack_tile(0, 13);
    cb_push_back(13, 1);
    pack_reconfig_data_format(12);
    // The boundary views are individual pinned output pages. Helpers
    // return the same three pages as each becomes available to the DM.
    pack_tile(4, 12);
    cb_push_back(12, 1);
    pack_tile(5, 14);
    cb_push_back(14, 1);
    pack_tile(6, 15);
    tile_regs_release();
    cb_push_back(15, 1);
    cb_pop_front(4, 4 * stride);
    cb_pop_front(3, 3 * stride);
}
