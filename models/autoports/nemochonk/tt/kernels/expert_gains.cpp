// SPDX-License-Identifier: Apache-2.0
#include "api/compute/common.h"
#include "api/compute/compute_kernel_hw_startup.h"
#include "api/compute/compute_kernel_api.h"
#include "api/compute/eltwise_binary_sfpu.h"
#include "api/compute/pack.h"
#include "api/compute/reconfig_data_format.h"
#include "api/compute/tile_move_copy.h"
#include "residual_gains.hpp"

// One of three B1 MoE tiles per helper. DST0..2 retain the discounted
// FP32 streams throughout the expert GEMVs. DST3..6 receive rank outputs.
// Tile 3 keeps the complete update through all three gain multiplies.
void kernel_main() {
    compute_kernel_hw_startup(3, 3, 13);
    cb_reserve_back(13, 1);
    cb_reserve_back(12, 1);
    cb_reserve_back(14, 1);
    cb_reserve_back(15, 1);
    cb_wait_front(3, 3);
    tile_regs_acquire();
    copy_init(3);
    for (uint32_t j = 0; j < 3; ++j) {
        copy_tile(3, j, j);
    }
    binop_with_scalar_tile_init();
    for (uint32_t j = 0; j < 3; ++j) {
        mul_unary_tile(j, get_arg_val<uint32_t>(3 + j));
    }
    reconfig_data_format_srca(4);
    copy_init(4);
    cb_wait_front(4, 4);
    for (uint32_t r = 0; r < 4; ++r) {
        copy_tile(4, r, 3 + r);
    }
    // Same order as retained mode 5. Form the shared subtotal during
    // latent reduction and expansion. All remaining operands are BF16.
    add_binary_tile_init();
    add_binary_tile(3, 4, 3);
    add_binary_tile(5, 6, 5);
    add_binary_tile(3, 5, 3);
    cb_wait_front(16, 1);
    copy_init(16);
    copy_tile(16, 0, 4);
    add_binary_tile_init();
    add_binary_tile(3, 4, 3);
    add_residual_gains();
    tile_regs_commit();
    tile_regs_wait();
    pack_tile(3, 13);
    cb_push_back(13, 1);
    pack_reconfig_data_format(12);
    pack_tile(0, 12);
    cb_push_back(12, 1);
    pack_tile(1, 14);
    cb_push_back(14, 1);
    pack_tile(2, 15);
    tile_regs_release();
    cb_push_back(15, 1);
    cb_pop_front(16, 1);
    cb_pop_front(4, 4);
    cb_pop_front(3, 3);
}
