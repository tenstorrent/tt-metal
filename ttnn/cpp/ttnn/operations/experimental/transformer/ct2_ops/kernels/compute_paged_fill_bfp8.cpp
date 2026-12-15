// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0
//
// Compute for ct2_batched_paged_fill_bfp8: packs 4 K tiles and 4 V tiles from BF16 -> BFP8.

#include <cstdint>
#include "api/compute/common.h"
#include "api/compute/tile_move_copy.h"
#include "api/compute/compute_kernel_hw_startup.h"

void kernel_main() {
    constexpr uint32_t cb_k_in  = tt::CBIndex::c_0;
    constexpr uint32_t cb_v_in  = tt::CBIndex::c_1;
    constexpr uint32_t cb_k_out = tt::CBIndex::c_16;  // Bfp8_b
    constexpr uint32_t cb_v_out = tt::CBIndex::c_17;  // Bfp8_b

    compute_kernel_hw_startup(cb_k_in, cb_k_in, cb_k_out);
    copy_init(cb_k_in);

    cb_wait_front(cb_k_in, 4);
    tile_regs_acquire();
    for (uint32_t k = 0; k < 4; ++k) {
        copy_tile(cb_k_in, k, k);
    }
    tile_regs_commit();
    cb_pop_front(cb_k_in, 4);

    cb_reserve_back(cb_k_out, 4);
    tile_regs_wait();
    for (uint32_t k = 0; k < 4; ++k) {
        pack_tile(k, cb_k_out);
    }
    tile_regs_release();
    cb_push_back(cb_k_out, 4);

    cb_wait_front(cb_v_in, 4);
    tile_regs_acquire();
    for (uint32_t k = 0; k < 4; ++k) {
        copy_tile(cb_v_in, k, k);
    }
    tile_regs_commit();
    cb_pop_front(cb_v_in, 4);

    cb_reserve_back(cb_v_out, 4);
    tile_regs_wait();
    for (uint32_t k = 0; k < 4; ++k) {
        pack_tile(k, cb_v_out);
    }
    tile_regs_release();
    cb_push_back(cb_v_out, 4);
}
