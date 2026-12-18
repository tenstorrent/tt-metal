// SPDX-License-Identifier: Apache-2.0
// Prefill slot sum, compute: per token tile row, tilize the 10 slot blocks (bf16) and sum them in fp32 on the SFPU
// (DEST tiles 0,1 accumulate, 2,3 take the next slot; a dest-reuse FPU add would round the sum through SrcA each
// step); packs fp32 tiles, 2 latent tiles per group.
#include <cstdint>
#include "api/compute/common.h"
#include "api/compute/cb_api.h"
#include "api/compute/reg_api.h"
#include "api/compute/compute_kernel_hw_startup.h"
#include "api/compute/tilize.h"
#include "api/compute/tile_move_copy.h"
#include "api/compute/eltwise_binary_sfpu.h"
#include "api/compute/pack.h"
#include "api/compute/reconfig_data_format.h"

void kernel_main() {
    constexpr uint32_t cb_rm = get_compile_time_arg_val(0);
    constexpr uint32_t cb_t = get_compile_time_arg_val(1);
    constexpr uint32_t cb_out = get_compile_time_arg_val(2);
    constexpr uint32_t NS = get_compile_time_arg_val(3);
    constexpr uint32_t NT = NS * 24;
    const uint32_t n_tr = get_arg_val<uint32_t>(0);

    compute_kernel_hw_startup(cb_rm, cb_t, cb_t);
    for (uint32_t tr = 0; tr < n_tr; ++tr) {
        cb_reserve_back(cb_t, NT);
        reconfig_data_format_srca(cb_rm);
        pack_reconfig_data_format(cb_t);
        tilize_init(cb_rm, 24, cb_t);
        for (uint32_t s = 0; s < NS; ++s) {
            cb_wait_front(cb_rm, 1);
            tilize_block(cb_rm, 24, cb_t, 0, s * 24);
            cb_pop_front(cb_rm, 1);
        }
        tilize_uninit(cb_rm, cb_t);
        cb_push_back(cb_t, NT);
        cb_wait_front(cb_t, NT);
        reconfig_data_format(cb_t, cb_t);
        pack_reconfig_data_format(cb_out);
        for (uint32_t g = 0; g < 12; ++g) {
            tile_regs_acquire();
            copy_init(cb_t);
            copy_tile(cb_t, g * 2, 0);
            copy_tile(cb_t, g * 2 + 1, 1);
            for (uint32_t s = 1; s < NS; ++s) {
                copy_init(cb_t);
                copy_tile(cb_t, s * 24 + g * 2, 2);
                copy_tile(cb_t, s * 24 + g * 2 + 1, 3);
                add_binary_tile_init();
                add_binary_tile(0, 2, 0);
                add_binary_tile(1, 3, 1);
            }
            tile_regs_commit();
            cb_reserve_back(cb_out, 2);
            tile_regs_wait();
            pack_tile(0, cb_out);
            pack_tile(1, cb_out);
            tile_regs_release();
            cb_push_back(cb_out, 2);
        }
        cb_pop_front(cb_t, NT);
    }
}
