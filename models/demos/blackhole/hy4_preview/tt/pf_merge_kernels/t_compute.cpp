// SPDX-FileCopyrightText: (c) 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0
// hy4opt: tilize + per-token scale compute: per token tile-row: tilize 16 tiles (cb_in -> cb_tl), then multiply every tile by the scale tile's column 0 (row-wise broadcast over the columns).
// CT: 0 cb_in 1 cb_s 2 cb_tl 3 cb_o 4 NR.
#include <cstdint>
#include "api/compute/common.h"
#include "api/compute/compute_kernel_api.h"
#include "api/compute/tilize.h"
#include "api/compute/bcast.h"
#include "api/compute/sfpu_binary_bcast.h"
#include "api/compute/tile_move_copy.h"
#include "api/compute/reconfig_data_format.h"
#include "api/compute/compute_kernel_hw_startup.h"
#include "api/dataflow/circular_buffer.h"

void kernel_main() {
    constexpr uint32_t cb_in = get_compile_time_arg_val(0);
    constexpr uint32_t cb_s = get_compile_time_arg_val(1);
    constexpr uint32_t cb_tl = get_compile_time_arg_val(2);
    constexpr uint32_t cb_o = get_compile_time_arg_val(3);
    constexpr uint32_t NR = get_compile_time_arg_val(4);
    compute_kernel_hw_startup(cb_in, cb_s, cb_o);
    CircularBuffer cin(cb_in), cs(cb_s), tl(cb_tl), co(cb_o);
    for (uint32_t r = 0; r < NR; ++r) {
        cin.wait_front(16);
        tl.reserve_back(16);
        tilize_init(cb_in, 16, cb_tl);
        tilize_block(cb_in, 16, cb_tl);
        tilize_uninit(cb_in, cb_tl);
        tl.push_back(16);
        cin.pop_front(16);
        tl.wait_front(16);
        cs.wait_front(1);
        for (uint32_t j = 0; j < 16; ++j) {
            tile_regs_acquire();
            reconfig_data_format_srca(cb_tl);
            copy_tile_to_dst_init_short(cb_tl);
            copy_tile(cb_tl, j, 0);
            reconfig_data_format_srca(cb_s);
            copy_tile_to_dst_init_short(cb_s);
            copy_tile(cb_s, 0, 1);
            sfpu_bcast_col_init();
            sfpu_mul_bcast_col(0, 1);  // exact fp32 SFPU multiply (column 0 of the scale tile broadcast over the columns), rounded once to bf16 at the pack: bit-equal to ttnn.multiply
            tile_regs_commit();
            tile_regs_wait();
            co.reserve_back(1);
            pack_tile(0, cb_o);
            co.push_back(1);
            tile_regs_release();
        }
        tl.pop_front(16);
        cs.pop_front(1);
    }
}
