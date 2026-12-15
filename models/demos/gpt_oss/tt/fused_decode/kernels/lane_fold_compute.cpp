// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0

// Lane sampler fold, compute (lane_fold_reader.cpp): each position's n <= F logits tiles unpacked into DST 0 .. n - 1,
// packed as BF16 (cb_x: the logits as BF16), then their elementwise maximum accumulated in DST 0 (SFPU, the next tile
// in DST 1) packed to cb_y (the folded topk input).
// runtime args: [p0, p1]; compile-time args: [cb_in, cb_x, cb_y, NT, HT, F]

#include <cstdint>

#include "api/compute/common.h"
#include "api/compute/compute_kernel_api.h"
#include "api/compute/compute_kernel_hw_startup.h"
#include "api/compute/binary_max_min.h"
#include "api/compute/pack.h"
#include "api/compute/tile_move_copy.h"

void kernel_main() {
    const uint32_t p0 = get_arg_val<uint32_t>(0);
    const uint32_t p1 = get_arg_val<uint32_t>(1);
    constexpr uint32_t cb_in = get_compile_time_arg_val(0);
    constexpr uint32_t cb_x = get_compile_time_arg_val(1);
    constexpr uint32_t cb_y = get_compile_time_arg_val(2);
    constexpr uint32_t NT = get_compile_time_arg_val(3);
    constexpr uint32_t HT = get_compile_time_arg_val(4);
    constexpr uint32_t F = get_compile_time_arg_val(5);
    compute_kernel_hw_startup(cb_in, cb_x);
    for (uint32_t p = p0; p < p1; ++p) {
        // F tiles per position, always (lane_fold_reader: a missing tail tile repeats tile 0; the writer drops it)
        constexpr uint32_t n = F;
        cb_wait_front(cb_in, n);
#ifndef NOX16  // (NOX16: the fetch reads the logits as stored; no BF16 copy)
        // 1. the n tiles as BF16 (DST 0 .. n - 1)
        tile_regs_acquire();
        copy_init(cb_in);
        for (uint32_t k = 0; k < n; ++k) {
            copy_tile(cb_in, k, k);
        }
        tile_regs_commit();
        tile_regs_wait();
        cb_reserve_back(cb_x, n);
        for (uint32_t k = 0; k < n; ++k) {
            pack_tile(k, cb_x);
        }
        cb_push_back(cb_x, n);
        tile_regs_release();
#endif
        // 2. their maximum, accumulated in DST 0 (the next tile in DST 1)
        tile_regs_acquire();
        copy_init(cb_in);
        copy_tile(cb_in, 0, 0);
        for (uint32_t k = 1; k < n; ++k) {
            copy_init(cb_in);
            copy_tile(cb_in, k, 1);
            binary_max_tile_init();
            binary_max_tile(0, 1, 0);
        }
        tile_regs_commit();
        tile_regs_wait();
        cb_reserve_back(cb_y, 1);
        pack_tile(0, cb_y);
        cb_push_back(cb_y, 1);
        tile_regs_release();
        cb_pop_front(cb_in, n);
    }
}
