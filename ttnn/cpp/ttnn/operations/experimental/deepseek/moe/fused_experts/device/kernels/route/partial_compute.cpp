// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#include "api/compute/compute_kernel_api.h"
#include "api/compute/experimental/custom_mm.h"
#include "api/compute/compute_kernel_hw_startup.h"
#include "api/compute/tile_move_copy.h"
#include "api/compute/pack.h"
#include "api/debug/kernel_profiler.hpp"

// route_decode, a partial core: the row's k_slice 1x32 tiles (cb_x) against the gate column's k_slice tiles (cb_w),
// one custom_mm (LoFi, 16-bit DEST, as the persistent MoE's router), packed as one 1x32 partial into cb_part.
//
// Compile-time args: 0: cb_x   1: cb_w   2: cb_part   3: k_slice

void kernel_main() {
    constexpr uint32_t cb_x = get_compile_time_arg_val(0);
    constexpr uint32_t cb_w = get_compile_time_arg_val(1);
    constexpr uint32_t cb_part = get_compile_time_arg_val(2);
    constexpr uint32_t k_slice = get_compile_time_arg_val(3);
    constexpr bool transpose = false;
    constexpr auto layout = CustomMmDestLayout::DefaultSplitAcc;

    // SrcOrder::Reverse: SrcA holds the weight (in1), SrcB the activation (in0).
    compute_kernel_hw_startup<SrcOrder::Reverse>(cb_x, cb_w, cb_part);
    cb_reserve_back(cb_part, 1);
    cb_wait_front(cb_x, k_slice);
    cb_wait_front(cb_w, k_slice);
    tile_regs_acquire();
    custom_mm_block_init_short<transpose, layout>(cb_x, cb_w, cb_part, 1);
    {
        DeviceZoneScopedN("ROUTE_PART_MM");
        custom_mm_block<layout, true>(cb_x, cb_w, 0, 0, 0, k_slice, 1);
    }
    custom_mm_block_uninit<layout>(cb_part);
    tile_regs_commit();
    tile_regs_wait();
    pack_tile(0, cb_part);
    tile_regs_release();
    cb_push_back(cb_part, 1);
    cb_pop_front(cb_w, k_slice);
    cb_pop_front(cb_x, k_slice);
}
