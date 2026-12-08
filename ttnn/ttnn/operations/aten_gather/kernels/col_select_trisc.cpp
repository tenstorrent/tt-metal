// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

// Perf 2 / I7 (graduated from perf_experiments/col_select_pickers): the three TRISCs as extra pickers of col_select's
// element copy (col_select_pick.hpp).
//
// No LLK call and no Tensix instruction: each TRISC is a plain RISC-V core copying whole elements with loads / stores
// (bits never pass a float path), as the op's gather_trisc.cpp. Per output tile k of this core:
//   wait  the reader's ready count (cb_ready's tiles_received stream register >= k + 1: the tile's sources landed, its
//         plan is written, its cb_out page reserved), fence (drop stale L1-cache lines);
//   pick  units [cum[p], cum[p + 1]) (picker p = 2 + TRISC id) of the tile into its page;
//   done  fence (the stores land), then cb_done0 + id's tiles_received = k + 1.
// The CB bases come from get_tile_address (the unpack TRISC mails them to math / pack); the rings advance one page per
// tile from the base, as the reader's / writer's CB pointers do.
//
// Helper bypass (justification): no kernel_lib / compute-API helper copies single elements, and the compute-API CB
// calls are thread-specific (wait / pop on unpack, reserve / push on pack, none on math), so the three TRISCs cannot
// share one CB handshake: they sync on the CB stream counters directly.

#include <cstdint>

#include "api/compute/common.h"
#include "api/compute/cb_api.h"
#include "api/debug/kernel_profiler.hpp"
#include "col_select_pick.hpp"

#ifndef MaybeDeviceZoneScope
#define MaybeDeviceZoneScope(name) DeviceZoneScopedN(name)
#endif

void kernel_main() {
    constexpr uint32_t cb_out = get_compile_time_arg_val(0);
    constexpr uint32_t cb_plan = get_compile_time_arg_val(1);
    constexpr uint32_t plan_depth = get_compile_time_arg_val(2);
    constexpr uint32_t out_depth = get_compile_time_arg_val(3);
    constexpr uint32_t elem_bytes = get_compile_time_arg_val(4);
    constexpr uint32_t face_row_bytes = get_compile_time_arg_val(5);
    constexpr uint32_t face_bytes = get_compile_time_arg_val(6);
    constexpr uint32_t tile_bytes = get_compile_time_arg_val(7);
    constexpr uint32_t cb_ready = get_compile_time_arg_val(8);
    constexpr uint32_t cb_done0 = get_compile_time_arg_val(9);
    constexpr uint32_t cum2 = get_compile_time_arg_val(10);
    constexpr uint32_t cum3 = get_compile_time_arg_val(11);
    constexpr uint32_t cum4 = get_compile_time_arg_val(12);
    constexpr uint32_t cum5 = get_compile_time_arg_val(13);
    constexpr uint32_t rsplit = get_compile_time_arg_val(14);

#if defined(TRISC_UNPACK)
    constexpr uint32_t tr = 0;
    constexpr uint32_t c_lo = cum2, c_hi = cum3;
#elif defined(TRISC_MATH)
    constexpr uint32_t tr = 1;
    constexpr uint32_t c_lo = cum3, c_hi = cum4;
#else
    constexpr uint32_t tr = 2;
    constexpr uint32_t c_lo = cum4, c_hi = cum5;
#endif

    // every TRISC takes part in the mailbox exchange (get_tile_address) before any early return
    const uint32_t out_base = get_tile_address(cb_out, 0);
    const uint32_t plan_base = get_tile_address(cb_plan, 0);

    const uint32_t tensor_rows = get_arg_val<uint32_t>(0);
    const uint32_t tensor_row_tiles = get_arg_val<uint32_t>(1);
    const uint32_t out_col_tiles = get_arg_val<uint32_t>(2);
    const uint32_t num_ids = get_arg_val<uint32_t>(3);
    const uint32_t core_first_tile = get_arg_val<uint32_t>(4);
    const uint32_t core_num_tiles = get_arg_val<uint32_t>(5);
    if (core_num_tiles == 0) {
        return;
    }
    volatile uint32_t* ready = get_cb_tiles_received_ptr(cb_ready);
    volatile uint32_t* done = get_cb_tiles_received_ptr(cb_done0 + tr);
    for (uint32_t k = 0; k < core_num_tiles; ++k) {
        const cs::Tile t =
            cs::tile_at<rsplit>(core_first_tile + k, out_col_tiles, tensor_row_tiles, tensor_rows, num_ids);
        {
            MaybeDeviceZoneScope("cs_t_wait");
            while (!cs::counter_reached(ready, k + 1)) {
            }
            asm volatile("fence" ::: "memory");
        }
        {
            MaybeDeviceZoneScope("cs_t_pick");
            const uint32_t nu = cs::num_units(t);
            cs::pick_units<elem_bytes, face_row_bytes, face_bytes>(
                plan_base + (k % plan_depth) * cs::PLAN_BYTES,
                out_base + (k % out_depth) * tile_bytes,
                t,
                cs::picker_bound(c_lo, nu),
                cs::picker_bound(c_hi, nu));
        }
        asm volatile("fence" ::: "memory");
        *done = k + 1;
    }
}
