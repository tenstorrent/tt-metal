// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

// gen_move — memory_config change ("relayout"), writer half (BRISC). Writes this core's pages
// [start, start + n) to the output through its TensorAccessor. In two-phase mode the
// coordinator (is_coord) first waits for every core's `arrive`, then raises every core's
// `release`; every writer waits for its `release` before its first write. See the reader.

#include <stdint.h>

#include "api/dataflow/dataflow_api.h"
#include "gen_move_zone.hpp"

void kernel_main() {
    constexpr uint32_t cb_stage = get_compile_time_arg_val(0);
    constexpr uint32_t block_pages = get_compile_time_arg_val(1);
    constexpr uint32_t two_phase = get_compile_time_arg_val(2);
    constexpr uint32_t page_bytes = get_compile_time_arg_val(3);
    constexpr uint32_t slot_stride = get_compile_time_arg_val(4);
    constexpr uint32_t sem_arrive = get_compile_time_arg_val(5);
    constexpr uint32_t sem_release = get_compile_time_arg_val(6);
    constexpr auto dst_args = TensorAccessorArgs<7>();

    const uint32_t dst_addr = get_common_arg_val<uint32_t>(0);
    const uint32_t start = get_arg_val<uint32_t>(0);
    const uint32_t n = get_arg_val<uint32_t>(1);
    const uint32_t page_stride = get_common_arg_val<uint32_t>(1);  // 1: contiguous share; ncores: round-robin
    const uint32_t is_coord = get_arg_val<uint32_t>(2);

    if constexpr (two_phase == 1) {  // stash mode (2) streams: its reader holds the barrier
        G6_ZONE("G6_MOVE_RELAYOUT_BARRIER");
        if (is_coord) {
            // RT args 3.. : num_cores, then (noc_x, noc_y) of every participating core.
            const uint32_t num_cores = get_arg_val<uint32_t>(3);
            volatile tt_l1_ptr uint32_t* arrive =
                reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_semaphore(sem_arrive));
            noc_semaphore_wait(arrive, num_cores);
            const uint32_t release_addr = get_semaphore(sem_release);
            for (uint32_t c = 0; c < num_cores; ++c) {
                const uint32_t x = get_arg_val<uint32_t>(4 + 2 * c);
                const uint32_t y = get_arg_val<uint32_t>(5 + 2 * c);
                noc_semaphore_inc(get_noc_addr(x, y, release_addr), 1);
            }
            noc_async_atomic_barrier();
        }
        volatile tt_l1_ptr uint32_t* release =
            reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_semaphore(sem_release));
        noc_semaphore_wait(release, 1);
    }

    const auto dst = TensorAccessor(dst_args, dst_addr, page_bytes);
    G6_ZONE("G6_MOVE_RELAYOUT_WRITE");
    uint32_t page = start;
    uint32_t left = n;
    while (left > 0) {
        const uint32_t blk = left < block_pages ? left : block_pages;
        cb_wait_front(cb_stage, blk);
        uint32_t l1 = get_read_ptr(cb_stage);
        for (uint32_t i = 0; i < blk; ++i) {
            noc_async_write(l1, dst.get_noc_addr(page), page_bytes);
            l1 += slot_stride;
            page += page_stride;
        }
        noc_async_writes_flushed();
        cb_pop_front(cb_stage, blk);
        left -= blk;
    }
    noc_async_write_barrier();
}
