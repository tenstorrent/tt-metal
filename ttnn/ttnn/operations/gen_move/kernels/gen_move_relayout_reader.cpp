// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

// gen_move — memory_config change ("relayout"), reader half (NCRISC).
//
// Output page p <- input page p (same logical page size; the placements differ). This core owns
// pages [start, start + n). Input pages are reached through a TensorAccessor built from the
// input's (released) spec and its former address.
//
//   streaming (TWO_PHASE = 0): source and destination storage cannot overlap; blocks of
//       BLOCK_PAGES pages flow through the cb_stage ring to the writer.
//   two-phase (TWO_PHASE = 1): they may overlap, so no core may write before every core has
//       read. The whole share is read into cb_stage (sized for it), then this core reports to the
//       coordinator (semaphore `arrive` on the coordinator core); the writers start only after
//       the coordinator saw every core arrive.
//   stash (TWO_PHASE = 2; L1-interleaved source, one bank per core, every bank core in the
//       grid): each core first copies its own bank's source region [src, src + B_src) into
//       cb_stash (same L1 address on every core), reports `arrive`, and waits for `release`,
//       which the coordinator multicasts once every core arrived. From then on the source is
//       read from the stashes (the same accessor, based at the stash address) and streams
//       through cb_stage like the streaming mode, so the writes may overwrite the source freely.

#include <stdint.h>

#include "api/dataflow/dataflow_api.h"
#include "gen_move_stash.hpp"
#include "gen_move_zone.hpp"

void kernel_main() {
    constexpr uint32_t cb_stage = get_compile_time_arg_val(0);
    constexpr uint32_t block_pages = get_compile_time_arg_val(1);
    constexpr uint32_t two_phase = get_compile_time_arg_val(2);
    constexpr uint32_t page_bytes = get_compile_time_arg_val(3);
    constexpr uint32_t slot_stride = get_compile_time_arg_val(4);
    constexpr uint32_t sem_arrive = get_compile_time_arg_val(5);
    constexpr uint32_t sem_release = get_compile_time_arg_val(6);
    constexpr uint32_t cb_stash = get_compile_time_arg_val(7);
    constexpr uint32_t stash_bytes = get_compile_time_arg_val(8);  // B_src (stash mode)
    constexpr auto src_args = TensorAccessorArgs<9>();
    constexpr bool stash = two_phase == 2;

    const uint32_t src_addr = get_common_arg_val<uint32_t>(0);
    const uint32_t start = get_arg_val<uint32_t>(0);
    const uint32_t n = get_arg_val<uint32_t>(1);
    const uint32_t page_stride = get_common_arg_val<uint32_t>(1);  // 1: contiguous share; ncores: round-robin
    const uint32_t coord_x = get_arg_val<uint32_t>(2);
    const uint32_t coord_y = get_arg_val<uint32_t>(3);

    uint32_t read_base = src_addr;
    if constexpr (stash) {
        read_base = get_write_ptr(cb_stash);
        gen_move::stash_and_sync<sem_arrive, sem_release>(
            src_addr, read_base, stash_bytes, coord_x, coord_y, /*rt_base=*/4, /*wait=*/true);
    }
    const auto src = TensorAccessor(src_args, read_base, page_bytes);
    {
        G6_ZONE("G6_MOVE_RELAYOUT_READ");
        uint32_t page = start;
        uint32_t left = n;
        while (left > 0) {
            const uint32_t blk = left < block_pages ? left : block_pages;
            cb_reserve_back(cb_stage, blk);
            uint32_t l1 = get_write_ptr(cb_stage);
            for (uint32_t i = 0; i < blk; ++i) {
                noc_async_read(src.get_noc_addr(page), l1, page_bytes);
                l1 += slot_stride;
                page += page_stride;
            }
            noc_async_read_barrier();
            cb_push_back(cb_stage, blk);
            left -= blk;
        }
    }
    if constexpr (two_phase == 1) {
        G6_ZONE("G6_MOVE_RELAYOUT_ARRIVE");
        noc_semaphore_inc(get_noc_addr(coord_x, coord_y, get_semaphore(sem_arrive)), 1);
        noc_async_atomic_barrier();
    }
}
