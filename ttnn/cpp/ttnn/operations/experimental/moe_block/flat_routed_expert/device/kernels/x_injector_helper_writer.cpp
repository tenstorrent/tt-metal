// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0
//
// x_injector_helper_writer: ships a helper relay's tilized x super-blocks into both primaries' landing rings
// Runs on: x helper relays (p.relays[NR..], one kernel per helper), RISCV_1 (NCRISC), NoC 0
// Responsibilities:
//  - reads tilized super-blocks (L1, CB SB_CB) from x_injector_tilize_compute; no DRAM reads
//  - unicasts each into slot b % LAND_SLOTS of its landing ring on both primary relays (x_injector_writer)
//  - waits for free slots on its CREDIT semaphores (5: primary 0, 6: primary 1, bumped by x_injector_writer),
//    then after the write barrier bumps DATA_SEM (4 or 7) on both primaries

// RT: primary 0 xy, ring address, primary 1 xy, stride, first super-block, then the schedule.
#include "ttnn/cpp/ttnn/operations/experimental/moe_block/common/kernels/moe_block_args.hpp"
#include <stdint.h>
#include "api/dataflow/dataflow_api.h"
#include "api/debug/assert.h"
#include "flat_options.hpp"
#include "expert_schedule.hpp"

void kernel_main() {
    moe_block_args::load();  // (this core's args from the DRAM table, or the runtime args: moe_block_args.hpp)
    constexpr uint32_t sb_cb = get_named_compile_time_arg_val("x_super_block_cb");
    constexpr uint32_t xr = flat_options::x_row_tiles;
    constexpr uint32_t tb = flat_options::x_tile_bytes;
    constexpr uint32_t land_slots = get_named_compile_time_arg_val("x_landing_slots");
    constexpr uint32_t data_sem = get_named_compile_time_arg_val("x_primary_data_sem");
    constexpr uint32_t credit_sem = get_named_compile_time_arg_val("x_helper_credit_sem_0");
    constexpr uint32_t credit_sem_1 = get_named_compile_time_arg_val("x_helper_credit_sem_1");
    constexpr uint32_t sbt = flat_options::super_block_tiles;
    constexpr uint32_t sb_tiles = xr * sbt, sb_bytes = sb_tiles * tb;
    const uint32_t pxy = moe_block_args::arg(0), land = moe_block_args::arg(1), p2xy = moe_block_args::arg(2);
    const uint32_t stride = moe_block_args::arg(3), first = moe_block_args::arg(4);
    ExpertSchedule schedule;
    load_schedule<flat_options::local_experts>(schedule, 5, schedule_scratch(ScratchOwner::Ncrisc));
    to_x_schedule(schedule);
    const uint64_t prim_land = get_noc_addr(pxy >> 16, pxy & 0xFFFF, land);
    const uint64_t prim_data = get_noc_addr(pxy >> 16, pxy & 0xFFFF, get_semaphore(data_sem));
    volatile tt_l1_ptr uint32_t* credit = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_semaphore(credit_sem));
    const uint64_t prim2_land = get_noc_addr(p2xy >> 16, p2xy & 0xFFFF, land);
    const uint64_t prim2_data = get_noc_addr(p2xy >> 16, p2xy & 0xFFFF, get_semaphore(data_sem));
    volatile tt_l1_ptr uint32_t* credit2 = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_semaphore(credit_sem_1));
    constexpr uint32_t nsb = flat_options::super_blocks_per_sub_block;
    const uint32_t total = schedule.total_sub_blocks * nsb;
    for (uint32_t g = first, b = 0; g < total; g += stride, ++b) {
        cb_wait_front(sb_cb, sb_tiles);
        if (b >= land_slots) {
            noc_semaphore_wait_min(credit, b + 1 - land_slots);  // the slot's previous super-block has been sent
            noc_semaphore_wait_min(credit2, b + 1 - land_slots);
        }
        // (row tile major: a short last sub-block's rows are the super-block's first bytes - only those go)
        const uint32_t bytes = sub_block_row_tiles(schedule, g / nsb) * sbt * tb;
        ASSERT(bytes <= sb_bytes);  // (within its landing slot: the schedule and xr are both the x path's)
        noc_async_write(get_read_ptr(sb_cb), prim_land + (b % land_slots) * sb_bytes, bytes);
        noc_async_write(get_read_ptr(sb_cb), prim2_land + (b % land_slots) * sb_bytes, bytes);
        noc_async_write_barrier();
        noc_semaphore_inc(prim_data, 1);
        noc_semaphore_inc(prim2_data, 1);
        cb_pop_front(sb_cb, sb_tiles);
    }
    noc_async_atomic_barrier();
    // leave no NoC transaction in flight (reads, writes, atomics, posted writes): the next program starts clean
    noc_async_full_barrier();
}
