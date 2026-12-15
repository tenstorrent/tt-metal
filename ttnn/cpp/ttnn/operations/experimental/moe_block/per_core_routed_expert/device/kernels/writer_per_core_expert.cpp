// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

// Per-core routed experts, writer. Per unit the reader took (one page each, up to one with no row tiles): the down
// weight blocks of its expert (down_proj [E, H, d], block_tiles hidden rows each, read here so the two weight streams
// use both NoCs), then each output tile-row (32 untilized bf16 rows) to output rows first + 32 m + r, valid rows only.

#include <cstdint>

#include "api/dataflow/dataflow_api.h"
#include "api/dataflow/noc.h"
#include "api/dataflow/circular_buffer.h"
#include "api/core_local_mem.h"
#include "api/tensor/noc_traits.h"
#include "expert_prof.hpp"
#include "work_queue.hpp"

void kernel_main() {
    constexpr uint32_t cb_down = get_named_compile_time_arg_val("cb_down");
    constexpr uint32_t cb_out = get_named_compile_time_arg_val("cb_out");
    constexpr uint32_t cb_plan = get_named_compile_time_arg_val("cb_plan_writer");
    constexpr uint32_t d_tiles = get_named_compile_time_arg_val("d_tiles");
    constexpr uint32_t hidden_tiles = get_named_compile_time_arg_val("hidden_tiles");
    constexpr uint32_t block_tiles = get_named_compile_time_arg_val("block_tiles");
    constexpr uint32_t weight_tile_bytes = get_named_compile_time_arg_val("weight_tile_bytes");

    constexpr auto down_args = TensorAccessorArgs<0>();
    constexpr auto out_args = TensorAccessorArgs<down_args.next_compile_time_args_offset()>();

    constexpr uint32_t ROW_BYTES = d_tiles * 32 * 2;
    constexpr uint32_t DN_TILES = block_tiles * d_tiles;
    constexpr uint32_t FIRST_BLOCK = get_named_compile_time_arg_val("first_block");
    constexpr uint32_t NUM_BLOCKS = get_named_compile_time_arg_val("num_blocks");

    const auto down_acc = TensorAccessor(down_args, get_common_arg_val<uint32_t>(0), weight_tile_bytes);
    const auto out_acc = TensorAccessor(out_args, get_common_arg_val<uint32_t>(1), ROW_BYTES);

    constexpr bool PROF = get_named_compile_time_arg_val("prof") != 0;
    // slots: 2 waits for a unit page, 3 waits for a down block's room, 4 down reads, 5 waits for output rows,
    // 6 output writes
    expert_prof::Counters<PROF> pc;
    constexpr uint32_t BATCHES = get_named_compile_time_arg_val("batches");
    constexpr uint32_t dealer_x = get_named_compile_time_arg_val("dealer_x");
    constexpr uint32_t dealer_y = get_named_compile_time_arg_val("dealer_y");
    constexpr uint32_t num_cores = get_named_compile_time_arg_val("num_cores");

    Noc noc;
    CircularBuffer cbdn(cb_down), cbo(cb_out), cbplan(cb_plan);
    // the dealer's batch counters (work_queue.hpp): cb_queue sits at the same L1 address on every core
    const uint32_t done_l1 =
        CircularBuffer(get_named_compile_time_arg_val("cb_queue")).get_write_ptr() + work_queue::done_offset(num_cores);
    while (true) {
        pc.mark();
        cbplan.wait_front(1);
        pc.add(2);
        invalidate_l1_cache();  // the unit page was written by the reader (another RISC)
        volatile tt_l1_ptr uint32_t* unit = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(cbplan.get_read_ptr());
        const uint32_t e = unit[0], first = unit[1], mt = unit[2], rows = unit[3], batch = unit[4];
        cbplan.pop_front(1);
        if (mt == 0) {
            break;
        }
        for (uint32_t j = 0; j < NUM_BLOCKS; ++j) {
            pc.mark();
            cbdn.reserve_back(DN_TILES);
            pc.add(3);
            const uint32_t page = (e * hidden_tiles + (FIRST_BLOCK + j) * block_tiles) * d_tiles;
            for (uint32_t i = 0; i < DN_TILES; ++i) {
                noc.async_read(
                    down_acc, cbdn, weight_tile_bytes, {.page_id = page + i}, {.offset_bytes = i * weight_tile_bytes});
            }
            noc.async_read_barrier();
            cbdn.push_back(DN_TILES);
            pc.add(4);
        }
        for (uint32_t m = 0; m < mt; ++m) {
            pc.mark();
            cbo.wait_front(d_tiles);
            pc.add(5);
            const uint32_t left = rows - m * 32;
            const uint32_t valid = left < 32 ? left : 32;
            const uint32_t base = first + m * 32;
            for (uint32_t r = 0; r < valid; ++r) {
                noc.async_write(cbo, out_acc, ROW_BYTES, {.offset_bytes = r * ROW_BYTES}, {.page_id = base + r});
            }
            noc.async_write_barrier();
            cbo.pop_front(d_tiles);
            pc.add(6);
        }
        if constexpr (BATCHES > 0) {
            // the unit's rows have landed (write barrier above): count it on the dealer
            noc_semaphore_inc(
                get_noc_addr(dealer_x, dealer_y, done_l1 + batch * work_queue::kRecordBytes), 1);
        }
    }
    if constexpr (BATCHES > 0) {
        noc_async_atomic_barrier();
    }
    // a consumer in the same program (ExpertConsumerSignal): this core's output rows have landed (write barriers
    // above); one increment of consumer_sem on each consumer core (common args 2 ..)
    if constexpr (get_named_compile_time_arg_val("consumer_signal") != 0) {
        constexpr uint32_t consumer_sem = get_named_compile_time_arg_val("consumer_sem");
        for (uint32_t c = 0; c < get_named_compile_time_arg_val("num_consumer_cores"); ++c) {
            const uint32_t xy = get_common_arg_val<uint32_t>(2 + c);
            noc_semaphore_inc(get_noc_addr(xy & 0xFFFF, xy >> 16, get_semaphore(consumer_sem)), 1);
        }
        noc_async_atomic_barrier();
    }
    pc.end();
    if constexpr (PROF) {
        EXPERT_PROF_EMIT(pc);
    }
}
