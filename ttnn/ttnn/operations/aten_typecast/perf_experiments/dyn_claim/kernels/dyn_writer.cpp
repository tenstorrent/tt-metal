// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0

// dyn_claim writer (BRISC / NoC1): the op's per-block writer (aten_typecast_writer.cpp) over the static base walk,
// then one block per cb_ctrl_w message {page, run_pos, count} from the reader until a count of 0. It publishes its
// written-block count in a core-local semaphore (the reader's claim throttle).

#include <cstdint>

#include "api/dataflow/dataflow_api.h"
#include "dyn_walk.hpp"

void kernel_main() {
    constexpr uint32_t cb_out = get_compile_time_arg_val(0);
    constexpr uint32_t out_page_bytes = get_compile_time_arg_val(1);
    constexpr uint32_t cb_ctrl_w = get_compile_time_arg_val(2);
    constexpr uint32_t written_sem_id = get_compile_time_arg_val(3);
    constexpr auto out_args = TensorAccessorArgs<4>();
    constexpr uint32_t group = get_named_compile_time_arg_val("walk_group");
    constexpr uint32_t skip = get_named_compile_time_arg_val("walk_skip");

    const uint32_t out_addr = get_arg_val<uint32_t>(0);
    const uint32_t block_tiles = get_arg_val<uint32_t>(1);
    const uint32_t base_blocks = get_arg_val<uint32_t>(2);
    dyn::Walk<group, skip> base(3);

    const auto out_accessor = TensorAccessor(out_args, out_addr, out_page_bytes);
    // blocks written so far, read by this core's reader to throttle its claims (core-local, only this RISC writes it)
    volatile tt_l1_ptr uint32_t* written =
        reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_semaphore(written_sem_id));
    uint32_t written_count = 0;

    auto write_block = [&](auto& walk, uint32_t extent) {
        cb_wait_front(cb_out, block_tiles);
        uint32_t l1_addr = get_read_ptr(cb_out);
        for (uint32_t i = 0; i < extent; ++i) {
            noc_async_write_page(walk.next(), out_accessor, l1_addr);
            l1_addr += out_page_bytes;
        }
        noc_async_writes_flushed();
        cb_pop_front(cb_out, block_tiles);
        *written = ++written_count;
    };

    uint32_t remaining = base.total();
    for (uint32_t b = 0; b < base_blocks; ++b) {
        const uint32_t extent = remaining < block_tiles ? remaining : block_tiles;
        write_block(base, extent);
        remaining -= extent;
    }
    for (;;) {
        cb_wait_front(cb_ctrl_w, 1);
        invalidate_l1_cache();
        volatile tt_l1_ptr uint32_t* msg = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_read_ptr(cb_ctrl_w));
        dyn::Run<group, skip> run{msg[0], msg[1]};
        const uint32_t extent = msg[2];
        cb_pop_front(cb_ctrl_w, 1);
        if (extent == 0) {
            break;
        }
        write_block(run, extent);
    }
    noc_async_write_barrier();
}
