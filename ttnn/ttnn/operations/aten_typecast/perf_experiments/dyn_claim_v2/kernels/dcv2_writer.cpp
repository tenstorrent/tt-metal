// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0

// dyn_claim_v2 writer (BRISC / NoC1): the op's latency_chain writer (kernels/aten_typecast_writer.cpp at e61f0e968ae)
// over the static base, then — only when the core has a pool (has_pools) — one block per cb_ctrl_w message
// {page, run_pos, count} from the reader until a count of 0. ONE code path: has_pools == 0 is the op's writer (first
// page precomputed, no re-wait of block 0, one-packet writes, no flush on the final block).
//
// With a pool the final static block is not known to be the core's last, so it is flushed like every other block
// (and so is every dynamic block: the terminator arrives after it); the final barrier covers the acks either way.
// With a pool the writer publishes its written-block count in the core-local semaphore written_sem_id after every pop
// (the reader's claim throttle); the static-only path skips that store.

#include <cstdint>

#include "api/dataflow/dataflow_api.h"
#include "ttnn/cpp/ttnn/kernel_lib/perf_instrumentation.hpp"
#include "../../../kernels/aten_typecast_page_io.hpp"
#include "../../../kernels/aten_typecast_page_walk.hpp"
#include "dcv2_claim.hpp"

void kernel_main() {
    constexpr uint32_t cb_output_tiles = get_compile_time_arg_val(0);
    constexpr uint32_t out_page_bytes = get_compile_time_arg_val(1);
    constexpr uint32_t cb_ctrl_w = get_compile_time_arg_val(2);
    constexpr uint32_t written_sem_id = get_compile_time_arg_val(3);
    constexpr auto out_args = TensorAccessorArgs<4>();

    const uint32_t out_addr = get_arg_val<uint32_t>(0);
    const uint32_t num_blocks = get_arg_val<uint32_t>(1);
    const uint32_t block_tiles = get_arg_val<uint32_t>(2);
    constexpr uint32_t walk_group = get_named_compile_time_arg_val("walk_group");
    constexpr uint32_t walk_skip = get_named_compile_time_arg_val("walk_skip");
    using Walk = aten_typecast::PageWalk<walk_group, walk_skip>;
    Walk walk(3);
    const uint32_t has_pools = get_arg_val<uint32_t>(3 + Walk::NUM_ARGS);

    const auto out_accessor = TensorAccessor(out_args, out_addr, out_page_bytes);
    auto write_page = [&](uint32_t page, uint64_t dst_noc_addr, uint32_t l1_addr) {
#ifdef ATEN_TYPECAST_ABLATE_WRITES
        (void)page;
        (void)dst_noc_addr;
        (void)l1_addr;
#else
        aten_typecast::write_page<out_page_bytes>(out_accessor, page, dst_noc_addr, l1_addr);
#endif
    };
    // Blocks written so far, read by this core's reader to throttle its claims (core-local, only this RISC writes it).
    volatile tt_l1_ptr uint32_t* written =
        reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_semaphore(written_sem_id));

    uint32_t remaining = walk.total();  // before the first next()
    // Block 0's first page, while compute has nothing published yet (every core's static base owns >= 1 page).
    const uint32_t first_page = walk.next();
    const uint64_t first_dst = aten_typecast::page_noc_addr(out_accessor, first_page);
    const uint32_t first_src = get_read_ptr(cb_output_tiles);

    MaybeDeviceZoneScope("writer_total");
    {
        // Starvation before the first output block (read latency + first convert). Every core owns at least one
        // block (seg0_count >= 1); the loop below does not wait for block 0 again.
        MaybeDeviceZoneScope("writer_wait_first");
        cb_wait_front(cb_output_tiles, block_tiles);
    }
    {
        MaybeDeviceZoneScope("writer_stream");
        for (uint32_t block = 0; block < num_blocks; ++block) {
            const uint32_t extent = remaining < block_tiles ? remaining : block_tiles;
            uint32_t l1_addr;
            uint32_t i = 0;
            if (block == 0) {
                write_page(first_page, first_dst, first_src);
                l1_addr = first_src + out_page_bytes;
                i = 1;
            } else {
                cb_wait_front(cb_output_tiles, block_tiles);
                l1_addr = get_read_ptr(cb_output_tiles);
            }
            for (; i < extent; ++i) {
                const uint32_t page = walk.next();
                write_page(page, aten_typecast::page_noc_addr(out_accessor, page), l1_addr);
                l1_addr += out_page_bytes;
            }
            if (block + 1 != num_blocks || has_pools) {
                noc_async_writes_flushed();  // the slot is reused by a later block; the final barrier covers the last
            }
            cb_pop_front(cb_output_tiles, block_tiles);
            if (has_pools) {
                *written = block + 1;
            }
            remaining -= extent;
        }
        if (has_pools) {
            uint32_t done = num_blocks;
            for (;;) {
                cb_wait_front(cb_ctrl_w, 1);
                volatile tt_l1_ptr uint32_t* msg =
                    reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_read_ptr(cb_ctrl_w));
                // The push can be visible before the message's L1 stores (dcv2_claim.hpp: self-validating slots):
                // re-read the key word until the reader's value has landed; its other words were stored before it.
                uint32_t extent;
                do {
                    dcv2::l1_fence();
                    extent = msg[2];
                } while (extent == dcv2::CTRL_INVALID);
                dcv2::Run<walk_group, walk_skip> run{msg[0], msg[1]};
                cb_pop_front(cb_ctrl_w, 1);
                if (extent == 0) {
                    break;
                }
                cb_wait_front(cb_output_tiles, block_tiles);
                uint32_t l1_addr = get_read_ptr(cb_output_tiles);
                for (uint32_t i = 0; i < extent; ++i) {
                    const uint32_t page = run.next();
                    write_page(page, aten_typecast::page_noc_addr(out_accessor, page), l1_addr);
                    l1_addr += out_page_bytes;
                }
                noc_async_writes_flushed();
                cb_pop_front(cb_output_tiles, block_tiles);
                *written = ++done;
            }
        }
    }
    {
        MaybeDeviceZoneScope("writer_barrier");
        noc_async_write_barrier();
    }
}
