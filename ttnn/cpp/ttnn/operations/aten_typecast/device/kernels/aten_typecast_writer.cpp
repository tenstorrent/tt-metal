// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0

// aten_typecast writer (BRISC / NoC1) — block operation `store_block`.
//
// Drains cb_output_tiles one block of block_tiles pages per CB handshake, as soon as compute publishes it (compute
// pushes per block, so the writer starts after the core's first block, not after its whole assignment). All of a
// block's writes are issued back to back, then ONE writes-flushed wait (the L1 source may be reused once flushed)
// before the pop, and one write barrier at the end of the kernel. The final block writes only its valid pages but
// waits / pops the nominal block_tiles (ring closure).
//
// Tail latency (Perf 2, latency_chain): the first page's NoC address and L1 source (the CB region start: nothing is
// popped yet) are computed before the first wait, so only the issue is left once compute publishes; the loop does not
// re-wait block 0 (writer_wait_first did); every page goes out as one NoC packet (aten_typecast_page_io.hpp); and the
// final block is not flushed — nothing reuses its slot, and the final barrier waits for every write's ack, which
// implies its data has left L1. Measured on 1-tile-per-core cells (BH p150b): block seen -> barrier done 408 -> 354 ns.
//
// Page walk: the reader's aten_typecast::PageWalk over the identical runtime-arg words, so the CB slot the reader
// filled for a page is written back to that same page id (bank stagger / bank-major ranges, see the reader).
//
// The source CB is a compile-time arg so a future `dm_copy` regime can point it at cb_input_tiles directly.
//
// Raw dataflow (no kernel_lib helper streams CB pages into TensorAccessor pages; op_design.md -> API Mapping).

#include <cstdint>

#include "api/dataflow/dataflow_api.h"
#include "ttnn/cpp/ttnn/kernel_lib/perf_instrumentation.hpp"
#include "aten_typecast_page_io.hpp"
#include "aten_typecast_page_walk.hpp"
#include "aten_typecast_args.hpp"

void kernel_main() {
    using namespace aten_typecast;
    constexpr uint32_t cb_output_tiles = get_compile_time_arg_val(writer_ct::CB_OUTPUT);
    constexpr uint32_t out_page_bytes = get_compile_time_arg_val(writer_ct::OUT_PAGE_BYTES);
    constexpr auto out_args = TensorAccessorArgs<writer_ct::COUNT>();

    const uint32_t out_addr = get_common_arg_val<uint32_t>(writer_common::OUT_ADDR);
    const uint32_t num_blocks = get_arg_val<uint32_t>(writer_rt::NUM_BLOCKS);
    const uint32_t block_tiles = get_common_arg_val<uint32_t>(writer_common::BLOCK_TILES);
    constexpr uint32_t walk_group = get_named_compile_time_arg_val(WALK_GROUP_NAME);
    constexpr uint32_t walk_skip = get_named_compile_time_arg_val(WALK_SKIP_NAME);
    aten_typecast::PageWalk<walk_group, walk_skip> walk(writer_rt::WALK);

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

    uint32_t remaining = walk.total();  // before the first next()
    // Block 0's first page, while compute has nothing published yet (every core owns >= 1 page).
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
            if (block + 1 != num_blocks) {
                noc_async_writes_flushed();  // the slot is reused by a later block; the final barrier covers the last
            }
            cb_pop_front(cb_output_tiles, block_tiles);
            remaining -= extent;
        }
    }
    {
        MaybeDeviceZoneScope("writer_barrier");
        noc_async_write_barrier();
    }
}
