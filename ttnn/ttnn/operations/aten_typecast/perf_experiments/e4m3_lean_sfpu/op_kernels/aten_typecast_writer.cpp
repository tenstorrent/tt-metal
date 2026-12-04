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
// Page walk: the reader's aten_typecast::PageWalk over the identical runtime-arg words, so the CB slot the reader
// filled for a page is written back to that same page id (bank stagger / bank-major ranges, see the reader).
//
// The source CB is a compile-time arg so a future `dm_copy` regime can point it at cb_input_tiles directly.
//
// Raw dataflow (no kernel_lib helper streams CB pages into TensorAccessor pages; op_design.md -> API Mapping).

// e4m3_lean_sfpu copy: the same zones under an "e4l_" prefix, so the device profiler never sees two source
// locations (this copy and the op's own kernel) with one zone name.
#define MaybeDeviceZoneScope(name) DeviceZoneScopedN("e4l_" name)
#include <cstdint>

#include "api/dataflow/dataflow_api.h"
#include "ttnn/cpp/ttnn/kernel_lib/perf_instrumentation.hpp"
#include "aten_typecast_page_walk.hpp"

void kernel_main() {
    constexpr uint32_t cb_output_tiles = get_compile_time_arg_val(0);
    constexpr uint32_t out_page_bytes = get_compile_time_arg_val(1);
    constexpr auto out_args = TensorAccessorArgs<2>();

    const uint32_t out_addr = get_arg_val<uint32_t>(0);
    const uint32_t num_blocks = get_arg_val<uint32_t>(1);
    const uint32_t block_tiles = get_arg_val<uint32_t>(2);
    constexpr uint32_t walk_group = get_named_compile_time_arg_val("walk_group");
    constexpr uint32_t walk_skip = get_named_compile_time_arg_val("walk_skip");
    aten_typecast::PageWalk<walk_group, walk_skip> walk(3);

    const auto out_accessor = TensorAccessor(out_args, out_addr, out_page_bytes);

    MaybeDeviceZoneScope("writer_total");
    {
        // Starvation before the first output block (read latency + first convert); the loop's wait on block 0 then
        // returns at once. Every core owns at least one block (seg0_count >= 1).
        MaybeDeviceZoneScope("writer_wait_first");
        cb_wait_front(cb_output_tiles, block_tiles);
    }
    uint32_t remaining = walk.total();
    {
        MaybeDeviceZoneScope("writer_stream");
        for (uint32_t block = 0; block < num_blocks; ++block) {
            const uint32_t extent = remaining < block_tiles ? remaining : block_tiles;
            cb_wait_front(cb_output_tiles, block_tiles);
            uint32_t l1_addr = get_read_ptr(cb_output_tiles);
            for (uint32_t i = 0; i < extent; ++i) {
#ifdef ATEN_TYPECAST_ABLATE_WRITES
                (void)walk.next();
#else
                noc_async_write_page(walk.next(), out_accessor, l1_addr);
#endif
                l1_addr += out_page_bytes;
            }
            noc_async_writes_flushed();
            cb_pop_front(cb_output_tiles, block_tiles);
            remaining -= extent;
        }
    }
    {
        MaybeDeviceZoneScope("writer_barrier");
        noc_async_write_barrier();
    }
}
