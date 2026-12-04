// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0

// latency_chain bake-off — the op's writer (aten_typecast_writer.cpp) with the writer levers as compile-time switches.
// Switches off = the op's writer (same zones).
//
//   LC_W_NOFLUSH_LAST  no noc_async_writes_flushed() on the final block: nothing reuses the final block's L1 slot
//                      (compute pushes no further block), and the final noc_async_write_barrier() waits for every
//                      write's ack, which implies its data has left L1. The pop stays (the CB lifecycle is unchanged).
//   LC_W_LEAN          per-page issue cost: each page goes out on the one-packet write path (a page is far below
//                      NOC_MAX_BURST_SIZE) with the same op-to-op write record noc_async_write_page emits, and the
//                      loop's cb_wait_front of block 0 is skipped (writer_wait_first already waited for it).
//                      LC_W_LEAN=2 also computes block 0's first page NoC address (and its L1 source) before the first
//                      wait, so only the issue remains after compute publishes.
//
// RECOMMENDED: LC_W_NOFLUSH_LAST=1 + LC_W_LEAN=2. Measured (BH p150b, (3,50,200)): writer window (block seen -> barrier
// done) 408 -> 354 ns int32->bf16, 409 -> 367 ns bf16->f8; LC_W_LEAN=1 + no-flush alone is about half of that.
//
// Raw dataflow, as the op's writer (no kernel_lib helper streams CB pages into TensorAccessor pages). The one-packet
// path uses noc_async_write_one_packet_impl + tensor_accessor::detail::transfer_noc_addr +
// tt_buf_rw::note_if_bound<kWrite>, exactly what noc_async_write_page does minus its any-length loop.

#include <cstdint>

#include "api/dataflow/dataflow_api.h"
#include "ttnn/cpp/ttnn/kernel_lib/perf_instrumentation.hpp"
#include "../../../kernels/aten_typecast_page_walk.hpp"

// Profiler-marker cost probe (diagnostic only): LC_MK = number of empty zones (2 markers each) inserted on this RISC's
// critical path. Never part of a graduated variant.
#ifndef LC_MK_W
#define LC_MK_W 0
#endif
#define LC_MK_ONE(i)                       \
    if constexpr (LC_MK_W > i) {           \
        MaybeDeviceZoneScope("lc_mk_" #i); \
    }
#define LC_MK_ALL() LC_MK_ONE(0) LC_MK_ONE(1) LC_MK_ONE(2) LC_MK_ONE(3)

#ifndef LC_W_NOFLUSH_LAST
#define LC_W_NOFLUSH_LAST 0
#endif
#ifndef LC_W_LEAN
#define LC_W_LEAN 0
#endif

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

    uint32_t remaining = walk.total();  // valid only before the first next()
#if LC_W_LEAN == 2
    // Block 0's first page: its NoC address and its L1 source (the CB region start: nothing is popped yet) are known
    // before compute publishes anything, so they are computed while the writer would otherwise idle.
    const uint32_t first_src = get_read_ptr(cb_output_tiles);
    const uint64_t first_dst = tensor_accessor::detail::transfer_noc_addr(out_accessor, walk.next(), 0, noc_index);
#endif
    MaybeDeviceZoneScope("writer_total");
    {
        MaybeDeviceZoneScope("writer_wait_first");
        cb_wait_front(cb_output_tiles, block_tiles);
    }
    LC_MK_ALL() {
        MaybeDeviceZoneScope("writer_stream");
        for (uint32_t block = 0; block < num_blocks; ++block) {
            const uint32_t extent = remaining < block_tiles ? remaining : block_tiles;
#if LC_W_LEAN
            if (block != 0) {
                cb_wait_front(cb_output_tiles, block_tiles);
            }
#else
            cb_wait_front(cb_output_tiles, block_tiles);
#endif
            uint32_t l1_addr = get_read_ptr(cb_output_tiles);
            uint32_t i = 0;
#if LC_W_LEAN == 2
            if (block == 0) {
#ifndef ATEN_TYPECAST_ABLATE_WRITES
                tt_buf_rw::note_if_bound<tt_buf_rw::kWrite, std::decay_t<decltype(out_accessor)>>();
                noc_async_write_one_packet_impl<false, false>(first_src, first_dst, out_page_bytes);
#endif
                l1_addr += out_page_bytes;
                i = 1;
            }
#endif
            for (; i < extent; ++i) {
#ifdef ATEN_TYPECAST_ABLATE_WRITES
                (void)walk.next();
#elif LC_W_LEAN
                tt_buf_rw::note_if_bound<tt_buf_rw::kWrite, std::decay_t<decltype(out_accessor)>>();
                noc_async_write_one_packet_impl<false, false>(
                    l1_addr,
                    tensor_accessor::detail::transfer_noc_addr(out_accessor, walk.next(), 0, noc_index),
                    out_page_bytes);
#else
                noc_async_write_page(walk.next(), out_accessor, l1_addr);
#endif
                l1_addr += out_page_bytes;
            }
#if LC_W_NOFLUSH_LAST
            if (block + 1 != num_blocks) {
                noc_async_writes_flushed();
            }
#else
            noc_async_writes_flushed();
#endif
            cb_pop_front(cb_output_tiles, block_tiles);
            remaining -= extent;
        }
    }
    {
        MaybeDeviceZoneScope("writer_barrier");
        noc_async_write_barrier();
    }
}
