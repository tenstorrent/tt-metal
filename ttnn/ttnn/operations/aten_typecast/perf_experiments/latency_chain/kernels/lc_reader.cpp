// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0

// latency_chain bake-off — the op's reader (aten_typecast_reader.cpp) with the reader lever as a compile-time switch.
// Switch off = the op's reader (same trid ring, same zones).
//
//   LC_R_LEAN  get the first read on the wire sooner:
//              * block 0 is issued with no cb_reserve_back: the CB is empty at kernel start, so the reserve of block 0
//                is satisfied by construction, and its landing slot is the CB region start (get_write_ptr before any
//                push);
//              * the trid ring advances by increment-and-wrap instead of `block % read_depth` (a runtime division);
//              * each page goes out on the one-packet read path (a page is far below NOC_MAX_BURST_SIZE), with the
//                same op-to-op read record noc_async_read_page emits.
//   LC_R_LEAN=2 (RECOMMENDED) additionally issues the core's very first page before the rest of the setup (see the
//              kernel below). Measured (BH p150b, (3,50,200)): the first block lands and is pushed 84-98 ns earlier.
//
// Raw dataflow, as the op's reader (no kernel_lib helper streams TensorAccessor pages into a CB). The one-packet path
// uses noc_async_read_one_packet_impl + tensor_accessor::detail::transfer_noc_addr + tt_buf_rw::note_if_bound<kRead>,
// i.e. exactly what noc_async_read_page does minus its any-length loop (the public noc_async_read_one_packet would
// record the kernel as OPAQUE for op-to-op R/W inference).

#include <cstdint>

#include "api/dataflow/dataflow_api.h"
#include "ttnn/cpp/ttnn/kernel_lib/local_copy_helpers_dataflow.hpp"
#include "ttnn/cpp/ttnn/kernel_lib/perf_instrumentation.hpp"
#include "../../../kernels/aten_typecast_page_walk.hpp"

// Profiler-marker cost probe (diagnostic only): LC_MK = number of empty zones (2 markers each) inserted on this RISC's
// critical path. Never part of a graduated variant.
#ifndef LC_MK_R
#define LC_MK_R 0
#endif
#define LC_MK_ONE(i)                       \
    if constexpr (LC_MK_R > i) {           \
        MaybeDeviceZoneScope("lc_mk_" #i); \
    }
#define LC_MK_ALL() LC_MK_ONE(0) LC_MK_ONE(1) LC_MK_ONE(2) LC_MK_ONE(3)

#ifndef LC_R_LEAN
#define LC_R_LEAN 0
#endif

#if LC_R_LEAN == 2
// LC_R_LEAN=2: LC_R_LEAN=1 plus the core's very first page goes out before the rest of the setup. The zones open first
// (the same two markers precede the first issue as in the op), then only x_addr and the walk's first page id are read
// (seg0_page: every core owns >= 1 page, and the walk starts there), the read is issued into the CB region start with
// trid 1, and only then are the other runtime args read and the walk built (it skips the page already issued).
void kernel_main() {
    constexpr uint32_t cb_input_tiles = get_compile_time_arg_val(0);
    constexpr uint32_t in_page_bytes = get_compile_time_arg_val(1);
    constexpr auto x_args = TensorAccessorArgs<2>();
    constexpr uint32_t walk_group = get_named_compile_time_arg_val("walk_group");
    constexpr uint32_t walk_skip = get_named_compile_time_arg_val("walk_skip");
    const Noc noc;
    uint32_t num_blocks;
    uint32_t read_depth;
    uint32_t block_tiles;

    MaybeDeviceZoneScope("reader_total");
    {
        MaybeDeviceZoneScope("reader_issue");
        LC_MK_ALL()
        const auto x_accessor = TensorAccessor(x_args, get_arg_val<uint32_t>(0), in_page_bytes);
        auto read_page = [&](uint32_t page, uint32_t l1_addr) {
#ifdef ATEN_TYPECAST_ABLATE_READS
            (void)page;
            (void)l1_addr;
#else
            tt_buf_rw::note_if_bound<tt_buf_rw::kRead, std::decay_t<decltype(x_accessor)>>();
            noc_async_read_one_packet_impl<false>(
                tensor_accessor::detail::transfer_noc_addr(x_accessor, page, 0, noc_index), l1_addr, in_page_bytes);
#endif
        };
        const uint32_t cb_start = get_write_ptr(cb_input_tiles);  // before any push: the CB region's start
        dataflow_kernel_lib::set_read_trid(noc, 1);
        read_page(get_arg_val<uint32_t>(5), cb_start);  // the walk's first page (PageWalk arg 0 = seg0_page)

        num_blocks = get_arg_val<uint32_t>(1);
        block_tiles = get_arg_val<uint32_t>(2);
        const uint32_t cb_blocks = get_arg_val<uint32_t>(3);
        read_depth = get_arg_val<uint32_t>(4);
        aten_typecast::PageWalk<walk_group, walk_skip> walk(5);
        ASSERT(read_depth >= 1 && read_depth <= NOC_MAX_TRANSACTION_ID && read_depth <= cb_blocks);
        const uint32_t block_bytes = block_tiles * in_page_bytes;
        const uint32_t cb_bytes = cb_blocks * block_bytes;
        const uint32_t cb_end = cb_start + cb_bytes;
        auto slot = [=](uint32_t from, uint32_t j) {
            const uint32_t a = from + j * block_bytes;
            return a >= cb_end ? a - cb_bytes : a;
        };
        uint32_t remaining = walk.total();
        (void)walk.next();  // the page issued above
        {
            const uint32_t extent = remaining < block_tiles ? remaining : block_tiles;
            uint32_t l1_addr = cb_start + in_page_bytes;
            for (uint32_t i = 1; i < extent; ++i) {
                read_page(walk.next(), l1_addr);
                l1_addr += in_page_bytes;
            }
            remaining -= extent;
        }
        uint32_t trid = 1;
        for (uint32_t block = 1; block < num_blocks; ++block) {
            trid = trid == read_depth ? 1 : trid + 1;  // (block % read_depth) + 1
            if (block >= read_depth) {
                dataflow_kernel_lib::async_read_barrier_with_trid(noc, trid);
                cb_push_back(cb_input_tiles, block_tiles);
            }
            const uint32_t in_flight = block < read_depth ? block : read_depth - 1;
            cb_reserve_back(cb_input_tiles, (in_flight + 1) * block_tiles);
            dataflow_kernel_lib::set_read_trid(noc, trid);
            const uint32_t extent = remaining < block_tiles ? remaining : block_tiles;
            uint32_t l1_addr = slot(get_write_ptr(cb_input_tiles), in_flight);
            for (uint32_t i = 0; i < extent; ++i) {
                read_page(walk.next(), l1_addr);
                l1_addr += in_page_bytes;
            }
            remaining -= extent;
        }
    }
    {
        MaybeDeviceZoneScope("reader_drain");
        const uint32_t to_drain = num_blocks < read_depth ? num_blocks : read_depth;
        for (uint32_t d = 0; d < to_drain; ++d) {
            dataflow_kernel_lib::async_read_barrier_with_trid(noc, ((num_blocks - to_drain + d) % read_depth) + 1);
            cb_push_back(cb_input_tiles, block_tiles);
        }
    }
    dataflow_kernel_lib::set_read_trid(noc, 0);
}
#else
void kernel_main() {
    constexpr uint32_t cb_input_tiles = get_compile_time_arg_val(0);
    constexpr uint32_t in_page_bytes = get_compile_time_arg_val(1);
    constexpr auto x_args = TensorAccessorArgs<2>();

    const uint32_t x_addr = get_arg_val<uint32_t>(0);
    const uint32_t num_blocks = get_arg_val<uint32_t>(1);
    const uint32_t block_tiles = get_arg_val<uint32_t>(2);
    const uint32_t cb_blocks = get_arg_val<uint32_t>(3);
    const uint32_t read_depth = get_arg_val<uint32_t>(4);
    constexpr uint32_t walk_group = get_named_compile_time_arg_val("walk_group");
    constexpr uint32_t walk_skip = get_named_compile_time_arg_val("walk_skip");
    aten_typecast::PageWalk<walk_group, walk_skip> walk(5);
    ASSERT(read_depth >= 1 && read_depth <= NOC_MAX_TRANSACTION_ID && read_depth <= cb_blocks);
    ASSERT(block_tiles <= NOC_MAX_TRANSACTION_ID_COUNT);

    const auto x_accessor = TensorAccessor(x_args, x_addr, in_page_bytes);
    const Noc noc;  // this RISC's default NoC: the one noc_async_read_page issues on

    const uint32_t block_bytes = block_tiles * in_page_bytes;
    const uint32_t cb_bytes = cb_blocks * block_bytes;
    const uint32_t cb_start = get_write_ptr(cb_input_tiles);  // before any push: the CB region's start
    const uint32_t cb_end = cb_start + cb_bytes;
    auto slot = [=](uint32_t from, uint32_t j) {
        const uint32_t a = from + j * block_bytes;
        return a >= cb_end ? a - cb_bytes : a;
    };

#if LC_R_LEAN
    auto read_page = [&](uint32_t page, uint32_t l1_addr) {
#ifdef ATEN_TYPECAST_ABLATE_READS
        (void)page;
        (void)l1_addr;
#else
        tt_buf_rw::note_if_bound<tt_buf_rw::kRead, std::decay_t<decltype(x_accessor)>>();
        noc_async_read_one_packet_impl<false>(
            tensor_accessor::detail::transfer_noc_addr(x_accessor, page, 0, noc_index), l1_addr, in_page_bytes);
#endif
    };
#endif

    MaybeDeviceZoneScope("reader_total");
    uint32_t remaining = walk.total();
    {
        // (this comment line keeps the zone's 16-bit source-location hash clear of the op writer's writer_barrier)
        MaybeDeviceZoneScope("reader_issue");
        LC_MK_ALL()
#if LC_R_LEAN
        // Block 0: the CB is empty at kernel start (reserve trivially satisfied), trid 1, lands at the region start.
        dataflow_kernel_lib::set_read_trid(noc, 1);
        {
            const uint32_t extent = remaining < block_tiles ? remaining : block_tiles;
            uint32_t l1_addr = cb_start;
            for (uint32_t i = 0; i < extent; ++i) {
                read_page(walk.next(), l1_addr);
                l1_addr += in_page_bytes;
            }
            remaining -= extent;
        }
        uint32_t trid = 1;
        for (uint32_t block = 1; block < num_blocks; ++block) {
            trid = trid == read_depth ? 1 : trid + 1;  // (block % read_depth) + 1
            if (block >= read_depth) {
                dataflow_kernel_lib::async_read_barrier_with_trid(noc, trid);
                cb_push_back(cb_input_tiles, block_tiles);
            }
            const uint32_t in_flight = block < read_depth ? block : read_depth - 1;
            cb_reserve_back(cb_input_tiles, (in_flight + 1) * block_tiles);
            dataflow_kernel_lib::set_read_trid(noc, trid);
            const uint32_t extent = remaining < block_tiles ? remaining : block_tiles;
            uint32_t l1_addr = slot(get_write_ptr(cb_input_tiles), in_flight);
            for (uint32_t i = 0; i < extent; ++i) {
                read_page(walk.next(), l1_addr);
                l1_addr += in_page_bytes;
            }
            remaining -= extent;
        }
#else
        for (uint32_t block = 0; block < num_blocks; ++block) {
            const uint32_t trid = (block % read_depth) + 1;
            if (block >= read_depth) {
                dataflow_kernel_lib::async_read_barrier_with_trid(noc, trid);
                cb_push_back(cb_input_tiles, block_tiles);
            }
            const uint32_t in_flight = block < read_depth ? block : read_depth - 1;
            cb_reserve_back(cb_input_tiles, (in_flight + 1) * block_tiles);
            dataflow_kernel_lib::set_read_trid(noc, trid);
            const uint32_t extent = remaining < block_tiles ? remaining : block_tiles;
            uint32_t l1_addr = slot(get_write_ptr(cb_input_tiles), in_flight);
            for (uint32_t i = 0; i < extent; ++i) {
#ifdef ATEN_TYPECAST_ABLATE_READS
                (void)walk.next();
#else
                noc_async_read_page(walk.next(), x_accessor, l1_addr);
#endif
                l1_addr += in_page_bytes;
            }
            remaining -= extent;
        }
#endif
    }
    {
        MaybeDeviceZoneScope("reader_drain");
        const uint32_t to_drain = num_blocks < read_depth ? num_blocks : read_depth;
        for (uint32_t d = 0; d < to_drain; ++d) {
            dataflow_kernel_lib::async_read_barrier_with_trid(noc, ((num_blocks - to_drain + d) % read_depth) + 1);
            cb_push_back(cb_input_tiles, block_tiles);
        }
    }
    dataflow_kernel_lib::set_read_trid(noc, 0);
}
#endif  // LC_R_LEAN == 2
