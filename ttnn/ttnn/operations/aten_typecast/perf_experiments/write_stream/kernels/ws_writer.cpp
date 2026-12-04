// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0

// write_stream bake-off writer: the op's kernels/aten_typecast_writer.cpp at e61f0e968ae (BRISC / NoC1), with the
// write-stream levers behind defines. All switches off = the op's writer, instruction for instruction.
//
//   WS_FLUSH = 0  the op: noc_async_writes_flushed() after every block but the last.
//            = 1  flush a block only when a later block reuses its CB slot (block + WS_CB_BLOCKS < num_blocks). When a
//                 core's whole assignment fits the CB (every golden / prefill cell) nothing is ever flushed: compute
//                 never writes a slot twice, and the final barrier implies every write's data has left L1.
//            = 2  1 + per-block write trids (1, 2 alternating) on the writer's NoC, pop lagged one block: block k is
//                 issued, THEN block k-1's trid is flush-waited and k-1 popped (a slot-reused block only).
//   WS_XNOC = 1   per-page NoC choice: a page whose DRAM bank's bit is set in runtime arg WS_MASK_ARG is written on the
//                 OTHER NoC (NoC0, the reader's), so it takes the shorter column route (NoC0 runs east, NoC1 west).
//                 Raw issue on that NoC's BRISC write cmd buf with write trid WS_XNOC_TRID; flush / barrier by that
//                 trid (NIU_MST_*_ID(trid) status registers: no software counter for the other NoC is needed). The
//                 reader (NCRISC) only reads on NoC0 (its read cmd buf, trids 1..read_depth <= 4), so neither the cmd
//                 buf nor the trid is shared.
//   WS_NB         DRAM bank count (interleaved page p sits on bank p % WS_NB)
//   WS_CB_BLOCKS  cb_depth_blocks (core-uniform)
//
// Raw NoC (WS_XNOC): no dataflow API issues on the non-default NoC of a dedicated-mode RISC with its own completion
// tracking; noc_async_write_one_packet_with_trid_impl + noc_async_write_{flushed,barrier}_with_trid with an explicit
// noc argument is the narrowest form.

#include <cstdint>

#include "api/dataflow/dataflow_api.h"
#include "ttnn/cpp/ttnn/kernel_lib/perf_instrumentation.hpp"
#include "../../../kernels/aten_typecast_page_io.hpp"
#include "../../../kernels/aten_typecast_page_walk.hpp"

#ifndef WS_FLUSH
#define WS_FLUSH 0
#endif
#ifndef WS_XNOC
#define WS_XNOC 0
#endif
#ifndef WS_NB
#define WS_NB 8
#endif
#ifndef WS_CB_BLOCKS
#define WS_CB_BLOCKS 1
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
    using Walk = aten_typecast::PageWalk<walk_group, walk_skip>;
    Walk walk(3);

    const auto out_accessor = TensorAccessor(out_args, out_addr, out_page_bytes);

#if WS_XNOC
    static_assert(aten_typecast::one_packet_page<out_page_bytes>, "WS_XNOC issues one packet per page");
    constexpr uint8_t xnoc = 1 - noc_index;
    constexpr uint32_t xtrid = 15;  // > the reader's read_depth (<= 4): never one of its read trids
    const uint32_t xmask = get_arg_val<uint32_t>(3 + Walk::NUM_ARGS);
    auto on_x = [&](uint32_t page) { return ((xmask >> (page % WS_NB)) & 1u) != 0; };
    auto page_dst = [&](uint32_t page) {
        return tensor_accessor::detail::transfer_noc_addr(out_accessor, page, 0, on_x(page) ? xnoc : noc_index);
    };
#else
    auto page_dst = [&](uint32_t page) { return aten_typecast::page_noc_addr(out_accessor, page); };
#endif

#if WS_FLUSH == 2
    uint32_t cur_trid = 1;
#endif

    auto write_page = [&](uint32_t page, uint64_t dst_noc_addr, uint32_t l1_addr) {
#ifdef ATEN_TYPECAST_ABLATE_WRITES
        (void)page;
        (void)dst_noc_addr;
        (void)l1_addr;
#else
#if WS_XNOC
        if (on_x(page)) {
            tt_buf_rw::note_if_bound<tt_buf_rw::kWrite, decltype(out_accessor)>();
            noc_async_write_one_packet_with_trid_impl<true, false>(
                l1_addr, dst_noc_addr, out_page_bytes, xtrid, write_cmd_buf, xnoc, NOC_UNICAST_WRITE_VC);
            return;
        }
#endif
#if WS_FLUSH == 2
        tt_buf_rw::note_if_bound<tt_buf_rw::kWrite, decltype(out_accessor)>();
        noc_async_write_one_packet_with_trid_impl<true, false>(
            l1_addr, dst_noc_addr, out_page_bytes, cur_trid, write_cmd_buf, noc_index, NOC_UNICAST_WRITE_VC);
#else
        aten_typecast::write_page<out_page_bytes>(out_accessor, page, dst_noc_addr, l1_addr);
#endif
#endif
    };
    auto flush_x = [&]() {
#if WS_XNOC
        noc_async_write_flushed_with_trid(xtrid, xnoc);
#endif
    };

    uint32_t remaining = walk.total();  // before the first next()
    const uint32_t first_page = walk.next();
    const uint64_t first_dst = page_dst(first_page);
    const uint32_t first_src = get_read_ptr(cb_output_tiles);
#if WS_FLUSH == 2
    const uint32_t block_bytes = block_tiles * out_page_bytes;
    const uint32_t cb_end = first_src + WS_CB_BLOCKS * block_bytes;
    bool pending = false;  // the previous block is issued but not popped (its slot is reused later)
    uint32_t pending_trid = 0;
#endif

    MaybeDeviceZoneScope("writer_total");
    {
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
#if WS_FLUSH == 2
                cb_wait_front(cb_output_tiles, (pending ? 2 : 1) * block_tiles);
                l1_addr = get_read_ptr(cb_output_tiles);
                if (pending) {
                    l1_addr += block_bytes;
                    if (l1_addr >= cb_end) {
                        l1_addr -= WS_CB_BLOCKS * block_bytes;
                    }
                }
#else
                cb_wait_front(cb_output_tiles, block_tiles);
                l1_addr = get_read_ptr(cb_output_tiles);
#endif
            }
            for (; i < extent; ++i) {
                const uint32_t page = walk.next();
                write_page(page, page_dst(page), l1_addr);
                l1_addr += out_page_bytes;
            }
#if WS_FLUSH == 0
            if (block + 1 != num_blocks) {
                noc_async_writes_flushed();
                flush_x();
            }
            cb_pop_front(cb_output_tiles, block_tiles);
#elif WS_FLUSH == 1
            if (block + WS_CB_BLOCKS < num_blocks) {
                noc_async_writes_flushed();
                flush_x();
            }
            cb_pop_front(cb_output_tiles, block_tiles);
#else
            if (pending) {
                noc_async_write_flushed_with_trid(pending_trid, noc_index);
                flush_x();
                cb_pop_front(cb_output_tiles, block_tiles);
                pending = false;
            }
            if (block + WS_CB_BLOCKS < num_blocks) {
                pending = true;
                pending_trid = cur_trid;
            } else {
                cb_pop_front(cb_output_tiles, block_tiles);
            }
            cur_trid = cur_trid == 1 ? 2 : 1;
#endif
            remaining -= extent;
        }
    }
    {
        MaybeDeviceZoneScope("writer_barrier");
        noc_async_write_barrier();
#if WS_XNOC
        noc_async_write_barrier_with_trid(xtrid, xnoc);
        NOC_CMD_BUF_WRITE_REG(xnoc, write_cmd_buf, NOC_PACKET_TAG, 0);  // leave the other NoC's write cmd buf untagged
#endif
#if WS_FLUSH == 2
        NOC_CMD_BUF_WRITE_REG(noc_index, write_cmd_buf, NOC_PACKET_TAG, 0);
#endif
    }
}
