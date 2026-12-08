// SPDX-FileCopyrightText: © 2025 Tenstorrent Inc.
// SPDX-License-Identifier: Apache-2.0

// g6_split permute reader — CANDIDATE of perf idea C (experiment copy of kernels/g6_split_reader.cpp).
// Lever CAND_ROP: one-packet NoC read (noc_async_read<page_size>) — the aligned page size is a
// compile-time constant <= NOC_MAX_BURST_SIZE, so the any-length split loop is compiled out.
// Lever CAND_NFB: no cb_reserve_back before the first block (the CB ring starts empty).
//
// Streams this core's contiguous flat-page range [p_begin, p_begin + num_pages) of x
// into cb_page_stage, block_tiles pages per CB push.
//
// Two retire policies, selected by the host knob READ_TRIDS (CT arg [2]):
//   read_trids == 0  one drain-all noc_async_read_barrier() per block (NoC idles once
//                    per block).
//   read_trids >= 2  transaction-id sliding window (catalog `trid_double_issue`): block
//                    k is tagged id (k % read_trids) + 1; once read_trids blocks are
//                    outstanding the OLDEST is retired with a per-id barrier, so the
//                    younger blocks stay on the wire across the wait.
// Page walk (host knob BANK_AFFINE -> CT arg bank_stride): the core walks x pages
// p_begin, p_begin + S, p_begin + 2S, ... and when p runs past P it continues with the
// next bank class, p = (p mod S) + 1. S = 1 is the plain contiguous walk; S = number of
// DRAM banks keeps every read of a core on one bank (bank-affine order). Consecutive
// pages whose NoC addresses are contiguous (same bank, adjacent bank offsets) are
// coalesced into one wider noc_async_read.
// Every block — including the ragged last one — pushes the nominal block_tiles CB
// quantum so the ring always closes; only the number of NoC transfers shrinks.
//
// Raw dataflow API for the page stream: kernel_lib has no "stream interleaved DRAM
// pages through a CB" helper (op_design.md, "Helpers considered and rejected"). The
// trid tag/wait pair comes from kernel_lib (local_copy_helpers_dataflow.hpp).
//
// CT args:  [0] cb_page_stage, [1] block_tiles, [2] read_trids, [3] cb_depth_blocks,
//           [4] bank_stride, [5] P (total x pages), [6..] TensorAccessorArgs(x)
// Common RT: [0] x base address
// Per-core RT: [0] p_begin, [1] num_pages

#include <cstdint>
#include "api/dataflow/dataflow_api.h"
#include "ttnn/cpp/ttnn/kernel_lib/local_copy_helpers_dataflow.hpp"

void kernel_main() {
    constexpr uint32_t cb_page_stage = get_compile_time_arg_val(0);
    constexpr uint32_t block_tiles = get_compile_time_arg_val(1);
    constexpr uint32_t read_trids = get_compile_time_arg_val(2);
    constexpr uint32_t cb_depth_blocks = get_compile_time_arg_val(3);
    constexpr uint32_t bank_stride = get_compile_time_arg_val(4);
    constexpr uint32_t total_pages = get_compile_time_arg_val(5);
    constexpr auto x_args = TensorAccessorArgs<6>();

    static_assert(read_trids == 0 || read_trids >= 2, "read_trids: 0 (drain-all) or >= 2 (sliding window)");
    static_assert(read_trids <= NOC_MAX_TRANSACTION_ID, "read_trids exceeds the NoC transaction id range");
    static_assert(read_trids == 0 || block_tiles <= NOC_MAX_TRANSACTION_ID_COUNT, "block exceeds per-id counter");
    static_assert(read_trids <= cb_depth_blocks, "trid window must fit in the CB ring");

    const uint32_t x_addr = get_common_arg_val<uint32_t>(0);
    const uint32_t p_begin = get_arg_val<uint32_t>(0);
    const uint32_t num_pages = get_arg_val<uint32_t>(1);

    // CB page = x's aligned page size (a tile for TILE, a padded row for ROW_MAJOR).
    const uint32_t page_size = x_args.AlignedPageSize;
    const auto x_accessor = TensorAccessor(x_args, x_addr, page_size);
    const uint32_t num_blocks = (num_pages + block_tiles - 1) / block_tiles;

    // Issue block k's page reads (ragged last block: fewer pages) landing at l1_addr.
    // Blocks are issued in order, so the walk cursor `page` simply carries over.
    uint32_t page = p_begin;
    auto issue_block = [&](uint32_t k, uint32_t l1_addr) {
        const uint32_t left = num_pages - k * block_tiles;
        const uint32_t n_pages = left < block_tiles ? left : block_tiles;
        if constexpr (bank_stride == 1) {
            // Contiguous walk: consecutive pages sit in different banks — nothing to coalesce.
            for (uint32_t n = 0; n < n_pages; ++n) {
#if defined(CAND_ROP)
                if constexpr (x_args.AlignedPageSize <= NOC_MAX_BURST_SIZE) {
                    noc_async_read<x_args.AlignedPageSize>(x_accessor.get_noc_addr(page), l1_addr, page_size);
                } else {
                    noc_async_read_page(page, x_accessor, l1_addr);
                }
#else
                noc_async_read_page(page, x_accessor, l1_addr);
#endif
                l1_addr += page_size;
                ++page;
            }
        } else {
            uint64_t run_src = x_accessor.get_noc_addr(page);
            uint32_t run_bytes = 0;
            for (uint32_t n = 0; n < n_pages; ++n) {
                const uint64_t src = x_accessor.get_noc_addr(page);
                if (src != run_src + run_bytes) {
                    noc_async_read(run_src, l1_addr, run_bytes);
                    l1_addr += run_bytes;
                    run_src = src;
                    run_bytes = 0;
                }
                run_bytes += page_size;
                page += bank_stride;
                if (page >= total_pages) {
                    page = (page % bank_stride) + 1;
                }
            }
            noc_async_read(run_src, l1_addr, run_bytes);
        }
    };

    if constexpr (read_trids == 0) {
        for (uint32_t k = 0; k < num_blocks; ++k) {
#if defined(CAND_NFB)
            if (k != 0)
#endif
                cb_reserve_back(cb_page_stage, block_tiles);
            issue_block(k, get_write_ptr(cb_page_stage));
            noc_async_read_barrier();
            cb_push_back(cb_page_stage, block_tiles);
        }
    } else {
        // Sliding window. The CB write pointer only advances on push, so while
        // `in_flight` blocks are issued-but-unpushed the landing slot is
        // get_write_ptr() + in_flight blocks, wrapped at the end of the ring.
        const Noc noc;
        const uint32_t block_bytes = block_tiles * page_size;
        const uint32_t cb_bytes = cb_depth_blocks * block_bytes;
        const uint32_t cb_base = get_write_ptr(cb_page_stage);  // before any push = ring start
        const uint32_t cb_end = cb_base + cb_bytes;
        for (uint32_t k = 0; k < num_blocks; ++k) {
            const uint32_t trid = (k % read_trids) + 1;
            if (k >= read_trids) {
                dataflow_kernel_lib::async_read_barrier_with_trid(noc, trid);
                cb_push_back(cb_page_stage, block_tiles);
            }
            const uint32_t in_flight = (k < read_trids) ? k : (read_trids - 1);
            cb_reserve_back(cb_page_stage, (in_flight + 1) * block_tiles);
            uint32_t slot = get_write_ptr(cb_page_stage) + in_flight * block_bytes;
            if (slot >= cb_end) {
                slot -= cb_bytes;
            }
            dataflow_kernel_lib::set_read_trid(noc, trid);
            issue_block(k, slot);
        }
        const uint32_t to_drain = num_blocks < read_trids ? num_blocks : read_trids;
        for (uint32_t d = 0; d < to_drain; ++d) {
            dataflow_kernel_lib::async_read_barrier_with_trid(noc, ((num_blocks - to_drain + d) % read_trids) + 1);
            cb_push_back(cb_page_stage, block_tiles);
        }
        noc_async_read_barrier();
        dataflow_kernel_lib::set_read_trid(noc, 0);  // restore untagged
    }
}
