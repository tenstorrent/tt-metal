// SPDX-FileCopyrightText: © 2026 Tenstorrent Inc.
// SPDX-License-Identifier: Apache-2.0

// load_block: source DRAM -> cb_page_staging, one block of BLOCK_PAGES pages at a time.
// Raw dataflow by design: no kernel-lib helper reads multi-burst DRAM bank runs into a CB.
//
// The fixed per-core path is on the reader -> writer critical path of every small cell, so it is
// kept short (Perf 1, measured): plan constants are compile-time args (already in the descriptor
// cache key), so unused walks and the trid pipeline compile away; the host supplies num_blocks,
// the per-block page step and the walk rotation already reduced (no divu / remu here); block 0
// skips cb_reserve_back (the CB is empty at kernel start); ONE_PACKET (host: block bytes <=
// NOC_MAX_BURST_SIZE) issues one-packet reads.
//
// READ_TRIDS (compile-time) is the read-pipeline depth: how many blocks of reads stay on the wire.
//   1  — issue a block, drain-everything noc_async_read_barrier(), push.
//   T>1 — block k carries transaction id (k % T) + 1 (kernel-lib set_read_trid); once T blocks are
//         outstanding the OLDEST is retired with async_read_barrier_with_trid and pushed. The CB
//         write pointer advances only on push, so a block lands at write_ptr + in_flight slots,
//         wrapped by hand inside the ring, and the reserve covers every slot the reader holds.
//
// Compile-time args: 0 cb, 1 BLOCK_PAGES, 2 READ_TRIDS, 3 CB_DEPTH_BLOCKS, 4 WALK_MODE, 5 ONE_BLOCK,
//                    6 ONE_PACKET, 7.. TensorAccessorArgs.
// Common RT args: 0 buffer address, 1 tensor pages (WALK_BANK_MAJOR only).
// RT args: 0 first page (position for WALK_BANK_MAJOR), 1 pages, 2 num_blocks, 3 rotation of a full
//          block, 4 rotation of the last block, 5 page step between consecutive blocks.

#include <cstdint>

#include "api/dataflow/dataflow_api.h"
#include "g6_copy_stage_zones.hpp"
#include "ttnn/cpp/ttnn/kernel_lib/local_copy_helpers_dataflow.hpp"
#include "g6_copy_page_walk.hpp"

void kernel_main() {
    constexpr uint32_t cb_page_staging = get_compile_time_arg_val(0);
    constexpr uint32_t block_pages = get_compile_time_arg_val(1);
    constexpr uint32_t read_trids = get_compile_time_arg_val(2);
    constexpr uint32_t cb_depth_blocks = get_compile_time_arg_val(3);
    constexpr uint32_t walk_mode = get_compile_time_arg_val(4);
    constexpr bool one_block = get_compile_time_arg_val(5) != 0;
    constexpr bool one_packet = get_compile_time_arg_val(6) != 0;
    constexpr auto src_args = TensorAccessorArgs<7>();

    const uint32_t src_addr = get_common_arg_val<uint32_t>(0);
    const uint32_t tensor_pages = get_common_arg_val<uint32_t>(1);
    const uint32_t core_first_page = get_arg_val<uint32_t>(0);
    const uint32_t core_pages = get_arg_val<uint32_t>(1);

    const auto src = TensorAccessor(src_args, src_addr);

    if constexpr (one_block) {
        // The only block: the CB is empty, no reserve needed before landing in it.
        {
            G6C_STAGE_ZONE("G6C-RD-ISSUE");
            g6_copy::walk_block<true, walk_mode, one_packet>(
                src,
                core_first_page,
                core_pages,
                get_arg_val<uint32_t>(4),
                tensor_pages,
                get_write_ptr(cb_page_staging));
        }
        {
            G6C_STAGE_ZONE("G6C-RD-BARRIER");
            noc_async_read_barrier();
        }
        {
            G6C_STAGE_ZONE("G6C-RD-PUSH");
            cb_push_back(cb_page_staging, block_pages);
        }
        return;
    }

    const uint32_t num_blocks = get_arg_val<uint32_t>(2);
    const uint32_t rot_full = get_arg_val<uint32_t>(3);
    const uint32_t rot_last = get_arg_val<uint32_t>(4);
    const uint32_t block_step = get_arg_val<uint32_t>(5);
    // The last block's length; every other block is block_pages long.
    const uint32_t last_len = core_pages - (num_blocks - 1) * block_pages;

    if constexpr (read_trids <= 1) {
        uint32_t block_first = core_first_page;
        for (uint32_t block_idx = 0; block_idx < num_blocks; ++block_idx) {
            const bool last = block_idx + 1 == num_blocks;
            // The nominal block_pages is reserved and pushed even on a short last block, so the ring
            // (capacity cb_depth_blocks * block_pages) never wraps inside a block.
            if (block_idx != 0) {
                G6C_STAGE_ZONE("G6C-RD-RESERVE");
                cb_reserve_back(cb_page_staging, block_pages);
            }
            {
                G6C_STAGE_ZONE("G6C-RD-ISSUE");
                g6_copy::walk_block<true, walk_mode, one_packet>(
                    src,
                    block_first,
                    last ? last_len : block_pages,
                    last ? rot_last : rot_full,
                    tensor_pages,
                    get_write_ptr(cb_page_staging));
            }
            {
                G6C_STAGE_ZONE("G6C-RD-BARRIER");
                noc_async_read_barrier();
            }
            {
                G6C_STAGE_ZONE("G6C-RD-PUSH");
                cb_push_back(cb_page_staging, block_pages);
            }
            block_first += block_step;
        }
    } else {
        // Trid pipeline. Nothing has been pushed yet, so the write pointer is the ring's base.
        Noc noc;
        constexpr uint32_t block_bytes = block_pages * src_args.get_aligned_page_size();
        constexpr uint32_t ring_bytes = cb_depth_blocks * block_bytes;
        const uint32_t ring_base = get_write_ptr(cb_page_staging);

        uint32_t block_first = core_first_page;
        for (uint32_t k = 0; k < num_blocks; ++k) {
            const uint32_t trid = (k % read_trids) + 1;
            if (k >= read_trids) {
                G6C_STAGE_ZONE("G6C-RD-RETIRE");
                dataflow_kernel_lib::async_read_barrier_with_trid(noc, trid);  // block k - read_trids
                cb_push_back(cb_page_staging, block_pages);
            }
            const uint32_t in_flight = k < read_trids - 1 ? k : read_trids - 1;
            {
                G6C_STAGE_ZONE("G6C-RD-RESERVE");
                cb_reserve_back(cb_page_staging, (in_flight + 1) * block_pages);
            }
            uint32_t slot = get_write_ptr(cb_page_staging) - ring_base + in_flight * block_bytes;
            if (slot >= ring_bytes) {
                slot -= ring_bytes;
            }
            const bool last = k + 1 == num_blocks;
            {
                G6C_STAGE_ZONE("G6C-RD-ISSUE");
                dataflow_kernel_lib::set_read_trid(noc, trid);
                g6_copy::walk_block<true, walk_mode, one_packet>(
                    src,
                    block_first,
                    last ? last_len : block_pages,
                    last ? rot_last : rot_full,
                    tensor_pages,
                    ring_base + slot);
            }
            block_first += block_step;
        }
        // Drain the outstanding blocks oldest first, in issue order.
        const uint32_t outstanding = num_blocks < read_trids ? num_blocks : read_trids;
        for (uint32_t k = num_blocks - outstanding; k < num_blocks; ++k) {
            G6C_STAGE_ZONE("G6C-RD-RETIRE");
            dataflow_kernel_lib::async_read_barrier_with_trid(noc, (k % read_trids) + 1);
            cb_push_back(cb_page_staging, block_pages);
        }
        dataflow_kernel_lib::set_read_trid(noc, 0);
    }
}
