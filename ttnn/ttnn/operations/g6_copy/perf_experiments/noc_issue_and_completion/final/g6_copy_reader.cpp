// SPDX-FileCopyrightText: © 2026 Tenstorrent Inc.
// SPDX-License-Identifier: Apache-2.0

// load_block: source DRAM -> cb_page_staging, one block of block_pages pages at a time.
// Raw dataflow by design: no kernel-lib helper reads multi-burst DRAM bank runs into a CB, and the
// per-run transaction-id retire below has no helper form.
//
// A block of one bank run is issue -> noc_async_read_barrier -> push. A block of several runs tags
// run i with transaction id i + 1 and retires the runs one by one in walk order (wait run i, push its
// pages), so the writer writes run 0 while the later runs are still landing.
// The first block's reads go out before its reserve: the CB is empty at kernel start.

#include <cstdint>

#include "api/dataflow/dataflow_api.h"
#include "g6_copy_stage_zones.hpp"
#include "g6_copy_page_walk.hpp"

void kernel_main() {
    constexpr uint32_t cb_page_staging = get_compile_time_arg_val(0);
    constexpr auto src_args = TensorAccessorArgs<1>();

    const uint32_t src_addr = get_common_arg_val<uint32_t>(0);
    const uint32_t block_pages = get_common_arg_val<uint32_t>(1);

    const uint32_t core_first_page = get_arg_val<uint32_t>(0);
    const uint32_t core_pages = get_arg_val<uint32_t>(1);
    const uint32_t walk_rotation = get_arg_val<uint32_t>(2);

    const auto src = TensorAccessor(src_args, src_addr);

    uint32_t block_first = core_first_page;
    uint32_t pages_left = core_pages;
    while (pages_left != 0) {
        // The nominal block_pages is reserved and pushed even on a short last block, so the ring
        // (capacity cb_depth_blocks * block_pages) never wraps inside a block.
        const uint32_t block_len = pages_left < block_pages ? pages_left : block_pages;
        const bool first_block = block_first == core_first_page;
        if (!first_block) {
            G6C_STAGE_ZONE("G6C-RD-RESERVE");
            cb_reserve_back(cb_page_staging, block_pages);
        }
        const uint32_t l1_base = get_write_ptr(cb_page_staging);
        const uint32_t num_runs = g6_copy::num_runs_of(src, block_len);
        // The 1-run block (every core of a small tensor) is the fall-through path.
        if (num_runs == 1 || num_runs > g6_copy::MAX_TAGGED_RUNS) {
            {
                G6C_STAGE_ZONE("G6C-RD-ISSUE");
                g6_copy::transfer_block<true>(src, block_first, block_len, walk_rotation, l1_base);
            }
            if (first_block) {
                cb_reserve_back(cb_page_staging, block_pages);
            }
            {
                G6C_STAGE_ZONE("G6C-RD-BARRIER");
                noc_async_read_barrier();
            }
            cb_push_back(cb_page_staging, block_pages);
        } else {
            g6_copy::read_runs_tagged(src, block_first, block_len, walk_rotation, l1_base);
            if (first_block) {
                cb_reserve_back(cb_page_staging, block_pages);
            }
            g6_copy::retire_runs_tagged(src, block_first, block_len, walk_rotation, cb_page_staging);
            if (block_len != block_pages) {
                cb_push_back(cb_page_staging, block_pages - block_len);
            }
        }
        block_first += block_len;
        pages_left -= block_len;
    }
}
