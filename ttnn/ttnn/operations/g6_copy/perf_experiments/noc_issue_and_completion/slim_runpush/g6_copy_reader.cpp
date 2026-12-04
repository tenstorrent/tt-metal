// SPDX-FileCopyrightText: © 2026 Tenstorrent Inc.
// SPDX-License-Identifier: Apache-2.0

// load_block: source DRAM -> cb_page_staging, one block of block_pages pages at a time.
// Raw dataflow by design: no kernel-lib helper reads multi-burst DRAM bank runs into a CB.
//
// read_trids (common RT arg) is the read-pipeline depth: how many blocks of reads stay on the wire.
//   1  — issue a block, drain-everything noc_async_read_barrier(), push (the Phase 0 / R2 loop).
//   T>1 — block k carries transaction id (k % T) + 1 (kernel-lib set_read_trid); once T blocks are
//         outstanding the OLDEST is retired with async_read_barrier_with_trid and pushed, so block
//         k+1..k+T-1 keep streaming across block k's hand-off. Block k and k-T share an id, so one
//         wait both retires the old block and frees the id.
//   The CB write pointer advances only on push, so it lags the in-flight blocks: a block lands at
//   write_ptr + in_flight slots, wrapped by hand inside the ring, and the reserve covers every slot
//   the reader holds (in_flight + 1 blocks) so no landing slot is still owned by the writer.

#include <cstdint>

#include "api/dataflow/dataflow_api.h"
#include "g6_copy_stage_zones.hpp"
#include "g6_copy_page_walk.hpp"

void kernel_main() {
    constexpr uint32_t cb_page_staging = get_compile_time_arg_val(0);
    constexpr auto src_args = TensorAccessorArgs<1>();

    const uint32_t src_addr = get_common_arg_val<uint32_t>(0);
    const uint32_t block_pages = get_common_arg_val<uint32_t>(1);
    const uint32_t read_trids = get_common_arg_val<uint32_t>(2);
    const uint32_t cb_depth_blocks = get_common_arg_val<uint32_t>(3);
    const uint32_t bank_major = get_common_arg_val<uint32_t>(4);
    const uint32_t tensor_pages = get_common_arg_val<uint32_t>(5);

    const uint32_t core_first_page = get_arg_val<uint32_t>(0);
    const uint32_t core_pages = get_arg_val<uint32_t>(1);
    const uint32_t walk_rotation = get_arg_val<uint32_t>(2);

    const auto src = TensorAccessor(src_args, src_addr);

    // slim: the parked READ_TRIDS > 1 pipeline and BANK_AFFINITY paths are compiled out
    // (valid only at the host defaults READ_TRIDS=1, BANK_AFFINITY=False).
    {
        uint32_t block_first = core_first_page;
        uint32_t pages_left = core_pages;
        while (pages_left != 0) {
            const uint32_t block_len = pages_left < block_pages ? pages_left : block_pages;
            // The nominal block_pages is reserved and pushed even on a short last block, so the ring
            // (capacity cb_depth_blocks * block_pages) never wraps inside a block.
            // noc_issue_and_completion: the first block's reads go out before the reserve (the CB is
            // empty at kernel start, nothing to wait for); the reserve still runs before the push.
            if (block_first != core_first_page) {
                G6C_STAGE_ZONE("G6C-RD-RESERVE");
                cb_reserve_back(cb_page_staging, block_pages);
            }
            const uint32_t num_runs =
                block_len < src.contiguous_page_stride() ? block_len : src.contiguous_page_stride();
            if (num_runs == 1 || num_runs > 15) {  // trids 1..15
                {
                    G6C_STAGE_ZONE("G6C-RD-ISSUE");
                    g6_copy::transfer_block<true>(
                        src, block_first, block_len, walk_rotation, get_write_ptr(cb_page_staging));
                }
                if (block_first == core_first_page) {
                    cb_reserve_back(cb_page_staging, block_pages);
                }
                {
                    G6C_STAGE_ZONE("G6C-RD-BARRIER");
                    noc_async_read_barrier();
                }
                {
                    G6C_STAGE_ZONE("G6C-RD-PUSH");
                    cb_push_back(cb_page_staging, block_pages);
                }
            } else {
                // noc_issue_and_completion (runpush): run i carries trid i + 1 and is pushed as soon as
                // it lands, in walk order, so the writer starts writing run 0 while runs 1.. still stream.
                g6_copy::read_runs_tagged(src, block_first, block_len, walk_rotation, get_write_ptr(cb_page_staging));
                if (block_first == core_first_page) {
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
        return;
    }
}
