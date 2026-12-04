// SPDX-FileCopyrightText: © 2026 Tenstorrent Inc.
// SPDX-License-Identifier: Apache-2.0

// store_block: cb_page_staging -> destination DRAM, one block of block_pages pages at a time,
// then drain_writes once. Raw dataflow by design: no kernel-lib helper writes multi-burst DRAM bank
// runs from a CB.

#include <cstdint>

#include "api/dataflow/dataflow_api.h"
#include "g6_copy_stage_zones.hpp"
#include "g6_copy_page_walk.hpp"

void kernel_main() {
    constexpr uint32_t cb_page_staging = get_compile_time_arg_val(0);
    constexpr auto dst_args = TensorAccessorArgs<1>();

    const uint32_t dst_addr = get_common_arg_val<uint32_t>(0);
    const uint32_t block_pages = get_common_arg_val<uint32_t>(1);
    const uint32_t bank_major = get_common_arg_val<uint32_t>(4);
    const uint32_t tensor_pages = get_common_arg_val<uint32_t>(5);

    const uint32_t core_first_page = get_arg_val<uint32_t>(0);
    const uint32_t core_pages = get_arg_val<uint32_t>(1);
    const uint32_t walk_rotation = get_arg_val<uint32_t>(2);

    const auto dst = TensorAccessor(dst_args, dst_addr);

    uint32_t block_first = core_first_page;
    uint32_t pages_left = core_pages;
    while (pages_left != 0) {
        const uint32_t block_len = pages_left < block_pages ? pages_left : block_pages;
        // noc_issue_and_completion (prearm): arm the block's first write before the wait (see FirstRun).
        uint32_t armed_bytes = 0;
        uint32_t armed_addr_lo = 0;
        if (!bank_major) {
            const g6_copy::FirstRun fr = g6_copy::first_run(dst, block_first, block_len, walk_rotation);
            if (fr.bytes <= NOC_MAX_BURST_SIZE) {
                noc_async_write_one_packet_set_state(fr.noc_addr, fr.bytes);
                armed_bytes = fr.bytes;
                armed_addr_lo = static_cast<uint32_t>(fr.noc_addr);
            }
        }
        const uint32_t num_runs = block_len < dst.contiguous_page_stride() ? block_len : dst.contiguous_page_stride();
        if (!bank_major && num_runs > 1 && num_runs <= 15) {
            // noc_issue_and_completion (runpush): write each run as the reader pushes it.
            g6_copy::write_runs_as_they_land(
                dst, block_first, block_len, walk_rotation, cb_page_staging, armed_bytes, armed_addr_lo);
            cb_wait_front(cb_page_staging, block_pages);  // the short last block's pad push
        } else {
            {
                G6C_STAGE_ZONE("G6C-WR-WAIT");
                cb_wait_front(cb_page_staging, block_pages);
            }
            {
                G6C_STAGE_ZONE("G6C-WR-ISSUE");
                const uint32_t l1_base = get_read_ptr(cb_page_staging);
                if (armed_bytes != 0) {
                    noc_async_write_one_packet_with_state(l1_base, armed_addr_lo);
                    g6_copy::transfer_block<false>(dst, block_first, block_len, walk_rotation, l1_base, armed_bytes);
                } else {
                    g6_copy::walk_block<false>(
                        dst, block_first, block_len, walk_rotation, bank_major, tensor_pages, l1_base);
                }
            }
        }
        // The slot may be refilled by the reader once popped, so its bytes must have left L1 first.
        // noc_issue_and_completion: the last block skips the flush; the drain barrier below covers it.
        if (pages_left != block_len) {
            G6C_STAGE_ZONE("G6C-WR-FLUSH");
            noc_async_writes_flushed();
        }
        {
            G6C_STAGE_ZONE("G6C-WR-POP");
            cb_pop_front(cb_page_staging, block_pages);
        }
        block_first += block_len;
        pages_left -= block_len;
    }

    // The next program starts right after this one; no write may still be in flight.
    {
        G6C_STAGE_ZONE("G6C-WR-DRAIN");
        noc_async_write_barrier();
    }
}
