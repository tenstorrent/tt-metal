// SPDX-FileCopyrightText: © 2026 Tenstorrent Inc.
// SPDX-License-Identifier: Apache-2.0

// store_block: cb_page_staging -> destination DRAM, one block of BLOCK_PAGES pages at a time,
// then one write barrier. Raw dataflow by design: no kernel-lib helper writes multi-burst DRAM bank
// runs from a CB, and none arms a write (one-packet set_state) before the CB wait.
//
// Same compile-time / RT args as the reader. Short fixed path (Perf 1, measured):
//   - ARMED (WALK_BANK_RUN + ONE_PACKET: every block is one transfer of one packet): the block's
//     write is computed and loaded into this RISC's write command buffer BEFORE cb_wait_front, so it
//     overlaps the reader's DRAM read; once the data lands the write is one with_state trigger.
//   - the last block skips noc_async_writes_flushed: the reader never refills a slot after its last
//     push, and the final barrier waits for more (the acks).
// Completion: the dispatcher's done signal is a posted write from firmware with no NoC ordering
// against these DRAM writes, and firmware only checks that writes were SENT; only the non-posted
// acks (noc_async_write_barrier) prove the bytes are in DRAM before the next program reads them.

#include <cstdint>

#include "api/dataflow/dataflow_api.h"
#include "g6_copy_stage_zones.hpp"
#include "g6_copy_page_walk.hpp"

void kernel_main() {
    constexpr uint32_t cb_page_staging = get_compile_time_arg_val(0);
    constexpr uint32_t block_pages = get_compile_time_arg_val(1);
    constexpr uint32_t walk_mode = get_compile_time_arg_val(4);
    constexpr bool one_block = get_compile_time_arg_val(5) != 0;
    constexpr bool one_packet = get_compile_time_arg_val(6) != 0;
    constexpr auto dst_args = TensorAccessorArgs<7>();
    constexpr bool armed = walk_mode == g6_copy::WALK_BANK_RUN && one_packet;
    constexpr uint32_t page_bytes = dst_args.get_aligned_page_size();

    const uint32_t dst_addr = get_common_arg_val<uint32_t>(0);
    const uint32_t tensor_pages = get_common_arg_val<uint32_t>(1);
    const uint32_t core_first_page = get_arg_val<uint32_t>(0);
    const uint32_t core_pages = get_arg_val<uint32_t>(1);

    const auto dst = TensorAccessor(dst_args, dst_addr);

    if constexpr (one_block) {
        if constexpr (armed) {
            const uint64_t noc_addr = dst.get_noc_addr(core_first_page);
            noc_async_write_one_packet_set_state(noc_addr, core_pages * page_bytes);
            {
                G6C_STAGE_ZONE("G6C-WR-WAIT");
                cb_wait_front(cb_page_staging, block_pages);
            }
            G6C_STAGE_ZONE("G6C-WR-ISSUE");
            noc_async_write_one_packet_with_state(get_read_ptr(cb_page_staging), static_cast<uint32_t>(noc_addr));
        } else {
            {
                G6C_STAGE_ZONE("G6C-WR-WAIT");
                cb_wait_front(cb_page_staging, block_pages);
            }
            G6C_STAGE_ZONE("G6C-WR-ISSUE");
            g6_copy::walk_block<false, walk_mode, one_packet>(
                dst,
                core_first_page,
                core_pages,
                get_arg_val<uint32_t>(4),
                tensor_pages,
                get_read_ptr(cb_page_staging));
        }
        {
            G6C_STAGE_ZONE("G6C-WR-DRAIN");
            noc_async_write_barrier();
        }
        // No pop: nothing reuses the CB after the program's only block.
        return;
    }

    const uint32_t num_blocks = get_arg_val<uint32_t>(2);
    const uint32_t rot_full = get_arg_val<uint32_t>(3);
    const uint32_t rot_last = get_arg_val<uint32_t>(4);
    const uint32_t block_step = get_arg_val<uint32_t>(5);
    const uint32_t last_len = core_pages - (num_blocks - 1) * block_pages;

    uint32_t block_first = core_first_page;
    for (uint32_t block_idx = 0; block_idx < num_blocks; ++block_idx) {
        const bool last = block_idx + 1 == num_blocks;
        const uint32_t block_len = last ? last_len : block_pages;
        if constexpr (armed) {
            const uint64_t noc_addr = dst.get_noc_addr(block_first);
            noc_async_write_one_packet_set_state(noc_addr, block_len * page_bytes);
            {
                G6C_STAGE_ZONE("G6C-WR-WAIT");
                cb_wait_front(cb_page_staging, block_pages);
            }
            G6C_STAGE_ZONE("G6C-WR-ISSUE");
            noc_async_write_one_packet_with_state(get_read_ptr(cb_page_staging), static_cast<uint32_t>(noc_addr));
        } else {
            {
                G6C_STAGE_ZONE("G6C-WR-WAIT");
                cb_wait_front(cb_page_staging, block_pages);
            }
            G6C_STAGE_ZONE("G6C-WR-ISSUE");
            g6_copy::walk_block<false, walk_mode, one_packet>(
                dst, block_first, block_len, last ? rot_last : rot_full, tensor_pages, get_read_ptr(cb_page_staging));
        }
        // The slot may be refilled by the reader once popped, so its bytes must have left L1 first.
        if (!last) {
            G6C_STAGE_ZONE("G6C-WR-FLUSH");
            noc_async_writes_flushed();
        }
        {
            G6C_STAGE_ZONE("G6C-WR-POP");
            cb_pop_front(cb_page_staging, block_pages);
        }
        block_first += block_step;
    }

    {
        G6C_STAGE_ZONE("G6C-WR-DRAIN");
        noc_async_write_barrier();
    }
}
