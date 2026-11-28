// SPDX-FileCopyrightText: © 2026 Tenstorrent Inc.
// SPDX-License-Identifier: Apache-2.0

// store_block: cb_page_staging -> destination DRAM, one block of block_pages pages at a time,
// then drain_writes once. Raw dataflow by design: no kernel-lib helper writes multi-burst DRAM bank
// runs from a CB, and arming a write (one-packet set_state before the CB wait) has no helper form.
//
// Each block's first write is armed before the wait (g6_copy::arm_first_write), so the write leaves
// one with_state trigger after the data lands. A multi-run block is written run by run as the reader
// pushes it.

#include <cstdint>

#include "api/dataflow/dataflow_api.h"
#include "g6_copy_stage_zones.hpp"
#include "g6_copy_page_walk.hpp"

void kernel_main() {
    constexpr uint32_t cb_page_staging = get_compile_time_arg_val(0);
    constexpr auto dst_args = TensorAccessorArgs<1>();

    const uint32_t dst_addr = get_common_arg_val<uint32_t>(0);
    const uint32_t block_pages = get_common_arg_val<uint32_t>(1);

    const uint32_t core_first_page = get_arg_val<uint32_t>(0);
    const uint32_t core_pages = get_arg_val<uint32_t>(1);
    const uint32_t walk_rotation = get_arg_val<uint32_t>(2);

    const auto dst = TensorAccessor(dst_args, dst_addr);

    uint32_t block_first = core_first_page;
    uint32_t pages_left = core_pages;
    while (pages_left != 0) {
        const uint32_t block_len = pages_left < block_pages ? pages_left : block_pages;
        const g6_copy::ArmedWrite armed = g6_copy::arm_first_write(dst, block_first, block_len, walk_rotation);
        const uint32_t num_runs = g6_copy::num_runs_of(dst, block_len);
        if (num_runs > 1 && num_runs <= g6_copy::MAX_TAGGED_RUNS) {
            g6_copy::write_runs_as_they_land(dst, block_first, block_len, walk_rotation, cb_page_staging, armed);
            cb_wait_front(cb_page_staging, block_pages);  // a short last block's pad pages
        } else {
            {
                G6C_STAGE_ZONE("G6C-WR-WAIT");
                cb_wait_front(cb_page_staging, block_pages);
            }
            G6C_STAGE_ZONE("G6C-WR-ISSUE");
            const uint32_t l1_base = get_read_ptr(cb_page_staging);
            if (armed.bytes != 0) {
                noc_async_write_one_packet_with_state(l1_base, armed.addr_lo);  // nothing ahead of it
            }
            g6_copy::transfer_block<false>(dst, block_first, block_len, walk_rotation, l1_base, armed.bytes);
        }
        // The slot may be refilled by the reader once popped, so its bytes must have left L1 first.
        // The last block needs no flush: the barrier below waits for more (the acks).
        if (pages_left != block_len) {
            G6C_STAGE_ZONE("G6C-WR-FLUSH");
            noc_async_writes_flushed();
        }
        cb_pop_front(cb_page_staging, block_pages);
        block_first += block_len;
        pages_left -= block_len;
    }

    // Completion: the dispatcher's done signal is a posted inline write from BRISC firmware with no
    // NoC ordering against these DRAM writes, and the firmware itself only checks that writes were
    // SENT. Only the non-posted acks prove the bytes are in DRAM before the next program reads them.
    {
        G6C_STAGE_ZONE("G6C-WR-DRAIN");
        noc_async_write_barrier();
    }
}
