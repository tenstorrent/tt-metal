// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0

// The NCRISC weight stream of deepseek_b1_ops::DRAMStreamingMatmul::Op<ReaderCTArgs<...>, true, true, false, 0, false,
// false, NB> (no expert indexing), with the DRAM bank id and the NoC vc as run-time values: one reader binary serves
// every bank core (DSV41_DENSE_RECT). Same reads, same order, same CB pushes.

#pragma once

#include "api/dataflow/dataflow_api.h"

template <
    uint32_t cb_in1,
    uint32_t in1_addr,
    uint32_t page_size,
    uint32_t num_pages,
    uint32_t subblock_k,
    uint32_t per_core_n,
    uint32_t block_bytes,
    uint32_t num_subblocks_k,
    uint32_t num_buffers>
FORCE_INLINE void dram_stream_rt(uint32_t bank_id, uint32_t vc) {
    static_assert(num_buffers >= 2, "Need at least double buffering");
    constexpr uint32_t num_iterations = num_subblocks_k * per_core_n;
    constexpr uint32_t extra_blocks_in_flight = (num_buffers >= 3) ? 1 : 0;

    uint64_t in1_base_addr = get_noc_addr_from_bank_id<true>(bank_id, in1_addr);
    reset_noc_trid_barrier_counter(NOC_CLEAR_OUTSTANDING_REQ_MASK, noc_index);
    noc_async_read_one_packet_set_state<true>(in1_base_addr, page_size, vc);

    cb_reserve_back(cb_in1, subblock_k * (extra_blocks_in_flight + 1));
    uint32_t l1_write_addr_in1 = get_write_ptr(cb_in1);
    auto& cb_in1_iface = get_local_cb_interface(cb_in1);
    const uint32_t cb_in1_base = cb_in1_iface.fifo_limit - cb_in1_iface.fifo_size;
    const uint32_t cb_in1_end = cb_in1_base + num_buffers * block_bytes;

    uint32_t l1_read_addr_in1 = 0;
    uint32_t num_free_blocks_in_buffer = num_buffers;
    uint32_t curr_block_trid = 1;
    uint32_t block_trid_to_wait = 1;
    for (uint32_t n = 0; n < num_iterations; ++n) {
        noc_async_read_set_trid(curr_block_trid);
        for (uint32_t p = 0; p < num_pages; p++) {
            noc_async_read_one_packet_with_state_with_trid(
                in1_base_addr, l1_read_addr_in1, l1_write_addr_in1, curr_block_trid);
            l1_read_addr_in1 += page_size;
            l1_write_addr_in1 += page_size;
        }
        if (num_free_blocks_in_buffer == num_buffers - extra_blocks_in_flight) {
            noc_async_read_barrier_with_trid(block_trid_to_wait);
            cb_push_back(cb_in1, subblock_k);
            block_trid_to_wait = block_trid_to_wait == num_buffers ? 1 : (block_trid_to_wait + 1);
            cb_reserve_back(cb_in1, subblock_k * (extra_blocks_in_flight + 1));
        } else {
            num_free_blocks_in_buffer -= 1;
        }
        curr_block_trid = (curr_block_trid == num_buffers) ? 1 : (curr_block_trid + 1);
        if (l1_write_addr_in1 >= cb_in1_end) {
            l1_write_addr_in1 = cb_in1_base;
        }
    }
    for (uint32_t i = 0; i < extra_blocks_in_flight; ++i) {
        noc_async_read_barrier_with_trid(block_trid_to_wait);
        cb_push_back(cb_in1, subblock_k);
        block_trid_to_wait = block_trid_to_wait == num_buffers ? 1 : (block_trid_to_wait + 1);
    }
}
