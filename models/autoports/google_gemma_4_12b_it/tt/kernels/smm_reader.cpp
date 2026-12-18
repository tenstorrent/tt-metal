// SPDX-License-Identifier: Apache-2.0
// Weight streamer (NCRISC) for a DRAM-streaming matmul worker.
// Streams this core's weight slice (tiles pre-ordered on host in consumption order) from one DRAM bank
// into a ring CB of NUM_BUF blocks of `block_tiles` tiles, several blocks in flight (transaction ids).
// Reads are never gated on activations: the ring fills ahead while compute waits for its input.
//
// Compile-time args: cb_w, block_tiles, tile_bytes, page_bytes, pages_per_block, num_bufs
// Runtime args: bank_id, w_addr (byte address inside the bank), num_blocks, vc, block_stride
#include <stdint.h>
#include "api/dataflow/dataflow_api.h"

void kernel_main() {
    constexpr uint32_t cb_w = get_compile_time_arg_val(0);
    constexpr uint32_t block_tiles = get_compile_time_arg_val(1);
    constexpr uint32_t tile_bytes = get_compile_time_arg_val(2);
    constexpr uint32_t page_bytes = get_compile_time_arg_val(3);
    constexpr uint32_t pages_per_block = get_compile_time_arg_val(4);
    constexpr uint32_t num_bufs = get_compile_time_arg_val(5);
    constexpr uint32_t block_bytes = block_tiles * tile_bytes;
    static_assert(page_bytes * pages_per_block == block_bytes, "block must be whole pages");
    static_assert(num_bufs >= 2 && num_bufs <= 15, "trid range");

    uint32_t arg = 0;
    const uint32_t bank_id = get_arg_val<uint32_t>(arg++);
    const uint32_t w_addr = get_arg_val<uint32_t>(arg++);
    const uint32_t num_blocks = get_arg_val<uint32_t>(arg++);
    const uint32_t vc = get_arg_val<uint32_t>(arg++);
    const uint32_t block_stride = get_arg_val<uint32_t>(arg++);  // bytes between own consecutive blocks
    if (num_blocks == 0) {
        return;
    }

    const uint64_t base = get_noc_addr_from_bank_id<true>(bank_id, w_addr);
    reset_noc_trid_barrier_counter(NOC_CLEAR_OUTSTANDING_REQ_MASK, noc_index);
    noc_async_read_one_packet_set_state<true>(base, page_bytes, vc);

    // Keep up to (num_bufs - 1) blocks in flight; push each block when its trid completes.
    auto& iface = get_local_cb_interface(cb_w);
    const uint32_t cb_base = iface.fifo_limit - iface.fifo_size;
    const uint32_t cb_end = cb_base + num_bufs * block_bytes;

    uint32_t src_off = 0;
    uint32_t wr = get_write_ptr(cb_w);
    uint32_t issued = 0, pushed = 0;
    // trid of block i is (i % num_bufs) + 1
    while (pushed < num_blocks) {
        // issue as many as the ring allows (in flight + pushed-but-unconsumed <= num_bufs)
        while (issued < num_blocks && issued - pushed < num_bufs - 1) {
            // make sure the slot for block `issued` is free: blocks pushed but not yet popped
            cb_reserve_back(cb_w, block_tiles * (issued - pushed + 1));
            const uint32_t trid = (issued % num_bufs) + 1;
            noc_async_read_set_trid(trid);
            for (uint32_t p = 0; p < pages_per_block; ++p) {
                noc_async_read_one_packet_with_state_with_trid(base, src_off, wr, trid);
                src_off += page_bytes;
                wr += page_bytes;
            }
            src_off += block_stride - block_bytes;
            if (wr >= cb_end) {
                wr = cb_base;
            }
            ++issued;
        }
        const uint32_t trid = (pushed % num_bufs) + 1;
        noc_async_read_barrier_with_trid(trid);
        cb_push_back(cb_w, block_tiles);
        ++pushed;
    }
}
