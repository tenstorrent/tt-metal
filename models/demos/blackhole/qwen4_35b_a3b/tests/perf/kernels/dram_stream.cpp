// SPDX-FileCopyrightText: Copyright (c) 2026 Tenstorrent AI ULC
// SPDX-License-Identifier: Apache-2.0
//
// B1-PEAKS DRAM streaming microbenchmark (ttnn.generic_op). One kernel source, two roles (the core runs one or both):
//  - reader (default; NCRISC, NOC0): streams `nblocks` blocks of `block_pages` pages of `page_bytes` from ITS bank's
//    shard (bank-local, no CB handshake) into an L1 ring, `reps` times; `nbuf` blocks in flight (trid pipelined, the
//    pattern of gpt_oss fused_decode/kernels/stream_linear_reader.cpp).
//  - writer (-DDS_WRITE; BRISC, NOC1): writes the same amount from L1 to the bank's output shard, one barrier per
//  block.
// runtime args: [src_addr, dst_addr, bank_id, vc, byte_offset_in_bank_shard, reps]
// compile args: [cb_ring, page_bytes, block_pages, nblocks, nbuf]

#include <stdint.h>

#include "api/dataflow/dataflow_api.h"

void kernel_main() {
    const uint32_t src_addr = get_arg_val<uint32_t>(0);
    const uint32_t dst_addr = get_arg_val<uint32_t>(1);
    const uint32_t bank_id = get_arg_val<uint32_t>(2);
    const uint32_t vc = get_arg_val<uint32_t>(3);
    const uint32_t offset = get_arg_val<uint32_t>(4);
    const uint32_t reps = get_arg_val<uint32_t>(5);

    constexpr uint32_t cb_ring = get_compile_time_arg_val(0);
    constexpr uint32_t page_bytes = get_compile_time_arg_val(1);
    constexpr uint32_t block_pages = get_compile_time_arg_val(2);
    constexpr uint32_t nblocks = get_compile_time_arg_val(3);
    constexpr uint32_t nbuf = get_compile_time_arg_val(4);
    constexpr uint32_t block_bytes = page_bytes * block_pages;

    const uint32_t ring = get_write_ptr(cb_ring);
#ifdef DS_WRITE
    const uint64_t dst = get_noc_addr_from_bank_id<true>(bank_id, dst_addr);
    for (uint32_t r = 0; r < reps; ++r) {
        uint32_t off = offset;
        for (uint32_t b = 0; b < nblocks; ++b) {
            uint32_t l1 = ring + (b % nbuf) * block_bytes;
            for (uint32_t p = 0; p < block_pages; ++p) {
                noc_async_write_one_packet(l1, dst + off, page_bytes, noc_index, vc);
                l1 += page_bytes;
                off += page_bytes;
            }
            if ((b % nbuf) == nbuf - 1) {
                noc_async_write_barrier();
            }
        }
    }
    noc_async_write_barrier();
#else
    const uint64_t src = get_noc_addr_from_bank_id<true>(bank_id, src_addr);
    reset_noc_trid_barrier_counter(NOC_CLEAR_OUTSTANDING_REQ_MASK, noc_index);
    noc_async_read_one_packet_set_state<true>(src, page_bytes, vc);
    uint32_t blk = 0;
    for (uint32_t r = 0; r < reps; ++r) {
        uint32_t off = offset;
        for (uint32_t b = 0; b < nblocks; ++b, ++blk) {
            const uint32_t slot = blk % nbuf;
            const uint32_t trid = slot + 1;
            if (blk >= nbuf) {
                noc_async_read_barrier_with_trid(trid);
            }
            noc_async_read_set_trid(trid);
            uint32_t l1 = ring + slot * block_bytes;
            for (uint32_t p = 0; p < block_pages; ++p) {
                noc_async_read_one_packet_with_state_with_trid(src, off, l1, trid);
                l1 += page_bytes;
                off += page_bytes;
            }
        }
    }
    const uint32_t tail = blk < nbuf ? blk : nbuf;
    for (uint32_t i = 0; i < tail; ++i) {
        noc_async_read_barrier_with_trid(((blk - tail + i) % nbuf) + 1);
    }
#endif
}
