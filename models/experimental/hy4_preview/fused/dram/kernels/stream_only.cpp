// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0

// Measurement only (fused/dram/stream.py): one core streams a range of one DRAM bank into its own L1 as the expert
// streamers do (fused/moe/kernels/stream_reader.cpp: blocks of n_pk equal NoC packets, one transaction id a block,
// extra_in_flight + 1 blocks outstanding, a ring of ring_blocks blocks), with nothing behind it: no compute kernel,
// no hand-over. It leaves its wall clock at its first read and after its last block in the core's stamp words.
// Data movement only; the one wait is the barrier on a DRAM read's own transaction id.
//
// compile-time args: [cb, packet bytes, packets a block, ring_blocks, extra_in_flight, stamp address]
// runtime args:      [bank, stream address, first byte of the core's range in the bank, bytes of the range (whole
//                     blocks), blocks to read, virtual channel]

#include <stdint.h>

#include "api/dataflow/dataflow_api.h"

void kernel_main() {
    constexpr uint32_t cb = get_compile_time_arg_val(0);
    constexpr uint32_t pkt = get_compile_time_arg_val(1);
    constexpr uint32_t n_pk = get_compile_time_arg_val(2);
    constexpr uint32_t ring_blocks = get_compile_time_arg_val(3);
    constexpr uint32_t extra_in_flight = get_compile_time_arg_val(4);
    constexpr uint32_t stamp_addr = get_compile_time_arg_val(5);
    constexpr uint32_t block_bytes = pkt * n_pk;
    static_assert(pkt % 64 == 0 && pkt <= NOC_MAX_BURST_SIZE, "a packet: whole 64-byte words, at most one burst");
    static_assert(ring_blocks >= extra_in_flight + 2 && ring_blocks <= 15, "ring size (one transaction id a block)");

    const uint32_t bank = get_arg_val<uint32_t>(0);
    const uint32_t w_addr = get_arg_val<uint32_t>(1);
    const uint32_t first = get_arg_val<uint32_t>(2);
    const uint32_t span = get_arg_val<uint32_t>(3);
    const uint32_t blocks = get_arg_val<uint32_t>(4);
    const uint32_t vc = get_arg_val<uint32_t>(5);

    volatile tt_l1_ptr uint32_t* stamp = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(stamp_addr);
    volatile tt_reg_ptr uint32_t* clock = reinterpret_cast<volatile tt_reg_ptr uint32_t*>(RISCV_DEBUG_REG_WALL_CLOCK_L);
    const uint32_t l1_base = get_write_ptr(cb);  // (never pushed: the ring's first block)

    const uint64_t w_base = get_noc_addr_from_bank_id<true>(bank, w_addr);
    reset_noc_trid_barrier_counter(NOC_CLEAR_OUTSTANDING_REQ_MASK, noc_index);
    noc_async_read_one_packet_set_state<true>(w_base, pkt, vc);

    uint32_t at = first;
    uint32_t slot = 0;
    uint32_t trid = 1;
    uint32_t trid_to_wait = 1;
    uint32_t outstanding = 0;
    const uint32_t t0 = clock[0];
    for (uint32_t b = 0; b < blocks; ++b) {
        noc_async_read_set_trid(trid);
        uint32_t l1 = l1_base + slot * block_bytes;
        for (uint32_t p = 0; p < n_pk; ++p) {
            noc_async_read_one_packet_with_state_with_trid(w_base, at, l1, trid);
            at += pkt;
            l1 += pkt;
        }
        if (at >= first + span) {
            at = first;
        }
        ++outstanding;
        if (outstanding > extra_in_flight) {
            noc_async_read_barrier_with_trid(trid_to_wait);
            trid_to_wait = trid_to_wait == ring_blocks ? 1 : trid_to_wait + 1;
            --outstanding;
        }
        trid = trid == ring_blocks ? 1 : trid + 1;
        slot = slot + 1 == ring_blocks ? 0 : slot + 1;
    }
    while (outstanding > 0) {
        noc_async_read_barrier_with_trid(trid_to_wait);
        trid_to_wait = trid_to_wait == ring_blocks ? 1 : trid_to_wait + 1;
        --outstanding;
    }
    const uint32_t t1 = clock[0];
    stamp[0] = t0;
    stamp[1] = t1;
    stamp[2] = blocks;
    stamp[3] = stamp[3] + 1;  // launches this core has ended
}
