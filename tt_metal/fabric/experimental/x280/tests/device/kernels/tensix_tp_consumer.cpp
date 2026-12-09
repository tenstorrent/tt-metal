// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0
//
// Phase 2 Tensix credit-paced consumer kernel for X280 -> DRISC service Tensor Prefetcher benchmark.
// Mirrors prefetcher_pipe_bench_discard_receiver.cpp (wait_front(1) + pop_front(1) loop) while
// sending monotonic ACKED credit updates directly to X280 LIM via posted NoC0 writes.

#include <stdint.h>

#include "api/dataflow/dataflow_api.h"

void kernel_main() {
    constexpr uint32_t block_bytes = get_compile_time_arg_val(0);
    constexpr uint32_t window_blocks = get_compile_time_arg_val(1);
    constexpr uint32_t total_blocks = get_compile_time_arg_val(2);
    constexpr uint32_t verify = get_compile_time_arg_val(3);
    constexpr uint32_t compute_cycles = get_compile_time_arg_val(4);
    constexpr uint32_t ring_l1_base = get_compile_time_arg_val(5);
    constexpr uint32_t sent_l1_addr = get_compile_time_arg_val(6);
    constexpr uint32_t ack_scratch_l1_addr = get_compile_time_arg_val(7);

    const uint32_t ack_dst_addr = get_arg_val<uint32_t>(0);
    const uint32_t recv_tag = get_arg_val<uint32_t>(1);
    const uint32_t ack_dst_x = get_arg_val<uint32_t>(2);
    const uint32_t ack_dst_y = get_arg_val<uint32_t>(3);

    volatile tt_l1_ptr uint32_t* sent_ptr = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(sent_l1_addr);
    volatile tt_l1_ptr uint32_t* ack_scratch = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(ack_scratch_l1_addr);
    const uint64_t ack_noc = get_noc_addr(ack_dst_x, ack_dst_y, ack_dst_addr);

    uint32_t verify_errors = 0;
    const uint32_t window_mask = window_blocks - 1u;
    const uint32_t words_per_blk = block_bytes >> 2;

    // Pre-program stateful 4-byte posted NoC0 write to X280 LIM (Path A) or DRISC L1 (Path B).
    noc_async_write_one_packet_set_state</*posted=*/true>(ack_noc, 4);

    if constexpr (verify == 2) {
        const uint32_t per_e = get_arg_val<uint32_t>(4);
        const uint32_t n_load = get_arg_val<uint32_t>(5);
        const uint32_t recv_in_bank = get_arg_val<uint32_t>(6);
        // Poison all ring slots before first transfer so every slot must be overwritten by incoming data.
        for (uint32_t s = 0; s < window_blocks; ++s) {
            volatile tt_l1_ptr uint32_t* blk =
                reinterpret_cast<volatile tt_l1_ptr uint32_t*>(ring_l1_base + s * block_bytes);
            blk[0] = 0xDEADBEEFu;
            blk[words_per_blk >> 1] = 0xDEADBEEFu;
            blk[words_per_blk - 1u] = 0xDEADBEEFu;
        }
        asm volatile("fence" ::: "memory");

        uint32_t l = 0u;
        uint32_t ce = 0u;
        uint32_t lw = get_arg_val<uint32_t>(7);
        for (uint32_t i = 0; i < total_blocks; ++i) {
            const uint32_t exp_id = lw & 0xFFu;
            const uint32_t reg = (lw >> 8) & 0xFFu;
            const uint32_t slot_idx = reg * per_e + ce;
            volatile tt_l1_ptr uint32_t* blk =
                reinterpret_cast<volatile tt_l1_ptr uint32_t*>(ring_l1_base + slot_idx * block_bytes);
            const uint32_t tag =
                0xA0000000u | ((exp_id & 0x3Fu) << 22) | ((ce & 0x1Fu) << 17) | ((recv_in_bank & 0x7u) << 14);
            const uint32_t exp0 = tag | 0u;
            const uint32_t exp_mid = tag | ((words_per_blk >> 1) & 0x3FFFu);
            const uint32_t exp_last = tag | ((words_per_blk - 1u) & 0x3FFFu);

            while (true) {
                invalidate_l1_cache();
                if (*sent_ptr > i) {
                    break;
                }
            }

            // Read VERY LAST word first (last flit on the wire) to catch any credit-vs-data race!
            const uint32_t got_last = blk[words_per_blk - 1u];
            const uint32_t got_mid = blk[words_per_blk >> 1];
            const uint32_t got0 = blk[0];
            if (got_last != exp_last || got_mid != exp_mid || got0 != exp0) {
                verify_errors++;
            }
            // Re-poison slot BEFORE sending ACK so next lap cannot pass on stale data.
            blk[0] = 0xDEADBEEFu;
            blk[words_per_blk >> 1] = 0xDEADBEEFu;
            blk[words_per_blk - 1u] = 0xDEADBEEFu;
            asm volatile("fence" ::: "memory");

            if constexpr (compute_cycles != 0) {
                riscv_wait(compute_cycles);
            }

            ack_scratch[0] = i + 1u;
            (void)ack_scratch[0];
            asm volatile("fence" ::: "memory");
            noc_async_write_one_packet_with_state</*posted=*/true>(ack_scratch_l1_addr, ack_noc);

            if (++ce == per_e) {
                ce = 0u;
                if (++l == n_load) {
                    l = 0u;
                }
                lw = get_arg_val<uint32_t>(7 + l);
            }
        }

        ack_scratch[1] = verify_errors;
        ack_scratch[2] = recv_tag;
        noc_async_posted_writes_flushed();
        return;
    }

    if constexpr (verify != 0) {
        // Poison all ring slots before first transfer so every slot must be overwritten by incoming data.
        for (uint32_t s = 0; s < window_blocks; ++s) {
            volatile tt_l1_ptr uint32_t* blk =
                reinterpret_cast<volatile tt_l1_ptr uint32_t*>(ring_l1_base + s * block_bytes);
            blk[0] = 0xDEADBEEFu;
            blk[words_per_blk >> 1] = 0xDEADBEEFu;
            blk[words_per_blk - 1u] = 0xDEADBEEFu;
        }
        asm volatile("fence" ::: "memory");
    }

    for (uint32_t i = 0; i < total_blocks; ++i) {
        // Precompute target pointer & expected values BEFORE spinning so the tail-word load runs
        // on the very next cycle after *sent_ptr increments (tightest possible credit-vs-data race window).
        volatile tt_l1_ptr uint32_t* blk =
            reinterpret_cast<volatile tt_l1_ptr uint32_t*>(ring_l1_base + (i & window_mask) * block_bytes);
        const uint32_t dram_blk = i & 63u;
        const uint32_t exp0 = 0xC0000000u | (dram_blk << 16) | 0u;
        const uint32_t exp_mid = 0xC0000000u | (dram_blk << 16) | (words_per_blk >> 1);
        const uint32_t exp_last = 0xC0000000u | (dram_blk << 16) | (words_per_blk - 1u);

        while (true) {
            invalidate_l1_cache();
            if (*sent_ptr > i) {
                break;
            }
        }

        if constexpr (verify != 0) {
            // Read the VERY LAST word of the block first (last flit on the wire).
            const uint32_t got_last = blk[words_per_blk - 1u];
            const uint32_t got_mid = blk[words_per_blk >> 1];
            const uint32_t got0 = blk[0];
            if (got_last != exp_last || got_mid != exp_mid || got0 != exp0) {
                verify_errors++;
            }
            // Re-poison slot BEFORE sending ACK so next lap cannot pass on stale data.
            blk[0] = 0xDEADBEEFu;
            blk[words_per_blk >> 1] = 0xDEADBEEFu;
            blk[words_per_blk - 1u] = 0xDEADBEEFu;
            asm volatile("fence" ::: "memory");
        }

        if constexpr (compute_cycles != 0) {
            riscv_wait(compute_cycles);
        }

        // Write monotonic ack count to local L1 and push via posted NoC0 write.
        ack_scratch[0] = i + 1u;
        (void)ack_scratch[0];
        asm volatile("fence" ::: "memory");
        noc_async_write_one_packet_with_state</*posted=*/true>(ack_scratch_l1_addr, ack_noc);
    }

    ack_scratch[1] = verify_errors;
    ack_scratch[2] = recv_tag;
    noc_async_posted_writes_flushed();
}
