// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#include <cstdint>
#include "api/dataflow/dataflow_api.h"

constexpr uint32_t ROLE = get_compile_time_arg_val(0);  // 0=ordering_verifier, 1=dram_contender

FORCE_INLINE uint32_t make_stamp(uint32_t round, uint32_t page) { return (round << 16) | (page + 1u); }

void kernel_main() {
    size_t arg_idx = 0;
    const uint32_t dram_noc_x = get_arg_val<uint32_t>(arg_idx++);
    const uint32_t dram_noc_y = get_arg_val<uint32_t>(arg_idx++);
    const uint32_t dram_base_addr = get_arg_val<uint32_t>(arg_idx++);
    const uint32_t l1_buf_addr = get_arg_val<uint32_t>(arg_idx++);
    const uint32_t page_bytes = get_arg_val<uint32_t>(arg_idx++);
    const uint32_t pages_per_round = get_arg_val<uint32_t>(arg_idx++);
    const uint32_t num_rounds = get_arg_val<uint32_t>(arg_idx++);
    const uint32_t sem_l1_addr = get_arg_val<uint32_t>(arg_idx++);
    const uint32_t result_l1_addr = get_arg_val<uint32_t>(arg_idx++);

    if constexpr (ROLE == 0) {
        auto* sem = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(sem_l1_addr);
        auto* results = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(result_l1_addr);
        auto* l1_words = reinterpret_cast<tt_l1_ptr uint32_t*>(l1_buf_addr);
        const uint32_t last_word_idx = (page_bytes / sizeof(uint32_t)) - 1;

        uint32_t mismatches = 0;
        uint32_t first_bad_round = 0;
        uint32_t first_bad_got = 0;
        uint32_t first_bad_exp = 0;

        for (uint32_t r = 1; r <= num_rounds; ++r) {
            while (*sem < r) {
                invalidate_l1_cache();
            }
            const uint32_t round_base = dram_base_addr + (r - 1) * pages_per_round * page_bytes;
            // Read pages in reverse order so the last (fused) DRAM write is checked immediately after sem arrives.
            for (int32_t p = static_cast<int32_t>(pages_per_round) - 1; p >= 0; --p) {
                const uint64_t dram_noc = get_noc_addr(dram_noc_x, dram_noc_y, round_base + p * page_bytes);
                noc_async_read(dram_noc, l1_buf_addr, page_bytes);
                noc_async_read_barrier();
                invalidate_l1_cache();
                const uint32_t exp = make_stamp(r, static_cast<uint32_t>(p));
                const uint32_t got0 = l1_words[0];
                const uint32_t got1 = l1_words[last_word_idx];
                if (got0 != exp || got1 != exp) {
                    if (mismatches == 0) {
                        first_bad_round = r;
                        first_bad_got = (got0 != exp) ? got0 : got1;
                        first_bad_exp = exp;
                    }
                    ++mismatches;
                }
            }
        }
        results[0] = num_rounds;
        results[1] = mismatches;
        results[2] = first_bad_round;
        results[3] = first_bad_got;
        results[4] = first_bad_exp;

        // Notify any local DRAM contender cores to exit.
        const uint32_t num_contenders = get_arg_val<uint32_t>(arg_idx++);
        for (uint32_t c = 0; c < num_contenders; ++c) {
            const uint32_t cx = get_arg_val<uint32_t>(arg_idx++);
            const uint32_t cy = get_arg_val<uint32_t>(arg_idx++);
            noc_semaphore_inc(get_noc_addr(cx, cy, sem_l1_addr), 1u);
        }
        if (num_contenders > 0) {
            noc_async_atomic_barrier();
        }
    } else {
        // DRAM contender: saturate target DRAM bank with 4 KiB writes to create realistic GDDR6 bank contention.
        auto* stop_flag = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(sem_l1_addr);
        uint32_t i = 0;
        while (*stop_flag == 0) {
            invalidate_l1_cache();
            const uint64_t dram_noc = get_noc_addr(dram_noc_x, dram_noc_y, dram_base_addr + (i & 31u) * page_bytes);
            noc_async_write(l1_buf_addr, dram_noc, page_bytes);
            if ((i & 7u) == 7u) {
                noc_async_write_barrier();
            }
            ++i;
        }
        noc_async_write_barrier();
    }
}
