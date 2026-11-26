// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0

// Row index of a sliced MoE layer's chip-local dispatch (tt/hy4/shared_experts.py), data movement only, no fabric.
//
// Every chip holds the chunk's picks [S, topk] (uint16, row-major: one aligned page a token) and, per source chunk r
// of `tokens` tokens (the tokens one chip of the sequence axis contributed), the row of offset_cumsum's offsets
// [chunks, experts]: where that chunk's rows of each expert start in the chip's dispatch buffer. This core takes
// chunk r: it walks the chunk's (token, pick) pairs in order and gives each pair whose expert is one of the chip's
// `local` experts [base, base + local) the next row of that expert's region; every other pair, and a row at or past
// the buffer's `cap` rows, gets `cap` (the skip value). The result is the chunk's part of the [S, topk] uint32
// row index (one aligned page a token), which the row gather (shared_gather.cpp) and the row-indexed
// post_combine_reduce read.
//
// A row-major page p of a DRAM-interleaved tensor is in bank p % 8 at (p / 8) * page: the pages of a chunk that sit
// in one bank are contiguous, so the chunk is 8 reads and 8 writes.
//
// compile-time args: [cb, tokens, topk, local, cap, idx_page, out_page, off_page]
// runtime arg (per core): [r];  common runtime args: [indices, offsets, expert table, row index] addresses

#include <stdint.h>

#include "api/dataflow/dataflow_api.h"

void kernel_main() {
    constexpr uint32_t cb = get_compile_time_arg_val(0);
    constexpr uint32_t tokens = get_compile_time_arg_val(1);
    constexpr uint32_t topk = get_compile_time_arg_val(2);
    constexpr uint32_t local = get_compile_time_arg_val(3);
    constexpr uint32_t cap = get_compile_time_arg_val(4);
    constexpr uint32_t idx_page = get_compile_time_arg_val(5);
    constexpr uint32_t out_page = get_compile_time_arg_val(6);
    constexpr uint32_t off_page = get_compile_time_arg_val(7);
    constexpr uint32_t BANKS = 8;
    constexpr uint32_t n = tokens / BANKS;  // pages of the chunk in a bank
    static_assert(tokens % BANKS == 0 && idx_page % 64 == 0 && out_page % 64 == 0 && off_page % 64 == 0);
    static_assert(topk * 2 <= idx_page && topk * 4 <= out_page);

    const uint32_t r = get_arg_val<uint32_t>(0);
    const uint32_t idx_addr = get_common_arg_val<uint32_t>(0);
    const uint32_t off_addr = get_common_arg_val<uint32_t>(1);
    const uint32_t table_addr = get_common_arg_val<uint32_t>(2);
    const uint32_t out_addr = get_common_arg_val<uint32_t>(3);

    // L1 scratch, 64-byte aligned: [picks of the chunk, by bank][row index of the chunk, by bank][counters][table]
    const uint32_t l1 = (get_write_ptr(cb) + 63) & ~63u;
    const uint32_t idx_l1 = l1;
    const uint32_t out_l1 = idx_l1 + BANKS * n * idx_page;
    const uint32_t ctr_l1 = out_l1 + BANKS * n * out_page;
    const uint32_t table_l1 = ctr_l1 + off_page;

    for (uint32_t b = 0; b < BANKS; ++b) {
        noc_async_read(
            get_noc_addr_from_bank_id<true>(b, idx_addr + r * n * idx_page), idx_l1 + b * n * idx_page, n * idx_page);
    }
    noc_async_read(get_noc_addr_from_bank_id<true>(r % BANKS, off_addr + (r / BANKS) * off_page), ctr_l1, off_page);
    noc_async_read(get_noc_addr_from_bank_id<true>(0, table_addr), table_l1, 64);
    noc_async_read_barrier();

    volatile tt_l1_ptr uint32_t* ctr = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(ctr_l1);
    const uint32_t base = *reinterpret_cast<volatile tt_l1_ptr uint32_t*>(table_l1);  // the chip's first expert
    for (uint32_t j = 0; j < tokens; ++j) {
        const uint32_t at = (j % BANKS) * n + j / BANKS;  // the token's page in the staged chunk
        volatile tt_l1_ptr uint16_t* in = reinterpret_cast<volatile tt_l1_ptr uint16_t*>(idx_l1 + at * idx_page);
        volatile tt_l1_ptr uint32_t* out = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(out_l1 + at * out_page);
        for (uint32_t k = 0; k < topk; ++k) {
            const uint32_t e = in[k];
            uint32_t row = cap;
            if (e - base < local) {
                const uint32_t next = ctr[e];
                if (next < cap) {
                    ctr[e] = next + 1;
                    row = next;
                }
            }
            out[k] = row;
        }
    }

    for (uint32_t b = 0; b < BANKS; ++b) {
        noc_async_write(
            out_l1 + b * n * out_page, get_noc_addr_from_bank_id<true>(b, out_addr + r * n * out_page), n * out_page);
    }
    noc_async_write_barrier();
}
