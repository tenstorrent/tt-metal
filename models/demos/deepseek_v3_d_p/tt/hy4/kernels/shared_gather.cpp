// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0

// Chip-local dispatch of a sliced MoE layer (tt/hy4/shared_experts.py), data movement only, no fabric: the rows of
// x [S, hidden] (BF16, row-major, DRAM interleaved: page = row) copied to the rows of the chip's dispatch buffer
// [cap, hidden] that shared_index.cpp gave their (token, pick) pairs. This core owns the tokens [t0, t1): it reads
// their row-index pages, then per batch of `batch` tokens reads the rows into L1 and writes each to the rows of its
// local picks (a row index of `cap` or more is a pick of another chip's expert: skipped). With HY4_GATHER_SKIP the
// row of a token with no local pick is not read either.
//
// compile-time args: [cb, row_bytes, topk, cap, index_page, batch, max_tokens]
// A core runs it on one data-movement processor or on both (each its own scratch buffer and half of the tokens).
// runtime args (per core): [t0, t1];  common runtime args: [x, row index, dispatch buffer] addresses

#include <stdint.h>

#include "api/dataflow/dataflow_api.h"

void kernel_main() {
    constexpr uint32_t cb = get_compile_time_arg_val(0);
    constexpr uint32_t row_bytes = get_compile_time_arg_val(1);
    constexpr uint32_t topk = get_compile_time_arg_val(2);
    constexpr uint32_t cap = get_compile_time_arg_val(3);
    constexpr uint32_t index_page = get_compile_time_arg_val(4);
    constexpr uint32_t batch = get_compile_time_arg_val(5);
    constexpr uint32_t max_tokens = get_compile_time_arg_val(6);
    constexpr uint32_t BANKS = 8;
    static_assert(row_bytes % 64 == 0 && index_page % 64 == 0 && topk * 4 <= index_page);

    const uint32_t t0 = get_arg_val<uint32_t>(0);
    const uint32_t t1 = get_arg_val<uint32_t>(1);
    const uint32_t x_addr = get_common_arg_val<uint32_t>(0);
    const uint32_t index_addr = get_common_arg_val<uint32_t>(1);
    const uint32_t out_addr = get_common_arg_val<uint32_t>(2);
    if (t1 <= t0 || t1 - t0 > max_tokens) {
        return;
    }

    // L1 scratch, 64-byte aligned: [row-index pages of the core's tokens][batch rows]
    const uint32_t l1 = (get_write_ptr(cb) + 63) & ~63u;
    const uint32_t rows_l1 = l1 + max_tokens * index_page;

    for (uint32_t t = t0; t < t1; ++t) {
        noc_async_read(
            get_noc_addr_from_bank_id<true>(t % BANKS, index_addr + (t / BANKS) * index_page),
            l1 + (t - t0) * index_page,
            index_page);
    }
    noc_async_read_barrier();

    for (uint32_t first = t0; first < t1; first += batch) {
        const uint32_t last = first + batch < t1 ? first + batch : t1;
        for (uint32_t t = first; t < last; ++t) {
#ifdef HY4_GATHER_SKIP
            // a token none of whose picks is local (a padded token among them) is written nowhere: not read
            volatile tt_l1_ptr uint32_t* rows =
                reinterpret_cast<volatile tt_l1_ptr uint32_t*>(l1 + (t - t0) * index_page);
            bool any = false;
            for (uint32_t k = 0; k < topk; ++k) {
                any = any || rows[k] < cap;
            }
            if (!any) {
                continue;
            }
#endif
            noc_async_read(
                get_noc_addr_from_bank_id<true>(t % BANKS, x_addr + (t / BANKS) * row_bytes),
                rows_l1 + (t - first) * row_bytes,
                row_bytes);
        }
        noc_async_read_barrier();
        for (uint32_t t = first; t < last; ++t) {
            volatile tt_l1_ptr uint32_t* rows =
                reinterpret_cast<volatile tt_l1_ptr uint32_t*>(l1 + (t - t0) * index_page);
            for (uint32_t k = 0; k < topk; ++k) {
                const uint32_t row = rows[k];
                if (row < cap) {
                    noc_async_write(
                        rows_l1 + (t - first) * row_bytes,
                        get_noc_addr_from_bank_id<true>(row % BANKS, out_addr + (row / BANKS) * row_bytes),
                        row_bytes);
                }
            }
        }
        noc_async_write_barrier();  // the rows' L1 slots are reused by the next batch
    }
}
