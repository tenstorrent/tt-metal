// SPDX-License-Identifier: Apache-2.0
// Page copy / page gather between interleaved DRAM tensors (tt/prefill_pagecopy.py).
//   G == 0: out pages [0, n) = src pages [p0, p0 + n), p0 a common runtime argument.
//   G  > 0: out page i = src page idx[i / G] * G + i % G, idx a uint32 ROW_MAJOR [1, NIDX] DRAM tensor (one page).
// Offsets and indices are runtime data, so one compiled program serves every token count, slot and page table:
// prefill programs then depend on the padded chunk length and the context bucket only.
#include "common.hpp"

using namespace q4;

constexpr uint32_t cb_x = NCT("cb_x"), cb_i = NCT("cb_i");
constexpr uint32_t NB = NCT("nb");  // pages per batch (cb_x holds 2 batches)
constexpr uint32_t G = NCT("g");
constexpr uint32_t NIDX = NCT("nidx");

void kernel_main() {
    const uint32_t a = get_arg_val<uint32_t>(0), b = get_arg_val<uint32_t>(1);
#if defined(COMPILE_FOR_NCRISC)
    const uint32_t src = get_common_arg_val<uint32_t>(0), p0 = get_common_arg_val<uint32_t>(1);
    const uint32_t tsz = get_tile_size(cb_x);
    const InterleavedAddrGenFast<true> gs{
        .bank_base_address = src, .page_size = tsz, .data_format = get_dataformat(cb_x)};
    volatile tt_l1_ptr uint32_t* ids = nullptr;
    if constexpr (G > 0) {
        const InterleavedAddrGen<true> gi{.bank_base_address = p0, .page_size = NIDX * 4};
        cb_reserve_back(cb_i, 1);
        noc_async_read(get_noc_addr(0, gi), get_write_ptr(cb_i), NIDX * 4);
        noc_async_read_barrier();
        ids = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_write_ptr(cb_i));
    }
    for (uint32_t i = a; i < b; i += NB) {
        const uint32_t n = (b - i) < NB ? (b - i) : NB;
        cb_reserve_back(cb_x, NB);
        uint32_t l1 = get_write_ptr(cb_x);
        for (uint32_t j = 0; j < n; j++) {
            uint32_t page;
            if constexpr (G > 0) {
                page = ids[(i + j) / G] * G + (i + j) % G;
            } else {
                page = p0 + i + j;
            }
            noc_async_read_tile(page, gs, l1);
            l1 += tsz;
        }
        noc_async_read_barrier();
        cb_push_back(cb_x, NB);
    }
#elif defined(COMPILE_FOR_BRISC)
    const uint32_t dst = get_common_arg_val<uint32_t>(0);
    for (uint32_t i = a; i < b; i += NB) {
        const uint32_t n = (b - i) < NB ? (b - i) : NB;
        cb_wait_front(cb_x, NB);
        write_pages(dst, cb_x, 0, i, n, 1);
        noc_async_write_barrier();
        cb_pop_front(cb_x, NB);
    }
#endif
}
