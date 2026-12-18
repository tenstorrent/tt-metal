// SPDX-License-Identifier: Apache-2.0
// Page copy between interleaved DRAM tensors at a page offset read from the device (tt/prefill_pagecopy.py
// copy_dyn / copy_to): a traced prefill keeps no request-dependent runtime argument (the token count, the slot).
//   DYN == 1: out pages [0, n) = src pages [off, off + n)
//   DYN == 2: dst pages [off, off + n) = src pages [0, n)          (dst written in place)
// off = MULT * v, v = word 0 of a uint32 ROW_MAJOR [1, 16] DRAM tensor (one 64 B page).
#include "common.hpp"

using namespace q4;

constexpr uint32_t cb_x = NCT("cb_x"), cb_i = NCT("cb_i");
constexpr uint32_t NB = NCT("nb");  // pages per batch (cb_x holds 2 batches)
constexpr uint32_t DYN = NCT("dyn");

#if defined(COMPILE_FOR_NCRISC) || defined(COMPILE_FOR_BRISC)
FORCE_INLINE uint32_t read_off(uint32_t a_off, uint32_t mult) {
    const InterleavedAddrGen<true> g{.bank_base_address = a_off, .page_size = 64};
    const uint32_t l1 = get_write_ptr(cb_i);
    noc_async_read(get_noc_addr(0, g), l1, 64);
    noc_async_read_barrier();
    return reinterpret_cast<volatile tt_l1_ptr uint32_t*>(l1)[0] * mult;
}
#endif

void kernel_main() {
    const uint32_t a = get_arg_val<uint32_t>(0), b = get_arg_val<uint32_t>(1);
#if defined(COMPILE_FOR_NCRISC)
    const uint32_t src = get_common_arg_val<uint32_t>(0), a_off = get_common_arg_val<uint32_t>(1),
                   mult = get_common_arg_val<uint32_t>(2);
    const uint32_t tsz = get_tile_size(cb_x);
    const InterleavedAddrGenFast<true> gs{
        .bank_base_address = src, .page_size = tsz, .data_format = get_dataformat(cb_x)};
    const uint32_t off = DYN == 1 ? read_off(a_off, mult) : 0;
    for (uint32_t i = a; i < b; i += NB) {
        const uint32_t n = (b - i) < NB ? (b - i) : NB;
        cb_reserve_back(cb_x, NB);
        uint32_t l1 = get_write_ptr(cb_x);
        for (uint32_t j = 0; j < n; j++) {
            noc_async_read_tile(off + i + j, gs, l1);
            l1 += tsz;
        }
        noc_async_read_barrier();
        cb_push_back(cb_x, NB);
    }
#elif defined(COMPILE_FOR_BRISC)
    const uint32_t dst = get_common_arg_val<uint32_t>(0), a_off = get_common_arg_val<uint32_t>(1),
                   mult = get_common_arg_val<uint32_t>(2);
    const uint32_t off = DYN == 2 ? read_off(a_off, mult) : 0;
    for (uint32_t i = a; i < b; i += NB) {
        const uint32_t n = (b - i) < NB ? (b - i) : NB;
        cb_wait_front(cb_x, NB);
        write_pages(dst, cb_x, 0, off + i, n, 1);
        noc_async_write_barrier();
        cb_pop_front(cb_x, NB);
    }
#endif
}
