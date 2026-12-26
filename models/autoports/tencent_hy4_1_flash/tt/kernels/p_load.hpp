// Prefill: images (tables, zeroed counters) of the next stages from DRAM into this core. Arguments from `a` on: count, then per image
// DRAM address, pages per core, offset in L1. Image page i of core c is page c * pages + i of the buffer.
#pragma once
#include "api/dataflow/dataflow_api.h"
inline void load_images(uint32_t B, uint32_t core, uint32_t a) {
    constexpr uint32_t PAGE = 16384;
    const uint32_t n = get_common_arg_val<uint32_t>(a++);
    for (uint32_t k = 0; k < n; ++k, a += 3) {
        const uint32_t from = get_common_arg_val<uint32_t>(a), pages = get_common_arg_val<uint32_t>(a + 1), to = B + get_common_arg_val<uint32_t>(a + 2);
        for (uint32_t p = 0; p < pages; ++p) {
            const uint32_t i = core * pages + p;
            noc_async_read(get_noc_addr_from_bank_id<true>(i & 7, from + (i >> 3) * PAGE), to + p * PAGE, PAGE);
        }
    }
    noc_async_read_barrier();
}
