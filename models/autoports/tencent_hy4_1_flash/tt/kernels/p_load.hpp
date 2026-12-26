// Prefill: images (tables, zeroed counters) of the next stages from DRAM into this core. Arguments from `a` on: count, then per image
// DRAM address, pages per core (| 0x100: the same for a whole grid row), offset in L1. Image page i of core c is page c * pages + i of
// the buffer, of grid row y page y * pages + i. Or bytes per core << 16: a power of two from 64 to 8192, slots of cores one after the other.
#pragma once
#include "api/dataflow/dataflow_api.h"
inline void load_images(uint32_t B, uint32_t core, uint32_t a) {
    constexpr uint32_t PAGE = 16384;
    const uint32_t n = get_common_arg_val<uint32_t>(a++);
    for (uint32_t k = 0; k < n; ++k, a += 3) {
        const uint32_t from = get_common_arg_val<uint32_t>(a), w = get_common_arg_val<uint32_t>(a + 1), pages = w & 0xff, me = w >> 8 & 1 ? core / 11 : core, to = B + get_common_arg_val<uint32_t>(a + 2);
        if (const uint32_t slot = w >> 16) {
            const uint32_t o = core * slot, i = o / PAGE;
            noc_async_read(get_noc_addr_from_bank_id<true>(i & 7, from + (i >> 3) * PAGE + o % PAGE), to, slot);
            continue;
        }
        for (uint32_t p = 0; p < pages; ++p) {
            const uint32_t i = me * pages + p;
            noc_async_read(get_noc_addr_from_bank_id<true>(i & 7, from + (i >> 3) * PAGE), to + p * PAGE, PAGE);
        }
    }
    noc_async_read_barrier();
}
