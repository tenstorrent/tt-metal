// SPDX-License-Identifier: Apache-2.0
// Build a compact list of tiles. Each tile holds at most MOE_GROUP destinations
// (token * 10 + route within token) for one of the 512 experts.
#include "api/dataflow/dataflow_api.h"
#include "events.hpp"

void kernel_main() {
    events::stamp(0);
    constexpr uint32_t rows = get_compile_time_arg_val(0);
    constexpr uint32_t helpers = get_compile_time_arg_val(1);
    if constexpr (helpers) {
        noc_semaphore_wait(reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_semaphore(4)), helpers);
    }
#if MOE_GROUP > 8
    // No ready count may arrive before all column counters are cleared.
    noc_semaphore_wait(reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_semaphore(5)), 56);
#endif
    events::stamp(1);
    constexpr uint32_t stride = ((MOE_GROUP + 17) / 16) * 16;
    constexpr auto a = TensorAccessorArgs<2>();
    const auto ids = TensorAccessor(a, get_arg_val<uint32_t>(0), 128);
    const uint32_t dst = get_write_ptr(20);
    const uint32_t tmp = get_write_ptr(22);
    for (uint32_t i = 0; i < rows; ++i) {
        noc_async_read(ids.get_noc_addr(i), tmp + 128 * i, 128);
    }
    auto table = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(tmp + 128 * rows);
    for (uint32_t e = 0; e < 512; ++e) {
        table[e] = 0;
    }
    noc_async_read_barrier();
    invalidate_l1_cache();
    events::stamp(2);
    auto slots = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(tmp);
    auto records = reinterpret_cast<volatile tt_l1_ptr uint16_t*>(dst);
    uint32_t groups = 0;
    for (uint32_t i = 0; i < rows; ++i) {
        for (uint32_t j = 0; j < 10; ++j) {
            uint32_t e = slots[32 * i + j];
            uint32_t item = table[e];
            uint32_t g = item >> 6, count = item & 63;
            if (count == 0) {
                g = ++groups;
                records[g * stride] = e;
            }
            records[g * stride + 1] = count + 1;
            records[g * stride + 2 + count] = 10 * i + j;
            table[e] = g * 64 + ((count + 1) & (MOE_GROUP - 1));
        }
#ifdef NEMO_STREAM_TAIL
        // Group IDs increase on first use. The first 128 rows need only
        // groups up to this mark, even if later rows use some of them too.
        static_assert(stride >= 1 + (rows + 127) / 128);
        if ((i & 127) == 127 || i + 1 == rows) {
            records[1 + i / 128] = groups;
        }
#endif
    }
    events::stamp(3);
    records[0] = groups;
    asm volatile("fence" ::: "memory");
    for (uint32_t i = 0; i < 56; ++i) {
        uint32_t xy = get_arg_val<uint32_t>(1 + i);
        noc_semaphore_inc(get_noc_addr(xy >> 16, xy & 65535, get_semaphore(1)), 1);
    }
    noc_async_atomic_barrier();
    events::flush(1);
}
