// SPDX-License-Identifier: Apache-2.0
#pragma once
#include "api/dataflow/dataflow_api.h"
#include "ckernel.h"
#include "ckernel_defs.h"

namespace weighted {
inline void zero_pad() {
    // Expert scatter writes the first 768 values in each 1024-value page.
    // Install zero tails once; each row reuses this same ten-page CB.
    for (uint32_t e = 0; e < 10; ++e) {
        auto p = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_write_ptr(18) + 2048 * e + 1536);
        for (uint32_t j = 0; j < 128; ++j) {
            p[j] = 0;
        }
    }
}

template <typename T>
void row(uint32_t row, const T& selected, const T& products, const T& partial, uint32_t scratch) {
    cb_reserve_back(18, 10);
    noc_async_read(selected.get_noc_addr(row), scratch, 128);
    for (uint32_t e = 0; e < 10; ++e) {
        noc_async_read(products.get_noc_addr(10 * row + e), get_write_ptr(18) + 2048 * e, 1536);
    }
    noc_async_read_barrier();
    cb_push_back(18, 10);
    invalidate_l1_cache();
    auto weights = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(scratch + 64);
    for (uint32_t e = 0; e < 10; ++e) {
        ckernel::mailbox_write(ckernel::ThreadId::MathThreadId, weights[e]);
    }
    cb_wait_front(19, 1);
    noc_async_write(get_read_ptr(19), partial.get_noc_addr(row) + 6144, 2048);
    noc_async_write_barrier();
    cb_pop_front(19, 1);
}
}  // namespace weighted
