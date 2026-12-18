// SPDX-License-Identifier: Apache-2.0
#pragma once
#include "api/dataflow/dataflow_api.h"

struct Lane {
    uint32_t id;
    int32_t position;
};

// Row order can change at any scheduling step. Read mapping and position once per worker.
template <uint32_t cb, uint32_t arg>
void load_lanes() {
#ifdef DYNAMIC_STATE
    cb_reserve_back(cb, 1);
    uint32_t buf = get_write_ptr(cb);
    noc_async_read(get_noc_addr_from_bank_id<true>(0, get_arg_val<uint32_t>(arg)), buf, 128);
    noc_async_read(get_noc_addr_from_bank_id<true>(0, get_arg_val<uint32_t>(arg + 1)), buf + 128, 128);
    noc_async_read_barrier();
    invalidate_l1_cache();
#endif
}

template <uint32_t cb>
Lane lane_for(uint32_t row, uint32_t head) {
#ifdef DYNAMIC_STATE
    auto metadata = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_write_ptr(cb));
    return {6 * metadata[row] + head, static_cast<int32_t>(metadata[32 + row])};
#else
    return {6 * row + head, 1};
#endif
}

// A worker owns either consecutive rows of one head or, for paired
// projections at B16, two heads of one row in different waves.
inline uint32_t head_item(uint32_t first, uint32_t index, uint32_t wave) {
#ifdef NEMO_HEAD_WAVES
    return 6 * (first + index / 3) + index % 3 + 3 * wave;
#else
    return 6 * (first + wave) + index;
#endif
}
