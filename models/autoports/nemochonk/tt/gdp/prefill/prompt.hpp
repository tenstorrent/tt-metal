// SPDX-License-Identifier: Apache-2.0
#pragma once
#include "api/dataflow/dataflow_api.h"

struct Prompt {
    uint32_t slot;
    uint32_t count;
    bool fresh;
};

// The trace's row capacity determines all producer/consumer counts. Only
// valid rows contribute keys, values, decay and persistent history.
template <uint32_t cb, uint32_t argument>
inline Prompt read_prompt(uint32_t head, uint32_t capacity) {
#ifdef DYNAMIC_PROMPT
    cb_reserve_back(cb, 1);
    const uint32_t ptr = get_write_ptr(cb);
    noc_async_read(get_noc_addr_from_bank_id<true>(0, get_arg_val<uint32_t>(argument)), ptr, 128);
    noc_async_read_barrier();
    invalidate_l1_cache();
    auto words = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(ptr);
    uint32_t valid = words[2];
    if (valid == 0 || valid > capacity) {
        return {head, 0, true};
    }
    return {6 * words[1] + head, valid, words[0] == 0};
#else
    return {6 * get_arg_val<uint32_t>(argument) + head, capacity, get_arg_val<uint32_t>(argument + 1) == 0};
#endif
}
