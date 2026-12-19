// SPDX-License-Identifier: Apache-2.0
#pragma once
#include "api/dataflow/dataflow_api.h"

#ifdef NEMO_PIPELINE_SCAN
// Each slot has its own completion counter. Slot 6 is already used
// for the scan writers' panel barrier.
inline uint32_t scan_signal(uint32_t chunk) { return chunk % 3 == 2 ? 7 : 4 + chunk % 3; }
#endif

struct Prompt {
    uint32_t slot;
    uint32_t count;
    bool fresh;
};

#ifdef NEMO_PAGE_CARRY
static_assert(NEMO_PAGE_CARRY == 16);
inline uint32_t checkpoint_rows(const Prompt& meta) { return (meta.count & 31) ? meta.count & ~31u : 0; }
#endif

#ifdef NEMO_PACK_ROWS
// A cold packed trace has independent 128-row segments. Keep the page
// resident on the reader or writer while their physical rings advance.
static_assert(NEMO_PACK_ROWS == 128);
template <uint32_t cb>
inline Prompt segment_prompt(uint32_t head, uint32_t start) {
    const auto words = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_write_ptr(cb));
    const uint32_t i = 2 * (start / NEMO_PACK_ROWS);
    return {6 * words[i] + head, words[i + 1], true};
}
#endif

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
#ifdef NEMO_PACK_ROWS
    return segment_prompt<cb>(head, 0);
#else
    auto words = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(ptr);
    // The second argument is an offset into the physical trace when
    // metadata supplies the absolute start of the whole prefill.
    const uint32_t offset = get_arg_val<uint32_t>(argument + 1);
    if (words[2] <= offset) {
        return {head, 0, true};
    }
    const uint32_t left = words[2] - offset;
    return {6 * words[1] + head, left < capacity ? left : capacity, words[0] == 0 && offset == 0};
#endif
#else
    return {6 * get_arg_val<uint32_t>(argument) + head, capacity, get_arg_val<uint32_t>(argument + 1) == 0};
#endif
}
