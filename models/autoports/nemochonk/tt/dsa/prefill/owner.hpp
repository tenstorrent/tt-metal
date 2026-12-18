// SPDX-License-Identifier: Apache-2.0
#pragma once
#include "io.hpp"

namespace pf {
// Before reusing SORT for attention, wait for every shard's merge to
// finish reading the winners. Each shard uses a separate receive counter.
inline void release_winners(uint32_t id) {
    const uint32_t s = get_semaphore(4);
    for (uint32_t j = 0; j < SHARDS; ++j) {
        const auto xy = get_arg_val<uint32_t>(9 + id - id % SHARDS + j);
        noc_semaphore_inc(get_noc_addr(xy >> 16, xy & 65535, s), 1);
    }
    noc_async_atomic_barrier();
    noc_semaphore_wait(words(s), SHARDS);
}

template <class Output>
inline void return_heads(uint32_t id, uint32_t rank, uint32_t live, uint32_t nr, uint32_t base, const Output& out) {
    if (!owns_heads(id)) {
        return;
    }
    if (nr < LOCAL_ROWS) {
        zero(heads(base, nr, 0), (LOCAL_ROWS - nr) * 8192);
        noc_async_read_barrier();
    }
    // Even an inactive worker drains every inbound Q before releasing
    // the sender to reuse these buffers for returned heads.
    noc_semaphore_wait_min(words(get_semaphore(DELIVERED)), 3 * LOCAL_ROWS);
    const auto xy = get_arg_val<uint32_t>(SENDER_ARG);
    noc_semaphore_inc(get_noc_addr(xy >> 16, xy & 65535, get_semaphore(READY)), 1);
    noc_async_atomic_barrier();
    noc_semaphore_wait(words(get_semaphore(DELIVERED)), 6 * LOCAL_ROWS);
    for (uint32_t owner = 0; owner < 4; ++owner) {
        if (owner == rank) {
            continue;
        }
        for (uint32_t r = 0; r < LOCAL_ROWS; ++r) {
            const auto row = query_row(group_start(0, id), id, r, owner);
            if (row < live) {
                noc_async_write(inbox(base, r, owner), out.get_noc_addr(row), 2048);
            }
        }
    }
    noc_async_write_barrier();
}
}  // namespace pf
