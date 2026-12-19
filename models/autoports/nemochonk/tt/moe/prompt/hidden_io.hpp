// SPDX-License-Identifier: Apache-2.0
#pragma once
#include "api/dataflow/dataflow_api.h"
#include "shared_width.hpp"

namespace projection {
inline void wait_for_w1(uint32_t p) {
    // Neither consumer resets these counters. The reader and writer
    // may advance independently after all sixteen producers arrive.
    auto flag = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_semaphore(8 + p / 4));
    noc_semaphore_wait_min(flag, 0x10101010u & (~0u << (8 * (3 - p % 4))));
}

#ifdef NEMO_HIDDEN_L1
template <typename Peer>
inline void read_hidden(uint32_t source, uint32_t index, Peer peer) {
    constexpr auto slots = hidden_l1::outputs * hidden_l1::stripes;
    auto address = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_semaphore(1));
    noc_semaphore_wait_min(address, 1);
    const auto from = *address + source / 32 % slots * 4096;
    cb_reserve_back(27, 32);
    const auto dst = get_write_ptr(27);
    for (uint32_t j = 0; j < 16; ++j) {
        const auto lane = (j + index) % 16;
        const auto xy = peer(lane);
        const auto src = get_noc_addr(xy >> 16, xy & 65535, from);
        noc_async_read_one_packet(src, dst + lane * 4096, 4096);
    }
    noc_async_read_barrier();
    cb_push_back(27, 32);
}
#endif
}  // namespace projection
