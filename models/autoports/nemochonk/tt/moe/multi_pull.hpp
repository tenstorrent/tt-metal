// SPDX-License-Identifier: Apache-2.0
#pragma once

template <uint32_t cb, uint32_t tiles, uint32_t bytes>
void pull(uint64_t src) {
    constexpr uint32_t bytes_per_packet = 4 * bytes;
    cb_reserve_back(cb, tiles);
    uint32_t dst = get_write_ptr(cb);
    for (uint32_t i = 0; i < tiles * bytes; i += bytes_per_packet) {
        noc_async_read_one_packet(src + i, dst + i, bytes_per_packet);
    }
    noc_async_read_barrier();
    cb_push_back(cb, tiles);
}
