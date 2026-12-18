// SPDX-License-Identifier: Apache-2.0
#pragma once
#include "noc.hpp"

namespace dsa {
// The first B workers normalize the input. The next B normalize projected
// index keys. A single join worker preserves the boundary producer count.
template <class Args>
inline void normalize_index(const Args& args, uint32_t stride) {
    constexpr auto users = get_compile_time_arg_val(0);
    static_assert(users <= N);
    const auto lane = get_arg_val<uint32_t>(0);
    const auto leader = get_arg_val<uint32_t>(1);
    constexpr uint32_t gate = 15;
    if (lane == 2 * users) {
        wait_for(gate, users);
        noc_semaphore_inc(at(leader, get_semaphore(2)), 2);
        noc_async_atomic_barrier();
        return;
    }
    if (lane >= 2 * users) {
        return;
    }
    const auto key = lane >= users;
    const auto row = lane % users;
    const auto params = TensorAccessor(args, get_arg_val<uint32_t>(79), 6144);
    cb_reserve_back(51, 3);
    cb_reserve_back(52, 3);
    noc_async_read(params.get_noc_addr(key * 2), get_write_ptr(51), 6144);
    noc_async_read(params.get_noc_addr(key * 2 + 1), get_write_ptr(52), 6144);
    cb_reserve_back(50, 1);
    zero(get_write_ptr(50), 2048);
    noc_async_read_barrier();
    auto scaler = words(get_write_ptr(50));
    for (uint32_t f = 0; f < 4; ++f) {
        for (uint32_t c = 0; c < 8; ++c) {
            scaler[f * 128 + c] = 0x3f803f80;
        }
    }
    cb_push_back(50, 1);
    cb_push_back(51, 3);
    cb_push_back(52, 3);

    wait_for(gate, 1 + key);
    const auto xy = key ? leader : get_arg_val<uint32_t>(80);
    const auto k = get_arg_val<uint32_t>(71) + row * stride;
    const auto src = at(xy, key ? k : get_arg_val<uint32_t>(81));
    const auto dst = at(xy, key ? k : get_arg_val<uint32_t>(82));
    // Match index_io.cpp's repeated key over exactly three full tiles.
    const uint32_t bytes = key ? 256 : 6144;
    cb_reserve_back(53, 3);
    for (uint32_t i = 0; i < 6144; i += bytes) {
        noc_async_read(src, get_write_ptr(53) + i, bytes);
    }
    noc_async_read_barrier();
    cb_push_back(53, 3);
    cb_wait_front(58, 3);
    noc_async_write(get_read_ptr(58), dst, bytes);
    noc_async_write_barrier();
    cb_pop_front(58, 3);
    if (key) {
        // The peer list is rotated to the first worker of our group.
        signal(peer(2 * users - (users / N) * N), gate);
    } else {
        for (uint32_t i = 0; i < 6; ++i) {
            signal(get_arg_val<uint32_t>(83 + i), 2);
        }
    }
    noc_async_atomic_barrier();
}
}  // namespace dsa
