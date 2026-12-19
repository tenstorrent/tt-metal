// SPDX-License-Identifier: Apache-2.0
#pragma once
#include "../norm_input.hpp"

namespace side {
// Match connection/io.cpp and qnorm_read.cpp on the same row owner.
// Preserve the DRAM round trip through X and the BF16 projection inputs.
template <typename Args>
static inline void prepare(Args a) {
    const auto x = TensorAccessor(a, get_arg_val<uint32_t>(0), 6144);
    const auto nx = TensorAccessor(a, get_arg_val<uint32_t>(1), 6144);
    const uint32_t worker = get_arg_val<uint32_t>(9);
    const auto res = TensorAccessor(a, get_arg_val<uint32_t>(10), 6144);
    const auto gamma = TensorAccessor(a, get_arg_val<uint32_t>(11), 6144);
    const auto params = TensorAccessor(a, get_arg_val<uint32_t>(12), 6144);
    cb_reserve_back(5, 3);
    cb_reserve_back(6, 1);
    noc_async_read(gamma.get_noc_addr(0), get_write_ptr(5), 6144);
    auto s = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_write_ptr(6));
    for (uint32_t j = 0; j < 512; ++j) {
        s[j] = j % 128 < 8 ? 0x3f803f80 : 0;
    }
    cb_push_back(6, 1);
    noc_async_read_barrier();
    cb_push_back(5, 3);
    for (uint32_t i = worker; i < 512; i += 6) {
        cb_reserve_back(3, 9);
        for (uint32_t j = 0; j < 3; ++j) {
            noc_async_read(res.get_noc_addr(3 * i + j), get_write_ptr(3) + 6144 * j, 6144);
        }
        noc_async_read_barrier();
        cb_push_back(3, 9);
        cb_wait_front(10, 3);
        noc_async_write(get_read_ptr(10), x.get_noc_addr(i), 6144);
        noc_async_write_barrier();
        cb_pop_front(10, 3);
    }
    // X was packed, consumed and written for every local row. Its
    // scratch is now available to the index norm's independent FIFOs.
    index_norm::load<24, 3>(params, 0);
    for (uint32_t i = worker; i < 512; i += 6) {
        cb_reserve_back(27, 3);
        noc_async_read(x.get_noc_addr(i), get_write_ptr(27), 6144);
        noc_async_read_barrier();
        cb_push_back(27, 3);
        cb_wait_front(32, 3);
        noc_async_write(get_read_ptr(32), nx.get_noc_addr(i), 6144);
        noc_async_write_barrier();
        cb_pop_front(32, 3);
    }
    for (uint32_t j = 0; j < 6; ++j) {
        const uint32_t xy = get_arg_val<uint32_t>(13 + j);
        noc_semaphore_inc(get_noc_addr(xy >> 16, xy & 65535, get_semaphore(11)), 1);
    }
    noc_async_atomic_barrier();
    noc_semaphore_wait(reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_semaphore(11)), 6);
}
}  // namespace side
