// SPDX-License-Identifier: Apache-2.0
#include "api/dataflow/dataflow_api.h"
#include "../kernels/dense_exchange.hpp"

using namespace dense_exchange;

void kernel_main() {
    constexpr uint32_t cols = get_compile_time_arg_val(0);
    constexpr uint32_t groups = get_compile_time_arg_val(1);
    constexpr uint32_t rows = get_compile_time_arg_val(2);
    constexpr uint32_t batch = rows * groups;
    constexpr uint32_t peers = 96 / cols;
    constexpr uint32_t bytes = 64 * batch * cols;
    const auto x = get_arg_val<uint32_t>(0);
    const auto partial = get_arg_val<uint32_t>(1);
    const auto slot = get_arg_val<uint32_t>(2);
    auto addr = [](uint32_t i, uint32_t ptr) {
        const auto xy = get_arg_val<uint32_t>(3 + i);
        return get_noc_addr(xy >> 16, xy & 65535, ptr);
    };
    auto wait = [](uint32_t i, uint32_t n) {
        noc_semaphore_wait_min(reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_semaphore(i)), n);
    };
    // Each 32-channel tile has one or two groups of up to eight rows.
    // Each group has two faces, with a 16-channel half-row at each offset.
    auto stripe = [](uint32_t c, uint32_t r, uint32_t f) {
        return (((c * groups + r / rows) * 2 + f) * rows + r % rows) * 32;
    };
    auto exchange = [&](uint32_t pass, uint32_t src) {
        const uint32_t buffer = pass ? activation : 0;
        const uint32_t count = pass ? bytes * ratio : bytes;
        const auto dst = get_write_ptr(buffer) + slot * count;
        for (uint32_t i = 0; i < peers; ++i) {
            if (pass || i != slot) {
                noc_async_write(src, addr(batch + i, dst), count);
            }
        }
        noc_async_write_barrier();
        for (uint32_t i = 0; i < peers; ++i) {
            noc_semaphore_inc(addr(batch + i, get_semaphore(2)), 1);
        }
        noc_async_atomic_barrier();
        wait(2, (pass + 1) * peers);
        cb_push_back(buffer, 96 * groups);
    };
    cb_reserve_back(0, 96 * groups);
    wait(1, 1);
    const auto local = get_write_ptr(18);
    const auto packed = get_write_ptr(0) + slot * bytes;
    for (uint32_t r = 0; r < batch; ++r) {
        noc_async_read(addr(r, x + slot * cols * 64), local + r * cols * 64, cols * 64);
    }
    noc_async_read_barrier();
    for (uint32_t c = 0; c < cols; ++c) {
        for (uint32_t r = 0; r < batch; ++r) {
            for (uint32_t f = 0; f < 2; ++f) {
                noc_async_write(local + (r * cols + c) * 64 + f * 32, get_noc_addr(packed + stripe(c, r, f)), 32);
            }
        }
    }
    noc_async_write_barrier();
    exchange(0, packed);
    cb_reserve_back(activation, 96 * groups);
    cb_wait_front(16, cols * groups);
    exchange(1, get_read_ptr(16));
    cb_pop_front(16, cols * groups);

    cb_wait_front(result, cols * groups);
    const auto partials = get_read_ptr(result);
    for (uint32_t c = 0; c < cols; ++c) {
        for (uint32_t r = 0; r < batch; ++r) {
            for (uint32_t f = 0; f < 2; ++f) {
                noc_async_write(partials + stripe(c, r, f), addr(r, partial + (slot * cols + c) * 64 + f * 32), 32);
            }
        }
    }
    noc_async_write_barrier();
    cb_pop_front(result, cols * groups);
    noc_semaphore_inc(addr(0, get_semaphore(0)), 1);
    noc_async_atomic_barrier();
}
