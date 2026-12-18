// SPDX-License-Identifier: Apache-2.0
#include "api/dataflow/dataflow_api.h"
#include "topk.hpp"
constexpr uint32_t batch = get_compile_time_arg_val(0);
constexpr uint32_t routers = get_compile_time_arg_val(1);
constexpr uint32_t rows = batch / routers;
constexpr uint32_t worker_arg = 7 + batch;
uint64_t remote(uint32_t xy, uint32_t addr) { return get_noc_addr(xy >> 16, xy & 65535, addr); }
void notify(uint32_t worker, uint32_t id) {
    noc_semaphore_inc(remote(get_arg_val<uint32_t>(worker_arg + worker), get_semaphore(id)), 1);
}
void kernel_main() {
    const uint32_t first = get_arg_val<uint32_t>(0);
    auto addr = [&](uint32_t i, uint32_t arg) {
        return remote(get_arg_val<uint32_t>(7 + first + i * routers), get_arg_val<uint32_t>(arg));
    };
    constexpr auto gargs = TensorAccessorArgs<2>();
    constexpr auto bargs = TensorAccessorArgs<gargs.next_compile_time_args_offset()>();
    const auto gamma = TensorAccessor(gargs, get_arg_val<uint32_t>(5), 6144);
    const auto bias = TensorAccessor(bargs, get_arg_val<uint32_t>(6), 2048);
    cb_reserve_back(3, 9 * rows);
    cb_reserve_back(5, 3);
    cb_reserve_back(6, 1);
    cb_reserve_back(14, 3);
    for (uint32_t u = 0; u < rows; ++u) {
        noc_async_read(addr(u, 1), get_write_ptr(3) + u * 18432, 18432);
    }
    noc_async_read(gamma.get_noc_addr(0), get_write_ptr(5), 6144);
    auto buffer = get_write_ptr(14);
    noc_async_read(bias.get_noc_addr(0), buffer, 2048);
    auto scaler = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_write_ptr(6));
    for (uint32_t i = 0; i < 512; ++i) {
        scaler[i] = i % 128 < 8 ? 0x3f803f80 : 0;
    }
    cb_push_back(6, 1);
    noc_async_read_barrier();
    cb_push_back(3, 9 * rows);
    cb_push_back(5, 3);
    for (uint32_t u = 0; u < rows; ++u) {
        cb_wait_front(10, 3);
        noc_async_write(get_read_ptr(10), addr(u, 2), 6144);
        noc_async_write_barrier();
        cb_pop_front(10, 3);
    }
    // First 24 are latent workers, followed by 32 expert-up workers.
    // The first 16 expert-up workers also own the router columns.
    for (uint32_t i = 0; i < 40; ++i) {
        notify(i, 1);
    }
    noc_async_atomic_barrier();
    noc_semaphore_wait(reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_semaphore(2)), 40);
    for (uint32_t u = 0; u < rows; ++u) {
        noc_async_read(addr(u, 3), buffer + 2048, 2048);
        noc_async_read_barrier();
        select_experts(buffer);
        noc_async_write(buffer + 4096, addr(u, 4), 128);
        noc_async_write_barrier();
    }
    for (uint32_t i = 0; i < 56; ++i) {
        notify(i, 3);
        if (i >= 24) {
            notify(i, 4);
        }
    }
    noc_async_atomic_barrier();
    if (first == 0) {
        // Each row has its own activation buffer. Release its down projection
        // while the producers immediately start the following row.
        auto ready = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_semaphore(5));
        for (uint32_t u = 0; u < batch; ++u) {
            noc_semaphore_wait(ready, 32);
            noc_semaphore_set(ready, 0);
            for (uint32_t i = 0; i < 56; ++i) {
                notify(i, 5);
            }
            noc_async_atomic_barrier();
        }
    }
}
