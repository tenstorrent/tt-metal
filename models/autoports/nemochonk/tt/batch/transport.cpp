// SPDX-License-Identifier: Apache-2.0
#include "api/dataflow/dataflow_api.h"

#include "../gdp/markers.hpp"

uint64_t remote(uint32_t xy, uint32_t addr) { return get_noc_addr(xy >> 16, xy & 65535, addr); }

void kernel_main() {
    Markers stamps;
    stamps.mark(0);
    constexpr auto up = get_compile_time_arg_val(0);
    constexpr auto down = get_compile_time_arg_val(1);
    constexpr auto dk = get_compile_time_arg_val(2);
    constexpr auto rows = get_compile_time_arg_val(3);
    constexpr auto users = get_compile_time_arg_val(4);
    constexpr auto groups = users / rows;
    constexpr auto width = get_compile_time_arg_val(5);
    const auto slot = get_arg_val<uint32_t>(0);
    const auto leader = get_arg_val<uint32_t>(7);
    for (uint32_t pass = 0; pass < 2; ++pass) {
        uint32_t x = pass ? 2 : 0;
        uint32_t y = pass ? 17 : 16;
        uint32_t kt = pass ? dk : 96;
        uint32_t cols = pass ? down : up;
        uint32_t src = get_arg_val<uint32_t>(1 + pass * 2);
        uint32_t dst = get_arg_val<uint32_t>(2 + pass * 2);
        cb_reserve_back(x, kt * groups);
        noc_semaphore_wait(reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_semaphore(1)), pass + 1);
        stamps.mark(1 + 5 * pass);
#ifdef INDEXER
        if (!pass && !slot) {
            noc_semaphore_inc(remote(get_arg_val<uint32_t>(5), get_semaphore(2)), 1);
            noc_async_atomic_barrier();
        }
        if (!pass && slot >= 16 && slot < 22) {
            noc_semaphore_wait(reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_semaphore(2)), 1);
        }
#endif
        stamps.mark(2 + 5 * pass);
        for (uint32_t u = 0; u < users; ++u) {
            const auto xy = get_arg_val<uint32_t>(7 + u);
            uint64_t base = pass ? remote(leader, src + u * kt * 64) : remote(xy, src);
            uint32_t tile = get_write_ptr(x) + (u / rows) * kt * rows * 64 + (u % rows) * 32;
            for (uint32_t f = 0; f < kt * 2; ++f) {
                noc_async_read_one_packet(base + f * 32, tile + f * rows * 32, 32);
            }
        }
        noc_async_read_barrier();
        cb_push_back(x, kt * groups);
        stamps.mark(3 + 5 * pass);
        cb_wait_front(y, cols * groups);
        stamps.mark(4 + 5 * pass);
        for (uint32_t u = 0; u < users; ++u) {
            const auto xy = get_arg_val<uint32_t>(7 + u);
            uint32_t tile = get_read_ptr(y) + (u / rows) * rows * 64 + (u % rows) * 32;
            uint64_t base =
                pass ? remote(xy, dst + slot * cols * 64) : remote(leader, dst + 2 * u * width + slot * cols * 64);
            for (uint32_t c = 0; c < cols; ++c) {
                if (!pass && (slot * cols + c) * 32 >= width) {
                    break;
                }
                for (uint32_t f = 0; f < 2; ++f) {
                    noc_async_write(tile + c * 64 * users + f * 32 * rows, base + c * 64 + f * 32, 32);
                }
            }
        }
        noc_async_write_barrier();
        cb_pop_front(y, cols * groups);
        stamps.mark(5 + 5 * pass);
#ifdef INDEXER
        if (!pass && slot >= 22) {
            noc_semaphore_inc(remote(get_arg_val<uint32_t>(6), get_semaphore(2)), 1);
        } else
#endif
        {
            noc_semaphore_inc(remote(leader, get_semaphore(pass ? 0 : 2)), 1);
        }
        noc_async_atomic_barrier();
    }
    stamps.write(TensorAccessorArgs<6>(), 64 + slot);
}
