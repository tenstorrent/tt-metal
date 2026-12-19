// SPDX-License-Identifier: Apache-2.0
// One row per NCRISC. Only the leader communicates with projection and mixer peers.
#include "api/dataflow/dataflow_api.h"
#include "../kernels/substep.hpp"

namespace {
uint64_t remote(uint32_t xy, uint32_t addr) { return get_noc_addr(xy >> 16, xy & 65535, addr); }

void signal(uint32_t start, uint32_t count, uint32_t id) {
    for (uint32_t i = 0; i < count; ++i) {
        const auto xy = get_arg_val<uint32_t>(start + i);
        noc_semaphore_inc(remote(xy, get_semaphore(id)), 1);
    }
    noc_async_atomic_barrier();
}

void wait_and_clear(uint32_t id, uint32_t count) {
    auto s = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_semaphore(id));
    noc_semaphore_wait(s, count);
    noc_semaphore_set(s, 0);
}
}  // namespace

void kernel_main() {
    constexpr uint32_t batch = get_compile_time_arg_val(0);
    constexpr uint32_t peers = get_compile_time_arg_val(1);
    constexpr uint32_t mixer = get_compile_time_arg_val(2);
    constexpr uint32_t done = get_compile_time_arg_val(3);
    constexpr bool moe = get_compile_time_arg_val(4);
    constexpr bool incoming = get_compile_time_arg_val(5);
    constexpr bool outgoing = get_compile_time_arg_val(6);
    constexpr auto gamma_args = TensorAccessorArgs<7>();
    const auto gamma = TensorAccessor(gamma_args, get_arg_val<uint32_t>(0), 6144);
    auto ready = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_arg_val<uint32_t>(1));
    const auto row = get_arg_val<uint32_t>(5);
    constexpr uint32_t rows = 6, projections = rows + batch;
    const auto leader = get_arg_val<uint32_t>(rows);
#ifdef NEMO_SUBSTEP
    Substep clock(get_arg_val<uint32_t>(projections + peers + mixer));
#else
    Substep clock;
#endif
    clock.mark(0);
    cb_reserve_back(3, 9);
    if constexpr (incoming) {
        noc_async_read(remote(leader, get_arg_val<uint32_t>(2) + row * 18432), get_write_ptr(3), 18432);
    }
    cb_reserve_back(5, 3);
    noc_async_read(gamma.get_noc_addr(0), get_write_ptr(5), 6144);
    if constexpr (moe) {
        cb_reserve_back(16, 1);
        noc_async_read(remote(leader, get_arg_val<uint32_t>(4)), get_write_ptr(16), 2048);
    }
    cb_reserve_back(6, 1);
    auto s = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_write_ptr(6));
    for (uint32_t i = 0; i < 512; ++i) {
        s[i] = i % 128 < 8 ? 0x3f803f80 : 0;
    }
    cb_push_back(6, 1);
    noc_async_read_barrier();
    cb_push_back(3, 9);
    cb_push_back(5, 3);
    if constexpr (moe) {
        cb_push_back(16, 1);
    }

    cb_wait_front(10, 3);
    clock.mark(1);
    signal(rows, 1, 1);
    if (row == 0) {
        wait_and_clear(1, batch);
        signal(projections, peers, 1);
        if constexpr (mixer > 0) {
            wait_and_clear(2, peers);
            clock.mark(2);
            signal(projections + peers, mixer, 3);
            wait_and_clear(4, done);
            clock.mark(3);
            signal(projections, peers, 1);
        }
    }

    noc_semaphore_wait(ready, 4);
    clock.mark(4);
    noc_semaphore_set(ready, 0);
    constexpr uint32_t recv_pages = moe ? 16 : 12;
    cb_reserve_back(4, recv_pages);
    cb_push_back(4, recv_pages);
    if constexpr (moe) {
        cb_wait_front(15, 1);
        clock.mark(5);
#ifdef NEMO_SPLIT_EXPANSION
        // Row zero counts each half separately. Semaphores 3,5,6 on
        // this core belong to the fabric sender. Sem 2 is free on MoE.
        static_assert(moe && !mixer && batch == 16 && peers == 32);
        signal(rows, 1, row < 8 ? 2 : 1);
        if (row == 0) {
            wait_and_clear(2, 8);
            signal(projections, peers, 5);
            wait_and_clear(1, 8);
            signal(projections, peers, 6);
#else
        signal(rows, 1, 1);
        if (row == 0) {
            wait_and_clear(1, batch);
            signal(projections, peers, 6);
#endif
            wait_and_clear(7, peers);
            clock.mark(6);
            signal(rows + 1, batch - 1, 7);
        } else {
            wait_and_clear(7, 1);
        }
        cb_pop_front(15, 1);
        cb_reserve_back(14, 3);
        cb_push_back(14, 3);
    }
    cb_pop_front(10, 3);
    if constexpr (outgoing) {
        cb_wait_front(12, 9);
        noc_async_write(get_read_ptr(12), remote(leader, get_arg_val<uint32_t>(3) + row * 18432), 18432);
        noc_async_write_barrier();
        cb_pop_front(12, 9);
    }
    clock.mark(7);
}
