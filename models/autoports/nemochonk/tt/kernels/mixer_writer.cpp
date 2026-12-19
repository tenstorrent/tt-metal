// SPDX-License-Identifier: Apache-2.0
#include "api/dataflow/dataflow_api.h"
#include "../gdp/markers.hpp"

void kernel_main() {
    Markers stamps;
    stamps.mark(0);
    constexpr uint32_t up_cols = get_compile_time_arg_val(0);
    constexpr uint32_t down_cols = get_compile_time_arg_val(1);
    constexpr uint32_t down_k = get_compile_time_arg_val(2);
    const uint32_t bx = get_arg_val<uint32_t>(0);
    const uint32_t by = get_arg_val<uint32_t>(1);
#ifdef NEMO_DSA_LOCAL_W2
    // Each peer holds a contiguous fragment of the same physical
    // 416-tile stripe. The first may start 32 tiles before W2.
    constexpr uint32_t pages = NEMO_DSA_LOCAL_W2;
    constexpr uint32_t prefix = 128 - pages;
    static_assert((pages == 64 || pages == 80) && down_k == 32 && down_cols == 4 && up_cols == 3);
    const auto peer = [](uint32_t i) {
        const auto xy = get_arg_val<uint32_t>(10 + i);
        return get_noc_addr(xy >> 16, xy & 65535, get_arg_val<uint32_t>(9));
    };
    cb_reserve_back(19, 128);
    const auto weights = get_write_ptr(19);
    auto first = [&]() { noc_async_read(peer(0) + (pages - prefix) * 2048, weights, prefix * 2048); };
#ifndef NEMO_DSA_LATE_W2
    // The activation read barrier below also retires this prefix.
    first();
#endif
#endif
    for (uint32_t pass = 0; pass < 2; ++pass) {
        uint32_t cols = pass ? down_cols : up_cols;
        uint32_t k_tiles = pass ? down_k : 96;
        uint32_t input = pass ? 2 : 0;
        uint32_t output = pass ? 17 : 16;
        uint32_t src = get_arg_val<uint32_t>(2 + 2 * pass);
        uint32_t dst = get_arg_val<uint32_t>(3 + 2 * pass);
        cb_reserve_back(input, k_tiles);
        noc_semaphore_wait(reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_semaphore(1)), pass + 1);
        stamps.mark(1 + 5 * pass);
#ifdef INDEXER
        const uint32_t idx = get_arg_val<uint32_t>(6);
#ifdef NEMO_SHORT_INDEXER
        if (!pass) {
            cols = idx == 21 ? 1 : idx == 23 ? 2 : up_cols;
        }
#endif
        if (pass == 0 && idx == 0) {
            const uint32_t xy = get_arg_val<uint32_t>(7);
            noc_semaphore_inc(get_noc_addr(xy >> 16, xy & 65535, get_semaphore(2)), 1);
            noc_async_atomic_barrier();
        }
        if (pass == 0 && idx >= 16 && idx < 22) {
            noc_semaphore_wait(reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_semaphore(2)), 1);
        }
#endif
        stamps.mark(2 + 5 * pass);
#if defined(NEMO_GDP_INPUT) && defined(NEMO_GDP_WIDE_GATE)
        noc_async_read(get_noc_addr(bx, by, src), get_write_ptr(input), k_tiles * 128);
#elif defined(NEMO_GDP_INPUT)
        noc_async_read(get_noc_addr(bx, by, src), get_write_ptr(input), k_tiles * (pass ? 64 : 128));
#elif defined(NEMO_GDP_WIDE_GATE)
        noc_async_read(get_noc_addr(bx, by, src), get_write_ptr(input), (pass ? 128 : 64) * k_tiles);
#else
        noc_async_read(get_noc_addr(bx, by, src), get_write_ptr(input), 64 * k_tiles);
#endif
        noc_async_read_barrier();
        cb_push_back(input, k_tiles);
        stamps.mark(3 + 5 * pass);
#ifdef NEMO_DSA_LOCAL_W2
        if (!pass) {
#ifdef NEMO_DSA_LATE_W2
            first();
#endif
            noc_async_read(peer(1), weights + prefix * 2048, pages * 2048);
            noc_async_read_barrier();
            cb_push_back(19, 128);
            stamps.mark(11);
        }
#endif
        cb_wait_front(output, cols);
        stamps.mark(4 + 5 * pass);
        noc_async_write(get_read_ptr(output), get_noc_addr(bx, by, dst), 64 * cols);
        noc_async_write_barrier();
        cb_pop_front(output, cols);
        stamps.mark(5 + 5 * pass);
#if defined(NEMO_DSA_LOCAL_W2) && defined(NEMO_DSA_HANDOFF)
        if (!pass) {
            // W1 publication proves its final source tag retired. The
            // read barrier above also retired W2. Expert relays can
            // now overwrite either shared projection shard.
            const auto count = get_arg_val<uint32_t>(12);
            for (uint32_t i = 0; i < count; ++i) {
                const auto xy = get_arg_val<uint32_t>(13 + i);
                noc_semaphore_inc(get_noc_addr(xy >> 16, xy & 65535, get_semaphore(NEMO_DSA_HANDOFF)), 1);
            }
        }
#endif
#ifdef INDEXER
#ifdef NEMO_EARLY_INDEX
        if (!pass && idx >= 16 && idx < 22) {
            constexpr uint32_t leader = NEMO_EARLY_INDEX;
            noc_semaphore_inc(get_noc_addr(leader >> 16, leader & 65535, get_semaphore(3)), 2);
        }
#endif
        if (pass == 0 && idx >= 22) {
            const uint32_t xy = get_arg_val<uint32_t>(8);
            noc_semaphore_inc(get_noc_addr(xy >> 16, xy & 65535, get_semaphore(2)), 1);
        } else
#endif
        {
            noc_semaphore_inc(get_noc_addr(bx, by, get_semaphore(pass ? 0 : 2)), 1);
        }
        noc_async_atomic_barrier();
#ifdef NEMO_DSA_LOCAL_W2
        if (!pass) {
            stamps.mark(12);
        }
#endif
    }
#ifdef NEMO_PROFILE
    stamps.write(TensorAccessorArgs<3>(), 64 + get_arg_val<uint32_t>(6));
#endif
}
