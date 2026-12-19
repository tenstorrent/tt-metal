// SPDX-License-Identifier: Apache-2.0
#include "api/dataflow/dataflow_api.h"

#include "../gdp/markers.hpp"

uint64_t remote(uint32_t xy, uint32_t addr) { return get_noc_addr(xy >> 16, xy & 65535, addr); }

#ifdef INDEXER
void begin_norm([[maybe_unused]] uint32_t which) {
#ifdef DSA_BATCH_NORM
    constexpr auto users = get_compile_time_arg_val(4);
    for (uint32_t u = 0; u < users; ++u) {
        noc_semaphore_inc(remote(get_arg_val<uint32_t>(7 + users + 24 + u), get_semaphore(15)), 1);
    }
#else
    noc_semaphore_inc(remote(get_arg_val<uint32_t>(5 + which), get_semaphore(2)), 1);
#endif
}
#endif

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
#if NEMO_BATCH_RETURN & 4
        // One return packet per row, even for paused users. The receivers
        // on slots 0..15 spread the four faces of each two-tile stripe
        // directly into the W2 collectors. All W1 consumers are finished
        // before any TP result and W2 uses a dedicated activation buffer.
        static_assert(users == 16 && dk == 32 && (rows == 8 || rows == 16));
        if (pass && slot < users) {
            cb_reserve_back(18, 1);
            noc_semaphore_wait(reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_semaphore(14)), 1);
            const auto row = get_write_ptr(18);
            const auto tile = get_write_ptr(2) + (slot / rows) * dk * rows * 64 + (slot % rows) * 32;
            for (uint32_t d = 0; d < users; ++d) {
                const auto stripe = (slot + d) % users;
                const auto xy = get_arg_val<uint32_t>(7 + users + stripe);
                noc_async_write_one_packet_set_state(remote(xy, tile), 32);
#pragma GCC unroll 4
                for (uint32_t f = 4 * stripe; f < 4 * stripe + 4; ++f) {
                    noc_async_write_one_packet_with_state(row + f * 32, tile + f * rows * 32);
                }
            }
            noc_async_write_barrier();
            // Only the source of the boundary's 16 notifications changes.
            noc_semaphore_inc(remote(leader, get_semaphore(4)), 2);
            noc_async_atomic_barrier();
        }
#endif
        noc_semaphore_wait(reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_semaphore(1)), pass + 1);
        stamps.mark(1 + 5 * pass);
#ifdef INDEXER
        if (!pass && !slot) {
            begin_norm(0);
            noc_async_atomic_barrier();
        }
        if (!pass && slot >= 16 && slot < 22) {
#ifdef DSA_BATCH_NORM
            constexpr uint32_t n = users;
#else
            constexpr uint32_t n = 1;
#endif
            noc_semaphore_wait(reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_semaphore(2)), n);
        }
#endif
        stamps.mark(2 + 5 * pass);
#ifdef DSA_GATHER
        // Raw x and normalized x have disjoint consumer groups. All workers
        // consume the down input. Only 16 readers touch the leader on down.
#ifdef NEMO_DSA_TALL
        // The normalized stripe is the largest single transfer. Its 16
        // tiles fit exactly in a single 16 KiB NoC burst.
        static_assert(users == 16 && rows == 16 && groups == 1 && up == 3 && dk == 32 && down == 4);
        static_assert(16 * rows * 64 == 16384);
#else
        static_assert(users <= 16 && dk == 32 && down == 4 && rows <= 8);
#endif
        constexpr uint32_t workers = 24, peers = 7 + users;
        const bool normalized = slot >= 16 && slot < 22;
        const uint32_t tiles = pass ? 2 : normalized ? 16 : 6;
        const uint32_t stripe = pass || !normalized ? slot : slot - 16;
        const uint32_t begin = stripe * tiles;
        if (begin < kt) {
#if NEMO_BATCH_RETURN & 4
            if (!pass)
#endif
            {
                for (uint32_t u = 0; u < users; ++u) {
                    const auto xy = get_arg_val<uint32_t>(7 + u);
                    const auto base = pass ? remote(leader, src + u * kt * 64) : remote(xy, src);
                    const auto tile = get_write_ptr(x) + (u / rows) * kt * rows * 64 + (u % rows) * 32;
#if NEMO_BATCH_RETURN & 8
                    noc_async_read_one_packet_set_state(base, 32);
#pragma GCC unroll 4
                    for (uint32_t f = 2 * begin; f < (begin + tiles) * 2; ++f) {
                        noc_async_read_one_packet_with_state(
                            (pass ? src + u * kt * 64 : src) + f * 32, tile + f * rows * 32);
                    }
#else
                    for (uint32_t f = 2 * begin; f < (begin + tiles) * 2; ++f) {
                        noc_async_read_one_packet(base + f * 32, tile + f * rows * 32, 32);
                    }
#endif
                }
                noc_async_read_barrier();
            }
            auto target = [=](uint32_t i) { return pass || (i >= 16 && i < 22) == normalized; };
            for (uint32_t g = 0; g < groups; ++g) {
                const auto p = get_write_ptr(x) + (g * kt + begin) * rows * 64;
                for (uint32_t d = 1; d < workers; ++d) {
                    const auto i = (slot + d) % workers;
                    if (target(i)) {
                        noc_async_write(p, remote(get_arg_val<uint32_t>(peers + i), p), tiles * rows * 64);
                    }
                }
            }
            noc_async_write_barrier();
            for (uint32_t i = 0; i < workers; ++i) {
                if (target(i)) {
                    noc_semaphore_inc(remote(get_arg_val<uint32_t>(peers + i), get_semaphore(0)), 1);
                }
            }
            noc_async_atomic_barrier();
        }
        // Sem 0 on a projection worker counts completed stripes cumulatively.
        auto done = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_semaphore(0));
        noc_semaphore_wait_min(done, (normalized ? 6 : 16) + 16 * pass);
#else
        for (uint32_t u = 0; u < users; ++u) {
            const auto xy = get_arg_val<uint32_t>(7 + u);
            uint64_t base = pass ? remote(leader, src + u * kt * 64) : remote(xy, src);
            uint32_t tile = get_write_ptr(x) + (u / rows) * kt * rows * 64 + (u % rows) * 32;
            for (uint32_t f = 0; f < kt * 2; ++f) {
                noc_async_read_one_packet(base + f * 32, tile + f * rows * 32, 32);
            }
        }
        noc_async_read_barrier();
#endif
        cb_push_back(x, kt * groups);
        stamps.mark(3 + 5 * pass);
        cb_wait_front(y, cols * groups);
        stamps.mark(4 + 5 * pass);
        for (uint32_t u = 0; u < users; ++u) {
            const auto xy = get_arg_val<uint32_t>(7 + u);
            uint32_t tile = get_read_ptr(y) + (u / rows) * rows * 64 + (u % rows) * 32;
            uint64_t base =
                pass ? remote(xy, dst + slot * cols * 64) : remote(leader, dst + 2 * u * width + slot * cols * 64);
#if NEMO_BATCH_RETURN & 8
            noc_async_write_one_packet_set_state(base, 32);
            const auto flat = dst + (pass ? 0 : 2 * u * width) + slot * cols * 64;
#endif
            for (uint32_t c = 0; c < cols; ++c) {
                if (!pass && (slot * cols + c) * 32 >= width) {
                    break;
                }
                for (uint32_t f = 0; f < 2; ++f) {
#if NEMO_BATCH_RETURN & 8
                    noc_async_write_one_packet_with_state(
                        tile + c * 64 * users + f * 32 * rows, flat + c * 64 + f * 32);
#else
                    noc_async_write(tile + c * 64 * users + f * 32 * rows, base + c * 64 + f * 32, 32);
#endif
                }
            }
        }
        noc_async_write_barrier();
        cb_pop_front(y, cols * groups);
        stamps.mark(5 + 5 * pass);
#ifdef INDEXER
        if (!pass && slot >= 22) {
            begin_norm(1);
        } else
#endif
        {
            noc_semaphore_inc(remote(leader, get_semaphore(pass ? 0 : 2)), 1);
        }
        noc_async_atomic_barrier();
    }
#ifdef NEMO_PROFILE
    stamps.write(TensorAccessorArgs<6>(), 64 + slot);
#endif
}
