// SPDX-License-Identifier: Apache-2.0
#pragma once
#include "api/dataflow/dataflow_api.h"

namespace packed_kv {
#ifdef BFP8_CACHE
constexpr uint32_t bytes = 1088;

// Write only the row's own half. An adjacent token can be in a different
// prefill chunk or assigned to another core.
template <typename Cache>
inline void store(const Cache& cache, uint32_t slot, uint32_t input, bool active = true) {
    cb_reserve_back(45, 1);
    auto src = get_write_ptr(45);
    for (uint32_t half = 0; half < 2; ++half) {
        const auto p = active ? get_noc_addr(input) : get_noc_addr(MEM_ZEROS_BASE);
        if (active) {
            noc_async_read(p, src + half * 1024, 1024);
        } else {
            for (uint32_t j = 0; j < 1024; j += MEM_ZEROS_SIZE) {
                const auto n = 1024 - j;
                noc_async_read(p, src + half * 1024 + j, n < MEM_ZEROS_SIZE ? n : MEM_ZEROS_SIZE);
            }
        }
    }
    noc_async_read_barrier();
    cb_push_back(45, 1);
    cb_wait_front(46, 1);
    if (active) {
        const auto dst = cache.get_noc_addr(slot / 2);
        const auto packed = get_read_ptr(46);
        const auto exp = (slot % 2) * 32;
        const auto data = 64 + (slot % 2) * 512;
        noc_async_write(packed + exp, dst + exp, 32);
        noc_async_write(packed + data, dst + data, 512);
        noc_async_write_barrier();
    }
    cb_pop_front(46, 1);
}

// Select both K and V on decode or a single half-vector on prefill.
// Stage all exponents in aligned 64-byte reads then discard the unused ones.
template <uint32_t Width, typename Cache, typename Index>
inline void gather(const Cache& cache, Index physical, uint32_t count, uint32_t pass = 0) {
    constexpr uint32_t tiles = Width / 32;
    constexpr uint32_t per_tile = 1024 / Width;
    constexpr uint32_t words = Width / 64;
    static_assert(Width == 512 || Width == 256);
    cb_reserve_back(47, tiles);
    const auto exps = get_write_ptr(48);
    const auto dst = get_write_ptr(47);
    if (count < 32) {
        for (uint32_t z = 0; z < tiles * 1088; z += MEM_ZEROS_SIZE) {
            const auto left = tiles * 1088 - z;
            noc_async_read(get_noc_addr(MEM_ZEROS_BASE), dst + z, left < MEM_ZEROS_SIZE ? left : MEM_ZEROS_SIZE);
        }
        noc_async_read_barrier();
    }
    for (uint32_t i = 0; i < count; ++i) {
        const auto slot = physical(i);
        const auto src = cache.get_noc_addr(slot / 2);
        const auto offset = 64 + 512 * (slot % 2) + pass * Width;
        const auto to = dst + (i / per_tile) * 1088 + 64 + (i % per_tile) * Width;
        noc_async_read(src, exps + i * 64, 64);
        noc_async_read(src + offset, to, Width);
    }
    noc_async_read_barrier();
    invalidate_l1_cache();
    for (uint32_t i = 0; i < count; ++i) {
        const auto offset = 32 * (physical(i) % 2) + pass * Width / 16;
        auto input = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(exps + i * 64 + offset);
        auto output =
            reinterpret_cast<volatile tt_l1_ptr uint32_t*>(dst + (i / per_tile) * 1088) + (i % per_tile) * words;
        for (uint32_t d = 0; d < words; ++d) {
            output[d] = input[d];
        }
    }
    cb_push_back(47, tiles);
}
#else
constexpr uint32_t bytes = 1024;
#endif
}  // namespace packed_kv
