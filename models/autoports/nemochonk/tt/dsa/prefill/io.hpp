// SPDX-License-Identifier: Apache-2.0
#pragma once
#include "api/dataflow/dataflow_api.h"
#include "common.hpp"
#ifdef SPLIT_KV
#include "../cache_io.hpp"
#endif

namespace pf {
// A full index tile stays in one physical page whenever its block
// is a multiple of 32. Four contiguous rows per bank on Blackhole.
constexpr bool PACKED_KEYS = NUM_DRAM_BANKS == 8 && get_compile_time_arg_val(5) % 32 == 0;

constexpr uint32_t POS_BYTES = get_compile_time_arg_val(3), TABLE_BYTES = get_compile_time_arg_val(4);
constexpr auto xa = TensorAccessorArgs<11>();
constexpr auto pa = TensorAccessorArgs<xa.next_compile_time_args_offset()>();
constexpr auto ta = TensorAccessorArgs<pa.next_compile_time_args_offset()>();
constexpr auto ka = TensorAccessorArgs<ta.next_compile_time_args_offset()>();
constexpr auto ia = TensorAccessorArgs<ka.next_compile_time_args_offset()>();
constexpr auto ya = TensorAccessorArgs<ia.next_compile_time_args_offset()>();

inline auto words(uint32_t addr) { return reinterpret_cast<volatile tt_l1_ptr uint32_t*>(addr); }
inline uint32_t valid_rows(uint32_t info) {
#ifdef DYNAMIC_ROWS
    const uint32_t count = words(info)[2];
    return count < TOKENS ? count : TOKENS;
#else
    return TOKENS;
#endif
}

inline void zero(uint32_t p, uint32_t bytes) {
    for (uint32_t z = 0; z < bytes; z += MEM_ZEROS_SIZE) {
        noc_async_read(get_noc_addr(MEM_ZEROS_BASE), p + z, bytes - z < MEM_ZEROS_SIZE ? bytes - z : MEM_ZEROS_SIZE);
    }
}
#ifdef SPLIT_KV
template <uint32_t Half>
inline void gather_half(uint32_t count, uint32_t ids, uint32_t tmp) {
    static_assert(ALL_HEADS && EPOCH == TOKENS && Half < 2);
#ifdef BFP8_CACHE
    constexpr auto input = Half ? SECOND_DATA : 47;
#else
    constexpr auto input = Half ? SECOND_DATA : DATA;
#endif
    constexpr auto block = get_compile_time_arg_val(5);
    const auto table = words(tmp + 8192);
    auto physical = words(tmp + Half * 4096);
    const auto kv = TensorAccessor(ka, get_arg_val<uint32_t>(4), packed_kv::bytes);
    const auto valid = length(count);
    for (uint32_t k = 0; k < valid; k += 32) {
        const auto first = k + Half * 16;
        const auto n = rows(first, 16, valid);
        for (uint32_t j = 0; j < n; ++j) {
            const auto row = count > TOP ? words(ids)[first + j] : first + j;
            physical[k / 2 + j] = table[row / block] * block + row % block;
        }
    }
    for (uint32_t pass = 0; pass < 2; ++pass) {
        const auto bound = pass ? groups(count) * 256 : index_tiles(valid) * 32;
        for (uint32_t k = 0; k < bound; k += 32) {
            const auto n = rows(k + Half * 16, 16, valid);
            // Two independent credit queues address the same pair of
            // tilesets. Each producer writes only half of every set.
#ifdef BFP8_CACHE
            packed_kv::gather<256, 16, input>(kv, [&](uint32_t j) { return physical[k / 2 + j]; }, n, pass);
#else
            cb_reserve_back(input, 8);
            const auto dst = get_write_ptr(input) + Half * 8192;
            for (uint32_t j = 0; j < n; ++j) {
                noc_async_read(kv.get_noc_addr(physical[k / 2 + j]) + pass * 512, dst + j * 512, 512);
            }
            zero(dst + n * 512, (16 - n) * 512);
            noc_async_read_barrier();
            cb_push_back(input, 8);
#endif
        }
    }
}
#endif
}  // namespace pf
