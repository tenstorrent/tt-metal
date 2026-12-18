// SPDX-License-Identifier: Apache-2.0
#pragma once
#include "api/dataflow/dataflow_api.h"
#include "common.hpp"

namespace pf {
// A full index tile stays in one physical page whenever its block
// is a multiple of 32. Four contiguous rows per bank on Blackhole.
constexpr bool PACKED_KEYS = NUM_DRAM_BANKS == 8 && get_compile_time_arg_val(5) % 32 == 0;

constexpr uint32_t POS_BYTES = get_compile_time_arg_val(3), TABLE_BYTES = get_compile_time_arg_val(4);
constexpr auto xa = TensorAccessorArgs<10>();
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
}  // namespace pf
