// SPDX-License-Identifier: Apache-2.0
// Combine test reader (NCRISC): n_parts fp32 partial tiles (4 KB pages, DRAM rows), 3 remote chip partials, the norm
// weight tile g, and the reduce scaler (bf16 1.0 in the first row of each face).
#include <cstdint>
#include "api/dataflow/dataflow_api.h"

FORCE_INLINE uint32_t wall() { return *reinterpret_cast<volatile uint32_t*>(RISCV_DEBUG_REG_WALL_CLOCK_L); }

void kernel_main() {
    constexpr uint32_t cb_part = get_compile_time_arg_val(0);
    constexpr uint32_t cb_remote = get_compile_time_arg_val(1);
    constexpr uint32_t cb_g = get_compile_time_arg_val(2);
    constexpr uint32_t cb_scaler = get_compile_time_arg_val(3);
    constexpr uint32_t cb_ts = get_compile_time_arg_val(4);
    constexpr uint32_t n_parts = get_compile_time_arg_val(5);
    const uint32_t part_addr = get_arg_val<uint32_t>(0);
    const uint32_t remote_addr = get_arg_val<uint32_t>(1);
    const uint32_t g_addr = get_arg_val<uint32_t>(2);
    constexpr uint32_t T = 4096;

    cb_reserve_back(cb_scaler, 1);
    auto* sc = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_write_ptr(cb_scaler));
    for (uint32_t i = 0; i < 512; ++i) {
        sc[i] = 0;
    }
    for (uint32_t f = 0; f < 4; ++f) {
        for (uint32_t j = 0; j < 8; ++j) {
            sc[f * 128 + j] = 0x3F803F80u;
        }
    }
    cb_push_back(cb_scaler, 1);

    cb_reserve_back(cb_g, 1);
    noc_async_read(get_noc_addr_from_bank_id<true>(0, g_addr), get_write_ptr(cb_g), T);
    cb_reserve_back(cb_remote, 3);
    for (uint32_t i = 0; i < 3; ++i) {
        noc_async_read(get_noc_addr_from_bank_id<true>(i % 8, remote_addr + (i / 8) * T), get_write_ptr(cb_remote) + i * T, T);
    }
    cb_reserve_back(cb_part, n_parts);
    for (uint32_t i = 0; i < n_parts; ++i) {
        noc_async_read(get_noc_addr_from_bank_id<true>(i % 8, part_addr + (i / 8) * T), get_write_ptr(cb_part) + i * T, T);
    }
    noc_async_read_barrier();
    cb_push_back(cb_g, 1);
    cb_push_back(cb_remote, 3);
    reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_write_ptr(cb_ts))[0] = wall();
    cb_push_back(cb_part, n_parts);
}
