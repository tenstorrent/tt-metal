// SPDX-License-Identifier: Apache-2.0
// Test reader (NCRISC): route record + latent x from DRAM, then the expert weight stream (expert_stage.hpp).
#include <cstdint>
#include "api/dataflow/dataflow_api.h"
#include "expert_stage.hpp"

void kernel_main() {
    constexpr uint32_t cb_x = get_compile_time_arg_val(0);
    constexpr uint32_t cb_w = get_compile_time_arg_val(1);
    constexpr uint32_t cb_route = get_compile_time_arg_val(2);
    constexpr uint32_t tile_bytes = get_compile_time_arg_val(3);
    constexpr uint32_t pkt_tiles = get_compile_time_arg_val(4);
    constexpr uint32_t cb_w_tiles = get_compile_time_arg_val(5);
    constexpr uint32_t ne = get_compile_time_arg_val(6);
    constexpr uint32_t U = get_compile_time_arg_val(7);
    constexpr uint32_t cb_ts = get_compile_time_arg_val(8);  // 64 B tick scratch shared with the writer
    const uint32_t bank_id = get_arg_val<uint32_t>(0);
    const uint32_t w_base = get_arg_val<uint32_t>(1);
    const uint32_t unit_offset = get_arg_val<uint32_t>(2);
    const uint32_t expert_stride = get_arg_val<uint32_t>(3);
    const uint32_t route_addr = get_arg_val<uint32_t>(4);
    const uint32_t x_addr = get_arg_val<uint32_t>(5);

    auto* ts = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_write_ptr(cb_ts));
    ts[0] = *reinterpret_cast<volatile uint32_t*>(RISCV_DEBUG_REG_WALL_CLOCK_L);
    cb_reserve_back(cb_route, 1);
    const uint32_t route_l1 = get_write_ptr(cb_route);
    noc_async_read(get_noc_addr_from_bank_id<true>(0, route_addr), route_l1, 128);
    cb_reserve_back(cb_x, nemo_moe::K_TILES);
    noc_async_read(get_noc_addr_from_bank_id<true>(0, x_addr), get_write_ptr(cb_x), nemo_moe::K_TILES * 64);
    noc_async_read_barrier();
    cb_push_back(cb_route, 1);
    cb_push_back(cb_x, nemo_moe::K_TILES);
    ts[1] = *reinterpret_cast<volatile uint32_t*>(RISCV_DEBUG_REG_WALL_CLOCK_L);

    nemo_moe::expert_reader<cb_w, tile_bytes, pkt_tiles, cb_w_tiles, U>(
        bank_id, w_base, unit_offset, expert_stride, reinterpret_cast<volatile tt_l1_ptr uint32_t*>(route_l1), ne);
    ts[2] = *reinterpret_cast<volatile uint32_t*>(RISCV_DEBUG_REG_WALL_CLOCK_L);
}
