// SPDX-License-Identifier: Apache-2.0
// TIMING ONLY: the DRAM access pattern decode would have with standard ttnn tensors W1 [E, 1024, 768] and
// W2 [E, 768, 1024] (bfp8 tiles, [N, K], DRAM interleaved): worker for hidden tile h reads W1 row h as 8 chunks of
// 3 tiles from the 8 banks, and W2 column h as 24 single tiles from bank h % 8 (stride 4 pages). Data are garbage.
#include <cstdint>
#include "api/dataflow/dataflow_api.h"
#include "expert_stage.hpp"

void kernel_main() {
    constexpr uint32_t cb_x = get_compile_time_arg_val(0);
    constexpr uint32_t cb_w = get_compile_time_arg_val(1);
    constexpr uint32_t cb_route = get_compile_time_arg_val(2);
    constexpr uint32_t tb = get_compile_time_arg_val(3);
    constexpr uint32_t cb_w_tiles = get_compile_time_arg_val(5);
    constexpr uint32_t ne = get_compile_time_arg_val(6);
    const uint32_t w_base = get_arg_val<uint32_t>(1);
    const uint32_t h = get_arg_val<uint32_t>(6);
    const uint32_t route_addr = get_arg_val<uint32_t>(4);
    const uint32_t x_addr = get_arg_val<uint32_t>(5);
    constexpr uint32_t UT = nemo_moe::UNIT_TILES;

    cb_reserve_back(cb_route, 1);
    const uint32_t route_l1 = get_write_ptr(cb_route);
    noc_async_read(get_noc_addr_from_bank_id<true>(0, route_addr), route_l1, 128);
    cb_reserve_back(cb_x, nemo_moe::K_TILES);
    noc_async_read(get_noc_addr_from_bank_id<true>(0, x_addr), get_write_ptr(cb_x), nemo_moe::K_TILES * 64);
    noc_async_read_barrier();
    cb_push_back(cb_route, 1);
    cb_push_back(cb_x, nemo_moe::K_TILES);
    auto* ids = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(route_l1);

    const uint32_t w2_base = w_base + 512 * 96 * tb;
    reset_noc_trid_barrier_counter(NOC_CLEAR_OUTSTANDING_REQ_MASK, noc_index);
    cb_reserve_back(cb_w, UT);
    const uint32_t cb_base = get_write_ptr(cb_w);
    const uint32_t cb_end = cb_base + cb_w_tiles * tb;
    uint32_t wr = cb_base;
    for (uint32_t i = 0; i < ne; ++i) {
        const uint32_t trid = (i & 1) + 1;
        if (i > 0) {
            cb_reserve_back(cb_w, 2 * UT);
        }
        const uint32_t e = ids[i];
        noc_async_read_set_trid(trid);
        uint32_t dst = wr;
        for (uint32_t bb = 0; bb < 8; ++bb) {
            noc_async_read(get_noc_addr_from_bank_id<true>(bb, w_base + (e * 96 + h * 3) * tb), dst, 3 * tb);
            dst += 3 * tb;
        }
        for (uint32_t n = 0; n < 24; ++n) {
            noc_async_read(get_noc_addr_from_bank_id<true>(h % 8, w2_base + (e * 96 + n * 4 + h / 8) * tb), dst, tb);
            dst += tb;
        }
        wr += UT * tb;
        if (wr >= cb_end) {
            wr = cb_base;
        }
        if (i > 0) {
            noc_async_read_barrier_with_trid(((i - 1) & 1) + 1);
            cb_push_back(cb_w, UT);
        }
    }
    noc_async_read_barrier_with_trid(((ne - 1) & 1) + 1);
    cb_push_back(cb_w, UT);
}
