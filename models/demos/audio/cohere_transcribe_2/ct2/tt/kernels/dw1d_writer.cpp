// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

// Custom Blackhole kernel: Fast 6-cg partitioned Depthwise Conv1d Writer
// Writes assigned valid tile-rows with overlapped double-buffered cb_out, then zeroes masked tile-rows!

#include <cstdint>
#include "api/dataflow/dataflow_api.h"

void kernel_main() {
    const uint32_t out_addr     = get_arg_val<uint32_t>(0);
    const uint32_t L_addr       = get_arg_val<uint32_t>(1);
    const uint32_t cg           = get_arg_val<uint32_t>(2); // 0..5
    const uint32_t ci           = get_arg_val<uint32_t>(3); // 0..cores_per_cg-1
    const uint32_t cores_per_cg = get_arg_val<uint32_t>(4); // 18

    constexpr uint32_t Tp             = get_compile_time_arg_val(0); // 448
    constexpr uint32_t T_TILES        = get_compile_time_arg_val(1); // 14
    constexpr uint32_t B_VAL          = get_compile_time_arg_val(2); // 10
    constexpr uint32_t OUT_TILE_BYTES = get_compile_time_arg_val(3); // 2048 (BF16) or 1088 (BFP8_B)
    constexpr auto out_args = TensorAccessorArgs<4>();
    constexpr auto L_args   = TensorAccessorArgs<out_args.next_compile_time_args_offset()>();

    constexpr uint32_t cb_out  = 16; // 8 tiles double-buffered
    constexpr uint32_t cb_wscr = 17; // 2048B zero tile + 128B L_valid
    constexpr uint32_t TILE_BYTES = 2048;

    const auto out_acc = TensorAccessor(out_args, out_addr);
    const auto L_acc   = TensorAccessor(L_args, L_addr);
    const uint32_t c0  = cg * 4;

    uint32_t zero_l1 = get_write_ptr(cb_wscr);
    uint32_t L_l1    = zero_l1 + TILE_BYTES;
    noc_async_read_page(0, L_acc, L_l1);
    {
        uint32_t* z = reinterpret_cast<uint32_t*>(zero_l1);
        for (uint32_t i = 0; i < TILE_BYTES / 4; ++i) z[i] = 0;
    }
    noc_async_read_barrier();
    invalidate_l1_cache();

    volatile tt_l1_ptr int32_t* L_ptr = reinterpret_cast<volatile tt_l1_ptr int32_t*>(L_l1);
    uint32_t cum[17];
    uint32_t v_tr[16];
    cum[0] = 0;
    for (uint32_t b = 0; b < B_VAL; ++b) {
        int32_t tb = L_ptr[b];
        uint32_t u_tb = (tb > 0) ? static_cast<uint32_t>(tb) : 0u;
        if (u_tb > Tp) u_tb = Tp;
        uint32_t vt = (u_tb + 31u) >> 5;
        v_tr[b] = vt;
        cum[b + 1] = cum[b] + vt;
    }
    const uint32_t total_v = cum[B_VAL];
    const uint32_t base_v  = total_v / cores_per_cg;
    const uint32_t rem_v   = total_v - base_v * cores_per_cg;
    const uint32_t v_start = ci * base_v + (ci < rem_v ? ci : rem_v);
    const uint32_t v_end   = v_start + base_v + (ci < rem_v ? 1u : 0u);

    // 1. Write all valid units with overlapped double-buffered cb_out
    bool prev_pending = false;
    uint32_t b = 0;
    for (uint32_t v = v_start; v < v_end; ++v) {
        while (v >= cum[b + 1]) ++b;
        uint32_t tr = v - cum[b];
        uint32_t u  = b * T_TILES + tr;
        if (prev_pending) {
            noc_async_writes_flushed();
            cb_pop_front(cb_out, 4);
            prev_pending = false;
        }
        cb_wait_front(cb_out, 4);
        uint32_t l1_addr = get_read_ptr(cb_out);
        uint32_t tile0 = u * 24u + c0;
        for (uint32_t k = 0; k < 4; ++k) {
            noc_async_write_page(tile0 + k, out_acc, l1_addr + k * OUT_TILE_BYTES);
        }
        prev_pending = true;
    }
    if (prev_pending) {
        noc_async_writes_flushed();
        cb_pop_front(cb_out, 4);
    }

    // 2. Zero masked tile-rows tr >= v_tr[b] in parallel across cores_per_cg (<= 2 rows/core!)
    constexpr uint32_t TOTAL_U = B_VAL * T_TILES;
    for (uint32_t u = ci; u < TOTAL_U; u += cores_per_cg) {
        uint32_t mb = u / T_TILES;
        uint32_t tr = u - mb * T_TILES;
        if (tr >= v_tr[mb]) {
            uint32_t tile0 = u * 24u + c0;
            for (uint32_t k = 0; k < 4; ++k) {
                noc_async_write_page(tile0 + k, out_acc, zero_l1);
            }
        }
    }
    noc_async_write_barrier();
}
