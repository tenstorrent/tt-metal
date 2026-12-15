// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

// Custom Blackhole kernel: 110-Core Batched Cross-KV Paged Pool Writer (BRISC)
// Streams ALL num_u BFP8_B K units then ALL num_u BFP4_B V units directly to DRAM paged pools.

#include <cstdint>
#include "api/dataflow/dataflow_api.h"

void kernel_main() {
    const uint32_t k_pool_addr = get_arg_val<uint32_t>(0);
    const uint32_t v_pool_addr = get_arg_val<uint32_t>(1);
    const uint32_t pslots_addr = get_arg_val<uint32_t>(2);
    const uint32_t start_u     = get_arg_val<uint32_t>(3);
    const uint32_t num_u       = get_arg_val<uint32_t>(4);

    constexpr uint32_t K_TB    = get_compile_time_arg_val(0); // 1088 (BFP8_B) or 576 (BFP4_B)
    constexpr uint32_t T_TILES = get_compile_time_arg_val(1); // 14 (Tp=448) or 13 (Tp=416)
    constexpr auto k_args  = TensorAccessorArgs<2>();
    constexpr auto v_args  = TensorAccessorArgs<k_args.next_compile_time_args_offset()>();
    constexpr auto ps_args = TensorAccessorArgs<v_args.next_compile_time_args_offset()>();

    if (num_u == 0) {
        return;
    }

    constexpr uint32_t cb_k_out = 16; // 16 tiles BFP8_B (1088B) or BFP4_B (576B)
    constexpr uint32_t cb_v_out = 17; // 16 tiles BFP4_B (576B)
    constexpr uint32_t cb_ps    = 18; // 1 page pool_slots int32[B_enc]
    constexpr uint32_t V_TB     = 576;

    const auto k_acc  = TensorAccessor(k_args, k_pool_addr);
    const auto v_acc  = TensorAccessor(v_args, v_pool_addr);
    const auto ps_acc = TensorAccessor(ps_args, pslots_addr);

    cb_reserve_back(cb_ps, 1);
    uint32_t ps_l1 = get_write_ptr(cb_ps);
    noc_async_read_page(0, ps_acc, ps_l1);
    noc_async_read_barrier();
    invalidate_l1_cache();
    volatile tt_l1_ptr int32_t* ps_ptr = reinterpret_cast<volatile tt_l1_ptr int32_t*>(ps_l1);

    // Precompute dst_base for all num_u (<= 11) units in registers/stack while TRISC runs Pass 1-3!
    // Exact fast division for T_TILES=14 (4682>>16) or T_TILES=13 (5042>>16); always writes into 7-block pool slots!
    constexpr uint32_t T_RECIP = (T_TILES == 14u) ? 4682u : 5042u;
    uint32_t dst_bases[16];
    for (uint32_t i = 0; i < num_u; ++i) {
        uint32_t u   = start_u + i;
        uint32_t row = u >> 3;
        uint32_t h   = u & 7u;
        uint32_t b   = (T_TILES == 14u || T_TILES == 13u) ? ((row * T_RECIP) >> 16) : (row / T_TILES);
        uint32_t t   = row - b * T_TILES;
        uint32_t pslot = static_cast<uint32_t>(ps_ptr[b]);
        // CROSS_BLOCK=480 (15 tile-rows, 1 block/chunk): 60 tiles/head (60%8==4 balances 8 DRAM banks!)
        dst_bases[i] = (((pslot << 3) | h) * 15u + t) << 2;
    }

    // Stream all K (BFP8_B) units -> DRAM
    for (uint32_t i = 0; i < num_u; ++i) {
        uint32_t dst_base = dst_bases[i];
        cb_wait_front(cb_k_out, 4);
        uint32_t k_l1 = get_read_ptr(cb_k_out);
        for (uint32_t d = 0; d < 4; ++d) {
            noc_async_write_page(dst_base + d, k_acc, k_l1 + d * K_TB);
        }
        noc_async_writes_flushed();
        cb_pop_front(cb_k_out, 4);
    }

    // Stream all V (BFP4_B) units -> DRAM
    for (uint32_t i = 0; i < num_u; ++i) {
        uint32_t dst_base = dst_bases[i];
        cb_wait_front(cb_v_out, 4);
        uint32_t v_l1 = get_read_ptr(cb_v_out);
        for (uint32_t d = 0; d < 4; ++d) {
            noc_async_write_page(dst_base + d, v_acc, v_l1 + d * V_TB);
        }
        noc_async_writes_flushed();
        cb_pop_front(cb_v_out, 4);
    }
    noc_async_write_barrier();
}
