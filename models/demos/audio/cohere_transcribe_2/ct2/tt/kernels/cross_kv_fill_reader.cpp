// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

// Custom Blackhole kernel: 110-Core Batched Dual-NOC Fused Cross-KV Fill Reader (NCRISC)
// Streams ALL num_u (<= 11) K units in ONE pipelined NOC burst (1 barrier total!), then streams V
// in double-buffered 4-tile chunks while TRISC runs K RMSNorm Passes 1-4 in parallel!

#include <cstdint>
#include "api/dataflow/dataflow_api.h"

void kernel_main() {
    const uint32_t ckv_addr = get_arg_val<uint32_t>(0);
    const uint32_t ckn_addr = get_arg_val<uint32_t>(1);
    const uint32_t start_u  = get_arg_val<uint32_t>(2);
    const uint32_t num_u    = get_arg_val<uint32_t>(3);

    constexpr uint32_t scaler_pack = get_compile_time_arg_val(0); // packed 2x bf16(1/128)
    constexpr auto ckv_args = TensorAccessorArgs<1>();
    constexpr auto ckn_args = TensorAccessorArgs<ckv_args.next_compile_time_args_offset()>();

    if (num_u == 0) {
        return;
    }

    constexpr uint32_t cb_k_in   = 0; // 44 tiles BF16 (all num_u*4 K tiles!)
    constexpr uint32_t cb_v_in   = 1; // 16 tiles BF16 (pipelined 4-tile V chunks)
    constexpr uint32_t cb_w      = 2; // 4 tiles  BF16 (row-0 ckn)
    constexpr uint32_t cb_scaler = 3; // 1 tile   BF16 (1/128)
    constexpr uint32_t cb_w_rm   = 4; // 1 page   256B compact RM ckn
    constexpr uint32_t TILE_BYTES = 2048;

    const auto ckv_acc = TensorAccessor(ckv_args, ckv_addr);
    const auto ckn_acc = TensorAccessor(ckn_args, ckn_addr);

    // 1. Kick off 256B ckn_rm + ALL num_u*4 K tile reads in ONE giant pipelined NOC burst!
    cb_reserve_back(cb_w_rm, 1);
    uint32_t w_rm_l1 = get_write_ptr(cb_w_rm);
    noc_async_read_page(0, ckn_acc, w_rm_l1);

    const uint32_t k_total = num_u * 4u;
    cb_reserve_back(cb_k_in, k_total);
    uint32_t k_l1 = get_write_ptr(cb_k_in);
    const uint32_t end_u = start_u + num_u;
    for (uint32_t u = start_u; u < end_u; ++u) {
        uint32_t row = u >> 3;
        uint32_t h   = u & 7u;
        uint32_t k_base = row * 64u + h * 4u;
        for (uint32_t d = 0; d < 4; ++d) {
            noc_async_read_page(k_base + d, ckv_acc, k_l1);
            k_l1 += TILE_BYTES;
        }
    }

    // Fill cb_scaler in L1 while K tiles are arriving over NOC0!
    cb_reserve_back(cb_scaler, 1);
    {
        volatile tt_l1_ptr uint32_t* sp = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_write_ptr(cb_scaler));
        for (uint32_t i = 0; i < TILE_BYTES / 4; ++i) {
            sp[i] = scaler_pack;
        }
    }
    cb_push_back(cb_scaler, 1);

    // Wait ONCE for all K tiles + ckn_rm -> push cb_k_in immediately so TRISC starts Pass 1!
    noc_async_read_barrier();
    cb_push_back(cb_k_in, k_total);

    // Scatter 256B ckn into row-0 of Face 0 & Face 1 of cb_w[0..3] while TRISC runs Pass 1-3!
    invalidate_l1_cache();
    cb_reserve_back(cb_w, 4);
    {
        volatile tt_l1_ptr uint32_t* src = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(w_rm_l1);
        uint32_t w_base = get_write_ptr(cb_w);
        for (uint32_t c = 0; c < 4; ++c) {
            volatile tt_l1_ptr uint32_t* dst = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(w_base);
            uint32_t s = c * 16u;
            for (uint32_t i = 0; i < 8; ++i) {
                dst[i] = src[s + i];
                dst[128 + i] = src[s + 8 + i];
            }
            w_base += TILE_BYTES;
        }
    }
    cb_push_back(cb_w, 4);

    // 2. Stream ALL V tiles in ONE pipelined NOC burst (fully overlapped with TRISC Pass 1-4!)
    cb_reserve_back(cb_v_in, k_total);
    uint32_t v_l1 = get_write_ptr(cb_v_in);
    for (uint32_t u = start_u; u < end_u; ++u) {
        uint32_t row = u >> 3;
        uint32_t h   = u & 7u;
        uint32_t v_base = row * 64u + 32u + h * 4u;
        for (uint32_t d = 0; d < 4; ++d) {
            noc_async_read_page(v_base + d, ckv_acc, v_l1);
            v_l1 += TILE_BYTES;
        }
    }
    noc_async_read_barrier();
    cb_push_back(cb_v_in, k_total);
}
