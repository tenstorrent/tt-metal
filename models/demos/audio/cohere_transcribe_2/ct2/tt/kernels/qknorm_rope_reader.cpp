// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

// Custom Blackhole kernel: Fused QKV Head Split + Q/K RMSNorm + Llama RoPE Reader
// Optimizations:
//   1. Exact dynamic valid-only work partitioning across all 110 cores using L_valid (ordered by tr outer!).
//   2. Batches up to MAX_BATCH=4 units of the same tr into fixed-stride 24-tile CB slots (zero wrap, 4x fewer barriers!).

#include <cstdint>
#include "api/dataflow/dataflow_api.h"

void kernel_main() {
    const uint32_t qkv_addr = get_arg_val<uint32_t>(0);
    const uint32_t qkn_addr = get_arg_val<uint32_t>(1);
    const uint32_t cos_addr = get_arg_val<uint32_t>(2);
    const uint32_t sin_addr = get_arg_val<uint32_t>(3);
    const uint32_t tm_addr  = get_arg_val<uint32_t>(4);
    const uint32_t L_addr   = get_arg_val<uint32_t>(5);
    const uint32_t core_id  = get_arg_val<uint32_t>(6);
    const uint32_t n_cores  = get_arg_val<uint32_t>(7);

    constexpr uint32_t T_TILES      = get_compile_time_arg_val(0); // 14
    constexpr uint32_t B_VAL        = get_compile_time_arg_val(1); // 10
    constexpr uint32_t H_VAL        = get_compile_time_arg_val(2); // 8
    constexpr uint32_t D_TILES      = get_compile_time_arg_val(3); // 3
    constexpr uint32_t X_TILE_BYTES = get_compile_time_arg_val(4); // 1088 (bfp8) or 2048 (bf16)
    constexpr uint32_t scaler_pack  = get_compile_time_arg_val(5); // packed 2x bf16(1/hd)
    constexpr uint32_t HD_TILES     = H_VAL * D_TILES;             // 24
    constexpr uint32_t QKV_W_TILES  = 3 * HD_TILES;                // 72
    constexpr uint32_t QK_TILES     = 2 * D_TILES;                 // 6
    constexpr uint32_t MAX_BATCH    = 4u;
    constexpr uint32_t BATCH_QK     = MAX_BATCH * QK_TILES;        // 24
    constexpr uint32_t BATCH_V      = MAX_BATCH * D_TILES;         // 12

    constexpr auto qkv_args = TensorAccessorArgs<6>();
    constexpr auto qkn_args = TensorAccessorArgs<qkv_args.next_compile_time_args_offset()>();
    constexpr auto cos_args = TensorAccessorArgs<qkn_args.next_compile_time_args_offset()>();
    constexpr auto sin_args = TensorAccessorArgs<cos_args.next_compile_time_args_offset()>();
    constexpr auto tm_args  = TensorAccessorArgs<sin_args.next_compile_time_args_offset()>();
    constexpr auto L_args   = TensorAccessorArgs<tm_args.next_compile_time_args_offset()>();

    constexpr uint32_t cb_x      = 0;  // 2 * 24 tiles (fixed-stride 24)
    constexpr uint32_t cb_w      = 1;  // 6 tiles (qn[0..2], kn[3..5])
    constexpr uint32_t cb_cs     = 2;  // 2 * 6 tiles (cos[0..2], sin[3..5])
    constexpr uint32_t cb_tm     = 3;  // 1 tile
    constexpr uint32_t cb_scaler = 4;  // 1 tile
    constexpr uint32_t cb_v      = 5;  // 2 * 12 tiles (fixed-stride 12)
    constexpr uint32_t cb_qkn_rm = 11; // 512B scratch for 384B compact RM gamma
    constexpr uint32_t cb_L      = 12; // 128B L_valid -> shared with TRISC
    constexpr uint32_t TILE_BYTES = 2048;

    const auto qkv_acc = TensorAccessor(qkv_args, qkv_addr);
    const auto qkn_acc = TensorAccessor(qkn_args, qkn_addr);
    const auto cos_acc = TensorAccessor(cos_args, cos_addr);
    const auto sin_acc = TensorAccessor(sin_args, sin_addr);
    const auto tm_acc  = TensorAccessor(tm_args, tm_addr);
    const auto L_acc   = TensorAccessor(L_args, L_addr);

    // 1. Load compact 384B RM qkn + tm (1 tile) + L_valid (128B), fill cb_scaler while in flight
    uint32_t qkn_l1 = get_write_ptr(cb_qkn_rm);
    noc_async_read_page(0, qkn_acc, qkn_l1);
    cb_reserve_back(cb_tm, 1);
    noc_async_read_page(0, tm_acc, get_write_ptr(cb_tm));
    cb_reserve_back(cb_L, 1);
    uint32_t L_l1 = get_write_ptr(cb_L);
    noc_async_read_page(0, L_acc, L_l1);

    cb_reserve_back(cb_scaler, 1);
    {
        volatile tt_l1_ptr uint32_t* sp = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_write_ptr(cb_scaler));
        for (uint32_t i = 0; i < TILE_BYTES / 4; ++i) sp[i] = scaler_pack;
    }
    cb_push_back(cb_scaler, 1);

    noc_async_read_barrier();
    invalidate_l1_cache();
    cb_push_back(cb_tm, 1);
    cb_push_back(cb_L, 1);

    // Scatter 384B RM qn+kn into row-0 of Face 0 & Face 1 of cb_w
    cb_reserve_back(cb_w, QK_TILES);
    {
        volatile tt_l1_ptr uint32_t* src = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(qkn_l1);
        uint32_t w_base = get_write_ptr(cb_w);
        for (uint32_t c = 0; c < QK_TILES; ++c) {
            volatile tt_l1_ptr uint32_t* dst = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(w_base);
            uint32_t s = c * 16u;
            for (uint32_t i = 0; i < 8; ++i) {
                dst[i]       = src[s + i];
                dst[128 + i] = src[s + 8u + i];
            }
            w_base += TILE_BYTES;
        }
    }
    cb_push_back(cb_w, QK_TILES);

    // Build valid-only tr-ordered work schedule across all 110 cores
    volatile tt_l1_ptr int32_t* L_ptr = reinterpret_cast<volatile tt_l1_ptr int32_t*>(L_l1);
    uint32_t v_tr[16];
    for (uint32_t b = 0; b < B_VAL; ++b) {
        int32_t lb = L_ptr[b];
        uint32_t u_lb = (lb > 0) ? static_cast<uint32_t>(lb) : 0u;
        uint32_t vt = (u_lb + 31u) >> 5;
        if (vt > T_TILES) vt = T_TILES;
        v_tr[b] = vt;
    }
    uint32_t cum_tr[17];
    uint8_t valid_b[16][16];
    cum_tr[0] = 0;
    for (uint32_t tr = 0; tr < T_TILES; ++tr) {
        uint32_t nb = 0;
        for (uint32_t b = 0; b < B_VAL; ++b) {
            if (tr < v_tr[b]) {
                valid_b[tr][nb++] = static_cast<uint8_t>(b);
            }
        }
        cum_tr[tr + 1] = cum_tr[tr] + nb * H_VAL;
    }

    const uint32_t total_v = cum_tr[T_TILES];
    const uint32_t base_v  = total_v / n_cores;
    const uint32_t rem_v   = total_v - base_v * n_cores;
    const uint32_t v_start = core_id * base_v + (core_id < rem_v ? core_id : rem_v);
    const uint32_t v_end   = v_start + base_v + (core_id < rem_v ? 1u : 0u);

    uint32_t cur_tr = 0xFFFFFFFFu;
    uint32_t tr = 0;
    uint32_t v = v_start;
    while (v < v_end) {
        while (v >= cum_tr[tr + 1]) ++tr;
        uint32_t tr_end = cum_tr[tr + 1];
        uint32_t blk_u = v_end - v;
        if (tr_end - v < blk_u) blk_u = tr_end - v;
        if (blk_u > MAX_BATCH) blk_u = MAX_BATCH;

        if (tr != cur_tr) {
            cb_reserve_back(cb_cs, QK_TILES);
            uint32_t cs_l1 = get_write_ptr(cb_cs);
            uint32_t cs_base = tr * D_TILES;
            for (uint32_t c = 0; c < D_TILES; ++c) {
                noc_async_read_page(cs_base + c, cos_acc, cs_l1 + c * TILE_BYTES);
                noc_async_read_page(cs_base + c, sin_acc, cs_l1 + (D_TILES + c) * TILE_BYTES);
            }
            noc_async_read_barrier();
            cb_push_back(cb_cs, QK_TILES);
            cur_tr = tr;
        }

        cb_reserve_back(cb_x, BATCH_QK);
        cb_reserve_back(cb_v, BATCH_V);
        uint32_t x_base = get_write_ptr(cb_x);
        uint32_t v_base_l1 = get_write_ptr(cb_v);

        for (uint32_t bu = 0; bu < blk_u; ++bu) {
            uint32_t local = (v + bu) - cum_tr[tr];
            uint32_t bi = local / H_VAL;
            uint32_t h  = local - bi * H_VAL;
            uint32_t b  = valid_b[tr][bi];

            uint32_t row_base = (b * T_TILES + tr) * QKV_W_TILES + h * D_TILES;
            uint32_t q_base = row_base;
            uint32_t k_base = row_base + HD_TILES;
            uint32_t v_base = row_base + 2 * HD_TILES;

            uint32_t x_l1 = x_base + bu * QK_TILES * X_TILE_BYTES;
            uint32_t v_l1 = v_base_l1 + bu * D_TILES * X_TILE_BYTES;
            for (uint32_t c = 0; c < D_TILES; ++c) {
                noc_async_read_page(q_base + c, qkv_acc, x_l1 + c * X_TILE_BYTES);
                noc_async_read_page(k_base + c, qkv_acc, x_l1 + (D_TILES + c) * X_TILE_BYTES);
                noc_async_read_page(v_base + c, qkv_acc, v_l1 + c * X_TILE_BYTES);
            }
        }
        noc_async_read_barrier();
        cb_push_back(cb_x, BATCH_QK);
        cb_push_back(cb_v, BATCH_V);
        v += blk_u;
    }
}
