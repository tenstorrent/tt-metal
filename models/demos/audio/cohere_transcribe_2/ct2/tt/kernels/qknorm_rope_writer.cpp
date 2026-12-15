// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

// Custom Blackhole kernel: Fused QKV Head Split + Q/K RMSNorm + Llama RoPE Writer
// Writes batched V & QR/KR chunks with overlapped double-buffering, then parallel-zeroes masked tiles!

#include <cstdint>
#include "api/dataflow/dataflow_api.h"

void kernel_main() {
    const uint32_t qr_addr = get_arg_val<uint32_t>(0);
    const uint32_t kr_addr = get_arg_val<uint32_t>(1);
    const uint32_t v_addr  = get_arg_val<uint32_t>(2);
    const uint32_t L_addr  = get_arg_val<uint32_t>(3);
    const uint32_t core_id = get_arg_val<uint32_t>(4);
    const uint32_t n_cores = get_arg_val<uint32_t>(5);

    constexpr uint32_t T_TILES    = get_compile_time_arg_val(0); // 14
    constexpr uint32_t B_VAL      = get_compile_time_arg_val(1); // 10
    constexpr uint32_t H_VAL      = get_compile_time_arg_val(2); // 8
    constexpr uint32_t D_TILES    = get_compile_time_arg_val(3); // 3
    constexpr uint32_t TILE_BYTES = get_compile_time_arg_val(4); // 1088 (bfp8) or 2048 (bf16)
    constexpr uint32_t QK_TILES   = 2 * D_TILES;                 // 6
    constexpr uint32_t MAX_BATCH  = 4u;
    constexpr uint32_t BATCH_QK   = MAX_BATCH * QK_TILES;        // 24
    constexpr uint32_t BATCH_V    = MAX_BATCH * D_TILES;         // 12

    constexpr auto qr_args = TensorAccessorArgs<5>();
    constexpr auto kr_args = TensorAccessorArgs<qr_args.next_compile_time_args_offset()>();
    constexpr auto v_args  = TensorAccessorArgs<kr_args.next_compile_time_args_offset()>();
    constexpr auto L_args  = TensorAccessorArgs<v_args.next_compile_time_args_offset()>();

    constexpr uint32_t cb_v    = 5;  // 2 * 12 tiles
    constexpr uint32_t cb_out  = 16; // 2 * 24 tiles
    constexpr uint32_t cb_wscr = 17; // 2048B zero tile + 128B L_valid

    const auto qr_acc = TensorAccessor(qr_args, qr_addr);
    const auto kr_acc = TensorAccessor(kr_args, kr_addr);
    const auto v_acc  = TensorAccessor(v_args, v_addr);
    const auto L_acc  = TensorAccessor(L_args, L_addr);

    uint32_t zero_l1 = get_write_ptr(cb_wscr);
    uint32_t L_l1    = zero_l1 + 2048u;
    noc_async_read_page(0, L_acc, L_l1);
    {
        uint32_t* z = reinterpret_cast<uint32_t*>(zero_l1);
        for (uint32_t i = 0; i < (TILE_BYTES + 3u) / 4u; ++i) z[i] = 0;
    }
    noc_async_read_barrier();
    invalidate_l1_cache();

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

    uint32_t tr = 0;
    uint32_t v = v_start;
    while (v < v_end) {
        while (v >= cum_tr[tr + 1]) ++tr;
        uint32_t tr_end = cum_tr[tr + 1];
        uint32_t blk_u = v_end - v;
        if (tr_end - v < blk_u) blk_u = tr_end - v;
        if (blk_u > MAX_BATCH) blk_u = MAX_BATCH;

        uint32_t out_bases[MAX_BATCH];
        for (uint32_t bu = 0; bu < blk_u; ++bu) {
            uint32_t local = (v + bu) - cum_tr[tr];
            uint32_t bi = local / H_VAL;
            uint32_t h  = local - bi * H_VAL;
            uint32_t b  = valid_b[tr][bi];
            out_bases[bu] = ((b * H_VAL + h) * T_TILES + tr) * D_TILES;
        }

        // Write V batch immediately (arrives before TRISC finishes Q/K!)
        cb_wait_front(cb_v, BATCH_V);
        uint32_t v_base_l1 = get_read_ptr(cb_v);
        for (uint32_t bu = 0; bu < blk_u; ++bu) {
            uint32_t ob = out_bases[bu];
            uint32_t vl = v_base_l1 + bu * D_TILES * TILE_BYTES;
            for (uint32_t c = 0; c < D_TILES; ++c) {
                noc_async_write_page(ob + c, v_acc, vl + c * TILE_BYTES);
            }
        }
        noc_async_writes_flushed();
        cb_pop_front(cb_v, BATCH_V);

        // Write QR and KR batch
        cb_wait_front(cb_out, BATCH_QK);
        uint32_t out_base_l1 = get_read_ptr(cb_out);
        for (uint32_t bu = 0; bu < blk_u; ++bu) {
            uint32_t ob = out_bases[bu];
            uint32_t ol = out_base_l1 + bu * QK_TILES * TILE_BYTES;
            for (uint32_t c = 0; c < D_TILES; ++c) {
                noc_async_write_page(ob + c, qr_acc, ol + c * TILE_BYTES);
                noc_async_write_page(ob + c, kr_acc, ol + (D_TILES + c) * TILE_BYTES);
            }
        }
        noc_async_writes_flushed();
        cb_pop_front(cb_out, BATCH_QK);

        v += blk_u;
    }

    // Parallel-zero masked (tr, b, h) tiles across all 110 cores (<= 3 units/core!)
    constexpr uint32_t BH_VAL  = B_VAL * H_VAL;
    constexpr uint32_t TOTAL_U = T_TILES * BH_VAL;
    for (uint32_t u = core_id; u < TOTAL_U; u += n_cores) {
        uint32_t mtr = u / BH_VAL;
        uint32_t bh  = u - mtr * BH_VAL;
        uint32_t mb  = bh / H_VAL;
        if (mtr >= v_tr[mb]) {
            uint32_t ob = (bh * T_TILES + mtr) * D_TILES;
            for (uint32_t c = 0; c < D_TILES; ++c) {
                noc_async_write_page(ob + c, qr_acc, zero_l1);
                noc_async_write_page(ob + c, kr_acc, zero_l1);
                noc_async_write_page(ob + c, v_acc,  zero_l1);
            }
        }
    }
    noc_async_write_barrier();
}
