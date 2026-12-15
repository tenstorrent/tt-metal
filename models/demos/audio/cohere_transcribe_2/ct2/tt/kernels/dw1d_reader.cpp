// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

// Custom Blackhole kernel: Zero-Tilize 6-cg Depthwise Conv1d (k=9, pad=4, C=768) + Bias + SiLU Reader
// Exact dynamic valid-only work partitioning across the 18 cores per cg using L_valid (<=1 unit imbalance,
// zero wasted reads/compute on masked tile-rows tr*32 >= L_valid[b]!).

#include <cstdint>
#include "api/dataflow/dataflow_api.h"

void kernel_main() {
    const uint32_t x_addr       = get_arg_val<uint32_t>(0);
    const uint32_t wb_addr      = get_arg_val<uint32_t>(1);
    const uint32_t L_addr       = get_arg_val<uint32_t>(2);
    const uint32_t cg           = get_arg_val<uint32_t>(3); // 0..5
    const uint32_t ci           = get_arg_val<uint32_t>(4); // 0..cores_per_cg-1
    const uint32_t cores_per_cg = get_arg_val<uint32_t>(5); // 18

    constexpr uint32_t Tp      = get_compile_time_arg_val(0); // 448
    constexpr uint32_t T_TILES = get_compile_time_arg_val(1); // 14
    constexpr uint32_t B_VAL   = get_compile_time_arg_val(2); // 10
    constexpr auto x_args  = TensorAccessorArgs<3>();
    constexpr auto wb_args = TensorAccessorArgs<x_args.next_compile_time_args_offset()>();
    constexpr auto L_args  = TensorAccessorArgs<wb_args.next_compile_time_args_offset()>();

    constexpr uint32_t cb_tap   = 0; // 8 tiles TILE bf16 (double-buffered 4-tile taps)
    constexpr uint32_t cb_w     = 1; // 36 tiles TILE bf16 (9 x 4), persistent
    constexpr uint32_t cb_b     = 2; // 4 tiles TILE bf16, persistent
    constexpr uint32_t cb_stage = 3; // 8 * 1280B strips + 512B zero + 2560B wb_rm
    constexpr uint32_t cb_L     = 4; // 128B L_valid -> shared with TRISC

    constexpr uint32_t STRIP_BYTES = 40 * 32; // 1280B per half-tile strip
    constexpr uint32_t TILE_BYTES  = 2048;

    const auto x_acc  = TensorAccessor(x_args, x_addr);
    const auto wb_acc = TensorAccessor(wb_args, wb_addr);
    const auto L_acc  = TensorAccessor(L_args, L_addr);

    const uint32_t c0 = cg * 4;

    uint32_t stage_l1 = get_write_ptr(cb_stage);
    uint32_t zero_l1  = stage_l1 + 8 * STRIP_BYTES;
    uint32_t wb_l1    = zero_l1 + 512;

    cb_reserve_back(cb_L, 1);
    uint32_t L_l1 = get_write_ptr(cb_L);

    // 1. Load compact 2,560B RM weights+bias (1 DRAM page!) + L_valid once
    noc_async_read_page(cg, wb_acc, wb_l1);
    noc_async_read_page(0, L_acc, L_l1);
    {
        uint32_t* z = reinterpret_cast<uint32_t*>(zero_l1);
        for (uint32_t i = 0; i < 128; ++i) z[i] = 0;
    }
    noc_async_read_barrier();
    invalidate_l1_cache();
    cb_push_back(cb_L, 1);

    // Scatter 2,560B RM weights (9 taps x 4 tiles) + bias (4 tiles) into row-0 of Face 0 & Face 1
    cb_reserve_back(cb_w, 36);
    {
        volatile tt_l1_ptr uint32_t* src = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(wb_l1);
        uint32_t w_base = get_write_ptr(cb_w);
        for (uint32_t t = 0; t < 9; ++t) {
            volatile tt_l1_ptr uint32_t* row_src = src + t * 64u;
            for (uint32_t k = 0; k < 4; ++k) {
                volatile tt_l1_ptr uint32_t* dst = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(w_base);
                uint32_t s = k * 16u;
                for (uint32_t i = 0; i < 8; ++i) {
                    dst[i]       = row_src[s + i];
                    dst[128 + i] = row_src[s + 8u + i];
                }
                w_base += TILE_BYTES;
            }
        }
    }
    cb_push_back(cb_w, 36);

    cb_reserve_back(cb_b, 4);
    {
        volatile tt_l1_ptr uint32_t* row_src = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(wb_l1) + 9u * 64u;
        uint32_t b_base = get_write_ptr(cb_b);
        for (uint32_t k = 0; k < 4; ++k) {
            volatile tt_l1_ptr uint32_t* dst = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(b_base);
            uint32_t s = k * 16u;
            for (uint32_t i = 0; i < 8; ++i) {
                dst[i]       = row_src[s + i];
                dst[128 + i] = row_src[s + 8u + i];
            }
            b_base += TILE_BYTES;
        }
    }
    cb_push_back(cb_b, 4);

    volatile tt_l1_ptr int32_t* L_ptr = reinterpret_cast<volatile tt_l1_ptr int32_t*>(L_l1);
    const uint64_t zero_noc = get_noc_addr(zero_l1);
    uint64_t strip_noc[8];
    for (uint32_t s = 0; s < 8; ++s) {
        strip_noc[s] = get_noc_addr(stage_l1 + s * STRIP_BYTES);
    }

    // Exact dynamic valid-only work partitioning across cores_per_cg
    uint32_t cum[17];
    cum[0] = 0;
    for (uint32_t b = 0; b < B_VAL; ++b) {
        int32_t tb = L_ptr[b];
        uint32_t u_tb = (tb > 0) ? static_cast<uint32_t>(tb) : 0u;
        if (u_tb > Tp) u_tb = Tp;
        cum[b + 1] = cum[b] + ((u_tb + 31u) >> 5);
    }
    const uint32_t total_v = cum[B_VAL];
    const uint32_t base_v  = total_v / cores_per_cg;
    const uint32_t rem_v   = total_v - base_v * cores_per_cg;
    const uint32_t v_start = ci * base_v + (ci < rem_v ? ci : rem_v);
    const uint32_t v_end   = v_start + base_v + (ci < rem_v ? 1u : 0u);

    uint32_t b = 0;
    for (uint32_t v = v_start; v < v_end; ++v) {
        while (v >= cum[b + 1]) ++b;
        uint32_t tr = v - cum[b];
        int32_t Tb  = L_ptr[b];
        int32_t t_base = static_cast<int32_t>(tr * 32u) - 4;
        uint32_t batch_tr_base = b * T_TILES;

        // Unified fast bulk-NOC path for BOTH interior and boundary units (<= 12 bank lookups, <= 32 bulk reads!)
        const uint32_t tr_t0 = tr * 32u;
        const uint32_t tid_cur = (batch_tr_base + tr) * 24u + c0;
        const uint32_t n_mid = (Tb > static_cast<int32_t>(tr_t0))
                                   ? ((static_cast<uint32_t>(Tb) - tr_t0 >= 32u) ? 32u : (static_cast<uint32_t>(Tb) - tr_t0))
                                   : 0u;
        const uint32_t n_top = (n_mid >= 16u) ? 16u : n_mid;
        const uint32_t n_bot = (n_mid > 16u) ? (n_mid - 16u) : 0u;
        const uint32_t n_nxt = (static_cast<int32_t>(tr_t0 + 32u) < Tb)
                                   ? ((static_cast<uint32_t>(Tb) - (tr_t0 + 32u) >= 4u) ? 4u : (static_cast<uint32_t>(Tb) - (tr_t0 + 32u)))
                                   : 0u;

        const uint32_t tid_prev = (tr > 0u) ? ((batch_tr_base + tr - 1u) * 24u + c0) : 0u;
        const uint32_t tid_next = (n_nxt > 0u) ? ((batch_tr_base + tr + 1u) * 24u + c0) : 0u;

        for (uint32_t k = 0; k < 4; ++k) {
            uint32_t s0 = stage_l1 + (2 * k)     * STRIP_BYTES;
            uint32_t s1 = stage_l1 + (2 * k + 1) * STRIP_BYTES;

            // 1. Top 4 halo rows (bytes 0..127)
            if (tr > 0u) {
                uint64_t a_prev = x_acc.get_noc_addr(tid_prev + k, 1408u);
                noc_async_read(a_prev,        s0, 128u);
                noc_async_read(a_prev + 512u, s1, 128u);
            } else {
                noc_async_read(zero_noc, s0, 128u);
                noc_async_read(zero_noc, s1, 128u);
            }

            // 2. Middle 32 rows (bytes 128..1151)
            uint64_t a_cur = x_acc.get_noc_addr(tid_cur + k, 0u);
            if (n_top == 16u) {
                noc_async_read(a_cur,        s0 + 128u, 512u);
                noc_async_read(a_cur + 512u, s1 + 128u, 512u);
            } else {
                uint32_t nb = n_top * 32u;
                uint32_t zb = 512u - nb;
                if (nb > 0u) {
                    noc_async_read(a_cur,        s0 + 128u, nb);
                    noc_async_read(a_cur + 512u, s1 + 128u, nb);
                }
                noc_async_read(zero_noc, s0 + 128u + nb, zb);
                noc_async_read(zero_noc, s1 + 128u + nb, zb);
            }
            if (n_bot == 16u) {
                noc_async_read(a_cur + 1024u, s0 + 640u, 512u);
                noc_async_read(a_cur + 1536u, s1 + 640u, 512u);
            } else if (n_bot == 0u) {
                noc_async_read(zero_noc, s0 + 640u, 512u);
                noc_async_read(zero_noc, s1 + 640u, 512u);
            } else {
                uint32_t nb = n_bot * 32u;
                uint32_t zb = 512u - nb;
                noc_async_read(a_cur + 1024u, s0 + 640u, nb);
                noc_async_read(a_cur + 1536u, s1 + 640u, nb);
                noc_async_read(zero_noc, s0 + 640u + nb, zb);
                noc_async_read(zero_noc, s1 + 640u + nb, zb);
            }

            // 3. Bottom 4 halo rows (bytes 1152..1279)
            if (n_nxt == 4u) {
                uint64_t a_next = x_acc.get_noc_addr(tid_next + k, 0u);
                noc_async_read(a_next,        s0 + 1152u, 128u);
                noc_async_read(a_next + 512u, s1 + 1152u, 128u);
            } else if (n_nxt == 0u) {
                noc_async_read(zero_noc, s0 + 1152u, 128u);
                noc_async_read(zero_noc, s1 + 1152u, 128u);
            } else {
                uint64_t a_next = x_acc.get_noc_addr(tid_next + k, 0u);
                uint32_t nb = n_nxt * 32u;
                uint32_t zb = 128u - nb;
                noc_async_read(a_next,        s0 + 1152u, nb);
                noc_async_read(a_next + 512u, s1 + 1152u, nb);
                noc_async_read(zero_noc, s0 + 1152u + nb, zb);
                noc_async_read(zero_noc, s1 + 1152u + nb, zb);
            }
        }
        noc_async_read_barrier();

        // Tap 0 (4 tiles -> wake TRISC early), then Taps 1..8 (32 tiles -> 1 single barrier!)
        // Use fast one-packet state for all 144 local 512B L1 copies (same local core & length!)
        noc_async_read_one_packet_set_state(strip_noc[0], 512u);
        {
            cb_reserve_back(cb_tap, 4);
            uint32_t tap_l1 = get_write_ptr(cb_tap);
            for (uint32_t k = 0; k < 4; ++k) {
                uint32_t s0 = stage_l1 + (2 * k) * STRIP_BYTES;
                uint32_t s1 = s0 + STRIP_BYTES;
                uint32_t dst = tap_l1 + k * TILE_BYTES;
                noc_async_read_one_packet_with_state(s0,        dst);
                noc_async_read_one_packet_with_state(s1,        dst + 512u);
                noc_async_read_one_packet_with_state(s0 + 512u, dst + 1024u);
                noc_async_read_one_packet_with_state(s1 + 512u, dst + 1536u);
            }
            noc_async_read_barrier();
            cb_push_back(cb_tap, 4);
        }
        {
            cb_reserve_back(cb_tap, 32);
            uint32_t tap_l1 = get_write_ptr(cb_tap);
            for (uint32_t tap = 1; tap < 9; ++tap) {
                uint32_t top_off = tap * 32u;
                uint32_t bot_off = (tap + 16u) * 32u;
                for (uint32_t k = 0; k < 4; ++k) {
                    uint32_t s0 = stage_l1 + (2 * k) * STRIP_BYTES;
                    uint32_t s1 = s0 + STRIP_BYTES;
                    uint32_t dst = tap_l1 + k * TILE_BYTES;
                    noc_async_read_one_packet_with_state(s0 + top_off, dst);
                    noc_async_read_one_packet_with_state(s1 + top_off, dst + 512u);
                    noc_async_read_one_packet_with_state(s0 + bot_off, dst + 1024u);
                    noc_async_read_one_packet_with_state(s1 + bot_off, dst + 1536u);
                }
                tap_l1 += 4u * TILE_BYTES;
            }
            noc_async_read_barrier();
            cb_push_back(cb_tap, 32);
        }
    }
}
