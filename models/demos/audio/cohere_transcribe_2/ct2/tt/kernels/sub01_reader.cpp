// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

// Custom Blackhole kernel: Fused Subsampler Stage 0 + Stage 1 (Conv2d 1->256 s=2 + DW 3x3 s=2 + PW 1x1 + SiLU)
// Reader (NCRISC): Loads persistent weights once, then streams mel patches for Stage 0 rows into cb_patch.
// Zero intermediate DRAM traffic for Stage 0's 587 MB output!

#include <cstdint>
#include "api/dataflow/dataflow_api.h"

template <typename Acc>
FORCE_INLINE void build_sub0_patch(
    const uint32_t b,
    const int32_t ho0,
    const int32_t L0_b,
    const uint32_t Hin,
    const uint32_t Wi0,
    const uint32_t Wo0,
    const uint32_t scr_l1,
    uint16_t* row0,
    uint16_t* row1,
    uint16_t* row2,
    const Acc& mel_acc,
    const uint32_t cb_patch
) {
    constexpr uint16_t BF16_ONE = 0x3F80;
    cb_reserve_back(cb_patch, 2);
    uint32_t patch_l1 = get_write_ptr(cb_patch);

    if (ho0 >= 0 && ho0 < L0_b) {
        int32_t h_center = 2 * ho0;
        int32_t base_row = (int32_t)(b * Hin);
        bool has0 = (h_center - 1 >= 0);
        bool has2 = (h_center + 1 < (int32_t)Hin);

        if (has0) {
            noc_async_read_page(base_row + h_center - 1, mel_acc, scr_l1);
        }
        noc_async_read_page(base_row + h_center, mel_acc, scr_l1 + 256);
        if (has2) {
            noc_async_read_page(base_row + h_center + 1, mel_acc, scr_l1 + 512);
        }
        if (!has0) {
            uint32_t* z = reinterpret_cast<uint32_t*>(row0);
            for (uint32_t i = 0; i < 64; ++i) z[i] = 0;
        }
        if (!has2) {
            uint32_t* z = reinterpret_cast<uint32_t*>(row2);
            for (uint32_t i = 0; i < 64; ++i) z[i] = 0;
        }
        noc_async_read_barrier();

        uint16_t* dst = reinterpret_cast<uint16_t*>(patch_l1);
        // wo = 0
        {
            dst[0] = 0;       dst[1] = row0[0]; dst[2] = row0[1];
            dst[3] = 0;       dst[4] = row1[0]; dst[5] = row1[1];
            dst[6] = 0;       dst[7] = row2[0]; dst[8] = row2[1];
            dst[9] = BF16_ONE;
        }
        // wo = 1..62
        for (uint32_t wo = 1; wo < Wo0 - 1; ++wo) {
            uint16_t* d = dst + wo * 32;
            uint32_t c0 = 2 * wo - 1;
            d[0] = row0[c0]; d[1] = row0[c0 + 1]; d[2] = row0[c0 + 2];
            d[3] = row1[c0]; d[4] = row1[c0 + 1]; d[5] = row1[c0 + 2];
            d[6] = row2[c0]; d[7] = row2[c0 + 1]; d[8] = row2[c0 + 2];
            d[9] = BF16_ONE;
        }
        // wo = 63
        {
            uint16_t* d = dst + (Wo0 - 1) * 32;
            uint32_t c0 = 2 * (Wo0 - 1) - 1;
            d[0] = row0[c0]; d[1] = row0[c0 + 1]; d[2] = (c0 + 2 < Wi0) ? row0[c0 + 2] : 0;
            d[3] = row1[c0]; d[4] = row1[c0 + 1]; d[5] = (c0 + 2 < Wi0) ? row1[c0 + 2] : 0;
            d[6] = row2[c0]; d[7] = row2[c0 + 1]; d[8] = (c0 + 2 < Wi0) ? row2[c0 + 2] : 0;
            d[9] = BF16_ONE;
        }
    } else {
        uint32_t* p32 = reinterpret_cast<uint32_t*>(patch_l1);
        for (uint32_t wo = 0; wo < Wo0; ++wo) {
            uint32_t* d32 = p32 + wo * 16;
            d32[0] = 0; d32[1] = 0; d32[2] = 0; d32[3] = 0; d32[4] = 0;
        }
    }
    cb_push_back(cb_patch, 2);
}

void kernel_main() {
    const uint32_t mel_addr  = get_arg_val<uint32_t>(0);
    const uint32_t w0_addr   = get_arg_val<uint32_t>(1);
    const uint32_t wbp1_addr = get_arg_val<uint32_t>(2);
    const uint32_t wp1_addr  = get_arg_val<uint32_t>(3);
    const uint32_t L1_addr   = get_arg_val<uint32_t>(4); // [0..15]=L1_out, [16..31]=L0_out
    const uint32_t core_id   = get_arg_val<uint32_t>(5);
    const uint32_t n_cores   = get_arg_val<uint32_t>(6);

    constexpr uint32_t Hin   = get_compile_time_arg_val(0); // 3584
    constexpr uint32_t Wi0   = get_compile_time_arg_val(1); // 128
    constexpr uint32_t Wo0   = get_compile_time_arg_val(2); // 64
    constexpr uint32_t Ho1   = get_compile_time_arg_val(3); // 896
    constexpr uint32_t B_VAL = get_compile_time_arg_val(4); // 10
    constexpr auto mel_args  = TensorAccessorArgs<5>();
    constexpr auto w0_args   = TensorAccessorArgs<mel_args.next_compile_time_args_offset()>();
    constexpr auto wbp1_args = TensorAccessorArgs<w0_args.next_compile_time_args_offset()>();
    constexpr auto wp1_args  = TensorAccessorArgs<wbp1_args.next_compile_time_args_offset()>();
    constexpr auto L1_args   = TensorAccessorArgs<wp1_args.next_compile_time_args_offset()>();

    constexpr uint32_t cb_patch = 0;
    constexpr uint32_t cb_w0    = 1;
    constexpr uint32_t cb_mscr  = 2;
    constexpr uint32_t cb_wd1   = 6;
    constexpr uint32_t cb_bd1   = 7;
    constexpr uint32_t cb_wp1   = 8;
    constexpr uint32_t cb_bp1   = 9;
    constexpr uint32_t cb_L     = 15;
    constexpr uint32_t TILE_BYTES = 2048;

    const auto mel_acc  = TensorAccessor(mel_args, mel_addr);
    const auto w0_acc   = TensorAccessor(w0_args, w0_addr);
    const auto wbp1_acc = TensorAccessor(wbp1_args, wbp1_addr);
    const auto wp1_acc  = TensorAccessor(wp1_args, wp1_addr);
    const auto L1_acc   = TensorAccessor(L1_args, L1_addr);

    // 1. Load persistent weights (compact 5,632B RM wbp1 replaces 88 padded tiles!) + L1_pair once
    cb_reserve_back(cb_w0, 8);
    uint32_t w0_l1 = get_write_ptr(cb_w0);
    for (uint32_t i = 0; i < 8; ++i) noc_async_read_page(i, w0_acc, w0_l1 + i * TILE_BYTES);

    cb_reserve_back(cb_wp1, 64);
    uint32_t wp1_l1 = get_write_ptr(cb_wp1);
    for (uint32_t i = 0; i < 64; ++i) noc_async_read_page(i, wp1_acc, wp1_l1 + i * TILE_BYTES);

    uint32_t scr_l1 = get_write_ptr(cb_mscr);
    uint32_t wbp_l1 = scr_l1 + 1024;
    cb_reserve_back(cb_L, 1);
    uint32_t L_l1 = get_write_ptr(cb_L);
    noc_async_read_page(0, L1_acc, L_l1);
    noc_async_read_page(0, wbp1_acc, wbp_l1);

    // Zero cb_patch (4 pages = 8192B) once so cols 10..31 stay 0 forever
    {
        uint32_t* z = reinterpret_cast<uint32_t*>(get_write_ptr(cb_patch));
        for (uint32_t i = 0; i < 2048; ++i) z[i] = 0;
    }

    noc_async_read_barrier();
    invalidate_l1_cache();
    cb_push_back(cb_L, 1);

    // Scatter 5,632B RM wbp1 (9 DW taps + DW bias + PW bias) into row-0 of Face 0 & Face 1
    volatile tt_l1_ptr uint32_t* wbp_src = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(wbp_l1);
    cb_reserve_back(cb_wd1, 72);
    {
        uint32_t base = get_write_ptr(cb_wd1);
        for (uint32_t t = 0; t < 9; ++t) {
            volatile tt_l1_ptr uint32_t* rsrc = wbp_src + t * 128u;
            for (uint32_t k = 0; k < 8; ++k) {
                volatile tt_l1_ptr uint32_t* dst = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(base);
                uint32_t s = k * 16u;
                for (uint32_t i = 0; i < 8; ++i) { dst[i] = rsrc[s + i]; dst[128 + i] = rsrc[s + 8u + i]; }
                base += TILE_BYTES;
            }
        }
    }
    cb_reserve_back(cb_bd1, 8);
    {
        volatile tt_l1_ptr uint32_t* rsrc = wbp_src + 9u * 128u;
        uint32_t base = get_write_ptr(cb_bd1);
        for (uint32_t k = 0; k < 8; ++k) {
            volatile tt_l1_ptr uint32_t* dst = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(base);
            uint32_t s = k * 16u;
            for (uint32_t i = 0; i < 8; ++i) { dst[i] = rsrc[s + i]; dst[128 + i] = rsrc[s + 8u + i]; }
            base += TILE_BYTES;
        }
    }
    cb_reserve_back(cb_bp1, 8);
    {
        volatile tt_l1_ptr uint32_t* rsrc = wbp_src + 10u * 128u;
        uint32_t base = get_write_ptr(cb_bp1);
        for (uint32_t k = 0; k < 8; ++k) {
            volatile tt_l1_ptr uint32_t* dst = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(base);
            uint32_t s = k * 16u;
            for (uint32_t i = 0; i < 8; ++i) { dst[i] = rsrc[s + i]; dst[128 + i] = rsrc[s + 8u + i]; }
            base += TILE_BYTES;
        }
    }
    cb_push_back(cb_w0, 8);
    cb_push_back(cb_wd1, 72);
    cb_push_back(cb_bd1, 8);
    cb_push_back(cb_wp1, 64);
    cb_push_back(cb_bp1, 8);

    volatile tt_l1_ptr int32_t* L1_ptr = reinterpret_cast<volatile tt_l1_ptr int32_t*>(L_l1);
    volatile tt_l1_ptr int32_t* L0_ptr = L1_ptr + 16;
    uint16_t* row0 = reinterpret_cast<uint16_t*>(scr_l1);
    uint16_t* row1 = reinterpret_cast<uint16_t*>(scr_l1 + 256);
    uint16_t* row2 = reinterpret_cast<uint16_t*>(scr_l1 + 512);

    uint32_t cum[17];
    cum[0] = 0;
    for (uint32_t b = 0; b < B_VAL; ++b) {
        int32_t lb = L1_ptr[b];
        uint32_t u_lb = (lb > 0) ? static_cast<uint32_t>(lb) : 0u;
        if (u_lb > Ho1) u_lb = Ho1;
        cum[b + 1] = cum[b] + u_lb;
    }
    const uint32_t total_v = cum[B_VAL];
    const uint32_t base_v  = total_v / n_cores;
    const uint32_t rem_v   = total_v - base_v * n_cores;
    const uint32_t v_start = core_id * base_v + (core_id < rem_v ? core_id : rem_v);
    const uint32_t v_end   = v_start + base_v + (core_id < rem_v ? 1u : 0u);

    uint32_t b = 0;
    for (uint32_t v = v_start; v < v_end; ++v) {
        while (v >= cum[b + 1]) ++b;
        uint32_t ho1 = v - cum[b];
        int32_t L0_b = L0_ptr[b];
        bool need_prev = (v == v_start && ho1 > 0);
        if (need_prev) {
            build_sub0_patch(b, (int32_t)(2 * ho1) - 1, L0_b, Hin, Wi0, Wo0, scr_l1, row0, row1, row2, mel_acc, cb_patch);
        }
        build_sub0_patch(b, (int32_t)(2 * ho1), L0_b, Hin, Wi0, Wo0, scr_l1, row0, row1, row2, mel_acc, cb_patch);
        build_sub0_patch(b, (int32_t)(2 * ho1) + 1, L0_b, Hin, Wi0, Wo0, scr_l1, row0, row1, row2, mel_acc, cb_patch);
    }
}
