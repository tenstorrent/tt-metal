// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

// Custom Blackhole kernel: Fused Subsampler Depthwise 3x3 stride-2 + Pointwise 1x1 + SiLU + Mask Reader
// Masking is handled at zero compute cost in dw2d_pw_writer.cpp; masked units skip DRAM reads and L1 tap copies!

#include <cstdint>
#include "api/dataflow/dataflow_api.h"

void kernel_main() {
    const uint32_t x_addr   = get_arg_val<uint32_t>(0);
    const uint32_t wbp_addr = get_arg_val<uint32_t>(1);
    const uint32_t pw_addr  = get_arg_val<uint32_t>(2);
    const uint32_t L_addr   = get_arg_val<uint32_t>(3);
    const uint32_t core_id  = get_arg_val<uint32_t>(4);
    const uint32_t n_cores  = get_arg_val<uint32_t>(5);
    // L_addr page holds 32 int32s (128 bytes): [0..15] = L_out[b], [16..31] = L_in[b]

    constexpr uint32_t Hi            = get_compile_time_arg_val(0);
    constexpr uint32_t Wi            = get_compile_time_arg_val(1);
    constexpr uint32_t Ho            = get_compile_time_arg_val(2);
    constexpr uint32_t Wo            = get_compile_time_arg_val(3);
    constexpr uint32_t ROWS_PER_UNIT = get_compile_time_arg_val(4); // 1 for Wo=32, 2 for Wo=16
    constexpr uint32_t B_VAL         = get_compile_time_arg_val(5);
    constexpr auto x_args   = TensorAccessorArgs<6>();
    constexpr auto wbp_args = TensorAccessorArgs<x_args.next_compile_time_args_offset()>();
    constexpr auto pw_args  = TensorAccessorArgs<wbp_args.next_compile_time_args_offset()>();
    constexpr auto L_args   = TensorAccessorArgs<pw_args.next_compile_time_args_offset()>();

    constexpr uint32_t cb_tap   = 0;  // 8 pages x 2048B = 16 KB ([32, 256] RM bf16), double-buffered
    constexpr uint32_t cb_w     = 1;  // 72 tiles (9 taps x 8 tiles), persistent
    constexpr uint32_t cb_b     = 2;  // 8 tiles, persistent
    constexpr uint32_t cb_stage = 4;  // L1 staging + 512B zero + 128B L + 5632B compact RM wbp
    constexpr uint32_t cb_pw    = 9;  // 64 tiles ([256, 256] TILE bf16), persistent
    constexpr uint32_t cb_pb    = 10; // 8 tiles ([32, 256] TILE bf16), persistent
    constexpr uint32_t cb_L     = 15; // 128B L_pair for TRISC early-skip

    constexpr uint32_t PIX_BYTES  = 512; // 256 bf16
    constexpr uint32_t TILE_BYTES = 2048;
    constexpr uint32_t STAGE_ROWS = 2 * ROWS_PER_UNIT + 1;
    constexpr uint32_t UNITS_PER_BATCH = Ho / ROWS_PER_UNIT;

    const auto x_acc   = TensorAccessor(x_args, x_addr);
    const auto wbp_acc = TensorAccessor(wbp_args, wbp_addr);
    const auto pw_acc  = TensorAccessor(pw_args, pw_addr);
    const auto L_acc   = TensorAccessor(L_args, L_addr);

    // 1. Load persistent PW weights (64), compact 5,632B RM (wd, bd, bp), and L (128B) once
    cb_reserve_back(cb_pw, 64);
    uint32_t pw_l1 = get_write_ptr(cb_pw);
    for (uint32_t i = 0; i < 64; ++i) {
        noc_async_read_page(i, pw_acc, pw_l1 + i * TILE_BYTES);
    }

    uint32_t stage_l1    = get_write_ptr(cb_stage);
    uint32_t zero_pix_l1 = stage_l1 + STAGE_ROWS * Wi * PIX_BYTES;
    uint32_t wbp_l1      = zero_pix_l1 + PIX_BYTES + 128;
    cb_reserve_back(cb_L, 1);
    uint32_t L_l1        = get_write_ptr(cb_L);
    noc_async_read_page(0, L_acc, L_l1);
    noc_async_read_page(0, wbp_acc, wbp_l1);
    {
        uint32_t* z = reinterpret_cast<uint32_t*>(zero_pix_l1);
        for (uint32_t i = 0; i < PIX_BYTES / 4; ++i) z[i] = 0;
    }
    noc_async_read_barrier();
    invalidate_l1_cache();
    cb_push_back(cb_L, 1);

    volatile tt_l1_ptr uint32_t* wbp_src = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(wbp_l1);
    cb_reserve_back(cb_w, 72);
    {
        uint32_t base = get_write_ptr(cb_w);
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
    cb_reserve_back(cb_b, 8);
    {
        volatile tt_l1_ptr uint32_t* rsrc = wbp_src + 9u * 128u;
        uint32_t base = get_write_ptr(cb_b);
        for (uint32_t k = 0; k < 8; ++k) {
            volatile tt_l1_ptr uint32_t* dst = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(base);
            uint32_t s = k * 16u;
            for (uint32_t i = 0; i < 8; ++i) { dst[i] = rsrc[s + i]; dst[128 + i] = rsrc[s + 8u + i]; }
            base += TILE_BYTES;
        }
    }
    cb_reserve_back(cb_pb, 8);
    {
        volatile tt_l1_ptr uint32_t* rsrc = wbp_src + 10u * 128u;
        uint32_t base = get_write_ptr(cb_pb);
        for (uint32_t k = 0; k < 8; ++k) {
            volatile tt_l1_ptr uint32_t* dst = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(base);
            uint32_t s = k * 16u;
            for (uint32_t i = 0; i < 8; ++i) { dst[i] = rsrc[s + i]; dst[128 + i] = rsrc[s + 8u + i]; }
            base += TILE_BYTES;
        }
    }
    cb_push_back(cb_w, 72);
    cb_push_back(cb_b, 8);
    cb_push_back(cb_pw, 64);
    cb_push_back(cb_pb, 8);

    volatile tt_l1_ptr int32_t* L_ptr = reinterpret_cast<volatile tt_l1_ptr int32_t*>(L_l1);
    volatile tt_l1_ptr int32_t* Lin_ptr = L_ptr + 16;
    const uint64_t zero_noc_addr = get_noc_addr(zero_pix_l1);

    uint32_t cum[17];
    cum[0] = 0;
    for (uint32_t b = 0; b < B_VAL; ++b) {
        int32_t lb = L_ptr[b];
        uint32_t u_lb = (lb > 0) ? static_cast<uint32_t>(lb) : 0u;
        if (u_lb > Ho) u_lb = Ho;
        cum[b + 1] = cum[b] + (u_lb + ROWS_PER_UNIT - 1u) / ROWS_PER_UNIT;
    }
    const uint32_t total_v = cum[B_VAL];
    const uint32_t base_v  = total_v / n_cores;
    const uint32_t rem_v   = total_v - base_v * n_cores;
    const uint32_t v_start = core_id * base_v + (core_id < rem_v ? core_id : rem_v);
    const uint32_t v_end   = v_start + base_v + (core_id < rem_v ? 1u : 0u);

    uint32_t b = 0;
    for (uint32_t v = v_start; v < v_end; ++v) {
        while (v >= cum[b + 1]) ++b;
        uint32_t ho0  = (v - cum[b]) * ROWS_PER_UNIT;
        int32_t Lin_b = Lin_ptr[b];

        // Stage the needed input rows [2*ho0 - 1 .. 2*(ho0+ROWS_PER_UNIT-1) + 1] once in L1
        uint32_t batch_pix_base = b * Hi * Wi;
        for (uint32_t sr = 0; sr < STAGE_ROWS; ++sr) {
            int32_t hi = (int32_t)(2 * ho0) - 1 + (int32_t)sr;
            uint32_t row_dst = stage_l1 + sr * Wi * PIX_BYTES;
            if (hi >= 0 && hi < Lin_b) {
                uint32_t page_base = batch_pix_base + (uint32_t)hi * Wi;
                for (uint32_t wi = 0; wi < Wi; ++wi) {
                    noc_async_read_page(page_base + wi, x_acc, row_dst + wi * PIX_BYTES);
                }
            } else {
                for (uint32_t wi = 0; wi < Wi; ++wi) {
                    noc_async_read(zero_noc_addr, row_dst + wi * PIX_BYTES, PIX_BYTES);
                }
            }
        }
        noc_async_read_barrier();

        // Gather 9 taps from L1 staging into cb_tap
        for (uint32_t kh = 0; kh < 3; ++kh) {
            for (uint32_t kw = 0; kw < 3; ++kw) {
                cb_reserve_back(cb_tap, 8);
                uint32_t tap_l1 = get_write_ptr(cb_tap);
                for (uint32_t dr = 0; dr < ROWS_PER_UNIT; ++dr) {
                    uint32_t sr = 2 * dr + kh;
                    uint64_t row_src_noc = get_noc_addr(stage_l1 + sr * Wi * PIX_BYTES);
                    for (uint32_t wo = 0; wo < Wo; ++wo) {
                        uint32_t dst_addr = tap_l1 + (dr * Wo + wo) * PIX_BYTES;
                        int32_t wi = (int32_t)(2 * wo) + (int32_t)kw - 1;
                        if (wi >= 0 && wi < (int32_t)Wi) {
                            noc_async_read(row_src_noc + (uint32_t)wi * PIX_BYTES, dst_addr, PIX_BYTES);
                        } else {
                            noc_async_read(zero_noc_addr, dst_addr, PIX_BYTES);
                        }
                    }
                }
                noc_async_read_barrier();
                cb_push_back(cb_tap, 8);
            }
        }
    }
}
