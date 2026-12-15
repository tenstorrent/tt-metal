// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#include <cstdint>
#include "api/dataflow/dataflow_api.h"
#include "api/dataflow/noc.h"
#include "api/dataflow/circular_buffer.h"
#include "api/tensor/noc_traits.h"

void kernel_main() {
    const uint32_t g_addr = get_arg_val<uint32_t>(0);
    const uint32_t u_addr = get_arg_val<uint32_t>(1);
    const uint32_t tile_start = get_arg_val<uint32_t>(2);
    const uint32_t tile_count = get_arg_val<uint32_t>(3);
    const uint32_t tile_stride = get_arg_val<uint32_t>(4);

    constexpr uint32_t cb_g_id = get_compile_time_arg_val(0);
    constexpr uint32_t cb_u_id = get_compile_time_arg_val(1);
    constexpr uint32_t blk = get_compile_time_arg_val(2);
    constexpr uint32_t fused_mode = get_compile_time_arg_val(3);  // 0=separate(g,u), 1=fused[g|u], 2=fused[a|b] (cb0=b, cb1=a)
    constexpr uint32_t C_tiles = get_compile_time_arg_val(4);
    constexpr uint32_t TILE_BYTES = get_compile_time_arg_val(5);
    constexpr uint32_t has_bias = get_compile_time_arg_val(6);
    constexpr uint32_t cb_bg_id = get_compile_time_arg_val(7);
    constexpr uint32_t cb_bu_id = get_compile_time_arg_val(8);
    constexpr uint32_t bias_period = get_compile_time_arg_val(9);
    constexpr uint32_t is_rm_bias = get_compile_time_arg_val(10);
    constexpr uint32_t cb_b_rm_id = get_compile_time_arg_val(11);

    constexpr auto g_args = TensorAccessorArgs<12>();
    constexpr auto u_args = TensorAccessorArgs<g_args.next_compile_time_args_offset()>();
    constexpr auto bg_args = TensorAccessorArgs<u_args.next_compile_time_args_offset()>();
    constexpr auto bu_args = TensorAccessorArgs<bg_args.next_compile_time_args_offset()>();

    const auto sg = TensorAccessor(g_args, g_addr);
    const auto su = TensorAccessor(u_args, u_addr);
    const Noc noc;

    CircularBuffer cb_g(cb_g_id);
    CircularBuffer cb_u(cb_u_id);

    if constexpr (has_bias != 0) {
        const uint32_t bg_addr = get_arg_val<uint32_t>(5);
        const auto sbg = TensorAccessor(bg_args, bg_addr);
        CircularBuffer cb_bg(cb_bg_id);
        cb_bg.reserve_back(bias_period);
        uint32_t col = tile_start % C_tiles;
        const uint32_t col_step = tile_stride % C_tiles;
        if constexpr (has_bias == 2) {
            const uint32_t bu_addr = get_arg_val<uint32_t>(6);
            const auto sbu = TensorAccessor(bu_args, bu_addr);
            CircularBuffer cb_bu(cb_bu_id);
            cb_bu.reserve_back(bias_period);
            if constexpr (is_rm_bias != 0) {
                CircularBuffer cb_b_rm(cb_b_rm_id);
                cb_b_rm.reserve_back(2 * bias_period);
                for (uint32_t p = 0; p < bias_period; ++p) {
                    noc.async_read(sbg, cb_b_rm, 64u, {.page_id = col}, {.offset_bytes = p * 64u});
                    noc.async_read(sbu, cb_b_rm, 64u, {.page_id = col}, {.offset_bytes = (bias_period + p) * 64u});
                    col += col_step;
                    if (col >= C_tiles) {
                        col -= C_tiles;
                    }
                }
                noc.async_read_barrier();
                invalidate_l1_cache();
                const volatile tt_l1_ptr uint32_t* src_g =
                    reinterpret_cast<const volatile tt_l1_ptr uint32_t*>(cb_b_rm.get_write_ptr());
                const volatile tt_l1_ptr uint32_t* src_u = src_g + bias_period * 16;
                volatile tt_l1_ptr uint32_t* dst_g =
                    reinterpret_cast<volatile tt_l1_ptr uint32_t*>(cb_bg.get_write_ptr());
                volatile tt_l1_ptr uint32_t* dst_u =
                    reinterpret_cast<volatile tt_l1_ptr uint32_t*>(cb_bu.get_write_ptr());
                for (uint32_t p = 0; p < bias_period; ++p) {
                    const volatile tt_l1_ptr uint32_t* sg_p = src_g + p * 16;
                    const volatile tt_l1_ptr uint32_t* su_p = src_u + p * 16;
                    volatile tt_l1_ptr uint32_t* dg_p = dst_g + p * 512;
                    volatile tt_l1_ptr uint32_t* du_p = dst_u + p * 512;
                    for (uint32_t k = 0; k < 8; ++k) {
                        dg_p[k] = sg_p[k];
                        dg_p[128 + k] = sg_p[8 + k];
                        du_p[k] = su_p[k];
                        du_p[128 + k] = su_p[8 + k];
                    }
                }
                cb_b_rm.push_back(2 * bias_period);
            } else {
                for (uint32_t p = 0; p < bias_period; ++p) {
                    noc.async_read(sbg, cb_bg, 2048u, {.page_id = col}, {.offset_bytes = p * 2048u});
                    noc.async_read(sbu, cb_bu, 2048u, {.page_id = col}, {.offset_bytes = p * 2048u});
                    col += col_step;
                    if (col >= C_tiles) {
                        col -= C_tiles;
                    }
                }
                noc.async_read_barrier();
            }
            cb_bu.push_back(bias_period);
        } else {
            // has_bias == 1 (bg-only): read 12 x 64B slices = 768B total across all 12 DRAM banks!
            if constexpr (is_rm_bias != 0) {
                CircularBuffer cb_b_rm(cb_b_rm_id);
                cb_b_rm.reserve_back(bias_period);
                for (uint32_t p = 0; p < bias_period; ++p) {
                    noc.async_read(sbg, cb_b_rm, 64u, {.page_id = col}, {.offset_bytes = p * 64u});
                    col += col_step;
                    if (col >= C_tiles) {
                        col -= C_tiles;
                    }
                }
                noc.async_read_barrier();
                invalidate_l1_cache();
                const volatile tt_l1_ptr uint32_t* src_g =
                    reinterpret_cast<const volatile tt_l1_ptr uint32_t*>(cb_b_rm.get_write_ptr());
                volatile tt_l1_ptr uint32_t* dst_g =
                    reinterpret_cast<volatile tt_l1_ptr uint32_t*>(cb_bg.get_write_ptr());
                for (uint32_t p = 0; p < bias_period; ++p) {
                    const volatile tt_l1_ptr uint32_t* sg_p = src_g + p * 16;
                    volatile tt_l1_ptr uint32_t* dg_p = dst_g + p * 512;
                    for (uint32_t k = 0; k < 8; ++k) {
                        dg_p[k] = sg_p[k];
                        dg_p[128 + k] = sg_p[8 + k];
                    }
                }
                cb_b_rm.push_back(bias_period);
            } else {
                for (uint32_t p = 0; p < bias_period; ++p) {
                    noc.async_read(sbg, cb_bg, 2048u, {.page_id = col}, {.offset_bytes = p * 2048u});
                    col += col_step;
                    if (col >= C_tiles) {
                        col -= C_tiles;
                    }
                }
                noc.async_read_barrier();
            }
        }
        cb_bg.push_back(bias_period);
    }

    uint32_t t = 0;
    while (t < tile_count) {
        const uint32_t n = (tile_count - t < blk) ? (tile_count - t) : blk;
        cb_g.reserve_back(n);
        cb_u.reserve_back(n);
        for (uint32_t i = 0; i < n; ++i) {
            const uint32_t pid = tile_start + (t + i) * tile_stride;
            if constexpr (fused_mode == 0) {
                noc.async_read(sg, cb_g, TILE_BYTES, {.page_id = pid}, {.offset_bytes = i * TILE_BYTES});
                noc.async_read(su, cb_u, TILE_BYTES, {.page_id = pid}, {.offset_bytes = i * TILE_BYTES});
            } else {
                const uint32_t row = pid / C_tiles;
                const uint32_t col = pid % C_tiles;
                const uint32_t left_pid = row * (2 * C_tiles) + col;
                const uint32_t right_pid = left_pid + C_tiles;
                if constexpr (fused_mode == 1) {
                    // SwiGLU fused [g | u]: cb_g = left, cb_u = right
                    noc.async_read(sg, cb_g, TILE_BYTES, {.page_id = left_pid}, {.offset_bytes = i * TILE_BYTES});
                    noc.async_read(sg, cb_u, TILE_BYTES, {.page_id = right_pid}, {.offset_bytes = i * TILE_BYTES});
                } else {
                    // GLU fused [a | b]: cb_g(cb_b) = right, cb_u(cb_a) = left
                    noc.async_read(sg, cb_g, TILE_BYTES, {.page_id = right_pid}, {.offset_bytes = i * TILE_BYTES});
                    noc.async_read(sg, cb_u, TILE_BYTES, {.page_id = left_pid}, {.offset_bytes = i * TILE_BYTES});
                }
            }
        }
        noc.async_read_barrier();
        cb_g.push_back(n);
        cb_u.push_back(n);
        t += n;
    }
}
