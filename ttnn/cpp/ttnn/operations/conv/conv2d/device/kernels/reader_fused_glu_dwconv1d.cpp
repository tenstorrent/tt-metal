// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

// Fused reader + Dual-NOC L1 Shifter (v6) for GLU + row_mask + Depthwise Conv1d (k=9) + SiLU:
// - Reads `a`, `dw_w/dw_b`, and 1D `row_mask` on NOC0 (overlapped with TRISC Phase 1!)
// - Shifts m=1,2 (half of the 8 DWConv1d taps!) in 100% parallel on NOC0 while NCRISC shifts m=3,4 on NOC1!

#include <stdint.h>
#include "api/dataflow/dataflow_api.h"
#include "api/dataflow/noc.h"
#include "api/dataflow/circular_buffer.h"
#include "api/core_local_mem.h"
#include "api/tensor/noc_traits.h"

void kernel_main() {
    Noc noc;

    const uint32_t a_addr = get_arg_val<uint32_t>(0);
    const uint32_t rm_addr = get_arg_val<uint32_t>(1);
    const uint32_t w_addr = get_arg_val<uint32_t>(2);
    const uint32_t bias_addr = get_arg_val<uint32_t>(3);
    const uint32_t start_strip = get_arg_val<uint32_t>(4);
    const uint32_t num_strips = get_arg_val<uint32_t>(5);

    constexpr uint32_t B = get_compile_time_arg_val(0);
    constexpr uint32_t Ht = get_compile_time_arg_val(1);
    constexpr uint32_t Wt = get_compile_time_arg_val(2);
    constexpr uint32_t RM_IS_1D = get_compile_time_arg_val(3);
    constexpr uint32_t rm_page_bytes = get_compile_time_arg_val(4);
    constexpr uint32_t batch_t = get_compile_time_arg_val(5);
    constexpr auto a_args = TensorAccessorArgs<6>();
    constexpr auto rm_args = TensorAccessorArgs<a_args.next_compile_time_args_offset()>();
    constexpr auto w_args = TensorAccessorArgs<rm_args.next_compile_time_args_offset()>();
    constexpr auto bias_args = TensorAccessorArgs<w_args.next_compile_time_args_offset()>();

    constexpr uint32_t cb_id_a = tt::CBIndex::c_0;
    constexpr uint32_t cb_id_rm = tt::CBIndex::c_2;
    constexpr uint32_t cb_id_w = tt::CBIndex::c_3;
    constexpr uint32_t cb_id_bias = tt::CBIndex::c_4;
    constexpr uint32_t cb_id_rm_scr = tt::CBIndex::c_6;
    constexpr uint32_t cb_id_zero_r = tt::CBIndex::c_7;
    constexpr uint32_t cb_id_gl = tt::CBIndex::c_24;
    constexpr uint32_t cb_id_sh0 = tt::CBIndex::c_25;
    constexpr uint32_t cb_id_gl_sync = tt::CBIndex::c_27;

    const uint32_t a_tile_bytes = get_tile_size(cb_id_a);
    constexpr uint32_t bf16_tile_bytes = 2048;

    const auto s_a = TensorAccessor(a_args, a_addr);
    const auto s_rm = TensorAccessor(rm_args, rm_addr);
    const auto s_w = TensorAccessor(w_args, w_addr);
    const auto s_bias = TensorAccessor(bias_args, bias_addr);

    CircularBuffer cb_a(cb_id_a);
    CircularBuffer cb_rm(cb_id_rm);
    CircularBuffer cb_w(cb_id_w);
    CircularBuffer cb_bias(cb_id_bias);
    CircularBuffer cb_rm_scr(cb_id_rm_scr);
    CircularBuffer cb_zero_r(cb_id_zero_r);
    CircularBuffer cb_gl(cb_id_gl);
    CircularBuffer cb_sh0(cb_id_sh0);
    CircularBuffer cb_gl_sync(cb_id_gl_sync);

    uint32_t rm_scr_l1 = 0;
    if constexpr (RM_IS_1D == 1) {
        cb_rm_scr.reserve_back(1);
        rm_scr_l1 = cb_rm_scr.get_write_ptr();
    }

    // Zero BRISC-private 1-tile L1 buffer once for boundary shifts
    cb_zero_r.reserve_back(1);
    const uint32_t zero_l1 = cb_zero_r.get_write_ptr();
    uint32_t* zp = reinterpret_cast<uint32_t*>(zero_l1);
    for (uint32_t k = 0; k < 512; ++k) {
        zp[k] = 0;
    }

    const uint64_t my_noc_xy = get_noc_addr(my_x[noc_index], my_y[noc_index], 0);
    const uint32_t gl_base0 = cb_gl.get_read_ptr();  // Base of double-buffered 2*Ht-tile cb_gl!

    uint32_t prev_wt = 0xFFFFFFFFu;
    uint32_t cur_rm_l1 = 0;
    bool prefetched_w = false;

    auto issue_strip_reads = [&](uint32_t strip_id) {
        const uint32_t wt = strip_id / B;
        const uint32_t b_idx = strip_id - wt * B;

        prefetched_w = (wt != prev_wt);
        if (prefetched_w) {
            cb_w.reserve_back(9);
            cb_bias.reserve_back(1);
            uint32_t w_l1 = cb_w.get_write_ptr();
            uint32_t bias_l1 = cb_bias.get_write_ptr();
            for (uint32_t k = 0; k < 9; ++k) {
                noc.async_read(
                    s_w, CoreLocalMem<uint32_t>(w_l1 + k * bf16_tile_bytes), bf16_tile_bytes, {.page_id = k * Wt + wt}, {});
            }
            noc.async_read(s_bias, CoreLocalMem<uint32_t>(bias_l1), bf16_tile_bytes, {.page_id = wt}, {});
            prev_wt = wt;
        }

        cb_a.reserve_back(Ht);
        cb_rm.reserve_back(Ht);
        uint32_t a_l1 = cb_a.get_write_ptr();
        cur_rm_l1 = cb_rm.get_write_ptr();
        uint32_t ab_base = (b_idx * Ht) * Wt + wt;

        for (uint32_t ti = 0; ti < Ht; ++ti) {
            noc.async_read(
                s_a, CoreLocalMem<uint32_t>(a_l1 + ti * a_tile_bytes), a_tile_bytes, {.page_id = ab_base + ti * Wt}, {});
        }
        if constexpr (RM_IS_1D == 1) {
            noc.async_read(s_rm, CoreLocalMem<uint32_t>(rm_scr_l1), rm_page_bytes, {.page_id = b_idx}, {});
        } else {
            uint32_t rm_base = b_idx * Ht;
            for (uint32_t ti = 0; ti < Ht; ++ti) {
                noc.async_read(
                    s_rm, CoreLocalMem<uint32_t>(cur_rm_l1 + ti * bf16_tile_bytes), bf16_tile_bytes, {.page_id = rm_base + ti}, {});
            }
        }
    };

    auto finish_strip_reads = [&](bool need_barrier) {
        if (need_barrier) {
            noc.async_read_barrier();
        }
        if constexpr (RM_IS_1D == 1) {
            const uint16_t* src = reinterpret_cast<const uint16_t*>(rm_scr_l1);
            for (uint32_t ti = 0; ti < Ht; ++ti) {
                uint16_t* tile = reinterpret_cast<uint16_t*>(cur_rm_l1 + ti * bf16_tile_bytes);
                const uint16_t* s0 = src + ti * 32;
                const uint16_t* s2 = s0 + 16;
                for (uint32_t r = 0; r < 16; ++r) {
                    tile[r << 4] = s0[r];
                    tile[512 + (r << 4)] = s2[r];
                }
            }
        }
        if (prefetched_w) {
            cb_w.push_back(9);
            cb_bias.push_back(1);
        }
        cb_a.push_back(Ht);
        cb_rm.push_back(Ht);
    };

    if (num_strips > 0) {
        issue_strip_reads(start_strip);
        finish_strip_reads(true);
    }

    for (uint32_t s = 0; s < num_strips; ++s) {
        const uint32_t strip_id = start_strip + s;

        // Overlap prefetch of strip s+1 on NOC0 while TRISC runs Phase 1 of strip s!
        if (s + 1 < num_strips) {
            issue_strip_reads(strip_id + 1);
        }

        cb_gl_sync.wait_front(1);
        const uint32_t gl_base = gl_base0 + (s & 1u) * Ht * bf16_tile_bytes;

        // Shift m = 1, 2 IMMEDIATELY (without stalling TRISC on strip s+1 DRAM read or RM expand!)
        for (uint32_t ti0 = 0; ti0 < Ht; ti0 += batch_t) {
            const uint32_t cnt = (ti0 + batch_t <= Ht) ? batch_t : (Ht - ti0);
            cb_sh0.reserve_back(batch_t * 4);
            const uint32_t sh_base = cb_sh0.get_write_ptr();

            for (uint32_t m = 1; m <= 2; ++m) {
                const uint32_t m_bytes = m << 5;
                const uint32_t rem_bytes = (16 - m) << 5;
                const uint32_t k_neg = 2 - m;  // m=2 -> 0 (w2), m=1 -> 1 (w3)
                const uint32_t k_pos = 1 + m;  // m=1 -> 2 (w5), m=2 -> 3 (w6)

                noc_async_read_one_packet_set_state(my_noc_xy, m_bytes);
                for (uint32_t t = 0; t < cnt; ++t) {
                    const uint32_t ti = ti0 + t;
                    const uint32_t cur = gl_base + ti * bf16_tile_bytes;
                    const uint32_t prev = (ti > 0) ? (cur - bf16_tile_bytes) : zero_l1;
                    const uint32_t next = (ti + 1 < Ht) ? (cur + bf16_tile_bytes) : zero_l1;
                    const uint32_t dn = sh_base + (t * 4 + k_neg) * bf16_tile_bytes;
                    const uint32_t dp = sh_base + (t * 4 + k_pos) * bf16_tile_bytes;
                    noc_async_read_one_packet_with_state(prev + 1024 + rem_bytes, dn);
                    noc_async_read_one_packet_with_state(prev + 1536 + rem_bytes, dn + 512);
                    noc_async_read_one_packet_with_state(cur + rem_bytes, dn + 1024);
                    noc_async_read_one_packet_with_state(cur + 512 + rem_bytes, dn + 1536);
                    noc_async_read_one_packet_with_state(cur + 1024, dp + rem_bytes);
                    noc_async_read_one_packet_with_state(cur + 1536, dp + 512 + rem_bytes);
                    noc_async_read_one_packet_with_state(next, dp + 1024 + rem_bytes);
                    noc_async_read_one_packet_with_state(next + 512, dp + 1536 + rem_bytes);
                }

                noc_async_read_one_packet_set_state(my_noc_xy, rem_bytes);
                for (uint32_t t = 0; t < cnt; ++t) {
                    const uint32_t ti = ti0 + t;
                    const uint32_t cur = gl_base + ti * bf16_tile_bytes;
                    const uint32_t dn = sh_base + (t * 4 + k_neg) * bf16_tile_bytes;
                    const uint32_t dp = sh_base + (t * 4 + k_pos) * bf16_tile_bytes;
                    noc_async_read_one_packet_with_state(cur, dn + m_bytes);
                    noc_async_read_one_packet_with_state(cur + 512, dn + 512 + m_bytes);
                    noc_async_read_one_packet_with_state(cur + 1024, dn + 1024 + m_bytes);
                    noc_async_read_one_packet_with_state(cur + 1536, dn + 1536 + m_bytes);
                    noc_async_read_one_packet_with_state(cur + m_bytes, dp);
                    noc_async_read_one_packet_with_state(cur + 512 + m_bytes, dp + 512);
                    noc_async_read_one_packet_with_state(cur + 1024 + m_bytes, dp + 1024);
                    noc_async_read_one_packet_with_state(cur + 1536 + m_bytes, dp + 1536);
                }
            }
            noc_async_read_barrier();
            cb_sh0.push_back(batch_t * 4);
        }

        // Strip s+1 DRAM read already completed during shift barrier above; expand RM & push while TRISC runs Phase 2!
        if (s + 1 < num_strips) {
            finish_strip_reads(false);
        }

        cb_gl_sync.pop_front(1);
    }
}
