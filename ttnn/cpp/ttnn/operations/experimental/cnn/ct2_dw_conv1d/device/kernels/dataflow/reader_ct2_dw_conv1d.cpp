// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#include <cstdint>
#include "api/dataflow/dataflow_api.h"
#include "api/dataflow/noc.h"
#include "api/dataflow/circular_buffer.h"
#include "api/dataflow/endpoints.h"
#include "api/tensor/noc_traits.h"

constexpr uint32_t TILE_BYTES = 2048;
constexpr uint32_t FACE_BYTES = 512;
constexpr uint32_t ROW_HALF_BYTES = 32;  // 16 bf16 elements

FORCE_INLINE void local_read(
    const Noc& noc, uint32_t src_l1, const CircularBuffer& dst_cb, uint32_t dst_off, uint32_t nbytes) {
    noc.async_read(
        UnicastEndpoint{},
        dst_cb,
        nbytes,
        {.noc_x = my_x[noc_index], .noc_y = my_y[noc_index], .addr = src_l1},
        {.offset_bytes = dst_off});
}

void kernel_main() {
    const uint32_t x_addr = get_arg_val<uint32_t>(0);
    const uint32_t w_addr = get_arg_val<uint32_t>(1);
    const uint32_t unit_start = get_arg_val<uint32_t>(2);
    const uint32_t unit_count = get_arg_val<uint32_t>(3);

    constexpr uint32_t cb_s_id = get_compile_time_arg_val(0);
    constexpr uint32_t cb_w_id = get_compile_time_arg_val(1);
    constexpr uint32_t cb_scratch_id = get_compile_time_arg_val(2);
    constexpr uint32_t cb_w_rm_id = get_compile_time_arg_val(3);
    constexpr uint32_t T_tiles = get_compile_time_arg_val(4);
    constexpr uint32_t C_tiles = get_compile_time_arg_val(5);
    constexpr uint32_t K = get_compile_time_arg_val(6);
    constexpr uint32_t chunk_tiles = get_compile_time_arg_val(7);
    constexpr uint32_t chunks_per_seq = get_compile_time_arg_val(8);
    constexpr uint32_t B = get_compile_time_arg_val(9);
    constexpr uint32_t is_rm_weight = get_compile_time_arg_val(10);
    constexpr uint32_t cb_dw_go_id = get_compile_time_arg_val(11);
    constexpr uint32_t cb_dw_done_id = get_compile_time_arg_val(12);

    constexpr auto x_args = TensorAccessorArgs<13>();
    constexpr auto w_args = TensorAccessorArgs<x_args.next_compile_time_args_offset()>();

    const auto sx = TensorAccessor(x_args, x_addr);
    const auto sw = TensorAccessor(w_args, w_addr);
    const Noc noc;

    CircularBuffer cb_s(cb_s_id);
    CircularBuffer cb_w(cb_w_id);
    CircularBuffer cb_scratch(cb_scratch_id);
    CircularBuffer cb_w_rm(cb_w_rm_id);
    CircularBuffer cb_dw_go(cb_dw_go_id);
    CircularBuffer cb_dw_done(cb_dw_done_id);

    constexpr uint32_t pad = K / 2;
    constexpr uint32_t halo_bytes = pad * ROW_HALF_BYTES;
    constexpr uint32_t buf_rows = 32 + 2 * pad;
    constexpr uint32_t buf_L_off = 3 * TILE_BYTES;
    constexpr uint32_t buf_R_off = buf_L_off + buf_rows * ROW_HALF_BYTES;
    const uint32_t scratch_base = cb_scratch.get_write_ptr();
    const uint32_t buf_L_addr = scratch_base + buf_L_off;
    const uint32_t buf_R_addr = scratch_base + buf_R_off;
    constexpr uint32_t w_rm_bytes = (K + 1) * 64u;

    uint32_t prev_tc = 0xFFFFFFFFu;
    for (uint32_t u = unit_start; u < unit_start + unit_count; ++u) {
        const uint32_t seq = u / chunks_per_seq;
        const uint32_t ch = u % chunks_per_seq;
        const uint32_t tc = seq / B;
        const uint32_t b = seq % B;
        const uint32_t t_start = ch * chunk_tiles;
        const uint32_t t_end = t_start + chunk_tiles;
        const uint32_t batch_row_base = b * T_tiles;
        const bool load_w = (tc != prev_tc);
        prev_tc = tc;

        // 1. Load K weight slices + 1 bias slice ONLY when channel-tile tc changes (640B single RM read vs 20KB!)
        if (load_w) {
            cb_w.reserve_back(K + 1);
            if constexpr (is_rm_weight != 0) {
                cb_w_rm.reserve_back(1);
                noc.async_read(sw, cb_w_rm, w_rm_bytes, {.page_id = tc}, {.offset_bytes = 0});
            } else {
                for (uint32_t k = 0; k <= K; ++k) {
                    noc.async_read(sw, cb_w, TILE_BYTES, {.page_id = k * C_tiles + tc}, {.offset_bytes = k * TILE_BYTES});
                }
            }
        }

        // 2. Prime sliding window: slot 0 = prev (if t_start > 0), slot 1 = cur (t_start)
        uint32_t s_prev = 0, s_cur = 1, s_next = 2;
        if (t_start > 0) {
            uint32_t pid_prev = (batch_row_base + t_start - 1) * C_tiles + tc;
            noc.async_read(sx, cb_scratch, TILE_BYTES, {.page_id = pid_prev}, {.offset_bytes = s_prev * TILE_BYTES});
        }
        {
            uint32_t pid_cur = (batch_row_base + t_start) * C_tiles + tc;
            noc.async_read(sx, cb_scratch, TILE_BYTES, {.page_id = pid_cur}, {.offset_bytes = s_cur * TILE_BYTES});
        }
        noc.async_read_barrier();
        if (load_w) {
            if constexpr (is_rm_weight != 0) {
                invalidate_l1_cache();
                const volatile tt_l1_ptr uint32_t* src =
                    reinterpret_cast<const volatile tt_l1_ptr uint32_t*>(cb_w_rm.get_write_ptr());
                const uint32_t w_base = cb_w.get_write_ptr();
                for (uint32_t k = 0; k <= K; ++k) {
                    const volatile tt_l1_ptr uint32_t* s = src + k * 16u;
                    volatile tt_l1_ptr uint32_t* f0 =
                        reinterpret_cast<volatile tt_l1_ptr uint32_t*>(w_base + k * TILE_BYTES);
                    volatile tt_l1_ptr uint32_t* f1 = f0 + 128u;
                    volatile tt_l1_ptr uint32_t* f2 = f0 + 256u;
                    volatile tt_l1_ptr uint32_t* f3 = f0 + 384u;
                    uint32_t wL[8], wR[8];
                    for (uint32_t i = 0; i < 8u; ++i) {
                        wL[i] = s[i];
                        wR[i] = s[8u + i];
                    }
                    for (uint32_t r = 0; r < 16u; ++r) {
                        const uint32_t ro = r * 8u;
                        for (uint32_t i = 0; i < 8u; ++i) {
                            f0[ro + i] = wL[i];
                            f1[ro + i] = wR[i];
                            f2[ro + i] = wL[i];
                            f3[ro + i] = wR[i];
                        }
                    }
                }
                cb_w_rm.push_back(1);
                cb_w_rm.wait_front(1);
                cb_w_rm.pop_front(1);
            }
            cb_w.push_back(K + 1);
        }

        // 3. Slide across chunk_tiles output tiles
        const uint64_t my_xy_noc = get_noc_addr(my_x[noc_index], my_y[noc_index], 0);
        for (uint32_t tr = t_start; tr < t_end; ++tr) {
            const uint32_t prev_addr = scratch_base + s_prev * TILE_BYTES;
            const uint32_t cur_addr = scratch_base + s_cur * TILE_BYTES;
            const uint32_t next_addr = scratch_base + s_next * TILE_BYTES;

            // Kick off remote next-tile prefetch BEFORE local prev+cur copies so they overlap!
            if (tr + 1 < T_tiles) {
                uint32_t pid_next = (batch_row_base + tr + 1) * C_tiles + tc;
                noc.async_read(sx, cb_scratch, TILE_BYTES, {.page_id = pid_next}, {.offset_bytes = s_next * TILE_BYTES});
            }

            // Fill top halo + middle 32 rows from prev & cur (already in local L1!)
            if (tr == 0) {
                noc_async_read(my_xy_noc | MEM_ZEROS_BASE, buf_L_addr, halo_bytes);
                noc_async_read(my_xy_noc | MEM_ZEROS_BASE, buf_R_addr, halo_bytes);
            } else {
                noc_async_read(my_xy_noc | (prev_addr + 2 * FACE_BYTES + (16 - pad) * ROW_HALF_BYTES), buf_L_addr, halo_bytes);
                noc_async_read(my_xy_noc | (prev_addr + 3 * FACE_BYTES + (16 - pad) * ROW_HALF_BYTES), buf_R_addr, halo_bytes);
            }

            noc_async_read_one_packet_set_state(my_xy_noc, FACE_BYTES);
            noc_async_read_one_packet_with_state<true>(cur_addr + 0 * FACE_BYTES, buf_L_addr + halo_bytes);
            noc_async_read_one_packet_with_state<true>(cur_addr + 2 * FACE_BYTES, buf_L_addr + halo_bytes + FACE_BYTES);
            noc_async_read_one_packet_with_state<true>(cur_addr + 1 * FACE_BYTES, buf_R_addr + halo_bytes);
            noc_async_read_one_packet_with_state<true>(cur_addr + 3 * FACE_BYTES, buf_R_addr + halo_bytes + FACE_BYTES);

            // Wait for overlapped remote next-tile read + local copies to land
            noc.async_read_barrier();

            if (tr + 1 == T_tiles) {
                noc_async_read(my_xy_noc | MEM_ZEROS_BASE, buf_L_addr + halo_bytes + 2 * FACE_BYTES, halo_bytes);
                noc_async_read(my_xy_noc | MEM_ZEROS_BASE, buf_R_addr + halo_bytes + 2 * FACE_BYTES, halo_bytes);
            } else {
                noc_async_read(my_xy_noc | (next_addr + 0 * FACE_BYTES), buf_L_addr + halo_bytes + 2 * FACE_BYTES, halo_bytes);
                noc_async_read(my_xy_noc | (next_addr + 1 * FACE_BYTES), buf_R_addr + halo_bytes + 2 * FACE_BYTES, halo_bytes);
            }
            noc.async_read_barrier();

            // Dual-RISC split: hand k=pad+1..K-1 to NCRISC (NoC 1), BRISC (NoC 0) does k=0..pad-1 + single 2KB k=pad!
            cb_s.reserve_back(K);
            const uint32_t cb_s_wr = cb_s.get_write_ptr();
            cb_dw_go.reserve_back(1);
            *reinterpret_cast<volatile tt_l1_ptr uint32_t*>(cb_dw_go.get_write_ptr()) = cb_s_wr;
            cb_dw_go.push_back(1);

            noc_async_read(my_xy_noc | cur_addr, cb_s_wr + pad * TILE_BYTES, TILE_BYTES);
            noc_async_read_one_packet_set_state(my_xy_noc, FACE_BYTES);
            for (uint32_t k = 0; k < pad; ++k) {
                const uint32_t dst_t = cb_s_wr + k * TILE_BYTES;
                const uint32_t k_off = k * ROW_HALF_BYTES;
                noc_async_read_one_packet_with_state<true>(buf_L_addr + k_off, dst_t + 0 * FACE_BYTES);
                noc_async_read_one_packet_with_state<true>(buf_R_addr + k_off, dst_t + 1 * FACE_BYTES);
                noc_async_read_one_packet_with_state<true>(buf_L_addr + k_off + FACE_BYTES, dst_t + 2 * FACE_BYTES);
                noc_async_read_one_packet_with_state<true>(buf_R_addr + k_off + FACE_BYTES, dst_t + 3 * FACE_BYTES);
            }
            noc.async_read_barrier();
            cb_dw_done.wait_front(1);
            cb_dw_done.pop_front(1);
            cb_s.push_back(K);

            // Rotate sliding window slots
            uint32_t old_prev = s_prev;
            s_prev = s_cur;
            s_cur = s_next;
            s_next = old_prev;
        }
    }
}
