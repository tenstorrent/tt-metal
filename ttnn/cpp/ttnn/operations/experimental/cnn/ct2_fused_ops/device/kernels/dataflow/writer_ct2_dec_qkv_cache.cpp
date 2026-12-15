// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#include <cstdint>
#include "api/dataflow/dataflow_api.h"
#include "api/dataflow/noc.h"
#include "api/dataflow/circular_buffer.h"
#include "api/tensor/noc_traits.h"

constexpr uint32_t BFP8_TILE_BYTES = 1088;

void kernel_main() {
    const uint32_t k_cache_addr = get_arg_val<uint32_t>(0);
    const uint32_t v_cache_addr = get_arg_val<uint32_t>(1);
    const uint32_t cur_pos_addr = get_arg_val<uint32_t>(2);
    const uint32_t b_start = get_arg_val<uint32_t>(3);

    constexpr uint32_t cb_k_bfp8_id = get_compile_time_arg_val(0);
    constexpr uint32_t cb_v_bfp8_id = get_compile_time_arg_val(1);
    constexpr uint32_t cb_pos_id = get_compile_time_arg_val(2);
    constexpr uint32_t cb_cache_buf_id = get_compile_time_arg_val(3);
    constexpr uint32_t KV = get_compile_time_arg_val(4);
    constexpr uint32_t D_tiles = get_compile_time_arg_val(5);
    constexpr uint32_t T_tiles_cache = get_compile_time_arg_val(6);
    constexpr uint32_t pos_bytes = get_compile_time_arg_val(7);
    constexpr uint32_t U_batch = get_compile_time_arg_val(8);

    constexpr auto kc_args = TensorAccessorArgs<9>();
    constexpr auto vc_args = TensorAccessorArgs<kc_args.next_compile_time_args_offset()>();
    constexpr auto pos_args = TensorAccessorArgs<vc_args.next_compile_time_args_offset()>();

    const auto skc = TensorAccessor(kc_args, k_cache_addr);
    const auto svc = TensorAccessor(vc_args, v_cache_addr);
    const auto spos = TensorAccessor(pos_args, cur_pos_addr);
    const Noc noc;

    CircularBuffer cb_k_bfp8(cb_k_bfp8_id);
    CircularBuffer cb_v_bfp8(cb_v_bfp8_id);
    CircularBuffer cb_pos(cb_pos_id);
    CircularBuffer cb_exp_scratch(cb_cache_buf_id);

    // 1. Read cur_pos[b_start .. b_start + U_batch - 1] immediately at t=0 (overlapped with BRISC+TRISC!)
    cb_pos.reserve_back(1);
    noc.async_read(spos, cb_pos, pos_bytes, {.page_id = 0}, {.offset_bytes = 0});
    noc.async_read_barrier();
    invalidate_l1_cache();
    int32_t pos_arr[4];
    const volatile tt_l1_ptr int32_t* pos_ptr =
        reinterpret_cast<const volatile tt_l1_ptr int32_t*>(cb_pos.get_write_ptr());
    for (uint32_t ub = 0; ub < U_batch; ++ub) {
        pos_arr[ub] = pos_ptr[b_start + ub];
    }
    cb_pos.push_back(1);
    cb_pos.wait_front(1);
    cb_pos.pop_front(1);

    cb_exp_scratch.reserve_back(1);
    cb_exp_scratch.push_back(1);
    cb_exp_scratch.wait_front(1);
    const uint32_t exp_base = cb_exp_scratch.get_read_ptr();

    bool any_active = false;
    for (uint32_t ub = 0; ub < U_batch; ++ub) {
        const uint32_t b = b_start + ub;
        const int32_t pos = pos_arr[ub];
        const bool active = (pos >= 0);
        if (active) {
            any_active = true;
        }
        const uint32_t tile_t = active ? (static_cast<uint32_t>(pos) >> 5) : 0u;
        const uint32_t r = active ? (static_cast<uint32_t>(pos) & 31u) : 0u;
        const uint32_t dst_face_L = (r >= 16u) ? 2u : 0u;
        const uint32_t dst_fr = r & 15u;
        const uint32_t dst_exp_L = dst_face_L * 16u + dst_fr;
        const uint32_t dst_exp_R = (dst_face_L + 1u) * 16u + dst_fr;
        const uint32_t dst_man_L = 64u + dst_face_L * 256u + dst_fr * 16u;
        const uint32_t dst_man_R = 64u + (dst_face_L + 1u) * 256u + dst_fr * 16u;
        const uint32_t ub_byte_off = ub * D_tiles * BFP8_TILE_BYTES;

        auto scatter_bfp8_row = [&](CircularBuffer& cb_src, const auto& acc, uint32_t scratch_slot_base) {
            cb_src.wait_front((ub + 1u) * D_tiles);
            if (active) {
                invalidate_l1_cache();
                const uint32_t src_base = cb_src.get_read_ptr() + ub_byte_off;
                for (uint32_t h = 0; h < KV; ++h) {
                    const uint32_t pid_base = ((b * KV + h) * T_tiles_cache + tile_t) * D_tiles;
                    const uint32_t src_man_L = 64u + h * 16u;
                    const uint32_t src_man_R = 64u + 256u + h * 16u;
                    for (uint32_t d = 0; d < D_tiles; ++d) {
                        const uint32_t src_tile_off = d * BFP8_TILE_BYTES;
                        const uint32_t pid = pid_base + d;
                        const uint32_t slot_off = (scratch_slot_base + h * D_tiles + d) * 64u;
                        const volatile tt_l1_ptr uint8_t* sb =
                            reinterpret_cast<const volatile tt_l1_ptr uint8_t*>(src_base + src_tile_off);
                        volatile tt_l1_ptr uint8_t* eb =
                            reinterpret_cast<volatile tt_l1_ptr uint8_t*>(exp_base + slot_off);
                        eb[dst_exp_L] = sb[h];
                        eb[dst_exp_R] = sb[16u + h];

                        noc.async_write(cb_exp_scratch, acc, 1u, {.offset_bytes = slot_off + dst_exp_L}, {.page_id = pid, .offset_bytes = dst_exp_L});
                        noc.async_write(cb_exp_scratch, acc, 1u, {.offset_bytes = slot_off + dst_exp_R}, {.page_id = pid, .offset_bytes = dst_exp_R});
                        noc.async_write(cb_src, acc, 16u, {.offset_bytes = ub_byte_off + src_tile_off + src_man_L}, {.page_id = pid, .offset_bytes = dst_man_L});
                        noc.async_write(cb_src, acc, 16u, {.offset_bytes = ub_byte_off + src_tile_off + src_man_R}, {.page_id = pid, .offset_bytes = dst_man_R});
                    }
                }
            }
        };

        // V arrives FIRST (overlapped with Q+K RMSNorm+RoPE), then K (overlapped with Q RoPE);
        // U_batch-buffered CBs let all users' DRAM writes fly concurrently with ONE barrier at exit!
        scatter_bfp8_row(cb_v_bfp8, svc, (ub * 2u + 1u) * KV * D_tiles);
        scatter_bfp8_row(cb_k_bfp8, skc, (ub * 2u + 0u) * KV * D_tiles);
    }
    if (any_active) {
        noc.async_write_barrier();
    }
    cb_v_bfp8.pop_front(U_batch * D_tiles);
    cb_k_bfp8.pop_front(U_batch * D_tiles);
    cb_exp_scratch.pop_front(1);
}
