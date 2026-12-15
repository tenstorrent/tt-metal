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
constexpr uint32_t ROW_HALF_BYTES = 32;

void kernel_main() {
    const uint32_t qkv_addr = get_arg_val<uint32_t>(0);
    const uint32_t qnw_addr = get_arg_val<uint32_t>(1);
    const uint32_t knw_addr = get_arg_val<uint32_t>(2);
    const uint32_t cos_addr = get_arg_val<uint32_t>(3);
    const uint32_t sin_addr = get_arg_val<uint32_t>(4);
    const uint32_t tmat_addr = get_arg_val<uint32_t>(5);
    const uint32_t b_start = get_arg_val<uint32_t>(6);
    const uint32_t scaler_bf16_packed = get_arg_val<uint32_t>(7);
    const uint32_t eps_bf16_u32 = get_arg_val<uint32_t>(8);

    constexpr uint32_t cb_q_in_id = get_compile_time_arg_val(0);
    constexpr uint32_t cb_k_in_id = get_compile_time_arg_val(1);
    constexpr uint32_t cb_v_out_id = get_compile_time_arg_val(2);
    constexpr uint32_t cb_qnw_id = get_compile_time_arg_val(3);
    constexpr uint32_t cb_knw_id = get_compile_time_arg_val(4);
    constexpr uint32_t cb_cos_id = get_compile_time_arg_val(5);
    constexpr uint32_t cb_sin_id = get_compile_time_arg_val(6);
    constexpr uint32_t cb_tmat_id = get_compile_time_arg_val(7);
    constexpr uint32_t cb_scaler_id = get_compile_time_arg_val(8);
    constexpr uint32_t cb_eps_id = get_compile_time_arg_val(9);
    constexpr uint32_t H = get_compile_time_arg_val(10);        // 8
    constexpr uint32_t KV = get_compile_time_arg_val(11);       // 4 or 0
    constexpr uint32_t D_tiles = get_compile_time_arg_val(12);  // 4
    constexpr uint32_t USE_ROPE = get_compile_time_arg_val(13); // 1 or 0
    constexpr uint32_t U_batch = get_compile_time_arg_val(14);  // users per core (1 or 2)

    constexpr auto qkv_args = TensorAccessorArgs<15>();
    constexpr auto qnw_args = TensorAccessorArgs<qkv_args.next_compile_time_args_offset()>();
    constexpr auto knw_args = TensorAccessorArgs<qnw_args.next_compile_time_args_offset()>();
    constexpr auto cos_args = TensorAccessorArgs<knw_args.next_compile_time_args_offset()>();
    constexpr auto sin_args = TensorAccessorArgs<cos_args.next_compile_time_args_offset()>();
    constexpr auto tmat_args = TensorAccessorArgs<sin_args.next_compile_time_args_offset()>();

    const auto sqkv = TensorAccessor(qkv_args, qkv_addr);
    const auto sqnw = TensorAccessor(qnw_args, qnw_addr);
    const auto sknw = TensorAccessor(knw_args, knw_addr);
    const auto scos = TensorAccessor(cos_args, cos_addr);
    const auto ssin = TensorAccessor(sin_args, sin_addr);
    const auto stmat = TensorAccessor(tmat_args, tmat_addr);
    const Noc noc;

    CircularBuffer cb_q_in(cb_q_in_id);
    CircularBuffer cb_qnw(cb_qnw_id);
    CircularBuffer cb_scaler(cb_scaler_id);
    CircularBuffer cb_eps(cb_eps_id);

    // 1. Load constants ONCE per core (amortized over U_batch users!)
    cb_qnw.reserve_back(D_tiles);
    for (uint32_t d = 0; d < D_tiles; ++d) {
        noc.async_read(sqnw, cb_qnw, TILE_BYTES, {.page_id = d}, {.offset_bytes = d * TILE_BYTES});
    }
    if constexpr (KV > 0) {
        CircularBuffer cb_knw(cb_knw_id);
        cb_knw.reserve_back(D_tiles);
        for (uint32_t d = 0; d < D_tiles; ++d) {
            noc.async_read(sknw, cb_knw, TILE_BYTES, {.page_id = d}, {.offset_bytes = d * TILE_BYTES});
        }
    }
    if constexpr (USE_ROPE) {
        CircularBuffer cb_tmat(cb_tmat_id);
        cb_tmat.reserve_back(1);
        noc.async_read(stmat, cb_tmat, TILE_BYTES, {.page_id = 0}, {.offset_bytes = 0});
    }

    // Generate scaler (1/hd) and eps tiles while constant weight reads run in parallel
    cb_scaler.reserve_back(1);
    {
        volatile tt_l1_ptr uint32_t* p = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(cb_scaler.get_write_ptr());
        for (uint32_t i = 0; i < 512; ++i) {
            p[i] = scaler_bf16_packed;
        }
    }
    cb_scaler.push_back(1);

    cb_eps.reserve_back(1);
    {
        const uint16_t eps_val = static_cast<uint16_t>(eps_bf16_u32 >> 16);
        volatile tt_l1_ptr uint16_t* p = reinterpret_cast<volatile tt_l1_ptr uint16_t*>(cb_eps.get_write_ptr());
        for (uint32_t k = 0; k < 4; k += 2) {
            uint32_t idx = k << 8;
            for (uint32_t j = 0; j < 256; j += 16) {
                p[idx + j] = eps_val;
            }
        }
    }
    cb_eps.push_back(1);

    noc.async_read_barrier();
    cb_qnw.push_back(D_tiles);
    if constexpr (KV > 0) {
        CircularBuffer(cb_knw_id).push_back(D_tiles);
    }
    if constexpr (USE_ROPE) {
        CircularBuffer(cb_tmat_id).push_back(1);
    }

    constexpr uint32_t W_tiles = (H + 2 * KV) * D_tiles;

    // 2. Per-user loop (double-buffered when U_batch > 1!)
    for (uint32_t ub = 0; ub < U_batch; ++ub) {
        const uint32_t b = b_start + ub;

        // Zero Q/K/V input buffers via local L1 MEM_ZEROS_BASE so rows H..31 are exact 0.0
        cb_q_in.reserve_back(D_tiles);
        for (uint32_t off = 0; off < D_tiles * TILE_BYTES; off += FACE_BYTES) {
            noc.async_read(
                UnicastEndpoint{},
                cb_q_in,
                FACE_BYTES,
                {.noc_x = my_x[noc_index], .noc_y = my_y[noc_index], .addr = MEM_ZEROS_BASE},
                {.offset_bytes = off});
        }
        if constexpr (KV > 0) {
            CircularBuffer cb_k_in(cb_k_in_id);
            CircularBuffer cb_v_out(cb_v_out_id);
            cb_k_in.reserve_back(D_tiles);
            cb_v_out.reserve_back(D_tiles);
            for (uint32_t off = 0; off < D_tiles * TILE_BYTES; off += FACE_BYTES) {
                noc.async_read(
                    UnicastEndpoint{},
                    cb_k_in,
                    FACE_BYTES,
                    {.noc_x = my_x[noc_index], .noc_y = my_y[noc_index], .addr = MEM_ZEROS_BASE},
                    {.offset_bytes = off});
                noc.async_read(
                    UnicastEndpoint{},
                    cb_v_out,
                    FACE_BYTES,
                    {.noc_x = my_x[noc_index], .noc_y = my_y[noc_index], .addr = MEM_ZEROS_BASE},
                    {.offset_bytes = off});
            }
        }
        noc.async_read_barrier();

        const uint32_t bt = b >> 5;
        const uint32_t r = b & 31;
        const uint32_t src_face_L = (r >= 16) ? 2 : 0;
        const uint32_t src_fr = r & 15;
        const uint32_t src_off_L = src_face_L * FACE_BYTES + src_fr * ROW_HALF_BYTES;
        const uint32_t src_off_R = (src_face_L + 1) * FACE_BYTES + src_fr * ROW_HALF_BYTES;
        const uint32_t row_tile_base = bt * W_tiles;

        for (uint32_t h = 0; h < H; ++h) {
            const uint32_t dst_row_L = h * ROW_HALF_BYTES;
            const uint32_t dst_row_R = FACE_BYTES + h * ROW_HALF_BYTES;
            const uint32_t pid_base = row_tile_base + h * D_tiles;
            for (uint32_t d = 0; d < D_tiles; ++d) {
                const uint32_t tile_off = d * TILE_BYTES;
                noc.async_read(
                    sqkv, cb_q_in, ROW_HALF_BYTES,
                    {.page_id = pid_base + d, .offset_bytes = src_off_L},
                    {.offset_bytes = tile_off + dst_row_L});
                noc.async_read(
                    sqkv, cb_q_in, ROW_HALF_BYTES,
                    {.page_id = pid_base + d, .offset_bytes = src_off_R},
                    {.offset_bytes = tile_off + dst_row_R});
            }
        }

        if constexpr (KV > 0) {
            CircularBuffer cb_k_in(cb_k_in_id);
            CircularBuffer cb_v_out(cb_v_out_id);
            for (uint32_t h = 0; h < KV; ++h) {
                const uint32_t dst_row_L = h * ROW_HALF_BYTES;
                const uint32_t dst_row_R = FACE_BYTES + h * ROW_HALF_BYTES;
                const uint32_t k_pid_base = row_tile_base + (H + h) * D_tiles;
                const uint32_t v_pid_base = row_tile_base + (H + KV + h) * D_tiles;
                for (uint32_t d = 0; d < D_tiles; ++d) {
                    const uint32_t tile_off = d * TILE_BYTES;
                    noc.async_read(
                        sqkv, cb_k_in, ROW_HALF_BYTES,
                        {.page_id = k_pid_base + d, .offset_bytes = src_off_L},
                        {.offset_bytes = tile_off + dst_row_L});
                    noc.async_read(
                        sqkv, cb_k_in, ROW_HALF_BYTES,
                        {.page_id = k_pid_base + d, .offset_bytes = src_off_R},
                        {.offset_bytes = tile_off + dst_row_R});
                    noc.async_read(
                        sqkv, cb_v_out, ROW_HALF_BYTES,
                        {.page_id = v_pid_base + d, .offset_bytes = src_off_L},
                        {.offset_bytes = tile_off + dst_row_L});
                    noc.async_read(
                        sqkv, cb_v_out, ROW_HALF_BYTES,
                        {.page_id = v_pid_base + d, .offset_bytes = src_off_R},
                        {.offset_bytes = tile_off + dst_row_R});
                }
            }
        }

        if constexpr (USE_ROPE) {
            CircularBuffer cb_cos(cb_cos_id);
            CircularBuffer cb_sin(cb_sin_id);
            cb_cos.reserve_back(D_tiles);
            cb_sin.reserve_back(D_tiles);
            const uint32_t cs_base = bt * D_tiles;
            for (uint32_t d = 0; d < D_tiles; ++d) {
                const uint32_t tile_off = d * TILE_BYTES;
                noc.async_read(
                    scos, cb_cos, ROW_HALF_BYTES,
                    {.page_id = cs_base + d, .offset_bytes = src_off_L},
                    {.offset_bytes = tile_off});
                noc.async_read(
                    scos, cb_cos, ROW_HALF_BYTES,
                    {.page_id = cs_base + d, .offset_bytes = src_off_R},
                    {.offset_bytes = tile_off + FACE_BYTES});
                noc.async_read(
                    ssin, cb_sin, ROW_HALF_BYTES,
                    {.page_id = cs_base + d, .offset_bytes = src_off_L},
                    {.offset_bytes = tile_off});
                noc.async_read(
                    ssin, cb_sin, ROW_HALF_BYTES,
                    {.page_id = cs_base + d, .offset_bytes = src_off_R},
                    {.offset_bytes = tile_off + FACE_BYTES});
            }
        }

        noc.async_read_barrier();

        cb_q_in.push_back(D_tiles);
        if constexpr (KV > 0) {
            CircularBuffer(cb_k_in_id).push_back(D_tiles);
            CircularBuffer(cb_v_out_id).push_back(D_tiles);
        }

        if constexpr (USE_ROPE) {
            invalidate_l1_cache();
            CircularBuffer cb_cos(cb_cos_id);
            CircularBuffer cb_sin(cb_sin_id);
            const uint32_t cos_base_addr = cb_cos.get_write_ptr();
            const uint32_t sin_base_addr = cb_sin.get_write_ptr();
            for (uint32_t d = 0; d < D_tiles; ++d) {
                volatile tt_l1_ptr uint32_t* c0 = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(cos_base_addr + d * TILE_BYTES);
                volatile tt_l1_ptr uint32_t* c1 = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(cos_base_addr + d * TILE_BYTES + FACE_BYTES);
                volatile tt_l1_ptr uint32_t* s0 = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(sin_base_addr + d * TILE_BYTES);
                volatile tt_l1_ptr uint32_t* s1 = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(sin_base_addr + d * TILE_BYTES + FACE_BYTES);
                for (uint32_t h = 1; h < H; ++h) {
                    const uint32_t row_w = h * 8;
                    for (uint32_t w = 0; w < 8; ++w) {
                        c0[row_w + w] = c0[w];
                        c1[row_w + w] = c1[w];
                        s0[row_w + w] = s0[w];
                        s1[row_w + w] = s1[w];
                    }
                }
            }
            cb_cos.push_back(D_tiles);
            cb_sin.push_back(D_tiles);
        }
    }
}
