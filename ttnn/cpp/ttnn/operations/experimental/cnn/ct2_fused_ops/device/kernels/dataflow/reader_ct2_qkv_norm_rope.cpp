// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#include <cstdint>
#include "api/dataflow/dataflow_api.h"
#include "api/dataflow/noc.h"
#include "api/dataflow/circular_buffer.h"
#include "api/tensor/noc_traits.h"

constexpr uint32_t TILE_BYTES = 2048;

void kernel_main() {
    const uint32_t qkv_addr = get_arg_val<uint32_t>(0);
    const uint32_t qnw_addr = get_arg_val<uint32_t>(1);
    const uint32_t knw_addr = get_arg_val<uint32_t>(2);
    const uint32_t cos_addr = get_arg_val<uint32_t>(3);
    const uint32_t sin_addr = get_arg_val<uint32_t>(4);
    const uint32_t tmat_addr = get_arg_val<uint32_t>(5);
    const uint32_t unit_start = get_arg_val<uint32_t>(6);
    const uint32_t unit_count = get_arg_val<uint32_t>(7);
    const uint32_t scaler_bf16_packed = get_arg_val<uint32_t>(8);
    const uint32_t eps_bf16_u32 = get_arg_val<uint32_t>(9);

    constexpr uint32_t cb_q_id = get_compile_time_arg_val(0);
    constexpr uint32_t cb_k_id = get_compile_time_arg_val(1);
    constexpr uint32_t cb_v_id = get_compile_time_arg_val(2);
    constexpr uint32_t cb_qnw_id = get_compile_time_arg_val(3);
    constexpr uint32_t cb_knw_id = get_compile_time_arg_val(4);
    constexpr uint32_t cb_cos_id = get_compile_time_arg_val(5);
    constexpr uint32_t cb_sin_id = get_compile_time_arg_val(6);
    constexpr uint32_t cb_tmat_id = get_compile_time_arg_val(7);
    constexpr uint32_t cb_scaler_id = get_compile_time_arg_val(8);
    constexpr uint32_t cb_eps_id = get_compile_time_arg_val(9);
    constexpr uint32_t B = get_compile_time_arg_val(10);
    constexpr uint32_t H = get_compile_time_arg_val(11);
    constexpr uint32_t T_tiles = get_compile_time_arg_val(12);
    constexpr uint32_t D_tiles = get_compile_time_arg_val(13);
    constexpr uint32_t max_chunk = get_compile_time_arg_val(14);
    constexpr uint32_t QKV_TILE_BYTES = get_compile_time_arg_val(15);
    constexpr uint32_t cs_cb_tiles = get_compile_time_arg_val(16);
    constexpr uint32_t v_passthrough = get_compile_time_arg_val(17);

    constexpr auto qkv_args = TensorAccessorArgs<18>();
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

    CircularBuffer cb_q(cb_q_id);
    CircularBuffer cb_k(cb_k_id);
    CircularBuffer cb_v(cb_v_id);
    CircularBuffer cb_qnw(cb_qnw_id);
    CircularBuffer cb_knw(cb_knw_id);
    CircularBuffer cb_cos(cb_cos_id);
    CircularBuffer cb_sin(cb_sin_id);
    CircularBuffer cb_tmat(cb_tmat_id);
    CircularBuffer cb_scaler(cb_scaler_id);
    CircularBuffer cb_eps(cb_eps_id);

    // 1. Generate scaler (1/hd) and eps tiles (unrolled 8x)
    cb_scaler.reserve_back(1);
    {
        volatile tt_l1_ptr uint32_t* p = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(cb_scaler.get_write_ptr());
        for (uint32_t i = 0; i < 512; i += 8) {
            p[i + 0] = scaler_bf16_packed;
            p[i + 1] = scaler_bf16_packed;
            p[i + 2] = scaler_bf16_packed;
            p[i + 3] = scaler_bf16_packed;
            p[i + 4] = scaler_bf16_packed;
            p[i + 5] = scaler_bf16_packed;
            p[i + 6] = scaler_bf16_packed;
            p[i + 7] = scaler_bf16_packed;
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

    constexpr uint32_t H_D_tiles = H * D_tiles;
    constexpr uint32_t W_qkv = 3 * H_D_tiles;
    constexpr uint32_t BH = B * H;

    const uint32_t tr_first = unit_start / BH;
    const uint32_t tr_last = (unit_count > 0) ? ((unit_start + unit_count - 1) / BH) : tr_first;

    bool weights_loaded = false;
    for (uint32_t c0 = 0; c0 < unit_count; c0 += max_chunk) {
        const uint32_t cn = (unit_count - c0 < max_chunk) ? (unit_count - c0) : max_chunk;
        const uint32_t qk_tiles = cn * D_tiles;

        // 1. Load Q burst first so Compute starts Q Stages 1..4 ASAP! (unit order: tr, b, h)
        cb_q.reserve_back(qk_tiles);
        for (uint32_t i = 0; i < cn; ++i) {
            const uint32_t u = unit_start + c0 + i;
            const uint32_t tr = u / BH;
            const uint32_t rem = u % BH;
            const uint32_t b = rem / H;
            const uint32_t h = rem % H;
            const uint32_t row_base = (b * T_tiles + tr) * W_qkv + h * D_tiles;
            const uint32_t off = i * D_tiles * QKV_TILE_BYTES;
            for (uint32_t d = 0; d < D_tiles; ++d) {
                noc.async_read(sqkv, cb_q, QKV_TILE_BYTES, {.page_id = row_base + d}, {.offset_bytes = off + d * QKV_TILE_BYTES});
            }
        }
        noc.async_read_barrier();
        cb_q.push_back(qk_tiles);

        // 2. Load qn_w, kn_w, trans_mat, and ONLY [tr_first..tr_last] cos/sin (1-2 tr values vs 14 -> 12.5x less DRAM!)
        if (!weights_loaded) {
            cb_qnw.reserve_back(D_tiles);
            cb_knw.reserve_back(D_tiles);
            cb_tmat.reserve_back(1);
            cb_cos.reserve_back(cs_cb_tiles);
            cb_sin.reserve_back(cs_cb_tiles);
            for (uint32_t d = 0; d < D_tiles; ++d) {
                noc.async_read(sqnw, cb_qnw, TILE_BYTES, {.page_id = d}, {.offset_bytes = d * TILE_BYTES});
                noc.async_read(sknw, cb_knw, TILE_BYTES, {.page_id = d}, {.offset_bytes = d * TILE_BYTES});
            }
            noc.async_read(stmat, cb_tmat, TILE_BYTES, {.page_id = 0}, {.offset_bytes = 0});
            for (uint32_t tr = tr_first; tr <= tr_last; ++tr) {
                const uint32_t src_base = tr * D_tiles;
                const uint32_t dst_base = (tr - tr_first) * D_tiles;
                for (uint32_t d = 0; d < D_tiles; ++d) {
                    noc.async_read(scos, cb_cos, TILE_BYTES, {.page_id = src_base + d}, {.offset_bytes = (dst_base + d) * TILE_BYTES});
                    noc.async_read(ssin, cb_sin, TILE_BYTES, {.page_id = src_base + d}, {.offset_bytes = (dst_base + d) * TILE_BYTES});
                }
            }
            noc.async_read_barrier();
            cb_qnw.push_back(D_tiles);
            cb_knw.push_back(D_tiles);
            cb_tmat.push_back(1);
            cb_cos.push_back(cs_cb_tiles);
            cb_sin.push_back(cs_cb_tiles);
            weights_loaded = true;
        }

        // 3. Load K burst while Compute runs Q Stages 5..7!
        cb_k.reserve_back(qk_tiles);
        for (uint32_t i = 0; i < cn; ++i) {
            const uint32_t u = unit_start + c0 + i;
            const uint32_t tr = u / BH;
            const uint32_t rem = u % BH;
            const uint32_t b = rem / H;
            const uint32_t h = rem % H;
            const uint32_t row_base = (b * T_tiles + tr) * W_qkv + h * D_tiles + H_D_tiles;
            const uint32_t off = i * D_tiles * QKV_TILE_BYTES;
            for (uint32_t d = 0; d < D_tiles; ++d) {
                noc.async_read(sqkv, cb_k, QKV_TILE_BYTES, {.page_id = row_base + d}, {.offset_bytes = off + d * QKV_TILE_BYTES});
            }
        }
        noc.async_read_barrier();
        cb_k.push_back(qk_tiles);

        // 4. Only read V on BRISC when Compute must typecast BF16->BFP8; in passthrough mode NCRISC copies V on NoC 1!
        if constexpr (v_passthrough == 0) {
            for (uint32_t i = 0; i < cn; i += 2) {
                const uint32_t nu2 = (cn - i >= 2) ? 2 : 1;
                const uint32_t nt = nu2 * D_tiles;
                cb_v.reserve_back(nt);
                for (uint32_t k = 0; k < nu2; ++k) {
                    const uint32_t u = unit_start + c0 + i + k;
                    const uint32_t tr = u / BH;
                    const uint32_t rem = u % BH;
                    const uint32_t b = rem / H;
                    const uint32_t h = rem % H;
                    const uint32_t row_base = (b * T_tiles + tr) * W_qkv + h * D_tiles + 2 * H_D_tiles;
                    const uint32_t off = k * D_tiles * QKV_TILE_BYTES;
                    for (uint32_t d = 0; d < D_tiles; ++d) {
                        noc.async_read(sqkv, cb_v, QKV_TILE_BYTES, {.page_id = row_base + d}, {.offset_bytes = off + d * QKV_TILE_BYTES});
                    }
                }
                noc.async_read_barrier();
                cb_v.push_back(nt);
            }
        }
    }
}
