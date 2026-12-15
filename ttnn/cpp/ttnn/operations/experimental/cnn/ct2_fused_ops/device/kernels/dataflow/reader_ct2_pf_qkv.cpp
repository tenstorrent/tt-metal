// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#include <cstdint>
#include "api/dataflow/dataflow_api.h"
#include "api/dataflow/noc.h"
#include "api/dataflow/circular_buffer.h"
#include "api/tensor/noc_traits.h"

constexpr uint32_t TILE_BYTES = 2048;

// Multi-unit fused decoder prompt-prefill QKV reader (P = 32 = 1 tile tall per sequence, supports B_enc <= 16):
//   u in [0, B*H):               kind = 0 (Q head b=u/H, h=u%H)
//   u in [B*H, B*(H+KV)):        kind = 1 (K head)
//   u in [B*(H+KV), B*(H+2*KV)): kind = 2 (V head)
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

    constexpr uint32_t cb_in_id = get_compile_time_arg_val(0);
    constexpr uint32_t cb_nw_id = get_compile_time_arg_val(1);
    constexpr uint32_t cb_cos_id = get_compile_time_arg_val(2);
    constexpr uint32_t cb_sin_id = get_compile_time_arg_val(3);
    constexpr uint32_t cb_tmat_id = get_compile_time_arg_val(4);
    constexpr uint32_t cb_scaler_id = get_compile_time_arg_val(5);
    constexpr uint32_t cb_eps_id = get_compile_time_arg_val(6);
    constexpr uint32_t B_enc = get_compile_time_arg_val(7);
    constexpr uint32_t H = get_compile_time_arg_val(8);
    constexpr uint32_t KV = get_compile_time_arg_val(9);
    constexpr uint32_t D_tiles = get_compile_time_arg_val(10);
    constexpr uint32_t USE_ROPE = get_compile_time_arg_val(11);

    constexpr auto qkv_args = TensorAccessorArgs<12>();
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

    CircularBuffer cb_in(cb_in_id);
    CircularBuffer cb_nw(cb_nw_id);
    constexpr uint32_t W_tiles = (H + 2 * KV) * D_tiles;
    constexpr uint32_t q_units = B_enc * H;
    constexpr uint32_t kv_units = B_enc * KV;
    bool consts_loaded = false;

    for (uint32_t u = unit_start; u < unit_start + unit_count; ++u) {
        uint32_t kind = 0, b = 0, h = 0;
        if (u < q_units) {
            kind = 0;
            b = u / H;
            h = u % H;
        } else if constexpr (KV > 0) {
            if (u < q_units + kv_units) {
                const uint32_t ku = u - q_units;
                kind = 1;
                b = ku / KV;
                h = ku % KV;
            } else {
                const uint32_t vu = u - q_units - kv_units;
                kind = 2;
                b = vu / KV;
                h = vu % KV;
            }
        }

        uint32_t head_col_offset = h * D_tiles;
        if (kind == 1) {
            head_col_offset = (H + h) * D_tiles;
        } else if (kind == 2) {
            head_col_offset = (H + KV + h) * D_tiles;
        }
        const uint32_t row_base = b * W_tiles + head_col_offset;

        cb_in.reserve_back(D_tiles);
        for (uint32_t d = 0; d < D_tiles; ++d) {
            noc.async_read(sqkv, cb_in, TILE_BYTES, {.page_id = row_base + d}, {.offset_bytes = d * TILE_BYTES});
        }

        if (kind == 2) {
            noc.async_read_barrier();
            cb_in.push_back(D_tiles);
            continue;
        }

        cb_nw.reserve_back(D_tiles);
        if (kind == 0) {
            for (uint32_t d = 0; d < D_tiles; ++d) {
                noc.async_read(sqnw, cb_nw, TILE_BYTES, {.page_id = d}, {.offset_bytes = d * TILE_BYTES});
            }
        } else {
            for (uint32_t d = 0; d < D_tiles; ++d) {
                noc.async_read(sknw, cb_nw, TILE_BYTES, {.page_id = d}, {.offset_bytes = d * TILE_BYTES});
            }
        }

        if (!consts_loaded) {
            if constexpr (USE_ROPE != 0) {
                CircularBuffer cb_cos(cb_cos_id);
                CircularBuffer cb_sin(cb_sin_id);
                CircularBuffer cb_tmat(cb_tmat_id);
                cb_cos.reserve_back(D_tiles);
                cb_sin.reserve_back(D_tiles);
                cb_tmat.reserve_back(1);
                for (uint32_t d = 0; d < D_tiles; ++d) {
                    noc.async_read(scos, cb_cos, TILE_BYTES, {.page_id = d}, {.offset_bytes = d * TILE_BYTES});
                    noc.async_read(ssin, cb_sin, TILE_BYTES, {.page_id = d}, {.offset_bytes = d * TILE_BYTES});
                }
                noc.async_read(stmat, cb_tmat, TILE_BYTES, {.page_id = 0}, {.offset_bytes = 0});
            }
            CircularBuffer cb_scaler(cb_scaler_id);
            CircularBuffer cb_eps(cb_eps_id);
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
        }

        noc.async_read_barrier();
        cb_in.push_back(D_tiles);
        cb_nw.push_back(D_tiles);
        if (!consts_loaded) {
            if constexpr (USE_ROPE != 0) {
                CircularBuffer cb_cos(cb_cos_id);
                CircularBuffer cb_sin(cb_sin_id);
                CircularBuffer cb_tmat(cb_tmat_id);
                cb_cos.push_back(D_tiles);
                cb_sin.push_back(D_tiles);
                cb_tmat.push_back(1);
            }
            consts_loaded = true;
        }
    }
}
