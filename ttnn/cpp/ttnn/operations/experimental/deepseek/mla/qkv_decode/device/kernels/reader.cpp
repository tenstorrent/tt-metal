// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

// Reads x (one row = k_tiles 1x32 tiles) and this core's phase-1 weight columns; then its phase-2 inputs (w_q_b
// columns, RoPE tables, kv_gamma tiles). Once every phase-1 column has landed in `row` (the `arrived` semaphore
// reaches n1), lays the row's q_a / kv tiles out as 32x32 tiles for compute: row 0 of each is the data (its two
// 32 B halves at the first row of faces 0 and 1); the other rows are never read by anything downstream.

#include <cstdint>

#include "api/dataflow/dataflow_api.h"
#include "api/dataflow/circular_buffer.h"

namespace {
constexpr uint32_t CB_X = 0, CB_W1 = 1, CB_ROW = 3, CB_QA = 4, CB_WQB = 5, CB_CS = 12, CB_TRANS = 13, CB_KV = 15,
                   CB_GAMMA = 16;

// 1x32 bf16 tile (64 B: 32 B of face 0's row 0, then 32 B of face 1's) -> row 0 of a 32x32 bf16 tile.
FORCE_INLINE void row_tile_to_full(uint32_t src, uint32_t dst) {
    constexpr uint32_t kFaceBytes = 16 * 16 * 2;
    auto* s = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(src);
    auto* d0 = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(dst);
    auto* d1 = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(dst + kFaceBytes);
#pragma GCC unroll 8
    for (uint32_t w = 0; w < 8; ++w) {
        d0[w] = s[w];
        d1[w] = s[8 + w];
    }
}
}  // namespace

void kernel_main() {
    constexpr uint32_t k_tiles = get_named_compile_time_arg_val("k_tiles");
    constexpr uint32_t n1 = get_named_compile_time_arg_val("n1");
    constexpr uint32_t q_lora_t = get_named_compile_time_arg_val("q_lora_t");
    constexpr uint32_t kv_lora_t = get_named_compile_time_arg_val("kv_lora_t");
    constexpr uint32_t rope_t = get_named_compile_time_arg_val("rope_t");
    constexpr uint32_t kv_t = get_named_compile_time_arg_val("kv_t");
    constexpr uint32_t t_q = get_named_compile_time_arg_val("t_q");
    constexpr uint32_t q_tiles = get_named_compile_time_arg_val("q_tiles");
    constexpr uint32_t max_p1 = get_named_compile_time_arg_val("max_p1");
    constexpr uint32_t max_kv = get_named_compile_time_arg_val("max_kv");
    constexpr uint32_t arrived_sem = get_named_compile_time_arg_val("arrived_sem");

    constexpr auto x_args = TensorAccessorArgs<0>();
    constexpr auto w1_args = TensorAccessorArgs<x_args.next_compile_time_args_offset()>();
    constexpr auto wqb_args = TensorAccessorArgs<w1_args.next_compile_time_args_offset()>();
    constexpr auto gamma_args = TensorAccessorArgs<wqb_args.next_compile_time_args_offset()>();
    constexpr auto cos_args = TensorAccessorArgs<gamma_args.next_compile_time_args_offset()>();
    constexpr auto sin_args = TensorAccessorArgs<cos_args.next_compile_time_args_offset()>();
    constexpr auto trans_args = TensorAccessorArgs<sin_args.next_compile_time_args_offset()>();

    uint32_t arg = 0;
    const uint32_t num_p1 = get_arg_val<uint32_t>(arg++);
    uint32_t p1[max_p1];
    for (uint32_t s = 0; s < max_p1; ++s) {
        p1[s] = get_arg_val<uint32_t>(arg++);
    }
    const uint32_t num_q = get_arg_val<uint32_t>(arg++);
    const uint32_t q_first = get_arg_val<uint32_t>(arg++);
    const uint32_t num_kv = get_arg_val<uint32_t>(arg++);
    uint32_t kv[max_kv];
    for (uint32_t s = 0; s < max_kv; ++s) {
        kv[s] = get_arg_val<uint32_t>(arg++);
    }
    const uint32_t x_addr = get_arg_val<uint32_t>(arg++);
    const uint32_t w1_addr = get_arg_val<uint32_t>(arg++);
    const uint32_t wqb_addr = get_arg_val<uint32_t>(arg++);
    const uint32_t gamma_addr = get_arg_val<uint32_t>(arg++);
    const uint32_t cos_addr = get_arg_val<uint32_t>(arg++);
    const uint32_t sin_addr = get_arg_val<uint32_t>(arg++);
    const uint32_t trans_addr = get_arg_val<uint32_t>(arg++);

    const auto x = TensorAccessor(x_args, x_addr);
    const auto w1 = TensorAccessor(w1_args, w1_addr);
    const auto wqb = TensorAccessor(wqb_args, wqb_addr);
    const auto gamma = TensorAccessor(gamma_args, gamma_addr);
    const auto cos_t = TensorAccessor(cos_args, cos_addr);
    const auto sin_t = TensorAccessor(sin_args, sin_addr);
    const auto trans = TensorAccessor(trans_args, trans_addr);

    CircularBuffer cb_x(CB_X), cb_w1(CB_W1), cb_qa(CB_QA), cb_wqb(CB_WQB), cb_cs(CB_CS), cb_trans(CB_TRANS),
        cb_kv(CB_KV), cb_gamma(CB_GAMMA), cb_row(CB_ROW);

    // ---- phase 1: x and this core's [K, 32] weight columns ----
    if (num_p1 > 0) {
        cb_x.reserve_back(k_tiles);
        noc_async_read_page(0, x, cb_x.get_write_ptr());
        const uint32_t w_tile_bytes = get_tile_size(CB_W1);
        for (uint32_t s = 0; s < num_p1; ++s) {
            cb_w1.reserve_back(k_tiles);
            uint32_t dst = cb_w1.get_write_ptr();
            for (uint32_t k = 0; k < k_tiles; ++k) {
                noc_async_read_page(k * n1 + p1[s], w1, dst);
                dst += w_tile_bytes;
            }
            noc_async_read_barrier();
            if (s == 0) {
                cb_x.push_back(k_tiles);
            }
            cb_w1.push_back(k_tiles);
        }
    }

    // ---- phase 2 inputs, streamed while phase 1 runs ----
    if (num_q > 0) {
        const uint32_t tile_bytes = get_tile_size(CB_WQB);
        cb_wqb.reserve_back(q_lora_t * t_q);
        uint32_t dst = cb_wqb.get_write_ptr();
        for (uint32_t k = 0; k < q_lora_t; ++k) {
            for (uint32_t j = 0; j < t_q; ++j) {
                if (j < num_q) {
                    noc_async_read_page(k * q_tiles + q_first + j, wqb, dst);
                }
                dst += tile_bytes;
            }
        }
    }
    uint32_t num_latent = 0;
    for (uint32_t s = 0; s < num_kv; ++s) {
        num_latent += kv[s] < kv_lora_t ? 1u : 0u;
    }
    if (num_latent > 0) {
        const uint32_t tile_bytes = get_tile_size(CB_GAMMA);
        cb_gamma.reserve_back(num_latent);
        uint32_t dst = cb_gamma.get_write_ptr();
        for (uint32_t s = 0; s < num_kv; ++s) {
            if (kv[s] < kv_lora_t) {
                noc_async_read_page(kv[s], gamma, dst);
                dst += tile_bytes;
            }
        }
    }
    const bool phase2 = num_q > 0 || num_kv > 0;
    if (phase2) {
        const uint32_t tile_bytes = get_tile_size(CB_CS);
        cb_cs.reserve_back(2 * rope_t);
        uint32_t dst = cb_cs.get_write_ptr();
        for (uint32_t r = 0; r < rope_t; ++r) {
            noc_async_read_page(r, cos_t, dst + r * tile_bytes);
            noc_async_read_page(r, sin_t, dst + (rope_t + r) * tile_bytes);
        }
        cb_trans.reserve_back(1);
        noc_async_read_page(0, trans, cb_trans.get_write_ptr());
    }
    noc_async_read_barrier();
    if (num_q > 0) {
        cb_wqb.push_back(q_lora_t * t_q);
    }
    if (num_latent > 0) {
        cb_gamma.push_back(num_latent);
    }
    if (phase2) {
        cb_cs.push_back(2 * rope_t);
        cb_trans.push_back(1);
    }
    if (!phase2) {
        return;
    }

    // ---- the gathered row ----
    auto* arrived = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_semaphore(arrived_sem));
    noc_semaphore_wait(arrived, n1);
    invalidate_l1_cache();
    const uint32_t row = cb_row.get_write_ptr();
    constexpr uint32_t kRowTileBytes = 64;
    const uint32_t full_tile_bytes = get_tile_size(CB_QA);
    if (num_q > 0) {
        cb_qa.reserve_back(q_lora_t);
        const uint32_t dst = cb_qa.get_write_ptr();
        for (uint32_t t = 0; t < q_lora_t; ++t) {
            row_tile_to_full(row + t * kRowTileBytes, dst + t * full_tile_bytes);
        }
        cb_qa.push_back(q_lora_t);
    }
    if (num_kv > 0) {
        cb_kv.reserve_back(kv_t);
        const uint32_t dst = cb_kv.get_write_ptr();
        for (uint32_t v = 0; v < kv_t; ++v) {
            row_tile_to_full(row + (q_lora_t + v) * kRowTileBytes, dst + v * full_tile_bytes);
        }
        cb_kv.push_back(kv_t);
    }
}
