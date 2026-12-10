// SPDX-FileCopyrightText: © 2026 Tenstorrent Inc.
// SPDX-License-Identifier: Apache-2.0
//
// Fused head split + q/k RMSNorm + RoPE: reader. A core runs one or more (head, 32-row tile row) units in turn.
// Runtime args: qkv_addr, cos_addr, sin_addr, n_units, then per unit: src_tile0 (first qkv tile of the unit),
// rope_tile0, mode, w_addr (q or k norm weight)
//   mode 0 = q head, 1 = k head (norm + RoPE: also read weight / cos / sin), 2 = v head (copy only)
#include "api/dataflow/dataflow_api.h"
#include "api/tensor/tensor_accessor.h"

void kernel_main() {
    constexpr uint32_t Ht = get_compile_time_arg_val(0);  // tiles per head row (head_dim / 32)
    constexpr auto ta_x = TensorAccessorArgs<1>();
    constexpr auto ta_w = TensorAccessorArgs<ta_x.next_compile_time_args_offset()>();
    constexpr auto ta_cos = TensorAccessorArgs<ta_w.next_compile_time_args_offset()>();
    constexpr auto ta_sin = TensorAccessorArgs<ta_cos.next_compile_time_args_offset()>();

    const uint32_t x_addr = get_arg_val<uint32_t>(0);
    const uint32_t cos_addr = get_arg_val<uint32_t>(1);
    const uint32_t sin_addr = get_arg_val<uint32_t>(2);
    const uint32_t n_units = get_arg_val<uint32_t>(3);

    constexpr uint32_t cb_x = 0, cb_w = 1, cb_cos = 2, cb_sin = 3, cb_scaler = 4;
    const uint32_t tb = get_tile_size(cb_x);
    const auto acc_x = TensorAccessor(ta_x, x_addr, tb);
    bool scaler_done = false;  // compute never pops the scaler: push it once
    for (uint32_t u = 0; u < n_units; ++u) {
        const uint32_t src_tile0 = get_arg_val<uint32_t>(4 + 4 * u);
        const uint32_t rope_tile0 = get_arg_val<uint32_t>(5 + 4 * u);
        const uint32_t mode = get_arg_val<uint32_t>(6 + 4 * u);
        const uint32_t w_addr = get_arg_val<uint32_t>(7 + 4 * u);

        cb_reserve_back(cb_x, Ht);
        uint32_t p = get_write_ptr(cb_x);
        for (uint32_t j = 0; j < Ht; ++j) {
            noc_async_read_page(src_tile0 + j, acc_x, p + j * tb);
        }
        noc_async_read_barrier();
        cb_push_back(cb_x, Ht);  // the squares start while the weight / cos / sin reads are in flight
        if (mode < 2) {
            const auto acc_w = TensorAccessor(ta_w, w_addr, tb);
            const auto acc_cos = TensorAccessor(ta_cos, cos_addr, tb);
            const auto acc_sin = TensorAccessor(ta_sin, sin_addr, tb);
            cb_reserve_back(cb_w, Ht);
            cb_reserve_back(cb_cos, Ht);
            cb_reserve_back(cb_sin, Ht);
            const uint32_t pw = get_write_ptr(cb_w), pc = get_write_ptr(cb_cos), ps = get_write_ptr(cb_sin);
            for (uint32_t j = 0; j < Ht; ++j) {
                noc_async_read_page(j, acc_w, pw + j * tb);
                noc_async_read_page(rope_tile0 + j, acc_cos, pc + j * tb);
                noc_async_read_page(rope_tile0 + j, acc_sin, ps + j * tb);
            }
            // ones tile for the row-sum reduce (bf16 1.0 = 0x3f80), filled while the reads are in flight
            if (!scaler_done) {
                cb_reserve_back(cb_scaler, 1);
                volatile tt_l1_ptr uint32_t* s32 =
                    reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_write_ptr(cb_scaler));
                for (uint32_t i = 0; i < 512; ++i) {
                    s32[i] = 0x3f803f80u;
                }
                cb_push_back(cb_scaler, 1);
                scaler_done = true;
            }
            noc_async_read_barrier();
            cb_push_back(cb_w, Ht);
            cb_push_back(cb_cos, Ht);
            cb_push_back(cb_sin, Ht);
        }
    }
}
