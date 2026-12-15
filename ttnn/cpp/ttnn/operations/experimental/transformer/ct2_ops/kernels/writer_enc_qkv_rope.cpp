// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0
//
// Writer for ct2_enc_qkv_qknorm_rope (unit order u = tt * BH + bh):
// Writes 3-tile Q, K, V strips into [B, H, Tp, 96] L1 TILE outputs.

#include <cstdint>
#include "api/dataflow/dataflow_api.h"

void kernel_main() {
    constexpr uint32_t TT = get_compile_time_arg_val(0);
    constexpr uint32_t BH = get_compile_time_arg_val(1);
    constexpr uint32_t tile_bytes = get_compile_time_arg_val(2);
    constexpr uint32_t SKIP_V     = get_compile_time_arg_val(3);
    constexpr auto q_args = TensorAccessorArgs<4>();
    constexpr auto k_args = TensorAccessorArgs<q_args.next_compile_time_args_offset()>();
    constexpr auto v_args = TensorAccessorArgs<k_args.next_compile_time_args_offset()>();

    const uint32_t q_addr     = get_arg_val<uint32_t>(0);
    const uint32_t k_addr     = get_arg_val<uint32_t>(1);
    const uint32_t v_addr     = get_arg_val<uint32_t>(2);
    const uint32_t start_unit = get_arg_val<uint32_t>(3);
    const uint32_t num_units  = get_arg_val<uint32_t>(4);

    constexpr uint32_t cb_q_out  = tt::CBIndex::c_16;
    constexpr uint32_t cb_k_out  = tt::CBIndex::c_17;
    constexpr uint32_t cb_v_pass = tt::CBIndex::c_18;
    constexpr uint32_t WT_H = 3;

    const auto q_acc = TensorAccessor(q_args, q_addr, tile_bytes);
    const auto k_acc = TensorAccessor(k_args, k_addr, tile_bytes);
    const auto v_acc = TensorAccessor(v_args, v_addr, tile_bytes);

    for (uint32_t i = 0; i < num_units; ++i) {
        const uint32_t u = start_unit + i;
        const uint32_t tt = u / BH;
        const uint32_t bh = u % BH;
        const uint32_t out_base = (bh * TT + tt) * WT_H;

        if constexpr (SKIP_V == 0) {
            cb_wait_front(cb_v_pass, WT_H);
            uint32_t vl = get_read_ptr(cb_v_pass);
            for (uint32_t k = 0; k < WT_H; ++k) {
                noc_async_write_page(out_base + k, v_acc, vl + k * tile_bytes);
            }
        }

        cb_wait_front(cb_q_out, WT_H);
        uint32_t ql = get_read_ptr(cb_q_out);
        for (uint32_t k = 0; k < WT_H; ++k) {
            noc_async_write_page(out_base + k, q_acc, ql + k * tile_bytes);
        }

        cb_wait_front(cb_k_out, WT_H);
        uint32_t kl = get_read_ptr(cb_k_out);
        for (uint32_t k = 0; k < WT_H; ++k) {
            noc_async_write_page(out_base + k, k_acc, kl + k * tile_bytes);
        }

        noc_async_writes_flushed();
        if constexpr (SKIP_V == 0) {
            cb_pop_front(cb_v_pass, WT_H);
        }
        cb_pop_front(cb_q_out, WT_H);
        cb_pop_front(cb_k_out, WT_H);
    }
    noc_async_write_barrier();
}
