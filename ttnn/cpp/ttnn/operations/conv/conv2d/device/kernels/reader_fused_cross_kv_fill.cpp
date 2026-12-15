// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

// Fused Cross-KV Split + K-RMSNorm + BFP8 Paged Cache Fill Reader:
// Input ckv: [B, 1, Tp, 2*H*hd] TILE (BF16 or BFP8; H=8, hd=128 -> hd_t=4, Wt_k=32, Wt_tot=64).
// Loads k_norm_w (hd_t BF16 tiles) + cb_ones once, then streams (V, K) for each unit (b, h, ti).

#include <stdint.h>
#include "api/dataflow/dataflow_api.h"
#include "api/dataflow/noc.h"
#include "api/dataflow/circular_buffer.h"
#include "api/core_local_mem.h"
#include "api/tensor/noc_traits.h"

void kernel_main() {
    Noc noc;

    const uint32_t ckv_addr = get_arg_val<uint32_t>(0);
    const uint32_t kn_addr = get_arg_val<uint32_t>(1);
    const uint32_t start_unit = get_arg_val<uint32_t>(2);
    const uint32_t num_units = get_arg_val<uint32_t>(3);

    constexpr uint32_t H = get_compile_time_arg_val(0);     // 8
    constexpr uint32_t Ht = get_compile_time_arg_val(1);    // 14
    constexpr uint32_t hd_t = get_compile_time_arg_val(2);  // 4
    constexpr uint32_t Wt_k = H * hd_t;                     // 32
    constexpr uint32_t Wt_tot = 2 * Wt_k;                   // 64
    constexpr uint32_t units_per_b = H * Ht;

    constexpr auto ckv_args = TensorAccessorArgs<3>();
    constexpr auto kn_args = TensorAccessorArgs<ckv_args.next_compile_time_args_offset()>();

    constexpr uint32_t cb_id_k = tt::CBIndex::c_0;     // 2*hd_t tiles (in_df)
    constexpr uint32_t cb_id_v = tt::CBIndex::c_1;     // 2*hd_t tiles (in_df)
    constexpr uint32_t cb_id_kn = tt::CBIndex::c_2;    // hd_t tiles (BF16)
    constexpr uint32_t cb_id_ones = tt::CBIndex::c_3;  // 1 tile (BF16 1.0f)

    const uint32_t in_tile_bytes = get_tile_size(cb_id_k);
    const uint32_t bf16_tile_bytes = get_tile_size(cb_id_kn);

    const auto s_ckv = TensorAccessor(ckv_args, ckv_addr);
    const auto s_kn = TensorAccessor(kn_args, kn_addr);

    CircularBuffer cb_k(cb_id_k);
    CircularBuffer cb_v(cb_id_v);
    CircularBuffer cb_kn(cb_id_kn);
    CircularBuffer cb_ones(cb_id_ones);

    // Load k_norm_w + fill cb_ones once
    cb_kn.reserve_back(hd_t);
    cb_ones.reserve_back(1);
    uint32_t kn_l1 = cb_kn.get_write_ptr();
    for (uint32_t c = 0; c < hd_t; ++c) {
        noc.async_read(s_kn, CoreLocalMem<uint32_t>(kn_l1 + c * bf16_tile_bytes), bf16_tile_bytes, {.page_id = c}, {});
    }
    volatile tt_l1_ptr uint32_t* ones_u32 = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(cb_ones.get_write_ptr());
    for (uint32_t k = 0; k < 512; ++k) {
        ones_u32[k] = 0x3F803F80u;
    }
    noc.async_read_barrier();
    cb_kn.push_back(hd_t);
    cb_ones.push_back(1);

    for (uint32_t u = 0; u < num_units; ++u) {
        const uint32_t uid = start_unit + u;
        const uint32_t b = uid / units_per_b;
        const uint32_t rem = uid - b * units_per_b;
        const uint32_t h = rem / Ht;
        const uint32_t ti = rem - h * Ht;

        const uint32_t row_base = (b * Ht + ti) * Wt_tot;
        const uint32_t k_base = row_base + h * hd_t;
        const uint32_t v_base = row_base + Wt_k + h * hd_t;

        cb_v.reserve_back(hd_t);
        cb_k.reserve_back(hd_t);
        uint32_t v_l1 = cb_v.get_write_ptr();
        uint32_t k_l1 = cb_k.get_write_ptr();
        for (uint32_t c = 0; c < hd_t; ++c) {
            noc.async_read(s_ckv, CoreLocalMem<uint32_t>(v_l1 + c * in_tile_bytes), in_tile_bytes, {.page_id = v_base + c}, {});
            noc.async_read(s_ckv, CoreLocalMem<uint32_t>(k_l1 + c * in_tile_bytes), in_tile_bytes, {.page_id = k_base + c}, {});
        }
        noc.async_read_barrier();
        cb_v.push_back(hd_t);
        cb_k.push_back(hd_t);
    }
}
