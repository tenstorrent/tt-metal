// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

// Fused QKV Split + QK RMSNorm + Interleaved Llama RoPE Reader (v4 - Batched Q+K Burst!):
// Reads Q and K together (2*hd_t tiles) in ONE DRAM burst per barrier (halving read barriers!),
// while NCRISC reads V on NOC1 in parallel!

#include <stdint.h>
#include "api/dataflow/dataflow_api.h"
#include "api/dataflow/noc.h"
#include "api/dataflow/circular_buffer.h"
#include "api/core_local_mem.h"
#include "api/tensor/noc_traits.h"

void kernel_main() {
    Noc noc;

    const uint32_t qkv_addr = get_arg_val<uint32_t>(0);
    const uint32_t qn_addr = get_arg_val<uint32_t>(1);
    const uint32_t kn_addr = get_arg_val<uint32_t>(2);
    const uint32_t cos_addr = get_arg_val<uint32_t>(3);
    const uint32_t sin_addr = get_arg_val<uint32_t>(4);
    const uint32_t trans_addr = get_arg_val<uint32_t>(5);
    const uint32_t start_unit = get_arg_val<uint32_t>(6);
    const uint32_t num_units = get_arg_val<uint32_t>(7);

    constexpr uint32_t B = get_compile_time_arg_val(0);
    constexpr uint32_t H = get_compile_time_arg_val(1);
    constexpr uint32_t Ht = get_compile_time_arg_val(2);
    constexpr uint32_t hd_t = get_compile_time_arg_val(3);
    constexpr uint32_t SPLIT_QK_MODE = get_compile_time_arg_val(4);
    constexpr uint32_t Wt_q = H * hd_t;
    constexpr uint32_t Wt_tot = 3 * Wt_q;
    constexpr uint32_t units_per_ti = B * H;

    constexpr auto qkv_args = TensorAccessorArgs<5>();
    constexpr auto qn_args = TensorAccessorArgs<qkv_args.next_compile_time_args_offset()>();
    constexpr auto kn_args = TensorAccessorArgs<qn_args.next_compile_time_args_offset()>();
    constexpr auto cos_args = TensorAccessorArgs<kn_args.next_compile_time_args_offset()>();
    constexpr auto sin_args = TensorAccessorArgs<cos_args.next_compile_time_args_offset()>();
    constexpr auto trans_args = TensorAccessorArgs<sin_args.next_compile_time_args_offset()>();

    constexpr uint32_t cb_id_x = tt::CBIndex::c_0;      // 4*hd_t tiles (2 units of Q+K!)
    constexpr uint32_t cb_id_qn = tt::CBIndex::c_2;     // hd_t tiles (BF16)
    constexpr uint32_t cb_id_kn = tt::CBIndex::c_3;     // hd_t tiles (BF16)
    constexpr uint32_t cb_id_cos = tt::CBIndex::c_4;    // 2*hd_t tiles (BF16, cached per ti)
    constexpr uint32_t cb_id_sin = tt::CBIndex::c_5;    // 2*hd_t tiles (BF16, cached per ti)
    constexpr uint32_t cb_id_trans = tt::CBIndex::c_6;  // 1 tile (BF16)
    constexpr uint32_t cb_id_ones = tt::CBIndex::c_7;   // 1 tile (BF16 1.0f)

    const uint32_t in_tile_bytes = get_tile_size(cb_id_x);
    const uint32_t bf16_tile_bytes = get_tile_size(cb_id_qn);

    const auto s_qkv = TensorAccessor(qkv_args, qkv_addr);
    const auto s_qn = TensorAccessor(qn_args, qn_addr);
    const auto s_kn = TensorAccessor(kn_args, kn_addr);
    const auto s_cos = TensorAccessor(cos_args, cos_addr);
    const auto s_sin = TensorAccessor(sin_args, sin_addr);
    const auto s_trans = TensorAccessor(trans_args, trans_addr);

    CircularBuffer cb_x(cb_id_x);
    CircularBuffer cb_qn(cb_id_qn);
    CircularBuffer cb_kn(cb_id_kn);
    CircularBuffer cb_cos(cb_id_cos);
    CircularBuffer cb_sin(cb_id_sin);
    CircularBuffer cb_trans(cb_id_trans);
    CircularBuffer cb_ones(cb_id_ones);

    cb_qn.reserve_back(hd_t);
    cb_kn.reserve_back(hd_t);
    cb_trans.reserve_back(1);
    cb_ones.reserve_back(1);

    uint32_t qn_l1 = cb_qn.get_write_ptr();
    uint32_t kn_l1 = cb_kn.get_write_ptr();
    for (uint32_t c = 0; c < hd_t; ++c) {
        noc.async_read(s_qn, CoreLocalMem<uint32_t>(qn_l1 + c * bf16_tile_bytes), bf16_tile_bytes, {.page_id = c}, {});
        noc.async_read(s_kn, CoreLocalMem<uint32_t>(kn_l1 + c * bf16_tile_bytes), bf16_tile_bytes, {.page_id = c}, {});
    }
    noc.async_read(s_trans, CoreLocalMem<uint32_t>(cb_trans.get_write_ptr()), bf16_tile_bytes, {.page_id = 0}, {});

    uint32_t* ones_u32 = reinterpret_cast<uint32_t*>(cb_ones.get_write_ptr());
    for (uint32_t k = 0; k < 512; ++k) {
        ones_u32[k] = 0x3F803F80u;
    }

    noc.async_read_barrier();
    cb_qn.push_back(hd_t);
    cb_kn.push_back(hd_t);
    cb_trans.push_back(1);
    cb_ones.push_back(1);

    uint32_t prev_ti = 0xFFFFFFFFu;

    for (uint32_t u = 0; u < num_units; ++u) {
        const uint32_t uid = start_unit + u;
        const uint32_t ti = uid / units_per_ti;
        const uint32_t rem = uid - ti * units_per_ti;
        const uint32_t b = rem / H;
        const uint32_t h = rem - b * H;

        const bool new_ti = (ti != prev_ti);
        if (new_ti) {
            cb_cos.reserve_back(hd_t);
            cb_sin.reserve_back(hd_t);
            uint32_t cos_l1 = cb_cos.get_write_ptr();
            uint32_t sin_l1 = cb_sin.get_write_ptr();
            const uint32_t cs_base = ti * hd_t;
            for (uint32_t c = 0; c < hd_t; ++c) {
                noc.async_read(
                    s_cos,
                    CoreLocalMem<uint32_t>(cos_l1 + c * bf16_tile_bytes),
                    bf16_tile_bytes,
                    {.page_id = cs_base + c},
                    {});
                noc.async_read(
                    s_sin,
                    CoreLocalMem<uint32_t>(sin_l1 + c * bf16_tile_bytes),
                    bf16_tile_bytes,
                    {.page_id = cs_base + c},
                    {});
            }
            prev_ti = ti;
        }

        if constexpr (SPLIT_QK_MODE == 1) {
            const uint32_t q_base = ((b * H + h) * Ht + ti) * hd_t;
            // Read ONLY Q (hd_t tiles) on NOC0 while writer reads K (hd_t tiles) on NOC1 in parallel!
            cb_x.reserve_back(hd_t);
            uint32_t q_l1 = cb_x.get_write_ptr();
            for (uint32_t c = 0; c < hd_t; ++c) {
                noc.async_read(
                    s_qkv, CoreLocalMem<uint32_t>(q_l1 + c * in_tile_bytes), in_tile_bytes, {.page_id = q_base + c}, {});
            }
            noc.async_read_barrier();
            if (new_ti) {
                cb_cos.push_back(hd_t);
                cb_sin.push_back(hd_t);
            }
            cb_x.push_back(hd_t);
        } else {
            const uint32_t row_base = (b * Ht + ti) * Wt_tot;
            const uint32_t q_base = row_base + h * hd_t;
            const uint32_t k_base = row_base + Wt_q + h * hd_t;

            // Read BOTH Q and K (2*hd_t tiles) in ONE burst with ONE barrier!
            cb_x.reserve_back(2 * hd_t);
            uint32_t q_l1 = cb_x.get_write_ptr();
            uint32_t k_l1 = q_l1 + hd_t * in_tile_bytes;
            for (uint32_t c = 0; c < hd_t; ++c) {
                noc.async_read(
                    s_qkv, CoreLocalMem<uint32_t>(q_l1 + c * in_tile_bytes), in_tile_bytes, {.page_id = q_base + c}, {});
                noc.async_read(
                    s_qkv, CoreLocalMem<uint32_t>(k_l1 + c * in_tile_bytes), in_tile_bytes, {.page_id = k_base + c}, {});
            }
            noc.async_read_barrier();
            if (new_ti) {
                cb_cos.push_back(hd_t);
                cb_sin.push_back(hd_t);
            }
            cb_x.push_back(2 * hd_t);
        }
    }
}
