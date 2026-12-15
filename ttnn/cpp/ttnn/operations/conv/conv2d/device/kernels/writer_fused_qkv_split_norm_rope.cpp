// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

// Fused QKV Split + QK RMSNorm + Interleaved Llama RoPE Writer (v4 - Overlapped V Prefetch + Single-Flush Writes!):
// Overlaps V[u+1] DRAM read on NOC1 with V[u]+QR[u]+KR[u] DRAM writes and TRISC compute,
// and flushes writes ONCE per unit instead of 3 times!

#include <stdint.h>
#include "api/dataflow/dataflow_api.h"
#include "api/dataflow/noc.h"
#include "api/dataflow/circular_buffer.h"
#include "api/core_local_mem.h"
#include "api/tensor/noc_traits.h"

void kernel_main() {
    Noc noc;

    const uint32_t qr_addr = get_arg_val<uint32_t>(0);
    const uint32_t kr_addr = get_arg_val<uint32_t>(1);
    const uint32_t v_addr = get_arg_val<uint32_t>(2);
    const uint32_t qkv_addr = get_arg_val<uint32_t>(3);
    const uint32_t start_unit = get_arg_val<uint32_t>(4);
    const uint32_t num_units = get_arg_val<uint32_t>(5);

    constexpr uint32_t B = get_compile_time_arg_val(0);
    constexpr uint32_t H = get_compile_time_arg_val(1);
    constexpr uint32_t Ht = get_compile_time_arg_val(2);
    constexpr uint32_t hd_t = get_compile_time_arg_val(3);
    constexpr uint32_t BYPASS_V = get_compile_time_arg_val(4);
    constexpr uint32_t SPLIT_QK_MODE = get_compile_time_arg_val(5);
    constexpr uint32_t Wt_q = H * hd_t;
    constexpr uint32_t Wt_tot = 3 * Wt_q;
    constexpr uint32_t units_per_ti = B * H;

    constexpr auto qr_args = TensorAccessorArgs<6>();
    constexpr auto kr_args = TensorAccessorArgs<qr_args.next_compile_time_args_offset()>();
    constexpr auto v_args = TensorAccessorArgs<kr_args.next_compile_time_args_offset()>();
    constexpr auto qkv_args = TensorAccessorArgs<v_args.next_compile_time_args_offset()>();

    constexpr uint32_t cb_id_v_in = tt::CBIndex::c_1;
    constexpr uint32_t cb_id_v_out = (BYPASS_V == 1) ? tt::CBIndex::c_1 : tt::CBIndex::c_18;
    constexpr uint32_t cb_id_qr = tt::CBIndex::c_16;
    constexpr uint32_t cb_id_kr = tt::CBIndex::c_17;

    const uint32_t in_tile_bytes = get_tile_size(cb_id_v_in);
    const uint32_t out_tile_bytes = get_tile_size(cb_id_qr);

    const auto s_qr = TensorAccessor(qr_args, qr_addr);
    const auto s_kr = TensorAccessor(kr_args, kr_addr);
    const auto s_v = TensorAccessor(v_args, v_addr);
    const auto s_qkv = TensorAccessor(qkv_args, qkv_addr);

    CircularBuffer cb_v_in(cb_id_v_in);
    CircularBuffer cb_v_out(cb_id_v_out);
    CircularBuffer cb_qr(cb_id_qr);
    CircularBuffer cb_kr(cb_id_kr);

    auto issue_aux_read = [&](uint32_t uid) {
        const uint32_t ti = uid / units_per_ti;
        const uint32_t rem = uid - ti * units_per_ti;
        const uint32_t b = rem / H;
        const uint32_t h = rem - b * H;
        const uint32_t src_base =
            (SPLIT_QK_MODE == 1) ? (((b * H + h) * Ht + ti) * hd_t) : ((b * Ht + ti) * Wt_tot + 2 * Wt_q + h * hd_t);
        cb_v_in.reserve_back(hd_t);
        uint32_t v_l1 = cb_v_in.get_write_ptr();
        for (uint32_t c = 0; c < hd_t; ++c) {
            noc.async_read(
                s_qkv, CoreLocalMem<uint32_t>(v_l1 + c * in_tile_bytes), in_tile_bytes, {.page_id = src_base + c}, {});
        }
    };

    if (num_units > 0) {
        issue_aux_read(start_unit);
        noc.async_read_barrier();
        cb_v_in.push_back(hd_t);
    }

    bool prev_out_unpopped = false;

    for (uint32_t u = 0; u < num_units; ++u) {
        const uint32_t uid = start_unit + u;
        const uint32_t ti = uid / units_per_ti;
        const uint32_t rem = uid - ti * units_per_ti;
        const uint32_t b = rem / H;
        const uint32_t h = rem - b * H;
        const uint32_t out_base = ((b * H + h) * Ht + ti) * hd_t;

        // Overlap prefetch of K[u+1] (split-QK) or V[u+1] (legacy) on NOC1 with writes & TRISC compute!
        if (u + 1 < num_units) {
            issue_aux_read(uid + 1);
        }

        if constexpr (SPLIT_QK_MODE == 1) {
            // Wait for QR[u] to arrive BEFORE flushing u-1's writes -> 100% overlap with TRISC[u]!
            cb_qr.wait_front((prev_out_unpopped ? 2u : 1u) * hd_t);
            if (prev_out_unpopped) {
                noc.async_writes_flushed();
                cb_qr.pop_front(hd_t);
                cb_kr.pop_front(hd_t);
                prev_out_unpopped = false;
            }
            uint32_t qr_l1 = cb_qr.get_read_ptr();
            for (uint32_t c = 0; c < hd_t; ++c) {
                noc.async_write(
                    CoreLocalMem<uint32_t>(qr_l1 + c * out_tile_bytes), s_qr, out_tile_bytes, {}, {.page_id = out_base + c});
            }

            cb_kr.wait_front(hd_t);
            uint32_t kr_l1 = cb_kr.get_read_ptr();
            for (uint32_t c = 0; c < hd_t; ++c) {
                noc.async_write(
                    CoreLocalMem<uint32_t>(kr_l1 + c * out_tile_bytes), s_kr, out_tile_bytes, {}, {.page_id = out_base + c});
            }
            prev_out_unpopped = true;
        } else {
            // Write V[u]
            cb_v_out.wait_front(hd_t);
            uint32_t v_l1 = cb_v_out.get_read_ptr();
            for (uint32_t c = 0; c < hd_t; ++c) {
                noc.async_write(
                    CoreLocalMem<uint32_t>(v_l1 + c * out_tile_bytes), s_v, out_tile_bytes, {}, {.page_id = out_base + c});
            }

            // Write QR[u]
            cb_qr.wait_front(hd_t);
            uint32_t qr_l1 = cb_qr.get_read_ptr();
            for (uint32_t c = 0; c < hd_t; ++c) {
                noc.async_write(
                    CoreLocalMem<uint32_t>(qr_l1 + c * out_tile_bytes), s_qr, out_tile_bytes, {}, {.page_id = out_base + c});
            }

            // Write KR[u]
            cb_kr.wait_front(hd_t);
            uint32_t kr_l1 = cb_kr.get_read_ptr();
            for (uint32_t c = 0; c < hd_t; ++c) {
                noc.async_write(
                    CoreLocalMem<uint32_t>(kr_l1 + c * out_tile_bytes), s_kr, out_tile_bytes, {}, {.page_id = out_base + c});
            }

            noc.async_writes_flushed();
            cb_v_out.pop_front(hd_t);
            cb_qr.pop_front(hd_t);
            cb_kr.pop_front(hd_t);
        }

        if (u + 1 < num_units) {
            noc.async_read_barrier();
            cb_v_in.push_back(hd_t);
        }
    }
    if constexpr (SPLIT_QK_MODE == 1) {
        if (prev_out_unpopped) {
            noc.async_writes_flushed();
            cb_qr.pop_front(hd_t);
            cb_kr.pop_front(hd_t);
        }
    }
    noc.async_write_barrier();
}
