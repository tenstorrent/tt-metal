// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0
//
// BRISC (NOC0) dual-role V-prefetcher + output writer for ct2_enc_sdpa_concat:
// - At the start of each bh segment, fetches ALL V[bh, 0..n_k-1, 0..2] on NOC0 concurrently
//   with NCRISC fetching K/Q on NOC1 and TRISC running Step A-D (Q@K^T + softmax)!
// - Then drains cb_out into concatenated [1, 1, B*Tp, H*96] L1 TILE layout (and zeroes padding Q-tiles).

#include <cstdint>
#include "api/dataflow/dataflow_api.h"

FORCE_INLINE void zero_words_fast(uint32_t addr, uint32_t n_u32) {
    uint32_t* p = reinterpret_cast<uint32_t*>(addr);
    #pragma GCC unroll 8
    for (uint32_t i = 0; i < n_u32; ++i) {
        p[i] = 0u;
    }
}

void kernel_main() {
    constexpr uint32_t B              = get_compile_time_arg_val(0);
    constexpr uint32_t H              = get_compile_time_arg_val(1);
    constexpr uint32_t TT             = get_compile_time_arg_val(2);
    constexpr uint32_t V_TILE_BYTES   = get_compile_time_arg_val(3);
    constexpr uint32_t OUT_TILE_BYTES = get_compile_time_arg_val(4);
    constexpr uint32_t TV_PAGE_BYTES  = get_compile_time_arg_val(5);
    constexpr uint32_t V_FROM_QKV     = get_compile_time_arg_val(6);
    constexpr uint32_t Q_BLK          = get_compile_time_arg_val(7);

    constexpr auto v_args   = TensorAccessorArgs<8>();
    constexpr auto out_args = TensorAccessorArgs<v_args.next_compile_time_args_offset()>();
    constexpr auto tv_args  = TensorAccessorArgs<out_args.next_compile_time_args_offset()>();

    const uint32_t v_addr     = get_arg_val<uint32_t>(0);
    const uint32_t out_addr   = get_arg_val<uint32_t>(1);
    const uint32_t tv_addr    = get_arg_val<uint32_t>(2);
    const uint32_t start_unit = get_arg_val<uint32_t>(3);
    const uint32_t num_units  = get_arg_val<uint32_t>(4);

    if (num_units == 0u) {
        return;
    }

    constexpr uint32_t cb_v        = tt::CBIndex::c_2;
    constexpr uint32_t cb_wscratch = tt::CBIndex::c_6;
    constexpr uint32_t cb_zero     = tt::CBIndex::c_7;
    constexpr uint32_t cb_out      = tt::CBIndex::c_16;

    constexpr uint32_t WT_H     = 3u;
    constexpr uint32_t WT_D     = H * WT_H;
    constexpr uint32_t WT_QKV   = 3u * WT_D;
    constexpr uint32_t KV_TILES = TT * WT_H;

    const auto v_acc   = TensorAccessor(v_args,   v_addr,   V_TILE_BYTES);
    const auto out_acc = TensorAccessor(out_args, out_addr, OUT_TILE_BYTES);
    const auto tv_acc  = TensorAccessor(tv_args,  tv_addr,  TV_PAGE_BYTES);

    const uint32_t tv_l1 = get_write_ptr(cb_wscratch);
    noc_async_read(tv_acc.get_noc_addr(0), tv_l1, TV_PAGE_BYTES);

    const uint32_t zero_l1 = get_write_ptr(cb_zero);
    zero_words_fast(zero_l1, OUT_TILE_BYTES >> 2);

    noc_async_read_barrier();
    int32_t tv_arr[16];
    const volatile tt_l1_ptr int32_t* tv_ptr = reinterpret_cast<const volatile tt_l1_ptr int32_t*>(tv_l1);
    for (uint32_t b = 0; b < B; ++b) {
        tv_arr[b] = tv_ptr[b];
    }

    const uint32_t cb_out_base = get_read_ptr(cb_out);
    constexpr uint32_t RING_SLOTS = 2u * Q_BLK;
    uint32_t rd_slot = 0u;  // RING_SLOTS ring in (2*Q_BLK*3)-tile cb_out (each slot = WT_H = 3 tiles)

    const uint32_t end_unit = start_unit + num_units;
    uint32_t u = start_unit;
    while (u < end_unit) {
        const uint32_t bh = u / TT;
        const uint32_t qt_start = u % TT;
        const uint32_t bh_end = (bh + 1u) * TT;
        const uint32_t seg_end_u = (bh_end < end_unit) ? bh_end : end_unit;
        const uint32_t qt_end = seg_end_u - bh * TT;

        const uint32_t b = bh / H;
        const uint32_t h = bh % H;
        const int32_t tv_raw = tv_arr[b];
        uint32_t tv = (tv_raw > 0) ? static_cast<uint32_t>(tv_raw) : 0u;
        if (tv > TT * 32u) {
            tv = TT * 32u;
        }
        const uint32_t n_k = (tv + 31u) >> 5;
        const uint32_t valid_qt_end = (qt_end < n_k) ? qt_end : n_k;

        // 1. Fetch V[bh, 0..n_k-1] on NOC0 concurrently with NCRISC K/Q reads + TRISC Q@K^T/softmax!
        if (qt_start < valid_qt_end) {
            cb_reserve_back(cb_v, KV_TILES);
            const uint32_t v_l1 = get_write_ptr(cb_v);
            const uint32_t v_col_off = 2u * WT_D + h * WT_H;
            const uint32_t v_head_base = bh * KV_TILES;
            for (uint32_t ki = 0; ki < n_k; ++ki) {
                const uint32_t kt = (ki + bh) % n_k;
                const uint32_t v_row = (V_FROM_QKV != 0u)
                    ? ((b * TT + kt) * WT_QKV + v_col_off)
                    : (v_head_base + kt * WT_H);
                const uint32_t vd = v_l1 + kt * WT_H * V_TILE_BYTES;
                for (uint32_t c = 0; c < WT_H; ++c) {
                    noc_async_read_page(v_row + c, v_acc, vd + c * V_TILE_BYTES);
                }
            }
            noc_async_read_barrier();
            cb_push_back(cb_v, KV_TILES);
        }

        // 2. Write valid outputs in Q_BLK-Q-tile batches and direct zeros for padding
        uint32_t pending = 0u;
        for (uint32_t qt = qt_start; qt < qt_end; ++qt) {
            const uint32_t out_base = (b * TT + qt) * WT_D + h * WT_H;
            if (qt < n_k) {
                pending += 1u;
                cb_wait_front(cb_out, pending * WT_H);
                const uint32_t ol = cb_out_base + rd_slot * (WT_H * OUT_TILE_BYTES);
                rd_slot += 1u;
                if (rd_slot == RING_SLOTS) {
                    rd_slot = 0u;
                }
                for (uint32_t c = 0; c < WT_H; ++c) {
                    noc_async_write_page(out_base + c, out_acc, ol + c * OUT_TILE_BYTES);
                }
                if (pending == Q_BLK) {
                    noc_async_writes_flushed();
                    cb_pop_front(cb_out, Q_BLK * WT_H);
                    pending = 0u;
                }
            } else {
                for (uint32_t c = 0; c < WT_H; ++c) {
                    noc_async_write_page(out_base + c, out_acc, zero_l1);
                }
            }
        }
        if (pending > 0u) {
            noc_async_writes_flushed();
            cb_pop_front(cb_out, pending * WT_H);
        }

        u = seg_end_u;
    }
    noc_async_write_barrier();
}
