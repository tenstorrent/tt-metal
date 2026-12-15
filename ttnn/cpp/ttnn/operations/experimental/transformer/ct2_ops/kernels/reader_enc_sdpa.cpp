// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0
//
// NCRISC (NOC1) reader for ct2_enc_sdpa_concat (dual-NOC: NCRISC reads K + Q, BRISC reads V concurrently!):
// - Staggers K read order by (ki + bh) % n_k to eliminate L1 bank hotspots across all 110 cores!

#include <cstdint>
#include "api/dataflow/dataflow_api.h"

FORCE_INLINE void fill_words_fast(uint32_t addr, uint32_t n_u32, uint32_t val) {
    uint32_t* p = reinterpret_cast<uint32_t*>(addr);
    #pragma GCC unroll 8
    for (uint32_t i = 0; i < n_u32; ++i) {
        p[i] = val;
    }
}

FORCE_INLINE void build_enc_tail_mask_tile(uint32_t addr, uint32_t rem) {
    uint16_t* p = reinterpret_cast<uint16_t*>(addr);
    constexpr uint16_t NEG_MASK = 0xC61Cu;
    uint16_t lo_row[16];
    uint16_t hi_row[16];
    for (uint32_t c = 0; c < 16u; ++c) {
        lo_row[c] = (c < rem) ? 0u : NEG_MASK;
        hi_row[c] = ((16u + c) < rem) ? 0u : NEG_MASK;
    }
    uint16_t* f0 = p;
    uint16_t* f1 = p + 256;
    uint16_t* f2 = p + 512;
    uint16_t* f3 = p + 768;
    for (uint32_t r = 0; r < 16u; ++r) {
        uint16_t* r0 = f0 + r * 16u;
        uint16_t* r1 = f1 + r * 16u;
        uint16_t* r2 = f2 + r * 16u;
        uint16_t* r3 = f3 + r * 16u;
        for (uint32_t c = 0; c < 16u; ++c) {
            const uint16_t lo = lo_row[c];
            const uint16_t hi = hi_row[c];
            r0[c] = lo;
            r2[c] = lo;
            r1[c] = hi;
            r3[c] = hi;
        }
    }
}

void kernel_main() {
    constexpr uint32_t B              = get_compile_time_arg_val(0);
    constexpr uint32_t H              = get_compile_time_arg_val(1);
    constexpr uint32_t TT             = get_compile_time_arg_val(2);
    constexpr uint32_t Q_TILE_BYTES   = get_compile_time_arg_val(3);
    constexpr uint32_t K_TILE_BYTES   = get_compile_time_arg_val(4);
    constexpr uint32_t TV_PAGE_BYTES  = get_compile_time_arg_val(5);
    constexpr uint32_t ONE_PAIR       = get_compile_time_arg_val(6);
    constexpr uint32_t Q_BLK          = get_compile_time_arg_val(7);

    constexpr auto q_args  = TensorAccessorArgs<8>();
    constexpr auto k_args  = TensorAccessorArgs<q_args.next_compile_time_args_offset()>();
    constexpr auto tv_args = TensorAccessorArgs<k_args.next_compile_time_args_offset()>();

    const uint32_t q_addr     = get_arg_val<uint32_t>(0);
    const uint32_t k_addr     = get_arg_val<uint32_t>(1);
    const uint32_t tv_addr    = get_arg_val<uint32_t>(2);
    const uint32_t start_unit = get_arg_val<uint32_t>(3);
    const uint32_t num_units  = get_arg_val<uint32_t>(4);

    if (num_units == 0u) {
        return;
    }

    constexpr uint32_t cb_q      = tt::CBIndex::c_0;
    constexpr uint32_t cb_k      = tt::CBIndex::c_1;
    constexpr uint32_t cb_tv     = tt::CBIndex::c_3;
    constexpr uint32_t cb_mask   = tt::CBIndex::c_4;
    constexpr uint32_t cb_scaler = tt::CBIndex::c_5;

    constexpr uint32_t WT_H        = 3u;
    constexpr uint32_t Q_GRP_TILES = Q_BLK * WT_H;
    constexpr uint32_t KV_TILES    = TT * WT_H;

    const auto q_acc  = TensorAccessor(q_args,  q_addr,  Q_TILE_BYTES);
    const auto k_acc  = TensorAccessor(k_args,  k_addr,  K_TILE_BYTES);
    const auto tv_acc = TensorAccessor(tv_args, tv_addr, TV_PAGE_BYTES);

    cb_reserve_back(cb_tv, 1);
    const uint32_t tv_l1 = get_write_ptr(cb_tv);
    noc_async_read(tv_acc.get_noc_addr(0), tv_l1, TV_PAGE_BYTES);

    cb_reserve_back(cb_scaler, 1);
    fill_words_fast(get_write_ptr(cb_scaler), 512u, ONE_PAIR);
    cb_push_back(cb_scaler, 1);

    noc_async_read_barrier();
    int32_t tv_arr[16];
    const volatile tt_l1_ptr int32_t* tv_ptr = reinterpret_cast<const volatile tt_l1_ptr int32_t*>(tv_l1);
    for (uint32_t b = 0; b < B; ++b) {
        tv_arr[b] = tv_ptr[b];
    }
    cb_push_back(cb_tv, 1);

    const uint32_t end_unit = start_unit + num_units;
    uint32_t u = start_unit;
    while (u < end_unit) {
        const uint32_t bh = u / TT;
        const uint32_t qt_start = u % TT;
        const uint32_t bh_end = (bh + 1u) * TT;
        const uint32_t seg_end_u = (bh_end < end_unit) ? bh_end : end_unit;
        const uint32_t qt_end = seg_end_u - bh * TT;

        const uint32_t b = bh / H;
        const int32_t tv_raw = tv_arr[b];
        uint32_t tv = (tv_raw > 0) ? static_cast<uint32_t>(tv_raw) : 0u;
        if (tv > TT * 32u) {
            tv = TT * 32u;
        }
        const uint32_t n_k = (tv + 31u) >> 5;
        const uint32_t valid_qt_end = (qt_end < n_k) ? qt_end : n_k;

        if (qt_start < valid_qt_end) {
            // Staggered K read (NOC1) + first Q_BLK concurrently (BRISC fetches V on NOC0!)
            cb_reserve_back(cb_k, KV_TILES);
            cb_reserve_back(cb_q, Q_GRP_TILES);
            const uint32_t k_l1 = get_write_ptr(cb_k);
            const uint32_t q0_l1 = get_write_ptr(cb_q);
            const uint32_t k_head_base = bh * KV_TILES;
            for (uint32_t ki = 0; ki < n_k; ++ki) {
                const uint32_t kt = (ki + bh) % n_k;
                const uint32_t k_row = k_head_base + kt * WT_H;
                const uint32_t kd = k_l1 + kt * WT_H * K_TILE_BYTES;
                for (uint32_t c = 0; c < WT_H; ++c) {
                    noc_async_read_page(k_row + c, k_acc, kd + c * K_TILE_BYTES);
                }
            }
            const uint32_t grp0 = (qt_start + Q_BLK <= valid_qt_end) ? Q_BLK : (valid_qt_end - qt_start);
            for (uint32_t q = 0; q < grp0; ++q) {
                const uint32_t q_base = (bh * TT + qt_start + q) * WT_H;
                const uint32_t dst_q = q0_l1 + q * WT_H * Q_TILE_BYTES;
                for (uint32_t c = 0; c < WT_H; ++c) {
                    noc_async_read_page(q_base + c, q_acc, dst_q + c * Q_TILE_BYTES);
                }
            }

            const uint32_t rem = tv & 31u;
            if (rem != 0u) {
                cb_reserve_back(cb_mask, 1);
                build_enc_tail_mask_tile(get_write_ptr(cb_mask), rem);
                cb_push_back(cb_mask, 1);
            }

            noc_async_read_barrier();
            cb_push_back(cb_k, KV_TILES);
            cb_push_back(cb_q, Q_GRP_TILES);

            for (uint32_t qt = qt_start + grp0; qt < valid_qt_end; qt += Q_BLK) {
                const uint32_t grp = (qt + Q_BLK <= valid_qt_end) ? Q_BLK : (valid_qt_end - qt);
                cb_reserve_back(cb_q, Q_GRP_TILES);
                const uint32_t ql = get_write_ptr(cb_q);
                for (uint32_t q = 0; q < grp; ++q) {
                    const uint32_t q_base = (bh * TT + qt + q) * WT_H;
                    const uint32_t dst_q = ql + q * WT_H * Q_TILE_BYTES;
                    for (uint32_t c = 0; c < WT_H; ++c) {
                        noc_async_read_page(q_base + c, q_acc, dst_q + c * Q_TILE_BYTES);
                    }
                }
                noc_async_read_barrier();
                cb_push_back(cb_q, Q_GRP_TILES);
            }
        }

        u = seg_end_u;
    }
}
