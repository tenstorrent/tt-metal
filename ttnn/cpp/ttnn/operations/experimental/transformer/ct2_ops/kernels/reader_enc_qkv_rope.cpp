// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0
//
// Reader for ct2_enc_qkv_qknorm_rope:
// Unit order u = tt * (B*H) + bh so each core spans only 1-2 distinct tt values,
// cutting cos/sin NOC reads 10x (from 84 tiles to 6-12 tiles per core!).

#include <cstdint>
#include "api/dataflow/dataflow_api.h"

FORCE_INLINE void fill_words(uint32_t addr, uint32_t n_u32, uint32_t val) {
    volatile tt_l1_ptr uint32_t* p = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(addr);
    for (uint32_t i = 0; i < n_u32; ++i) {
        p[i] = val;
    }
}

void kernel_main() {
    constexpr uint32_t H = get_compile_time_arg_val(0);          // 8
    constexpr uint32_t TT = get_compile_time_arg_val(1);         // 14
    constexpr uint32_t BH = get_compile_time_arg_val(2);         // B * H = 64
    constexpr uint32_t WT_QKV = get_compile_time_arg_val(3);     // 3 * H * 3 = 72
    constexpr uint32_t ONE_PAIR = get_compile_time_arg_val(4);   // 1.0f = 0x3f803f80
    constexpr uint32_t OUT_BFP8 = get_compile_time_arg_val(5);
    constexpr uint32_t SKIP_V   = get_compile_time_arg_val(6);
    constexpr uint32_t QKV_TILE_BYTES = get_compile_time_arg_val(7);
    constexpr uint32_t PRECOMPUTED_CS = get_compile_time_arg_val(8);

    constexpr auto qkv_args = TensorAccessorArgs<9>();
    constexpr auto qn_args  = TensorAccessorArgs<qkv_args.next_compile_time_args_offset()>();
    constexpr auto kn_args  = TensorAccessorArgs<qn_args.next_compile_time_args_offset()>();
    constexpr auto cos_args = TensorAccessorArgs<kn_args.next_compile_time_args_offset()>();
    constexpr auto sin_args = TensorAccessorArgs<cos_args.next_compile_time_args_offset()>();
    constexpr auto tm_args  = TensorAccessorArgs<sin_args.next_compile_time_args_offset()>();

    const uint32_t qkv_addr   = get_arg_val<uint32_t>(0);
    const uint32_t qn_addr    = get_arg_val<uint32_t>(1);
    const uint32_t kn_addr    = get_arg_val<uint32_t>(2);
    const uint32_t cos_addr   = get_arg_val<uint32_t>(3);
    const uint32_t sin_addr   = get_arg_val<uint32_t>(4);
    const uint32_t tm_addr    = get_arg_val<uint32_t>(5);
    const uint32_t start_unit = get_arg_val<uint32_t>(6);
    const uint32_t num_units  = get_arg_val<uint32_t>(7);

    if (num_units == 0) {
        return;
    }

    constexpr uint32_t cb_q_in   = tt::CBIndex::c_0;
    constexpr uint32_t cb_k_in   = tt::CBIndex::c_1;
    constexpr uint32_t cb_qn     = tt::CBIndex::c_2;
    constexpr uint32_t cb_kn     = tt::CBIndex::c_3;
    constexpr uint32_t cb_cos    = tt::CBIndex::c_4;
    constexpr uint32_t cb_sin    = tt::CBIndex::c_5;
    constexpr uint32_t cb_tm     = tt::CBIndex::c_6;
    constexpr uint32_t cb_scaler = tt::CBIndex::c_7;
    constexpr uint32_t cb_v_dst  = (OUT_BFP8 != 0) ? tt::CBIndex::c_8 : tt::CBIndex::c_18;
    constexpr uint32_t cb_sin_q  = tt::CBIndex::c_25;
    constexpr uint32_t cb_cos_q  = tt::CBIndex::c_28;
    constexpr uint32_t cb_cos_k  = tt::CBIndex::c_30;
    constexpr uint32_t cb_sin_k  = tt::CBIndex::c_31;

    constexpr uint32_t WT_H = 3;
    constexpr uint32_t tile_bytes = 2048;
    constexpr uint32_t d_tiles = H * WT_H;

    const uint32_t tt_min = start_unit / BH;
    const uint32_t tt_max = (start_unit + num_units - 1) / BH;
    const uint32_t n_tt = tt_max - tt_min + 1;
    const uint32_t cs_tiles = n_tt * WT_H;
    const uint32_t cs_base = tt_min * WT_H;

    const auto qkv_acc = TensorAccessor(qkv_args, qkv_addr, QKV_TILE_BYTES);
    const auto qn_acc  = TensorAccessor(qn_args,  qn_addr,  tile_bytes);
    const auto kn_acc  = TensorAccessor(kn_args,  kn_addr,  tile_bytes);
    const auto cos_acc = TensorAccessor(cos_args, cos_addr, tile_bytes);
    const auto sin_acc = TensorAccessor(sin_args, sin_addr, tile_bytes);
    const auto tm_acc  = TensorAccessor(tm_args,  tm_addr,  tile_bytes);

    if constexpr (PRECOMPUTED_CS != 0u) {
        cb_reserve_back(cb_tm, 1);
        cb_reserve_back(cb_cos_q, cs_tiles);
        cb_reserve_back(cb_sin_q, cs_tiles);
        cb_reserve_back(cb_cos_k, cs_tiles);
        cb_reserve_back(cb_sin_k, cs_tiles);

        uint32_t tm_l1 = get_write_ptr(cb_tm);
        uint32_t cq_l1 = get_write_ptr(cb_cos_q);
        uint32_t sq_l1 = get_write_ptr(cb_sin_q);
        uint32_t ck_l1 = get_write_ptr(cb_cos_k);
        uint32_t sk_l1 = get_write_ptr(cb_sin_k);

        noc_async_read_page(0, tm_acc, tm_l1);
        for (uint32_t t = 0; t < cs_tiles; ++t) {
            noc_async_read_page(cs_base + t, qn_acc,  cq_l1 + t * tile_bytes);
            noc_async_read_page(cs_base + t, kn_acc,  sq_l1 + t * tile_bytes);
            noc_async_read_page(cs_base + t, cos_acc, ck_l1 + t * tile_bytes);
            noc_async_read_page(cs_base + t, sin_acc, sk_l1 + t * tile_bytes);
        }

        cb_reserve_back(cb_scaler, 1);
        fill_words(get_write_ptr(cb_scaler), 512, ONE_PAIR);
        cb_push_back(cb_scaler, 1);

        noc_async_read_barrier();
        cb_push_back(cb_tm, 1);
        cb_push_back(cb_cos_q, cs_tiles);
        cb_push_back(cb_sin_q, cs_tiles);
        cb_push_back(cb_cos_k, cs_tiles);
        cb_push_back(cb_sin_k, cs_tiles);
    } else {
        cb_reserve_back(cb_qn, 2u * WT_H);
        cb_reserve_back(cb_kn, 2u * WT_H);
        cb_reserve_back(cb_tm, 1);
        cb_reserve_back(cb_cos, cs_tiles);
        cb_reserve_back(cb_sin, cs_tiles);

        uint32_t qn_l1  = get_write_ptr(cb_qn);
        uint32_t kn_l1  = get_write_ptr(cb_kn);
        uint32_t tm_l1  = get_write_ptr(cb_tm);
        uint32_t cos_l1 = get_write_ptr(cb_cos);
        uint32_t sin_l1 = get_write_ptr(cb_sin);

        for (uint32_t k = 0; k < WT_H; ++k) {
            noc_async_read_page(k, qn_acc, qn_l1 + k * tile_bytes);
            noc_async_read_page(k, kn_acc, kn_l1 + k * tile_bytes);
        }
        noc_async_read_page(0, tm_acc, tm_l1);
        for (uint32_t t = 0; t < cs_tiles; ++t) {
            noc_async_read_page(cs_base + t, cos_acc, cos_l1 + t * tile_bytes);
            noc_async_read_page(cs_base + t, sin_acc, sin_l1 + t * tile_bytes);
        }

        cb_reserve_back(cb_scaler, 1);
        fill_words(get_write_ptr(cb_scaler), 512, ONE_PAIR);
        cb_push_back(cb_scaler, 1);

        noc_async_read_barrier();
        // Build pair-swapped row-0 weights qn_swap[3..5] and kn_swap[3..5] for fused cos*qn / sin*qn_swap
        auto build_pair_swap = [&](uint32_t base_l1) {
            for (uint32_t k = 0; k < WT_H; ++k) {
                const volatile tt_l1_ptr uint32_t* s0 = reinterpret_cast<const volatile tt_l1_ptr uint32_t*>(base_l1 + k * tile_bytes);
                const volatile tt_l1_ptr uint32_t* s1 = reinterpret_cast<const volatile tt_l1_ptr uint32_t*>(base_l1 + k * tile_bytes + 512u);
                volatile tt_l1_ptr uint32_t* d0 = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(base_l1 + (WT_H + k) * tile_bytes);
                volatile tt_l1_ptr uint32_t* d1 = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(base_l1 + (WT_H + k) * tile_bytes + 512u);
                #pragma GCC unroll 8
                for (uint32_t w = 0; w < 8u; ++w) {
                    uint32_t v0 = s0[w];
                    d0[w] = (v0 >> 16) | (v0 << 16);
                    uint32_t v1 = s1[w];
                    d1[w] = (v1 >> 16) | (v1 << 16);
                }
            }
        };
        build_pair_swap(qn_l1);
        build_pair_swap(kn_l1);

        cb_push_back(cb_qn, 2u * WT_H);
        cb_push_back(cb_kn, 2u * WT_H);
        cb_push_back(cb_tm, 1);
        cb_push_back(cb_cos, cs_tiles);
        cb_push_back(cb_sin, cs_tiles);
    }

    for (uint32_t i = 0; i < num_units; ++i) {
        const uint32_t u = start_unit + i;
        const uint32_t tt = u / BH;
        const uint32_t bh = u % BH;
        const uint32_t b = bh / H;
        const uint32_t h = bh % H;
        const uint32_t row_base = (b * TT + tt) * WT_QKV;
        const uint32_t q_base = row_base + h * WT_H;
        const uint32_t k_base = q_base + d_tiles;
        const uint32_t v_base = k_base + d_tiles;

        cb_reserve_back(cb_q_in, WT_H);
        cb_reserve_back(cb_k_in, WT_H);
        uint32_t ql = get_write_ptr(cb_q_in);
        uint32_t kl = get_write_ptr(cb_k_in);
        uint32_t vl = 0;
        if constexpr (SKIP_V == 0) {
            cb_reserve_back(cb_v_dst, WT_H);
            vl = get_write_ptr(cb_v_dst);
        }

        for (uint32_t k = 0; k < WT_H; ++k) {
            noc_async_read_page(q_base + k, qkv_acc, ql + k * QKV_TILE_BYTES);
            noc_async_read_page(k_base + k, qkv_acc, kl + k * QKV_TILE_BYTES);
            if constexpr (SKIP_V == 0) {
                noc_async_read_page(v_base + k, qkv_acc, vl + k * QKV_TILE_BYTES);
            }
        }
        noc_async_read_barrier();

        cb_push_back(cb_q_in, WT_H);
        cb_push_back(cb_k_in, WT_H);
        if constexpr (SKIP_V == 0) {
            cb_push_back(cb_v_dst, WT_H);
        }
    }
}
