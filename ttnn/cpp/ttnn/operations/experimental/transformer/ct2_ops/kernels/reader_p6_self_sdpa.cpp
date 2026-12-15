// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0
//
// NCRISC (NOC1) reader for ct2_p6_self_sdpa_fill (B * KV = 36/40 cores, 1 (b, kh) GQA group per core):
// Reads sqn, skn, p_cos, p_sin, p_tm, and pqkv[b] slices for K, V, and G=H/KV query heads in ONE startup burst,
// and builds 1.0f scaler + 1-tile causal mask in L1 while reads are in flight.

#include <cstdint>
#include "api/dataflow/dataflow_api.h"

FORCE_INLINE void fill_words_fast(uint32_t addr, uint32_t n_u32, uint32_t val) {
    uint32_t* p = reinterpret_cast<uint32_t*>(addr);
    #pragma GCC unroll 8
    for (uint32_t i = 0; i < n_u32; ++i) {
        p[i] = val;
    }
}

FORCE_INLINE void build_causal_mask_tile(uint32_t addr) {
    uint16_t* p = reinterpret_cast<uint16_t*>(addr);
    constexpr uint16_t NEG_MASK = 0xC61Cu;  // -10000.0f in BF16
    // Face 0: rows 0..15, cols 0..15 -> 0 if c <= r else -10000
    for (uint32_t r = 0; r < 16u; ++r) {
        uint16_t* row = p + r * 16u;
        for (uint32_t c = 0; c < 16u; ++c) {
            row[c] = (c <= r) ? 0u : NEG_MASK;
        }
    }
    // Face 1: rows 0..15, cols 16..31 -> all masked (-10000) since c >= 16 > r
    fill_words_fast(addr + 512u, 128u, (uint32_t(NEG_MASK) << 16) | uint32_t(NEG_MASK));
    // Faces 2 & 3: rows 16..31 -> zero (unused padding rows)
    fill_words_fast(addr + 1024u, 256u, 0u);
}

void kernel_main() {
    constexpr uint32_t H        = get_compile_time_arg_val(0);
    constexpr uint32_t KV       = get_compile_time_arg_val(1);
    constexpr uint32_t ONE_PAIR = get_compile_time_arg_val(2);

    constexpr auto qkv_args = TensorAccessorArgs<3>();
    constexpr auto sqn_args = TensorAccessorArgs<qkv_args.next_compile_time_args_offset()>();
    constexpr auto skn_args = TensorAccessorArgs<sqn_args.next_compile_time_args_offset()>();
    constexpr auto cos_args = TensorAccessorArgs<skn_args.next_compile_time_args_offset()>();
    constexpr auto sin_args = TensorAccessorArgs<cos_args.next_compile_time_args_offset()>();
    constexpr auto tm_args  = TensorAccessorArgs<sin_args.next_compile_time_args_offset()>();

    const uint32_t qkv_addr = get_arg_val<uint32_t>(0);
    const uint32_t sqn_addr = get_arg_val<uint32_t>(1);
    const uint32_t skn_addr = get_arg_val<uint32_t>(2);
    const uint32_t cos_addr = get_arg_val<uint32_t>(3);
    const uint32_t sin_addr = get_arg_val<uint32_t>(4);
    const uint32_t tm_addr  = get_arg_val<uint32_t>(5);
    const uint32_t cid      = get_arg_val<uint32_t>(6);

    constexpr uint32_t G          = H / KV;
    constexpr uint32_t WT_QKV     = (H + 2u * KV) * 4u;
    constexpr uint32_t bf16_bytes = 2048u;
    const uint32_t b  = cid / KV;
    const uint32_t kh = cid % KV;

    constexpr uint32_t cb_k_in   = tt::CBIndex::c_0;
    constexpr uint32_t cb_v_in   = tt::CBIndex::c_1;
    constexpr uint32_t cb_sqn    = tt::CBIndex::c_2;
    constexpr uint32_t cb_skn    = tt::CBIndex::c_3;
    constexpr uint32_t cb_cos    = tt::CBIndex::c_4;
    constexpr uint32_t cb_sin    = tt::CBIndex::c_5;
    constexpr uint32_t cb_tm     = tt::CBIndex::c_6;
    constexpr uint32_t cb_q_in   = tt::CBIndex::c_7;
    constexpr uint32_t cb_scaler = tt::CBIndex::c_8;
    constexpr uint32_t cb_mask   = tt::CBIndex::c_9;

    const auto qkv_acc = TensorAccessor(qkv_args, qkv_addr, bf16_bytes);
    const auto sqn_acc = TensorAccessor(sqn_args, sqn_addr, bf16_bytes);
    const auto skn_acc = TensorAccessor(skn_args, skn_addr, bf16_bytes);
    const auto cos_acc = TensorAccessor(cos_args, cos_addr, bf16_bytes);
    const auto sin_acc = TensorAccessor(sin_args, sin_addr, bf16_bytes);
    const auto tm_acc  = TensorAccessor(tm_args,  tm_addr,  bf16_bytes);

    const uint32_t row_base = b * WT_QKV;

    // 1. Read V first so TRISC can pack cb_v_bfp8 immediately!
    cb_reserve_back(cb_v_in, 4);
    const uint32_t v_l1 = get_write_ptr(cb_v_in);
    const uint32_t v_base = row_base + (H + KV + kh) * 4u;
    for (uint32_t c = 0; c < 4u; ++c) {
        noc_async_read_page(v_base + c, qkv_acc, v_l1 + c * bf16_bytes);
    }

    // 2. Read K, skn, cos, sin, tm
    cb_reserve_back(cb_k_in, 4);
    const uint32_t k_l1 = get_write_ptr(cb_k_in);
    const uint32_t k_base = row_base + (H + kh) * 4u;
    for (uint32_t c = 0; c < 4u; ++c) {
        noc_async_read_page(k_base + c, qkv_acc, k_l1 + c * bf16_bytes);
    }

    cb_reserve_back(cb_skn, 4);
    const uint32_t skn_l1 = get_write_ptr(cb_skn);
    for (uint32_t ci = 0; ci < 4u; ++ci) {
        const uint32_t c = (ci + cid) & 3u;
        noc_async_read_page(c, skn_acc, skn_l1 + c * bf16_bytes);
    }

    cb_reserve_back(cb_cos, 4);
    const uint32_t cos_l1 = get_write_ptr(cb_cos);
    for (uint32_t ci = 0; ci < 4u; ++ci) {
        const uint32_t c = (ci + cid) & 3u;
        noc_async_read_page(c, cos_acc, cos_l1 + c * bf16_bytes);
    }

    cb_reserve_back(cb_sin, 4);
    const uint32_t sin_l1 = get_write_ptr(cb_sin);
    for (uint32_t ci = 0; ci < 4u; ++ci) {
        const uint32_t c = (ci + cid) & 3u;
        noc_async_read_page(c, sin_acc, sin_l1 + c * bf16_bytes);
    }

    cb_reserve_back(cb_tm, 1);
    noc_async_read_page(0, tm_acc, get_write_ptr(cb_tm));

    // 3. Read sqn and G query heads (Q0..Q_{G-1})
    cb_reserve_back(cb_sqn, 4);
    const uint32_t sqn_l1 = get_write_ptr(cb_sqn);
    for (uint32_t ci = 0; ci < 4u; ++ci) {
        const uint32_t c = (ci + cid) & 3u;
        noc_async_read_page(c, sqn_acc, sqn_l1 + c * bf16_bytes);
    }

    cb_reserve_back(cb_q_in, G * 4u);
    const uint32_t q_l1 = get_write_ptr(cb_q_in);
    for (uint32_t g = 0; g < G; ++g) {
        const uint32_t q_base = row_base + (kh * G + g) * 4u;
        for (uint32_t c = 0; c < 4u; ++c) {
            noc_async_read_page(q_base + c, qkv_acc, q_l1 + (g * 4u + c) * bf16_bytes);
        }
    }

    // Build scaler and causal mask while all L1 reads are in flight
    cb_reserve_back(cb_scaler, 1);
    fill_words_fast(get_write_ptr(cb_scaler), 512u, ONE_PAIR);
    cb_push_back(cb_scaler, 1);

    cb_reserve_back(cb_mask, 1);
    build_causal_mask_tile(get_write_ptr(cb_mask));
    cb_push_back(cb_mask, 1);

    noc_async_read_barrier();
    cb_push_back(cb_v_in, 4);
    cb_push_back(cb_k_in, 4);
    cb_push_back(cb_skn, 4);
    cb_push_back(cb_cos, 4);
    cb_push_back(cb_sin, 4);
    cb_push_back(cb_tm, 1);
    cb_push_back(cb_sqn, 4);
    cb_push_back(cb_q_in, G * 4u);
}
