// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0
//
// Reader for ct2_enc_cross_kv_norm_fill (supports both BF16 and BFP8 ck/cv input!):
// Streams 4-tile strips of ck and cv from [1, 1, B*Tp, H*128] L1 TILE BF16/BFP8
// for each unit u=(b, h, tt), plus loads ckn (4 tiles) and scaler (1/128) once.

#include <cstdint>
#include "api/dataflow/dataflow_api.h"

FORCE_INLINE void fill_words(uint32_t addr, uint32_t n_u32, uint32_t val) {
    uint32_t* p = reinterpret_cast<uint32_t*>(addr);
    #pragma GCC unroll 8
    for (uint32_t i = 0; i < n_u32; ++i) {
        p[i] = val;
    }
}

void kernel_main() {
    constexpr uint32_t H             = get_compile_time_arg_val(0);  // 8
    constexpr uint32_t TT            = get_compile_time_arg_val(1);  // 12..14
    constexpr uint32_t WT_KV         = get_compile_time_arg_val(2);  // H * 4 or 2 * H * 4
    constexpr uint32_t SCALER_PAIR   = get_compile_time_arg_val(3);  // 1/128 = 0x3c003c00
    constexpr uint32_t CV_COL_OFF    = get_compile_time_arg_val(4);  // 0 (separate) or H*4=32 (fused c_kv)
    constexpr uint32_t IN_TILE_BYTES = get_compile_time_arg_val(5);  // 2048 (BF16) or 1088 (BFP8)

    constexpr auto ck_args  = TensorAccessorArgs<6>();
    constexpr auto cv_args  = TensorAccessorArgs<ck_args.next_compile_time_args_offset()>();
    constexpr auto ckn_args = TensorAccessorArgs<cv_args.next_compile_time_args_offset()>();

    const uint32_t ck_addr    = get_arg_val<uint32_t>(0);
    const uint32_t cv_addr    = get_arg_val<uint32_t>(1);
    const uint32_t ckn_addr   = get_arg_val<uint32_t>(2);
    const uint32_t start_unit = get_arg_val<uint32_t>(3);
    const uint32_t num_units  = get_arg_val<uint32_t>(4);

    constexpr uint32_t cb_ck_in  = tt::CBIndex::c_0;  // 8 tiles
    constexpr uint32_t cb_cv_in  = tt::CBIndex::c_1;  // 8 tiles
    constexpr uint32_t cb_ckn    = tt::CBIndex::c_2;  // 4 tiles
    constexpr uint32_t cb_scaler = tt::CBIndex::c_3;  // 1 tile
    constexpr uint32_t bf16_tile_bytes = 2048u;

    const auto ck_acc  = TensorAccessor(ck_args,  ck_addr,  IN_TILE_BYTES);
    const auto cv_acc  = TensorAccessor(cv_args,  cv_addr,  IN_TILE_BYTES);
    const auto ckn_acc = TensorAccessor(ckn_args, ckn_addr, bf16_tile_bytes);

    cb_reserve_back(cb_ckn, 4);
    uint32_t ckn_l1 = get_write_ptr(cb_ckn);
    for (uint32_t k = 0; k < 4; ++k) {
        noc_async_read_page(k, ckn_acc, ckn_l1 + k * bf16_tile_bytes);
    }

    cb_reserve_back(cb_scaler, 1);
    fill_words(get_write_ptr(cb_scaler), 512, SCALER_PAIR);
    cb_push_back(cb_scaler, 1);

    noc_async_read_barrier();
    cb_push_back(cb_ckn, 4);

    for (uint32_t i = 0; i < num_units; ++i) {
        const uint32_t u = start_unit + i;
        const uint32_t tt = u % TT;
        const uint32_t bh = u / TT;
        const uint32_t h = bh % H;
        const uint32_t b = bh / H;
        const uint32_t src_base = (b * TT + tt) * WT_KV + h * 4;

        cb_reserve_back(cb_ck_in, 4);
        cb_reserve_back(cb_cv_in, 4);
        uint32_t kl = get_write_ptr(cb_ck_in);
        uint32_t vl = get_write_ptr(cb_cv_in);
        for (uint32_t k = 0; k < 4; ++k) {
            noc_async_read_page(src_base + k, ck_acc, kl + k * IN_TILE_BYTES);
            noc_async_read_page(src_base + CV_COL_OFF + k, cv_acc, vl + k * IN_TILE_BYTES);
        }
        noc_async_read_barrier();
        cb_push_back(cb_ck_in, 4);
        cb_push_back(cb_cv_in, 4);
    }
}
