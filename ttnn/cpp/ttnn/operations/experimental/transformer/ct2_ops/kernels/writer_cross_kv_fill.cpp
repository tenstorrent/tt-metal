// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0
//
// Writer for ct2_enc_cross_kv_norm_fill:
// Reads 2D page table cross_pt [B, num_blocks] once into L1, then for each unit u=(b,h,tt):
//   - writes BFP4/BFP8 cross_k_cache & cross_v_cache at ((blk*H + h)*2 + (tt&1))*4 + {0..3}
//   - if !SKIP_4D, also writes BF16 ck_4d & cv_4d at u*4 + {0..3}

#include <cstdint>
#include "api/dataflow/dataflow_api.h"

void kernel_main() {
    constexpr uint32_t B = get_compile_time_arg_val(0);              // 8..10
    constexpr uint32_t H = get_compile_time_arg_val(1);              // 8
    constexpr uint32_t TT = get_compile_time_arg_val(2);             // 12..14
    constexpr uint32_t PT_PAGE_BYTES = get_compile_time_arg_val(3);  // 28 (7 * 4)
    constexpr uint32_t k_cache_bytes = get_compile_time_arg_val(4);  // 1088 (BFP8) or 576 (BFP4)
    constexpr uint32_t v_cache_bytes = get_compile_time_arg_val(5);  // 1088 (BFP8) or 576 (BFP4)
    constexpr uint32_t SKIP_4D       = get_compile_time_arg_val(6);

    constexpr auto ck4_args    = TensorAccessorArgs<7>();
    constexpr auto cv4_args    = TensorAccessorArgs<ck4_args.next_compile_time_args_offset()>();
    constexpr auto kcache_args = TensorAccessorArgs<cv4_args.next_compile_time_args_offset()>();
    constexpr auto vcache_args = TensorAccessorArgs<kcache_args.next_compile_time_args_offset()>();
    constexpr auto pt_args     = TensorAccessorArgs<vcache_args.next_compile_time_args_offset()>();

    const uint32_t ck4_addr    = get_arg_val<uint32_t>(0);
    const uint32_t cv4_addr    = get_arg_val<uint32_t>(1);
    const uint32_t kcache_addr = get_arg_val<uint32_t>(2);
    const uint32_t vcache_addr = get_arg_val<uint32_t>(3);
    const uint32_t pt_addr     = get_arg_val<uint32_t>(4);
    const uint32_t start_unit  = get_arg_val<uint32_t>(5);
    const uint32_t num_units   = get_arg_val<uint32_t>(6);

    constexpr uint32_t cb_pt      = tt::CBIndex::c_5;   // 1 tile (2048 B) for page table
    constexpr uint32_t cb_ck_bf16 = tt::CBIndex::c_16;
    constexpr uint32_t cb_cv_bf16 = tt::CBIndex::c_17;
    constexpr uint32_t cb_ck_bfp8 = tt::CBIndex::c_18;
    constexpr uint32_t cb_cv_bfp8 = tt::CBIndex::c_19;

    constexpr uint32_t bf16_bytes = 2048;
    constexpr uint32_t PT_STRIDE = (PT_PAGE_BYTES + 63u) & ~63u;  // 64-byte aligned for Blackhole DRAM NOC reads

    const auto ck4_acc    = TensorAccessor(ck4_args,    ck4_addr,    bf16_bytes);
    const auto cv4_acc    = TensorAccessor(cv4_args,    cv4_addr,    bf16_bytes);
    const auto kcache_acc = TensorAccessor(kcache_args, kcache_addr, k_cache_bytes);
    const auto vcache_acc = TensorAccessor(vcache_args, vcache_addr, v_cache_bytes);
    const auto pt_acc     = TensorAccessor(pt_args,     pt_addr,     PT_PAGE_BYTES);

    // Load 2D page table [B, num_blocks] from DRAM into cb_pt
    cb_reserve_back(cb_pt, 1);
    const uint32_t pt_l1 = get_write_ptr(cb_pt);
    for (uint32_t b = 0; b < B; ++b) {
        noc_async_read(pt_acc.get_noc_addr(b), pt_l1 + b * PT_STRIDE, PT_PAGE_BYTES);
    }
    noc_async_read_barrier();

    for (uint32_t i = 0; i < num_units; ++i) {
        const uint32_t u = start_unit + i;
        const uint32_t tt = u % TT;
        const uint32_t bh = u / TT;
        const uint32_t h = bh % H;
        const uint32_t b = bh / H;
        const volatile tt_l1_ptr int32_t* pt_row =
            reinterpret_cast<const volatile tt_l1_ptr int32_t*>(pt_l1 + b * PT_STRIDE);
        const uint32_t blk = static_cast<uint32_t>(pt_row[tt >> 1]);
        const uint32_t cache_base = ((blk * H + h) * 2 + (tt & 1)) * 4;
        const uint32_t out4_base = u * 4;

        if constexpr (SKIP_4D == 0u) {
            cb_wait_front(cb_ck_bf16, 4);
        }
        cb_wait_front(cb_ck_bfp8, 4);
        uint32_t k8 = get_read_ptr(cb_ck_bfp8);
        if constexpr (SKIP_4D == 0u) {
            uint32_t k16 = get_read_ptr(cb_ck_bf16);
            for (uint32_t k = 0; k < 4; ++k) {
                noc_async_write_page(out4_base + k, ck4_acc, k16 + k * bf16_bytes);
                noc_async_write_page(cache_base + k, kcache_acc, k8 + k * k_cache_bytes);
            }
        } else {
            for (uint32_t k = 0; k < 4; ++k) {
                noc_async_write_page(cache_base + k, kcache_acc, k8 + k * k_cache_bytes);
            }
        }

        if constexpr (SKIP_4D == 0u) {
            cb_wait_front(cb_cv_bf16, 4);
        }
        cb_wait_front(cb_cv_bfp8, 4);
        uint32_t v8 = get_read_ptr(cb_cv_bfp8);
        if constexpr (SKIP_4D == 0u) {
            uint32_t v16 = get_read_ptr(cb_cv_bf16);
            for (uint32_t k = 0; k < 4; ++k) {
                noc_async_write_page(out4_base + k, cv4_acc, v16 + k * bf16_bytes);
                noc_async_write_page(cache_base + k, vcache_acc, v8 + k * v_cache_bytes);
            }
        } else {
            for (uint32_t k = 0; k < 4; ++k) {
                noc_async_write_page(cache_base + k, vcache_acc, v8 + k * v_cache_bytes);
            }
        }

        noc_async_writes_flushed();
        if constexpr (SKIP_4D == 0u) {
            cb_pop_front(cb_ck_bf16, 4);
            cb_pop_front(cb_cv_bf16, 4);
        }
        cb_pop_front(cb_ck_bfp8, 4);
        cb_pop_front(cb_cv_bfp8, 4);
    }
    noc_async_write_barrier();
}
