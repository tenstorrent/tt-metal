// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0
//
// BRISC (NOC0) companion reader + output writer for ct2_p6_cross_sdpa (72/80 cores, 1 (b, h) head per core):
// - Reads tv_lens and cross_pt[b] in one startup burst.
// - Streams companion V (even cid) or K (odd cid) for head h from paged BFP4/BFP8 DRAM cache.
// - Drains 4 BF16 output tiles from cb_out_h, zeros padding rows [S_p..31] in L1 (preventing any NaN/garbage),
//   and writes the 4 full tiles directly into out [1, 1, B*32, H*128] L1 TILE.

#include <cstdint>
#include "api/dataflow/dataflow_api.h"

FORCE_INLINE void zero_words_fast(uint32_t addr, uint32_t n_u32) {
    uint32_t* p = reinterpret_cast<uint32_t*>(addr);
    #pragma GCC unroll 8
    for (uint32_t i = 0; i < n_u32; ++i) {
        p[i] = 0u;
    }
}

template <uint32_t H, uint32_t TILE_BYTES, uint32_t CB_ID, typename Acc>
FORCE_INLINE void stream_single_head(
    const Acc& acc,
    const volatile tt_l1_ptr int32_t* pt_row,
    uint32_t h,
    uint32_t n_tiles,
    uint32_t n_blocks) {
    for (uint32_t blk = 0; blk < n_blocks; ++blk) {
        const uint32_t pblock = static_cast<uint32_t>(pt_row[blk]);
        const uint32_t base_tid = (pblock * H + h) * 8u;
        const uint32_t rt_cnt = ((blk * 2u + 2u) <= n_tiles) ? 2u : 1u;
        const uint32_t n_read = rt_cnt * 4u;
        cb_reserve_back(CB_ID, 8);
        const uint32_t dst_l1 = get_write_ptr(CB_ID);
        for (uint32_t i = 0; i < n_read; ++i) {
            noc_async_read_page(base_tid + i, acc, dst_l1 + i * TILE_BYTES);
        }
        noc_async_read_barrier();
        cb_push_back(CB_ID, 8);
    }
}

void kernel_main() {
    constexpr uint32_t H             = get_compile_time_arg_val(0);
    constexpr uint32_t S_P           = get_compile_time_arg_val(1);
    constexpr uint32_t TV_PAGE_BYTES = get_compile_time_arg_val(2);
    constexpr uint32_t PT_PAGE_BYTES = get_compile_time_arg_val(3);
    constexpr uint32_t K_TILE_BYTES  = get_compile_time_arg_val(4);
    constexpr uint32_t V_TILE_BYTES  = get_compile_time_arg_val(5);

    constexpr auto k_args   = TensorAccessorArgs<6>();
    constexpr auto v_args   = TensorAccessorArgs<k_args.next_compile_time_args_offset()>();
    constexpr auto pt_args  = TensorAccessorArgs<v_args.next_compile_time_args_offset()>();
    constexpr auto tv_args  = TensorAccessorArgs<pt_args.next_compile_time_args_offset()>();
    constexpr auto out_args = TensorAccessorArgs<tv_args.next_compile_time_args_offset()>();

    const uint32_t k_addr   = get_arg_val<uint32_t>(0);
    const uint32_t v_addr   = get_arg_val<uint32_t>(1);
    const uint32_t pt_addr  = get_arg_val<uint32_t>(2);
    const uint32_t tv_addr  = get_arg_val<uint32_t>(3);
    const uint32_t out_addr = get_arg_val<uint32_t>(4);
    const uint32_t cid      = get_arg_val<uint32_t>(5);

    const uint32_t b = cid / H;
    const uint32_t h = cid % H;

    constexpr uint32_t cb_k        = tt::CBIndex::c_1;
    constexpr uint32_t cb_v        = tt::CBIndex::c_2;
    constexpr uint32_t cb_wscratch = tt::CBIndex::c_7;
    constexpr uint32_t cb_out_h    = tt::CBIndex::c_16;
    constexpr uint32_t bf16_bytes  = 2048u;
    constexpr uint32_t WT_OUT      = H * 4u;
    constexpr uint32_t tv_aligned  = (TV_PAGE_BYTES + 63u) & ~63u;

    const auto k_acc   = TensorAccessor(k_args,   k_addr,   K_TILE_BYTES);
    const auto v_acc   = TensorAccessor(v_args,   v_addr,   V_TILE_BYTES);
    const auto pt_acc  = TensorAccessor(pt_args,  pt_addr,  PT_PAGE_BYTES);
    const auto tv_acc  = TensorAccessor(tv_args,  tv_addr,  TV_PAGE_BYTES);
    const auto out_acc = TensorAccessor(out_args, out_addr, bf16_bytes);

    cb_reserve_back(cb_wscratch, 1);
    const uint32_t scratch_l1 = get_write_ptr(cb_wscratch);
    const uint32_t pt_l1 = scratch_l1 + tv_aligned;
    noc_async_read(tv_acc.get_noc_addr(0), scratch_l1, TV_PAGE_BYTES);
    noc_async_read(pt_acc.get_noc_addr(b), pt_l1, PT_PAGE_BYTES);
    noc_async_read_barrier();

    const volatile tt_l1_ptr int32_t* tv_ptr = reinterpret_cast<const volatile tt_l1_ptr int32_t*>(scratch_l1);
    const int32_t tv_val = tv_ptr[b];
    const uint32_t out_base = b * WT_OUT + h * 4u;
    if (tv_val <= 0) {
        for (uint32_t c = 0; c < 4u; ++c) {
            const uint64_t dst = out_acc.get_noc_addr(out_base + c);
            noc_async_write(MEM_ZEROS_BASE, dst + 0u,    512u);
            noc_async_write(MEM_ZEROS_BASE, dst + 512u,  512u);
            noc_async_write(MEM_ZEROS_BASE, dst + 1024u, 512u);
            noc_async_write(MEM_ZEROS_BASE, dst + 1536u, 512u);
        }
        noc_async_write_barrier();
        return;
    }

    const uint32_t cpos = static_cast<uint32_t>(tv_val - 1);
    const uint32_t n_tiles = (cpos >> 5) + 1u;
    const uint32_t n_blocks = (n_tiles + 1u) >> 1;
    const volatile tt_l1_ptr int32_t* pt_row = reinterpret_cast<const volatile tt_l1_ptr int32_t*>(pt_l1);

    if ((cid & 1u) == 0u) {
        stream_single_head<H, V_TILE_BYTES, cb_v>(v_acc, pt_row, h, n_tiles, n_blocks);
    } else {
        stream_single_head<H, K_TILE_BYTES, cb_k>(k_acc, pt_row, h, n_tiles, n_blocks);
    }

    cb_wait_front(cb_out_h, 4);
    const uint32_t src_l1 = get_read_ptr(cb_out_h);
    // Zero rows [S_P..31] in-place so downstream self-attn / BFP8 linears never see unmasked padding rows!
    if constexpr (S_P < 16u) {
        constexpr uint32_t rem_words = (16u - S_P) * 8u;  // 16 bf16 = 8 u32 per face row
        for (uint32_t c = 0; c < 4u; ++c) {
            const uint32_t t = src_l1 + c * bf16_bytes;
            zero_words_fast(t + S_P * 32u, rem_words);
            zero_words_fast(t + 512u + S_P * 32u, rem_words);
            zero_words_fast(t + 1024u, 256u);
        }
    }
    for (uint32_t c = 0; c < 4u; ++c) {
        noc_async_write_page(out_base + c, out_acc, src_l1 + c * bf16_bytes);
    }
    noc_async_write_barrier();
    cb_pop_front(cb_out_h, 4);
}
