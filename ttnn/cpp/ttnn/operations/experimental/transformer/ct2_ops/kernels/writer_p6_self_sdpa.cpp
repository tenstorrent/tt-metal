// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0
//
// BRISC (NOC0) writer for ct2_p6_self_sdpa_fill (B * KV = 36/40 cores, 1 (b, kh) GQA group per core):
// 1) Reads self_pt[b, 0] to get block 0 physical index.
// 2) Writes 4 BFP8 V tiles -> self_v_cache and 4 BFP8 K tiles -> self_k_cache at ((blk * KV + kh) * 2) * 4 + {0..3}.
// 3) For g = 0..G-1: drains 4 BF16 output tiles from cb_out, zeros padding rows [S_P..31] in L1,
//    and writes directly into out [1, 1, B*32, H*128] L1 TILE at b * (H*4) + (kh*G + g)*4 + {0..3}.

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
    constexpr uint32_t H                = get_compile_time_arg_val(0);
    constexpr uint32_t KV               = get_compile_time_arg_val(1);
    constexpr uint32_t S_P              = get_compile_time_arg_val(2);
    constexpr uint32_t PT_PAGE_BYTES    = get_compile_time_arg_val(3);
    constexpr uint32_t CACHE_TILE_BYTES = get_compile_time_arg_val(4);

    constexpr auto kc_args  = TensorAccessorArgs<5>();
    constexpr auto vc_args  = TensorAccessorArgs<kc_args.next_compile_time_args_offset()>();
    constexpr auto pt_args  = TensorAccessorArgs<vc_args.next_compile_time_args_offset()>();
    constexpr auto out_args = TensorAccessorArgs<pt_args.next_compile_time_args_offset()>();

    const uint32_t kc_addr  = get_arg_val<uint32_t>(0);
    const uint32_t vc_addr  = get_arg_val<uint32_t>(1);
    const uint32_t pt_addr  = get_arg_val<uint32_t>(2);
    const uint32_t out_addr = get_arg_val<uint32_t>(3);
    const uint32_t cid      = get_arg_val<uint32_t>(4);

    constexpr uint32_t G          = H / KV;
    constexpr uint32_t WT_OUT     = H * 4u;
    constexpr uint32_t bf16_bytes = 2048u;
    constexpr uint32_t bfp8_bytes = CACHE_TILE_BYTES;
    const uint32_t b  = cid / KV;
    const uint32_t kh = cid % KV;

    constexpr uint32_t cb_pt     = tt::CBIndex::c_10;
    constexpr uint32_t cb_k_bfp8 = tt::CBIndex::c_16;
    constexpr uint32_t cb_v_bfp8 = tt::CBIndex::c_17;
    constexpr uint32_t cb_out    = tt::CBIndex::c_18;

    const auto kc_acc  = TensorAccessor(kc_args,  kc_addr,  bfp8_bytes);
    const auto vc_acc  = TensorAccessor(vc_args,  vc_addr,  bfp8_bytes);
    const auto pt_acc  = TensorAccessor(pt_args,  pt_addr,  PT_PAGE_BYTES);
    const auto out_acc = TensorAccessor(out_args, out_addr, bf16_bytes);

    cb_reserve_back(cb_pt, 1);
    const uint32_t pt_l1 = get_write_ptr(cb_pt);
    noc_async_read(pt_acc.get_noc_addr(b), pt_l1, PT_PAGE_BYTES);
    noc_async_read_barrier();

    const uint32_t blk = static_cast<uint32_t>(reinterpret_cast<const volatile tt_l1_ptr int32_t*>(pt_l1)[0]);
    const uint32_t cache_base = ((blk * KV + kh) * 2u) * 4u;

    // 1. Write V BFP8 cache (ready first!)
    cb_wait_front(cb_v_bfp8, 4);
    const uint32_t vl = get_read_ptr(cb_v_bfp8);
    for (uint32_t c = 0; c < 4u; ++c) {
        noc_async_write_page(cache_base + c, vc_acc, vl + c * bfp8_bytes);
    }

    // 2. Write K BFP8 cache
    cb_wait_front(cb_k_bfp8, 4);
    const uint32_t kl = get_read_ptr(cb_k_bfp8);
    for (uint32_t c = 0; c < 4u; ++c) {
        noc_async_write_page(cache_base + c, kc_acc, kl + c * bfp8_bytes);
    }

    // 3. Drain G output heads -> zero padding rows [S_P..31] -> write directly into L1 out
    for (uint32_t g = 0; g < G; ++g) {
        cb_wait_front(cb_out, 4);
        const uint32_t src_l1 = get_read_ptr(cb_out);
        if constexpr (S_P < 16u) {
            constexpr uint32_t rem_words = (16u - S_P) * 8u;
            for (uint32_t c = 0; c < 4u; ++c) {
                const uint32_t t = src_l1 + c * bf16_bytes;
                zero_words_fast(t + S_P * 32u, rem_words);
                zero_words_fast(t + 512u + S_P * 32u, rem_words);
                zero_words_fast(t + 1024u, 256u);
            }
        }
        const uint32_t out_base = b * WT_OUT + (kh * G + g) * 4u;
        for (uint32_t c = 0; c < 4u; ++c) {
            noc_async_write_page(out_base + c, out_acc, src_l1 + c * bf16_bytes);
        }
        noc_async_writes_flushed();
        cb_pop_front(cb_out, 4);
    }

    noc_async_write_barrier();
    cb_pop_front(cb_v_bfp8, 4);
    cb_pop_front(cb_k_bfp8, 4);
}
