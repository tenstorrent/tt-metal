// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0
//
// NCRISC (NOC1) reader for ct2_p6_cross_sdpa (72/80 cores, 1 (b, h) head per core, reuses compute_dec_cross_sdpa.cpp!):
// - Reads tv_lens, cross_pt[b], cqn_scaled (4 tiles), and pcq[b, h*4..h*4+3] (4 full BF16 tiles) in ONE startup burst!
// - Writes cpos = tv_lens[b] - 1 into cb_cur_pos[0] so compute_dec_cross_sdpa.cpp (KV=1, FUSE_QNORM=1, SEQS_PER_CORE=1, core_id=0)
//   runs unmodified!
// - 50/50 NOC0/NOC1 load balance: even cid streams cross_k -> cb_k, odd cid streams cross_v -> cb_v.

#include <cstdint>
#include "api/dataflow/dataflow_api.h"

FORCE_INLINE void fill_words_fast(uint32_t addr, uint32_t n_u32, uint32_t val) {
    uint32_t* p = reinterpret_cast<uint32_t*>(addr);
    #pragma GCC unroll 8
    for (uint32_t i = 0; i < n_u32; ++i) {
        p[i] = val;
    }
}

FORCE_INLINE void build_tail_mask_tile_p6(uint32_t addr, uint32_t rem) {
    uint16_t* p = reinterpret_cast<uint16_t*>(addr);
    constexpr uint16_t NEG_MASK = 0xC61Cu;  // -10000.0f in BF16
    // Fill all 16 rows of faces 0 & 1 (covers all S_p <= 16 prompt tokens) and zero faces 2 & 3!
    for (uint32_t r = 0; r < 16u; ++r) {
        uint16_t* row = p + r * 16u;
        for (uint32_t c = 0; c < 16u; ++c) {
            row[c] = (c <= rem) ? 0u : NEG_MASK;
        }
    }
    uint16_t* f1 = p + 256u;
    for (uint32_t r = 0; r < 16u; ++r) {
        uint16_t* row = f1 + r * 16u;
        for (uint32_t c = 0; c < 16u; ++c) {
            row[c] = ((16u + c) <= rem) ? 0u : NEG_MASK;
        }
    }
    fill_words_fast(addr + 1024u, 256u, 0u);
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
    constexpr uint32_t H              = get_compile_time_arg_val(0);
    constexpr uint32_t TV_PAGE_BYTES  = get_compile_time_arg_val(1);
    constexpr uint32_t PT_PAGE_BYTES  = get_compile_time_arg_val(2);
    constexpr uint32_t K_TILE_BYTES   = get_compile_time_arg_val(3);
    constexpr uint32_t V_TILE_BYTES   = get_compile_time_arg_val(4);
    constexpr uint32_t ONE_PAIR       = get_compile_time_arg_val(5);

    constexpr auto k_args   = TensorAccessorArgs<6>();
    constexpr auto v_args   = TensorAccessorArgs<k_args.next_compile_time_args_offset()>();
    constexpr auto pt_args  = TensorAccessorArgs<v_args.next_compile_time_args_offset()>();
    constexpr auto tv_args  = TensorAccessorArgs<pt_args.next_compile_time_args_offset()>();
    constexpr auto q_args   = TensorAccessorArgs<tv_args.next_compile_time_args_offset()>();
    constexpr auto qn_args  = TensorAccessorArgs<q_args.next_compile_time_args_offset()>();

    const uint32_t k_addr   = get_arg_val<uint32_t>(0);
    const uint32_t v_addr   = get_arg_val<uint32_t>(1);
    const uint32_t pt_addr  = get_arg_val<uint32_t>(2);
    const uint32_t tv_addr  = get_arg_val<uint32_t>(3);
    const uint32_t q_addr   = get_arg_val<uint32_t>(4);
    const uint32_t qn_addr  = get_arg_val<uint32_t>(5);
    const uint32_t cid      = get_arg_val<uint32_t>(6);

    const uint32_t b = cid / H;
    const uint32_t h = cid % H;

    constexpr uint32_t cb_q_in    = tt::CBIndex::c_0;
    constexpr uint32_t cb_k       = tt::CBIndex::c_1;
    constexpr uint32_t cb_v       = tt::CBIndex::c_2;
    constexpr uint32_t cb_cur_pos = tt::CBIndex::c_3;
    constexpr uint32_t cb_mask    = tt::CBIndex::c_4;
    constexpr uint32_t cb_scaler  = tt::CBIndex::c_5;
    constexpr uint32_t cb_pt      = tt::CBIndex::c_6;
    constexpr uint32_t cb_qn      = tt::CBIndex::c_8;
    constexpr uint32_t bf16_bytes = 2048u;
    constexpr uint32_t WT_Q       = H * 4u;

    const auto k_acc  = TensorAccessor(k_args,  k_addr,  K_TILE_BYTES);
    const auto v_acc  = TensorAccessor(v_args,  v_addr,  V_TILE_BYTES);
    const auto pt_acc = TensorAccessor(pt_args, pt_addr, PT_PAGE_BYTES);
    const auto tv_acc = TensorAccessor(tv_args, tv_addr, TV_PAGE_BYTES);
    const auto q_acc  = TensorAccessor(q_args,  q_addr,  bf16_bytes);
    const auto qn_acc = TensorAccessor(qn_args, qn_addr, bf16_bytes);

    // 1. Issue ALL startup reads concurrently in ONE burst!
    cb_reserve_back(cb_cur_pos, 1);
    const uint32_t pos_l1 = get_write_ptr(cb_cur_pos);
    noc_async_read(tv_acc.get_noc_addr(0), pos_l1, TV_PAGE_BYTES);

    cb_reserve_back(cb_pt, 1);
    const uint32_t pt_l1 = get_write_ptr(cb_pt);
    noc_async_read(pt_acc.get_noc_addr(b), pt_l1, PT_PAGE_BYTES);

    cb_reserve_back(cb_qn, 4);
    const uint32_t qn_l1 = get_write_ptr(cb_qn);
    for (uint32_t ki = 0; ki < 4u; ++ki) {
        const uint32_t k = (ki + cid) & 3u;
        noc_async_read_page(k, qn_acc, qn_l1 + k * bf16_bytes);
    }

    cb_reserve_back(cb_q_in, 4);
    const uint32_t q_l1 = get_write_ptr(cb_q_in);
    const uint32_t q_base = b * WT_Q + h * 4u;
    for (uint32_t ki = 0; ki < 4u; ++ki) {
        const uint32_t k = (ki + cid) & 3u;
        noc_async_read_page(q_base + k, q_acc, q_l1 + k * bf16_bytes);
    }

    cb_reserve_back(cb_scaler, 1);
    fill_words_fast(get_write_ptr(cb_scaler), 512u, ONE_PAIR);
    cb_push_back(cb_scaler, 1);

    noc_async_read_barrier();

    // Convert tv_lens[b] -> cpos = tv_lens[b] - 1 and write into slot 0 for TRISC!
    volatile tt_l1_ptr int32_t* pos_ptr = reinterpret_cast<volatile tt_l1_ptr int32_t*>(pos_l1);
    const int32_t tv_val = pos_ptr[b];
    const int32_t pos_val = (tv_val > 0) ? (tv_val - 1) : -1;
    pos_ptr[0] = pos_val;

    cb_push_back(cb_cur_pos, 1);
    cb_push_back(cb_qn, 4);
    cb_push_back(cb_q_in, 4);

    if (pos_val < 0) {
        return;
    }

    const uint32_t cpos = static_cast<uint32_t>(pos_val);
    const uint32_t n_tiles = (cpos >> 5) + 1u;
    const uint32_t n_blocks = (n_tiles + 1u) >> 1;
    const uint32_t rem = cpos & 31u;

    if (rem != 31u) {
        cb_reserve_back(cb_mask, 1);
        build_tail_mask_tile_p6(get_write_ptr(cb_mask), rem);
        cb_push_back(cb_mask, 1);
    }

    const volatile tt_l1_ptr int32_t* pt_row = reinterpret_cast<const volatile tt_l1_ptr int32_t*>(pt_l1);
    if ((cid & 1u) == 0u) {
        stream_single_head<H, K_TILE_BYTES, cb_k>(k_acc, pt_row, h, n_tiles, n_blocks);
    } else {
        stream_single_head<H, V_TILE_BYTES, cb_v>(v_acc, pt_row, h, n_tiles, n_blocks);
    }
}
