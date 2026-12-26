// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0

// Union-of-experts down projection (TRISC) (fused_decode/union.py ExpertDownUnion): one DST acquire holds this core's
// `cols` output tiles; per union expert e (one weight block of cols segments: this core's columns of the expert,
// contiguous, kernels/stream_down_union_reader.cpp) every column c accumulates in0 segment e . W_e[:, c] into DST c
// (custom_mm, [rows, 32] in0 tiles, LoFi, FP32 accumulation; split accumulators merged with the last expert).

#include <cstdint>

#include "api/compute/common.h"
#include "api/compute/compute_kernel_api.h"
#include "api/compute/experimental/custom_mm.h"
#include "api/compute/pack.h"
#ifdef UNION_SPLIT
// exact top-1 expert layers (GPT_OSS_DECODE_SPLIT_RANKS): per column one cb_w page (an exact expert's BFP4 small part +
// bias, or the GPTQ-rounded part) and, for an exact expert (bit e of the router's mask, through the mailbox), one cb_w2
// page (BFP2 big part), each a compressed custom_mm accumulated into the column's DST tile
// (kernels/stream_down_union_split_reader.cpp, fused_decode/mxfp4_split.py down_sequences)
#include "api/compute/experimental/compressed_custom_mm.h"
#include "split_meta.hpp"
#endif

void kernel_main() {
    constexpr uint32_t cb_in0 = get_compile_time_arg_val(0);
    constexpr uint32_t cb_w = get_compile_time_arg_val(1);
    constexpr uint32_t cb_out = get_compile_time_arg_val(2);
    constexpr uint32_t seg_tiles = get_compile_time_arg_val(3);
    constexpr uint32_t cols = get_compile_time_arg_val(4);
    static_assert(cols <= 4, "the output tiles of a core stay in DST (4 FP32 tiles)");
#ifdef ROW_HALVES
    // 16 rows as two [8, 32] halves (DFLASH_B1_LOOK16): in0 rings cb_in0 (rows 0-7) and UNION_IN0B_CB (rows 8-15);
    // column c accumulates in DST c (half 0) and cols + c (half 1): full-sync DST (8 FP32 tiles)
    static_assert(ROW_HALVES == 2, "two halves");
    constexpr uint32_t hb = cols;  // DST offset of half 1
#endif
#ifdef D_NCOLS_ARG
    const uint32_t ncols = get_arg_val<uint32_t>(0);  // balanced down layout: this core's columns (<= cols)
#else
    constexpr uint32_t ncols = cols;
#endif

#ifdef UNION_SPLIT
    constexpr uint32_t cb_w2 = get_compile_time_arg_val(5);
    constexpr uint32_t kt4 = get_compile_time_arg_val(6);
    constexpr uint32_t kt2 = get_compile_time_arg_val(7);
    constexpr uint32_t n4 = get_compile_time_arg_val(8);
    constexpr uint32_t n2 = get_compile_time_arg_val(9);
    static constexpr auto meta4 = split_meta::cta_array<10, n4>();
    static constexpr auto meta2 = split_meta::cta_array<10 + n4, n2>();
    const uint32_t meta4_addr = reinterpret_cast<uint32_t>(meta4.data());
    const uint32_t meta2_addr = reinterpret_cast<uint32_t>(meta2.data());
    constexpr bool transpose = true;
    constexpr auto dest_layout = CustomMmDestLayout::Default;  // accumulates over the union in DST directly
    compressed_custom_mm_block_init<transpose, dest_layout>(cb_in0, cb_w, cb_out);
#else
#ifdef W_TRANSPOSED
    constexpr bool transpose = true;  // weights in transposed BFP4 tiles (GPT_OSS_DECODE_SPLIT_NATIVE)
#else
    constexpr bool transpose = false;
#endif
    constexpr auto dest_layout = CustomMmDestLayout::DefaultSplitAcc;
    custom_mm_block_init<transpose, dest_layout>(cb_in0, cb_w, cb_out);
#endif

    uint32_t num_sel = 0;
    UNPACK(num_sel = ckernel::mailbox_read(ckernel::ThreadId::BriscThreadId));
    MATH(num_sel = ckernel::mailbox_read(ckernel::ThreadId::BriscThreadId));
    PACK(num_sel = ckernel::mailbox_read(ckernel::ThreadId::BriscThreadId));
#ifdef UNION_SPLIT
    uint32_t xmask = 0;
    UNPACK(xmask = ckernel::mailbox_read(ckernel::ThreadId::BriscThreadId));
    MATH(xmask = ckernel::mailbox_read(ckernel::ThreadId::BriscThreadId));
    PACK(xmask = ckernel::mailbox_read(ckernel::ThreadId::BriscThreadId));
#endif

    tile_regs_acquire();
    // union expert e (processing order) from weight CB wcb, accumulated into DST 0 .. cols - 1
    auto expert = [&](uint32_t e, uint32_t wcb, uint32_t wcb2) {
        (void)wcb2;
        cb_wait_front(cb_in0, seg_tiles);  // slot e's activation (a ring: the writer pushes slot by slot)
#ifdef ROW_HALVES
        cb_wait_front(UNION_IN0B_CB, seg_tiles);
#endif
#ifdef UNION_SPLIT
        const bool exact = (xmask >> e) & 1;
        for (uint32_t c = 0; c < ncols; ++c) {
            cb_wait_front(wcb, 1);
            compressed_custom_mm_block<dest_layout>(cb_in0, wcb, meta4_addr, c, kt4);
#ifdef ROW_HALVES
            compressed_custom_mm_block<dest_layout>(UNION_IN0B_CB, wcb, meta4_addr, hb + c, kt4);
#endif
            cb_pop_front(wcb, 1);
            if (exact) {
                cb_wait_front(wcb2, 1);
                compressed_custom_mm_block<dest_layout>(cb_in0, wcb2, meta2_addr, c, kt2);
#ifdef ROW_HALVES
                compressed_custom_mm_block<dest_layout>(UNION_IN0B_CB, wcb2, meta2_addr, hb + c, kt2);
#endif
                cb_pop_front(wcb2, 1);
            }
        }
        cb_pop_front(cb_in0, seg_tiles);
#ifdef ROW_HALVES
        cb_pop_front(UNION_IN0B_CB, seg_tiles);
#endif
        return;
#endif
        cb_wait_front(wcb, cols * seg_tiles);
        for (uint32_t c = 0; c < ncols; ++c) {
            if (e + 1 == num_sel) {
                custom_mm_block<dest_layout>(cb_in0, wcb, 0, c * seg_tiles, c, seg_tiles);
#ifdef ROW_HALVES
                custom_mm_block<dest_layout>(UNION_IN0B_CB, wcb, 0, c * seg_tiles, hb + c, seg_tiles);
#endif
            } else {
                custom_mm_block<dest_layout, false>(cb_in0, wcb, 0, c * seg_tiles, c, seg_tiles);
#ifdef ROW_HALVES
                custom_mm_block<dest_layout, false>(UNION_IN0B_CB, wcb, 0, c * seg_tiles, hb + c, seg_tiles);
#endif
            }
        }
        cb_pop_front(wcb, cols * seg_tiles);
        cb_pop_front(cb_in0, seg_tiles);
#ifdef ROW_HALVES
        cb_pop_front(UNION_IN0B_CB, seg_tiles);
#endif
    };
    uint32_t e = 0;
#ifdef MOE_PRED
    // the predicted experts' blocks (MOE_PRED_CB, prefetched before the union was known): hit bit k from the writer
    uint32_t hits = 0;
    UNPACK(hits = ckernel::mailbox_read(ckernel::ThreadId::BriscThreadId));
    MATH(hits = ckernel::mailbox_read(ckernel::ThreadId::BriscThreadId));
    PACK(hits = ckernel::mailbox_read(ckernel::ThreadId::BriscThreadId));
    for (uint32_t k = 0; k < MOE_PRED; ++k) {
        if ((hits >> k) & 1) {
#ifdef UNION_SPLIT
            expert(e, MOE_PRED_CB, MOE_PRED_CB2);  // (BFP2 pages used only when exact; else skipped)
            if (!((xmask >> e) & 1)) {
                cb_wait_front(MOE_PRED_CB2, ncols);
                cb_pop_front(MOE_PRED_CB2, ncols);
            }
#else
            expert(e, MOE_PRED_CB, MOE_PRED_CB);
#endif
            ++e;
        } else {
#ifdef UNION_SPLIT
            cb_wait_front(MOE_PRED_CB, ncols);
            cb_pop_front(MOE_PRED_CB, ncols);
            cb_wait_front(MOE_PRED_CB2, ncols);
            cb_pop_front(MOE_PRED_CB2, ncols);
#else
            cb_wait_front(MOE_PRED_CB, cols * seg_tiles);
            cb_pop_front(MOE_PRED_CB, cols * seg_tiles);
#endif
        }
    }
#endif
#ifndef UNION_SPLIT
    constexpr uint32_t cb_w2 = cb_w;  // (unused without the split streams)
#endif
    for (; e < num_sel; ++e) {
        expert(e, cb_w, cb_w2);
    }
    tile_regs_commit();
    tile_regs_wait();
#ifdef ROW_HALVES
    for (uint32_t c = 0; c < ncols; ++c) {
        cb_reserve_back(cb_out, 2);
        pack_tile(c, cb_out);
        pack_tile(hb + c, cb_out);
        cb_push_back(cb_out, 2);
    }
#else
    for (uint32_t c = 0; c < ncols; ++c) {
        cb_reserve_back(cb_out, 1);
        pack_tile(c, cb_out);
        cb_push_back(cb_out, 1);
    }
#endif
    tile_regs_release();
#ifdef UNION_SPLIT
    compressed_custom_mm_block_uninit<dest_layout>(cb_out);
#else
    custom_mm_block_uninit<dest_layout>(cb_out);
#endif
}
