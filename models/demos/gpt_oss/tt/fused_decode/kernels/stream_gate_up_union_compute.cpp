// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0

// Union-of-experts gate|up matmul + GPT-OSS SwiGLU (TRISC) for the multi-row decode MoE (DFlash verify;
// fused_decode/union.py ExpertGateUpUnion). As kernels/stream_gate_up_compute.cpp on [rows, 32] activation tiles, for
// the U union experts (count from BRISC through the mailboxes); each SwiGLU row is scaled by that row's routing
// weight of the expert: tile i of cb_sc holds w[r][i] in row r, loaded into DST 2 by a 1-tile matmul with the
// identity tile (exact: BFP4 0 / 1, the weight format, so no unpacker format switch) and multiplied in.

#include <cstdint>

#include "api/compute/common.h"
#include "api/compute/compute_kernel_api.h"
#include "api/compute/eltwise_binary_sfpu.h"
#include "api/compute/eltwise_unary/binop_with_scalar.h"
#include "api/compute/eltwise_unary/clamp.h"
#include "api/compute/eltwise_unary/eltwise_unary.h"
#include "api/compute/experimental/custom_mm.h"
#include "api/compute/pack.h"
#ifdef UNION_SPLIT
// exact top-1 expert layers (GPT_OSS_DECODE_SPLIT_RANKS, fused_decode/mxfp4_split.py): per column the compressed
// custom_mm on the BFP4 page (exact small part + bias, or the GPTQ-rounded part) and, for an exact expert (bit e of the
// router's mask, through the mailbox), on the BFP2 page into the same DST tile (kernels/stream_gate_up_compute.cpp)
#include "api/compute/experimental/compressed_custom_mm.h"
#include "api/compute/reconfig_data_format.h"
#include "split_meta.hpp"
#endif

#ifdef ROW_HALVES
// 16 rows as two [8, 32] halves (DFLASH_B1_LOOK16): in0 cb_x (rows 0-7) and UNION_X2_CB (rows 8-15); per pair the
// half-0 gate / up / row weights in DST 0 / 1 / 2, half 1's in DST 3 / 4 / 5 (full-sync DST: 8 FP32 tiles), each
// weight column unpacked once per half while it is at the CB front; SFPU passes over 8 rows
constexpr uint32_t kRowIters = 4;
#else
constexpr uint32_t kRowIters = ROWS <= 4 ? 2 : ROWS / 2;
#endif
ALWI void clamp_rows(uint32_t idst, uint32_t lo, uint32_t hi) {
    MATH(SFPU_UNARY_CALL(
        DST_SYNC_MODE, DST_ACCUM_MODE, calculate_clamp, (APPROX, kRowIters), idst, VectorMode::R, lo, hi));
}
template <int OP>
ALWI void scalar_rows(uint32_t idst, uint32_t s) {
    MATH(SFPU_UNARY_CALL(
        DST_SYNC_MODE,
        DST_ACCUM_MODE,
        calculate_binop_with_scalar,
        (APPROX, OP, kRowIters, DST_ACCUM_MODE),
        idst,
        VectorMode::R,
        s));
}
ALWI void silu_rows(uint32_t idst) {
    MATH(SFPU_UNARY_CALL(
        DST_SYNC_MODE, DST_ACCUM_MODE, calculate_silu, (DST_ACCUM_MODE, kRowIters), idst, VectorMode::R));
}
ALWI void mul_rows(uint32_t a, uint32_t b, uint32_t out) {
    MATH((SFPU_BINARY_CALL(
        DST_SYNC_MODE,
        DST_ACCUM_MODE,
        calculate_sfpu_binary_mul,
        (APPROX, ckernel::BinaryOp::MUL, kRowIters, DST_ACCUM_MODE),
        a,
        b,
        out,
        VectorMode::R)));
}

void kernel_main() {
    constexpr uint32_t cb_x = get_compile_time_arg_val(0);
    constexpr uint32_t cb_w = get_compile_time_arg_val(1);
    constexpr uint32_t cb_act = get_compile_time_arg_val(2);
    constexpr uint32_t kt = get_compile_time_arg_val(3);
    constexpr uint32_t pairs = get_compile_time_arg_val(4);
    constexpr uint32_t limit = get_compile_time_arg_val(5);      // float bits
    constexpr uint32_t neg_limit = get_compile_time_arg_val(6);  // float bits
    constexpr uint32_t neg_big = get_compile_time_arg_val(7);    // float bits (no lower clamp on the gate)
    constexpr uint32_t alpha = get_compile_time_arg_val(8);      // float bits
    constexpr uint32_t inv_alpha = get_compile_time_arg_val(9);  // float bits
    constexpr uint32_t one = get_compile_time_arg_val(10);       // float bits
    constexpr uint32_t cb_sc = get_compile_time_arg_val(11);
    constexpr uint32_t cb_id = get_compile_time_arg_val(12);

#ifdef UNION_SPLIT
    constexpr uint32_t cb_w2 = get_compile_time_arg_val(13);
    constexpr uint32_t kt4 = get_compile_time_arg_val(14);
    constexpr uint32_t kt2 = get_compile_time_arg_val(15);
    constexpr uint32_t n4 = get_compile_time_arg_val(16);
    constexpr uint32_t n2 = get_compile_time_arg_val(17);
    static constexpr auto meta4 = split_meta::cta_array<18, n4>();
    static constexpr auto meta2 = split_meta::cta_array<18 + n4, n2>();
    const uint32_t meta4_addr = reinterpret_cast<uint32_t>(meta4.data());
    const uint32_t meta2_addr = reinterpret_cast<uint32_t>(meta2.data());
    constexpr bool transpose = true;                           // the split streams' tiles are stored transposed
    constexpr auto dest_layout = CustomMmDestLayout::Default;  // as the one-user split decode stream
    compressed_custom_mm_block_init<transpose, dest_layout>(cb_x, cb_w, cb_act);
#else
#ifdef W_TRANSPOSED
    // weights in transposed BFP4 tiles (the GPTQ-rounded decode streams, GPT_OSS_DECODE_SPLIT_NATIVE): custom_mm
    // transposes them back on unpack; the identity tile of the row-weight matmul is symmetric
    constexpr bool transpose = true;
#else
    constexpr bool transpose = false;
#endif
    constexpr auto dest_layout = CustomMmDestLayout::DefaultSplitAcc;
    custom_mm_block_init<transpose, dest_layout>(cb_x, cb_w, cb_act);
#endif

    uint32_t num_sel = 0;
    UNPACK(num_sel = ckernel::mailbox_read(ckernel::ThreadId::BriscThreadId));
    MATH(num_sel = ckernel::mailbox_read(ckernel::ThreadId::BriscThreadId));
    PACK(num_sel = ckernel::mailbox_read(ckernel::ThreadId::BriscThreadId));
#ifdef UNION_SPLIT
    uint32_t xmask = 0;  // union slots read exactly (the writer forwards the router's mask)
    UNPACK(xmask = ckernel::mailbox_read(ckernel::ThreadId::BriscThreadId));
    MATH(xmask = ckernel::mailbox_read(ckernel::ThreadId::BriscThreadId));
    PACK(xmask = ckernel::mailbox_read(ckernel::ThreadId::BriscThreadId));
#endif

    cb_wait_front(cb_x, kt);
#ifdef ROW_HALVES
    cb_wait_front(UNION_X2_CB, kt);
#endif
    cb_wait_front(cb_id, 1);
    // one union expert (processing index e) from weight CB wcb (UNION_SPLIT: BFP4 pages from wcb, BFP2 pages from wcb2)
#ifdef ROW_HALVES
    auto expert = [&](uint32_t e, uint32_t wcb, uint32_t wcb2) {
        (void)wcb2;
        for (uint32_t p = 0; p < pairs; ++p) {
            tile_regs_acquire();
#ifdef UNION_SPLIT
            for (uint32_t d = 0; d < 2; ++d) {  // gate column -> DST 0 / 3, up column -> DST 1 / 4
                cb_wait_front(wcb, 1);
                compressed_custom_mm_block<dest_layout>(cb_x, wcb, meta4_addr, d, kt4);
                compressed_custom_mm_block<dest_layout>(UNION_X2_CB, wcb, meta4_addr, 3 + d, kt4);
                cb_pop_front(wcb, 1);
                if ((xmask >> e) & 1) {
                    cb_wait_front(wcb2, 1);
                    compressed_custom_mm_block<dest_layout>(cb_x, wcb2, meta2_addr, d, kt2);
                    compressed_custom_mm_block<dest_layout>(UNION_X2_CB, wcb2, meta2_addr, 3 + d, kt2);
                    cb_pop_front(wcb2, 1);
                }
            }
            reconfig_data_format_srca(cb_id);
#else
            for (uint32_t d = 0; d < 2; ++d) {
                cb_wait_front(wcb, kt);
                custom_mm_block<dest_layout>(cb_x, wcb, 0, 0, d, kt);
                custom_mm_block<dest_layout>(UNION_X2_CB, wcb, 0, 0, 3 + d, kt);
                cb_pop_front(wcb, kt);
            }
#endif
            custom_mm_block_init_short<transpose, dest_layout>(cb_sc, cb_id, cb_act);
            custom_mm_block<dest_layout>(cb_sc, cb_id, 2 * e, 0, 2, 1);      // row weights, rows 0-7
            custom_mm_block<dest_layout>(cb_sc, cb_id, 2 * e + 1, 0, 5, 1);  // rows 8-15
            for (uint32_t h = 0; h < 2; ++h) {
                const uint32_t g = 3 * h;
#ifdef DENSE_SILU
                silu_tile_init();
                silu_rows(g);
#else
                clamp_tile_init();
                clamp_rows(g, neg_big, limit);
                clamp_rows(g + 1, neg_limit, limit);
                binop_with_scalar_tile_init();
                scalar_rows<MUL_UNARY>(g, alpha);
                scalar_rows<ADD_UNARY>(g + 1, one);
                silu_tile_init();
                silu_rows(g);
                binop_with_scalar_tile_init();
                scalar_rows<MUL_UNARY>(g, inv_alpha);
#endif
                mul_binary_tile_init();
                mul_rows(g, g + 1, g);
                mul_rows(g, g + 2, g);
            }
            tile_regs_commit();

            cb_reserve_back(cb_act, 2);
            tile_regs_wait();
            pack_tile(0, cb_act);
            pack_tile(3, cb_act);
            tile_regs_release();
            cb_push_back(cb_act, 2);

#ifdef UNION_SPLIT
            compressed_custom_mm_block_init_short<transpose, dest_layout>(cb_x, wcb, cb_act);
#else
            custom_mm_block_init_short<transpose, dest_layout>(cb_x, wcb, cb_act);
#endif
        }
    };
#else
    auto expert = [&](uint32_t e, uint32_t wcb, uint32_t wcb2) {
        (void)wcb2;
        for (uint32_t p = 0; p < pairs; ++p) {
            tile_regs_acquire();
#ifdef UNION_SPLIT
            for (uint32_t d = 0; d < 2; ++d) {  // gate column -> DST 0, up column -> DST 1
                cb_wait_front(wcb, 1);
                compressed_custom_mm_block<dest_layout>(cb_x, wcb, meta4_addr, d, kt4);
                cb_pop_front(wcb, 1);
                if ((xmask >> e) & 1) {  // (the writer sends the mask in processing order)
                    cb_wait_front(wcb2, 1);
                    compressed_custom_mm_block<dest_layout>(cb_x, wcb2, meta2_addr, d, kt2);
                    cb_pop_front(wcb2, 1);
                }
            }
#else
            cb_wait_front(wcb, kt);
            custom_mm_block<dest_layout>(cb_x, wcb, 0, 0, 0, kt);
            cb_pop_front(wcb, kt);
            cb_wait_front(wcb, kt);
            custom_mm_block<dest_layout>(cb_x, wcb, 0, 0, 1, kt);
            cb_pop_front(wcb, kt);
#endif
#ifdef UNION_SPLIT
            // the compressed custom_mm leaves srcA (custom_mm's weight operand) in its last tile's format
            reconfig_data_format_srca(cb_id);
#endif
            custom_mm_block_init_short<transpose, dest_layout>(cb_sc, cb_id, cb_act);
            custom_mm_block<dest_layout>(cb_sc, cb_id, e, 0, 2, 1);  // row weights

#ifdef DENSE_SILU
            // Plain SwiGLU (dense MLP, e.g. the DFlash drafter): silu(g) * u.
            silu_tile_init();
            silu_rows(0);
#else
            clamp_tile_init();
            clamp_rows(0, neg_big, limit);
            clamp_rows(1, neg_limit, limit);
            binop_with_scalar_tile_init();
            scalar_rows<MUL_UNARY>(0, alpha);
            scalar_rows<ADD_UNARY>(1, one);
            silu_tile_init();
            silu_rows(0);
            binop_with_scalar_tile_init();
            scalar_rows<MUL_UNARY>(0, inv_alpha);
#endif
            mul_binary_tile_init();
            mul_rows(0, 1, 0);
            mul_rows(0, 2, 0);
            tile_regs_commit();

            cb_reserve_back(cb_act, 1);
            tile_regs_wait();
            pack_tile(0, cb_act);
            tile_regs_release();
            cb_push_back(cb_act, 1);

#ifdef UNION_SPLIT
            compressed_custom_mm_block_init_short<transpose, dest_layout>(cb_x, wcb, cb_act);
#else
            custom_mm_block_init_short<transpose, dest_layout>(cb_x, wcb, cb_act);
#endif
        }
    };
#endif
#ifdef ROW_HALVES
    constexpr uint32_t sc_per = 2;  // scale tiles per expert
#else
    constexpr uint32_t sc_per = 1;
#endif
#ifndef UNION_SPLIT
    constexpr uint32_t cb_w2 = cb_w;  // (unused without the split streams)
#endif
    uint32_t e = 0;
#ifdef MOE_PRED
    // the P predicted experts' columns come in MOE_PRED_CB (prefetched by the reader before the union was known);
    // hit bit k (writer, mailbox): prediction k was routed and is processed now, else its columns are skipped
    uint32_t hits = 0;
    UNPACK(hits = ckernel::mailbox_read(ckernel::ThreadId::BriscThreadId));
    MATH(hits = ckernel::mailbox_read(ckernel::ThreadId::BriscThreadId));
    PACK(hits = ckernel::mailbox_read(ckernel::ThreadId::BriscThreadId));
    for (uint32_t k = 0; k < MOE_PRED; ++k) {
        if ((hits >> k) & 1) {
            cb_wait_front(cb_sc, sc_per * (e + 1));
#ifdef UNION_SPLIT
            // prediction k's BFP4 pages in MOE_PRED_CB and BFP2 pages in MOE_PRED_CB2 (filled only when its exact parts
            // were prefetched: kept, it is then exact; else the pages are skipped)
            compressed_custom_mm_block_init_short<transpose, dest_layout>(cb_x, MOE_PRED_CB, cb_act);
            expert(e, MOE_PRED_CB, MOE_PRED_CB2);
            if (!((xmask >> e) & 1)) {
                cb_wait_front(MOE_PRED_CB2, 2 * pairs);
                cb_pop_front(MOE_PRED_CB2, 2 * pairs);
            }
#else
            custom_mm_block_init_short<transpose, dest_layout>(cb_x, MOE_PRED_CB, cb_act);
            expert(e, MOE_PRED_CB, MOE_PRED_CB);
#endif
            ++e;
        } else {
#ifdef UNION_SPLIT
            cb_wait_front(MOE_PRED_CB, 2 * pairs);
            cb_pop_front(MOE_PRED_CB, 2 * pairs);
            cb_wait_front(MOE_PRED_CB2, 2 * pairs);
            cb_pop_front(MOE_PRED_CB2, 2 * pairs);
#else
            cb_wait_front(MOE_PRED_CB, 2 * pairs * kt);
            cb_pop_front(MOE_PRED_CB, 2 * pairs * kt);
#endif
        }
    }
#ifdef UNION_SPLIT
    compressed_custom_mm_block_init_short<transpose, dest_layout>(cb_x, cb_w, cb_act);
#else
    custom_mm_block_init_short<transpose, dest_layout>(cb_x, cb_w, cb_act);
#endif
#endif
    for (; e < num_sel; ++e) {
        cb_wait_front(cb_sc, sc_per * (e + 1));  // the writer pushes the scale tiles expert by expert
        expert(e, cb_w, cb_w2);
    }
    cb_pop_front(cb_x, kt);
#ifdef ROW_HALVES
    cb_pop_front(UNION_X2_CB, kt);
#endif
    cb_pop_front(cb_sc, sc_per * num_sel);
    cb_pop_front(cb_id, 1);
#ifdef UNION_SPLIT
    compressed_custom_mm_block_uninit<dest_layout>(cb_act);
#else
    custom_mm_block_uninit<dest_layout>(cb_act);
#endif
}
