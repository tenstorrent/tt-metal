// SPDX-FileCopyrightText: © 2026 Tenstorrent Inc.
// SPDX-License-Identifier: Apache-2.0
//
// spl_r4_compute.cpp — Radix-4 fused-r2-stages Stockham butterfly.
//
// Phase 2e: replaces spl_compute.cpp's radix-2 butterfly with a 4-in / 4-out
// butterfly that fuses two consecutive r2 DIT stages into one r4 step.
// Halves the stage count in the reader, halving per-stage DMA + CB sync.
//
// ─── ALGORITHM ────────────────────────────────────────────────────────────
// Per butterfly, inputs are 4 complex values and 3 complex twiddles:
//
//   a=x0, b=x1, c=x2, d=x3        (positions lo, lo+S, lo+2S, lo+3S)
//   w_half    = exp(-pi i k / S)
//   w_quarter = exp(-pi i k / (2S))
//   w_q_nj    = w_quarter * (-j)
//
// Butterfly (verified bit-identical to numpy.fft.fft in
// test_radix4_reference.py):
//
//   bw  = b * w_half                  ← cmul #1
//   a1  = a + bw;   b1 = a - bw       ← 2 complex add/sub
//   dw  = d * w_half                  ← cmul #2  (bw CB reused)
//   c1  = c + dw;   d1 = c - dw       ← 2 complex add/sub
//   c1w = c1 * w_quarter              ← cmul #3  (bw/dw CB reused)
//   a2  = a1 + c1w; c2 = a1 - c1w     ← pushed to Y_OUT slots 0 and 2
//   d1w = d1 * w_q_nj                 ← cmul #4  (bw/dw/c1w CB reused)
//   b2  = b1 + d1w; d2 = b1 - d1w     ← pushed to Y_OUT slots 1 and 3
//   push Y_OUT (4 slots)
//
// ─── CB BUDGET ────────────────────────────────────────────────────────────
// See spl_r4_program_spec.hpp; totals 31 of WH's 32-CB budget.
//
// ─── WHY pack_tile<true, oi> ──────────────────────────────────────────────
// Y_OUT is a multi-slot CB (4 slots per butterfly).  We write slot 0 (y0),
// then 2 (y2), then 1 (y1), then 3 (y3) because the natural compute order
// uses (a1, c1w) pair before (b1, d1w) pair.  Default pack_tile<false>
// auto-advances the write pointer (ignoring the `oi` arg); that produces
// an interleaved layout the reader can't gather correctly.  We use
// pack_tile<true, oi=slot> for absolute-indexed writes so slot order is
// deterministic.

#include <cstdint>
#include "api/compute/common.h"
#include "api/compute/tile_move_copy.h"
#include "api/compute/eltwise_binary.h"
#include "api/compute/eltwise_unary/eltwise_unary.h"
#include "api/compute/eltwise_binary_sfpu.h"
#include "api/compute/compute_kernel_api.h"
#include "api/dataflow/dataflow_buffer.h"
#include "experimental/kernel_args.h"

constexpr uint32_t LOG2_N = get_arg(args::log2_N);
constexpr uint32_t NUM_TILES = get_arg(args::num_tiles_per_row);
constexpr uint32_t kMaxInTileR4Stages = 5u;    // log4(1024) = 5
constexpr uint32_t IN_TILE_R4_STAGES =
    ((LOG2_N / 2u) < kMaxInTileR4Stages) ? (LOG2_N / 2u) : kMaxInTileR4Stages;
constexpr uint32_t CROSS_TILE_R4_STAGES = (LOG2_N / 2u) - IN_TILE_R4_STAGES;
// (LOG2_N & 1u) == 1u form triggers -Werror=tautological-compare when
// LOG2_N is a compile-time even constant (e.g. 12 for N=4096).  The modulo
// form carries the same semantics without the warning.
constexpr bool HAS_R2_CLEANUP = (LOG2_N % 2u) != 0u;

// COUNTING MODEL (4-tile batched r4):
// Each compute call processes 1024 r4 element-butterflies via SFPU
// vectorization over a full 1024-elem tile.  The reader packs:
//   - In-tile stage: 4 tiles' worth of butterflies (4 × 256 = 1024
//     element-bflys) into X0..X3 CBs.  100% SFPU utilization.
//   - Cross-tile stage: 1 radix-4 butterfly across 4 tiles produces
//     1024 element-bflys directly.  100% SFPU utilization.
//
// Both stage types produce exactly 1 compute call per stage (assuming
// NUM_TILES == 4; larger N where NUM_TILES > 4 would need multiple
// 4-tile batches per in-tile stage — out of scope for this commit).
//
// Total calls per batch row: IN_TILE_R4_STAGES + CROSS_TILE_R4_STAGES
//                          = LOG2_N / 2 = 6 for N=4096
// (compared to r2's 44 calls = 10 × 4 in-tile + 2 × 2 cross-tile).
// => 7x reduction in compute-call orchestration overhead.
// Phase 2f-A: NUM_TILES=2 (N=2048) and NUM_TILES=4 (N=4096) both supported.
// NUM_TILES=8 (N=8192) still requires reader cross-tile r4 loop restructure.
static_assert(
    NUM_TILES == 2u || NUM_TILES == 4u,
    "spl_r4_compute: supports NUM_TILES ∈ {2, 4} (N ∈ {2048, 4096}).");
constexpr uint32_t BUTTERFLIES_PER_ROW = IN_TILE_R4_STAGES + CROSS_TILE_R4_STAGES;

enum : uint32_t { OP_ADD = 0, OP_SUB = 1, OP_MUL = 2 };

template <uint32_t OP, typename DfbA, typename DfbB, typename DfbOut>
FORCE_INLINE void sfpu_binop_push(DfbA a, DfbB b, DfbOut out) {
    tile_regs_acquire();
    copy_init(a);
    copy_tile(a, 0, 0);
    reconfig_data_format_srca(a, b);
    copy_init(b);
    copy_tile(b, 0, 1);
    if constexpr (OP == OP_ADD) {
        add_binary_tile_init();
        add_binary_tile(0, 1, 0);
    } else if constexpr (OP == OP_SUB) {
        sub_binary_tile_init();
        sub_binary_tile(0, 1, 0);
    } else if constexpr (OP == OP_MUL) {
        mul_binary_tile_init();
        mul_binary_tile(0, 1, 0);
    }
    tile_regs_commit();
    DataflowBuffer cb_out(out);
    cb_out.reserve_back(1);
    tile_regs_wait();
    pack_tile(0, out);
    tile_regs_release();
    cb_out.push_back(1);
}

// Variant that packs to an absolute slot `OI` within an already-reserved
// multi-slot CB region.  Caller is responsible for reserve_back(N) before
// and push_back(N) after the group of slot-indexed packs.
template <uint32_t OP, uint32_t OI, typename DfbA, typename DfbB, typename DfbOut>
FORCE_INLINE void sfpu_binop_pack_at_slot(DfbA a, DfbB b, DfbOut out) {
    tile_regs_acquire();
    copy_init(a);
    copy_tile(a, 0, 0);
    reconfig_data_format_srca(a, b);
    copy_init(b);
    copy_tile(b, 0, 1);
    if constexpr (OP == OP_ADD) {
        add_binary_tile_init();
        add_binary_tile(0, 1, 0);
    } else if constexpr (OP == OP_SUB) {
        sub_binary_tile_init();
        sub_binary_tile(0, 1, 0);
    } else if constexpr (OP == OP_MUL) {
        mul_binary_tile_init();
        mul_binary_tile(0, 1, 0);
    }
    tile_regs_commit();
    tile_regs_wait();
    pack_tile<true>(0, out, OI);
    tile_regs_release();
}

// Complex multiply:  (outr, outi) = (ar + i*ai) * (br + i*bi)
// Decomposed via 4 SFPU muls + 2 add/sub, using tmp_r/tmp_i as scratch.
template <typename AR, typename AI, typename BR, typename BI, typename OutR, typename OutI>
FORCE_INLINE void cmul(AR ar, AI ai, BR br, BI bi, OutR outr, OutI outi) {
    DataflowBuffer cb_tmp_r(dfb::tmp_r);
    DataflowBuffer cb_tmp_i(dfb::tmp_i);
    // Real part: outr = ar*br - ai*bi
    sfpu_binop_push<OP_MUL>(ar, br, dfb::tmp_r);
    sfpu_binop_push<OP_MUL>(ai, bi, dfb::tmp_i);
    cb_tmp_r.wait_front(1);
    cb_tmp_i.wait_front(1);
    sfpu_binop_push<OP_SUB>(dfb::tmp_r, dfb::tmp_i, outr);
    cb_tmp_r.pop_front(1);
    cb_tmp_i.pop_front(1);
    // Imag part: outi = ar*bi + ai*br
    sfpu_binop_push<OP_MUL>(ar, bi, dfb::tmp_r);
    sfpu_binop_push<OP_MUL>(ai, br, dfb::tmp_i);
    cb_tmp_r.wait_front(1);
    cb_tmp_i.wait_front(1);
    sfpu_binop_push<OP_ADD>(dfb::tmp_r, dfb::tmp_i, outi);
    cb_tmp_r.pop_front(1);
    cb_tmp_i.pop_front(1);
}

// Phase 2f-A: r2 cleanup butterflies per row (used only when LOG2_N is odd:
// N=2048 → 1 cleanup bfly/row (NUM_TILES/2 = 1); N=8192 → 4/row).
// Each cleanup bfly is a standard r2 butterfly across one pair of tiles
// at stride N/2.  Reuses X0/X1 (as even/odd) and W_HALF (as r2 twiddle)
// and packs 2 tiles into Y_OUT slots 0,1.  Zero new CBs.
constexpr uint32_t R2_CLEANUP_BFLYS_PER_ROW = HAS_R2_CLEANUP ? (NUM_TILES / 2u) : 0u;

void kernel_main() {
    const uint32_t batch_per_core = get_arg(args::batch_per_core);

    // Phase 2f-A: N=4096 (LOG2_N=12, NUM_TILES=4) and N=2048 (LOG2_N=11,
    // NUM_TILES=2) are supported.  N=8192 (LOG2_N=13, NUM_TILES=8) still
    // requires a reader loop restructure (CROSS_TILE_R4_STAGES must iterate
    // multiple 4-tile groups) — deferred.
    static_assert(
        NUM_TILES == 2u || NUM_TILES == 4u,
        "spl_r4_compute Phase 2f-A: supports NUM_TILES ∈ {2, 4} "
        "(N ∈ {2048, 4096}).  NUM_TILES=8 (N=8192) needs reader cross-tile "
        "r4 loop to handle multiple 4-tile groups per stage — deferred.");
    static_assert(
        LOG2_N == 11u || LOG2_N == 12u,
        "spl_r4_compute Phase 2f-A: supports LOG2_N ∈ {11, 12}.  "
        "LOG2_N=11 (N=2048) uses HAS_R2_CLEANUP=true; LOG2_N=12 (N=4096) "
        "uses HAS_R2_CLEANUP=false.");
    // Cross-tile r4 stages use the SAME butterfly code as in-tile stages;
    // the reader just DMAs full tiles from different positions into X0..X3
    // rather than scattering a within-tile stride.  No kernel-side branch
    // needed, so no static_assert on CROSS_TILE_R4_STAGES.

    compute_kernel_hw_startup(dfb::x0_r, dfb::y_out_r);
    copy_init(dfb::x0_r);

    DataflowBuffer cb_x0_r(dfb::x0_r), cb_x0_i(dfb::x0_i);
    DataflowBuffer cb_x1_r(dfb::x1_r), cb_x1_i(dfb::x1_i);
    DataflowBuffer cb_x2_r(dfb::x2_r), cb_x2_i(dfb::x2_i);
    DataflowBuffer cb_x3_r(dfb::x3_r), cb_x3_i(dfb::x3_i);
    DataflowBuffer cb_wh_r(dfb::w_half_r), cb_wh_i(dfb::w_half_i);
    DataflowBuffer cb_wq_r(dfb::w_quarter_r), cb_wq_i(dfb::w_quarter_i);
    DataflowBuffer cb_wn_r(dfb::w_q_nj_r), cb_wn_i(dfb::w_q_nj_i);
    DataflowBuffer cb_y_r(dfb::y_out_r), cb_y_i(dfb::y_out_i);
    DataflowBuffer cb_a1_r(dfb::a1_r), cb_a1_i(dfb::a1_i);
    DataflowBuffer cb_b1_r(dfb::b1_r), cb_b1_i(dfb::b1_i);
    DataflowBuffer cb_c1_r(dfb::c1_r), cb_c1_i(dfb::c1_i);
    DataflowBuffer cb_d1_r(dfb::d1_r), cb_d1_i(dfb::d1_i);
    DataflowBuffer cb_tw_r(dfb::tw_r), cb_tw_i(dfb::tw_i);

    // Per-row structure (Phase 2f-A): BUTTERFLIES_PER_ROW r4 butterflies,
    // then (if HAS_R2_CLEANUP) R2_CLEANUP_BFLYS_PER_ROW r2 butterflies.
    for (uint32_t row = 0; row < batch_per_core; ++row) {
    for (uint32_t k = 0; k < BUTTERFLIES_PER_ROW; ++k) {
        // ── Wait for all 4 inputs and 3 twiddles ────────────────────────
        cb_x0_r.wait_front(1); cb_x0_i.wait_front(1);
        cb_x1_r.wait_front(1); cb_x1_i.wait_front(1);
        cb_x2_r.wait_front(1); cb_x2_i.wait_front(1);
        cb_x3_r.wait_front(1); cb_x3_i.wait_front(1);
        cb_wh_r.wait_front(1); cb_wh_i.wait_front(1);
        cb_wq_r.wait_front(1); cb_wq_i.wait_front(1);
        cb_wn_r.wait_front(1); cb_wn_i.wait_front(1);

        // ── Pass 1a: bw = x1 * w_half  (into TW) ─────────────────────────
        cmul(dfb::x1_r, dfb::x1_i, dfb::w_half_r, dfb::w_half_i, dfb::tw_r, dfb::tw_i);
        cb_tw_r.wait_front(1); cb_tw_i.wait_front(1);
        //    a1 = x0 + bw, b1 = x0 - bw
        sfpu_binop_push<OP_ADD>(dfb::x0_r, dfb::tw_r, dfb::a1_r);
        sfpu_binop_push<OP_ADD>(dfb::x0_i, dfb::tw_i, dfb::a1_i);
        sfpu_binop_push<OP_SUB>(dfb::x0_r, dfb::tw_r, dfb::b1_r);
        sfpu_binop_push<OP_SUB>(dfb::x0_i, dfb::tw_i, dfb::b1_i);
        cb_tw_r.pop_front(1); cb_tw_i.pop_front(1);
        cb_x0_r.pop_front(1); cb_x0_i.pop_front(1);
        cb_x1_r.pop_front(1); cb_x1_i.pop_front(1);

        // ── Pass 1b: dw = x3 * w_half  (into TW, reused) ─────────────────
        cmul(dfb::x3_r, dfb::x3_i, dfb::w_half_r, dfb::w_half_i, dfb::tw_r, dfb::tw_i);
        cb_tw_r.wait_front(1); cb_tw_i.wait_front(1);
        //    c1 = x2 + dw, d1 = x2 - dw
        sfpu_binop_push<OP_ADD>(dfb::x2_r, dfb::tw_r, dfb::c1_r);
        sfpu_binop_push<OP_ADD>(dfb::x2_i, dfb::tw_i, dfb::c1_i);
        sfpu_binop_push<OP_SUB>(dfb::x2_r, dfb::tw_r, dfb::d1_r);
        sfpu_binop_push<OP_SUB>(dfb::x2_i, dfb::tw_i, dfb::d1_i);
        cb_tw_r.pop_front(1); cb_tw_i.pop_front(1);
        cb_x2_r.pop_front(1); cb_x2_i.pop_front(1);
        cb_x3_r.pop_front(1); cb_x3_i.pop_front(1);
        cb_wh_r.pop_front(1); cb_wh_i.pop_front(1);

        // ── Pass 2a: c1w = c1 * w_quarter  (into TW, reused) ─────────────
        cb_a1_r.wait_front(1); cb_a1_i.wait_front(1);
        cb_c1_r.wait_front(1); cb_c1_i.wait_front(1);
        cmul(dfb::c1_r, dfb::c1_i, dfb::w_quarter_r, dfb::w_quarter_i,
             dfb::tw_r, dfb::tw_i);
        cb_tw_r.wait_front(1); cb_tw_i.wait_front(1);

        // Reserve 4 output slots for this butterfly's y0..y3.
        cb_y_r.reserve_back(4);
        cb_y_i.reserve_back(4);

        //    y0 = a1 + c1w  -> Y_OUT slot 0
        sfpu_binop_pack_at_slot<OP_ADD, 0>(dfb::a1_r, dfb::tw_r, dfb::y_out_r);
        sfpu_binop_pack_at_slot<OP_ADD, 0>(dfb::a1_i, dfb::tw_i, dfb::y_out_i);
        //    y2 = a1 - c1w  -> Y_OUT slot 2
        sfpu_binop_pack_at_slot<OP_SUB, 2>(dfb::a1_r, dfb::tw_r, dfb::y_out_r);
        sfpu_binop_pack_at_slot<OP_SUB, 2>(dfb::a1_i, dfb::tw_i, dfb::y_out_i);
        cb_tw_r.pop_front(1); cb_tw_i.pop_front(1);
        cb_a1_r.pop_front(1); cb_a1_i.pop_front(1);
        cb_c1_r.pop_front(1); cb_c1_i.pop_front(1);
        cb_wq_r.pop_front(1); cb_wq_i.pop_front(1);

        // ── Pass 2b: d1w = d1 * w_q_nj  (into TW, reused) ────────────────
        cb_b1_r.wait_front(1); cb_b1_i.wait_front(1);
        cb_d1_r.wait_front(1); cb_d1_i.wait_front(1);
        cmul(dfb::d1_r, dfb::d1_i, dfb::w_q_nj_r, dfb::w_q_nj_i,
             dfb::tw_r, dfb::tw_i);
        cb_tw_r.wait_front(1); cb_tw_i.wait_front(1);

        //    y1 = b1 + d1w  -> Y_OUT slot 1
        sfpu_binop_pack_at_slot<OP_ADD, 1>(dfb::b1_r, dfb::tw_r, dfb::y_out_r);
        sfpu_binop_pack_at_slot<OP_ADD, 1>(dfb::b1_i, dfb::tw_i, dfb::y_out_i);
        //    y3 = b1 - d1w  -> Y_OUT slot 3
        sfpu_binop_pack_at_slot<OP_SUB, 3>(dfb::b1_r, dfb::tw_r, dfb::y_out_r);
        sfpu_binop_pack_at_slot<OP_SUB, 3>(dfb::b1_i, dfb::tw_i, dfb::y_out_i);
        cb_tw_r.pop_front(1); cb_tw_i.pop_front(1);
        cb_b1_r.pop_front(1); cb_b1_i.pop_front(1);
        cb_d1_r.pop_front(1); cb_d1_i.pop_front(1);
        cb_wn_r.pop_front(1); cb_wn_i.pop_front(1);

        // Commit all 4 output slots at once.
        cb_y_r.push_back(4);
        cb_y_i.push_back(4);
    }  // end r4 butterfly loop for this row

    // ── r2 cleanup butterflies (only when LOG2_N is odd) ────────────────
    // Reuses X0/X1 as (even, odd) tile pair and W_HALF as r2 twiddle.
    // Reader scatters tile_a→X0, tile_b→X1 for each pair, loads r2 twiddle
    // into W_HALF, and gathers 2 Y_OUT slots per butterfly.
    if constexpr (HAS_R2_CLEANUP) {
        for (uint32_t c = 0; c < R2_CLEANUP_BFLYS_PER_ROW; ++c) {
            cb_x0_r.wait_front(1); cb_x0_i.wait_front(1);
            cb_x1_r.wait_front(1); cb_x1_i.wait_front(1);
            cb_wh_r.wait_front(1); cb_wh_i.wait_front(1);

            // tw_odd = x1 * w_half  (complex multiply, uses TMP internally)
            cmul(dfb::x1_r, dfb::x1_i, dfb::w_half_r, dfb::w_half_i,
                 dfb::tw_r, dfb::tw_i);
            cb_tw_r.wait_front(1); cb_tw_i.wait_front(1);

            // Reserve 2 output slots for y0 (even+tw*odd) and y1 (even-tw*odd).
            cb_y_r.reserve_back(2);
            cb_y_i.reserve_back(2);

            // y0 = x0 + tw_odd → slot 0
            sfpu_binop_pack_at_slot<OP_ADD, 0>(dfb::x0_r, dfb::tw_r, dfb::y_out_r);
            sfpu_binop_pack_at_slot<OP_ADD, 0>(dfb::x0_i, dfb::tw_i, dfb::y_out_i);
            // y1 = x0 - tw_odd → slot 1
            sfpu_binop_pack_at_slot<OP_SUB, 1>(dfb::x0_r, dfb::tw_r, dfb::y_out_r);
            sfpu_binop_pack_at_slot<OP_SUB, 1>(dfb::x0_i, dfb::tw_i, dfb::y_out_i);

            cb_tw_r.pop_front(1); cb_tw_i.pop_front(1);
            cb_x0_r.pop_front(1); cb_x0_i.pop_front(1);
            cb_x1_r.pop_front(1); cb_x1_i.pop_front(1);
            cb_wh_r.pop_front(1); cb_wh_i.pop_front(1);

            cb_y_r.push_back(2);
            cb_y_i.push_back(2);
        }
    }
    }  // end per-row loop
}
