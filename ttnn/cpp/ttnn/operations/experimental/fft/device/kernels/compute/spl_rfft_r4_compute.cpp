// SPDX-FileCopyrightText: © 2026 Tenstorrent Inc.
// SPDX-License-Identifier: Apache-2.0
//
// spl_rfft_r4_compute.cpp — Phase 2f-C compute kernel: radix-4 variant of
// the SPL rfft compute path. Combines:
//
//   PASS A — radix-4 butterfly loop (from spl_r4_compute.cpp), optionally
//            followed by one radix-2 cleanup butterfly when LOG2_N is odd
//            (needed at N_inner = 2048 for N_logical = 4096 rfft).
//
//   PASS B — SFPU unscramble (verbatim from spl_rfft_compute.cpp, Phase 2c).
//
// Dispatched ONLY on Blackhole. The combined CB count (~42) overflows
// WH's 32-slot limit. See notes/14 appendix + notes/18 for the CB budget
// analysis, and notes/19 for the line-by-line derivation of this file.
//
// ╔══════════════════════════════════════════════════════════════════════╗
// ║  STATUS: UNTESTED — AWAITING FIRST BH BUILD                           ║
// ║                                                                       ║
// ║  Requires companion changes NOT in this commit:                       ║
// ║                                                                       ║
// ║    1. `spl_rfft_r4_program_spec.hpp` — adds r4 butterfly CBs          ║
// ║       (X0..X3, W_HALF, W_Q, W_NJ, Y_OUT, A1/B1/C1/D1 scratch, TW/TMP) ║
// ║       on top of existing spl_rfft_spec CBs. Target ~42 CBs total.     ║
// ║                                                                       ║
// ║    2. `spl_rfft_r4_reader.cpp` — hybrid of spl_reader_rfft.cpp        ║
// ║       (real-row load + pack + bit-reverse preamble) and               ║
// ║       spl_r4_reader.cpp (r4 scatter/gather + r2 cleanup).             ║
// ║                                                                       ║
// ║    3. `single_pass_large_rfft_r4_factory.cpp` — wires compute+reader+ ║
// ║       EXISTING `spl_writer_rfft.cpp` (writer is unchanged — it reads  ║
// ║       STATE which is populated the same way by r2 or r4 readers).     ║
// ║                                                                       ║
// ║    4. Dispatch gate in `rfft_device_operation.cpp` — on BH,           ║
// ║       N_logical=4096 → SinglePassLargeRfftR4Factory.                  ║
// ║                                                                       ║
// ║  First build on BH will likely surface: missing dfb:: CB names,       ║
// ║  include path typos, sfpu_binop primitive signature mismatches.      ║
// ║  Debug with `./build_metal.sh --build-type Release` output.           ║
// ╚══════════════════════════════════════════════════════════════════════╝
//
// ─── CB BUDGET (expected on BH) ──────────────────────────────────────────
//
//   PASS A (from spl_r4_spec) — 24 CBs:
//     X0_R/I, X1_R/I, X2_R/I, X3_R/I                                   = 8
//     W_HALF_R/I, W_QUARTER_R/I, W_Q_NJ_R/I                            = 6
//     Y_OUT_R/I (4-slot each)                                          = 2
//     A1_R/I, B1_R/I, C1_R/I, D1_R/I                                   = 8
//
//   Shared scratch (compute self-loops, legal to reuse across PASS A/B):
//     TW_R/I (cmul output, reused for bw/dw/c1w/d1w AND for PASS B WD)  = 2
//     TMP_R/I (cmul internal scratch, reused for PASS B cmul_at)        = 2
//
//   PASS B (from spl_rfft_spec) — 13 CBs:
//     Z_K_R/I, Z_MK_R/I                                                = 4
//     UNSCR_K_R/I, UNSCR_MK_R/I                                        = 4
//     OUTER_TW_R/I                                                     = 2
//     CONST_HALF                                                       = 1
//     INT_A_R/I, INT_D_R/I                                             = 4
//
//   System (STATE populated by reader, drained by writer):
//     STATE_R/I                                                        = 2
//     SYNC                                                             = 1
//
//   ──────────────────────────────────────────────────────────────────────
//     TOTAL:                                                            42
//     Blackhole limit:                                                  64
//     Headroom:                                                         22
//   ──────────────────────────────────────────────────────────────────────
//
// ─── SCOPE ───────────────────────────────────────────────────────────────
//   LOG2_N (inner)     : 11                    (N_inner = 2048)
//   LOG2_N (logical)   : 12                    (N_logical = 4096)
//   NUM_TILES (inner)  : 2
//   HALF_TILES         : 1                     (output tile pattern)
//   HAS_R2_CLEANUP     : true                  (log2(2048) = 11 is odd)
//   R2_CLEANUP_BFLYS   : NUM_TILES/2 = 1
//
//   N_logical = 8192 (inner = 4096, LOG2 = 12 even, HAS_R2_CLEANUP = false)
//   would also fit on BH and is a natural follow-up; guarded out here to
//   keep the first validation surface minimal.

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
constexpr uint32_t HALF_TILES = get_arg(args::half_tiles);

// ── r4-derived stage counts (same formula as spl_r4_compute.cpp) ────────
constexpr uint32_t kMaxInTileR4Stages = 5u;
constexpr uint32_t IN_TILE_R4_STAGES =
    ((LOG2_N / 2u) < kMaxInTileR4Stages) ? (LOG2_N / 2u) : kMaxInTileR4Stages;
constexpr uint32_t CROSS_TILE_R4_STAGES = (LOG2_N / 2u) - IN_TILE_R4_STAGES;
constexpr uint32_t R4_BUTTERFLIES_PER_ROW = IN_TILE_R4_STAGES + CROSS_TILE_R4_STAGES;
constexpr bool HAS_R2_CLEANUP = (LOG2_N % 2u) != 0u;
constexpr uint32_t R2_CLEANUP_BFLYS_PER_ROW = HAS_R2_CLEANUP ? (NUM_TILES / 2u) : 0u;

// ── Phase 2f-C initial scope: N_logical=4096 rfft only ─────────────────
static_assert(
    LOG2_N == 11u || LOG2_N == 12u,
    "spl_rfft_r4_compute M1-A scope: LOG2_N in {11, 12} (inner N=2048 for "
    "N_logical=4096 rfft, inner N=4096 for N_logical=8192 rfft). Larger "
    "is a planned follow-up.");
static_assert(
    NUM_TILES == 2u || NUM_TILES == 4u,
    "spl_rfft_r4_compute M1-A scope: NUM_TILES in {2, 4}. NUM_TILES=8 "
    "needs the reader cross-tile r4 loop generalization — deferred.");
static_assert(
    HALF_TILES == 1u || HALF_TILES == 2u,
    "spl_rfft_r4_compute M1-A scope: HALF_TILES in {1, 2}. PASS B loop is "
    "already generic over HALF_TILES — just the compile-time guard changes.");

enum : uint32_t { OP_ADD = 0, OP_SUB = 1, OP_MUL = 2 };

// ═══════════════════════════════════════════════════════════════════════
// SFPU binary op primitives.
//
// Keep BOTH the single-tile version (used by r4 PASS A — it only reads
// tile 0 of its single-tile X/W CBs) and the tile-indexed version (used
// by PASS B for multi-tile Z_K/Z_MK/UNSCR CBs). These are supersets of
// each other but the single-tile `pack_tile<true, OI>` variant is used
// by r4 to write absolute Y_OUT slot indices in deterministic order.
// ═══════════════════════════════════════════════════════════════════════

// Tile-indexed variant (needed by PASS B). From spl_rfft_compute.cpp.
template <uint32_t OP, typename DfbA, typename DfbB, typename DfbOut>
FORCE_INLINE void sfpu_binop_pack_at(DfbA a, uint32_t ai, DfbB b, uint32_t bi, DfbOut out, uint32_t oi) {
    tile_regs_acquire();
    copy_init(a);
    copy_tile(a, ai, 0);
    reconfig_data_format_srca(a, b);
    copy_init(b);
    copy_tile(b, bi, 1);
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
    pack_tile(0, out, oi);
    tile_regs_release();
}

// Reserve-pack-push for single-tile output CBs (used by cmul_at).
template <uint32_t OP, typename DfbA, typename DfbB, typename DfbOut>
FORCE_INLINE void sfpu_binop_push_at(DfbA a, uint32_t ai, DfbB b, uint32_t bi, DfbOut out) {
    DataflowBuffer cb_out(out);
    cb_out.reserve_back(1);
    sfpu_binop_pack_at<OP>(a, ai, b, bi, out, 0);
    cb_out.push_back(1);
}

// Convenience: tile 0 everywhere (used by the r4 butterfly loop).
template <uint32_t OP, typename DfbA, typename DfbB, typename DfbOut>
FORCE_INLINE void sfpu_binop_push(DfbA a, DfbB b, DfbOut out) {
    sfpu_binop_push_at<OP>(a, 0u, b, 0u, out);
}

// Absolute-indexed pack into a reserved multi-slot CB.
// Used by the r4 butterfly to write Y_OUT slots 0, 1, 2, 3 in deterministic
// order (natural compute order visits them 0, 2, 1, 3). Default
// pack_tile<false> auto-advances — breaks the slot layout the reader expects.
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

// Complex tile multiply with per-input tile indices. Used by PASS B cmul.
template <typename AR, typename AI, typename BR, typename BI, typename OutR, typename OutI>
FORCE_INLINE void cmul_at(
    AR ar, uint32_t ari, AI ai, uint32_t aii,
    BR br, uint32_t bri, BI bi, uint32_t bii,
    OutR outr, OutI outi) {
    DataflowBuffer cb_tmp_r(dfb::tmp_r);
    DataflowBuffer cb_tmp_i(dfb::tmp_i);
    sfpu_binop_push_at<OP_MUL>(ar, ari, br, bri, dfb::tmp_r);
    sfpu_binop_push_at<OP_MUL>(ai, aii, bi, bii, dfb::tmp_i);
    cb_tmp_r.wait_front(1);
    cb_tmp_i.wait_front(1);
    sfpu_binop_push<OP_SUB>(dfb::tmp_r, dfb::tmp_i, outr);
    cb_tmp_r.pop_front(1);
    cb_tmp_i.pop_front(1);

    sfpu_binop_push_at<OP_MUL>(ar, ari, bi, bii, dfb::tmp_r);
    sfpu_binop_push_at<OP_MUL>(ai, aii, br, bri, dfb::tmp_i);
    cb_tmp_r.wait_front(1);
    cb_tmp_i.wait_front(1);
    sfpu_binop_push<OP_ADD>(dfb::tmp_r, dfb::tmp_i, outi);
    cb_tmp_r.pop_front(1);
    cb_tmp_i.pop_front(1);
}

// Convenience: cmul with tile 0 everywhere (r4 butterfly loop).
template <typename AR, typename AI, typename BR, typename BI, typename OutR, typename OutI>
FORCE_INLINE void cmul(AR ar, AI ai, BR br, BI bi, OutR outr, OutI outi) {
    cmul_at(ar, 0u, ai, 0u, br, 0u, bi, 0u, outr, outi);
}

// combine_and_scale_pack_at: tmp_r = (a OP b); pack to out[oi] = tmp_r * scale.
// Used by PASS B to write UNSCR_K/MK tiles with the 0.5× scaling.
template <uint32_t OP, typename DfbA, typename DfbB, typename DfbScale, typename DfbOut>
FORCE_INLINE void combine_and_scale_pack_at(
    DfbA a, DfbB b, DfbScale scale, DfbOut out, uint32_t oi) {
    DataflowBuffer cb_tmp_r(dfb::tmp_r);
    sfpu_binop_push<OP>(a, b, dfb::tmp_r);
    cb_tmp_r.wait_front(1);
    sfpu_binop_pack_at<OP_MUL>(dfb::tmp_r, 0u, scale, 0u, out, oi);
    cb_tmp_r.pop_front(1);
}

void kernel_main() {
    const uint32_t batch_per_core = get_arg(args::batch_per_core);

    // Pick an r4 input CB for hw_startup; output ends up in Y_OUT during PASS A
    // and UNSCR_K during PASS B — any valid (any CB, any CB) pair that lives
    // through the whole program works. Mirror spl_r4_compute.cpp's choice.
    compute_kernel_hw_startup(dfb::x0_r, dfb::y_out_r);
    copy_init(dfb::x0_r);

    // ── r4 butterfly CBs ─────────────────────────────────────────────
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

    // ── PASS B CBs ──────────────────────────────────────────────────
    DataflowBuffer cb_z_k_r(dfb::z_k_r);
    DataflowBuffer cb_z_k_i(dfb::z_k_i);
    DataflowBuffer cb_z_mk_r(dfb::z_mk_r);
    DataflowBuffer cb_z_mk_i(dfb::z_mk_i);
    DataflowBuffer cb_outer_tw_r(dfb::outer_tw_r);
    DataflowBuffer cb_outer_tw_i(dfb::outer_tw_i);
    DataflowBuffer cb_const_half(dfb::const_half);
    DataflowBuffer cb_int_a_r(dfb::int_a_r);
    DataflowBuffer cb_int_a_i(dfb::int_a_i);
    DataflowBuffer cb_int_d_r(dfb::int_d_r);
    DataflowBuffer cb_int_d_i(dfb::int_d_i);
    // NOTE: PASS B's cmul_at writes WD intermediates into TW_R/TW_I (same CBs
    // the r4 butterfly uses for bw/dw/c1w/d1w). This is a legal reuse because
    // PASS A's butterfly loop has fully drained TW by the time PASS B starts
    // (each r4 iteration ends with cb_tw_r.pop_front(1); cb_tw_i.pop_front(1)).

    // ── Wait on lifetime-persistent CBs ONCE (reader/writer preload) ──
    cb_const_half.wait_front(1);
    cb_outer_tw_r.wait_front(HALF_TILES);
    cb_outer_tw_i.wait_front(HALF_TILES);

    for (uint32_t row = 0; row < batch_per_core; ++row) {
        // ═════════════════════════════════════════════════════════════
        // PASS A — r4 butterfly loop
        // Verbatim from spl_r4_compute.cpp kernel_main() per-row body.
        // ═════════════════════════════════════════════════════════════
        for (uint32_t k = 0; k < R4_BUTTERFLIES_PER_ROW; ++k) {
            cb_x0_r.wait_front(1); cb_x0_i.wait_front(1);
            cb_x1_r.wait_front(1); cb_x1_i.wait_front(1);
            cb_x2_r.wait_front(1); cb_x2_i.wait_front(1);
            cb_x3_r.wait_front(1); cb_x3_i.wait_front(1);
            cb_wh_r.wait_front(1); cb_wh_i.wait_front(1);
            cb_wq_r.wait_front(1); cb_wq_i.wait_front(1);
            cb_wn_r.wait_front(1); cb_wn_i.wait_front(1);

            // Pass 1a: bw = x1 * w_half → TW
            cmul(dfb::x1_r, dfb::x1_i, dfb::w_half_r, dfb::w_half_i, dfb::tw_r, dfb::tw_i);
            cb_tw_r.wait_front(1); cb_tw_i.wait_front(1);
            //   a1 = x0 + bw, b1 = x0 - bw
            sfpu_binop_push<OP_ADD>(dfb::x0_r, dfb::tw_r, dfb::a1_r);
            sfpu_binop_push<OP_ADD>(dfb::x0_i, dfb::tw_i, dfb::a1_i);
            sfpu_binop_push<OP_SUB>(dfb::x0_r, dfb::tw_r, dfb::b1_r);
            sfpu_binop_push<OP_SUB>(dfb::x0_i, dfb::tw_i, dfb::b1_i);
            cb_tw_r.pop_front(1); cb_tw_i.pop_front(1);
            cb_x0_r.pop_front(1); cb_x0_i.pop_front(1);
            cb_x1_r.pop_front(1); cb_x1_i.pop_front(1);

            // Pass 1b: dw = x3 * w_half → TW (reused)
            cmul(dfb::x3_r, dfb::x3_i, dfb::w_half_r, dfb::w_half_i, dfb::tw_r, dfb::tw_i);
            cb_tw_r.wait_front(1); cb_tw_i.wait_front(1);
            //   c1 = x2 + dw, d1 = x2 - dw
            sfpu_binop_push<OP_ADD>(dfb::x2_r, dfb::tw_r, dfb::c1_r);
            sfpu_binop_push<OP_ADD>(dfb::x2_i, dfb::tw_i, dfb::c1_i);
            sfpu_binop_push<OP_SUB>(dfb::x2_r, dfb::tw_r, dfb::d1_r);
            sfpu_binop_push<OP_SUB>(dfb::x2_i, dfb::tw_i, dfb::d1_i);
            cb_tw_r.pop_front(1); cb_tw_i.pop_front(1);
            cb_x2_r.pop_front(1); cb_x2_i.pop_front(1);
            cb_x3_r.pop_front(1); cb_x3_i.pop_front(1);
            cb_wh_r.pop_front(1); cb_wh_i.pop_front(1);

            // Pass 2a: c1w = c1 * w_quarter → TW
            cb_a1_r.wait_front(1); cb_a1_i.wait_front(1);
            cb_c1_r.wait_front(1); cb_c1_i.wait_front(1);
            cmul(dfb::c1_r, dfb::c1_i, dfb::w_quarter_r, dfb::w_quarter_i, dfb::tw_r, dfb::tw_i);
            cb_tw_r.wait_front(1); cb_tw_i.wait_front(1);

            cb_y_r.reserve_back(4);
            cb_y_i.reserve_back(4);

            //   y0 = a1 + c1w → Y_OUT slot 0
            sfpu_binop_pack_at_slot<OP_ADD, 0>(dfb::a1_r, dfb::tw_r, dfb::y_out_r);
            sfpu_binop_pack_at_slot<OP_ADD, 0>(dfb::a1_i, dfb::tw_i, dfb::y_out_i);
            //   y2 = a1 - c1w → Y_OUT slot 2
            sfpu_binop_pack_at_slot<OP_SUB, 2>(dfb::a1_r, dfb::tw_r, dfb::y_out_r);
            sfpu_binop_pack_at_slot<OP_SUB, 2>(dfb::a1_i, dfb::tw_i, dfb::y_out_i);
            cb_tw_r.pop_front(1); cb_tw_i.pop_front(1);
            cb_a1_r.pop_front(1); cb_a1_i.pop_front(1);
            cb_c1_r.pop_front(1); cb_c1_i.pop_front(1);
            cb_wq_r.pop_front(1); cb_wq_i.pop_front(1);

            // Pass 2b: d1w = d1 * w_q_nj → TW
            cb_b1_r.wait_front(1); cb_b1_i.wait_front(1);
            cb_d1_r.wait_front(1); cb_d1_i.wait_front(1);
            cmul(dfb::d1_r, dfb::d1_i, dfb::w_q_nj_r, dfb::w_q_nj_i, dfb::tw_r, dfb::tw_i);
            cb_tw_r.wait_front(1); cb_tw_i.wait_front(1);

            //   y1 = b1 + d1w → Y_OUT slot 1
            sfpu_binop_pack_at_slot<OP_ADD, 1>(dfb::b1_r, dfb::tw_r, dfb::y_out_r);
            sfpu_binop_pack_at_slot<OP_ADD, 1>(dfb::b1_i, dfb::tw_i, dfb::y_out_i);
            //   y3 = b1 - d1w → Y_OUT slot 3
            sfpu_binop_pack_at_slot<OP_SUB, 3>(dfb::b1_r, dfb::tw_r, dfb::y_out_r);
            sfpu_binop_pack_at_slot<OP_SUB, 3>(dfb::b1_i, dfb::tw_i, dfb::y_out_i);
            cb_tw_r.pop_front(1); cb_tw_i.pop_front(1);
            cb_b1_r.pop_front(1); cb_b1_i.pop_front(1);
            cb_d1_r.pop_front(1); cb_d1_i.pop_front(1);
            cb_wn_r.pop_front(1); cb_wn_i.pop_front(1);

            cb_y_r.push_back(4);
            cb_y_i.push_back(4);
        }

        // ═════════════════════════════════════════════════════════════
        // PASS A.5 — r2 cleanup butterflies
        // From spl_r4_compute.cpp's HAS_R2_CLEANUP block, but Y_OUT moves 4-slot groups.
        // ═════════════════════════════════════════════════════════════
        if constexpr (HAS_R2_CLEANUP) {
            for (uint32_t c = 0; c < R2_CLEANUP_BFLYS_PER_ROW; ++c) {
                cb_x0_r.wait_front(1); cb_x0_i.wait_front(1);
                cb_x1_r.wait_front(1); cb_x1_i.wait_front(1);
                cb_wh_r.wait_front(1); cb_wh_i.wait_front(1);

                // tw_odd = x1 * w_half → TW
                cmul(dfb::x1_r, dfb::x1_i, dfb::w_half_r, dfb::w_half_i, dfb::tw_r, dfb::tw_i);
                cb_tw_r.wait_front(1); cb_tw_i.wait_front(1);

                // Whole 4-slot groups, as the r4 stages use, so Y_OUT's read and write pointers stay on
                // 4-slot boundaries and the next row's 4 slots are contiguous; slots 2 and 3 go unused.
                cb_y_r.reserve_back(4);
                cb_y_i.reserve_back(4);

                // y0 = x0 + tw_odd → Y_OUT slot 0
                sfpu_binop_pack_at_slot<OP_ADD, 0>(dfb::x0_r, dfb::tw_r, dfb::y_out_r);
                sfpu_binop_pack_at_slot<OP_ADD, 0>(dfb::x0_i, dfb::tw_i, dfb::y_out_i);
                // y1 = x0 - tw_odd → Y_OUT slot 1
                sfpu_binop_pack_at_slot<OP_SUB, 1>(dfb::x0_r, dfb::tw_r, dfb::y_out_r);
                sfpu_binop_pack_at_slot<OP_SUB, 1>(dfb::x0_i, dfb::tw_i, dfb::y_out_i);

                cb_tw_r.pop_front(1); cb_tw_i.pop_front(1);
                cb_x0_r.pop_front(1); cb_x0_i.pop_front(1);
                cb_x1_r.pop_front(1); cb_x1_i.pop_front(1);
                cb_wh_r.pop_front(1); cb_wh_i.pop_front(1);

                cb_y_r.push_back(4);
                cb_y_i.push_back(4);
            }
        }

        // ═════════════════════════════════════════════════════════════
        // PASS B — SFPU unscramble
        // Verbatim from spl_rfft_compute.cpp per-row Pass B body.
        //
        // Writer has by now:
        //   (1) drained STATE (produced by reader after all r4 + r2 cleanup
        //       butterflies gathered Y_OUT → STATE),
        //   (2) built Z_K (= STATE[0..HALF-1] direct via L1↔L1 DMA),
        //   (3) built Z_MK (= STATE reversed over upper half via scalar
        //       integer-copy), and
        //   (4) pushed Z_K_R/I, Z_MK_R/I for us to consume.
        // ═════════════════════════════════════════════════════════════
        cb_z_k_r.wait_front(HALF_TILES);
        cb_z_k_i.wait_front(HALF_TILES);
        cb_z_mk_r.wait_front(HALF_TILES);
        cb_z_mk_i.wait_front(HALF_TILES);

        DataflowBuffer unscr_k_r_reserve(dfb::unscr_k_r);
        DataflowBuffer unscr_k_i_reserve(dfb::unscr_k_i);
        DataflowBuffer unscr_mk_r_reserve(dfb::unscr_mk_r);
        DataflowBuffer unscr_mk_i_reserve(dfb::unscr_mk_i);
        unscr_k_r_reserve.reserve_back(HALF_TILES);
        unscr_k_i_reserve.reserve_back(HALF_TILES);
        unscr_mk_r_reserve.reserve_back(HALF_TILES);
        unscr_mk_i_reserve.reserve_back(HALF_TILES);

        for (uint32_t t = 0; t < HALF_TILES; ++t) {
            // A, D doubles
            sfpu_binop_push_at<OP_ADD>(dfb::z_k_r, t, dfb::z_mk_r, t, dfb::int_a_r);
            sfpu_binop_push_at<OP_SUB>(dfb::z_k_i, t, dfb::z_mk_i, t, dfb::int_a_i);
            sfpu_binop_push_at<OP_SUB>(dfb::z_k_r, t, dfb::z_mk_r, t, dfb::int_d_r);
            sfpu_binop_push_at<OP_ADD>(dfb::z_k_i, t, dfb::z_mk_i, t, dfb::int_d_i);

            cb_int_d_r.wait_front(1);
            cb_int_d_i.wait_front(1);

            // W·D via cmul; uses TMP_R/I internally, TW_R/I as output
            // (both scratch; empty from PASS A).
            cmul_at(dfb::outer_tw_r, t, dfb::outer_tw_i, t,
                    dfb::int_d_r, 0u, dfb::int_d_i, 0u,
                    dfb::tw_r, dfb::tw_i);

            cb_int_d_r.pop_front(1);
            cb_int_d_i.pop_front(1);

            cb_int_a_r.wait_front(1);
            cb_int_a_i.wait_front(1);
            cb_tw_r.wait_front(1);  // WD_r_dbl
            cb_tw_i.wait_front(1);  // WD_i_dbl

            // Combine + scale → UNSCR[t]
            combine_and_scale_pack_at<OP_ADD>(dfb::int_a_r, dfb::tw_i, dfb::const_half, dfb::unscr_k_r,  t);
            combine_and_scale_pack_at<OP_SUB>(dfb::int_a_i, dfb::tw_r, dfb::const_half, dfb::unscr_k_i,  t);
            combine_and_scale_pack_at<OP_SUB>(dfb::int_a_r, dfb::tw_i, dfb::const_half, dfb::unscr_mk_r, t);
            combine_and_scale_pack_at<OP_ADD>(dfb::int_a_i, dfb::tw_r, dfb::const_half, dfb::unscr_mk_i, t);

            cb_int_a_r.pop_front(1);
            cb_int_a_i.pop_front(1);
            cb_tw_r.pop_front(1);
            cb_tw_i.pop_front(1);
        }

        unscr_k_r_reserve.push_back(HALF_TILES);
        unscr_k_i_reserve.push_back(HALF_TILES);
        unscr_mk_r_reserve.push_back(HALF_TILES);
        unscr_mk_i_reserve.push_back(HALF_TILES);

        cb_z_k_r.pop_front(HALF_TILES);
        cb_z_k_i.pop_front(HALF_TILES);
        cb_z_mk_r.pop_front(HALF_TILES);
        cb_z_mk_i.pop_front(HALF_TILES);
    }

    // CONST_HALF / OUTER_TW intentionally never popped — persistent lifetime.
}
