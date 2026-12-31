// SPDX-FileCopyrightText: © 2026 Tenstorrent Inc.
// SPDX-License-Identifier: Apache-2.0
//
// spl_rfft_compute.cpp — TRISC compute kernel for the SPL rfft path.
//
// Combines TWO passes per batch row:
//
//   PASS A — inner complex FFT via Cooley-Tukey butterflies.  Copied
//            verbatim from spl_compute.cpp: EVEN/ODD/TWIDDLE in, OUT0/OUT1
//            out, log2_N stages × (NUM_TILES × in-tile or pairs × cross-tile)
//            butterflies per row.
//
//   PASS B — SFPU unscramble (Phase 2c, replaces per-row scalar FP that
//            used to run on NCRISC — see notes/07).  For each of
//            HALF_TILES = NUM_TILES / 2 output tiles, do the rfft
//            half-length unscramble on 1024 elements in parallel via
//            the SFPU (~32 cycles per tile op).
//
//            Inputs (per tile) — writer-built via integer memcpy:
//              Z_K_R/I[i]  = Z[i]       for i ∈ [0, HALF-1]       (direct)
//              Z_MK_R/I[i] = Z[N-i]     for i ∈ [1, HALF-1]       (REVERSED
//                                        so it aligns with Z_K on lane i;
//                                        index 0 unused, holds 0.0f)
//              OUTER_TW_R/I[i] = W^i = exp(-2πi/N_logical)
//
//            Math (derived in notes/06, SFPU-recast in notes/07):
//              A_r_dbl = Z_K_r + Z_MK_r;  A_i_dbl = Z_K_i - Z_MK_i
//              D_r_dbl = Z_K_r - Z_MK_r;  D_i_dbl = Z_K_i + Z_MK_i
//              WD_r_dbl = W_r·D_r_dbl - W_i·D_i_dbl   (via cmul)
//              WD_i_dbl = W_r·D_i_dbl + W_i·D_r_dbl
//              X_k_r    = 0.5 · (A_r_dbl + WD_i_dbl)
//              X_k_i    = 0.5 · (A_i_dbl - WD_r_dbl)
//              X_mk_r   = 0.5 · (A_r_dbl - WD_i_dbl)
//              X_mk_i   = −0.5 · (A_i_dbl + WD_r_dbl)
//
//            Outputs (per tile) — writer consumes:
//              UNSCR_K_R/I[i]  = X[i]   for i ∈ [0, HALF-1]
//              UNSCR_MK_R/I[i] = X[N-i] for i ∈ [1, HALF-1]       (REVERSED;
//                                        index 0 is garbage from Z_MK[0]=0,
//                                        writer patches it with X[HALF])
//
// PHASE 2c-2 SCOPE: HALF_TILES ∈ {1, 2} (N_logical ∈ {4096, 8192}).
// The unscramble is a `for t ∈ [0, HALF_TILES)` loop using indexed
// copy_tile / pack_tile on the multi-tile CBs (Z_K/Z_MK/UNSCR hold one
// entry of HALF_TILES tiles; OUTER_TW holds one entry of NUM_TILES tiles
// of which we read the first HALF_TILES).  The INT_A/D/TMP/TW_ODD CBs
// stay single-tile scratch and are rotated per-iteration.
//
// CB design notes:
//   - The existing cmul() primitive uses dfb::tmp_r / tmp_i internally as
//     scratch.  To avoid races we store A/D in dedicated INT_A/D CBs.
//     W·D goes into TW_ODD_R/I (already in base SPL, self-loop on compute,
//     empty after butterfly loop finishes — reuse saves 2 DFB slots vs
//     dedicated INT_WD CBs).
//   - CONST_HALF is a 1-tile constant CB preloaded by the reader ONCE at
//     kernel start.  Wait_front once, never pop.
//   - CONST_NEG_HALF is intentionally absent — compute produces unsigned
//     +0.5 · (A_i + WD_r) into UNSCR_MK_I; the writer flips the sign bit
//     during its re-reversal pass (uint32 XOR, 1 cycle vs 100+ for a
//     software-emulated FP mul).  Saves 1 DFB slot.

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
constexpr uint32_t kMaxInTileStages = 10u;
constexpr uint32_t IN_TILE_STAGES =
    (LOG2_N < kMaxInTileStages) ? LOG2_N : kMaxInTileStages;
constexpr uint32_t CROSS_TILE_STAGES = LOG2_N - IN_TILE_STAGES;
constexpr uint32_t CROSS_TILE_PAIRS_PER_ROW = CROSS_TILE_STAGES * (NUM_TILES / 2u);
constexpr uint32_t BUTTERFLIES_PER_ROW =
    NUM_TILES * IN_TILE_STAGES + CROSS_TILE_PAIRS_PER_ROW;

enum : uint32_t { OP_ADD = 0, OP_SUB = 1, OP_MUL = 2 };

// ─────────────────────────────────────────────────────────────────────
// SFPU binary op primitives.
//
// Two axes of generalization vs the simple Phase 2c-1 version:
//
//   1. Input tile indexing — copy_tile(cb, ai, dst) for ai > 0 so we can
//      read tile `ai` of a multi-tile CB entry (Z_K/Z_MK hold HALF_TILES
//      tiles per entry; OUTER_TW holds NUM_TILES tiles per entry).
//
//   2. Output packing — pack_tile(src, cb, oi) for oi > 0 so we can pack
//      to a specific tile slot within an already-reserved multi-tile out
//      entry (UNSCR_K/MK hold HALF_TILES tiles per entry; we reserve the
//      entry once outside the HALF_TILES loop, pack per-iteration into
//      slot `oi`, and push once after the loop).
//
// `*_push_at` wraps reserve+pack+push for single-tile output CBs.
// `*_pack_at` does only pack — caller handles reserve/push around a loop.
// ─────────────────────────────────────────────────────────────────────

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

// Reserve-pack-push wrapper for single-tile output CBs.
template <uint32_t OP, typename DfbA, typename DfbB, typename DfbOut>
FORCE_INLINE void sfpu_binop_push_at(DfbA a, uint32_t ai, DfbB b, uint32_t bi, DfbOut out) {
    DataflowBuffer cb_out(out);
    cb_out.reserve_back(1);
    sfpu_binop_pack_at<OP>(a, ai, b, bi, out, 0);
    cb_out.push_back(1);
}

// Convenience wrapper: tile 0 everywhere.  Matches the butterfly-loop usage.
template <uint32_t OP, typename DfbA, typename DfbB, typename DfbOut>
FORCE_INLINE void sfpu_binop_push(DfbA a, DfbB b, DfbOut out) {
    sfpu_binop_push_at<OP>(a, 0u, b, 0u, out);
}

// Complex tile multiply with per-input tile indices.  Output goes to
// single-tile outr/outi CBs (reserve+push inside sfpu_binop_push).
// Uses dfb::tmp_r/tmp_i internally — callers must not hold valid data
// in TMP_R/I across a cmul_at() call.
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

// Convenience: cmul with tile 0 everywhere (used in the butterfly loop).
template <typename AR, typename AI, typename BR, typename BI, typename OutR, typename OutI>
FORCE_INLINE void cmul(AR ar, AI ai, BR br, BI bi, OutR outr, OutI outi) {
    cmul_at(ar, 0u, ai, 0u, br, 0u, bi, 0u, outr, outi);
}

// combine_and_scale_pack_at:
//   tmp_r = (a OP b);  pack to out[oi] = tmp_r * scale;  pops tmp_r.
// Caller handles reserve_back(1)/push_back(1) around the loop over `oi`.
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

    compute_kernel_hw_startup(dfb::even_r, dfb::out0_r);
    copy_init(dfb::even_r);

    // ── Butterfly-loop CBs (unchanged from spl_compute.cpp) ──────────
    DataflowBuffer cb_even_r(dfb::even_r);
    DataflowBuffer cb_even_i(dfb::even_i);
    DataflowBuffer cb_odd_r(dfb::odd_r);
    DataflowBuffer cb_odd_i(dfb::odd_i);
    DataflowBuffer cb_tw_r(dfb::twiddle_r);
    DataflowBuffer cb_tw_i(dfb::twiddle_i);
    DataflowBuffer cb_tw_odd_r(dfb::tw_odd_r);
    DataflowBuffer cb_tw_odd_i(dfb::tw_odd_i);

    // ── Phase 2c CBs ─────────────────────────────────────────────────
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
    // W·D scratch lives in tw_odd_r/i (base SPL, empty after butterfly loop).

    // ── Wait on lifetime-persistent CBs ONCE (preloaded by reader/writer) ──
    // CONST_HALF: one tile.  OUTER_TW: HALF_TILES single-tile entries
    // (see spec notes — tile-level visibility matters for copy_tile with
    // tile_idx > 0 at HALF_TILES >= 2).
    cb_const_half.wait_front(1);
    cb_outer_tw_r.wait_front(HALF_TILES);
    cb_outer_tw_i.wait_front(HALF_TILES);

    for (uint32_t row = 0; row < batch_per_core; ++row) {
        // ─────────────────────────────────────────────────────────────
        // PASS A — inner complex FFT via radix-2 butterflies
        //          (copied verbatim from spl_compute.cpp)
        // ─────────────────────────────────────────────────────────────
        for (uint32_t k = 0; k < BUTTERFLIES_PER_ROW; ++k) {
            cb_even_r.wait_front(1);
            cb_even_i.wait_front(1);
            cb_odd_r.wait_front(1);
            cb_odd_i.wait_front(1);
            cb_tw_r.wait_front(1);
            cb_tw_i.wait_front(1);

            // tw_odd = twiddle * odd  (complex multiply)
            cmul(dfb::odd_r, dfb::odd_i, dfb::twiddle_r, dfb::twiddle_i,
                 dfb::tw_odd_r, dfb::tw_odd_i);

            cb_odd_r.pop_front(1);
            cb_odd_i.pop_front(1);
            cb_tw_r.pop_front(1);
            cb_tw_i.pop_front(1);

            cb_tw_odd_r.wait_front(1);
            cb_tw_odd_i.wait_front(1);

            // Butterfly outputs.
            sfpu_binop_push<OP_ADD>(dfb::even_r, dfb::tw_odd_r, dfb::out0_r);
            sfpu_binop_push<OP_ADD>(dfb::even_i, dfb::tw_odd_i, dfb::out0_i);
            sfpu_binop_push<OP_SUB>(dfb::even_r, dfb::tw_odd_r, dfb::out1_r);
            sfpu_binop_push<OP_SUB>(dfb::even_i, dfb::tw_odd_i, dfb::out1_i);

            cb_even_r.pop_front(1);
            cb_even_i.pop_front(1);
            cb_tw_odd_r.pop_front(1);
            cb_tw_odd_i.pop_front(1);
        }

        // ─────────────────────────────────────────────────────────────
        // PASS B — SFPU unscramble.  Writer has built Z_K/Z_MK from the
        //          STATE tile(s) via integer memcpy; it blocks us on them.
        //
        // Z_K/Z_MK/UNSCR CBs are HALF_TILES single-tile entries (see spec
        // notes).  So reserve/wait/push/pop all use HALF_TILES as the
        // count — unambiguously in LLK-tile units, so `copy_tile(cb, t,
        // dst)` and sequential `pack_tile(0, cb)` (with auto-advance)
        // land on the right slot.
        // ─────────────────────────────────────────────────────────────
        cb_z_k_r.wait_front(HALF_TILES);
        cb_z_k_i.wait_front(HALF_TILES);
        cb_z_mk_r.wait_front(HALF_TILES);
        cb_z_mk_i.wait_front(HALF_TILES);

        // Reserve HALF_TILES tiles on each UNSCR CB.  Default pack_tile
        // (out_of_order_output=false) packs sequentially starting at slot
        // 0 and auto-advances by 1 per call — which lines up perfectly
        // with our t = 0..HALF_TILES-1 loop below (one combine_and_scale
        // pack per iteration into each UNSCR_K/MK CB).
        DataflowBuffer unscr_k_r_reserve(dfb::unscr_k_r);
        DataflowBuffer unscr_k_i_reserve(dfb::unscr_k_i);
        DataflowBuffer unscr_mk_r_reserve(dfb::unscr_mk_r);
        DataflowBuffer unscr_mk_i_reserve(dfb::unscr_mk_i);
        unscr_k_r_reserve.reserve_back(HALF_TILES);
        unscr_k_i_reserve.reserve_back(HALF_TILES);
        unscr_mk_r_reserve.reserve_back(HALF_TILES);
        unscr_mk_i_reserve.reserve_back(HALF_TILES);

        // Phase 2c-2: HALF_TILES ∈ {1, 2}.  The sfpu_binop_push_at /
        // cmul_at / combine_and_scale_pack_at primitives above are
        // generic for any HALF_TILES ≤ NUM_TILES, but widening beyond
        // HALF_TILES = 2 would need CB entry-count audit + likely
        // double-buffering of Z_K/Z_MK/UNSCR to keep the writer and
        // compute pipelined.  Guard loudly for now.
        static_assert(HALF_TILES == 1u || HALF_TILES == 2u,
                      "spl_rfft_compute.cpp Phase 2c-2 supports "
                      "HALF_TILES ∈ {1, 2} (N_logical ∈ {4096, 8192}).");

        for (uint32_t t = 0; t < HALF_TILES; ++t) {
            // ── A, D doubles (4 push ops) ──
            //   A_r_dbl = Z_K_r + Z_MK_r ;  A_i_dbl = Z_K_i - Z_MK_i
            //   D_r_dbl = Z_K_r - Z_MK_r ;  D_i_dbl = Z_K_i + Z_MK_i
            // Read tile `t` from Z_K/Z_MK, write to single-tile INT_A/D.
            sfpu_binop_push_at<OP_ADD>(dfb::z_k_r, t, dfb::z_mk_r, t, dfb::int_a_r);
            sfpu_binop_push_at<OP_SUB>(dfb::z_k_i, t, dfb::z_mk_i, t, dfb::int_a_i);
            sfpu_binop_push_at<OP_SUB>(dfb::z_k_r, t, dfb::z_mk_r, t, dfb::int_d_r);
            sfpu_binop_push_at<OP_ADD>(dfb::z_k_i, t, dfb::z_mk_i, t, dfb::int_d_i);

            cb_int_d_r.wait_front(1);
            cb_int_d_i.wait_front(1);

            // ── W·D double via cmul — read outer_tw tile `t` (OUTER_TW CB
            //    holds NUM_TILES tiles in one entry; indices 0..HALF_TILES-1
            //    hold the W^k we need, k ∈ [t·1024, (t+1)·1024)).  Uses
            //    TMP_R/I internally; TW_ODD_R/I (single-tile scratch) as
            //    output.
            cmul_at(dfb::outer_tw_r, t, dfb::outer_tw_i, t,
                    dfb::int_d_r, 0u, dfb::int_d_i, 0u,
                    dfb::tw_odd_r, dfb::tw_odd_i);

            cb_int_d_r.pop_front(1);
            cb_int_d_i.pop_front(1);

            cb_int_a_r.wait_front(1);
            cb_int_a_i.wait_front(1);
            cb_tw_odd_r.wait_front(1);  // WD_r_dbl
            cb_tw_odd_i.wait_front(1);  // WD_i_dbl

            // ── Combine + scale → UNSCR[t] ──
            //   X_k_r       =  0.5 · (A_r_dbl + WD_i_dbl)
            //   X_k_i       =  0.5 · (A_i_dbl - WD_r_dbl)
            //   X_mk_r      =  0.5 · (A_r_dbl - WD_i_dbl)
            //   X_mk_i_abs  =  0.5 · (A_i_dbl + WD_r_dbl)   // writer negates sign bit
            // Pack into slot `t` of the reserved UNSCR_K/MK entries.
            combine_and_scale_pack_at<OP_ADD>(dfb::int_a_r, dfb::tw_odd_i, dfb::const_half, dfb::unscr_k_r,  t);
            combine_and_scale_pack_at<OP_SUB>(dfb::int_a_i, dfb::tw_odd_r, dfb::const_half, dfb::unscr_k_i,  t);
            combine_and_scale_pack_at<OP_SUB>(dfb::int_a_r, dfb::tw_odd_i, dfb::const_half, dfb::unscr_mk_r, t);
            combine_and_scale_pack_at<OP_ADD>(dfb::int_a_i, dfb::tw_odd_r, dfb::const_half, dfb::unscr_mk_i, t);

            cb_int_a_r.pop_front(1);
            cb_int_a_i.pop_front(1);
            cb_tw_odd_r.pop_front(1);
            cb_tw_odd_i.pop_front(1);
        }

        // Commit the HALF_TILES UNSCR tiles; writer waits on them.
        unscr_k_r_reserve.push_back(HALF_TILES);
        unscr_k_i_reserve.push_back(HALF_TILES);
        unscr_mk_r_reserve.push_back(HALF_TILES);
        unscr_mk_i_reserve.push_back(HALF_TILES);

        // Done with Z_K / Z_MK for this row.
        cb_z_k_r.pop_front(HALF_TILES);
        cb_z_k_i.pop_front(HALF_TILES);
        cb_z_mk_r.pop_front(HALF_TILES);
        cb_z_mk_i.pop_front(HALF_TILES);
    }

    // CONST_HALF / OUTER_TW intentionally never popped —
    // their lifetime is the kernel.
}
