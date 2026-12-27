// SPDX-FileCopyrightText: © 2026 Tenstorrent Inc.
// SPDX-License-Identifier: Apache-2.0
//
// spl_compute.cpp — TRISC compute kernel for single-pass-large Stockham FFT.
//
// PHASE 5b.1: stateless per-butterfly compute.
//
//   Reader decides the scatter/gather pattern (in-tile vs cross-tile) and
//   pushes EVEN/ODD/TWIDDLE per butterfly; compute runs exactly one
//   Cooley-Tukey radix-2 butterfly per iteration and pushes OUT0/OUT1.
//
//   Total butterflies per batch row:
//     IN_TILE_STAGES per tile × NUM_TILES tiles
//     + CROSS_TILE_STAGES × (NUM_TILES / 2) pairs per cross-tile stage

#include <cstdint>
#include "api/compute/common.h"
#include "api/compute/tile_move_copy.h"
#include "api/compute/eltwise_binary.h"
#include "api/compute/eltwise_unary/eltwise_unary.h"
#include "api/compute/eltwise_binary_sfpu.h"
#include "api/compute/compute_kernel_api.h"
#include "api/dataflow/dataflow_buffer.h"
#include "experimental/kernel_args.h"

// Phase 2e sub-tile SFPU recon: when USE_SUBTILE_SFPU=1, in-tile butterflies
// call the SFPU with VectorMode::R (faces 0+1 = 512 elements) instead of the
// default VectorMode::RC (all 4 faces = 1024 elements).  The reader writes
// exactly 512 valid butterflies into positions 0..511 of each in-tile stage
// CB (= face 0 + face 1 in storage layout), so faces 2+3 are garbage and
// the writer never reads them back.  Cross-tile stages still need
// VectorMode::RC because their CBs hold a full 1024-element tile.
//
// Routed via SFPU_BINARY_CALL — the same macro that public add/sub/mul_binary_tile
// use — but with the VectorMode parameter exposed instead of hardcoded to RC.
// Both the macro and the calculate_sfpu_binary* functions are already pulled
// in by eltwise_binary_sfpu.h above (inside its TRISC_MATH guard).
//
// Toggle:
//   0 = baseline (VectorMode::RC everywhere, identical to pre-Phase-2e)
//   1 = recon path (VectorMode::R for in-tile stages, RC for cross-tile)
// Changing this constant is sufficient; no host-library rebuild required —
// JIT recompiles the kernel with the new hash.
#ifndef USE_SUBTILE_SFPU
#define USE_SUBTILE_SFPU 0
#endif

constexpr uint32_t LOG2_N = get_arg(args::log2_N);
constexpr uint32_t NUM_TILES = get_arg(args::num_tiles_per_row);
constexpr uint32_t kMaxInTileStages = 10u;
constexpr uint32_t IN_TILE_STAGES =
    (LOG2_N < kMaxInTileStages) ? LOG2_N : kMaxInTileStages;
constexpr uint32_t CROSS_TILE_STAGES = LOG2_N - IN_TILE_STAGES;
constexpr uint32_t CROSS_TILE_PAIRS_PER_ROW = CROSS_TILE_STAGES * (NUM_TILES / 2u);
constexpr uint32_t IN_TILE_BFLYS_PER_ROW = NUM_TILES * IN_TILE_STAGES;
constexpr uint32_t BUTTERFLIES_PER_ROW =
    IN_TILE_BFLYS_PER_ROW + CROSS_TILE_PAIRS_PER_ROW;

enum : uint32_t { OP_ADD = 0, OP_SUB = 1, OP_MUL = 2 };

// Low-level binary-SFPU call that respects a compile-time VectorMode.
// Mirrors the body of add/sub/mul_binary_tile in eltwise_binary_sfpu.h but
// takes the VectorMode as a template parameter.  Defaults to RC so callers
// not aware of sub-tile vector modes get the standard full-tile behavior.
template <uint32_t OP, ckernel::VectorMode VM = ckernel::VectorMode::RC>
FORCE_INLINE void sfpu_binop_inplace(uint32_t idst0, uint32_t idst1, uint32_t odst) {
#ifdef ARCH_QUASAR
    if constexpr (OP == OP_ADD) {
        MATH((SFPU_BINARY_CALL(
            DST_SYNC_MODE, DST_ACCUM_MODE, calculate_sfpu_binary,
            (APPROX, ckernel::BinaryOp::ADD, DST_ACCUM_MODE, ckernel::DstRoundingMode::Default),
            idst0, idst1, odst, VM)));
    } else if constexpr (OP == OP_SUB) {
        MATH((SFPU_BINARY_CALL(
            DST_SYNC_MODE, DST_ACCUM_MODE, calculate_sfpu_binary,
            (APPROX, ckernel::BinaryOp::SUB, DST_ACCUM_MODE, ckernel::DstRoundingMode::Default),
            idst0, idst1, odst, VM)));
    } else {  // OP_MUL
        MATH((SFPU_BINARY_CALL(
            DST_SYNC_MODE, DST_ACCUM_MODE, calculate_sfpu_binary_mul,
            (APPROX, ckernel::BinaryOp::MUL, DST_ACCUM_MODE),
            idst0, idst1, odst, VM)));
    }
#else
    if constexpr (OP == OP_ADD) {
        MATH((SFPU_BINARY_CALL(
            DST_SYNC_MODE, DST_ACCUM_MODE, calculate_sfpu_binary,
            (APPROX, ckernel::BinaryOp::ADD, 8 /*ITERATIONS*/, DST_ACCUM_MODE, ckernel::DstRoundingMode::Default),
            idst0, idst1, odst, VM)));
    } else if constexpr (OP == OP_SUB) {
        MATH((SFPU_BINARY_CALL(
            DST_SYNC_MODE, DST_ACCUM_MODE, calculate_sfpu_binary,
            (APPROX, ckernel::BinaryOp::SUB, 8 /*ITERATIONS*/, DST_ACCUM_MODE, ckernel::DstRoundingMode::Default),
            idst0, idst1, odst, VM)));
    } else {  // OP_MUL
        MATH((SFPU_BINARY_CALL(
            DST_SYNC_MODE, DST_ACCUM_MODE, calculate_sfpu_binary_mul,
            (APPROX, ckernel::BinaryOp::MUL, 8 /*ITERATIONS*/, DST_ACCUM_MODE),
            idst0, idst1, odst, VM)));
    }
#endif
}

// Per-op init calls (same as add/sub/mul_binary_tile_init).  Keep separate
// from sfpu_binop_inplace so the kernel can init once per op type up front
// (same behavior as the baseline).
template <uint32_t OP>
FORCE_INLINE void sfpu_binop_init() {
    if constexpr (OP == OP_ADD) {
        add_binary_tile_init();
    } else if constexpr (OP == OP_SUB) {
        sub_binary_tile_init();
    } else {
        mul_binary_tile_init();
    }
}

template <uint32_t OP, ckernel::VectorMode VM = ckernel::VectorMode::RC, typename DfbA, typename DfbB, typename DfbOut>
FORCE_INLINE void sfpu_binop_push(DfbA a, DfbB b, DfbOut out) {
    tile_regs_acquire();

    copy_init(a);
    copy_tile(a, 0, 0);
    reconfig_data_format_srca(a, b);
    copy_init(b);
    copy_tile(b, 0, 1);

    sfpu_binop_init<OP>();
    sfpu_binop_inplace<OP, VM>(0, 1, 0);

    tile_regs_commit();

    DataflowBuffer cb_out(out);
    cb_out.reserve_back(1);
    tile_regs_wait();
    pack_tile(0, out);
    tile_regs_release();
    cb_out.push_back(1);
}

template <ckernel::VectorMode VM, typename AR, typename AI, typename BR, typename BI, typename OutR, typename OutI>
FORCE_INLINE void cmul(AR ar, AI ai, BR br, BI bi, OutR outr, OutI outi) {
    DataflowBuffer cb_tmp_r(dfb::tmp_r);
    DataflowBuffer cb_tmp_i(dfb::tmp_i);
    sfpu_binop_push<OP_MUL, VM>(ar, br, dfb::tmp_r);
    sfpu_binop_push<OP_MUL, VM>(ai, bi, dfb::tmp_i);
    cb_tmp_r.wait_front(1);
    cb_tmp_i.wait_front(1);
    sfpu_binop_push<OP_SUB, VM>(dfb::tmp_r, dfb::tmp_i, outr);
    cb_tmp_r.pop_front(1);
    cb_tmp_i.pop_front(1);

    sfpu_binop_push<OP_MUL, VM>(ar, bi, dfb::tmp_r);
    sfpu_binop_push<OP_MUL, VM>(ai, br, dfb::tmp_i);
    cb_tmp_r.wait_front(1);
    cb_tmp_i.wait_front(1);
    sfpu_binop_push<OP_ADD, VM>(dfb::tmp_r, dfb::tmp_i, outi);
    cb_tmp_r.pop_front(1);
    cb_tmp_i.pop_front(1);
}

// One Cooley-Tukey radix-2 butterfly.  VM selects the SFPU vector mode:
//   VectorMode::R  — faces 0+1 (512 elements) — for in-tile stages
//   VectorMode::RC — all 4 faces (1024 elements) — for cross-tile stages
template <ckernel::VectorMode VM>
FORCE_INLINE void one_butterfly() {
    DataflowBuffer cb_even_r(dfb::even_r);
    DataflowBuffer cb_even_i(dfb::even_i);
    DataflowBuffer cb_odd_r(dfb::odd_r);
    DataflowBuffer cb_odd_i(dfb::odd_i);
    DataflowBuffer cb_tw_r(dfb::twiddle_r);
    DataflowBuffer cb_tw_i(dfb::twiddle_i);
    DataflowBuffer cb_tw_odd_r(dfb::tw_odd_r);
    DataflowBuffer cb_tw_odd_i(dfb::tw_odd_i);

    cb_even_r.wait_front(1);
    cb_even_i.wait_front(1);
    cb_odd_r.wait_front(1);
    cb_odd_i.wait_front(1);
    cb_tw_r.wait_front(1);
    cb_tw_i.wait_front(1);

    cmul<VM>(dfb::odd_r, dfb::odd_i, dfb::twiddle_r, dfb::twiddle_i, dfb::tw_odd_r, dfb::tw_odd_i);

    cb_odd_r.pop_front(1);
    cb_odd_i.pop_front(1);
    cb_tw_r.pop_front(1);
    cb_tw_i.pop_front(1);

    cb_tw_odd_r.wait_front(1);
    cb_tw_odd_i.wait_front(1);

    sfpu_binop_push<OP_ADD, VM>(dfb::even_r, dfb::tw_odd_r, dfb::out0_r);
    sfpu_binop_push<OP_ADD, VM>(dfb::even_i, dfb::tw_odd_i, dfb::out0_i);
    sfpu_binop_push<OP_SUB, VM>(dfb::even_r, dfb::tw_odd_r, dfb::out1_r);
    sfpu_binop_push<OP_SUB, VM>(dfb::even_i, dfb::tw_odd_i, dfb::out1_i);

    cb_even_r.pop_front(1);
    cb_even_i.pop_front(1);
    cb_tw_odd_r.pop_front(1);
    cb_tw_odd_i.pop_front(1);
}

void kernel_main() {
    const uint32_t batch_per_core = get_arg(args::batch_per_core);

    compute_kernel_hw_startup(dfb::even_r, dfb::out0_r);
    copy_init(dfb::even_r);

    for (uint32_t b = 0; b < batch_per_core; ++b) {
        // In-tile butterflies (reader packs 512 valid pairs per CB in
        // positions 0..511 = face 0 + face 1).
#if USE_SUBTILE_SFPU == 1
        for (uint32_t k = 0; k < IN_TILE_BFLYS_PER_ROW; ++k) {
            one_butterfly<ckernel::VectorMode::R>();
        }
#else
        for (uint32_t k = 0; k < IN_TILE_BFLYS_PER_ROW; ++k) {
            one_butterfly<ckernel::VectorMode::RC>();
        }
#endif
        // Cross-tile butterflies (full 1024-element tiles).
        for (uint32_t k = 0; k < CROSS_TILE_PAIRS_PER_ROW; ++k) {
            one_butterfly<ckernel::VectorMode::RC>();
        }
    }
}
