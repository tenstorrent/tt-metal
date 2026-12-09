// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0

// aten_reduce compute: float32 sum / mean, and (R4) the index-carrying selections. Compile-time variants:
//   last-dim keepdim (Phase 0 / R1, CT arg general_dims = 0): the block operations below, unchanged.
//   general dims (R2, op_design.md "general_dims_strided_stream"): see GENERAL DIMS further down.
//   REDUCE_OP_SELECT (R4: amax / amin / max / min / argmax / argmin, always on the general stream): see
//   INDEX-CARRYING SELECT further down; the sum / mean code is not compiled into it.
//   REDUCE_OP_FOLD (R7: prod, all, any, the bool sum, always on the general stream): see ELEMENTWISE FOLD further down.
// R7 (int32_bool) adds an int32 x (CT int_x): the general sum runs on the reduce helper's Int32 SFPU path (fmt Int32:
// add_int_tile folds, sfpu_reduce<SUM, Int32>, wrapping mod 2^32), and the select on int order keys (INT_KEYS).
// R5 (bf16_in_fp32_dest) adds a bfloat16 x to all of them. It unpacks into the float32 DEST losslessly (through SrcA:
// bf16 is a subset of tf32), every fold and partial stays float32, and only the result CBs are bf16. Last dim: the bf16
// slice always folds through the packer onto the float32 cb_slice_accumulator, and the helper's SFPU path collapses
// that Float32 tile (the helper would send a Float16_b SUM to the FPU). General sum / mean: fold_units_block (RAW-LLK
// STEP 5). Selections: unchanged (keys from exact values). A bf16 sum / mean result is rounded once, to nearest EVEN,
// in DEST on its result lanes only (RAW-LLK STEP 6), then packed exactly.
//
// Block operations owned here (op_design.md, "Block schedule"):
//   slice_to_dst0          (last dim, every regime) copy_tile each slice tile into DEST (UnpackToDestFp32, lossless)
//                          and let the packer accumulate it onto this core's float32 accumulator tile
//                          (cb_slice_accumulator; the first pack seeds it), then reload the accumulator into DEST 0.
//   last_dim_finalize      Perf 2 (RAW-LLK STEP 1): ONE raw SFPU pass collapses DEST 0's rows (the LLK's own
//                          perform_reduce_row_sum_tile sequence) and, for an output tile, scales (mean) / rounds (bf16)
//                          column 0 and zeroes faces 1 / 3's column 0. Row split: one per output row ->
//                          cb_output_tiles.
//   W split (Perf 2)       a member collapses its own slice in the COMPACT layout (all 32 row sums in face 0) and its
//                          writer ships face 0 only (1 KiB, four members per gather page); the root collapses its own
//                          slice, adds each gathered member's 32 row sums lane-scoped as its page lands, posts, packs.
//   drain_stream_pad_block pop the unread pad slots of the reader's last nominal quantum (pad may be 0).
//   release_scaler_once    pop cb_reduce_scaler (the helper waits on it but leaves the pop to the caller).
//
// The packer's float32 L1 accumulation rounds like the SFPU add (measured bit-exact against the SFPU fold on
// 7 shapes x 3 distributions). The W-split sum is the group's row sums added in member order (each member's slice a
// sequential float32 sum, collapsed); NaN / inf propagate. Perf 2 changed the summation order there (members collapse
// before the combine): within the golden 2 sqrt(n) 2^-23 M bound (worst 0.086 of it, base 0.085 on the same cell).
//
// mean's 1/n: multiplies DEST by float32(1/W) on the SFPU (bits from the host, RT), never a scaler tile through SrcB
// (reduce_mean relies on AccumulateViaAdd's finalize arming the SFPU, a datapath that truncates fp32 to tf32).
//
// RAW-LLK STEP 1 (measured helper bypass, Perf 2, perf_experiments/last_dim_collapse): last_dim_finalize and the
// W-split
//   combine below. Helper: compute_kernel_lib::reduce<SUM, REDUCE_ROW, ..., ReduceFp32Mode::Accurate, ReduceTile> (the
//   SFPU path) as the one-tile collapse, with Refinement 3's finish_row_sums as its post-op. Gaps: per call it
//   reconfigs, re-inits copy / sfpu_reduce (replay record), waits on the scaler, walks the whole tile, then needs a
//   separate post pass (its collapse leaves faces 1 / 3 holding the folded input, and the REDUCE_ROW pack mask keeps
//   tile column 16); no lane-scoped ROW collapse with a fused post-op; no COMPACT collapse layout (32 row sums in one 1
//   KiB face) for a cross-core combine, and no lane-scoped combine of collapsed partials. Measured (BH p150b, device
//   ns): (64,5120) mean (G 10) 6019 -> 5761, (1,32,8192) mean (G 20) 6897 -> 5826, bf16 (64,5120) 4847 -> 4518, q_norm
//   row split 5474 -> 5319 (raw collapse alone, bit-exact with the helper's). The collapse re-issues the LLK's own
//   perform_reduce_row_sum_tile instructions (aten_reduce_finalize::row_group / tree_full, ckernel_sfpu_reduce.h): an
//   LLK change there must be mirrored here (perf_experiments/last_dim_collapse bit-exactness checks catch drift).
//
#include <cstdint>

#include "api/compute/cb_api.h"
#include "api/compute/compute_kernel_api.h"
#include "api/compute/compute_kernel_hw_startup.h"
#include "api/compute/add_int_sfpu.h"
#include "api/compute/eltwise_binary_sfpu.h"
#include "api/compute/eltwise_unary/binop_with_scalar.h"
#include "api/compute/eltwise_unary/fill.h"
#include "api/compute/pack.h"
#include "api/compute/reconfig_data_format.h"
#include "api/compute/reg_api.h"
#include "api/compute/tile_move_copy.h"
#include "ttnn/cpp/ttnn/kernel_lib/dest_helpers.hpp"
#include "ttnn/cpp/ttnn/kernel_lib/eltwise/api/chain.hpp"
#include "ttnn/cpp/ttnn/kernel_lib/reduce_helpers_compute.hpp"
#include "ttnn/cpp/ttnn/kernel_lib/perf_instrumentation.hpp"
#include "ttnn/cpp/ttnn/operations/aten_reduce/device/kernels/aten_reduce_args.hpp"
#include "ttnn/cpp/ttnn/operations/aten_reduce/device/kernels/aten_reduce_sum_fold.hpp"

namespace ckl = compute_kernel_lib;

#ifdef TRISC_MATH
namespace aten_reduce_detail {
// Every SFPU body runs once with the SFPU dest address at tile 0 (VectorMode::RC_custom); every address is explicit. In
// sfpi dst_reg units a DEST tile is 32 rows and face f starts at f * 8; a face is walked [rg0-even, rg0-odd, rg1-even,
// ...], so column 0 of row group rg is the even-parity vector at +2 * rg.
constexpr uint32_t DST_FACE_SIZE_SFPI = 8;

// R5 (bf16_in_fp32_dest): the float32 lanes of DEST vector `a` rounded to bfloat16 values, to nearest with ties to
// EVEN, in place: bits + 0x7FFF + bit 16, the low 16 bits cleared (the arithmetic of typecast Float32 -> Float16_b).
// The packer's own float32 -> bfloat16 conversion then is exact. Measured: alone it rounds ties AWAY from zero
// (1 + 2^-8 -> 1 + 2^-7), and a bf16 x's float32 sum is often exact, so its ties are real (0.2-0.5% of the results
// of short streams missed torch's once-rounded result by 1 ulp without this step).
sfpi_inline void round_vector_to_bf16(const uint32_t a) {
    // the raw 32-bit DEST words (U32: no conversion), i.e. the float32 bit patterns
    sfpi::vUInt b = sfpi::dst_reg[a].mode<sfpi::DataLayout::U32>();
    const sfpi::vUInt lsb = (b >> 16u) & 1u;
    b = b + 0x7FFF;
    b = b + lsb;
    b = b & 0xFFFF0000u;
    sfpi::dst_reg[a].mode<sfpi::DataLayout::U32>() = b;
}

}  // namespace aten_reduce_detail
#endif

// =====================================================================================================================
// GENERAL DIMS (R2): any set of reduced dims, keepdim either way.
//
// The core's work is a range of the op's stream (the reader's file head): units of S tiles each, the first entered
// at stream offset s0, L tiles in all. Per unit, ONE block operation (fold_units_block) folds the unit's tiles
// elementwise in float32 (int32: wrapping) on the SFPU and collapses within the tile at compile time:
//   COLLAPSE_ROW    (W reduced, H kept): sfpu_reduce<REDUCE_ROW>. Column 0.
//   COLLAPSE_COL    (H reduced, W kept): sfpu_reduce<REDUCE_COL>. Row 0.
//   COLLAPSE_SCALAR (H and W reduced): REDUCE_ROW then REDUCE_COL on the same DEST tile. Element (0, 0).
//   COLLAPSE_NONE   (outer dims only): no within-tile collapse; the whole tile is the result.
// Only the result lanes are meaningful: the writer copies exactly those (and zeroes everything else), so the
// collapse's leftovers outside them (faces 1 / 3 after a ROW collapse, rows > 0 after a COL one) never reach the
// output. Row split (G == 1): each unit result is final (x 1/n for mean) -> cb_unit_results. Groups (G >= 2): unit
// results are partials -> cb_unit_results -> writer (assembled into the member's partial output tile; rows [0, R) of it
// are sent to the root's gather pages, R = the OT's valid rows rounded up to a 4-row group, P = 2 * (16 / R) members
// per page when R <= 16); the root then folds the group's partials row-scoped (combine_block) and scales ->
// cb_output_tiles.
//
// RAW-LLK STEP 8 (measured helper bypass, Perf 1; aten_reduce_sum_fold.hpp head for the mechanism and numbers):
//   fold_units_block's batched fold (fold_stream_to_dst0) and combine_block's row-scoped / compacted fold.
//   Helper bypassed: compute_kernel_lib::reduce<SUM, ..., ReduceFp32Mode::Accurate, ReduceTile> (its SFPU fold:
//   copy_tile + add_binary_tile / add_int_tile per tile). Gaps: (a) speed: copy_tile drains the SFPU before every
//   unpack and the helper has no multi-tile unpack-then-fold mode (measured 3508 -> 2624 unpack-thread cycles per
//   member, (4,33,1000) keepdim=False 9221 -> 6608 ns with the combine); (b) the helper's SFPU path cannot fold
//   without collapsing (COLLAPSE_NONE; ReduceWithinTile::Skip is AccumulateViaAdd-only, an FPU datapath that
//   truncates float32 to tf32); (c) it keys its datapath on the input CB's format and sends a Float16_b SUM to the
//   FPU reduce_tile, whose result misses the once-rounded float32 sum (a bfloat16 x). Same arithmetic as the
//   helper: copy_tile (UnpackToDestFp32, lossless; bf16 through SrcA, lossless), SFPADD / SFPIADD in stream order
//   (bit-exact with add_binary_tile / add_int_tile), sfpu_reduce<SUM, fmt, ROW / COL> to collapse. The combine has no
//   helper at all (no many-to-one gather combine, no row-scoped fold). What would close the gap: a batched
//   (k-tiles-per-SFPU-pass) fold and a skip-collapse option on the helper's SFPU path, and an fp32_mode opt-in for
//   Float16_b SUM in is_sfpu_reduce_path.
//
// RAW-LLK STEP 6 (documented gap, R5): round_vector_to_bf16 and its walks (last_dim_finalize's column 0, then
//   round_result_to_bf16 by collapse kind, round_rows_to_bf16 on a group root's valid rows). API considered:
//   typecast_tile<Float32, Float16_b>, the same arithmetic (bits + 0x7FFF + bit 16, low half cleared). Gap: it walks
//   the whole tile (32 vectors) with no vector mode, and a result occupies 1-8 vectors of it: measured +250 ns per
//   output tile on the critical path (bf16 (1,16,128,128) row split 2532 -> 2793 ns, CLIP pool's group root 3774 ->
//   4013) vs 2639 / 3840 lane-scoped. The packer alone is not enough: it rounds float32 -> bfloat16 to nearest with
//   ties AWAY from zero (measured, 1 + 2^-8 -> 1 + 2^-7), and a bf16 x's float32 sum is often exact, so ties are real
//   (integer-valued x: 5.5-12.5% of the results; 3 * N(0,1): 0.2-0.5% on short streams). What would close the gap: a
//   vector-mode / lane-scoped float32 -> bfloat16 RNE (typecast_tile with a VectorMode), or a packer RNE mode.
// =====================================================================================================================

constexpr uint32_t COLLAPSE_NONE = aten_reduce::collapse::NONE;
constexpr uint32_t COLLAPSE_ROW = aten_reduce::collapse::ROW;
constexpr uint32_t COLLAPSE_COL = aten_reduce::collapse::COL;
constexpr uint32_t COLLAPSE_SCALAR = aten_reduce::collapse::SCALAR;

// R5: round the result lanes of a `collapse` result tile (the lanes the writer reads: column 0 after ROW, row 0 after
// COL, (0, 0) after both, all of it for NONE or an assembled output tile) to bfloat16, to nearest even, in place.
#ifdef TRISC_MATH
namespace aten_reduce_detail {
template <uint32_t collapse>
inline void round_lanes_to_bf16_body() {
    if constexpr (collapse == COLLAPSE_ROW) {  // column 0: the even-parity vector of each 4-row group, faces 0 / 2
#pragma GCC unroll 4
        for (uint32_t rg = 0; rg < 4; ++rg) {
            round_vector_to_bf16(2 * rg);
            round_vector_to_bf16(2 * DST_FACE_SIZE_SFPI + 2 * rg);
        }
    } else if constexpr (collapse == COLLAPSE_COL) {  // row 0: row group 0 of faces 0 / 1, both parities
        round_vector_to_bf16(0);
        round_vector_to_bf16(1);
        round_vector_to_bf16(DST_FACE_SIZE_SFPI);
        round_vector_to_bf16(DST_FACE_SIZE_SFPI + 1);
    } else if constexpr (collapse == COLLAPSE_SCALAR) {  // (0, 0)
        round_vector_to_bf16(0);
    } else {
#pragma GCC unroll 0
        for (uint32_t i = 0; i < 4 * DST_FACE_SIZE_SFPI; ++i) {
            round_vector_to_bf16(0);
            sfpi::dst_reg++;
        }
    }
}

// Rows [0, valid_rows) of the tile, all 32 columns: where every result of an output tile lies (a group root's
// combined OT: assembled lanes or a whole direct tile; the rows past valid_rows are output padding, zeroed by the
// writer). One 4-row group is 2 vectors (both column parities) in each face of a face pair.
inline void round_rows_to_bf16_body(const uint32_t valid_rows) {
    const uint32_t groups = (valid_rows + 3) / 4;  // 4-row groups, 8 per tile
    const uint32_t top = groups < 4 ? groups : 4;
#pragma GCC unroll 0
    for (uint32_t g = 0; g < 4; ++g) {  // faces 0 / 1 (rows 0..15), then step to face 2
        if (g < top) {
            round_vector_to_bf16(0);
            round_vector_to_bf16(1);
            round_vector_to_bf16(DST_FACE_SIZE_SFPI);
            round_vector_to_bf16(DST_FACE_SIZE_SFPI + 1);
        }
        sfpi::dst_reg += 2;
    }
    // on to face 2 (+8 vectors; one TTINCRWC encodes at most 3)
    sfpi::dst_reg += 3;
    sfpi::dst_reg += 3;
    sfpi::dst_reg += 2;
#pragma GCC unroll 0
    for (uint32_t g = 4; g < groups; ++g) {  // faces 2 / 3 (rows 16..31)
        round_vector_to_bf16(0);
        round_vector_to_bf16(1);
        round_vector_to_bf16(DST_FACE_SIZE_SFPI);
        round_vector_to_bf16(DST_FACE_SIZE_SFPI + 1);
        sfpi::dst_reg += 2;
    }
}
}  // namespace aten_reduce_detail
#endif

// A group root's combined output tile (R5): rows [0, valid_rows) rounded to bfloat16, to nearest even.
template <bool ROUND>
ALWI void round_rows_to_bf16(uint32_t dst, uint32_t valid_rows) {
    if constexpr (ROUND) {
        fill_tile_init();  // SFPU address-mode setup for the custom walk
        MATH((_llk_math_eltwise_unary_sfpu_params_(
            aten_reduce_detail::round_rows_to_bf16_body, dst, VectorMode::RC_custom, valid_rows)));
    } else {
        (void)dst;
        (void)valid_rows;
    }
}

template <uint32_t collapse, bool ROUND>
ALWI void round_result_to_bf16(uint32_t dst) {
    if constexpr (ROUND) {
        fill_tile_init();  // SFPU address-mode setup for the custom walk
        MATH((_llk_math_eltwise_unary_sfpu_params_(
            aten_reduce_detail::round_lanes_to_bf16_body<collapse>, dst, VectorMode::RC_custom)));
    } else {
        (void)dst;
    }
}

// =====================================================================================================================
// The general sum / mean's per-unit FINALIZE (Perf 1, perf_experiments/unit_finalize_scope): ONE custom SFPU pass per
// unit (after the stream fold, before the pack): the within-tile collapse re-issued as immediate (TTI_) SFPU
// instructions (the LLK's runtime-encoded loads / stores and its replay windows inline), SCALAR's COL step scoped to
// column 0 (the only meaningful column after its ROW step), then the row split's post-op (mean x float32(1/n), bf16
// RNE) on the result lanes only (column 0 after ROW: 8 vectors; row 0 after COL: 4; (0, 0) after SCALAR: 1; the tile
// for NONE); no per-unit sfpu_reduce_init / binop init, fill_tile_init once per block. RAW-LLK STEP 10 (measured helper
// / API bypass): sfpu_reduce<SUM, fmt, ROW / COL> (+ sfpu_reduce_init) and mul_unary_tile (+
// binop_with_scalar_tile_init). Gap: neither can be scoped to the lanes that matter (sfpu_reduce walks the whole tile:
// 31 of 32 vector ops of a SCALAR collapse, 24 of 32 of ROW, 28 of 32 of COL land on lanes the writer never reads;
// mul_unary_tile has no lane-scoped vector mode), and every init / call costs a STALLWAIT + config writes on the
// critical math thread. Same instructions in the same order on the result lanes (the LLK's loads, tree adds A1 B1 A2 B2
// A3 B3, horizontal_reduce butterfly, cross-face add, SFPTRANSP, half tree, stores; the SFPMUL of
// calculate_binop_with_scalar<MUL>): bit-identical results. Measured (BH p150b, device ns): BN mean (4,16,30,30) row
// split 3074 -> 2861, pool (2,128,1024) d1 4648 -> 4465, (4,33,1000) mean keepdim=False 6073 -> 5836. What would close
// the gap: a lane-scoped sfpu_reduce (e.g. a COL pass over column 0 only) and a vector-mode / lane-scoped
// mul_unary_tile. NOTE: the TTI_ sequence mirrors ckernel_sfpu_reduce.h (perform_reduce_row_sum_tile /
// perform_reduce_col_sum_avg, init_reduce_sum_avg's replay windows): an LLK change there must be mirrored here
// (the bit-exactness tests in perf_experiments/unit_finalize_scope catch a divergence).
// =====================================================================================================================
#ifdef TRISC_MATH
namespace aten_reduce_finalize {
using namespace ckernel;

template <int V, bool SCALE, bool ROUND>
sfpi_inline void post_vec([[maybe_unused]] const sfpi::vFloat inv_n) {
    if constexpr (SCALE) {
        sfpi::dst_reg[V] = sfpi::dst_reg[V] * inv_n;  // calculate_binop_with_scalar<MUL>'s val * parameter
    }
    if constexpr (ROUND) {
        aten_reduce_detail::round_vector_to_bf16(V);
    }
}

// The post-op on the result lanes of a `collapse` result tile. noinline: no sfpi value lives across the raw TTI_
// collapse that precedes it in the same pass (the sfpi allocator cannot see the LREGs that code clobbers).
template <uint32_t collapse, bool SCALE, bool ROUND>
__attribute__((noinline)) void post_lanes(const uint32_t inv_n_bits) {
    [[maybe_unused]] const sfpi::vFloat inv_n = __builtin_bit_cast(float, inv_n_bits);
    if constexpr (collapse == COLLAPSE_ROW) {
        post_vec<0, SCALE, ROUND>(inv_n);
        post_vec<2, SCALE, ROUND>(inv_n);
        post_vec<4, SCALE, ROUND>(inv_n);
        post_vec<6, SCALE, ROUND>(inv_n);
        post_vec<16, SCALE, ROUND>(inv_n);
        post_vec<18, SCALE, ROUND>(inv_n);
        post_vec<20, SCALE, ROUND>(inv_n);
        post_vec<22, SCALE, ROUND>(inv_n);
    } else if constexpr (collapse == COLLAPSE_COL) {
        post_vec<0, SCALE, ROUND>(inv_n);
        post_vec<1, SCALE, ROUND>(inv_n);
        post_vec<8, SCALE, ROUND>(inv_n);
        post_vec<9, SCALE, ROUND>(inv_n);
    } else if constexpr (collapse == COLLAPSE_SCALAR) {
        post_vec<0, SCALE, ROUND>(inv_n);
    } else {
#pragma GCC unroll 0
        for (uint32_t i = 0; i < 32; ++i) {
            post_vec<0, SCALE, ROUND>(inv_n);
            sfpi::dst_reg++;
        }
    }
}

// init_reduce_sum_avg's replay windows, issued inline: [0, 6) the full tree (LREG0-3 -> LREG0, LREG4-7 -> LREG4,
// interleaved A1 B1 A2 B2 A3 B3), [6, 9) the half tree (LREG0-3 -> LREG0).
template <bool INT>
inline void tree_full() {
    if constexpr (INT) {
        TTI_SFPIADD(0, p_sfpu::LREG3, p_sfpu::LREG2, 4);
        TTI_SFPIADD(0, p_sfpu::LREG7, p_sfpu::LREG6, 4);
        TTI_SFPIADD(0, p_sfpu::LREG2, p_sfpu::LREG1, 4);
        TTI_SFPIADD(0, p_sfpu::LREG6, p_sfpu::LREG5, 4);
        TTI_SFPIADD(0, p_sfpu::LREG1, p_sfpu::LREG0, 4);
        TTI_SFPIADD(0, p_sfpu::LREG5, p_sfpu::LREG4, 4);
    } else {
        TTI_SFPADD(p_sfpu::LREG2, p_sfpu::LCONST_1, p_sfpu::LREG3, p_sfpu::LREG2, 0);
        TTI_SFPADD(p_sfpu::LREG6, p_sfpu::LCONST_1, p_sfpu::LREG7, p_sfpu::LREG6, 0);
        TTI_SFPADD(p_sfpu::LREG1, p_sfpu::LCONST_1, p_sfpu::LREG2, p_sfpu::LREG1, 0);
        TTI_SFPADD(p_sfpu::LREG5, p_sfpu::LCONST_1, p_sfpu::LREG6, p_sfpu::LREG5, 0);
        TTI_SFPADD(p_sfpu::LREG0, p_sfpu::LCONST_1, p_sfpu::LREG1, p_sfpu::LREG0, 0);
        TTI_SFPADD(p_sfpu::LREG4, p_sfpu::LCONST_1, p_sfpu::LREG5, p_sfpu::LREG4, 0);
    }
}
template <bool INT>
inline void tree_half() {
    if constexpr (INT) {
        TTI_SFPIADD(0, p_sfpu::LREG3, p_sfpu::LREG2, 4);
        TTI_SFPIADD(0, p_sfpu::LREG2, p_sfpu::LREG1, 4);
        TTI_SFPIADD(0, p_sfpu::LREG1, p_sfpu::LREG0, 4);
    } else {
        TTI_SFPADD(p_sfpu::LREG2, p_sfpu::LCONST_1, p_sfpu::LREG3, p_sfpu::LREG2, 0);
        TTI_SFPADD(p_sfpu::LREG1, p_sfpu::LCONST_1, p_sfpu::LREG2, p_sfpu::LREG1, 0);
        TTI_SFPADD(p_sfpu::LREG0, p_sfpu::LCONST_1, p_sfpu::LREG1, p_sfpu::LREG0, 0);
    }
}

// perform_reduce_row_sum_tile's body for one 8-row group (group a at DEST row address A, group b at A + 4).
template <uint32_t M, bool INT, uint32_t A>
inline void row_group() {
    constexpr uint32_t B = A + 4;
    TTI_SFPLOAD(p_sfpu::LREG0, M, ADDR_MOD_7, A);
    TTI_SFPLOAD(p_sfpu::LREG1, M, ADDR_MOD_7, A + 2);
    TTI_SFPLOAD(p_sfpu::LREG2, M, ADDR_MOD_7, A + 16);
    TTI_SFPLOAD(p_sfpu::LREG3, M, ADDR_MOD_7, A + 18);
    TTI_SFPLOAD(p_sfpu::LREG4, M, ADDR_MOD_7, B);
    TTI_SFPLOAD(p_sfpu::LREG5, M, ADDR_MOD_7, B + 2);
    TTI_SFPLOAD(p_sfpu::LREG6, M, ADDR_MOD_7, B + 16);
    TTI_SFPLOAD(p_sfpu::LREG7, M, ADDR_MOD_7, B + 18);
    tree_full<INT>();
    ckernel::sfpu::horizontal_reduce<INT>();
    TTI_SFPSTORE(p_sfpu::LREG0, M, ADDR_MOD_7, A);
    TTI_SFPSTORE(p_sfpu::LREG4, M, ADDR_MOD_7, B);
}

// sfpu_reduce<SUM, fmt, REDUCE_ROW>(0) (block 1 x 1): face pairs 0 / 1, row groups 0 / 1, in the LLK's order.
template <uint32_t M, bool INT>
inline void collapse_rows() {
    row_group<M, INT, 0>();
    row_group<M, INT, 8>();
    row_group<M, INT, 32>();
    row_group<M, INT, 40>();
}

// perform_reduce_col_sum_avg's iteration for one column class (upper face U, lower face U + 32, parity offset P).
template <uint32_t M, bool INT, uint32_t U, uint32_t P>
inline void col_class() {
    constexpr uint32_t L = U + 32;
    TTI_SFPLOAD(p_sfpu::LREG0, M, ADDR_MOD_7, U + P);
    TTI_SFPLOAD(p_sfpu::LREG1, M, ADDR_MOD_7, U + P + 4);
    TTI_SFPLOAD(p_sfpu::LREG2, M, ADDR_MOD_7, U + P + 8);
    TTI_SFPLOAD(p_sfpu::LREG3, M, ADDR_MOD_7, U + P + 12);
    TTI_SFPLOAD(p_sfpu::LREG4, M, ADDR_MOD_7, L + P);
    TTI_SFPLOAD(p_sfpu::LREG5, M, ADDR_MOD_7, L + P + 4);
    TTI_SFPLOAD(p_sfpu::LREG6, M, ADDR_MOD_7, L + P + 8);
    TTI_SFPLOAD(p_sfpu::LREG7, M, ADDR_MOD_7, L + P + 12);
    tree_full<INT>();
    if constexpr (INT) {
        TTI_SFPIADD(0, p_sfpu::LREG4, p_sfpu::LREG0, 4);
    } else {
        TTI_SFPADD(p_sfpu::LREG0, p_sfpu::LCONST_1, p_sfpu::LREG4, p_sfpu::LREG0, 0);
    }
    TTI_SFPTRANSP(0, 0, 0, 0);
    tree_half<INT>();
    TTI_SFPSTORE(p_sfpu::LREG0, M, ADDR_MOD_7, U + P);
}

// sfpu_reduce<SUM, fmt, REDUCE_COL>(0): CLASSES = 4 (every column; the LLK's order) or 1 (column class 0 only: the
// even columns of faces 0 / 2, all SCALAR needs after the ROW step left its row sums in column 0).
template <uint32_t M, bool INT, uint32_t CLASSES>
inline void collapse_cols() {
    col_class<M, INT, 0, 0>();
    if constexpr (CLASSES == 4) {
        col_class<M, INT, 0, 2>();
        col_class<M, INT, 16, 0>();
        col_class<M, INT, 16, 2>();
    }
}

// One custom pass: [ROW step] [COL step over CLASSES column classes] [post-op on the result lanes].
template <bool ROW_STEP, uint32_t COL_CLASSES, uint32_t collapse, DataFormat fmt, bool SCALE, bool ROUND>
inline void finalize_body([[maybe_unused]] const uint32_t inv_n_bits) {
    constexpr bool INT = fmt == DataFormat::Int32;
    constexpr uint32_t M = static_cast<uint32_t>(GetSfpLoadStoreInstrMod<fmt, DST_ACCUM_MODE>());
    if constexpr (ROW_STEP) {
        collapse_rows<M, INT>();
    }
    if constexpr (COL_CLASSES > 0) {
        collapse_cols<M, INT, COL_CLASSES>();
    }
    if constexpr (SCALE || ROUND) {
        post_lanes<collapse, SCALE, ROUND>(inv_n_bits);
    }
}
}  // namespace aten_reduce_finalize
#endif

template <bool ROW_STEP, uint32_t COL_CLASSES, uint32_t collapse, DataFormat fmt, bool SCALE, bool ROUND>
ALWI void finalize_unit(uint32_t inv_n_bits) {
    if constexpr (ROW_STEP || COL_CLASSES > 0 || SCALE || ROUND) {
        MATH((_llk_math_eltwise_unary_sfpu_params_(
            aten_reduce_finalize::finalize_body<ROW_STEP, COL_CLASSES, collapse, fmt, SCALE, ROUND>,
            0,
            VectorMode::RC_custom,
            inv_n_bits)));
    } else {
        (void)inv_n_bits;
    }
}

// Per-stage zones (perf_instrumentation.hpp, PERMANENT; free when the profiler is off), every variant:
//   compute_first_wait    cb_wait_front(cb_input_tiles, 1) before the first fold: time to the first stream tile
//                         (unpack thread only; math / pack record ~0).
//   compute_units /       the stream fold + collapse + pack of every unit (general / select / fold) or the slice
//   compute_slice         (last dim). Occupancy: it encloses the per-tile CB waits (inside the helpers too).
//   compute_combine_wait  group root: cb_wait_front on the gathered partials (unpack thread).
//   compute_combine       group root: the combine fold + collapse / post + pack (last dim: the root's own collapse,
//                         then the gathered pages, each waited inside the zone, so it is occupancy there).

// ---- the general sum / mean's SFPU block operations (aten_reduce_sum_fold.hpp, RAW-LLK STEP 8) ----
template <bool INT, int K>
ALWI void sum_fold_full() {
    MATH((_llk_math_eltwise_unary_sfpu_params_(aten_reduce_sum::fold_full_body<K, INT>, 0, VectorMode::RC_custom)));
}
template <bool INT, int K>
ALWI void sum_fold_rows(uint32_t groups) {
    MATH((_llk_math_eltwise_unary_sfpu_params_(
        aten_reduce_sum::fold_rows_body<K, INT>, 0, VectorMode::RC_custom, groups)));
}
ALWI void sum_scale_rows(uint32_t groups, uint32_t inv_n_bits) {
    MATH((_llk_math_eltwise_unary_sfpu_params_(
        aten_reduce_sum::scale_rows_body, 0, VectorMode::RC_custom, groups, inv_n_bits)));
}
template <bool INT>
ALWI void sum_fold_block(uint32_t o, uint32_t groups) {
    MATH((_llk_math_eltwise_unary_sfpu_params_(
        aten_reduce_sum::fold_block_body<INT>, 0, VectorMode::RC_custom, o, groups)));
}
ALWI void sum_zero_rows_from(uint32_t first_group) {
    MATH((_llk_math_eltwise_unary_sfpu_params_(
        aten_reduce_sum::zero_rows_from_body, 0, VectorMode::RC_custom, first_group)));
}

// Which stream tiles carry x's padding along a reduced, non-aligned W / H (a sum's padding is masked in compute, Perf
// 1): two counters over the core's stream position s (from s0, continuous across units: the unit stream S is a multiple
// of both periods). W padded iff s mod w_mod == w_mod - 1 (w_mod = W's extent, the innermost axis); H padded iff s mod
// h_mod >= h_thr (h_mod = prod(ext[0..h_axis]), h_thr = prod(ext[0..h_axis - 1]) * (ext[h_axis] - 1)). Host:
// aten_reduce_program_descriptor._pad_mask_args. MW / MH = W / H mod 32 when reduced (CT), else 0 (compiled out).
constexpr uint32_t PAD_COLS_FLAG = 1;  // aten_reduce_sum::PAD_MASK_COLS (the header's constants are TRISC_MATH-only)
constexpr uint32_t PAD_ROWS_FLAG = 2;  // aten_reduce_sum::PAD_MASK_ROWS
struct PadCursor {
    uint32_t w_mod, wc, h_mod, h_thr, hc;
    void init() {  // the periods are common args, the core's counters per-core args
        w_mod = get_common_arg_val<uint32_t>(aten_reduce::compute_sum_common::W_MOD);
        wc = get_arg_val<uint32_t>(aten_reduce::compute_sum_rt::W_C);
        h_mod = get_common_arg_val<uint32_t>(aten_reduce::compute_sum_common::H_MOD);
        h_thr = get_common_arg_val<uint32_t>(aten_reduce::compute_sum_common::H_THR);
        hc = get_arg_val<uint32_t>(aten_reduce::compute_sum_rt::H_C);
    }
    template <uint32_t MW, uint32_t MH>
    uint32_t next() {
        uint32_t f = 0;
        if constexpr (MW != 0) {
            f |= wc == w_mod - 1 ? PAD_COLS_FLAG : 0;
            if (++wc == w_mod) {
                wc = 0;
            }
        }
        if constexpr (MH != 0) {
            f |= hc >= h_thr ? PAD_ROWS_FLAG : 0;
            if (++hc == h_mod) {
                hc = 0;
            }
        }
        return f;
    }
};

// DEST tile dst: its padded columns / rows (flags) <- +0 by selection (aten_reduce_sum::mask_padding_body).
template <bool INT, uint32_t MW, uint32_t MH>
ALWI void mask_padding(uint32_t dst, uint32_t flags) {
    MATH((_llk_math_eltwise_unary_sfpu_params_(
        aten_reduce_sum::mask_padding_body<INT, static_cast<int>(MW), static_cast<int>(MH)>,
        dst,
        VectorMode::RC_custom,
        flags)));
}

// DST[0] = the in-order sum of n streamed tiles of cb (RAW-LLK STEP 8): tile 0 seeds DST[0]; then up to 3 tiles are
// unpacked into DST[1..3] back to back and folded in one SFPU pass, ((acc + t1) + t2) + t3: float32 (fmt Float32; a
// bfloat16 cb unpacks through SrcA, losslessly) or int32 wrapping mod 2^32 (fmt Int32). A tile carrying x's padding
// along a reduced dim is masked in DEST after the batch's copies (they stay back to back) and before the fold that
// reads it (the seed lazily, with the first batch). Caller: copy_init(cb), tile_regs_acquire, fill_tile_init.
template <uint32_t cb, DataFormat fmt, uint32_t MW, uint32_t MH>
ALWI void fold_stream_to_dst0(uint32_t n, PadCursor& pad) {
    constexpr bool INT = fmt == DataFormat::Int32;
    cb_wait_front(cb, 1);
    copy_tile(cb, 0, 0);
    cb_pop_front(cb, 1);
    uint32_t f0 = pad.template next<MW, MH>();
    for (uint32_t i = 1; i < n;) {
        const uint32_t k = n - i < 3 ? n - i : 3;
        [[maybe_unused]] uint32_t fl[3];
        for (uint32_t j = 0; j < k; ++j) {
            cb_wait_front(cb, 1);
            copy_tile(cb, 0, 1 + j);
            cb_pop_front(cb, 1);
            fl[j] = pad.template next<MW, MH>();
        }
        if constexpr (MW != 0 || MH != 0) {
            if (f0) {
                mask_padding<INT, MW, MH>(0, f0);
                f0 = 0;
            }
            for (uint32_t j = 0; j < k; ++j) {
                if (fl[j]) {
                    mask_padding<INT, MW, MH>(1 + j, fl[j]);
                }
            }
        }
        if (k == 3) {
            sum_fold_full<INT, 3>();
        } else if (k == 2) {
            sum_fold_full<INT, 2>();
        } else {
            sum_fold_full<INT, 1>();
        }
        i += k;
    }
    if constexpr (MW != 0 || MH != 0) {
        if (f0) {
            mask_padding<INT, MW, MH>(0, f0);  // a one-tile unit
        }
    }
}

// fold_units_block (RAW-LLK STEPS 8 and 10): per unit, fold its `len` tiles of cb_in into DST[0]
// (fold_stream_to_dst0), finalize it in ONE custom SFPU pass (finalize_unit: the within-tile collapse; SCALE / ROUND,
// the row split's post-op: mean x float32(1/n), bf16 RNE, on the result lanes), pack one tile -> cb_out. Every collapse
// (NONE: no collapse), float32 / bfloat16 / int32 x. A group member's unit result is a raw partial (no post-op).
template <
    uint32_t collapse,
    uint32_t cb_in,
    uint32_t cb_out,
    DataFormat fmt,
    uint32_t MW,
    uint32_t MH,
    bool SCALE,
    bool ROUND>
ALWI void fold_units_block(uint32_t units, uint32_t len, uint32_t inv_n_bits, PadCursor& pad) {
    constexpr bool HAS_ROW = collapse == COLLAPSE_ROW || collapse == COLLAPSE_SCALAR;
    constexpr uint32_t COL_CLASSES = collapse == COLLAPSE_SCALAR ? 1 : (collapse == COLLAPSE_COL ? 4 : 0);
    copy_init(cb_in);
    fill_tile_init();  // once per block: the custom passes re-arm nothing
    for (uint32_t u = 0; u < units; ++u) {
        tile_regs_acquire();
        fold_stream_to_dst0<cb_in, fmt, MW, MH>(len, pad);
        finalize_unit<HAS_ROW, COL_CLASSES, collapse, fmt, SCALE, ROUND>(inv_n_bits);
        cb_reserve_back(cb_out, 1);
        tile_regs_commit();
        tile_regs_wait();
        pack_tile(0, cb_out);
        tile_regs_release();
        cb_push_back(cb_out, 1);
    }
}

template <
    uint32_t cb_input_tiles,
    uint32_t cb_reduce_scaler,
    uint32_t cb_gathered_partials,
    uint32_t cb_output_tiles,
    uint32_t cb_unit_results,
    uint32_t read_batch_tiles,
    uint32_t cores_per_row,
    uint32_t collapse,
    bool round_bf16,
    DataFormat fmt,
    uint32_t sum_rows,
    uint32_t sum_per_page,
    uint32_t mask_w_cols,
    uint32_t mask_h_rows>
ALWI void general_dims_kernel() {
    using namespace aten_reduce;
    const uint32_t s0 = get_arg_val<uint32_t>(compute_general_rt::S0);  // stream offset inside the first unit
    const uint32_t stream_tiles = get_arg_val<uint32_t>(compute_general_rt::STREAM_TILES);  // L
    const uint32_t unit_stream = get_common_arg_val<uint32_t>(compute_general_common::UNIT_STREAM);  // S: tiles/unit
    const uint32_t is_root = get_arg_val<uint32_t>(compute_general_rt::IS_ROOT);
    const uint32_t gather_count = get_arg_val<uint32_t>(compute_general_rt::GATHER_COUNT);  // the root's group size
    const uint32_t inv_n_bits = get_common_arg_val<uint32_t>(compute_general_common::INV_N_BITS);
    const uint32_t root_valid_rows = get_arg_val<uint32_t>(compute_sum_rt::ROOT_VALID_ROWS);  // <= 32
    constexpr bool grouped = cores_per_row > 1;

    compute_kernel_hw_startup(cb_input_tiles, cb_reduce_scaler, cb_unit_results);

    // The row split's post-op (finalize_unit: mean x float32(1/n), a bf16 output rounded once); a group member's unit
    // result is a raw float32 / int32 partial (the root scales and rounds its combined rows).
#if defined(REDUCE_OP_MEAN)
    constexpr bool unit_scale = !grouped;
#else
    constexpr bool unit_scale = false;
#endif
    constexpr bool unit_round = !grouped && round_bf16;

    // ---- fold_units_block: the rest of the first unit (s0 > 0), the whole units, the last unit's head ----
    const uint32_t lead_room = unit_stream - s0;
    const uint32_t lead = s0 == 0 ? 0 : (stream_tiles < lead_room ? stream_tiles : lead_room);
    const uint32_t whole = (stream_tiles - lead) / unit_stream;
    const uint32_t tail = (stream_tiles - lead) % unit_stream;
    {
        MaybeDeviceZoneScope("compute_first_wait");
        cb_wait_front(cb_input_tiles, 1);
    }
    {
        MaybeDeviceZoneScope("compute_units");
        PadCursor pad;
        pad.init();  // the host's PadCursor counters
        if (lead > 0) {
            fold_units_block<
                collapse,
                cb_input_tiles,
                cb_unit_results,
                fmt,
                mask_w_cols,
                mask_h_rows,
                unit_scale,
                unit_round>(1, lead, inv_n_bits, pad);
        }
        if (whole > 0) {
            fold_units_block<
                collapse,
                cb_input_tiles,
                cb_unit_results,
                fmt,
                mask_w_cols,
                mask_h_rows,
                unit_scale,
                unit_round>(whole, unit_stream, inv_n_bits, pad);
        }
        if (tail > 0) {
            fold_units_block<
                collapse,
                cb_input_tiles,
                cb_unit_results,
                fmt,
                mask_w_cols,
                mask_h_rows,
                unit_scale,
                unit_round>(1, tail, inv_n_bits, pad);
        }
    }

    // ---- drain_stream_pad_block: the reader pushed ceil(L / q) nominal quanta of q = read_batch_tiles ----
    const uint32_t pad = (read_batch_tiles - stream_tiles % read_batch_tiles) % read_batch_tiles;
    if (pad > 0) {
        cb_wait_front(cb_input_tiles, pad);
        cb_pop_front(cb_input_tiles, pad);
    }

    // ---- combine_block (root of a group, RAW-LLK STEP 8): fold the members' partial OTs in member order, only on the
    // DEST vectors of the OT's valid rows, each page as the reader publishes it (per-member flags: as it lands), scale
    // those rows (mean), round them (bf16), pack. Every member ships rows [0, sum_rows) of its partial (writer).
    if constexpr (grouped) {
        if (is_root) {
            constexpr bool INT = fmt == DataFormat::Int32;
            {
                MaybeDeviceZoneScope("compute_combine_wait");
                cb_wait_front(cb_gathered_partials, 1);
            }
            MaybeDeviceZoneScope("compute_combine");
            reconfig_data_format_srca(cb_input_tiles, cb_gathered_partials);
            copy_init(cb_gathered_partials);
            tile_regs_acquire();
            fill_tile_init();  // SFPU address-mode setup for the custom walks
            uint32_t groups;
            if constexpr (sum_per_page > 1) {
                // compacted: page t holds members [tP, tP + P), member m's rows in block m % P (16 / R blocks per face
                // pair). Page t is unpacked once into DEST slot s (page 0 -> tile 0 = ACC; then slots 1..3 in turn),
                // its blocks folded into ACC in member order; rows [R, 32) of tile 0 (other blocks) are zeroed after.
                constexpr uint32_t P = sum_per_page;
                constexpr uint32_t SPF = 16 / sum_rows;
                groups = sum_rows / 4;
                const uint32_t pages = (gather_count + P - 1) / P;
                for (uint32_t t = 0; t < pages; ++t) {
                    const uint32_t slot = t == 0 ? 0 : 1 + (t - 1) % 3;
                    cb_wait_front(cb_gathered_partials, 1);
                    copy_tile(cb_gathered_partials, 0, slot);
                    cb_pop_front(cb_gathered_partials, 1);
                    const uint32_t end = (t + 1) * P < gather_count ? (t + 1) * P : gather_count;
                    for (uint32_t m = t * P + (t == 0 ? 1 : 0); m < end; ++m) {  // the root's own block is ACC
                        const uint32_t j = m - t * P;
                        sum_fold_block<INT>(32 * slot + 16 * (j / SPF) + 2 * ((j % SPF) * groups), groups);
                    }
                }
                sum_zero_rows_from(groups);
            } else {
                // one page per member (rows [0, sum_rows) > 16): the root's own (whole) seeds ACC, then up to 3
                // members per SFPU pass, row-scoped to the root OT's valid rows.
                groups = (root_valid_rows + 3) / 4;
                copy_tile(cb_gathered_partials, 0, 0);
                cb_pop_front(cb_gathered_partials, 1);
                for (uint32_t i = 1; i < gather_count;) {
                    const uint32_t k = gather_count - i < 3 ? gather_count - i : 3;
                    for (uint32_t j = 0; j < k; ++j) {
                        cb_wait_front(cb_gathered_partials, 1);
                        copy_tile(cb_gathered_partials, 0, 1 + j);
                        cb_pop_front(cb_gathered_partials, 1);
                    }
                    if (k == 3) {
                        sum_fold_rows<INT, 3>(groups);
                    } else if (k == 2) {
                        sum_fold_rows<INT, 2>(groups);
                    } else {
                        sum_fold_rows<INT, 1>(groups);
                    }
                    i += k;
                }
            }
#if defined(REDUCE_OP_MEAN)
            sum_scale_rows(groups, inv_n_bits);
#endif
            round_rows_to_bf16<round_bf16>(0, root_valid_rows);  // the combined OT's result rows
            cb_reserve_back(cb_output_tiles, 1);
            tile_regs_commit();
            tile_regs_wait();
            pack_reconfig_data_format(cb_unit_results, cb_output_tiles);
            pack_tile(0, cb_output_tiles);
            tile_regs_release();
            cb_push_back(cb_output_tiles, 1);
        }
    }

    // ---- release_scaler_once (the reduce helper waits on it; COLLAPSE_NONE never does) ----
    cb_wait_front(cb_reduce_scaler, 1);
    cb_pop_front(cb_reduce_scaler, 1);
}

#if defined(REDUCE_OP_SELECT) || defined(REDUCE_OP_FOLD)
// =====================================================================================================================
// INDEX-CARRYING SELECT (R4, op_design.md "index_carrying_select"): amax / amin / max / min / argmax / argmin on the
// general stream (every dim kind, keepdim either way; the reader, the units and the groups are the sum's).
//
// Per unit, ONE block operation (select_unit_block), inside one DEST acquire:
//   fold      every stream tile: copy_tile -> NEW (UnpackToDestFp32, lossless), then fold_tile on the SFPU: each lane
//             keeps the larger ORDER KEY (aten_reduce_select.hpp) and the winning tile's index base, a scalar the
//             compute cursor derives from the stream digits (host index strides, RT). A tile carrying x's padding
//             along a reduced dim (last W / H tile) gets its padded lanes' keys replaced by the identity there, by
//             selection (the reader does not mask for these ops: its NoC fill source is zeros, and 0.0 is a value).
//   finalize  IDX += each lane's own offset along the reduced dims; then the within-tile collapse:
//             ROW butterfly (subvec rotates), COL (elementwise over bands + one SFPTRANSP), SCALAR (ROW, then column
//             0's rows), NONE. Ties across lanes pick the smaller index.
//   pack      row split: keys -> float32 values (exact) -> cb_unit_results (when values are an output), indices ->
//             cb_unit_indices. Groups: the member's keys in transit form (~key, Int32) and indices to the writer;
//             the root (combine_block) merges the group's partial OTs in member order (merge_tile), converts, packs
//             cb_output_tiles / cb_output_indices.
// Refinement 8 (CT, both off = the R4 schedule above):
//   ROW_PACKED    row_packed_read: each cb_input_tiles page holds row 0 of up to 32 consecutive stream tiles of one
//                 unit (row r = stream tile r of the block; aten_reduce_reader.cpp). A unit of len stream tiles is
//                 ceil(len / 32) packed pages. Perf 2 (RAW-LLK STEP 11): each page is WALKED in row order into
//                 KEY / IDX vector 0 (aten_reduce_select.hpp walk_page: live bands only, index = the block's base +
//                 the lane's offset, a short / last block's lanes past its rows and x's W padding cut to the
//                 identity), then one in-vector collapse. Every lane is one output element's (collapse = SCALAR).
//   POINT_GATHER  a single-element OT: the root's ONE gather tile holds one 16-B (key, index) chunk per member
//                 (aten_reduce_writer.cpp); Perf 2: root_walk folds the chunk heads in member order and collapses
//                 vector 0 (replaces the R8 mask + 32-vector point collapse and the G merge_tile steps).
// RAW-LLK STEP 4 (documented helper gap): the SFPU bodies above. Helper: compute_kernel_lib::reduce<MAX>. Gap: its
// float32 MAX path reduces through SrcA (tf32: values not exact) or the SFPSWAP sign-magnitude row max, and neither
// carries an index, breaks ties by index, nor ranks NaN above +inf (torch's rule); no eltwise chain element selects
// with a second (index) tile. What would close it: an index-carrying select element (value + index DEST tiles,
// comparison policy) in the eltwise chain / reduce helper.
// =====================================================================================================================
#include "ttnn/cpp/ttnn/operations/aten_reduce/device/kernels/aten_reduce_fold.hpp"
#include "ttnn/cpp/ttnn/operations/aten_reduce/device/kernels/aten_reduce_select.hpp"
#include "ttnn/cpp/ttnn/operations/aten_reduce/device/kernels/aten_reduce_value_select.hpp"

#if defined(REDUCE_SELECT_MIN)
constexpr bool SELECT_IS_MIN = true;
#else
constexpr bool SELECT_IS_MIN = false;
#endif
constexpr uint32_t D_KEY = 0;  // aten_reduce_select.hpp KEY / IDX / NEW / NIDX
constexpr uint32_t D_IDX = 1;
constexpr uint32_t D_NEW = 2;
constexpr uint32_t D_NIDX = 3;
constexpr uint32_t SELECT_MAX_AXES = aten_reduce::MAX_STREAM_AXES;

// The reduction stream's mixed radix on the compute side (the reader walks the same digits): which tiles carry
// padding along a reduced dim, and each tile's index base sum(digit * index stride).
struct SelectCursor {
    uint32_t n;
    uint32_t ext[SELECT_MAX_AXES];
    uint32_t istride[SELECT_MAX_AXES];
    uint32_t digit[SELECT_MAX_AXES];
    uint32_t base;

    void init(uint32_t arg, uint32_t s0) {  // arg: the axis count's common arg
        n = get_common_arg_val<uint32_t>(arg++);
        base = 0;
        for (uint32_t i = 0; i < n; ++i) {
            ext[i] = get_common_arg_val<uint32_t>(arg++);
            istride[i] = get_common_arg_val<uint32_t>(arg++);
            digit[i] = s0 % ext[i];
            s0 /= ext[i];
            base += digit[i] * istride[i];
        }
    }
    void advance() {
        for (uint32_t i = 0; i < n; ++i) {
            if (++digit[i] < ext[i]) {
                base += istride[i];
                return;
            }
            digit[i] = 0;
            base -= (ext[i] - 1) * istride[i];
        }
    }
    // Whether the current stream tile carries x's padding along a reduced W / H (masked in compute).
    template <uint32_t mask_w_cols, uint32_t mask_h_rows, uint32_t h_axis>
    bool masks_w() const {
        return mask_w_cols != 0 && digit[0] == ext[0] - 1;
    }
    template <uint32_t mask_w_cols, uint32_t mask_h_rows, uint32_t h_axis>
    bool masks_h() const {
        return mask_h_rows != 0 && digit[h_axis] == ext[h_axis] - 1;
    }
};
#endif  // REDUCE_OP_SELECT || REDUCE_OP_FOLD

#if defined(REDUCE_OP_SELECT)
template <bool INT_KEYS, bool WITH_IDX, bool FIRST, bool MW, bool MH>
ALWI void select_fold_tile(uint32_t base, int col_cut, int row_cut) {
    MATH((_llk_math_eltwise_unary_sfpu_params_(
        aten_reduce_select::fold_tile<SELECT_IS_MIN, INT_KEYS, WITH_IDX, FIRST, MW, MH>,
        D_KEY,
        VectorMode::RC_custom,
        base,
        col_cut,
        row_cut)));
}

template <bool INT_KEYS, bool WITH_IDX, bool FIRST, uint32_t mask_w_cols, uint32_t mask_h_rows>
ALWI void select_fold_dispatch(bool mw, bool mh, uint32_t base) {
    constexpr int col_cut = static_cast<int>(mask_w_cols);
    constexpr int row_cut = static_cast<int>(mask_h_rows);
    if constexpr (mask_w_cols != 0 && mask_h_rows != 0) {
        if (mw && mh) {
            select_fold_tile<INT_KEYS, WITH_IDX, FIRST, true, true>(base, col_cut, row_cut);
            return;
        }
    }
    if constexpr (mask_w_cols != 0) {
        if (mw && !mh) {
            select_fold_tile<INT_KEYS, WITH_IDX, FIRST, true, false>(base, col_cut, row_cut);
            return;
        }
    }
    if constexpr (mask_h_rows != 0) {
        if (mh && !mw) {
            select_fold_tile<INT_KEYS, WITH_IDX, FIRST, false, true>(base, col_cut, row_cut);
            return;
        }
    }
    select_fold_tile<INT_KEYS, WITH_IDX, FIRST, false, false>(base, col_cut, row_cut);
}

// R8: the point (SCALAR) collapse of a whole KEY / IDX tile as a tree, one SFPU call per level (each call re-bases at
// tile 0); aten_reduce_select.hpp collapse_tree_step. (A row_packed unit and a point root walk instead: walk_page /
// root_walk.)
template <bool WITH_IDX, bool INT_KEYS>
ALWI void select_point_collapse() {
    MATH((_llk_math_eltwise_unary_sfpu_params_(
        aten_reduce_select::collapse_tree_step<WITH_IDX, INT_KEYS, 16>, D_KEY, VectorMode::RC_custom)));
    MATH((_llk_math_eltwise_unary_sfpu_params_(
        aten_reduce_select::collapse_tree_step<WITH_IDX, INT_KEYS, 8>, D_KEY, VectorMode::RC_custom)));
    MATH((_llk_math_eltwise_unary_sfpu_params_(
        aten_reduce_select::collapse_tree_step<WITH_IDX, INT_KEYS, 4>, D_KEY, VectorMode::RC_custom)));
    MATH((_llk_math_eltwise_unary_sfpu_params_(
        aten_reduce_select::collapse_tree_step<WITH_IDX, INT_KEYS, 2>, D_KEY, VectorMode::RC_custom)));
    MATH((_llk_math_eltwise_unary_sfpu_params_(
        aten_reduce_select::collapse_tree_step<WITH_IDX, INT_KEYS, 1>, D_KEY, VectorMode::RC_custom)));
    MATH((_llk_math_eltwise_unary_sfpu_params_(
        aten_reduce_select::collapse_vector0<WITH_IDX, INT_KEYS>, D_KEY, VectorMode::RC_custom)));
}

// The within-tile collapse of KEY / IDX (one SFPU call per pass; each call re-bases at tile 0). SCALAR (R8): the
// tree over the whole tile (was collapse_rows then collapse_first_col; same winner, fewer picks).
template <uint32_t collapse, bool WITH_IDX, bool INT_KEYS>
ALWI void select_collapse() {
    if constexpr (collapse == COLLAPSE_ROW) {
        MATH((_llk_math_eltwise_unary_sfpu_params_(
            aten_reduce_select::collapse_rows<WITH_IDX, INT_KEYS>, D_KEY, VectorMode::RC_custom)));
    }
    if constexpr (collapse == COLLAPSE_COL) {
        MATH((_llk_math_eltwise_unary_sfpu_params_(
            aten_reduce_select::collapse_cols<WITH_IDX, INT_KEYS>, D_KEY, VectorMode::RC_custom)));
    }
    if constexpr (collapse == COLLAPSE_SCALAR) {
        select_point_collapse<WITH_IDX, INT_KEYS>();
    }
}

template <bool INT_KEYS>
ALWI void select_keys_to_values() {
    MATH((_llk_math_eltwise_unary_sfpu_params_(
        aten_reduce_select::keys_to_values<SELECT_IS_MIN, INT_KEYS>, D_KEY, VectorMode::RC_custom)));
}

// Pack KEY (-> cb_vals, when pack_vals) and IDX (-> cb_idx, when WITH_IDX) of the acquired DEST; the caller acquired
// and filled it. pack_cb tracks the packer's current output CB (format reconfig only on a change).
template <bool pack_vals, bool WITH_IDX, uint32_t cb_vals, uint32_t cb_idx>
ALWI void select_pack(uint32_t& pack_cb) {
    if constexpr (pack_vals) {
        cb_reserve_back(cb_vals, 1);
    }
    if constexpr (WITH_IDX) {
        cb_reserve_back(cb_idx, 1);
    }
    tile_regs_commit();
    tile_regs_wait();
    if constexpr (pack_vals) {
        pack_reconfig_data_format(pack_cb, cb_vals);
        pack_cb = cb_vals;
        pack_tile(D_KEY, cb_vals);
    }
    if constexpr (WITH_IDX) {
        pack_reconfig_data_format(pack_cb, cb_idx);
        pack_cb = cb_idx;
        pack_tile(D_IDX, cb_idx);
    }
    tile_regs_release();
    if constexpr (pack_vals) {
        cb_push_back(cb_vals, 1);
    }
    if constexpr (WITH_IDX) {
        cb_push_back(cb_idx, 1);
    }
}

template <
    uint32_t cb_input_tiles,
    uint32_t cb_reduce_scaler,
    uint32_t cb_gathered_partials,
    uint32_t cb_output_tiles,
    uint32_t cb_unit_results,
    uint32_t cb_unit_indices,
    uint32_t cb_gathered_indices,
    uint32_t cb_output_indices,
    uint32_t read_batch_tiles,
    uint32_t cores_per_row,
    uint32_t collapse,
    bool WITH_IDX,
    bool emit_values,
    uint32_t mask_w_cols,
    uint32_t mask_h_rows,
    uint32_t h_axis,
    bool INT_KEYS,
    bool ROW_PACKED,
    bool POINT_GATHER,
    bool VALUE_DIRECT>
ALWI void select_dims_kernel() {
    using namespace aten_reduce;
    const uint32_t s0 = get_arg_val<uint32_t>(compute_general_rt::S0);
    const uint32_t stream_tiles = get_arg_val<uint32_t>(compute_general_rt::STREAM_TILES);
    const uint32_t unit_stream = get_common_arg_val<uint32_t>(compute_general_common::UNIT_STREAM);
    const uint32_t is_root = get_arg_val<uint32_t>(compute_general_rt::IS_ROOT);
    const uint32_t gather_count = get_arg_val<uint32_t>(compute_general_rt::GATHER_COUNT);
    const uint32_t lane_s_h = get_common_arg_val<uint32_t>(compute_select_common::LANE_S_H);
    const uint32_t lane_s_w = get_common_arg_val<uint32_t>(compute_select_common::LANE_S_W);
    SelectCursor cursor;
    cursor.init(compute_select_common::N_AXES, s0);
    constexpr bool grouped = cores_per_row > 1;
    // A member hands its keys to the root (which needs them for argmax too); a row split packs values only if output.
    constexpr bool pack_vals = grouped || emit_values;
    constexpr uint32_t first_pack_cb = pack_vals ? cb_unit_results : cb_unit_indices;
    uint32_t pack_cb = first_pack_cb;

    compute_kernel_hw_startup(cb_input_tiles, first_pack_cb);

    // ---- select_unit_block: the rest of the first unit, the whole units, the last unit's head (as the sum) ----
    const uint32_t lead_room = unit_stream - s0;
    const uint32_t lead = s0 == 0 ? 0 : (stream_tiles < lead_room ? stream_tiles : lead_room);
    const uint32_t whole = (stream_tiles - lead) / unit_stream;
    const uint32_t tail = (stream_tiles - lead) % unit_stream;
    const uint32_t n_units = (lead > 0 ? 1 : 0) + whole + (tail > 0 ? 1 : 0);
    {
        MaybeDeviceZoneScope("compute_first_wait");
        cb_wait_front(cb_input_tiles, 1);
    }
    {
        MaybeDeviceZoneScope("compute_units");
        for (uint32_t u = 0; u < n_units; ++u) {
            const uint32_t len = (u == 0 && lead > 0) ? lead : ((u + 1 == n_units && tail > 0) ? tail : unit_stream);
            copy_init(cb_input_tiles);
            fill_tile_init();  // SFPU address-mode setup for the custom bodies
            tile_regs_acquire();
            // Perf 1 (RAW-LLK STEP 9, aten_reduce_value_select.hpp): a VALUE-ONLY selection (amax / amin) with a ROW
            // collapse folds by SFPSWAP min / max tournaments (two raw-bit trackers per lane, NaN resolved once per
            // unit) instead of canonical keys + SFPGT. Carve-outs (cannot): an index (max / min / argmax / argmin: the
            // tournament carries none); COL / NONE collapses (the band pre-reduction folds a tile's columns, which
            // those keep); SCALAR, row_packed and point_gather (other lane contracts: a point collapse, packed rows
            // with a linear cut, canonical keys shipped as chunks). VALUE_DIRECT (the writer twin, COL_TO_COL): every
            // lane but column 0 is zeroed in DEST so the writer stores the CB page as it is.
            constexpr bool value_fast = !WITH_IDX && collapse == COLLAPSE_ROW && !ROW_PACKED && !POINT_GATHER;
            static_assert(!VALUE_DIRECT || value_fast, "the writer twin rides the value-only fast path");
            if constexpr (value_fast) {
                for (uint32_t t = 0; t < len; ++t) {
                    cb_wait_front(cb_input_tiles, 1);
                    copy_tile(cb_input_tiles, 0, D_NEW);
                    if constexpr (mask_w_cols != 0) {
                        if (cursor.masks_w<mask_w_cols, mask_h_rows, h_axis>()) {
                            MATH((_llk_math_eltwise_unary_sfpu_params_(
                                aten_reduce_value::mask_cols<SELECT_IS_MIN, INT_KEYS, aten_reduce_value::NW>,
                                D_KEY,
                                VectorMode::RC_custom,
                                static_cast<int>(mask_w_cols))));
                        }
                    }
                    if (t == 0) {
                        MATH((_llk_math_eltwise_unary_sfpu_params_(
                            aten_reduce_value::fold_row_tile<SELECT_IS_MIN, INT_KEYS, true>,
                            D_KEY,
                            VectorMode::RC_custom)));
                    } else {
                        MATH((_llk_math_eltwise_unary_sfpu_params_(
                            aten_reduce_value::fold_row_tile<SELECT_IS_MIN, INT_KEYS, false>,
                            D_KEY,
                            VectorMode::RC_custom)));
                    }
                    cb_pop_front(cb_input_tiles, 1);
                    cursor.advance();
                }
                MATH((_llk_math_eltwise_unary_sfpu_params_(
                    aten_reduce_value::row_finalize_lean<SELECT_IS_MIN, INT_KEYS, grouped, VALUE_DIRECT>,
                    D_KEY,
                    VectorMode::RC_custom)));
                select_pack<pack_vals, WITH_IDX, cb_unit_results, cb_unit_indices>(pack_cb);
                continue;
            }
            if constexpr (ROW_PACKED) {
                // Perf 2 (RAW-LLK STEP 11, aten_reduce_select.hpp walk_page): one packed page per 32 stream tiles
                // (row r = stream tile t + r, the reader's blocks), each walked in row order into KEY / IDX vector 0
                // (live bands only; the lane offsets and the linear cut fused), then one in-vector collapse.
                constexpr uint32_t rows_per_page = 32;
                for (uint32_t t = 0; t < len; t += rows_per_page) {
                    const uint32_t rows = len - t < rows_per_page ? len - t : rows_per_page;
                    const uint32_t base = cursor.base;  // the block's first stream tile's index base
                    bool last_w = false;
                    for (uint32_t j = 0; j < rows; ++j) {
                        last_w = cursor.masks_w<mask_w_cols, mask_h_rows, h_axis>();  // x's last W tile (W cut)
                        cursor.advance();
                    }
                    // lanes [cut, 1024) are not x's: rows past the block, and x's W padding in its last W tile's row
                    const int cut = static_cast<int>(rows_per_page * rows) -
                                    (last_w ? static_cast<int>(rows_per_page - mask_w_cols) : 0);
                    const int nb = static_cast<int>((rows + 3) / 4);
                    cb_wait_front(cb_input_tiles, 1);
                    if (t == 0) {
                        copy_tile(cb_input_tiles, 0, D_KEY);  // page 0's vector 0 seeds the accumulator
                        MATH((_llk_math_eltwise_unary_sfpu_params_(
                            aten_reduce_select::walk_page<SELECT_IS_MIN, INT_KEYS, WITH_IDX, true>,
                            D_KEY,
                            VectorMode::RC_custom,
                            base,
                            cut,
                            nb)));
                    } else {
                        copy_tile(cb_input_tiles, 0, D_NEW);
                        MATH((_llk_math_eltwise_unary_sfpu_params_(
                            aten_reduce_select::walk_page<SELECT_IS_MIN, INT_KEYS, WITH_IDX, false>,
                            D_KEY,
                            VectorMode::RC_custom,
                            base,
                            cut,
                            nb)));
                    }
                    cb_pop_front(cb_input_tiles, 1);
                }
                MATH((_llk_math_eltwise_unary_sfpu_params_(
                    aten_reduce_select::collapse_vector0<WITH_IDX, INT_KEYS>, D_KEY, VectorMode::RC_custom)));
            }
            for (uint32_t t = 0; t < (ROW_PACKED ? 0 : len); ++t) {
                cb_wait_front(cb_input_tiles, 1);
                copy_tile(cb_input_tiles, 0, D_NEW);
                const bool mw = cursor.masks_w<mask_w_cols, mask_h_rows, h_axis>();
                const bool mh = cursor.masks_h<mask_w_cols, mask_h_rows, h_axis>();
                if (t == 0) {
                    select_fold_dispatch<INT_KEYS, WITH_IDX, true, mask_w_cols, mask_h_rows>(mw, mh, cursor.base);
                } else {
                    select_fold_dispatch<INT_KEYS, WITH_IDX, false, mask_w_cols, mask_h_rows>(mw, mh, cursor.base);
                }
                cb_pop_front(cb_input_tiles, 1);
                cursor.advance();
            }
            if constexpr (!ROW_PACKED) {  // a packed unit is walked and collapsed above
                if constexpr (WITH_IDX) {
                    MATH((_llk_math_eltwise_unary_sfpu_params_(
                        aten_reduce_select::add_lane_offsets, D_KEY, VectorMode::RC_custom, lane_s_h, lane_s_w)));
                }
                select_collapse<collapse, WITH_IDX, INT_KEYS>();
            }
            if constexpr (grouped && POINT_GATHER) {
                // a point member ships lane (0, 0) as it is: the root masks every lane it does not cover itself
            } else if constexpr (grouped) {
                // a member's keys travel as ~key (the writer's zero-filled staging then reads as the identity); with
                // int keys and indices its indices as ~index too (uncovered lanes decode to the marker -1)
                MATH((_llk_math_eltwise_unary_sfpu_params_(
                    aten_reduce_select::keys_in_transit < INT_KEYS && WITH_IDX >, D_KEY, VectorMode::RC_custom)));
            } else if constexpr (emit_values) {
                select_keys_to_values<INT_KEYS>();
            }
            select_pack<pack_vals, WITH_IDX, cb_unit_results, cb_unit_indices>(pack_cb);
        }
    }

    // ---- drain_stream_pad_block ----
    const uint32_t pad = (read_batch_tiles - stream_tiles % read_batch_tiles) % read_batch_tiles;
    if (pad > 0) {
        cb_wait_front(cb_input_tiles, pad);
        cb_pop_front(cb_input_tiles, pad);
    }

    // ---- combine_block (root of a group), R8 point gather: one walk over the members' chunks ----
    // Perf 2: ONE gather tile, member m's 16-B chunk = (key, index) (the writer's point send); root_walk folds the
    // chunk heads in member order into vector 0 and collapses it, point_finish converts and zeroes the padding lanes.
    if constexpr (grouped && POINT_GATHER) {
        if (is_root) {
            {
                MaybeDeviceZoneScope("compute_combine_wait");
                cb_wait_front(cb_gathered_partials, 1);
            }
            MaybeDeviceZoneScope("compute_combine");
            reconfig_data_format_srca(cb_input_tiles, cb_gathered_partials);
            copy_init(cb_gathered_partials);
            fill_tile_init();
            tile_regs_acquire();
            copy_tile(cb_gathered_partials, 0, D_KEY);
            MATH((_llk_math_eltwise_unary_sfpu_params_(
                aten_reduce_select::root_walk<WITH_IDX, INT_KEYS>, D_KEY, VectorMode::RC_custom, gather_count)));
            MATH((_llk_math_eltwise_unary_sfpu_params_(
                aten_reduce_select::point_finish<SELECT_IS_MIN, INT_KEYS, WITH_IDX, emit_values>,
                D_KEY,
                VectorMode::RC_custom)));
            select_pack<emit_values, WITH_IDX, cb_output_tiles, cb_output_indices>(pack_cb);
            cb_pop_front(cb_gathered_partials, 1);
        }
    }
    // ---- combine_block (root of a group): merge the members' partial OTs in member order, convert, pack ----
    if constexpr (grouped && !POINT_GATHER) {
        if (is_root) {
            {
                MaybeDeviceZoneScope("compute_combine_wait");
                cb_wait_front(cb_gathered_partials, gather_count);
                if constexpr (WITH_IDX) {
                    cb_wait_front(cb_gathered_indices, gather_count);
                }
            }
            MaybeDeviceZoneScope("compute_combine");
            reconfig_data_format_srca(cb_input_tiles, cb_gathered_partials);
            copy_init(cb_gathered_partials);
            fill_tile_init();
            tile_regs_acquire();
            for (uint32_t m = 0; m < gather_count; ++m) {
                copy_tile(cb_gathered_partials, m, D_NEW);
                if constexpr (WITH_IDX) {
                    copy_tile(cb_gathered_indices, m, D_NIDX);  // same Int32 format: no reconfig
                }
                if (m == 0) {
                    MATH((_llk_math_eltwise_unary_sfpu_params_(
                        aten_reduce_select::merge_tile<WITH_IDX, INT_KEYS, true>, D_KEY, VectorMode::RC_custom)));
                } else {
                    MATH((_llk_math_eltwise_unary_sfpu_params_(
                        aten_reduce_select::merge_tile<WITH_IDX, INT_KEYS, false>, D_KEY, VectorMode::RC_custom)));
                }
            }
            if constexpr (emit_values) {
                select_keys_to_values<INT_KEYS>();
            }
            select_pack<emit_values, WITH_IDX, cb_output_tiles, cb_output_indices>(pack_cb);
            cb_pop_front(cb_gathered_partials, gather_count);
            if constexpr (WITH_IDX) {
                cb_pop_front(cb_gathered_indices, gather_count);
            }
        }
    }

    // ---- release_scaler_once (the writer always fills it) ----
    cb_wait_front(cb_reduce_scaler, 1);
    cb_pop_front(cb_reduce_scaler, 1);
}
#endif  // REDUCE_OP_SELECT

#if defined(REDUCE_OP_FOLD)
// =====================================================================================================================
// ELEMENTWISE FOLD (R7, op_design.md "int32_bool"): prod (float32 / bfloat16 / int32 / bool), all, any (every dtype)
// and the bool sum, on the general stream (every dim kind and keepdim; the reader, the units and the groups are the
// sum's). aten_reduce_fold.hpp holds the value space (transform, combine, identity, transit, post).
//
// Per unit, ONE block operation (fold_unit_block), inside one DEST acquire:
//   fold      every stream tile: copy_tile -> NEW (UnpackToDestFp32: an int32 / float32 x lands bit-exact; a bfloat16
//             x widens exactly through SrcA), then fold_tile on the SFPU: transform, padding along a reduced dim ->
//             the identity by selection (the reader does not mask for these ops: its NoC fill is zeros, and only the
//             sum / any identity is 0), combine into ACC.
//   finalize  the within-tile collapse (ROW / COL / SCALAR / NONE), then row split: the post (all / any / bool prod
//             -> one / 0) and, for a bfloat16 prod, the result lanes rounded to nearest even (RAW-LLK STEP 6);
//             groups: the partial in transit form (XOR identity) for the root's merge.
//   pack      -> cb_unit_results (the output's dtype in a row split; int32 / float32 accumulator tiles in groups).
// Groups: the root merges the members' partial OTs in member order (merge_tile), posts, packs cb_output_tiles; its
// writer zeroes the OT's padding (all's post turns uncovered lanes into one).
// RAW-LLK STEP 7 (documented helper gap): the SFPU bodies of aten_reduce_fold.hpp. Helpers considered:
// compute_kernel_lib::reduce (SUM / AVG / MAX / MIN only: no product, no or, no per-lane transform, and its SFPU
// path collapses only ROW / COL); eltwise_chain (unary Nez / Eqz chain elements exist, but no element folds a tile
// stream into an accumulator with a padding mask by selection, and no element collapses within a tile). The cross-
// tile multiplies are the LLK's own arithmetic: SFPMUL (mul_binary_tile's float32 multiply) and mul_int32's four
// SFPMUL24 partial products; the collapses are the select regime's lane walks. What would close it: a reduce helper
// option with a PROD / OR fold op and a caller-supplied per-tile transform and mask.
// =====================================================================================================================
constexpr uint32_t D_ACC = 0;  // aten_reduce_fold.hpp ACC / NEW
constexpr uint32_t D_FNEW = 1;

template <uint32_t XF, bool FLOAT_SRC, uint32_t C, bool FIRST, bool MW, bool MH>
ALWI void fold_tile_call(int col_cut, int row_cut) {
    MATH((_llk_math_eltwise_unary_sfpu_params_(
        aten_reduce_fold::fold_tile<XF, FLOAT_SRC, C, FIRST, MW, MH>, D_ACC, VectorMode::RC_custom, col_cut, row_cut)));
}

template <uint32_t XF, bool FLOAT_SRC, uint32_t C, bool FIRST, uint32_t mask_w_cols, uint32_t mask_h_rows>
ALWI void fold_dispatch(bool mw, bool mh) {
    constexpr int col_cut = static_cast<int>(mask_w_cols);
    constexpr int row_cut = static_cast<int>(mask_h_rows);
    if constexpr (mask_w_cols != 0 && mask_h_rows != 0) {
        if (mw && mh) {
            fold_tile_call<XF, FLOAT_SRC, C, FIRST, true, true>(col_cut, row_cut);
            return;
        }
    }
    if constexpr (mask_w_cols != 0) {
        if (mw && !mh) {
            fold_tile_call<XF, FLOAT_SRC, C, FIRST, true, false>(col_cut, row_cut);
            return;
        }
    }
    if constexpr (mask_h_rows != 0) {
        if (mh && !mw) {
            fold_tile_call<XF, FLOAT_SRC, C, FIRST, false, true>(col_cut, row_cut);
            return;
        }
    }
    fold_tile_call<XF, FLOAT_SRC, C, FIRST, false, false>(col_cut, row_cut);
}

// The within-tile collapse of ACC (one SFPU call per pass; each call re-bases at tile 0).
template <uint32_t collapse, uint32_t C>
ALWI void fold_collapse() {
    if constexpr (collapse == COLLAPSE_ROW || collapse == COLLAPSE_SCALAR) {
        MATH((_llk_math_eltwise_unary_sfpu_params_(aten_reduce_fold::collapse_rows<C>, D_ACC, VectorMode::RC_custom)));
    }
    if constexpr (collapse == COLLAPSE_COL) {
        MATH((_llk_math_eltwise_unary_sfpu_params_(aten_reduce_fold::collapse_cols<C>, D_ACC, VectorMode::RC_custom)));
    }
    if constexpr (collapse == COLLAPSE_SCALAR) {
        MATH((_llk_math_eltwise_unary_sfpu_params_(
            aten_reduce_fold::collapse_first_col<C>, D_ACC, VectorMode::RC_custom)));
    }
}

// Pack ACC -> cb_out (the caller acquired and filled DEST). pack_cb tracks the packer's current output CB.
template <uint32_t cb_out>
ALWI void fold_pack(uint32_t& pack_cb) {
    cb_reserve_back(cb_out, 1);
    tile_regs_commit();
    tile_regs_wait();
    pack_reconfig_data_format(pack_cb, cb_out);
    pack_cb = cb_out;
    pack_tile(D_ACC, cb_out);
    tile_regs_release();
    cb_push_back(cb_out, 1);
}

template <
    uint32_t cb_input_tiles,
    uint32_t cb_reduce_scaler,
    uint32_t cb_gathered_partials,
    uint32_t cb_output_tiles,
    uint32_t cb_unit_results,
    uint32_t read_batch_tiles,
    uint32_t cores_per_row,
    uint32_t collapse,
    uint32_t mask_w_cols,
    uint32_t mask_h_rows,
    uint32_t h_axis,
    uint32_t XF,
    bool FLOAT_SRC,
    uint32_t C,
    uint32_t P,
    uint32_t ONE,
    bool round_bf16>
ALWI void fold_dims_kernel() {
    using namespace aten_reduce;
    const uint32_t s0 = get_arg_val<uint32_t>(compute_general_rt::S0);
    const uint32_t stream_tiles = get_arg_val<uint32_t>(compute_general_rt::STREAM_TILES);
    const uint32_t unit_stream = get_common_arg_val<uint32_t>(compute_general_common::UNIT_STREAM);
    const uint32_t is_root = get_arg_val<uint32_t>(compute_general_rt::IS_ROOT);
    const uint32_t gather_count = get_arg_val<uint32_t>(compute_general_rt::GATHER_COUNT);
    SelectCursor cursor;  // the stream digits (which tiles carry padding along a reduced dim)
    cursor.init(compute_select_common::N_AXES, s0);
    constexpr bool grouped = cores_per_row > 1;
    uint32_t pack_cb = cb_unit_results;

    compute_kernel_hw_startup(cb_input_tiles, cb_unit_results);

    // ---- fold_unit_block: the rest of the first unit, the whole units, the last unit's head (as the sum) ----
    const uint32_t lead_room = unit_stream - s0;
    const uint32_t lead = s0 == 0 ? 0 : (stream_tiles < lead_room ? stream_tiles : lead_room);
    const uint32_t whole = (stream_tiles - lead) / unit_stream;
    const uint32_t tail = (stream_tiles - lead) % unit_stream;
    const uint32_t n_units = (lead > 0 ? 1 : 0) + whole + (tail > 0 ? 1 : 0);
    {
        MaybeDeviceZoneScope("compute_first_wait");
        cb_wait_front(cb_input_tiles, 1);
    }
    {
        MaybeDeviceZoneScope("compute_units");
        for (uint32_t u = 0; u < n_units; ++u) {
            const uint32_t len = (u == 0 && lead > 0) ? lead : ((u + 1 == n_units && tail > 0) ? tail : unit_stream);
            copy_init(cb_input_tiles);
            fill_tile_init();  // SFPU address-mode setup for the custom bodies
            tile_regs_acquire();
            for (uint32_t t = 0; t < len; ++t) {
                cb_wait_front(cb_input_tiles, 1);
                copy_tile(cb_input_tiles, 0, D_FNEW);
                const bool mw = cursor.masks_w<mask_w_cols, mask_h_rows, h_axis>();
                const bool mh = cursor.masks_h<mask_w_cols, mask_h_rows, h_axis>();
                if (t == 0) {
                    fold_dispatch<XF, FLOAT_SRC, C, true, mask_w_cols, mask_h_rows>(mw, mh);
                } else {
                    fold_dispatch<XF, FLOAT_SRC, C, false, mask_w_cols, mask_h_rows>(mw, mh);
                }
                cb_pop_front(cb_input_tiles, 1);
                cursor.advance();
            }
            fold_collapse<collapse, C>();
            if constexpr (grouped) {
                MATH((_llk_math_eltwise_unary_sfpu_params_(
                    aten_reduce_fold::to_transit<C>, D_ACC, VectorMode::RC_custom)));
            } else {
                MATH((_llk_math_eltwise_unary_sfpu_params_(
                    aten_reduce_fold::post<P, ONE>, D_ACC, VectorMode::RC_custom)));
                round_result_to_bf16<collapse, round_bf16>(D_ACC);
            }
            fold_pack<cb_unit_results>(pack_cb);
        }
    }

    // ---- drain_stream_pad_block ----
    const uint32_t pad = (read_batch_tiles - stream_tiles % read_batch_tiles) % read_batch_tiles;
    if (pad > 0) {
        cb_wait_front(cb_input_tiles, pad);
        cb_pop_front(cb_input_tiles, pad);
    }

    // ---- combine_block (root of a group): merge the members' partial OTs in member order, post, pack ----
    if constexpr (grouped) {
        if (is_root) {
            {
                MaybeDeviceZoneScope("compute_combine_wait");
                cb_wait_front(cb_gathered_partials, gather_count);
            }
            MaybeDeviceZoneScope("compute_combine");
            reconfig_data_format_srca(cb_input_tiles, cb_gathered_partials);
            copy_init(cb_gathered_partials);
            fill_tile_init();
            tile_regs_acquire();
            for (uint32_t m = 0; m < gather_count; ++m) {
                copy_tile(cb_gathered_partials, m, D_FNEW);
                if (m == 0) {
                    MATH((_llk_math_eltwise_unary_sfpu_params_(
                        aten_reduce_fold::merge_tile<C, true>, D_ACC, VectorMode::RC_custom)));
                } else {
                    MATH((_llk_math_eltwise_unary_sfpu_params_(
                        aten_reduce_fold::merge_tile<C, false>, D_ACC, VectorMode::RC_custom)));
                }
            }
            MATH((_llk_math_eltwise_unary_sfpu_params_(aten_reduce_fold::post<P, ONE>, D_ACC, VectorMode::RC_custom)));
            round_rows_to_bf16<round_bf16>(D_ACC, 32);  // the whole OT (its padding is zeroed by the writer)
            fold_pack<cb_output_tiles>(pack_cb);
            cb_pop_front(cb_gathered_partials, gather_count);
        }
    }

    // ---- release_scaler_once (the writer always fills it) ----
    cb_wait_front(cb_reduce_scaler, 1);
    cb_pop_front(cb_reduce_scaler, 1);
}
#endif  // REDUCE_OP_FOLD

// fold_slice_block: n tiles of cb_in, in order, packer-accumulated onto the float32 tile in cb_acc's reserved window
// (the caller owns the window's reserve / push). L1Accumulation::Enabled seeds it with the first tile;
// AddToExisting adds every tile to what the window already holds. ~190 cycles per tile on BH (unpack of tile i+1
// overlaps the pack of tile i across the DEST halves) vs ~360 for the SFPU copy_tile + add_binary_tile fold.
template <uint32_t cb_in, uint32_t cb_acc, ckl::L1Accumulation accumulation>
ALWI void fold_slice_block(uint32_t n) {
    DataflowBuffer input_tiles(cb_in);
    DataflowBuffer slice_accumulator(cb_acc);
    ckl::eltwise_chain(
        ckl::IterationShape::tiles(n),
        ckl::CopyTile<ckl::input(cb_in)>{input_tiles},
        ckl::PackTile<ckl::output(
            cb_acc,
            ckl::ReservePolicy::None,
            ckl::PushPolicy::None,
            ckl::DataFormatReconfig::Enabled,
            ckl::TileAddressing::Direct,
            ckl::DestAccumulation::Disabled,
            accumulation)>{slice_accumulator});
}

// fold_slice_block with the slice's padded tile (W tile Wt - 1, at walk position pos; pos >= n: the slice holds none,
// MW == 0: x is W-aligned) masked in DEST between its copy and its pack (Perf 1: a sum's padding is masked in compute,
// aten_reduce_sum::mask_padding_body). A slice without it runs the eltwise chain unchanged. RAW-LLK STEP 8 (cont.),
// measured helper bypass: the eltwise chain has no per-tile conditional SFPU element, so the slice WITH the padded tile
// runs the chain's own sequence by hand (its init: pack / srcA format, copy_init, the L1-acc seed toggle; per tile:
// acquire, copy, commit, wait, pack_tile<true> onto tile 0 of the window, release; L1 acc off at the end) with the
// mask added on that one tile. (3,50,200) mean 3413 -> 2874 ns, (1,2048,33) 3557 -> 3093
// (perf_experiments/sum_mask_cost).
template <uint32_t cb_in, uint32_t cb_acc, ckl::L1Accumulation accumulation, uint32_t MW>
ALWI void fold_slice_block_masked(uint32_t n, uint32_t pos) {
    if (MW == 0 || pos >= n) {
        fold_slice_block<cb_in, cb_acc, accumulation>(n);
        return;
    }
    constexpr bool seed = accumulation == ckl::L1Accumulation::Enabled;
    pack_reconfig_data_format(cb_acc);
    reconfig_data_format_srca(cb_in);
    copy_init(cb_in);
    fill_tile_init();  // SFPU address mode for the mask's custom walk
    pack_reconfig_l1_acc(seed ? 0 : 1);
    for (uint32_t i = 0; i < n; ++i) {
        tile_regs_acquire();
        cb_wait_front(cb_in, 1);
        copy_tile(cb_in, 0, 0);
        cb_pop_front(cb_in, 1);
        if (i == pos) {
            mask_padding<false, MW, 0>(0, PAD_COLS_FLAG);
        }
        tile_regs_commit();
        tile_regs_wait();
        pack_tile<true>(0, cb_acc, 0);
        if (seed && i == 0) {
            pack_reconfig_l1_acc(1);
        }
        tile_regs_release();
    }
    pack_reconfig_l1_acc(0);
}

// =====================================================================================================================
// LAST DIM (Perf 2, RAW-LLK STEP 1 at the file head; perf_experiments/last_dim_collapse): the slice's packer fold
// reloaded into DEST, ONE raw SFPU pass for the row collapse (+ post on column 0), and the W-split combine of COLLAPSED
// partials (each member's 32 row sums in one 1 KiB face, four members per gather page).
// =====================================================================================================================
#ifdef TRISC_MATH
namespace aten_reduce_last_dim {
using namespace ckernel;

// The row collapse (perform_reduce_row_sum_tile's body) of 8 rows at DEST row address A (rows A..A+3 and A+4..A+7 of
// the face pair), the two 4-row results stored at SA / SB (raw DEST row addresses; the LLK stores at A / A + 4).
template <uint32_t M, uint32_t A, uint32_t SA, uint32_t SB>
inline void row_group_to() {
    constexpr uint32_t B = A + 4;
    TTI_SFPLOAD(p_sfpu::LREG0, M, ADDR_MOD_7, A);
    TTI_SFPLOAD(p_sfpu::LREG1, M, ADDR_MOD_7, A + 2);
    TTI_SFPLOAD(p_sfpu::LREG2, M, ADDR_MOD_7, A + 16);
    TTI_SFPLOAD(p_sfpu::LREG3, M, ADDR_MOD_7, A + 18);
    TTI_SFPLOAD(p_sfpu::LREG4, M, ADDR_MOD_7, B);
    TTI_SFPLOAD(p_sfpu::LREG5, M, ADDR_MOD_7, B + 2);
    TTI_SFPLOAD(p_sfpu::LREG6, M, ADDR_MOD_7, B + 16);
    TTI_SFPLOAD(p_sfpu::LREG7, M, ADDR_MOD_7, B + 18);
    aten_reduce_finalize::tree_full<false>();
    ckernel::sfpu::horizontal_reduce<false>();
    TTI_SFPSTORE(p_sfpu::LREG0, M, ADDR_MOD_7, SA);
    TTI_SFPSTORE(p_sfpu::LREG4, M, ADDR_MOD_7, SB);
}

// COMPACT = false: the LLK's layout (row r's sum in the even vector of its own row group: faces 0 / 2, replicated over
// the even columns). COMPACT = true: rows 16..31's sums go to the ODD vectors of face 0 (raw 2, 6, 10, 14), so face 0
// alone (1 KiB) holds all 32 row sums: face 0 row r, even columns = row r's sum, odd columns = row 16 + r's sum.
// Safe order: row groups 0 / 8 read face 0's odd vectors before row groups 32 / 40 overwrite them.
template <uint32_t M, bool COMPACT>
inline void collapse_rows() {
    row_group_to<M, 0, 0, 4>();
    row_group_to<M, 8, 8, 12>();
    if constexpr (COMPACT) {
        row_group_to<M, 32, 2, 6>();
        row_group_to<M, 40, 10, 14>();
    } else {
        row_group_to<M, 32, 32, 36>();
        row_group_to<M, 40, 40, 44>();
    }
}

// The output tile's post on column 0 (vectors 0, 2, 4, 6 / 16, 18, 20, 22: x float32(1/n), bf16 RNE) and the zeroing
// of faces 1 / 3's column 0 (even vectors 8.. / 24..: the pack's REDUCE_ROW mask keeps datum 0 of every 16-wide face
// row, so tile column 16 is packed; a select store, so NaN in the dropped lanes cannot leak). noinline: no sfpi value
// lives across the raw TTI_ collapse before it.
template <bool SCALE, bool ROUND>
__attribute__((noinline)) void post_and_clean(const uint32_t inv_n_bits) {
    if constexpr (SCALE || ROUND) {
        aten_reduce_finalize::post_lanes<COLLAPSE_ROW, SCALE, ROUND>(inv_n_bits);
    } else {
        (void)inv_n_bits;
    }
#pragma GCC unroll 4
    for (uint32_t rg = 0; rg < 4; ++rg) {
        sfpi::dst_reg[8 + 2 * rg] = 0.0f;
        sfpi::dst_reg[24 + 2 * rg] = 0.0f;
    }
}

// One pass: [the ROW collapse of DEST tile 0] [post + clean]. POST = false: the collapse only (a W-split member's
// compact partial, or the root's own collapse before its combine).
template <bool COMPACT, bool POST, bool SCALE, bool ROUND>
inline void finalize_body(const uint32_t inv_n_bits) {
    constexpr uint32_t M = static_cast<uint32_t>(GetSfpLoadStoreInstrMod<DataFormat::Float32, DST_ACCUM_MODE>());
    collapse_rows<M, COMPACT>();
    if constexpr (POST) {
        post_and_clean<SCALE, ROUND>(inv_n_bits);
    }
}

template <bool SCALE, bool ROUND>
inline void post_body(const uint32_t inv_n_bits) {
    post_and_clean<SCALE, ROUND>(inv_n_bits);
}

// The root's combine: tile 0's row sums (LLK layout) += one member's row sums at sfpi vector offsets LO (rows 0..15:
// +2 rg) and HI (rows 16..31: +2 rg), rows in order.
template <int LO, int HI>
sfpi_inline void fold_member() {
#pragma GCC unroll 4
    for (int rg = 0; rg < 4; ++rg) {
        sfpi::vFloat a = sfpi::dst_reg[2 * rg];
        sfpi::vFloat b = sfpi::dst_reg[LO + 2 * rg];
        sfpi::dst_reg[2 * rg] = a + b;
        sfpi::vFloat c = sfpi::dst_reg[16 + 2 * rg];
        sfpi::vFloat d = sfpi::dst_reg[HI + 2 * rg];
        sfpi::dst_reg[16 + 2 * rg] = c + d;
    }
}

// A gather page in DEST tile 1: up to 4 members in member order (member j's compact face in face j: rows 0..15 at the
// face's even vectors, rows 16..31 at its odd ones).
inline void fold_page_body(const uint32_t n) {
    fold_member<32, 33>();
    if (n > 1) {
        fold_member<40, 41>();
    }
    if (n > 2) {
        fold_member<48, 49>();
    }
    if (n > 3) {
        fold_member<56, 57>();
    }
}
}  // namespace aten_reduce_last_dim
#endif

constexpr uint32_t LAST_DIM_MEMBERS_PER_PAGE = aten_reduce::LAST_DIM_PARTIALS_PER_PAGE;

template <bool COMPACT, bool POST, bool SCALE, bool ROUND>
ALWI void last_dim_finalize(uint32_t inv_n_bits) {
    MATH((_llk_math_eltwise_unary_sfpu_params_(
        aten_reduce_last_dim::finalize_body<COMPACT, POST, SCALE, ROUND>, 0, VectorMode::RC_custom, inv_n_bits)));
}
template <bool SCALE, bool ROUND>
ALWI void last_dim_post(uint32_t inv_n_bits) {
    MATH((_llk_math_eltwise_unary_sfpu_params_(
        aten_reduce_last_dim::post_body<SCALE, ROUND>, 0, VectorMode::RC_custom, inv_n_bits)));
}
ALWI void last_dim_fold_page(uint32_t n) {
    MATH((_llk_math_eltwise_unary_sfpu_params_(aten_reduce_last_dim::fold_page_body, 0, VectorMode::RC_custom, n)));
}

// DEST tile 0 <- the float32 sum of a slice of n tiles of cb_in: packer-folded onto cb_acc (fold_slice_block_masked,
// the padded W tile masked in DEST), then the accumulator reloaded. Leaves DEST acquired, the SFPU initialised.
template <uint32_t cb_in, uint32_t cb_acc, uint32_t MW>
ALWI void slice_to_dst0(uint32_t n, uint32_t pad_pos) {
    cb_reserve_back(cb_acc, 1);
    fold_slice_block_masked<cb_in, cb_acc, ckl::L1Accumulation::Enabled, MW>(n, pad_pos);
    cb_push_back(cb_acc, 1);
    reconfig_data_format_srca(cb_acc);
    copy_init(cb_acc);
    fill_tile_init();
    tile_regs_acquire();
    cb_wait_front(cb_acc, 1);
    copy_tile(cb_acc, 0, 0);
    cb_pop_front(cb_acc, 1);
}

// DEST 0 (a collapsed, post-processed row-sum tile) -> cb_out through the REDUCE_ROW pack mask (column 0 of every
// face row kept, the rest packed as 0), then the mask cleared. Releases DEST.
template <uint32_t cb_out>
ALWI void pack_row_sums() {
    cb_reserve_back(cb_out, 1);
    pack_reconfig_data_format(cb_out);
    PACK((llk_pack_reduce_mask_config<ReduceDim::REDUCE_ROW, PackMode::Default>(cb_out)));
    tile_regs_commit();
    tile_regs_wait();
    pack_tile(0, cb_out);
    tile_regs_release();
    cb_push_back(cb_out, 1);
    PACK((llk_pack_reduce_mask_clear()));
}

// DEST 0 -> cb (whole tile, no mask). Releases DEST.
template <uint32_t cb>
ALWI void pack_partial() {
    cb_reserve_back(cb, 1);
    pack_reconfig_data_format(cb);
    tile_regs_commit();
    tile_regs_wait();
    pack_tile(0, cb);
    tile_regs_release();
    cb_push_back(cb, 1);
}

void kernel_main() {
    using namespace aten_reduce;
    constexpr uint32_t cb_input_tiles = get_compile_time_arg_val(compute_ct::CB_INPUT_TILES);
    constexpr uint32_t cb_reduce_scaler = get_compile_time_arg_val(compute_ct::CB_REDUCE_SCALER);
    constexpr uint32_t cb_gathered_partials = get_compile_time_arg_val(compute_ct::CB_GATHERED_PARTIALS);
    constexpr uint32_t cb_output_tiles = get_compile_time_arg_val(compute_ct::CB_OUTPUT_TILES);
    constexpr uint32_t read_batch_tiles = get_compile_time_arg_val(compute_ct::READ_BATCH_TILES);
    constexpr uint32_t cores_per_row = get_compile_time_arg_val(compute_ct::CORES_PER_ROW);
    constexpr uint32_t general_dims = get_compile_time_arg_val(compute_ct::GENERAL_DIMS);  // 1: GENERAL DIMS
    constexpr uint32_t collapse_kind = get_compile_time_arg_val(compute_ct::COLLAPSE);     // COLLAPSE_*
    constexpr uint32_t cb_unit_results = get_compile_time_arg_val(compute_ct::CB_UNIT_RESULTS);
    constexpr uint32_t cb_slice_accumulator = get_compile_time_arg_val(compute_ct::CB_SLICE_ACCUMULATOR);
    constexpr uint32_t cb_collapsed_partial = get_compile_time_arg_val(compute_ct::CB_COLLAPSED_PARTIAL);
#if defined(REDUCE_OP_SELECT)
    // Index-carrying select (R4): always the general stream.
    select_dims_kernel<
        cb_input_tiles,
        cb_reduce_scaler,
        cb_gathered_partials,
        cb_output_tiles,
        cb_unit_results,
        get_compile_time_arg_val(compute_ct::CB_UNIT_INDICES),
        get_compile_time_arg_val(compute_ct::CB_GATHERED_INDICES),
        get_compile_time_arg_val(compute_ct::CB_OUTPUT_INDICES),
        read_batch_tiles,
        cores_per_row,
        collapse_kind,
        get_compile_time_arg_val(compute_ct::WITH_INDICES) != 0,     // max / min / argmax / argmin
        get_compile_time_arg_val(compute_ct::EMIT_VALUES) != 0,      // amax / amin / max / min
        get_compile_time_arg_val(compute_ct::MASK_W_COLS),           // W mod 32 when W is reduced, else 0
        get_compile_time_arg_val(compute_ct::MASK_H_ROWS),           // H mod 32 when H is reduced, else 0
        get_compile_time_arg_val(compute_ct::H_AXIS),                // reduction-axis index of H
        get_compile_time_arg_val(compute_ct::INT_X) != 0,            // R7: int keys
        get_compile_time_arg_val(compute_ct::ROW_PACKED) != 0,       // R8: row_packed_read
        get_compile_time_arg_val(compute_ct::POINT_GATHER) != 0,     // R8: point_gather
        get_compile_time_arg_val(compute_ct::VALUE_DIRECT) != 0>();  // Perf 1: writer twin
#elif defined(REDUCE_OP_FOLD)
    // Elementwise fold (R7: prod, all, any, the bool sum): always the general stream.
    fold_dims_kernel<
        cb_input_tiles,
        cb_reduce_scaler,
        cb_gathered_partials,
        cb_output_tiles,
        cb_unit_results,
        read_batch_tiles,
        cores_per_row,
        collapse_kind,
        get_compile_time_arg_val(compute_ct::MASK_W_COLS),         // W mod 32 when W is reduced, else 0
        get_compile_time_arg_val(compute_ct::MASK_H_ROWS),         // H mod 32 when H is reduced, else 0
        get_compile_time_arg_val(compute_ct::H_AXIS),              // reduction-axis index of H
        get_compile_time_arg_val(compute_ct::FOLD_TRANSFORM),      // transform (fold::XF_*)
        get_compile_time_arg_val(compute_ct::INT_X) == 0,          // a float (or bool) x: nonzero ignores the sign bit
        get_compile_time_arg_val(compute_ct::FOLD_COMBINE),        // combine (fold::C_*)
        get_compile_time_arg_val(compute_ct::FOLD_POST),           // post (fold::P_*)
        get_compile_time_arg_val(compute_ct::FOLD_ONE),            // the post's `one` (1.0f's bits, or 1)
        get_compile_time_arg_val(compute_ct::ROUND_BF16) != 0>();  // a bfloat16 prod: round to nearest even
#else
    if constexpr (general_dims) {
        general_dims_kernel<
            cb_input_tiles,
            cb_reduce_scaler,
            cb_gathered_partials,
            cb_output_tiles,
            cb_unit_results,
            read_batch_tiles,
            cores_per_row,
            collapse_kind,
            get_compile_time_arg_val(compute_ct::ROUND_BF16) != 0,  // bf16 sum / mean output: RNE
            get_compile_time_arg_val(compute_ct::INT_X) != 0 ? DataFormat::Int32 : DataFormat::Float32,
            get_compile_time_arg_val(compute_ct::SUM_ROWS),        // rows [0, R) a member ships (group combine)
            get_compile_time_arg_val(compute_ct::SUM_PER_PAGE),    // members per gather page (compacted when > 1)
            get_compile_time_arg_val(compute_ct::MASK_W_COLS),     // W mod 32 when W is reduced
            get_compile_time_arg_val(compute_ct::MASK_H_ROWS)>();  // H mod 32 when H is reduced
        return;
    }

    const uint32_t core_rows = get_arg_val<uint32_t>(compute_last_dim_rt::N_UNITS);
    const uint32_t core_w_tiles = get_arg_val<uint32_t>(compute_last_dim_rt::CORE_W_TILES);
    const uint32_t is_root = get_arg_val<uint32_t>(compute_last_dim_rt::IS_ROOT);
    const uint32_t inv_n_bits = get_common_arg_val<uint32_t>(compute_last_dim_common::INV_N_BITS);
    // Perf 1: walk position of the slice's padded W tile (none: >= cols)
    const uint32_t pad_pos = get_arg_val<uint32_t>(compute_last_dim_rt::PAD_POS);

    constexpr bool w_split = cores_per_row > 1;
    compute_kernel_hw_startup(cb_input_tiles, cb_reduce_scaler, cb_slice_accumulator);

    // Every output tile is column-0-valid with exact zeros in columns 1..31 (pack mask + last_dim_finalize's clean),
    // its row sums x float32(1/W) for mean, rounded once to nearest even for a bf16 output.
#if defined(REDUCE_OP_MEAN)
    constexpr bool scale_by_inv_n = true;
#else
    constexpr bool scale_by_inv_n = false;
#endif
    constexpr bool round_bf16 = get_compile_time_arg_val(compute_ct::ROUND_BF16) != 0;  // bf16 output: RNE
    constexpr uint32_t MW = get_compile_time_arg_val(compute_ct::MASK_W_COLS);          // W mod 32 (masked in DEST)

    {
        MaybeDeviceZoneScope("compute_first_wait");
        cb_wait_front(cb_input_tiles, 1);
    }
    if constexpr (!w_split) {
        // ---- row split: per row, the slice's packer fold, ONE raw collapse + post, the output tile ----
        MaybeDeviceZoneScope("compute_slice");
        for (uint32_t r = 0; r < core_rows; ++r) {
            slice_to_dst0<cb_input_tiles, cb_slice_accumulator, MW>(core_w_tiles, pad_pos);
            last_dim_finalize<false, true, scale_by_inv_n, round_bf16>(inv_n_bits);
            pack_row_sums<cb_output_tiles>();
        }
    } else if (!is_root) {
        // ---- W-split member (core_rows == 1): its slice collapsed in the COMPACT layout; the writer ships face 0 ----
        MaybeDeviceZoneScope("compute_slice");
        slice_to_dst0<cb_input_tiles, cb_slice_accumulator, MW>(core_w_tiles, pad_pos);
        last_dim_finalize<true, false, false, false>(inv_n_bits);
        pack_partial<cb_collapsed_partial>();
    } else {
        // ---- W-split root: its own slice collapsed, then each gathered page's members' row sums added in member order
        // (lane-scoped, as the reader publishes the page), then the post ----
        {
            MaybeDeviceZoneScope("compute_slice");
            slice_to_dst0<cb_input_tiles, cb_slice_accumulator, MW>(core_w_tiles, pad_pos);
        }
        MaybeDeviceZoneScope("compute_combine");
        constexpr uint32_t members = cores_per_row - 1;
        last_dim_finalize<false, false, false, false>(inv_n_bits);
        reconfig_data_format_srca(cb_gathered_partials);
        copy_init(cb_gathered_partials);
        fill_tile_init();
        constexpr uint32_t pages = (members + LAST_DIM_MEMBERS_PER_PAGE - 1) / LAST_DIM_MEMBERS_PER_PAGE;
        for (uint32_t t = 0; t < pages; ++t) {
            cb_wait_front(cb_gathered_partials, 1);
            copy_tile(cb_gathered_partials, 0, 1);
            cb_pop_front(cb_gathered_partials, 1);
            const uint32_t left = members - t * LAST_DIM_MEMBERS_PER_PAGE;
            last_dim_fold_page(left < LAST_DIM_MEMBERS_PER_PAGE ? left : LAST_DIM_MEMBERS_PER_PAGE);
        }
        last_dim_post<scale_by_inv_n, round_bf16>(inv_n_bits);
        pack_row_sums<cb_output_tiles>();
    }

    // ---- drain_stream_pad_block: the reader pushed ceil(L / q) nominal quanta of q = read_batch_tiles ----
    const uint32_t stream_tiles = core_rows * core_w_tiles;
    const uint32_t pad = (read_batch_tiles - stream_tiles % read_batch_tiles) % read_batch_tiles;
    if (pad > 0) {
        cb_wait_front(cb_input_tiles, pad);
        cb_pop_front(cb_input_tiles, pad);
    }

    // ---- release_scaler_once ----
    cb_wait_front(cb_reduce_scaler, 1);  // the writer always fills it (no reduce helper reads it here)
    cb_pop_front(cb_reduce_scaler, 1);
#endif  // REDUCE_OP_SELECT / REDUCE_OP_FOLD
}
