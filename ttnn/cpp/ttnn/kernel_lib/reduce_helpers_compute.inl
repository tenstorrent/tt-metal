// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

// Implementation file for reduce_helpers_compute.hpp
// Do not include directly - include reduce_helpers_compute.hpp instead

#include "api/compute/add_int_sfpu.h"
#include "api/compute/eltwise_binary_sfpu.h"
#include "api/compute/binary_max_min.h"
#include "api/compute/compute_kernel_api.h"
#include "api/compute/eltwise_binary.h"
#include "api/compute/eltwise_binary_sfpu.h"
#include "api/compute/bcast.h"
#include "api/compute/eltwise_unary/binop_with_scalar.h"
#include "api/compute/eltwise_unary/eltwise_unary.h"
#include "api/compute/eltwise_unary/typecast.h"
#include "api/compute/tile_move_copy.h"
#include "api/compute/pack.h"
#include "api/debug/assert.h"
#include "api/dataflow/dataflow_buffer.h"
#include "ttnn/cpp/ttnn/kernel_lib/dfb_helpers_compute.hpp"
#include "ttnn/cpp/ttnn/kernel_lib/dest_helpers.hpp"
#include "ttnn/cpp/ttnn/kernel_lib/reduce_helpers_common.hpp"

namespace compute_kernel_lib {

namespace detail {

// SFPU MAX fold
// UInt32 folds do not exist on Quasar but ARCH_QUASAR guards are needed since the compiler
// checks for them even in a branch that is not taken.
template <DataFormat format>
ALWI void sfpu_reduce_max_fold_init() {
    if constexpr (format == DataFormat::Int32) {
        binary_max_int32_tile_init();
    } else if constexpr (is_uint32_format(format)) {
#ifndef ARCH_QUASAR
        binary_max_uint32_tile_init();
#else
        static_assert(!is_uint32_format(format), "UInt32 SFPU reduce is not supported on Quasar");
#endif
    } else {
        binary_max_tile_init();
    }
}

template <DataFormat format>
ALWI void sfpu_reduce_max_fold_tile(uint32_t a, uint32_t b, uint32_t out) {
    if constexpr (format == DataFormat::Int32) {
        binary_max_int32_tile(a, b, out);
    } else if constexpr (is_uint32_format(format)) {
#ifndef ARCH_QUASAR
        binary_max_uint32_tile(a, b, out);
#else
        static_assert(!is_uint32_format(format), "UInt32 SFPU reduce is not supported on Quasar");
#endif
    } else {
        binary_max_tile(a, b, out);
    }
}

// SFPU MIN fold
template <DataFormat format>
ALWI void sfpu_reduce_min_fold_init() {
    if constexpr (format == DataFormat::Int32) {
        binary_min_int32_tile_init();
    } else if constexpr (is_uint32_format(format)) {
#ifndef ARCH_QUASAR
        binary_min_uint32_tile_init();
#else
        static_assert(!is_uint32_format(format), "UInt32 SFPU reduce is not supported on Quasar");
#endif
    } else {
        binary_min_tile_init();
    }
}

template <DataFormat format>
ALWI void sfpu_reduce_min_fold_tile(uint32_t a, uint32_t b, uint32_t out) {
    if constexpr (format == DataFormat::Int32) {
        binary_min_int32_tile(a, b, out);
    } else if constexpr (is_uint32_format(format)) {
#ifndef ARCH_QUASAR
        binary_min_uint32_tile(a, b, out);
#else
        static_assert(!is_uint32_format(format), "UInt32 SFPU reduce is not supported on Quasar");
#endif
    } else {
        binary_min_tile(a, b, out);
    }
}

// SFPU cross-tile add. Int32 and UInt32 use add_int_tile; Float32 uses add_binary_tile for
// accurate fp32 accumulation. add_binary_tile is unavailable on Quasar, so guard
// it with ARCH_QUASAR to avoid template lookup failures.
template <DataFormat format>
ALWI void sfpu_reduce_sum_fold_init() {
    if constexpr (is_int_reduce_format(format)) {
        add_int_tile_init();
    } else {
#ifndef ARCH_QUASAR
        add_binary_tile_init();
#else
        static_assert(is_int_reduce_format(format), "Accurate fp32 SFPU reduce is not supported on Quasar");
#endif
    }
}

template <DataFormat format>
ALWI void sfpu_reduce_sum_fold_tile(uint32_t a, uint32_t b, uint32_t out) {
    if constexpr (is_int_reduce_format(format)) {
        add_int_tile<format>(a, b, out);
    } else {
#ifndef ARCH_QUASAR
        add_binary_tile(a, b, out);
#else
        static_assert(is_int_reduce_format(format), "Accurate fp32 SFPU reduce is not supported on Quasar");
#endif
    }
}

// Pool-type dispatched cross-tile fold init (MAX -> binary_max, MIN -> binary_min, SUM -> add).
// Used by compute_kernel_lib::reduce() for the integer SFPU path and for accurate fp32 reduces.
template <PoolType pool_type, DataFormat format>
ALWI void sfpu_reduce_fold_init() {
    if constexpr (pool_type == PoolType::SUM) {
        sfpu_reduce_sum_fold_init<format>();
    } else if constexpr (pool_type == PoolType::MIN) {
        sfpu_reduce_min_fold_init<format>();
    } else {
        sfpu_reduce_max_fold_init<format>();
    }
}

// Copy one input tile into DST and fold into the running accumulator (first tile seeds dst_idx
// directly). Fold op is selected by pool_type: MAX -> running max, MIN -> running min, SUM -> running sum.
template <PoolType pool_type, DataFormat format>
ALWI void sfpu_copy_and_fold(
    uint32_t input_cb_id, uint32_t tile_idx, uint32_t dst_idx, uint32_t work_dst, bool is_first_tile) {
    if (is_first_tile) {
        copy_tile(input_cb_id, tile_idx, dst_idx);
    } else {
        copy_tile(input_cb_id, tile_idx, work_dst);
        if constexpr (pool_type == PoolType::SUM) {
            sfpu_reduce_sum_fold_tile<format>(dst_idx, work_dst, dst_idx);
        } else if constexpr (pool_type == PoolType::MIN) {
            sfpu_reduce_min_fold_tile<format>(dst_idx, work_dst, dst_idx);
        } else {
            sfpu_reduce_max_fold_tile<format>(dst_idx, work_dst, dst_idx);
        }
    }
}

// Matches sfpu_copy_and_fold_max is_first_tile: copy on axis 0 unless Accumulate already reloaded DST.
template <typename AccumulateT>
ALWI bool sfpu_is_first_tile(uint32_t axis_index, const AccumulateT& accumulate) {
    if constexpr (is_accumulate_v<AccumulateT>) {
        return axis_index == 0 && accumulate.is_first();
    }
    return axis_index == 0;
}

// Post-reduce scalar multiply. mul_unary_tile is fp32-only, so Int32/UInt32 are bracketed with typecasts
// (truncates toward zero on the way back). For UInt32 a negative product becomes 0. All other formats use
// plain mul_unary_tile.
template <DataFormat reduce_format>
ALWI void reduce_post_mul_tile(uint32_t dst, uint32_t scaler_bits) {
    if constexpr (is_int_reduce_format(reduce_format)) {
        typecast_tile_init<(uint32_t)reduce_format, (uint32_t)DataFormat::Float32>();
        typecast_tile<(uint32_t)reduce_format, (uint32_t)DataFormat::Float32>(dst);
        binop_with_scalar_tile_init();
        mul_unary_tile(dst, scaler_bits);
        typecast_tile_init<(uint32_t)DataFormat::Float32, (uint32_t)reduce_format>();
        typecast_tile<(uint32_t)DataFormat::Float32, (uint32_t)reduce_format>(dst);
    } else {
        binop_with_scalar_tile_init();
        mul_unary_tile(dst, scaler_bits);
    }
}

// Does `dfb_id` unpack straight into DEST (bypassing SrcA/SrcB)? True only for a 32-bit CB tagged
// UnpackToDestFp32, where the JIT keeps unpack_dst_format == unpack_src_format (Default downgrades to Tf32, bf16
// is never 32-bit). FoldViaAdd reads the accumulator via SrcA/SrcB, so it is invalid for such a CB. UNPACK/MATH
// only (PACK cannot see unpack_dst_format); mirrors tilize_helpers' has_unpack_to_dest_fp32.
ALWI bool dfb_unpacks_to_dest(uint32_t dfb_id) {
#if defined(UCK_CHLKC_PACK)
    (void)dfb_id;
    return false;
#else
    const uint32_t src = unpack_src_format[dfb_id];
    const bool src_is_32bit = (src == (uint32_t)DataFormat::Float32) || (src == (uint32_t)DataFormat::Int32);
    return src_is_32bit && (src == unpack_dst_format[dfb_id]);
#endif
}

// -----------------------------------------------------------------------------
// AccumulateViaAdd datapath (ReduceAlgorithm::AccumulateViaAdd).
//
// Each output tile is produced independently: sum its reduce-dim tiles into DST[0] with pairwise
// add_tiles(acc_to_dest) (parity resolved at the seed — copy_tile one tile when the count is odd, add
// the first pair when even, no phantom zero tile), finalize within the tile on the SFPU (sfpu_reduce
// SUM, which reads DST in place), and for AVG multiply by 1/N once. One DST register per output tile, so
// an arbitrary (Ht, Wt, NC) block is handled without the REDUCE_COL DST/chunk limit.
//
// Restrictions (enforced by reduce()): float SUM, or standalone AVG for tile-aligned input (1/N derived from
// tile geometry). Partial, cross-chunk, sharded, or uneven means use reduce_mean() with caller-supplied 1/N.
// ALL FOUR ReduceInputPolicy values are supported — BulkWaitBulkPop / WaitUpfrontNoPop / NoWaitNoPop index a
// resident block; WaitAndPopPerTile streams the reduce dim through DST. should_pop policies (Bulk / WaitAndPop)
// pop the input and pack per output; no-pop policies (WaitUpfront / NoWait) leave the input resident and
// bulk-reserve the outputs upfront, packing output o -> its OWN page o. The one-time SFPU-macro load
// (sfpu_reduce_init) is hoisted OUT of the per-output loop; only the light MOP inits (add_tiles/copy) run per
// output.
//
// PARTIAL (non-tile-aligned) reduce dims — ROW/COL only, signalled by partial_scaler.use_partial: the last tile
// is folded in with a DEST-ACCUMULATING masked broadcast-mul (0/1 mask at
// scaler_dfb_id[partial_tile_idx]; row-0 mask for ROW, col-0 for COL) via fold_partial_last(), so the padding
// contributes 0. The bulk stays pure add_tiles (fidelity-flat, 2 tiles/op); only the one partial tile is a
// (fidelity-affected) mul. The bcast shorthands overwrite DEST (clear_fp32_dst_acc=true), so the accumulating
// variant is the LLK directly with acc_to_dest=1 at init and clear_fp32_dst_acc=false at the op.
// Partial is supported for SUM/reduce_mean standalone (any should_pop / no-pop policy), under ROW streaming,
// and folded into cross-call Accumulate (ROW/COL). Direct AVG rejects partial input. SCALAR partial is rejected
// (a 2-D corner mask a single row/col tile can't encode).
//
// CROSS-CALL ACCUMULATE (AccumulateT == Accumulate, BulkWaitBulkPop) — the accumulator CB holds the RAW
// partial-sum tile per output (NOT a reduced tile). On the first chunk (is_first) we sum this chunk's tiles
// (+ the masked partial last, if any). On every later chunk we fold the accumulator into the SAME pairwise add
// NATIVELY — no binary_dest_reuse — with the parity of full_cnt deciding how:
//   even -> ONE dest reload: copy the accumulator into DST as the seed, then add the new tiles in pairs.
//   odd  -> no reload: seed with the first pair of new tiles and make the LAST add's second operand the
//           accumulator (the large running sum lands once, at the end — better numerics than seeding with it).
// The within-tile finalize (sfpu_reduce [+ 1/N for AVG] + post_reduce_op) runs only when accumulate.is_last();
// non-last chunks pack the raw partial sum back to the output CB (which the caller points at the accumulator).
template <
    PoolType reduce_type,
    ReduceDim reduce_dim,
    uint32_t input_dfb_id,
    uint32_t scaler_dfb_id,
    uint32_t output_dfb_id,
    ReduceInputPolicy input_policy,
    ReduceDataFormatReconfigMode reconfig_mode,
    typename AccumulateT,
    typename PostReduceOp,
    ReduceWithinTile within_tile = ReduceWithinTile::Collapse>
ALWI void reduce_accumulate_via_add(
    ReduceInputBlockShape shape,
    ReduceInputMemoryLayout input_memory_layout,
    ReducePartialScaler partial_scaler,
    AccumulateT accumulate,
    PostReduceOp post_reduce_op) {
    const uint32_t Ht = shape.rows, Wt = shape.cols, NC = shape.batches;
    // row_pitch = tile distance between consecutive rows of the resident block (>= Wt). row_stride > Wt lets
    // the reduce run over the first Wt columns of a WIDER resident tensor — the padding tiles [Wt, row_pitch)
    // are simply never indexed. 0 => contiguous (row_pitch = Wt). Honored for ROW/COL under BulkWaitBulkPop;
    // SCALAR / streaming / cross-call accumulate require contiguous (asserted in reduce()).
    const uint32_t row_pitch = (input_memory_layout.row_stride > 0u) ? input_memory_layout.row_stride : Wt;
    const uint32_t in_tiles = Ht * row_pitch * NC;

    // DST accumulation format drives the SFPU finalize (fp32 DST when fp32_dest_acc_en is on).
    constexpr DataFormat dst_fmt = DST_ACCUM_MODE ? DataFormat::Float32 : DataFormat::Float16_b;

    constexpr bool is_row = (reduce_dim == ReduceDim::REDUCE_ROW);
    constexpr bool is_col = (reduce_dim == ReduceDim::REDUCE_COL);
    constexpr auto MASK_BCAST = is_col ? ckernel::BroadcastType::COL : ckernel::BroadcastType::ROW;
    // WaitAndPopPerTile STREAMS the reduce-dim tiles through DST — DST *is* the accumulator (add_tiles
    // acc_to_dest), so an arbitrarily large reduce needs only two input tiles resident at a time; there is
    // no CB accumulator and no reload. Streaming is contiguous per output (row/scalar); col is strided, and
    // the partial masked last tile needs indexed access — both use BulkWaitBulkPop over a resident block.
    constexpr bool streaming = (input_policy == ReduceInputPolicy::WaitAndPopPerTile);
    constexpr bool has_accum = is_accumulate_v<AccumulateT>;  // cross-call CB accumulator (raw partial sum)

    // CB-policy predicates (match the standard path). should_pop_p: the output is popped per output tile
    // (Bulk / WaitAndPop) vs bulk-reserved upfront + bulk-pushed at the end (WaitUpfrontNoPop / NoWaitNoPop).
    // helper_waits_block: the whole resident block is waited once (Bulk / WaitUpfront) — NoWaitNoPop trusts the
    // caller to have it resident, WaitAndPop streams per pair. helper_pops_block: only BulkWaitBulkPop pops it.
    constexpr bool should_pop_p =
        (input_policy == ReduceInputPolicy::WaitAndPopPerTile || input_policy == ReduceInputPolicy::BulkWaitBulkPop);
    constexpr bool no_wait_p = (input_policy == ReduceInputPolicy::NoWaitNoPop);
    constexpr bool helper_waits_block = (!streaming && !no_wait_p);
    constexpr bool helper_pops_block = (!streaming && should_pop_p);

    // tiles that collapse into one output, and their stride in the row-major (batch-major) input block.
    const uint32_t cnt = is_row ? Wt : (is_col ? Ht : (Ht * Wt));
    const uint32_t stride = is_col ? row_pitch : 1u;  // COL steps down a column by the row pitch
    const uint32_t n_out = is_row ? (Ht * NC) : (is_col ? (Wt * NC) : NC);

    // The pairwise accumulation and within-tile finalize produce a SUM. Standalone direct AVG applies a
    // geometry-derived 1/N below; partial/cross-chunk/sharded/uneven means use reduce_mean with caller-owned N.
    const bool has_partial = partial_scaler.use_partial;
    const uint32_t mask_idx = partial_scaler.partial_tile_idx;
    const uint32_t full_cnt = has_partial ? (cnt - 1u) : cnt;  // tiles summed via pure add_tiles

    DataflowBuffer input_dfb(input_dfb_id), scaler_dfb(scaler_dfb_id), output_dfb(output_dfb_id);
    DataflowBuffer accum_dfb([&]() -> uint32_t {
        if constexpr (has_accum) {
            return accumulate.config.cb_accumulator;
        } else {
            return 0;
        }
    }());

    // Accumulate: reload the running accumulator on every chunk except the first; finalize only on the last.
    // (do_finalize is always true when there is no cross-call accumulation.)
    bool do_finalize = true;
    if constexpr (has_accum) {
        do_finalize = accumulate.is_last();
    }

    // Per-reduce()-call setup — LIGHT only. The heavy hw_configure (unpack/math/pack HW setup + pack_dest_init)
    // is the once-per-kernel boot (compute_kernel_hw_startup, same as every reduce) and must NEVER run per
    // reduce() call, so it is not done here. Per call we do only the light format reconfig (gated by
    // reconfig_mode, to adapt SrcA/SrcB/packer formats when this reduce chains after a different-format op —
    // the AccumulateViaAdd analogue of the standard path's reconfig_data_format) plus the light SFPU-macro
    // (re)load; the per-output add_init / copy_tile_init below re-arm the MOP. This mirrors how ReduceTile
    // relies on boot hw_configure + light reduce_init.
    constexpr bool reconfig_in =
        (reconfig_mode == ReduceDataFormatReconfigMode::INPUT ||
         reconfig_mode == ReduceDataFormatReconfigMode::INPUT_AND_OUTPUT);
    constexpr bool reconfig_out =
        (reconfig_mode == ReduceDataFormatReconfigMode::OUTPUT ||
         reconfig_mode == ReduceDataFormatReconfigMode::INPUT_AND_OUTPUT);
    if constexpr (reconfig_in) {
        reconfig_data_format(input_dfb_id, input_dfb_id);  // both add operands = the input CB
    }
    if constexpr (reconfig_out) {
        pack_reconfig_data_format(output_dfb_id);
    }
    // Light: (re)load the SFPU reduce macro (persists across the adds). Skipped entirely under
    // ReduceWithinTile::Skip — there is no sfpu_reduce to arm. NOTE for post_reduce_op authors: under Skip
    // this reduce leaves the SFPU UNTOUCHED, so a post_reduce_op must run its own <op>_tile_init (the normal
    // contract). Under Collapse an SFPU post-op could free-ride on this init; under Skip it cannot.
    if constexpr (within_tile == ReduceWithinTile::Collapse) {
        sfpu_reduce_init<PoolType::SUM, dst_fmt>();
    }
    // Basic validity the reduce() dispatch skips on this path (its compile-time restrictions are asserted
    // there). Capacity self-asserts in each wait_front/reserve_back, except NoWaitNoPop which does neither.
    ASSERT(input_dfb_id != output_dfb_id && Ht > 0 && Wt > 0 && NC > 0);
#ifndef ARCH_QUASAR  // is_valid_dfb_tile_page_size is WH/BH only
    UNPACK(ASSERT(is_valid_dfb_tile_page_size(input_dfb_id, (DataFormat)unpack_src_format[input_dfb_id])));
    PACK(ASSERT(is_valid_dfb_tile_page_size(output_dfb_id, (DataFormat)pack_dst_format[output_dfb_id])));
#endif
    if constexpr (no_wait_p) {  // no wait/reserve to self-assert capacity: caller must have the block resident
        ASSERT(get_dfb_num_pages(input_dfb_id) >= in_tiles);
    }

    // Scaler is consumed by the partial 0/1 mask or the CopySeedZeroPair zero tile; never popped.
    bool wait_scaler = has_partial;
    if constexpr (has_accum) {
        // AccumulateReloadMode contracts. acc_cb (running RAW partial sum) is maybe_unused: only ASSERTs read it.
        [[maybe_unused]] const uint32_t acc_cb = accumulate.config.cb_accumulator;
        ASSERT(input_dfb_id != acc_cb);
        // FoldViaAdd reads acc_cb via SrcA/SrcB — invalid for an UnpackToDestFp32 CB (see dfb_unpacks_to_dest).
        UNPACK(ASSERT(accumulate.reload != AccumulateReloadMode::FoldViaAdd || !dfb_unpacks_to_dest(acc_cb)));
        // CopySeedZeroPair takes scaler_dfb for its zero tile, so it can't also carry a partial mask.
        ASSERT(accumulate.reload != AccumulateReloadMode::CopySeedZeroPair || !has_partial);
#ifdef ARCH_QUASAR
        ASSERT(accumulate.reload != AccumulateReloadMode::CopySeedSfpuAdd);  // needs add_binary_tile (WH/BH only)
#endif
        wait_scaler = wait_scaler || (accumulate.reload == AccumulateReloadMode::CopySeedZeroPair);
    }
    if (wait_scaler) {
        ASSERT(input_dfb_id != scaler_dfb_id && output_dfb_id != scaler_dfb_id);
        scaler_dfb.wait_front(mask_idx + 1);  // partial: 0/1 mask (row-0/col-0); CopySeedZeroPair: zero tile
    }
    if constexpr (helper_waits_block) {
        input_dfb.wait_front(in_tiles);  // Bulk / WaitUpfront: whole resident block, indexed per output
    }
    if constexpr (!should_pop_p) {
        output_dfb.reserve_back(n_out);  // no-pop: reserve every output page upfront (pack o -> page o below)
    }

    // Fold the masked partial LAST reduce-dim tile into DST, ACCUMULATING (acc_to_dest=1 at init,
    // clear_fp32_dst_acc=false at the op — the bcast shorthands would overwrite). Shared by the standalone,
    // cross-call-accumulate, and streaming paths so the partial fold lives in one place. `last_idx` is the
    // input-CB index of that tile (absolute into the resident block, or front-relative 0 for streaming).
    // Referenced from a runtime `if (has_partial)` in every instantiation, so it is never truly unused.
    [[maybe_unused]] auto fold_partial_last = [&](uint32_t last_idx) {
        MATH((llk_math_eltwise_binary_init<ckernel::EltwiseBinaryType::ELWMUL, MASK_BCAST, MATH_FIDELITY>(
            input_dfb_id, scaler_dfb_id, 1)));
        UNPACK((llk_unpack_AB_init<MASK_BCAST>(input_dfb_id, scaler_dfb_id)));
        UNPACK((llk_unpack_AB<MASK_BCAST>(input_dfb_id, scaler_dfb_id, last_idx, mask_idx)));
        MATH((llk_math_eltwise_binary<ckernel::EltwiseBinaryType::ELWMUL, MASK_BCAST, DST_ACCUM_MODE, MATH_FIDELITY>(
            0, false)));
    };

    for (uint32_t o = 0; o < n_out; ++o) {
        tile_regs_acquire();

        if constexpr (streaming) {
            // Stream this output's reduce-dim tiles through DST in pairs, waiting/popping as they arrive
            // (front-relative indices 0/1). Contiguous per output (row/scalar), so tiles arrive in reduce
            // order; DST holds the running sum across the whole stream. acc_to_dest=true throughout: a
            // freshly-acquired DST reads 0 on its first write, so the first add is the plain sum — no separate
            // overwrite-seed init. Odd count: seed DST with a unary copy. The pure-add part covers full_cnt
            // tiles; a partial (ROW only) folds the masked last tile after (== cnt when aligned).
            uint32_t consumed = 0;
            if (full_cnt & 1u) {
                input_dfb.wait_front(1);
                copy_init(input_dfb_id);
                copy_tile(input_dfb_id, 0, 0);
                input_dfb.pop_front(1);
                consumed = 1;
            }
            add_init(input_dfb_id, input_dfb_id, true);
            for (; consumed < full_cnt; consumed += 2) {
                input_dfb.wait_front(2);
                add_tiles(input_dfb_id, input_dfb_id, 0, 1, 0);
                input_dfb.pop_front(2);
            }
            if (has_partial) {  // ROW partial: the LAST reduce-dim tile is now at the CB front; fold it masked
                input_dfb.wait_front(1);
                fold_partial_last(0);
                input_dfb.pop_front(1);
            }
        } else {
            // Indexed access into the resident block; `start` is output o's first reduce-dim tile. row_pitch
            // is the per-row tile pitch (== Wt when contiguous), so padded rows are skipped automatically.
            uint32_t start;
            if constexpr (is_row) {
                start = o * row_pitch;
            } else if constexpr (is_col) {
                start = (o / Wt) * (Ht * row_pitch) + (o % Wt);
            } else {
                start = o * (Ht * row_pitch);  // scalar: row_pitch == Wt (contiguous, asserted in reduce())
            }

            if constexpr (has_accum) {
                if (accumulate.is_first()) {
                    // First chunk: no accumulator yet — sum this chunk's full_cnt tiles (aligned; accumulate
                    // rejects partial). acc_to_dest=true throughout: a freshly-acquired DST reads 0 on its
                    // first write, so the first add is the plain sum. Odd count: seed DST with a unary copy.
                    uint32_t k = 0;
                    if (full_cnt & 1u) {
                        copy_init(input_dfb_id);
                        copy_tile(input_dfb_id, start, 0);
                        k = 1;
                    }
                    add_init(input_dfb_id, input_dfb_id, true);
                    for (; k < full_cnt; k += 2) {
                        add_tiles(input_dfb_id, input_dfb_id, start + k * stride, start + (k + 1) * stride, 0);
                    }
                    if (has_partial) {  // ROW/COL partial: fold the masked last tile into this chunk's sum
                        fold_partial_last(start + full_cnt * stride);
                    }
                } else {
                    // Later chunk: fold output o's running accumulator (raw partial sum, front of accum CB)
                    // with this chunk's new tiles. Strategy = accumulate.reload (see AccumulateReloadMode):
                    // FoldViaAdd reads the accumulator via SrcB (fast, Default-acc only); the CopySeed* modes
                    // reload it into DST via copy_tile (the only access a UnpackToDestFp32 acc_cb allows).
                    const uint32_t acc_cb = accumulate.config.cb_accumulator;
                    accum_dfb.wait_front(1);
                    if (accumulate.reload == AccumulateReloadMode::FoldViaAdd) {
                        // Fold the accumulator as an add_tiles SRCB operand — no dest reload. Reads acc via
                        // SrcB, so ONLY valid when acc_cb is UnpackToDestMode::Default. Parity of full_cnt
                        // decides; add_init does NOT reconfig format, so reconfig SRCB around the acc-add
                        // (acc may be fp32 while the input is bf16) and restore it after.
                        if (full_cnt & 1u) {
                            if (full_cnt == 1u) {
                                reconfig_data_format_srcb(input_dfb_id, acc_cb);
                                add_init(input_dfb_id, acc_cb, true);  // fresh DST reads 0 -> new[0] + acc
                                add_tiles(input_dfb_id, acc_cb, start, 0, 0);
                                reconfig_data_format_srcb(acc_cb, input_dfb_id);
                            } else {
                                add_init(input_dfb_id, input_dfb_id, true);                       // fresh DST reads 0
                                add_tiles(input_dfb_id, input_dfb_id, start, start + stride, 0);  // seed new pair
                                add_init(input_dfb_id, input_dfb_id, true);
                                for (uint32_t k = 2; k + 1 < full_cnt; k += 2) {
                                    add_tiles(
                                        input_dfb_id, input_dfb_id, start + k * stride, start + (k + 1) * stride, 0);
                                }
                                reconfig_data_format_srcb(input_dfb_id, acc_cb);
                                add_init(input_dfb_id, acc_cb, true);  // last new tile + accumulator
                                add_tiles(input_dfb_id, acc_cb, start + (full_cnt - 1u) * stride, 0, 0);
                                reconfig_data_format_srcb(acc_cb, input_dfb_id);
                            }
                        } else {
                            reconfig_data_format_srca(input_dfb_id, acc_cb);
                            copy_init(acc_cb);
                            copy_tile(acc_cb, 0, 0);  // DST = accumulator (even count reloads as the seed)
                            reconfig_data_format_srca(acc_cb, input_dfb_id);
                            add_init(input_dfb_id, input_dfb_id, true);
                            for (uint32_t k = 0; k < full_cnt; k += 2) {
                                add_tiles(input_dfb_id, input_dfb_id, start + k * stride, start + (k + 1) * stride, 0);
                            }
                        }
                    } else if (accumulate.reload == AccumulateReloadMode::CopySeedSfpuAdd) {
                        // Sum this chunk's new tiles into DST[0] with pure pairwise add_tiles (fresh DST reads
                        // 0 -> full fp32 accumulation, no DEST-reuse TF32 truncation), reload the accumulator
                        // into DST[1] via copy_tile (U2D-safe, lossless), then SFPU-add DST[0] += DST[1] (the
                        // SFPU operates on DST in fp32). The accumulator is never an FPU SrcA/B operand. WH/BH
                        // only (add_binary_tile is not on Quasar).
                        {
                            uint32_t k = 0;
                            if (full_cnt & 1u) {
                                copy_init(input_dfb_id);
                                copy_tile(input_dfb_id, start, 0);  // DST[0] = new[0] (odd seed, fresh)
                                k = 1;
                            }
                            add_init(input_dfb_id, input_dfb_id, true);
                            for (; k < full_cnt; k += 2) {
                                add_tiles(input_dfb_id, input_dfb_id, start + k * stride, start + (k + 1) * stride, 0);
                            }
                        }
                        reconfig_data_format_srca(input_dfb_id, acc_cb);
                        copy_init(acc_cb);
                        copy_tile(acc_cb, 0, 1);  // DST[1] = accumulator (adjacent slot)
                        reconfig_data_format_srca(acc_cb, input_dfb_id);
#ifndef ARCH_QUASAR
                        add_binary_tile_init();
                        add_binary_tile(0, 1, 0);  // DST[0] = DST[0] + DST[1] (fp32 SFPU add)
                        if constexpr (within_tile == ReduceWithinTile::Collapse) {
                            sfpu_reduce_init<PoolType::SUM, dst_fmt>();  // restore the reduce macro to finalize with
                        }
#else
                        ASSERT(false);  // CopySeedSfpuAdd needs add_binary_tile (WH/BH only)
#endif
                    } else {
                        // CopySeed*: reload the accumulator into DST via copy_tile — the ONLY access a
                        // UnpackToDestFp32 acc_cb allows (the accumulator is never an FPU operand). copy_tile
                        // uses SrcA (or unpack-direct-to-dest when tagged), so reconfig SRCA around it; SrcB is
                        // left untouched (== input from the per-call reconfig), which the partial fold needs.
                        reconfig_data_format_srca(input_dfb_id, acc_cb);
                        copy_init(acc_cb);
                        copy_tile(acc_cb, 0, 0);  // DST = accumulator
                        reconfig_data_format_srca(acc_cb, input_dfb_id);
                        if (accumulate.reload == AccumulateReloadMode::CopySeedUniform) {
                            // Add every new tile via a DEST-reuse add (new tile -> SrcA, running sum reused
                            // from DST). 1 tile/op; acc stays resident in DST, never an FPU CB operand.
                            add_reuse_dest_init<ckernel::EltwiseBinaryReuseDestType::DEST_TO_SRCB>(input_dfb_id);
                            for (uint32_t k = 0; k < full_cnt; ++k) {
                                add_reuse_dest_tiles<ckernel::EltwiseBinaryReuseDestType::DEST_TO_SRCB>(
                                    input_dfb_id, start + k * stride, 0);
                            }
                        } else if (accumulate.reload == AccumulateReloadMode::CopySeedZeroPair) {
                            // Odd leftover pairs with a ZERO tile (scaler_dfb[0]) via an acc_to_dest add_tiles:
                            // DST += input[leftover] + 0, keeping the running sum in fp32 DST (no DEST-reuse
                            // truncation, no SFPU). Bulk in pairs. Aligned only (scaler_dfb is the zero tile).
                            uint32_t k = 0;
                            if (full_cnt & 1u) {
                                add_init(input_dfb_id, scaler_dfb_id, true);
                                add_tiles(input_dfb_id, scaler_dfb_id, start, 0, 0);  // DST += input[start] + 0
                                k = 1;
                            }
                            add_init(input_dfb_id, input_dfb_id, true);
                            for (; k < full_cnt; k += 2) {
                                add_tiles(input_dfb_id, input_dfb_id, start + k * stride, start + (k + 1) * stride, 0);
                            }
                        } else {
                            // CopySeedPairs: odd leftover first via one DEST-reuse add, then the bulk in pairs
                            // (2 tiles/op). Ending on add_tiles(input,input) leaves SrcB=input for the fold.
                            uint32_t k = 0;
                            if (full_cnt & 1u) {
                                add_reuse_dest_init<ckernel::EltwiseBinaryReuseDestType::DEST_TO_SRCB>(input_dfb_id);
                                add_reuse_dest_tiles<ckernel::EltwiseBinaryReuseDestType::DEST_TO_SRCB>(
                                    input_dfb_id, start, 0);
                                k = 1;
                            }
                            add_init(input_dfb_id, input_dfb_id, true);
                            for (; k < full_cnt; k += 2) {
                                add_tiles(input_dfb_id, input_dfb_id, start + k * stride, start + (k + 1) * stride, 0);
                            }
                        }
                    }
                    accum_dfb.pop_front(1);
                    if (has_partial) {  // ROW/COL partial: fold the masked last tile in after the accumulator
                        fold_partial_last(start + full_cnt * stride);
                    }
                }
            } else {
                // acc_to_dest=true throughout: a freshly-acquired DST reads 0 on its first write, so the first
                // add is the plain sum — no separate overwrite-seed init. Odd count: seed DST with a unary copy.
                uint32_t k = 0;
                if (full_cnt & 1u) {
                    copy_init(input_dfb_id);
                    copy_tile(input_dfb_id, start, 0);
                    k = 1;
                }
                add_init(input_dfb_id, input_dfb_id, true);
                for (; k < full_cnt; k += 2) {
                    add_tiles(input_dfb_id, input_dfb_id, start + k * stride, start + (k + 1) * stride, 0);
                }
                // partial: fold the LAST reduce-dim tile in, masked, ACCUMULATING into DST.
                if (has_partial) {
                    fold_partial_last(start + full_cnt * stride);
                }
            }
        }

        // Finalize within the tile only on the last chunk (always, when there is no cross-call accumulate);
        // non-last accumulate chunks leave the RAW partial sum in DST to write back to the accumulator CB.
        if (do_finalize) {
            // ReduceWithinTile::Skip — the inputs are already collapsed on the reduce axis (e.g. per-core
            // partials that each came out of an earlier REDUCE_ROW, so they are column-0-valid). The
            // cross-tile pairwise sum above preserves that, so the sfpu_reduce would only fold 31 garbage
            // lanes into the one valid lane. Skipping it drops an SFPU pass per output tile; DST already
            // holds the answer. post_reduce_op still runs below, so a caller 1/N or eps+rsqrt is unaffected.
            if constexpr (within_tile == ReduceWithinTile::Collapse) {
                if constexpr (is_row) {
                    sfpu_reduce<PoolType::SUM, dst_fmt, ReduceDim::REDUCE_ROW>(0, 1, 1);
                } else if constexpr (is_col) {
                    sfpu_reduce<PoolType::SUM, dst_fmt, ReduceDim::REDUCE_COL>(0, 1, 1);
                } else {
                    sfpu_reduce<PoolType::SUM, dst_fmt, ReduceDim::REDUCE_ROW>(0, 1, 1);
                    sfpu_reduce<PoolType::SUM, dst_fmt, ReduceDim::REDUCE_COL>(0, 1, 1);
                }
                // Standalone direct AVG is tile-aligned only. For ROW/COL, full_cnt == cnt because partial
                // input is rejected below; SCALAR reduces cnt whole tiles, each containing 32 * 32 elements.
                if constexpr (reduce_type == PoolType::AVG) {
                    const uint32_t n_geom = (is_row || is_col) ? (full_cnt * 32u) : (cnt * 1024u);
                    float inv_f = 1.0f / static_cast<float>(n_geom);
                    uint32_t inv_bits = 0;
                    __builtin_memcpy(&inv_bits, &inv_f, sizeof(inv_bits));
                    mul_unary_tile(0, inv_bits);  // no binop_with_scalar init needed after sfpu_reduce
                }
            }
            // DST now holds the reduced value (raw SUM, or the mean for direct AVG). A caller post_reduce_op
            // (e.g. reduce_mean's caller 1/N, or recip for softmax) then sees the finalized value.
            post_reduce_op(0);
        }

        tile_regs_commit();
        tile_regs_wait();
        if constexpr (should_pop_p) {  // Bulk / WaitAndPop: reserve + pack + push per output tile
            output_dfb.reserve_back(1);
            pack_tile(0, output_dfb_id);
            output_dfb.push_back(1);
        } else {  // no-pop: bulk-reserved upfront; write output o to its OWN page o. (The standard no-pop body
                  // packs every output to the default page 0 — correct only for a single output; the fast path
                  // passes o explicitly so multi-output no-pop is correct.)
            pack_tile(0, output_dfb_id, o);
        }
        tile_regs_release();
    }
    if constexpr (!should_pop_p) {
        output_dfb.push_back(n_out);  // no-pop: bulk-push all outputs at the end
    }
    if constexpr (helper_pops_block) {
        input_dfb.pop_front(in_tiles);  // only BulkWaitBulkPop pops the resident block
    }
}

}  // namespace detail

// =============================================================================
// ReduceDataFormatReconfigMode Helper Functions
// =============================================================================

constexpr bool reconfig_input(ReduceDataFormatReconfigMode mode) {
    return mode == ReduceDataFormatReconfigMode::INPUT || mode == ReduceDataFormatReconfigMode::INPUT_AND_OUTPUT;
}

constexpr bool reconfig_output(ReduceDataFormatReconfigMode mode) {
    return mode == ReduceDataFormatReconfigMode::OUTPUT || mode == ReduceDataFormatReconfigMode::INPUT_AND_OUTPUT;
}

// =============================================================================
// ReduceInputPolicy Helper Functions
// =============================================================================

constexpr bool waits_per_tile(ReduceInputPolicy p) { return p == ReduceInputPolicy::WaitAndPopPerTile; }
constexpr bool waits_bulk(ReduceInputPolicy p) { return p == ReduceInputPolicy::BulkWaitBulkPop; }
constexpr bool waits_upfront(ReduceInputPolicy p) { return p == ReduceInputPolicy::WaitUpfrontNoPop; }
constexpr bool no_wait(ReduceInputPolicy p) { return p == ReduceInputPolicy::NoWaitNoPop; }
constexpr bool should_pop(ReduceInputPolicy p) {
    return p == ReduceInputPolicy::WaitAndPopPerTile || p == ReduceInputPolicy::BulkWaitBulkPop;
}
constexpr bool manages_cb(ReduceInputPolicy p) {
    // Returns true if the reduce function manages CB wait/reserve/push (not preloaded)
    return p != ReduceInputPolicy::NoWaitNoPop;
}

// =============================================================================
// Helper Function Implementations
// =============================================================================

template <PoolType reduce_type, ReduceDim reduce_dim>
ALWI void reduce_init_short_with_dt(uint32_t old_dfb_id, uint32_t input_dfb_id, uint32_t scaler_dfb_id) {
    constexpr bool swap_operands = reduce_swaps_operands<reduce_type, reduce_dim, false>();
    const uint32_t srca_dfb_id = swap_operands ? scaler_dfb_id : input_dfb_id;

    // Reconfigure SRCA data format from old_dfb_id to the correct SrcA format
    UNPACK(
        (llk_unpack_reconfig_data_format_srca<DST_ACCUM_MODE, p_dim_stride_target::IGNORE>(old_dfb_id, srca_dfb_id)));
    MATH((llk_math_reconfig_data_format_srca<DST_ACCUM_MODE>(old_dfb_id, srca_dfb_id)));

    // Reconfigure unpacker for reduce operation (SRCA and SRCB)
    UNPACK((llk_unpack_AB_reduce_init<reduce_type, reduce_dim>(input_dfb_id, scaler_dfb_id)));

    // Reconfigure math for reduce operation
    MATH((llk_math_reduce_init<reduce_type, reduce_dim, DST_ACCUM_MODE, MATH_FIDELITY>(input_dfb_id, scaler_dfb_id)));

    // Skip packer reconfiguration - it remains valid from initial reduce_init call
}

// A post_reduce_op that runs an SFPU op (sqrt, recip, ...) leaves the math thread's reduce configuration in a
// state the next reduce_tile cannot use: on Blackhole the next output tile of a multi-tile REDUCE_ROW comes back
// all zero. Re-run the math-side reduce init after it so the next output tile reduces correctly. The default NoOp
// and the SFPU reduce path (which re-inits per output) are unaffected.
template <PoolType reduce_type, ReduceDim reduce_dim, bool is_sfpu, typename PostReduceOp>
ALWI void restore_reduce_after_post_op(uint32_t input_dfb_id, uint32_t scaler_dfb_id) {
    if constexpr (!is_sfpu && !std::is_same_v<PostReduceOp, NoOp>) {
        MATH((
            llk_math_reduce_init<reduce_type, reduce_dim, DST_ACCUM_MODE, MATH_FIDELITY>(input_dfb_id, scaler_dfb_id)));
    }
}

// MAX REDUCE_ROW, partial last W-tile. Blackhole's reduce LLK gives every data face scaler face 0 (tt-metal
// #60736), so a partial scaler can no longer zero the padded face columns: reduce_tile on that tile would let the
// padding into the max. Mask the tile with the partial scaler instead (row-broadcast multiply: padding becomes 0,
// as the scaler used to make it), collapse it on the SFPU (row result in column 0, like reduce_tile), and max it
// into dst_idx when dst_idx already holds earlier tiles of the row. Then re-arm reduce_tile for the next row.
template <PoolType reduce_type, ReduceDim reduce_dim>
ALWI void max_row_reduce_partial_last(
    uint32_t input_dfb_id, uint32_t scaler_dfb_id, uint32_t in_idx, uint32_t scaler_idx, uint32_t dst_idx, bool fold) {
    static_assert(reduce_type == PoolType::MAX && reduce_dim == ReduceDim::REDUCE_ROW);
    constexpr DataFormat dst_fmt = DST_ACCUM_MODE ? DataFormat::Float32 : DataFormat::Float16_b;
    const uint32_t work_dst = fold ? dst_idx + 1 : dst_idx;
    ASSERT(work_dst < DEST_AUTO_LIMIT);

    mul_bcast_rows_init(input_dfb_id, scaler_dfb_id);
    mul_tiles_bcast_rows(input_dfb_id, scaler_dfb_id, in_idx, scaler_idx, work_dst);
    sfpu_reduce_init<PoolType::MAX, dst_fmt>();
    sfpu_reduce<PoolType::MAX, dst_fmt, ReduceDim::REDUCE_ROW>(work_dst, /*ct_dim=*/1, /*rt_dim=*/1);
    if (fold) {
        detail::sfpu_reduce_max_fold_init<dst_fmt>();
        detail::sfpu_reduce_max_fold_tile<dst_fmt>(dst_idx, work_dst, dst_idx);
    }

    UNPACK((llk_unpack_AB_reduce_init<reduce_type, reduce_dim>(input_dfb_id, scaler_dfb_id)));
    MATH((llk_math_reduce_init<reduce_type, reduce_dim, DST_ACCUM_MODE, MATH_FIDELITY>(input_dfb_id, scaler_dfb_id)));
}

template <typename AccumulateT>
ALWI constexpr uint32_t get_dst_index(const AccumulateT& accumulate) {
    if constexpr (is_accumulate_v<AccumulateT>) {
        return accumulate.config.dst_index;
    } else {
        return 0;
    }
}

template <PoolType reduce_type, ReduceDim reduce_dim, typename AccumulateT, bool is_sfpu = false>
ALWI void reload_accumulator_if_needed(
    uint32_t input_dfb_id,
    uint32_t scaler_dfb_id,
    const AccumulateT& accumulate,
    uint32_t dest_chunk_size = 1) {
    if constexpr (is_accumulate_v<AccumulateT>) {
        if (!accumulate.is_first()) {  // Reload on all iterations except first
            accumulate.config.wait_front(dest_chunk_size);
            constexpr bool swap_operands = reduce_swaps_operands<reduce_type, reduce_dim, is_sfpu>();
            const uint32_t prev_srca_cb = swap_operands ? scaler_dfb_id : input_dfb_id;

            // For MAX + REDUCE_ROW, GMPOOL's running accumulator lives at row 0 of face 0
            // (max for rows 0-15) and row 0 of face 2 (max for rows 16-31); faces 1 and 3
            // are never read. The LLK's reduce_row_perform_transpose then rotates those
            // row-0 accumulators into col 0 of face 0 and col 0 of face 2 for packing.
            // A vanilla copy_tile reload would leave the running max at col 0, but the
            // next GMPOOL iteration only reads row 0 — so it would be silently dropped.
            // Within-face-16x16-transpose on reload puts col 0 of each face back at row 0
            // of that face, restoring the exact layout GMPOOL expects. The SFPU path never runs
            // GMPOOL — its running max is a plain full-tile value — so it must not transpose.
            constexpr bool reload_within_face_transpose =
                (reduce_type == PoolType::MAX && reduce_dim == ReduceDim::REDUCE_ROW && !is_sfpu);

            reconfig_data_format_srca(prev_srca_cb, accumulate.config.cb_accumulator);
            copy_init(
                accumulate.config.cb_accumulator,
                /*transpose_of_faces=*/0,
                /*transpose_within_16x16_face=*/reload_within_face_transpose ? 1u : 0u);
            for (uint32_t tile = 0; tile < dest_chunk_size; ++tile) {
                copy_tile(accumulate.config.cb_accumulator, tile, accumulate.config.dst_index + tile);
            }
            accumulate.config.pop_front(dest_chunk_size);

            // CRITICAL: Re-init after copy_tile corrupts SRCA config
            // Use short version since packer config is still valid from initial init
            // Pass accumulator DFB as old_dfb_id to reconfigure data format from accumulator to input DFB
            if constexpr (is_sfpu) {
                // Point SrcA back at the input for the next fold; the caller does the fold init.
                reconfig_data_format_srca(accumulate.config.cb_accumulator, input_dfb_id);
                copy_init(input_dfb_id);
            } else {
                reduce_init_short_with_dt<reduce_type, reduce_dim>(
                    accumulate.config.cb_accumulator, input_dfb_id, scaler_dfb_id);
            }
        }
    }
}

// SFPU MAX/MIN cannot seed DST with the reloaded accumulator: the masked pack left zeros outside
// the reduced lane, and those zeros win the element-wise fold. Fold it in after the intra-tile reduce.
template <PoolType reduce_type, typename AccumulateT, bool is_sfpu>
inline constexpr bool sfpu_defers_accumulator =
    is_sfpu && is_accumulate_v<AccumulateT> && (reduce_type == PoolType::MAX || reduce_type == PoolType::MIN);

template <PoolType reduce_type, DataFormat reduce_format, typename AccumulateT>
ALWI void fold_deferred_accumulator(
    uint32_t input_dfb_id, const AccumulateT& accumulate, uint32_t dst_base, uint32_t work_dst, uint32_t count) {
    if (accumulate.is_first()) {
        return;
    }
    accumulate.config.wait_front(count);
    reconfig_data_format_srca(input_dfb_id, accumulate.config.cb_accumulator);
    copy_init(accumulate.config.cb_accumulator);
    detail::sfpu_reduce_fold_init<reduce_type, reduce_format>();
    for (uint32_t k = 0; k < count; ++k) {
        copy_tile(accumulate.config.cb_accumulator, k, work_dst);
        if constexpr (reduce_type == PoolType::MIN) {
            detail::sfpu_reduce_min_fold_tile<reduce_format>(dst_base + k, work_dst, dst_base + k);
        } else {
            detail::sfpu_reduce_max_fold_tile<reduce_format>(dst_base + k, work_dst, dst_base + k);
        }
    }
    accumulate.config.pop_front(count);
    reconfig_data_format_srca(accumulate.config.cb_accumulator, input_dfb_id);
    copy_init(input_dfb_id);
}

template <ReduceInputPolicy input_policy>
ALWI void assert_input_dfb_size(uint32_t input_dfb_id, uint32_t tiles_per_bulk, uint32_t total_tiles) {
    if constexpr (waits_per_tile(input_policy)) {
        ASSERT(get_dfb_num_pages(input_dfb_id) >= 1);
    } else if constexpr (waits_bulk(input_policy)) {
        ASSERT(get_dfb_num_pages(input_dfb_id) >= tiles_per_bulk);
        ASSERT(get_dfb_num_pages(input_dfb_id) % tiles_per_bulk == 0);
    } else {  // waits_upfront or no_wait
        ASSERT(get_dfb_num_pages(input_dfb_id) >= total_tiles);
    }
}

ALWI void assert_output_dfb_size(uint32_t output_dfb_id) {
    // Outputs are reserved and pushed one tile at a time for every input policy.
    ASSERT(get_dfb_num_pages(output_dfb_id) >= 1);
}

// =============================================================================
// Main Reduce Function Implementation
// =============================================================================

template <
    PoolType reduce_type,
    ReduceDim reduce_dim,
    uint32_t input_dfb_id,
    uint32_t scaler_dfb_id,
    uint32_t output_dfb_id,
    ReduceInputPolicy input_policy,
    ReduceDataFormatReconfigMode reconfig_mode,
    ReduceFp32Mode fp32_mode,
    ReduceAlgorithm algorithm,
    ReduceWithinTile within_tile,
    typename AccumulateT,
    typename PostReduceOp,
    typename InputDFB,
    typename ScalerDFB,
    typename OutputDFB>
ALWI void reduce(
    InputDFB& input_dfb,
    ScalerDFB& scaler_dfb,
    OutputDFB& output_dfb,
    ReduceInputBlockShape input_block_shape,
    ReduceInputMemoryLayout input_memory_layout,
    AccumulateT accumulate,
    PostReduceOp post_reduce_op,
    ReducePartialScaler partial_scaler) {
    // Int32, UInt32 and Accurate fp32 route to the SFPU via is_sfpu_reduce_path<>(); others use FPU/GMPOOL.
    constexpr DataFormat reduce_format = static_cast<DataFormat>(unpack_src_format[input_dfb_id]);
    // =============================================================================
    // Static Assertions (compile-time validation)
    // =============================================================================
    static_assert(
        (reduce_type != PoolType::MAX && reduce_type != PoolType::SUM) ||
            reduce_dim != ReduceDim::REDUCE_SCALAR || !is_int_reduce_format(reduce_format),
        "Int32/UInt32 MAX/SUM REDUCE_SCALAR is not supported (host decomposes an integer HW reduce into W-then-H)");
    static_assert(
        reduce_type != PoolType::AVG || !is_int_reduce_format(reduce_format),
        "Int32/UInt32 AVG (mean) is not supported");
    static_assert(
        reduce_type != PoolType::MIN || is_sfpu_reduce_path<reduce_type, reduce_dim, reduce_format, fp32_mode>(),
        "MIN requires an SFPU path: Int32, UInt32, bf16, or Accurate fp32, bf16 only on Quasar, on REDUCE_ROW/COL. "
        "The FPU has no min pool at all, so every other MIN is lowered to -MAX(-x) and arrives as PoolType::MAX");
    static_assert(
        is_accumulation_type_v<AccumulateT>,
        "AccumulateT must be a valid accumulation type (NoAccumulation or Accumulate)");
    static_assert(is_post_reduce_op_v<PostReduceOp>, "PostReduceOp must be callable with a uint32_t argument");
    static_assert(
        !is_accumulate_v<AccumulateT> || !(reduce_type == PoolType::MAX && reduce_dim == ReduceDim::REDUCE_SCALAR),
        "Accumulate with PoolType::MAX + REDUCE_SCALAR is not supported: the pack edge mask "
        "keeps only DST(0,0), but GMPOOL needs that running max broadcast across face-0 row 4 "
        "on the reload pass, which the current copy_tile reload cannot reproduce.");
#ifdef ARCH_QUASAR
    // The MAX + REDUCE_ROW accumulator reload relies on a within-16x16-face transpose during
    // copy_init (see reload_accumulator_if_needed). That transpose is rejected
    // by copy_init on Quasar ("Transpose within face not supported on Quasar"),
    // and there is no Quasar-compatible reload that restores the layout GMPOOL expects.
    static_assert(
        !is_accumulate_v<AccumulateT> || !(reduce_type == PoolType::MAX && reduce_dim == ReduceDim::REDUCE_ROW),
        "Accumulate with PoolType::MAX + REDUCE_ROW is not supported on Quasar: the accumulator "
        "reload requires a within-16x16-face transpose, which copy_init asserts "
        "against on Quasar.");
#endif

    // =============================================================================
    // Algorithm selection. Auto resolves to a concrete datapath (for now always ReduceTile; a cost
    // heuristic will choose later). AccumulateViaAdd is a restricted, faster datapath for wide float SUM and
    // standalone aligned AVG reduces; anything it cannot express is rejected here (compile-time where possible)
    // and must use ReduceTile. ReduceTile (and Auto) fall through to the standard body below.
    // =============================================================================
    constexpr ReduceAlgorithm resolved_algorithm =
        (algorithm == ReduceAlgorithm::Auto) ? ReduceAlgorithm::ReduceTile : algorithm;
    if constexpr (resolved_algorithm == ReduceAlgorithm::AccumulateViaAdd) {
        static_assert(
            reduce_type == PoolType::SUM || reduce_type == PoolType::AVG,
            "AccumulateViaAdd computes SUM, or standalone AVG for tile-aligned input (1/N derived from "
            "geometry: ROW/COL = full_cnt*32, SCALAR = Ht*Wt*1024). Partial, cross-chunk, sharded, or uneven "
            "means must use compute_kernel_lib::reduce_mean with caller-supplied N. MAX/MIN are not "
            "expressible via additive accumulate; use ReduceTile.");
        static_assert(
            reduce_format != DataFormat::Int32,
            "AccumulateViaAdd: float only (add_tiles + sfpu_reduce). Int32 must use ReduceTile.");
        // ReduceWithinTile::Skip drops the within-tile collapse, so the geometry-derived 1/N has nothing to
        // divide: AVG's N counts elements ALONG the collapsed axis. Sum + a caller post_reduce_op instead.
        static_assert(
            within_tile == ReduceWithinTile::Collapse || reduce_type == PoolType::SUM,
            "AccumulateViaAdd + ReduceWithinTile::Skip: SUM only. AVG's 1/N is derived from tile geometry "
            "along the axis being collapsed, which Skip does not collapse — use SUM and apply the scale in a "
            "post_reduce_op, or compute_kernel_lib::reduce_mean (caller-supplied N; it takes within_tile).");
        // All four ReduceInputPolicy values are supported: BulkWaitBulkPop / WaitUpfrontNoPop / NoWaitNoPop
        // index a resident block (should_pop vs bulk-reserve output); WaitAndPopPerTile streams the reduce dim.
        // Cross-call Accumulate (CB accumulator holding the RAW partial sum, folded into the pairwise add):
        // SUM only (direct AVG's geometry is per call), BulkWaitBulkPop only. A cross-chunk mean uses
        // reduce_mean with the grand-total N on the last chunk.
        static_assert(
            !is_accumulate_v<AccumulateT> || reduce_type == PoolType::SUM,
            "AccumulateViaAdd + Accumulate: SUM only. For a cross-chunk mean, use reduce_mean with the "
            "grand-total N on the last chunk.");
        static_assert(
            !is_accumulate_v<AccumulateT> || input_policy == ReduceInputPolicy::BulkWaitBulkPop,
            "AccumulateViaAdd + Accumulate: BulkWaitBulkPop only (the accumulator fold indexes a resident "
            "block).");
        // WaitAndPopPerTile streams the reduce-dim tiles through DST (the accumulator), so it needs
        // contiguous, tile-aligned reduce order: row/scalar only (col is strided), and no partial (the
        // masked last tile needs indexed access). Those cases use BulkWaitBulkPop.
        static_assert(
            input_policy != ReduceInputPolicy::WaitAndPopPerTile || reduce_dim != ReduceDim::REDUCE_COL,
            "AccumulateViaAdd streaming (WaitAndPopPerTile) is contiguous-only (row/scalar); REDUCE_COL is "
            "strided — use BulkWaitBulkPop.");
        // Streaming (WaitAndPopPerTile) + partial is supported for ROW (the masked last tile folds in as the
        // final streamed op). COL streaming is rejected above; SCALAR partial is rejected below.
        // Partial (non-tile-aligned) reduce dims are supported for ROW/COL under BulkWaitBulkPop (the last
        // reduce-dim tile is folded in with a masked accumulating broadcast-mul and a 0/1 mask tile in
        // scaler_dfb). REDUCE_SCALAR can be partial in BOTH axes at once (a single row/col mask can't express
        // the corner), so it is rejected — use ReduceTile.
        if constexpr (reduce_type == PoolType::AVG) {
            ASSERT(!partial_scaler.use_partial);
        }
        if constexpr (reduce_dim == ReduceDim::REDUCE_SCALAR) {
            ASSERT(!partial_scaler.use_partial);
        }
        // Skip + partial is a contradiction: use_partial requests a lane mask along an axis whose inputs are
        // already collapsed. Reject it rather than pretend the mask did useful work.
        if constexpr (within_tile == ReduceWithinTile::Skip) {
            ASSERT(!partial_scaler.use_partial);
        }
        // Cross-call Accumulate + partial is supported for ROW/COL (the masked last tile folds into each
        // chunk's sum via fold_partial_last). SCALAR partial is rejected above (622-ish) regardless of accumulate.
        // row_stride (a WIDER resident block, padded rows) is honored for ROW/COL indexed reduces — the
        // per-output indexing steps by the row pitch and skips the padding tiles — under BulkWaitBulkPop,
        // WaitUpfrontNoPop, NoWaitNoPop, AND cross-call Accumulate (the fold uses the same start/stride/pitch).
        // SCALAR walks a 2-D block (a single linear reduce-dim stride cannot skip per-row padding) and streaming
        // is a pure contiguous stream (no indexing) — both require a contiguous layout (row_stride 0 or == Wt).
        if (input_memory_layout.row_stride != 0) {
            ASSERT(input_memory_layout.row_stride >= input_block_shape.cols);
            if constexpr (reduce_dim == ReduceDim::REDUCE_SCALAR) {
                ASSERT(input_memory_layout.row_stride == input_block_shape.cols);
            }
            if constexpr (input_policy == ReduceInputPolicy::WaitAndPopPerTile) {
                ASSERT(input_memory_layout.row_stride == input_block_shape.cols);
            }
        }
        detail::reduce_accumulate_via_add<
            reduce_type,
            reduce_dim,
            input_dfb_id,
            scaler_dfb_id,
            output_dfb_id,
            input_policy,
            reconfig_mode,
            AccumulateT,
            PostReduceOp,
            within_tile>(input_block_shape, input_memory_layout, partial_scaler, accumulate, post_reduce_op);
        return;
    }

    // Past this point is the ReduceTile datapath, where reduce_tile (matmul-with-ones) IS the within-tile
    // collapse — there is no separate finalize pass to elide, so Skip has no meaning here.
    // The condition MUST be predicated on resolved_algorithm: `if constexpr` discards only the statements
    // INSIDE its branch, so everything after the AccumulateViaAdd block (including this static_assert) is
    // still instantiated for an AccumulateViaAdd call. Asserting `within_tile == Collapse` bare here made
    // ReduceWithinTile::Skip fail to compile on EVERY algorithm, including the one that implements it.
    static_assert(
        resolved_algorithm == ReduceAlgorithm::AccumulateViaAdd || within_tile == ReduceWithinTile::Collapse,
        "ReduceWithinTile::Skip is AccumulateViaAdd-only: on the ReduceTile datapath the reduce_tile "
        "matmul-with-ones performs the within-tile collapse itself, so there is nothing to skip. Select "
        "ReduceAlgorithm::AccumulateViaAdd, or drop the Skip.");

    // =============================================================================
    // Runtime Assertions (parameter validation)
    // =============================================================================
    ASSERT(input_dfb_id != output_dfb_id);
    ASSERT(input_dfb_id != scaler_dfb_id);
    ASSERT(output_dfb_id != scaler_dfb_id);
#ifndef ARCH_QUASAR
    // is_valid_dfb_tile_page_size() is a debug validator only defined on WH/BH
    UNPACK(ASSERT(is_valid_dfb_tile_page_size(input_dfb_id, (DataFormat)unpack_src_format[input_dfb_id])));
    UNPACK(ASSERT(is_valid_dfb_tile_page_size(scaler_dfb_id, (DataFormat)unpack_src_format[scaler_dfb_id])));
    PACK(ASSERT(is_valid_dfb_tile_page_size(output_dfb_id, (DataFormat)pack_dst_format[output_dfb_id])));
#endif
    ASSERT(input_block_shape.rows > 0);
    ASSERT(input_block_shape.cols > 0);
    ASSERT(input_block_shape.batches > 0);
    if (input_memory_layout.row_stride != 0) {
        ASSERT(input_memory_layout.row_stride >= input_block_shape.cols);
    }

    // Compile-time flag: true when Accumulate type is passed, false otherwise
    constexpr bool enable_accumulation = is_accumulate_v<AccumulateT>;
    // Extract block shape components
    const uint32_t Ht = input_block_shape.rows;
    const uint32_t Wt = input_block_shape.cols;
    const uint32_t num_batches = input_block_shape.batches;

    constexpr bool is_sfpu = is_sfpu_reduce_path<reduce_type, reduce_dim, reduce_format, fp32_mode>();
    constexpr bool defer_acc = sfpu_defers_accumulator<reduce_type, AccumulateT, is_sfpu>;

    // The caller's buffers, bound by reference; reduce() never constructs a DataflowBuffer of its own.
    ASSERT(input_dfb.get_id() == input_dfb_id);
    ASSERT(scaler_dfb.get_id() == scaler_dfb_id);
    ASSERT(output_dfb.get_id() == output_dfb_id);
    if constexpr (enable_accumulation) {
        ASSERT(accumulate.config.accumulator != nullptr);
    }

    // Apply reconfig based on mode
    constexpr bool swap_operands = reduce_swaps_operands<reduce_type, reduce_dim, is_sfpu>();
    if constexpr (reconfig_input(reconfig_mode)) {
        if constexpr (swap_operands) {
            reconfig_data_format(scaler_dfb_id, input_dfb_id);
        } else {
            reconfig_data_format(input_dfb_id, scaler_dfb_id);
        }
    }
    if constexpr (reconfig_output(reconfig_mode)) {
        pack_reconfig_data_format(output_dfb_id);
    }
#ifdef ARCH_QUASAR
    // pack_reconfig_data_format reprograms only the packer's format; pack_init points the packer at the
    // output's L1 ring. Without it the reduced tiles land in whichever buffer the packer last targeted.
    pack_init(output_dfb_id);
#endif
    // Initialization
    if constexpr (is_sfpu) {
        // The datacopy path into DEST; the one compute_kernel_hw_startup in kernel_main plus the
        // reconfig above already established the HW config, so this only re-points the unpacker
        // (replaces the old init_sfpu + copy_tile_to_dst_init_short, which redid a full hw config).
        copy_init(input_dfb_id);
    } else {
        reduce_init<reduce_type, reduce_dim>(input_dfb_id, scaler_dfb_id, output_dfb_id);
    }
    // Partial scaler: REDUCE_SCALAR can't use it (applies the scaler twice).
    // Other reduce dims may add a partial-fill tile at index >0; wait for both.
    if constexpr (reduce_dim == ReduceDim::REDUCE_SCALAR) {
        ASSERT(!partial_scaler.use_partial);
    }
    scaler_dfb.wait_front(partial_scaler.scaler_tile_count());
    if constexpr (is_sfpu) {
        PACK((llk_pack_reduce_mask_config<reduce_dim, PackMode::Default>(output_dfb_id)));
    }

    constexpr uint32_t onetile = 1;

    // Pattern dispatch based on reduce_dim
    if constexpr (reduce_dim == ReduceDim::REDUCE_SCALAR) {
        // =================================================================
        // REDUCE_SCALAR: HW reduction - all tiles -> 1 output tile per batch
        // =================================================================
        const uint32_t stride = (input_memory_layout.row_stride > 0) ? input_memory_layout.row_stride : Wt;
        const uint32_t tiles_per_bulk = Ht * stride;
        const uint32_t total_input_tiles = tiles_per_bulk * num_batches;
        UNPACK((assert_input_dfb_size<input_policy>(input_dfb_id, tiles_per_bulk, total_input_tiles)));
        PACK((assert_output_dfb_size(output_dfb_id)));

        // PersistentPolicy: wait for all tiles upfront
        if constexpr (waits_upfront(input_policy)) {
            input_dfb.wait_front(total_input_tiles);
        }

        uint32_t batch_offset = 0;
        for (uint32_t nc = 0; nc < num_batches; ++nc) {
            // BulkWaitBulkPop: wait for all Ht×Wt tiles in bulk
            if constexpr (waits_bulk(input_policy)) {
                input_dfb.wait_front(tiles_per_bulk);
            }

            tile_regs_acquire();

            // Reload accumulator if needed (zero overhead when AccumulateT is NoAccumulation)
            reload_accumulator_if_needed<reduce_type, reduce_dim, AccumulateT, is_sfpu>(
                input_dfb_id, scaler_dfb_id, accumulate);

            const uint32_t dst_idx = get_dst_index(accumulate);
            for (uint32_t ht = 0; ht < Ht; ++ht) {
                for (uint32_t wt = 0; wt < Wt; ++wt) {
                    if constexpr (waits_per_tile(input_policy)) {
                        // One-at-a-time: wait/pop per tile
                        input_dfb.wait_front(onetile);
                        reduce_tile<reduce_type, reduce_dim>(input_dfb_id, scaler_dfb_id, 0, 0, dst_idx);
                        input_dfb.pop_front(onetile);
                    } else if constexpr (waits_bulk(input_policy)) {
                        // BulkWaitBulkPop: use indexed access
                        uint32_t tile_idx = ht * stride + wt;
                        reduce_tile<reduce_type, reduce_dim>(input_dfb_id, scaler_dfb_id, tile_idx, 0, dst_idx);
                    } else {  // PreloadedPolicy or PersistentPolicy: indexed access
                        uint32_t tile_idx = batch_offset + ht * stride + wt;
                        reduce_tile<reduce_type, reduce_dim>(input_dfb_id, scaler_dfb_id, tile_idx, 0, dst_idx);
                    }
                }
            }

            // Call post-reduce operation on the single accumulated DST register.
            // No-op when PostReduceOp is the default NoOp.
            post_reduce_op(dst_idx);
            restore_reduce_after_post_op<reduce_type, reduce_dim, is_sfpu, PostReduceOp>(input_dfb_id, scaler_dfb_id);

            output_dfb.reserve_back(onetile);
            tile_regs_commit();
            tile_regs_wait();
            pack_tile(get_dst_index(accumulate), output_dfb_id);
            tile_regs_release();
            output_dfb.push_back(onetile);

            // BulkWaitBulkPop: pop all tiles after processing
            if constexpr (waits_bulk(input_policy)) {
                input_dfb.pop_front(tiles_per_bulk);
            }

            // PreloadedPolicy or PersistentPolicy: update batch offset
            if constexpr (!should_pop(input_policy)) {
                batch_offset += tiles_per_bulk;
            }
        }
    } else if constexpr (reduce_dim == ReduceDim::REDUCE_ROW) {
        // =================================================================
        // REDUCE_ROW: W reduction - each row -> 1 output tile (Ht outputs per batch)
        // =================================================================
        const uint32_t stride = (input_memory_layout.row_stride > 0) ? input_memory_layout.row_stride : Wt;
        const uint32_t total_input_tiles = Ht * stride * num_batches;
        UNPACK((assert_input_dfb_size<input_policy>(input_dfb_id, Wt, total_input_tiles)));
        PACK((assert_output_dfb_size(output_dfb_id)));

        // PersistentPolicy: wait for all tiles upfront
        if constexpr (waits_upfront(input_policy)) {
            input_dfb.wait_front(total_input_tiles);
        }

        uint32_t index_offset = 0;
        for (uint32_t nc = 0; nc < num_batches; ++nc) {
            for (uint32_t ht = 0; ht < Ht; ++ht) {
                // BulkWaitBulkPop: wait for entire row upfront
                if constexpr (waits_bulk(input_policy)) {
                    input_dfb.wait_front(Wt);
                }

                tile_regs_acquire();

                // Reload accumulator if needed (zero overhead when AccumulateT is NoAccumulation)
                if constexpr (!defer_acc) {
                    reload_accumulator_if_needed<reduce_type, reduce_dim, AccumulateT, is_sfpu>(
                        input_dfb_id, scaler_dfb_id, accumulate);
                }
                if constexpr (is_sfpu) {
                    // Fold needed if the axis has >1 tile, or Accumulate reloaded a result into DST.
                    if (Wt > 1 || (!defer_acc && !detail::sfpu_is_first_tile(0, accumulate))) {
                        detail::sfpu_reduce_fold_init<reduce_type, reduce_format>();
                    }
                }

                const uint32_t dst_idx = get_dst_index(accumulate);
                for (uint32_t wt = 0; wt < Wt; ++wt) {
                    if constexpr (is_sfpu) {
                        constexpr uint32_t sfpu_work_dst = 1;
                        const bool is_first_tile = defer_acc ? (wt == 0) : detail::sfpu_is_first_tile(wt, accumulate);
                        if constexpr (waits_per_tile(input_policy)) {
                            input_dfb.wait_front(onetile);
                            detail::sfpu_copy_and_fold<reduce_type, reduce_format>(
                                input_dfb_id, 0, dst_idx, sfpu_work_dst, is_first_tile);
                            input_dfb.pop_front(onetile);
                        } else if constexpr (waits_bulk(input_policy)) {
                            detail::sfpu_copy_and_fold<reduce_type, reduce_format>(
                                input_dfb_id, wt, dst_idx, sfpu_work_dst, is_first_tile);
                        } else {
                            detail::sfpu_copy_and_fold<reduce_type, reduce_format>(
                                input_dfb_id, wt + index_offset, dst_idx, sfpu_work_dst, is_first_tile);
                        }
                    } else {
                        // Last W-tile picks up the partial scaler when one was prepared by the reader.
                        const uint32_t scaler_idx = (wt == Wt - 1) ? partial_scaler.partial_scaler_idx() : 0;
                        if constexpr (reduce_type == PoolType::MAX) {
                            if (partial_scaler.use_partial && wt == Wt - 1) {
                                // dst_idx holds earlier tiles of this row, or a reloaded accumulator.
                                const bool fold = wt > 0 || !detail::sfpu_is_first_tile(0, accumulate);
                                if constexpr (waits_per_tile(input_policy)) {
                                    input_dfb.wait_front(onetile);
                                }
                                const uint32_t in_idx = waits_per_tile(input_policy) ? 0
                                                        : waits_bulk(input_policy)   ? wt
                                                                                     : wt + index_offset;
                                max_row_reduce_partial_last<reduce_type, reduce_dim>(
                                    input_dfb_id, scaler_dfb_id, in_idx, scaler_idx, dst_idx, fold);
                                if constexpr (waits_per_tile(input_policy)) {
                                    input_dfb.pop_front(onetile);
                                }
                                continue;
                            }
                        }
                        if constexpr (waits_per_tile(input_policy)) {
                            // One-at-a-time: wait/pop per tile
                            input_dfb.wait_front(onetile);
                            reduce_tile<reduce_type, reduce_dim>(input_dfb_id, scaler_dfb_id, 0, scaler_idx, dst_idx);
                            input_dfb.pop_front(onetile);
                        } else if constexpr (waits_bulk(input_policy)) {
                            // BulkWaitBulkPop: use indexed access
                            reduce_tile<reduce_type, reduce_dim>(input_dfb_id, scaler_dfb_id, wt, scaler_idx, dst_idx);
                        } else {  // PreloadedPolicy or PersistentPolicy: indexed access
                            reduce_tile<reduce_type, reduce_dim>(
                                input_dfb_id, scaler_dfb_id, wt + index_offset, scaler_idx, dst_idx);
                        }
                    }
                }

                // SFPU intra-tile finalize
                if constexpr (is_sfpu) {
                    sfpu_reduce_init<reduce_type, reduce_format>();
                    sfpu_reduce<reduce_type, reduce_format, reduce_dim>(dst_idx, /*ct_dim=*/1, /*rt_dim=*/1);
                    if constexpr (defer_acc) {
                        fold_deferred_accumulator<reduce_type, reduce_format>(
                            input_dfb_id, accumulate, dst_idx, /*work_dst=*/1, /*count=*/1);
                    }
                }

                // Call post-reduce operation (e.g., recip_tile for softmax)
                // User's lambda can include reduce_uninit() if needed before custom ops
                post_reduce_op(dst_idx);
                restore_reduce_after_post_op<reduce_type, reduce_dim, is_sfpu, PostReduceOp>(
                    input_dfb_id, scaler_dfb_id);

                output_dfb.reserve_back(onetile);
                tile_regs_commit();
                tile_regs_wait();
                pack_tile(dst_idx, output_dfb_id);
                tile_regs_release();
                output_dfb.push_back(onetile);

                // BulkWaitBulkPop: pop all tiles after processing
                if constexpr (waits_bulk(input_policy)) {
                    input_dfb.pop_front(Wt);
                }

                // PreloadedPolicy or PersistentPolicy: update index offset
                if constexpr (!should_pop(input_policy)) {
                    index_offset += stride;
                }
            }
        }
    } else {
        // =================================================================
        // REDUCE_COL: H reduction - each column -> 1 output tile (Wt outputs per batch)
        // Need chunking due to DEST register limits
        // StreamingPolicy: Tiles arrive in N C W_skip H W_chunk order (chunked by chunk_size)
        // PreloadedPolicy: Tiles in row-major order, indexed as batch_offset + ht*stride + wt
        // =================================================================

        // Auto-detect chunk size from DEST register capacity
        // Both reader (dataflow) and compute kernels compute this identically via DEST_AUTO_LIMIT
        constexpr uint32_t chunk_size = is_sfpu ? (DEST_AUTO_LIMIT - 1) : DEST_AUTO_LIMIT;
        const uint32_t stride = (input_memory_layout.row_stride > 0) ? input_memory_layout.row_stride : Wt;
        const uint32_t tiles_per_bulk = Ht * stride;
        const uint32_t total_input_tiles = tiles_per_bulk * num_batches;
        // Largest bulk wait is Ht * min(chunk_size, Wt): a narrow input (e.g. Wt == 1) never waits
        // on a full DEST-sized chunk, so don't demand a DFB that deep.
        const uint32_t max_chunk = (Wt < chunk_size) ? Wt : chunk_size;
        UNPACK((assert_input_dfb_size<input_policy>(input_dfb_id, Ht * max_chunk, total_input_tiles)));
        PACK((assert_output_dfb_size(output_dfb_id)));

        // PersistentPolicy: wait for all tiles upfront
        if constexpr (waits_upfront(input_policy)) {
            input_dfb.wait_front(total_input_tiles);
        }

        uint32_t batch_offset = 0;
        for (uint32_t nc = 0; nc < num_batches; ++nc) {
            for (uint32_t wt = 0; wt < Wt; wt += chunk_size) {
                uint32_t chunk_end = (wt + chunk_size < Wt) ? (wt + chunk_size) : Wt;
                uint32_t current_chunk = chunk_end - wt;
                uint32_t tiles_in_chunk = Ht * current_chunk;

                // BulkWaitBulkPop: wait for entire chunk upfront
                if constexpr (waits_bulk(input_policy)) {
                    input_dfb.wait_front(tiles_in_chunk);
                }

                tile_regs_acquire();

                // Reload accumulator if needed (zero overhead when AccumulateT is NoAccumulation)
                if constexpr (!defer_acc) {
                    reload_accumulator_if_needed<reduce_type, reduce_dim, AccumulateT, is_sfpu>(
                        input_dfb_id, scaler_dfb_id, accumulate, current_chunk);
                }
                if constexpr (is_sfpu) {
                    // Fold needed if the axis has >1 tile, or Accumulate reloaded a result into DST.
                    if (Ht > 1 || (!defer_acc && !detail::sfpu_is_first_tile(0, accumulate))) {
                        detail::sfpu_reduce_fold_init<reduce_type, reduce_format>();
                    }
                }

                for (uint32_t ht = 0; ht < Ht; ++ht) {
                    // Base dst_index: from accumulation config or 0 for multi-column output
                    uint32_t dst_idx = get_dst_index(accumulate);
                    // Last H-tile picks up the partial scaler when one was prepared by the reader.
                    [[maybe_unused]] const uint32_t scaler_idx = (ht == Ht - 1) ? partial_scaler.partial_scaler_idx() : 0;
                    for (uint32_t i = wt; i < chunk_end; ++i) {
                        if constexpr (is_sfpu) {
                            const bool is_first_tile =
                                defer_acc ? (ht == 0) : detail::sfpu_is_first_tile(ht, accumulate);
                            constexpr uint32_t sfpu_work_dst = chunk_size;
                            if constexpr (waits_per_tile(input_policy)) {
                                input_dfb.wait_front(onetile);
                                detail::sfpu_copy_and_fold<reduce_type, reduce_format>(
                                    input_dfb_id, 0, dst_idx, sfpu_work_dst, is_first_tile);
                                input_dfb.pop_front(onetile);
                            } else if constexpr (waits_bulk(input_policy)) {
                                const uint32_t tile_idx = ht * current_chunk + (i - wt);
                                detail::sfpu_copy_and_fold<reduce_type, reduce_format>(
                                    input_dfb_id, tile_idx, dst_idx, sfpu_work_dst, is_first_tile);
                            } else {
                                const uint32_t tile_idx = batch_offset + ht * stride + i;
                                detail::sfpu_copy_and_fold<reduce_type, reduce_format>(
                                    input_dfb_id, tile_idx, dst_idx, sfpu_work_dst, is_first_tile);
                            }
                        } else if constexpr (waits_per_tile(input_policy)) {
                            // One-at-a-time: wait/pop per tile
                            input_dfb.wait_front(onetile);
                            reduce_tile<reduce_type, reduce_dim>(input_dfb_id, scaler_dfb_id, 0, scaler_idx, dst_idx);
                            input_dfb.pop_front(onetile);
                        } else if constexpr (waits_bulk(input_policy)) {
                            // BulkWaitBulkPop: use indexed access
                            uint32_t tile_idx = ht * current_chunk + (i - wt);
                            reduce_tile<reduce_type, reduce_dim>(
                                input_dfb_id, scaler_dfb_id, tile_idx, scaler_idx, dst_idx);
                        } else {  // PreloadedPolicy or PersistentPolicy: indexed access
                            uint32_t tile_idx = batch_offset + ht * stride + i;
                            reduce_tile<reduce_type, reduce_dim>(
                                input_dfb_id, scaler_dfb_id, tile_idx, scaler_idx, dst_idx);
                        }
                        ++dst_idx;
                    }
                }

                // SFPU intra-tile finalize per output slot
                if constexpr (is_sfpu) {
                    const uint32_t sfpu_base_dst = get_dst_index(accumulate);
                    sfpu_reduce_init<reduce_type, reduce_format>();
                    for (uint32_t k = 0; k < current_chunk; ++k) {
                        sfpu_reduce<reduce_type, reduce_format, reduce_dim>(
                            sfpu_base_dst + k, /*ct_dim=*/1, /*rt_dim=*/1);
                    }
                    if constexpr (defer_acc) {
                        fold_deferred_accumulator<reduce_type, reduce_format>(
                            input_dfb_id, accumulate, sfpu_base_dst, /*work_dst=*/chunk_size, current_chunk);
                    }
                }

                // Post-reduce operation for each output tile in chunk
                const uint32_t base_dst = get_dst_index(accumulate);
                for (uint32_t i = 0; i < current_chunk; ++i) {
                    post_reduce_op(base_dst + i);
                }
                restore_reduce_after_post_op<reduce_type, reduce_dim, is_sfpu, PostReduceOp>(
                    input_dfb_id, scaler_dfb_id);

                tile_regs_commit();
                tile_regs_wait();
                for (uint32_t i = 0; i < current_chunk; ++i) {
                    output_dfb.reserve_back(onetile);
                    pack_tile(base_dst + i, output_dfb_id);
                    output_dfb.push_back(onetile);
                }
                tile_regs_release();

                // BulkWaitBulkPop: pop all tiles after processing
                if constexpr (waits_bulk(input_policy)) {
                    input_dfb.pop_front(tiles_in_chunk);
                }
            }
            // Update batch_offset for indexed modes (PreloadedPolicy and PersistentPolicy)
            if constexpr (!should_pop(input_policy)) {
                batch_offset += tiles_per_bulk;
            }
        }
    }

    // Cleanup. reduce_uninit takes the data operand: on Quasar it restores that operand's unpacker and ALU formats
    // when a column reduce moved an MxFp4 input to the 2x-packed src format (a no-op for every other input).
    if constexpr (is_sfpu) {
        PACK((llk_pack_reduce_mask_clear()));
    } else {
        reduce_uninit(input_dfb_id);
    }
}

// =============================================================================
// Mean = reduce<SUM> + an explicit caller-supplied 1/N normalization (see reduce_mean docs in the header).
// =============================================================================
template <
    ReduceDim reduce_dim,
    uint32_t input_dfb_id,
    uint32_t scaler_dfb_id,
    uint32_t output_dfb_id,
    ReduceInputPolicy input_policy,
    ReduceDataFormatReconfigMode reconfig_mode,
    ReduceFp32Mode fp32_mode,
    ReduceAlgorithm algorithm,
    ReduceWithinTile within_tile,
    typename AccumulateT>
ALWI void reduce_mean(
    ReduceInputBlockShape input_block_shape,
    uint32_t n_reduced,
    ReduceInputMemoryLayout input_memory_layout,
    AccumulateT accumulate,
    ReducePartialScaler partial_scaler) {
    ASSERT(n_reduced > 0);
    // 1/N as float bits for mul_unary_tile. N is the caller's true reduced-element count; the kernel never
    // derives it from tile geometry. The multiply lands in a finalize post_reduce_op, which reduce() runs
    // only on the finalizing chunk (so for cross-call Accumulate the 1/N applies once, to the grand total).
    float inv_f = 1.0f / static_cast<float>(n_reduced);
    uint32_t inv_bits = 0;
    __builtin_memcpy(&inv_bits, &inv_f, sizeof(inv_bits));
    reduce<
        PoolType::SUM,
        reduce_dim,
        input_dfb_id,
        scaler_dfb_id,
        output_dfb_id,
        input_policy,
        reconfig_mode,
        fp32_mode,
        algorithm,
        within_tile>(
        input_block_shape,
        input_memory_layout,
        accumulate,
        [inv_bits](uint32_t dst) {
            // mul_unary_tile is an SFPU op and needs the common SFPU init to have run. Under Collapse the
            // finalize's sfpu_reduce has just armed it, so the multiply free-rides (measurably cheaper — this
            // is why binop_with_scalar_tile_init is absent there). Under Skip the reduce never touches the
            // SFPU, so the multiply must arm it itself.
            if constexpr (within_tile == ReduceWithinTile::Skip) {
                binop_with_scalar_tile_init();
            }
            mul_unary_tile(dst, inv_bits);
        },
        partial_scaler);
}

}  // namespace compute_kernel_lib
