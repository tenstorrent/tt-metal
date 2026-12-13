// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#include <cstdint>

#include "api/compute/bcast.h"
#include "api/compute/welford.h"
#include "api/compute/transpose.h"
#include "api/compute/transpose_dest.h"
#include "api/compute/pack.h"
#include "api/compute/eltwise_binary_sfpu.h"
#include "api/compute/eltwise_unary/relu.h"
#include "api/compute/eltwise_unary/sqrt.h"
#include "api/compute/compute_kernel_hw_startup.h"

#include "api/dataflow/dataflow_buffer.h"
#include "experimental/kernel_args.h"

// SFPU multiply-by-scalar (mul_unary_tile) applied to the reduced output. See issue #45222.
#include "api/compute/eltwise_unary/binop_with_scalar.h"
#include "ttnn/cpp/ttnn/operations/reduction/generic/device/kernels/compute/reduce_compute_common.hpp"

void kernel_main() {
    // Runtime args:
    // Total number of outer-loop iterations (N * C * Ht),
    // i.e. how many independent row-reductions this core must perform.
    const uint32_t NCHt = get_arg(args::NCHt);

    // Compile-time args:
    // Number of tiles along the W (reduction) dimension.
    constexpr auto Wt = get_arg(args::Wt);
    // The actual number of elements along W (before tiling).
    constexpr auto W = get_arg(args::W);
    // Number of elements per tile in the W dimension
    // (typically 32, but can be smaller for narrow tiles).
    constexpr auto tile_width = get_arg(args::tile_width);
    // Packed fp32 post-multiplier applied to the reduced output via mul_unary_tile (SFPU).
    // For var this is scalar^2, for std it is |scalar| (see welford_reduce_program_factory).
    [[maybe_unused]] const auto post_mul_scaler_bits = get_arg(args::post_mul_scaler_bits);
    [[maybe_unused]] const bool apply_post_mul = post_mul_scaler_bits != k_identity_scaler_bits;
    // Whether to compute standard deviation (sqrt of variance) instead of variance.
    [[maybe_unused]] constexpr bool is_std = get_arg(args::is_std) != 0;

    constexpr uint32_t onetile = 1;

    // For FP32 input dfb::in is flagged UnpackToDest by the program factory so the statistics SFPU
    // intake (transpose_tile) reads with full FP32 precision. For BF16 input it is UnpackToSrc.
    constexpr auto two_pass_mean_reciprocal = get_arg(args::two_pass_mean_reciprocal);
    constexpr auto two_pass_variance_reciprocal = get_arg(args::two_pass_variance_reciprocal);
    DataflowBuffer dfb_in(dfb::in);
    DataflowBuffer dfb_out(dfb::out);

    // Statistics accumulate in LREGs. The variance-only finaliser writes the
    // tile after mean_dst, leaving mean_dst available for retained input.
    constexpr uint32_t input_dst = 0;
    constexpr uint32_t mean_dst = 1;
    constexpr uint32_t var_dst = 2;
    constexpr uint32_t retained_input_dst = 3;
    constexpr uint32_t num_front_retained_limit = 2;
#ifdef WELFORD_WIDE_LEAF
    // Leaf epilogue layout (needs the full FP32 DEST, see the program factory): the leaf's mean and variance in tiles
    // 1 and 2, then the residual-sum state of the first pass in tiles 3 and 4.
    constexpr uint32_t sum_state_dst = 3;
#endif

    // The number of valid columns in the last tile in width dimension.
    // Because the statistics LLK is given transposed data, skip some rows when
    // we want to skip some columns from getting processed.
    constexpr uint32_t last_tile_rows = ((W % tile_width) == 0) ? tile_width : (W % tile_width);

    compute_kernel_hw_startup(dfb::in, dfb::out);
    pack_reconfig_data_format(dfb::out);

    for (uint32_t ncht = 0; ncht < NCHt; ncht++) {
        reconfig_data_format_srca(dfb::in);
        transpose_init(dfb::in);
        tile_regs_acquire();
        two_pass_stats_init_shifted();

        for (uint32_t wt = 0; wt < Wt; ++wt) {
#ifdef WELFORD_TWO_PASS_L1_REPLAY
            // Do not pop pass-one tiles: the enlarged CB holds the complete
            // reduction row so pass two can index the same L1 pages directly.
            dfb_in.wait_front(wt + 1);
            transpose_tile(dfb::in, wt, input_dst);
            constexpr uint32_t stats_input_dst = input_dst;
#else
            dfb_in.wait_front(onetile);
            const uint32_t stats_input_dst =
                (wt < num_front_retained_limit) ? ((wt == 0) ? retained_input_dst : mean_dst) : input_dst;
            transpose_tile(dfb::in, 0, stats_input_dst);
            dfb_in.pop_front(onetile);
#endif
            if (wt == 0) {
                two_pass_stats_update_shifted_rows<TwoPassAccumulation::ShiftedSum, TwoPassAnchor::Initialise>(
                    stats_input_dst, 0, (wt == Wt - 1) ? last_tile_rows : tile_width);
            } else {
                two_pass_stats_update_shifted_rows<TwoPassAccumulation::ShiftedSum>(
                    stats_input_dst, 0, (wt == Wt - 1) ? last_tile_rows : tile_width);
            }
        }
        two_pass_stats_finish_shifted_mean(two_pass_mean_reciprocal);
#ifdef WELFORD_WIDE_LEAF
        // The mean is now rounded to FP32: mean_1 = fl(anchor + sum(x - anchor) / n), an absolute error of up to half
        // an ulp of the mean, which is large next to the spread when the mean dominates. One more shifted-sum pass
        // about mean_1 measures what is left, s = sum(x - mean_1), exactly enough that s / n keeps full relative
        // precision. Spill (mean_1, s), then fold s into the mean and clear the sums for the squared-residual pass.
        for (uint32_t wt = 0; wt < Wt; ++wt) {
            transpose_tile(dfb::in, wt, input_dst);
            two_pass_stats_update_shifted_rows<TwoPassAccumulation::ShiftedSum>(input_dst, 0, tile_width);
        }
        two_pass_stats_save_state(sum_state_dst);
        two_pass_stats_finish_shifted_mean(two_pass_mean_reciprocal);
#endif

#ifdef WELFORD_TWO_PASS_L1_REPLAY
        for (uint32_t wt = 0; wt < Wt; ++wt) {
            transpose_tile(dfb::in, wt, input_dst);
            two_pass_stats_update_rows(input_dst, 0, (wt == Wt - 1) ? last_tile_rows : tile_width);
        }
        dfb_in.pop_front(Wt);
#else
        // Keep the first two tiles in otherwise idle DEST slots and the final pass-one
        // tile in input_dst. var_dst must stay clean because finalization writes only
        // the result row. Replay retained tiles in order, using the now-free retained
        // slot for any middle tiles.
        constexpr uint32_t num_front_retained = (Wt < num_front_retained_limit) ? Wt : num_front_retained_limit;
        for (uint32_t wt = 0; wt < num_front_retained; ++wt) {
            const uint32_t stats_input_dst = (wt == 0) ? retained_input_dst : wt;
            two_pass_stats_update_rows(stats_input_dst, 0, (wt == Wt - 1) ? last_tile_rows : tile_width);
        }
        if constexpr (Wt > num_front_retained) {
            for (uint32_t wt = num_front_retained; wt < Wt - 1; ++wt) {
                dfb_in.wait_front(onetile);
                transpose_tile(dfb::in, 0, retained_input_dst);
                dfb_in.pop_front(onetile);
                two_pass_stats_update_rows(retained_input_dst, 0, tile_width);
            }
            two_pass_stats_update_rows(input_dst, 0, last_tile_rows);
        }
#endif
#ifdef WELFORD_WIDE_LEAF
        // Wide-tensor leaf (see WelfordStage::WideLeaf): publish the leaf's statistics, FP32, as three tiles for the
        // merge program:
        //   mean_hi = mean_2, the mean rounded to FP32 after the correction pass above,
        //   var     = the leaf's population variance about the true mean,
        //   mean_lo = mean - mean_hi, so that mean_hi + mean_lo carries the mean to about twice FP32 precision.
        // The program factory always replays leaves from L1, so no input is retained in DEST tiles 1..4; the tiles
        // that finalisation writes row 0 of, and the transposes then read, hold nothing else, and the unwritten
        // rows come out as zeros.
        two_pass_stats_finalize_to_row<true, true /* store_mean */>(mean_dst, two_pass_variance_reciprocal);
        welford_restore_state(sum_state_dst);
        // Row 0 of tile 3 becomes mean_1, row 0 of tile 4 becomes s / n.
        two_pass_stats_finalize_to_row<false, true /* store_mean */>(sum_state_dst, two_pass_mean_reciprocal);
        transpose_dest_init<DST_ACCUM_MODE>();
        transpose_dest<DST_ACCUM_MODE>(mean_dst);
        transpose_dest<DST_ACCUM_MODE>(var_dst);
        transpose_dest<DST_ACCUM_MODE>(sum_state_dst);
        transpose_dest<DST_ACCUM_MODE>(sum_state_dst + 1);
        // mean_lo = (mean_1 - mean_2) + s / n, into tile 3. The variance was taken about mean_2; about the true mean it
        // is smaller by mean_lo^2 (never negative in exact arithmetic).
        sub_binary_tile_init();
        sub_binary_tile(sum_state_dst, mean_dst, sum_state_dst);
        add_binary_tile_init();
        add_binary_tile(sum_state_dst, sum_state_dst + 1, sum_state_dst);
        mul_binary_tile_init();
        mul_binary_tile(sum_state_dst, sum_state_dst, sum_state_dst + 1);
        sub_binary_tile_init();
        sub_binary_tile(var_dst, sum_state_dst + 1, var_dst);
        relu_tile_init();
        relu_tile(var_dst);
        tile_regs_commit();

        dfb_out.reserve_back(3 * onetile);
        tile_regs_wait();
        pack_block(mean_dst, dfb::out, 3);  // mean_hi, var, mean_lo: DEST tiles 1, 2, 3
        tile_regs_release();
        dfb_out.push_back(3 * onetile);
#else
        two_pass_stats_finalize_to_row<true, false /* store_mean */>(mean_dst, two_pass_variance_reciprocal);
        // Orient variance in DEST, avoiding a pack/reload round trip through L1.
        // MOVD2B honours DST row-valid bits, so the transpose materialises zeros
        // in untouched padding before tile-wide SFPU post-processing. Unlike H
        // reduction's direct SFPU reads, this path does not need a physical fill.
        transpose_dest_init<DST_ACCUM_MODE>();
        transpose_dest<DST_ACCUM_MODE>(var_dst);
        if constexpr (is_std) {
            sqrt_tile_init();
            sqrt_tile(var_dst);
        }
        // Apply the user scalar to the reduced output: var(s*x)=s^2 var(x), std(s*x)=|s| std(x).
        // mul_unary_tile is an SFPU op operating on DEST at full fp32 precision.
        if (apply_post_mul) {
            binop_with_scalar_tile_init();
            mul_unary_tile(var_dst, post_mul_scaler_bits);
        }
        tile_regs_commit();

        // Pack column-oriented variance directly to output.
        dfb_out.reserve_back(onetile);
        tile_regs_wait();
        pack_tile(var_dst, dfb::out);
        tile_regs_release();
        dfb_out.push_back(onetile);
#endif  // WELFORD_WIDE_LEAF

    }  // NCHt loop
}
