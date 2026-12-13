// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#include <algorithm>
#include <array>
#include <cstdint>

#include "api/compute/compute_kernel_hw_startup.h"
#include "api/compute/eltwise_unary/binop_with_scalar.h"
#include "api/compute/eltwise_unary/sqrt.h"
#include "api/compute/pack.h"
#include "api/compute/reconfig_data_format.h"
#include "api/compute/tile_move_copy.h"
#include "api/compute/transpose.h"
#include "api/compute/transpose_dest.h"
#include "api/compute/welford.h"
#include "api/dataflow/dataflow_buffer.h"
#include "experimental/kernel_args.h"
#include "ttnn/cpp/ttnn/operations/reduction/generic/device/kernels/compute/reduce_compute_common.hpp"

// Each of the two FP32 accumulation chains sees at most 128 samples before
// folding. This bounds rounding both when summing shifts from an outlying
// anchor and when adding small squared residuals after a large one.
constexpr uint32_t width_block_tiles = 8;

template <TwoPassAccumulation phase, uint32_t tiles>
inline void accumulate_width_shard(DataflowBuffer& input) {
    constexpr uint32_t input_dst = 0;
    for (uint32_t begin = 0; begin < tiles; begin += width_block_tiles) {
        const uint32_t end = std::min(begin + width_block_tiles, tiles);
        for (uint32_t t = begin; t < end; ++t) {
            if constexpr (phase == TwoPassAccumulation::ShiftedSum) {
                input.wait_front(t + 2);
            }
            transpose_tile(dfb::in, t + 1, input_dst);
            if constexpr (phase == TwoPassAccumulation::ShiftedSum) {
                two_pass_stats_update_shifted_rows<phase>(input_dst, 0 /*start_row*/, 32 /*num_rows*/);
            } else {
                two_pass_stats_accumulate_anchored_m2_tile(input_dst);
            }
        }
        if constexpr (tiles > width_block_tiles) {
            // The anchor is live in the SFPU, so DST tile 1 is free for the running total.
            two_pass_stats_fold_accumulator_block(1 /*scratch_dst_idx*/, begin == 0 /*first*/, end == tiles /*last*/);
        }
    }
}

void kernel_main() {
    constexpr uint32_t tiles = get_arg(args::tiles);
    constexpr uint32_t count = tiles * 32;
    constexpr uint32_t shards = get_arg(args::shards);
    constexpr uint32_t anchor_dst = 1;
    constexpr uint32_t mean_dst = 0, m2_dst = 1, incoming_dst = 2;
    DataflowBuffer input(dfb::in), partial(dfb::partial), gathered(dfb::gathered), output(dfb::out);
    compute_kernel_hw_startup(dfb::in, dfb::partial);
    transpose_init(dfb::in);
    tile_regs_acquire();
    two_pass_stats_init_shifted();
    input.wait_front(1);
    transpose_tile(dfb::in, 0 /*itile*/, anchor_dst);
    two_pass_stats_update_shifted_rows<TwoPassAccumulation::ShiftedSum, TwoPassAnchor::Initialise>(
        anchor_dst, 0 /*start_row*/, 1 /*num_rows*/);
    accumulate_width_shard<TwoPassAccumulation::ShiftedSum, tiles>(input);
    two_pass_stats_finish_mean_offset(__builtin_bit_cast(uint32_t, 1.0f / count));
    accumulate_width_shard<TwoPassAccumulation::CentredM2, tiles>(input);
    input.pop_front(tiles + 1);
    // With multiple blocks the last fold has already combined the two M2 accumulators.
    constexpr bool dual_m2 = tiles <= width_block_tiles;
    two_pass_stats_save_compact_state<dual_m2>(mean_dst);
    tile_regs_commit();
    partial.reserve_back(1);
    tile_regs_wait();
    pack_tile(mean_dst, dfb::partial);
    tile_regs_release();
    partial.push_back(1);
    if (!get_arg(args::is_root)) {
        return;
    }

    // Expand only the first shard into the two DST tiles used by the shared Welford merge.
    gathered.wait_front(shards);
    reconfig_data_format_srca(dfb::gathered);
    copy_init(dfb::gathered);
    tile_regs_acquire();
    copy_tile(dfb::gathered, 0 /*in_tile_index*/, mean_dst);
    two_pass_stats_restore_compact_state(mean_dst);
    two_pass_stats_save_state<false /*dual_m2*/>(mean_dst);
    // Precompute each merged population's reciprocal so the TRISCs can loop without FP32 division.
    static constexpr auto reciprocal_bits = []() {
        std::array<uint32_t, shards - 1> values{};
        for (uint32_t j = 1; j < shards; ++j) {
            values[j - 1] = __builtin_bit_cast(uint32_t, 1.0f / ((j + 1) * count));
        }
        return values;
    }();
    for (uint32_t i = 1; i < shards; ++i) {
        copy_tile(dfb::gathered, i, incoming_dst);
        two_pass_stats_restore_compact_state(incoming_dst);
        two_pass_stats_combine_block<false /*dual_m2*/>(
            mean_dst, reciprocal_bits[i - 1], __builtin_bit_cast(uint32_t, float(count)));
    }
    gathered.pop_front(shards);
    // Since the shard's SyncFull release, the merge has written only the M2 vector in tile 1.
    // Finalization overwrites that vector, so the padding stays zero without another DST clear.
    two_pass_stats_finalize_to_row<false /*dual_m2*/, false /*store_mean*/>(mean_dst, get_arg(args::inv_divisor));
    transpose_dest_init<DST_ACCUM_MODE>();
    transpose_dest<DST_ACCUM_MODE>(m2_dst);
    if constexpr (get_arg(args::is_std)) {
        sqrt_tile_init();
        sqrt_tile(m2_dst);
    }
    const auto scale = get_arg(args::post_mul_scaler_bits);
    if (scale != k_identity_scaler_bits) {
        binop_with_scalar_tile_init();
        mul_unary_tile(m2_dst, scale);
    }
    tile_regs_commit();
    output.reserve_back(1);
    tile_regs_wait();
    pack_reconfig_data_format(dfb::out);
    pack_tile(m2_dst, dfb::out);
    tile_regs_release();
    output.push_back(1);
}
