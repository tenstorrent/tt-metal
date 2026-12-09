// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#include <algorithm>

#include "api/compute/compute_kernel_hw_startup.h"
#include "api/compute/eltwise_unary/binop_with_scalar.h"
#include "api/compute/eltwise_unary/sqrt.h"
#include "api/compute/tile_move_copy.h"
#include "api/compute/transpose.h"
#include "api/compute/transpose_dest.h"
#include "api/compute/welford.h"
#include "experimental/kernel_args.h"
#include "ttnn/cpp/ttnn/operations/reduction/generic/device/kernels/compute/reduce_compute_common.hpp"

#ifdef TRISC_MATH
namespace ckernel::sfpu {
// Keep the leaf mean relative to the shared anchor. Adding the anchor back here can
// round away the differences between leaves before the root has combined them.
inline void finish_width_shard_mean(uint32_t inv_count) {
    TTI_SFPMOV(0, p_sfpu::LREG4, p_sfpu::LREG0, 0);
    TTI_SFPLOADI(p_sfpu::LREG4, sfpi::SFPLOADI_MOD0_FLOATB, 0);
    _two_pass_finish_shifted_mean_<true>(inv_count);
    TTI_SFPMOV(0, p_sfpu::LREG0, p_sfpu::LREG7, 0);
}

template <uint32_t I, uint32_t J>
sfpi_inline void accumulate_width_shard_block() {
    _welfords_load_block_<I, J>();
    // LREG7 is the shared anchor, LREG4 is this leaf's mean offset.
    TTI_SFPMAD(p_sfpu::LREG11, p_sfpu::LREG7, p_sfpu::LREG0, p_sfpu::LREG0, 0);
    TTI_SFPMAD(p_sfpu::LREG11, p_sfpu::LREG7, p_sfpu::LREG1, p_sfpu::LREG1, 0);
    TTI_SFPMAD(p_sfpu::LREG11, p_sfpu::LREG7, p_sfpu::LREG2, p_sfpu::LREG2, 0);
    TTI_SFPMAD(p_sfpu::LREG11, p_sfpu::LREG7, p_sfpu::LREG3, p_sfpu::LREG3, 0);
    _two_pass_accumulate_m2_dual_block_();
}

inline void accumulate_width_shard_m2() {
    accumulate_width_shard_block<0, 0>();
    accumulate_width_shard_block<0, 1>();
    accumulate_width_shard_block<0, 2>();
    accumulate_width_shard_block<0, 3>();
    accumulate_width_shard_block<1, 0>();
    accumulate_width_shard_block<1, 1>();
    accumulate_width_shard_block<1, 2>();
    accumulate_width_shard_block<1, 3>();
}
}  // namespace ckernel::sfpu
#endif

// Each of the two FP32 accumulation chains sees at most 128 samples before
// folding. This bounds rounding both when summing shifts from an outlying
// anchor and when adding small squared residuals after a large one.
constexpr uint32_t width_block_tiles = 8;

template <TwoPassAccumulation phase, uint32_t tiles>
inline void accumulate_width_shard(DataflowBuffer& input) {
    for (uint32_t begin = 0; begin < tiles; begin += width_block_tiles) {
        const uint32_t end = std::min(begin + width_block_tiles, tiles);
        for (uint32_t t = begin; t < end; ++t) {
            if constexpr (phase == TwoPassAccumulation::ShiftedSum) {
                input.wait_front(t + 2);
            }
            transpose_tile(dfb::in, t + 1, 0);
            if constexpr (phase == TwoPassAccumulation::ShiftedSum) {
                two_pass_stats_update_shifted_rows<phase>(0, 0, 32);
            } else {
                MATH((_llk_math_welfords_sfpu_params_(sfpu::accumulate_width_shard_m2, 0)));
            }
        }
        if constexpr (tiles > width_block_tiles) {
            // The anchor is live in the SFPU, so DST tile 1 is free for the running total.
            MATH((
                _llk_math_welfords_sfpu_params_(sfpu::_two_pass_fold_accumulator_block_, 1, begin == 0, end == tiles)));
        }
    }
}

void kernel_main() {
    constexpr uint32_t tiles = get_arg(args::tiles);
    constexpr uint32_t count = tiles * 32;
    constexpr uint32_t shards = get_arg(args::shards);
    DataflowBuffer input(dfb::in), partial(dfb::partial), gathered(dfb::gathered), output(dfb::out);
    compute_kernel_hw_startup(dfb::in, dfb::partial);
    transpose_init(dfb::in);
    tile_regs_acquire();
    two_pass_stats_init_shifted();
    input.wait_front(1);
    transpose_tile(dfb::in, 0, 1);
    two_pass_stats_update_shifted_rows<TwoPassAccumulation::ShiftedSum, TwoPassAnchor::Initialise>(1, 0, 1);
    accumulate_width_shard<TwoPassAccumulation::ShiftedSum, tiles>(input);
    MATH((
        _llk_math_welfords_sfpu_params_(sfpu::finish_width_shard_mean, 1, __builtin_bit_cast(uint32_t, 1.0f / count))));
    accumulate_width_shard<TwoPassAccumulation::CentredM2, tiles>(input);
    input.pop_front(tiles + 1);
    two_pass_stats_save_state<(tiles <= width_block_tiles)>(0);
    tile_regs_commit();
    partial.reserve_back(2);
    tile_regs_wait();
    pack_block(0, dfb::partial, 2);
    tile_regs_release();
    partial.push_back(2);
    if (!get_arg(args::is_root)) {
        return;
    }

    // Merge the per-row (mean offset, M2) vectors with the parallel Welford cross term.
    gathered.wait_front(2 * shards);
    reconfig_data_format_srca(dfb::gathered);
    copy_init(dfb::gathered);
    tile_regs_acquire();
    copy_tile(dfb::gathered, 0, 0);
    copy_tile(dfb::gathered, 1, 1);
#pragma GCC unroll 8
    for (uint32_t i = 1; i < shards; ++i) {
        copy_tile(dfb::gathered, 2 * i, 2);
        copy_tile(dfb::gathered, 2 * i + 1, 3);
        welford_restore_state(2);
        two_pass_stats_combine_block<false>(
            0, __builtin_bit_cast(uint32_t, 1.0f / ((i + 1) * count)), __builtin_bit_cast(uint32_t, float(count)));
    }
    gathered.pop_front(2 * shards);
    // Re-acquire a clean destination section for the sparse result row.
    tile_regs_commit();
    tile_regs_wait();
    tile_regs_release();
    tile_regs_acquire();
    two_pass_stats_finalize_to_row<false, false>(0, get_arg(args::inv_divisor));
    transpose_dest_init<DST_ACCUM_MODE>();
    transpose_dest<DST_ACCUM_MODE>(1);
    if constexpr (get_arg(args::is_std)) {
        sqrt_tile_init();
        sqrt_tile(1);
    }
    const auto scale = get_arg(args::post_mul_scaler_bits);
    if (scale != k_identity_scaler_bits) {
        binop_with_scalar_tile_init();
        mul_unary_tile(1, scale);
    }
    tile_regs_commit();
    output.reserve_back(1);
    tile_regs_wait();
    pack_reconfig_data_format(dfb::out);
    pack_tile(1, dfb::out);
    tile_regs_release();
    output.push_back(1);
}
