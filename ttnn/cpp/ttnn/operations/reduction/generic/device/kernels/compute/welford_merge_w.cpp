// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

// Welford W-reduction, merge half of the wide-tensor path (see WelfordStage::WideMerge).
//
// Each work unit is one row of tiles. Its input is `num_leaves` triples of FP32 tiles written by the leaf program of
// welford_reduce_w.cpp: mean_hi, population variance and mean_lo of one leaf, one value per row of the tile in
// column 0, all leaves of equal size. A leaf's mean is mean_hi + mean_lo, a pair of FP32 numbers, so that two leaves'
// means can be compared to far better than FP32 when the mean dwarfs the spread.
//
// Leaves are merged in index order with Chan's parallel formula. With H = mean_hi of leaf 0 fixed and L the running
// mean_lo (so the running mean is H + L), merging leaf i, w = 1 / (i + 1):
//
//     d = (hi_i - H) + (lo_i - L)             the difference of the two means, from exact differences
//     L += w * d
//     var = (1 - w) * var + w * var_i + w * (1 - w) * d^2
//
// The weights depend on the leaf index only, so the order, and with it every rounding step, is fixed by the number
// of leaves alone: it does not depend on how many cores ran the leaf program or this one. Every term of the variance
// update is non-negative, so nothing cancels. The result is then scaled by n_total / (n_total - 1) when Bessel's
// correction is on, square-rooted for std, and multiplied by the user scalar, all in FP32 DEST.

#include <cstdint>

#include "api/compute/eltwise_binary_sfpu.h"
#include "api/compute/eltwise_unary/binop_with_scalar.h"
#include "api/compute/eltwise_unary/sqrt.h"
#include "api/compute/tile_move_copy.h"
#include "api/compute/compute_kernel_hw_startup.h"
#include "api/dataflow/dataflow_buffer.h"
#include "experimental/kernel_args.h"
#include "ttnn/cpp/ttnn/operations/reduction/generic/device/kernels/compute/reduce_compute_common.hpp"

namespace {

// Bit pattern of a float computed at compile time.
constexpr uint32_t float_bits(float value) { return __builtin_bit_cast(uint32_t, value); }

// Chan weights of the merge of leaf i into the leaves before it, as FP32 bit patterns for mul_unary_tile.
struct MergeWeights {
    uint32_t w;            // 1 / (i + 1)
    uint32_t one_minus_w;  // 1 - w
    uint32_t cross;        // w * (1 - w)
};

// The weights depend on the leaf index only, never on core counts or timing.
inline MergeWeights merge_weights(uint32_t i) {
    const float w = 1.0f / static_cast<float>(i + 1);
    return {float_bits(w), float_bits(1.0f - w), float_bits(w * (1.0f - w))};
}

}  // namespace

void kernel_main() {
    // Number of rows of tiles (N * C * Ht) this core merges.
    const uint32_t num_rows = get_arg(args::NCHt);

    constexpr auto num_leaves = get_arg(args::num_leaves);
    constexpr bool is_std = get_arg(args::is_std) != 0;
    // Packed fp32 n_total / (n_total - 1) for Bessel's correction, or 1.0f.
    constexpr auto variance_scale_bits = get_arg(args::variance_scale_bits);
    // Packed fp32 user scalar, applied to the result (scalar^2 for var, |scalar| for std).
    const auto post_mul_scaler_bits = get_arg(args::post_mul_scaler_bits);
    const bool apply_post_mul = post_mul_scaler_bits != k_identity_scaler_bits;

    static_assert(num_leaves >= 2, "A merge needs at least two leaves");

    DataflowBuffer dfb_in(dfb::in);
    DataflowBuffer dfb_out(dfb::out);

    // Needs the full FP32 DEST (8 tiles): the program factory turns off DEST double buffering.
    constexpr uint32_t hi_dst = 0;        // H, mean_hi of the first leaf
    constexpr uint32_t var_dst = 1;       // running population variance
    constexpr uint32_t lo_dst = 2;        // L, running mean_lo
    constexpr uint32_t leaf_hi_dst = 3;   // then d
    constexpr uint32_t leaf_var_dst = 4;
    constexpr uint32_t leaf_lo_dst = 5;
    constexpr uint32_t cross_dst = 6;     // w * (1 - w) * d^2

    compute_kernel_hw_startup(dfb::in, dfb::out);
    pack_reconfig_data_format(dfb::out);

    for (uint32_t row = 0; row < num_rows; ++row) {
        reconfig_data_format_srca(dfb::in);
        copy_init(dfb::in);
        tile_regs_acquire();

        dfb_in.wait_front(3);
        copy_tile(dfb::in, 0, hi_dst);
        copy_tile(dfb::in, 1, var_dst);
        copy_tile(dfb::in, 2, lo_dst);
        dfb_in.pop_front(3);

        for (uint32_t leaf = 1; leaf < num_leaves; ++leaf) {
            dfb_in.wait_front(3);
            copy_tile(dfb::in, 0, leaf_hi_dst);
            copy_tile(dfb::in, 1, leaf_var_dst);
            copy_tile(dfb::in, 2, leaf_lo_dst);
            dfb_in.pop_front(3);

            const MergeWeights weights = merge_weights(leaf);

            // Only column 0 of the leaf tiles is populated (faces 0 and 2 of the tile), so the merge visits just those
            // faces; the others keep the zeros of the leaf tiles, which keeps the output tile's padding zero.
            constexpr VectorMode column_faces = VectorMode::C;

            // d = (hi_i - H) + (lo_i - L), kept in leaf_hi_dst.
            sub_binary_tile_init();
            sub_binary_tile(leaf_hi_dst, hi_dst, leaf_hi_dst, column_faces);
            sub_binary_tile(leaf_lo_dst, lo_dst, leaf_lo_dst, column_faces);
            add_binary_tile_init();
            add_binary_tile(leaf_hi_dst, leaf_lo_dst, leaf_hi_dst, column_faces);
            // cross = w * (1 - w) * d^2
            mul_binary_tile_init();
            mul_binary_tile(leaf_hi_dst, leaf_hi_dst, cross_dst, column_faces);
            binop_with_scalar_tile_init();
            mul_unary_tile(cross_dst, weights.cross, column_faces);
            // L += w * d
            mul_unary_tile(leaf_hi_dst, weights.w, column_faces);
            add_binary_tile_init();
            add_binary_tile(lo_dst, leaf_hi_dst, lo_dst, column_faces);
            // var = (1 - w) * var + w * leaf_var + cross
            binop_with_scalar_tile_init();
            mul_unary_tile(var_dst, weights.one_minus_w, column_faces);
            mul_unary_tile(leaf_var_dst, weights.w, column_faces);
            add_binary_tile_init();
            add_binary_tile(var_dst, leaf_var_dst, var_dst, column_faces);
            add_binary_tile(var_dst, cross_dst, var_dst, column_faces);
        }

        if constexpr (variance_scale_bits != k_identity_scaler_bits) {
            binop_with_scalar_tile_init();
            mul_unary_tile(var_dst, variance_scale_bits);
        }
        if constexpr (is_std) {
            sqrt_tile_init();
            sqrt_tile(var_dst);
        }
        if (apply_post_mul) {
            binop_with_scalar_tile_init();
            mul_unary_tile(var_dst, post_mul_scaler_bits);
        }
        tile_regs_commit();

        dfb_out.reserve_back(1);
        tile_regs_wait();
        pack_tile(var_dst, dfb::out);
        tile_regs_release();
        dfb_out.push_back(1);
    }
}
