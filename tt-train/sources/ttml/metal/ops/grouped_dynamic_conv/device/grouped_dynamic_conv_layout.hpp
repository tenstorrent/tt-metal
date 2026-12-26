// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <cstdint>

// Tile layout of the grouped dynamic conv's constants tensor ([1, 1, 32 * count, 32], one 32x32 tile per entry), shared
// by the host (which builds it) and the kernels (which index it). K = kernel size, G = group size (32 % G == 0).
//   shift_down(o), o in [1, K): S with S[i, i - o] = 1 when row i is at least o rows into its block; S @ x shifts the
//                               rows of x down by o inside each block.
//   shift_up(o),   o in [1, K): the transpose of shift_down(o).
//   expand(j),     j in [0, G): E with E[g, ch] = 1 when channel 32 j + ch lies in group g of its 32-group tile;
//                               d @ E spreads each group's value over the group's channels of channel tile j (mod G).
//   select_row(o), o in [0, K): A with A[i, o] = 1; A @ base gives every row base's row o.
//   sum_into_row(o), o in [0, K): R with R[o, i] = 1; R @ p puts p's column sums in row o.
namespace ttml::metal::ops::grouped_dynamic_conv {

struct ConstantsLayout {
    uint32_t kernel_size;
    uint32_t group_size;

    constexpr uint32_t shift_down(uint32_t o) const {
        return o - 1U;
    }
    constexpr uint32_t shift_up(uint32_t o) const {
        return (kernel_size - 1U) + o - 1U;
    }
    constexpr uint32_t expand(uint32_t j) const {
        return 2U * (kernel_size - 1U) + j;
    }
    constexpr uint32_t select_row(uint32_t o) const {
        return 2U * (kernel_size - 1U) + group_size + o;
    }
    constexpr uint32_t sum_into_row(uint32_t o) const {
        return 2U * (kernel_size - 1U) + group_size + kernel_size + o;
    }
    constexpr uint32_t count() const {
        return 2U * (kernel_size - 1U) + group_size + 2U * kernel_size;
    }
};

}  // namespace ttml::metal::ops::grouped_dynamic_conv
