// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <cstdint>

// The grouped dynamic conv's constant 0/1 tiles, one 32x32 bf16 tile per entry. The reader builds them in L1 from the
// op's compile-time args (K = kernel size, G = group size with 32 % G == 0, and the block size); the compute kernel
// indexes them through this layout.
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

// d base_kernel's work units: each channel tile's rows are split into `row_splits` runs of `rows_per_split(...)` row
// tiles (the last may be shorter), and each run gives one fp32 partial that the host sums. Unit u is split
// u % row_splits of channel tile u / row_splits: a channel tile's splits are consecutive, so the cores start on
// different channel tiles and their reads spread over the DRAM banks.
constexpr uint32_t rows_per_split(uint32_t row_tiles, uint32_t row_splits) {
    return (row_tiles + row_splits - 1U) / row_splits;
}

}  // namespace ttml::metal::ops::grouped_dynamic_conv
