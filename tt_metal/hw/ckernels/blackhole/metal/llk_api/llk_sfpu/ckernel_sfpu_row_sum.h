// SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
//
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <cstdint>

#include "ckernel.h"
#include "ckernel_defs.h"
#include "sfpi.h"

namespace ckernel {
namespace sfpu {

// The body of sfpu_row_sum_band (api/compute/sfpu_row_sum.h). DEST geometry as in ckernel_sfpu_copy_dest_rows.h: band
// b's four vectors are 2 * (b % 4) and the next in the left face and the same pair in the right face, 8 vectors on, 16
// vectors in for the lower half; lane 8j + k holds row 4b + j, column 2k (even vector) or 2k + 1 (odd vector), so the
// row's 8 lanes are one lane group. The four vectors are added lane-wise, then each lane group by rotations of 1, 2
// and 4, and the result goes back to the band's first vector: lane 0 of a group (column 0) holds the row's sum, the
// other lanes the same sum in other orders. Called once under VectorMode::None, DEST based at the tile.
template <bool APPROXIMATION_MODE, bool is_fp32_dest_acc_en>
inline void calculate_row_sum_band(std::uint32_t band) {
    const std::uint32_t v0 = (band / 4) * 16 + 2 * (band % 4);
    const sfpi::vFloat a0 = sfpi::dst_reg[v0];
    const sfpi::vFloat a1 = sfpi::dst_reg[v0 + 1];
    const sfpi::vFloat a2 = sfpi::dst_reg[v0 + 8];
    const sfpi::vFloat a3 = sfpi::dst_reg[v0 + 9];
    sfpi::vFloat v = (a0 + a1) + (a2 + a3);
    v = v + sfpi::subvec_shflror1(v);
    sfpi::vFloat t = sfpi::subvec_shflror1(v);
    t = sfpi::subvec_shflror1(t);
    v = v + t;
    t = sfpi::subvec_shflror1(v);
    t = sfpi::subvec_shflror1(t);
    t = sfpi::subvec_shflror1(t);
    t = sfpi::subvec_shflror1(t);
    sfpi::dst_reg[v0] = v + t;
}

}  // namespace sfpu
}  // namespace ckernel
