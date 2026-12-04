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
// other lanes the same sum in other orders. Called once under VectorMode::None, DEST based at the tile. The band is a
// template argument, so the loads and the store are encoded at compile time.
template <bool APPROXIMATION_MODE, bool is_fp32_dest_acc_en, std::uint32_t BAND>
inline void calculate_row_sum_band() {
    constexpr std::uint32_t v0 = (BAND / 4) * 16 + 2 * (BAND % 4);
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

// The body of sfpu_row_sum_band_pair: two bands, each summed as calculate_row_sum_band sums it, in the same order, so
// each band's bits are the single form's. The two chains are interleaved: the work of one fills the cycles the other
// waits for an add. The cycle after a rotation takes no other instruction, so those waits stay. The operands are read
// inline to keep four registers live per stage, which leaves room for the second chain.
template <bool APPROXIMATION_MODE, bool is_fp32_dest_acc_en, std::uint32_t BAND_A, std::uint32_t BAND_B>
inline void calculate_row_sum_band_pair() {
    constexpr std::uint32_t va = (BAND_A / 4) * 16 + 2 * (BAND_A % 4);
    constexpr std::uint32_t vb = (BAND_B / 4) * 16 + 2 * (BAND_B % 4);
    sfpi::vFloat a = (sfpi::vFloat(sfpi::dst_reg[va]) + sfpi::vFloat(sfpi::dst_reg[va + 1])) +
                     (sfpi::vFloat(sfpi::dst_reg[va + 8]) + sfpi::vFloat(sfpi::dst_reg[va + 9]));
    sfpi::vFloat b = (sfpi::vFloat(sfpi::dst_reg[vb]) + sfpi::vFloat(sfpi::dst_reg[vb + 1])) +
                     (sfpi::vFloat(sfpi::dst_reg[vb + 8]) + sfpi::vFloat(sfpi::dst_reg[vb + 9]));
    // rotation by 1
    a = a + sfpi::subvec_shflror1(a);
    b = b + sfpi::subvec_shflror1(b);
    // rotation by 2
    sfpi::vFloat ta = sfpi::subvec_shflror1(a);
    sfpi::vFloat tb = sfpi::subvec_shflror1(b);
    ta = sfpi::subvec_shflror1(ta);
    tb = sfpi::subvec_shflror1(tb);
    a = a + ta;
    b = b + tb;
    // rotation by 4
    ta = sfpi::subvec_shflror1(a);
    tb = sfpi::subvec_shflror1(b);
    ta = sfpi::subvec_shflror1(ta);
    tb = sfpi::subvec_shflror1(tb);
    ta = sfpi::subvec_shflror1(ta);
    tb = sfpi::subvec_shflror1(tb);
    ta = sfpi::subvec_shflror1(ta);
    tb = sfpi::subvec_shflror1(tb);
    sfpi::dst_reg[va] = a + ta;
    sfpi::dst_reg[vb] = b + tb;
}

}  // namespace sfpu
}  // namespace ckernel
