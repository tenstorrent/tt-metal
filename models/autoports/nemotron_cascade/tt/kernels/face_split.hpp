// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0
#pragma once

#if defined(FACE_SPLIT_BITS) && defined(TRISC_MATH)
namespace ckernel::sfpu {

inline sfpi::vFloat split_maximum(sfpi::vFloat peak) {
    peak = sfpi::max(peak, sfpi::vFloat(sfpi::subvec_shflror1(peak)));
    peak = sfpi::max(peak, sfpi::vFloat(sfpi::subvec_shflror1(sfpi::subvec_shflror1(peak))));
    peak = sfpi::max(
        peak,
        sfpi::vFloat(sfpi::subvec_shflror1(sfpi::subvec_shflror1(sfpi::subvec_shflror1(sfpi::subvec_shflror1(peak))))));
    return peak;
}

// HiFi4 aligns product significands in a group of K lanes. Preserve
// large inputs on a grid shared by the group and keep the residual in
// a second BF16 tile. The residual has a smaller alignment exponent.
template <int bands, int fraction = FACE_SPLIT_BITS, int low_tiles = 1>
inline void split_face_row() {
    static_assert(bands % 2 == 0);
    static_assert(low_tiles == 1 || low_tiles == 4);
    static_assert(fraction >= 1 && fraction <= 6);
#pragma GCC unroll 2
    for (int i = 0; i < bands; i += 2) {
        const sfpi::vFloat a = sfpi::dst_reg[0];
        const sfpi::vFloat b = sfpi::dst_reg[1];
        // Four independent 16-channel rows. Merge even and odd
        // lanes then perform the subvector maximum butterfly.
        sfpi::vFloat peak = sfpi::max(sfpi::abs(a), sfpi::abs(b));
#if defined(FACE_SPLIT_K) && FACE_SPLIT_K == 8
        // TileId equals twice the lane index on Blackhole. Each lane
        // represents two adjacent channels. Keep each half separately
        // through the shuffles so neither half contributes to the other.
        const sfpi::vInt half = sfpi::vConstTileId & 8;
        sfpi::vFloat other = peak;
        v_if(half != 0) { peak = 0.0f; }
        v_else { other = 0.0f; }
        v_endif;
        peak = split_maximum(peak);
        other = split_maximum(other);
        v_if(half != 0) { peak = other; }
        v_endif;
#else
        peak = split_maximum(peak);
#endif
        // A binary32 add with this offset rounds to the nearest
        // 2^(peak_exponent - FACE_SPLIT_BITS) on both sides of zero.
        const sfpi::vFloat offset = sfpi::addexp(sfpi::copyexp(sfpi::vFloat(1.5f), peak), 23 - fraction);
        sfpi::vFloat p = (a + offset) - offset;
        sfpi::vFloat q = (b + offset) - offset;
#if defined(SCAN_CLIP) || defined(GQA_CLIP)
        // A pair of five-bit grids fits the ten aligned product bits
        // provided neither term rounds up across an exponent boundary.
        // Limit only the high part, then form the low residual as usual.
        if constexpr (fraction == 5) {
            const sfpi::vFloat limit = sfpi::copyexp(sfpi::vFloat(1.96875f), peak);
            p = sfpi::min(limit, sfpi::max(-limit, p));
            q = sfpi::min(limit, sfpi::max(-limit, q));
        }
#endif
#ifdef CLIP_DENSE
        if constexpr (fraction == 6) {
            const sfpi::vFloat limit = sfpi::copyexp(sfpi::vFloat(1.984375f), peak);
            p = sfpi::min(limit, sfpi::max(-limit, p));
            q = sfpi::min(limit, sfpi::max(-limit, q));
        }
#endif
        sfpi::dst_reg[0] = p;
        sfpi::dst_reg[1] = q;
        sfpi::dst_reg[32 * low_tiles] = a - p;
        sfpi::dst_reg[32 * low_tiles + 1] = b - q;
        sfpi::dst_reg++;
        sfpi::dst_reg++;
    }
}
}  // namespace ckernel::sfpu
#endif
