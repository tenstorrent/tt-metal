// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#pragma once

// The router scores' SFPU routines (compute_moe_router_scores.cpp, compute_moe_router_fused.cpp; the method:
// moe_router_split.hpp).

#include "moe_router_split.hpp"

#ifdef TRISC_MATH
#include "sfpi.h"
namespace ckernel::sfpu {

// slot 0 = max(|slot 0|, |slot 1|) (32 rows of 32 lanes per fp32 tile)
inline void moe_router_absmax() {
#pragma GCC unroll 4
    for (int p = 0; p < 32; ++p) {
        sfpi::vFloat a = sfpi::abs(sfpi::vFloat(sfpi::dst_reg[0]));
        const sfpi::vFloat b = sfpi::abs(sfpi::vFloat(sfpi::dst_reg[32]));
        v_if(b > a) { a = b; }
        v_endif;
        sfpi::dst_reg[0] = a;
        sfpi::dst_reg++;
    }
}

// slot 0: the row max of |x| -> K_0 (its exponent bits times 1.5 * 2^(25 - kXBits))
inline void moe_router_k0() {
    const sfpi::vFloat scale = 1.5f * float(1u << (25 - moe_router::kXBits));
#pragma GCC unroll 4
    for (int p = 0; p < 32; ++p) {
        const sfpi::vInt bits = sfpi::as<sfpi::vInt>(sfpi::vFloat(sfpi::dst_reg[0])) & 0x7F800000;
        sfpi::dst_reg[0] = sfpi::as<sfpi::vFloat>(bits) * scale;
        sfpi::dst_reg++;
    }
}

// slot 0 = x, slot 1 = K_0: slots 2 + i = piece i
inline void moe_router_split() {
    const sfpi::vFloat step = 1.0f / float(1u << moe_router::kXBits);
#pragma GCC unroll 2
    for (int p = 0; p < 32; ++p) {
        sfpi::vFloat r = sfpi::dst_reg[p];
        sfpi::vFloat k = sfpi::dst_reg[32 + p];
#pragma GCC unroll 8
        for (uint32_t i = 0; i < moe_router::kXPieces; ++i) {
            const sfpi::vFloat q = (r + k) - k;
            sfpi::dst_reg[(2 + i) * 32 + p] = q;
            if (i + 1 < moe_router::kXPieces) {
                r = r - q;
                k = k * step;
            }
        }
    }
}

// slot 0 = the lanewise max over slots 0 .. N - 1 (fp32 bits in the sign-magnitude total order of SFPSWAP: -NaN <
// -Inf < ... < -0 < +0 < ... < +NaN, the order of moe_fused_select::order_key); values move unchanged
template <uint32_t N>
inline void moe_router_group_max() {
#pragma GCC unroll 2
    for (int p = 0; p < 32; ++p) {
        sfpi::vFloat a = sfpi::dst_reg[p];
#pragma GCC unroll 8
        for (uint32_t t = 1; t < N; ++t) {
            a = sfpi::max(a, sfpi::vFloat(sfpi::dst_reg[t * 32 + p]));
        }
        sfpi::dst_reg[p] = a;
    }
}

}  // namespace ckernel::sfpu
#endif
