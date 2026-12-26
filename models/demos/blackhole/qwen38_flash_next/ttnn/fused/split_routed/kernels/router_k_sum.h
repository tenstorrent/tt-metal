// SPDX-FileCopyrightText: Copyright (c) 2026 Tenstorrent AI ULC
// SPDX-License-Identifier: Apache-2.0
//
// Router phase: the K-quarter sum of one fp32 logit tile in the 32-bit dest, by one SFPU pass.
// The helpers write K quarter q's 32 partial logits into row 4q of the tile (rows 0, 4, 8, 12 of faces 0 and 1). In a
// face, vectors 2q and 2q + 1 hold row 4q's columns, so out = ((v0 + v2) + v4) + v6 and ((v1 + v3) + v5) + v7 (K order)
// land in row 0; the other rows of the result are not read. Faces 2 and 3 (rows 16-31) are left alone.

#pragma once

#include <cstdint>

#include "api/compute/compute_kernel_api.h"
#include "api/compute/eltwise_unary/exp.h"
#ifdef TRISC_MATH
#include "llk_math_eltwise_unary_sfpu_init.h"
#endif

#ifdef TRISC_MATH
namespace ckernel {
namespace sfpu {

inline void router_k_sum_face() {
    sfpi::vFloat even = sfpi::dst_reg[0];
    even = even + sfpi::dst_reg[2];
    even = even + sfpi::dst_reg[4];
    even = even + sfpi::dst_reg[6];
    sfpi::vFloat odd = sfpi::dst_reg[1];
    odd = odd + sfpi::dst_reg[3];
    odd = odd + sfpi::dst_reg[5];
    odd = odd + sfpi::dst_reg[7];
    sfpi::dst_reg[0] = even;
    sfpi::dst_reg[1] = odd;
}

inline void router_k_sum_math(std::uint32_t dst_index) {
    _llk_math_eltwise_sfpu_start_(dst_index);
    for (int face = 0; face < 2; face++) {
        router_k_sum_face();
        _llk_math_eltwise_sfpu_inc_dst_face_addr_();
    }
    _llk_math_eltwise_sfpu_done_();
}

}  // namespace sfpu
}  // namespace ckernel
#endif  // TRISC_MATH

ALWI void router_k_sum_init() { MATH((llk_math_eltwise_unary_sfpu_init<SfpuType::unused, DST_ACCUM_MODE>())); }

ALWI void router_k_sum_tile(uint32_t idst) {
    MATH((ckernel::_sfpu_check_<DST_SYNC_MODE>(idst, VectorMode::RC), ckernel::sfpu::router_k_sum_math(idst)));
}
