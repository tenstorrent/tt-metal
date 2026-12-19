// SPDX-License-Identifier: Apache-2.0
// The checkpoint config's fp8 indexer inputs (cache.IDX_FP8, tt/mqa/fp8idx.py qdq_rows = reference
// fp8_qdq_groups(x, 128, floor=1e-10)): per group of 128 values, s = 2^ceil(log2(max(amax, 1e-10) / 448)),
// x' = s e4m3(x / s) (RNE, subnormal step 2^-9; |x / s| <= 448 by the choice of s, so no saturation).
// Integer code on fp32 bit patterns (data-movement RISCs; host-tested bit-exact vs torch: tests/host_mqa_fp8.py).
#pragma once

#include <stdint.h>

namespace mqa_fp8 {

constexpr uint32_t F32_1E_10 = 0x2EDBE6FFu;  // fp32(1e-10): the reference's amax floor

// se with s = 2^se from the group's max |x| (fp32 bits, sign clear): amax = m 2^e, amax / 448 = (m / 1.75) 2^(e - 8),
// so ceil(log2(amax / 448)) = e - 8 + (m > 1.75)
inline int32_t scale_exp(uint32_t amax) {
    if (amax < F32_1E_10) {
        amax = F32_1E_10;
    }
    return (int32_t)(amax >> 23) - 135 + ((amax & 0x7FFFFFu) > 0x600000u ? 1 : 0);
}

// one value (fp32 bits) -> s e4m3(x / s) (fp32 bits; 4 significant bits, exact in bf16)
inline uint32_t qdq(uint32_t u, int32_t se) {
    const uint32_t a = u & 0x7FFFFFFFu;
    const int32_t ey = (int32_t)(a >> 23) - 127 - se;  // exponent of y = x / s
    if (ey >= -6) {  // e4m3 normal: 3 mantissa bits, nearest even (a carry moves into the exponent)
        return (u + 0x7FFFFu + ((u >> 20) & 1u)) & 0xFFF00000u;
    }
    // e4m3 subnormal range: multiples of 2^(se - 9); d = bits dropped from the 24-bit significand (zero: d huge)
    const int32_t d = 14 - ey;
    if (d > 24) {
        return u & 0x80000000u;  // below half a step (or zero)
    }
    const uint32_t M = (a & 0x7FFFFFu) | 0x800000u;
    const uint32_t R = (M + (1u << (d - 1)) - 1u + ((M >> d) & 1u)) >> d;  // steps, nearest even; R <= 8
    if (R == 0) {
        return u & 0x80000000u;
    }
    const int32_t p = R >= 8 ? 3 : R >= 4 ? 2 : R >= 2 ? 1 : 0;
    return (u & 0x80000000u) | ((uint32_t)(se - 9 + p + 127) << 23) | ((R << (23 - p)) & 0x7FFFFFu);
}

}  // namespace mqa_fp8
