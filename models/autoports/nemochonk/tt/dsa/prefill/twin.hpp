// SPDX-License-Identifier: Apache-2.0
#pragma once

// One DST traversal processes two adjacent key pages in parallel. Slot
// two has the mix coefficients in its left faces and the threshold and
// mask basis in its right faces. All three full tiles are still local.
namespace pf::twin {
using namespace sfpi;
template <uint32_t Shift>
ALWI void merge(vFloat& a, vFloat& b) {
    auto x = a, y = b;
#pragma GCC unroll 4
    for (uint32_t s = 0; s < Shift; ++s) {
        x = subvec_shflror1(x);
        y = subvec_shflror1(y);
    }
    a = a + x;
    b = b + y;
}

inline void scores() {
    static_assert(QUERIES == PITCH && PITCH == 8);
#pragma GCC unroll 4
    for (uint32_t r = 0; r < 4; ++r) {
        vFloat w = dst_reg[64];
        auto a = max(vFloat(dst_reg[0]), 0.0f);
        auto b = max(vFloat(dst_reg[8]), 0.0f);
        auto c = max(vFloat(dst_reg[32]), 0.0f);
        auto d = max(vFloat(dst_reg[40]), 0.0f);
        a = a * w;
        b = b * w;
        c = c * w;
        d = d * w;
#pragma GCC unroll 3
        for (uint32_t h = 1; h < 4; ++h) {
            auto k = (h & 1) * 4 + (h >> 1) * 16;
            w = dst_reg[k + 64];
            auto xa = max(vFloat(dst_reg[k]), 0.0f);
            auto xb = max(vFloat(dst_reg[k + 8]), 0.0f);
            a = xa * w + a;
            b = xb * w + b;
            auto xc = max(vFloat(dst_reg[k + 32]), 0.0f);
            auto xd = max(vFloat(dst_reg[k + 40]), 0.0f);
            c = xc * w + c;
            d = xd * w + d;
        }
        dst_reg[0] = a;
        dst_reg[8] = b;
        dst_reg[32] = c;
        dst_reg[40] = d;
        const vFloat lower = dst_reg[72];
        vFloat x = dst_reg[76], y = dst_reg[88];
        auto i = x, j = y;
        v_if(a < lower) { x = 0.0f; }
        v_endif;
        v_if(b < lower) { y = 0.0f; }
        v_endif;
        auto p = x + y;
        v_if(c < lower) { i = 0.0f; }
        v_endif;
        v_if(d < lower) { j = 0.0f; }
        v_endif;
        auto q = i + j;
        merge<1>(p, q);
        merge<2>(p, q);
        merge<4>(p, q);
        dst_reg[4] = p + 8388608.0f;
        dst_reg[36] = q + 8388608.0f;
        dst_reg++;
    }
}
}  // namespace pf::twin
