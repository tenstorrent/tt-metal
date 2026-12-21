// SPDX-License-Identifier: Apache-2.0
#pragma once
// Included only by the experimental LingBot JIT overlay. One 32-row tile per group.
// Each column is a token. Use the biased selection keys and leave the independent
// sigmoid scores in cb_logits intact for final normalization.
#ifdef TRISC_UNPACK
namespace lingbot {
inline uint32_t ordered(uint32_t raw) { return raw ^ ((raw >> 31) ? 0xffffffffu : 0x80000000u); }

// Undo the ordering and drop the ID bits. Q23 with saturation outside [-64,64].
inline int32_t fixed(uint32_t key) {
    const uint32_t bits = key ^ ((key >> 31) ? 0x80000000u : 0xffffffffu);
    const int shift = routing_rows::fp32_exponent(bits) - 127;
    const uint32_t m = routing_rows::fp32_mantissa(bits & ~255u);
    const int32_t x = shift >= 6 ? 1u << 29 : shift >= 0 ? m << shift : shift <= -24 ? 0 : m >> -shift;
    return (bits >> 31) ? -x : x;
}

inline void select(volatile uint32_t* keys) {
    for (uint32_t col = 0; col < 32; ++col) {
        int32_t best = -0x7fffffff, second = best;
        uint32_t first_group = 4, second_group = 4;
        for (uint32_t g = 0; g < 4; ++g) {
            uint32_t a = 0, b = 0;
            for (uint32_t row = 0; row < 32; ++row) {
                const uint32_t v = ordered(keys[g * 1024 + routing_rows::face_offset(row, col)]);
                const uint32_t other = v > a ? a : v;
                a = v > a ? v : a;
                b = other > b ? other : b;
            }
            const int32_t score = fixed(a) + fixed(b);
            if (score > best) {
                second = best;
                second_group = first_group;
                best = score;
                first_group = g;
            } else if (score > second) {
                second = score;
                second_group = g;
            }
        }
        for (uint32_t g = 0; g < 4; ++g) {
            if (g == first_group || g == second_group) {
                continue;
            }
            for (uint32_t row = 0; row < 32; ++row) {
                keys[g * 1024 + routing_rows::face_offset(row, col)] = 0xff800000u;
            }
        }
    }
}
}  // namespace lingbot
#endif
