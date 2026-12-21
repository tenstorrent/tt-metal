// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0
#pragma once
// Each token is a column. Four sorted groups of 32 expert sigmoid keys
// arrive at the owner in CB 5. This synthetic experiment uses zero gate bias.
#ifdef TRISC_UNPACK
namespace lingbot {
inline uint32_t face_offset(uint32_t row, uint32_t column) {
    return ((row >> 4) * 2 + (column >> 4)) * 256 + (row & 15) * 16 + (column & 15);
}

inline uint32_t ordered(uint32_t raw) { return raw ^ ((raw >> 31) ? 0xffffffffu : 0x80000000u); }

// Undo the ordering and drop the ID bits. Q23 with saturation outside [-64,64].
inline int32_t fixed(uint32_t key) {
    const uint32_t bits = key ^ ((key >> 31) ? 0x80000000u : 0xffffffffu);
    const int shift = int((bits >> 23) & 255u) - 127;
    const uint32_t m = ((bits & 0x7fff00u) | 0x800000u);
    const int32_t x = shift >= 6 ? 1u << 29 : shift >= 0 ? m << shift : shift <= -24 ? 0 : m >> -shift;
    return (bits >> 31) ? -x : x;
}

// SFPU sorts each pair of groups in alternating directions.
inline uint32_t index_of(uint32_t g, uint32_t rank, uint32_t col) {
    return g * 1024 + face_offset((g & 1) ? 31 - rank : rank, col);
}

inline void select(volatile uint32_t* keys) {
    for (uint32_t col = 0; col < 32; ++col) {
        int32_t best = -0x7fffffff, second = best;
        uint32_t first_group = 4, second_group = 4;
        for (uint32_t g = 0; g < 4; ++g) {
            const uint32_t a = ordered(keys[index_of(g, 0, col)]);
            const uint32_t b = ordered(keys[index_of(g, 1, col)]);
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
        // Merge the two selected lists. Stage before storing in case group 0 won.
        uint32_t out[8], i = 0, j = 0;
        uint32_t a = keys[index_of(first_group, i, col)], b = keys[index_of(second_group, j, col)];
        for (uint32_t k = 0; k < 8; ++k) {
            if (ordered(a) > ordered(b)) {
                out[k] = a;
                a = keys[index_of(first_group, ++i, col)];
            } else {
                out[k] = b;
                b = keys[index_of(second_group, ++j, col)];
            }
        }
        for (uint32_t k = 0; k < 8; ++k) {
            keys[face_offset(k, col)] = out[k];
        }
    }
}
}  // namespace lingbot
#endif
