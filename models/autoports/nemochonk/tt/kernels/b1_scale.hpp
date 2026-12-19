// SPDX-License-Identifier: Apache-2.0
#pragma once

// One complete BF16 scalar-reduction tile. Four identical faces, the
// first 16 lanes in each set to one. No tests inside the store loops.
inline void fill_b1_scale(volatile tt_l1_ptr uint32_t* dst) {
    for (uint32_t face = 0; face < 4; ++face) {
#pragma GCC unroll 8
        for (uint32_t j = 0; j < 8; ++j) {
            dst[j] = 0x3f803f80;
        }
        for (uint32_t block = 8; block < 128; block += 24) {
#pragma GCC unroll 24
            for (uint32_t j = 0; j < 24; ++j) {
                dst[block + j] = 0;
            }
        }
        dst += 128;
    }
}
