// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0
#pragma once
// A four-row stripe uses two vectors, even and odd columns. Keep
// the original index order on every lane. The first 128 packed bytes
// then contain the 32 independent sums for this row group.
template <int groups>
inline void cascade_prompt_stripes() {
    sfpi::vFloat even = sfpi::dst_reg[0];
    sfpi::vFloat odd = sfpi::dst_reg[1];
#pragma GCC unroll 11
    for (int k = 1; k < groups; ++k) {
        even += sfpi::dst_reg[2 * k];
        odd += sfpi::dst_reg[2 * k + 1];
    }
    sfpi::dst_reg[0] = even;
    sfpi::dst_reg[1] = odd;
}
