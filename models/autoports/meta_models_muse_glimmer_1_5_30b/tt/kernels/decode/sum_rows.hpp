// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0
// Column 0 of every row of a DEST tile = the fp32 sum of the row, the same order of additions for every row.
#pragma once
#include "api/compute/sfpu_row_sum.h"
ALWI void sum_rows(uint32_t t) {
    sfpu_row_sum_init();
    if constexpr (ROWS <= 4) {
        sfpu_row_sum_band<0>(t);
    } else {
        sfpu_row_sum_band_pair<0, 1>(t);
    }
    if constexpr (ROWS > 8) {
        sfpu_row_sum_band_pair<2, 3>(t);
    }
    if constexpr (ROWS > 16) {
        sfpu_row_sum_band_pair<4, 5>(t);
        sfpu_row_sum_band_pair<6, 7>(t);
    }
}
