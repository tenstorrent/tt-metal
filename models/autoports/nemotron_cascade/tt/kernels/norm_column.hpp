// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0
#pragma once
// Only column zero participates in the next row operation. Retain
// full precision, moving a contiguous vector per tile.
inline void norm_column(uint32_t tile, uint32_t flat, bool sending) {
    auto* src = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(tile);
    auto* vec = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(flat);
    for (uint32_t half = 0; half < 2; ++half) {
#pragma GCC unroll 8
        for (uint32_t i = 0; i < 16; ++i) {
            const uint32_t r = half * 16 + i;
            const uint32_t col = half * 512 + i * 16;
            if (sending) {
                vec[r] = src[col];
            } else {
                src[col] = vec[r];
            }
        }
    }
}
