// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <cstdint>
#include "api/dataflow/dataflow_api.h"

namespace {

// Zero invalid K-padding columns [k_tail, 32) in a standard 32x32 FP32 tile (4 row-major 16x16 faces).
// Used when K lies along tile columns (A with TRANSPOSE_A=0, or B with TRANSPOSE_B=1).
FORCE_INLINE void zero_fp32_tile_col_padding(uint32_t tile_l1_addr, uint32_t k_tail) {
    auto* tile = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(tile_l1_addr);
    if (k_tail < 16u) {
        for (uint32_t row = 0; row < 16u; ++row) {
            const uint32_t row_off = row * 16u;
            for (uint32_t col = k_tail; col < 16u; ++col) {
                tile[row_off + col] = 0u;
                tile[512u + row_off + col] = 0u;
            }
        }
        for (uint32_t idx = 256u; idx < 512u; ++idx) {
            tile[idx] = 0u;
            tile[512u + idx] = 0u;
        }
    } else {
        const uint32_t col_start = k_tail - 16u;
        for (uint32_t row = 0; row < 16u; ++row) {
            const uint32_t row_off = row * 16u;
            for (uint32_t col = col_start; col < 16u; ++col) {
                tile[256u + row_off + col] = 0u;
                tile[768u + row_off + col] = 0u;
            }
        }
    }
}

// Zero invalid K-padding rows [k_tail, 32) in a standard 32x32 FP32 tile (4 row-major 16x16 faces).
// Used when K lies along tile rows (B with TRANSPOSE_B=0, or A with TRANSPOSE_A=1).
FORCE_INLINE void zero_fp32_tile_row_padding(uint32_t tile_l1_addr, uint32_t k_tail) {
    auto* tile = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(tile_l1_addr);
    if (k_tail < 16u) {
        const uint32_t face_start = k_tail * 16u;
        for (uint32_t idx = face_start; idx < 256u; ++idx) {
            tile[idx] = 0u;
            tile[256u + idx] = 0u;
        }
        for (uint32_t idx = 512u; idx < 1024u; ++idx) {
            tile[idx] = 0u;
        }
    } else {
        const uint32_t face_start = (k_tail - 16u) * 16u;
        for (uint32_t idx = face_start; idx < 256u; ++idx) {
            tile[512u + idx] = 0u;
            tile[768u + idx] = 0u;
        }
    }
}

// Zero invalid K-padding lanes [k_tail, 32) so non-zero tile padding cannot inflate
// A's bfp8_b shared exponents, B's Ozaki column scales, or matmul partial sums.
template <bool KAlongCols>
FORCE_INLINE void zero_fp32_tile_k_padding(uint32_t tile_l1_addr, uint32_t k_tail) {
    if constexpr (KAlongCols) {
        zero_fp32_tile_col_padding(tile_l1_addr, k_tail);
    } else {
        zero_fp32_tile_row_padding(tile_l1_addr, k_tail);
    }
}

}  // namespace
