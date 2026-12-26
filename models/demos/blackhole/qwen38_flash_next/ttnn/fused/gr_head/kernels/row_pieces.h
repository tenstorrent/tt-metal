// SPDX-FileCopyrightText: Copyright (c) 2026 Tenstorrent AI ULC
// SPDX-License-Identifier: Apache-2.0
//
// Row 0 of a tile as one piece: the face-0 and face-1 row-0 halves (2 x half_row_bytes: 32 B bf16, 64 B fp32), stored
// back to back.  ship_row_pieces sends row 0 of `tiles` consecutive tiles of a CB to another core's L1 (one piece per
// tile at dst + i * stride) and raises that core's semaphore once; place_row_piece writes one piece back into row 0 of
// a tile (the other rows are left as they are: every consumer is row-wise and reads row 0 only).

#pragma once

#include "api/dataflow/dataflow_api.h"

template <uint32_t half_row_bytes, uint32_t face_bytes>
FORCE_INLINE void ship_row_pieces(
    uint32_t src, uint32_t tile_bytes, uint32_t tiles, uint32_t x, uint32_t y, uint32_t dst, uint32_t stride) {
    for (uint32_t i = 0; i < tiles; ++i) {
        const uint32_t s = src + i * tile_bytes;
        const uint64_t d = get_noc_addr(x, y, dst + i * stride);
        noc_async_write(s, d, half_row_bytes);
        noc_async_write(s + face_bytes, d + half_row_bytes, half_row_bytes);
    }
}

template <uint32_t half_row_bytes, uint32_t face_bytes>
FORCE_INLINE void place_row_piece(uint32_t piece, uint32_t tile) {
    noc_async_write(piece, get_noc_addr(my_x[0], my_y[0], tile), half_row_bytes);
    noc_async_write(piece + half_row_bytes, get_noc_addr(my_x[0], my_y[0], tile + face_bytes), half_row_bytes);
}
