// SPDX-FileCopyrightText: Copyright (c) 2026 Tenstorrent AI ULC
// SPDX-License-Identifier: Apache-2.0
//
// Row helpers of the GR read (QWEN38_GR_ROW0): at B = 1 only row 0 of each 32 x 32 tile carries data, i.e. two
// pieces of tile_bytes / 64 bytes, row 0 of faces 0 and 1; the MTP verify's GR_ROWS valid rows (<= 16) are two pieces
// of GR_ROWS rows each. Inside the read the other rows hold whatever the CBs and buffers held (every op is
// row-independent); the read's outputs leave with the rows past the valid ones zeroed.

#pragma once

#include "api/dataflow/dataflow_api.h"
#include "api/debug/assert.h"

#ifndef GR_ROWS
#define GR_ROWS 1
#endif

namespace gr_rows {

constexpr uint32_t valid_rows = GR_ROWS;
static_assert(valid_rows >= 1 && valid_rows <= 16, "the valid rows sit in faces 0 and 1");

// bf16 and fp32 tiles only (a block-float tile keeps its exponents first: other offsets)
FORCE_INLINE uint32_t face_bytes(uint32_t tile_bytes) {
    ASSERT(tile_bytes == 2048 || tile_bytes == 4096);
    return tile_bytes / 4;
}
// the valid rows of one face: valid_rows rows of tile_bytes / 64 bytes
FORCE_INLINE uint32_t row_bytes(uint32_t tile_bytes) {
    ASSERT(tile_bytes == 2048 || tile_bytes == 4096);
    return valid_rows * (tile_bytes / 64);
}

// Reads (from the core's zero region) that clear the rows past the valid ones of the tile at local `tile`; the caller
// barriers reads.
FORCE_INLINE void zero_pad_rows(uint32_t tile, uint32_t tile_bytes) {
    const uint64_t zeros = get_noc_addr(MEM_ZEROS_BASE);
    const uint32_t face = face_bytes(tile_bytes);
    const uint32_t row = row_bytes(tile_bytes);
    auto clear = [&](uint32_t addr, uint32_t bytes) {
        for (uint32_t done = 0; done < bytes; done += MEM_ZEROS_SIZE) {
            noc_async_read(zeros, addr + done, bytes - done < MEM_ZEROS_SIZE ? bytes - done : MEM_ZEROS_SIZE);
        }
    };
    clear(tile + row, face - row);
    clear(tile + face + row, face - row);
    clear(tile + 2 * face, 2 * face);
}

// The valid rows of `tiles` tiles at local `tiles_addr` as a packed row at local `row_addr` (2 pieces per tile), and
// back.
FORCE_INLINE void compact(uint32_t tiles_addr, uint32_t row_addr, uint32_t tiles, uint32_t tile_bytes) {
    const uint32_t face = face_bytes(tile_bytes) / 4;
    const uint32_t words = row_bytes(tile_bytes) / 4;
    volatile tt_l1_ptr uint32_t* src = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(tiles_addr);
    volatile tt_l1_ptr uint32_t* dst = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(row_addr);
    for (uint32_t t = 0; t < tiles; ++t, src += tile_bytes / 4, dst += 2 * words) {
        for (uint32_t i = 0; i < words; ++i) {
            dst[i] = src[i];
            dst[words + i] = src[face + i];
        }
    }
}

FORCE_INLINE void scatter(uint32_t row_addr, uint32_t tiles_addr, uint32_t tiles, uint32_t tile_bytes) {
    const uint32_t face = face_bytes(tile_bytes) / 4;
    const uint32_t words = row_bytes(tile_bytes) / 4;
    volatile tt_l1_ptr uint32_t* src = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(row_addr);
    volatile tt_l1_ptr uint32_t* dst = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(tiles_addr);
    for (uint32_t t = 0; t < tiles; ++t, src += 2 * words, dst += tile_bytes / 4) {
        for (uint32_t i = 0; i < words; ++i) {
            dst[i] = src[i];
            dst[face + i] = src[words + i];
        }
    }
}

}  // namespace gr_rows
