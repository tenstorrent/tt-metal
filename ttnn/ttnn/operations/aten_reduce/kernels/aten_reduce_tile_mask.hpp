// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0

// aten_reduce: tile-geometry helpers shared by the reader (mask x's tile padding along a reduced dim) and the writer
// (zero the output's tile padding, assemble output tiles). Dataflow kernels only.
//
// Every fill here is a SELECTION (a store or a NoC copy of zeros), never a multiply: x's tile padding may hold NaN,
// and NaN * 0 = NaN. Every 16-B-aligned span is zeroed by a NoC loopback read from MEM_ZEROS (the DM engine moves
// the bytes, not the RISC); only the < 16 B unaligned head of a cut face row is RISC-stored. The NoC reads join the
// caller's current read transaction id (if any); the caller owns the barrier.

#pragma once

#include <cstdint>
#include <type_traits>

#include "api/dataflow/dataflow_api.h"

namespace aten_reduce_tile {

// A 32x32 tile is 4 faces of 16x16 elements ([rows 0-15 x cols 0-15, rows 0-15 x cols 16-31, rows 16-31 x cols
// 0-15, rows 16-31 x cols 16-31]), row-major inside a face.
constexpr uint32_t TILE_DIM = 32;
constexpr uint32_t FACE_DIM = 16;
constexpr uint32_t FACE_ELEMS = FACE_DIM * FACE_DIM;
constexpr uint32_t TILE_ELEMS = 4 * FACE_ELEMS;

// The element type of an unpadded 32x32 tile page (4 bytes: float32 / int32; 2 bytes: bfloat16).
template <uint32_t page_bytes>
using elem_t = std::conditional_t<page_bytes / TILE_ELEMS == 4, uint32_t, uint16_t>;

// Element offset of (row, col) inside a tile.
FORCE_INLINE uint32_t elem_offset(uint32_t row, uint32_t col) {
    return ((row / FACE_DIM) * 2 + col / FACE_DIM) * FACE_ELEMS + (row % FACE_DIM) * FACE_DIM + col % FACE_DIM;
}

// Zero `bytes` of local L1 at addr (16-B aligned, bytes a multiple of 16) by NoC loopback reads from MEM_ZEROS.
template <uint32_t bytes>
FORCE_INLINE void zero_l1_span(uint32_t addr) {
    static_assert(bytes % NOC_L1_READ_ALIGNMENT_BYTES == 0, "NoC zero fill moves whole 16-B granules");
    if constexpr (bytes > 0) {
        const uint64_t zeros_noc_addr = get_noc_addr(MEM_ZEROS_BASE);
        constexpr uint32_t whole = bytes / MEM_ZEROS_SIZE;
        constexpr uint32_t tail = bytes % MEM_ZEROS_SIZE;
        if constexpr (whole > 0) {
            noc_async_read_one_packet_set_state(zeros_noc_addr, MEM_ZEROS_SIZE);
            for (uint32_t i = 0; i < whole; ++i) {
                noc_async_read_one_packet_with_state(MEM_ZEROS_BASE, addr + i * MEM_ZEROS_SIZE);
            }
        }
        if constexpr (tail > 0) {
            noc_async_read_one_packet_set_state(zeros_noc_addr, tail);
            noc_async_read_one_packet_with_state(MEM_ZEROS_BASE, addr + whole * MEM_ZEROS_SIZE);
        }
    }
}

// Overwrite tile columns [valid_cols, 32) of the tile at tile_addr with the identity (0). Every masked byte that
// starts 16-B aligned is zeroed by a NoC loopback read from MEM_ZEROS (one packet per whole padding face half and
// one per face row of the face pair holding the cut); only the < 16 B unaligned head of each cut row (<= 3 float32
// lanes) is RISC-stored. Measured on (1,2048,33) (W cut 1, every second tile masked): an all-RISC-store mask (480
// stores, ~3.4-4.8 cycles each on NCRISC) cost 1.2-1.7 us per masked tile; the NoC zeros of the two whole faces cost
// ~0.26 us.
template <uint32_t page_bytes, uint32_t valid_cols, uint32_t identity_bits>
FORCE_INLINE void mask_tile_columns(uint32_t tile_addr) {
    using T = elem_t<page_bytes>;
    static_assert(page_bytes == TILE_ELEMS * sizeof(T), "masking expects an unpadded 32x32 tile page");
    static_assert(valid_cols > 0 && valid_cols < TILE_DIM, "only a partial tile is masked");
    // The NoC fill source is MEM_ZEROS. A non-zero identity (max / min / prod) needs an L1 row of identity values
    // as the source instead; the head stores already take any identity.
    static_assert(identity_bits == 0, "NoC fill source is MEM_ZEROS: identity 0 only");
    constexpr uint32_t elem_bytes = sizeof(T);
    constexpr uint32_t face_row_bytes = FACE_DIM * elem_bytes;
    constexpr uint32_t face_bytes = FACE_ELEMS * elem_bytes;
    constexpr uint32_t align = NOC_L1_READ_ALIGNMENT_BYTES;
    static_assert(face_row_bytes % align == 0 && face_bytes % MEM_ZEROS_SIZE == 0, "face geometry vs NoC granules");
    const uint64_t zeros_noc_addr = get_noc_addr(MEM_ZEROS_BASE);

    if constexpr (valid_cols <= FACE_DIM) {
        // Columns 16..31 (faces 1 and 3) are all padding.
        noc_async_read_one_packet_set_state(zeros_noc_addr, MEM_ZEROS_SIZE);
        for (uint32_t face = 1; face < 4; face += 2) {
            for (uint32_t off = 0; off < face_bytes; off += MEM_ZEROS_SIZE) {
                noc_async_read_one_packet_with_state(MEM_ZEROS_BASE, tile_addr + face * face_bytes + off);
            }
        }
    }
    constexpr uint32_t cut = valid_cols % FACE_DIM;  // first masked column inside the face pair holding the cut
    if constexpr (cut != 0) {
        constexpr uint32_t cut_face = valid_cols < FACE_DIM ? 0 : 1;             // faces (0, 2) or (1, 3)
        constexpr uint32_t cut_bytes = cut * elem_bytes;                         // first masked byte of a face row
        constexpr uint32_t noc_start = (cut_bytes + align - 1) / align * align;  // first 16-B aligned masked byte
        constexpr uint32_t head_elems = (noc_start - cut_bytes) / elem_bytes;    // RISC-stored lanes
        constexpr uint32_t tail_bytes = face_row_bytes - noc_start;              // NoC-zeroed bytes
        constexpr T identity = static_cast<T>(identity_bits);
        if constexpr (tail_bytes > 0) {
            noc_async_read_one_packet_set_state(zeros_noc_addr, tail_bytes);
        }
        for (uint32_t face = cut_face; face < 4; face += 2) {
            const uint32_t face_addr = tile_addr + face * face_bytes;
#pragma GCC unroll 1
            for (uint32_t r = 0; r < FACE_DIM; ++r) {
                const uint32_t row_addr = face_addr + r * face_row_bytes;
                if constexpr (tail_bytes > 0) {
                    noc_async_read_one_packet_with_state(MEM_ZEROS_BASE, row_addr + noc_start);
                }
                if constexpr (head_elems > 0) {
                    volatile tt_l1_ptr T* head = reinterpret_cast<volatile tt_l1_ptr T*>(row_addr + cut_bytes);
#pragma GCC unroll 8
                    for (uint32_t j = 0; j < head_elems; ++j) {
                        head[j] = identity;
                    }
                }
            }
        }
    }
}

// Overwrite tile rows [valid_rows, 32) of the tile at tile_addr with the identity (0). A tile row is one face row in
// each of a face pair, so the masked region is at most three contiguous, face-row-aligned spans: rows [valid_rows,
// 16) of faces 0 and 1 plus all of faces 2 and 3 (valid_rows < 16), or rows [valid_rows - 16, 16) of faces 2 and 3.
// All NoC zeros, no RISC stores.
template <uint32_t page_bytes, uint32_t valid_rows, uint32_t identity_bits>
FORCE_INLINE void mask_tile_rows(uint32_t tile_addr) {
    using T = elem_t<page_bytes>;
    static_assert(page_bytes == TILE_ELEMS * sizeof(T), "masking expects an unpadded 32x32 tile page");
    static_assert(valid_rows > 0 && valid_rows < TILE_DIM, "only a partial tile is masked");
    static_assert(identity_bits == 0, "NoC fill source is MEM_ZEROS: identity 0 only");
    constexpr uint32_t face_row_bytes = FACE_DIM * sizeof(T);
    constexpr uint32_t face_bytes = FACE_ELEMS * sizeof(T);
    constexpr uint32_t pair = valid_rows < FACE_DIM ? 0 : 2;  // the face pair holding the cut
    constexpr uint32_t cut_row = valid_rows % FACE_DIM;
    constexpr uint32_t cut_span = (FACE_DIM - cut_row) * face_row_bytes;  // rows [cut_row, 16) of one face
    zero_l1_span<cut_span>(tile_addr + pair * face_bytes + cut_row * face_row_bytes);
    zero_l1_span<cut_span>(tile_addr + (pair + 1) * face_bytes + cut_row * face_row_bytes);
    if constexpr (pair == 0) {
        zero_l1_span<2 * face_bytes>(tile_addr + 2 * face_bytes);  // faces 2 and 3: rows 16..31
    }
}

}  // namespace aten_reduce_tile
