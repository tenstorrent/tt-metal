// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0

// aten_scatter, regime partial_tiles (R5, alignment non_aligned): the tile geometry of a row width or a matrix that
// ends mid-tile, shared by the src-tile reader (index_copy rows / outer) and the rows / outer writers.
//
// A tile in natural face order (faces 0 1 / 2 3, each 16 x 16, rows contiguous inside a face) whose valid part is
// rows [0, rows) x columns [0, cols). Only whole face rows (16-B aligned) or whole tiles are written to DRAM, so the
// padding inside the written bytes must hold no foreign data: x's padding may become zero, never src's fill. A face
// with no valid column is never written by the rows writer (x keeps its own padding there).
//
// Helper note: kernel_lib's fill_l1_range covers the partial face rows (RISC-V stores, element-sized at the ends);
// whole face-row ranges are zeroed by the NoC (Noc::async_write_zeros, a loopback from MEM_ZEROS_BASE), never by a
// RISC-V store loop over a face.

#pragma once

#include <cstdint>

#include "api/dataflow/dataflow_api.h"
#include "api/dataflow/noc.h"
#include "api/core_local_mem.h"
#include "ttnn/cpp/ttnn/kernel_lib/l1_helpers.hpp"

namespace partial_tile {

constexpr uint32_t TILE_DIM = 32;
constexpr uint32_t FACE_DIM = 16;

// Valid lines (rows or columns) of tile index i of `tiles`, the last one holding `last_valid` (1..32).
inline uint32_t tile_valid(uint32_t i, uint32_t tiles, uint32_t last_valid) {
    return i + 1 == tiles ? last_valid : TILE_DIM;
}

// Valid lines of face half h (0: lines 0..15, 1: lines 16..31) of a tile with `valid` valid lines.
inline uint32_t half_valid(uint32_t valid, uint32_t h) {
    const uint32_t lo = h * FACE_DIM;
    if (valid <= lo) {
        return 0;
    }
    return valid - lo < FACE_DIM ? valid - lo : FACE_DIM;
}

// Zero the padding of an L1 tile copy at natural face offsets, after its data landed:
//   whole = false (the rows writer: face-row writes of rows < rows, the right faces only when cols > 16): the padding
//                 columns of rows [0, rows) of the faces that hold a valid column;
//   whole = true  (a whole-tile write): every element outside rows [0, rows) x columns [0, cols).
// Partial face rows are RISC-V stores (done on return); whole face-row ranges are NoC zeros issued here — the caller's
// next read barrier (Noc::write_zeros_l1_barrier) completes them. The two never touch the same bytes.
template <uint32_t face_bytes, uint32_t face_row_bytes>
inline void zero_padding(uint32_t l1, uint32_t rows, uint32_t cols, bool whole) {
    constexpr uint32_t face_rows = face_bytes / face_row_bytes;  // 16
    constexpr uint32_t elem_bytes = face_row_bytes / face_rows;
    static_assert(face_rows == FACE_DIM, "16 x 16 faces");
    Noc noc;
    for (uint32_t rh = 0; rh < 2; ++rh) {
        const uint32_t vr = half_valid(rows, rh);
        for (uint32_t ch = 0; ch < 2; ++ch) {
            const uint32_t face_l1 = l1 + (2 * rh + ch) * face_bytes;
            const uint32_t vc = half_valid(cols, ch);
            if (vc == 0) {
                if (whole) {  // no valid column: the whole face is padding
                    noc.async_write_zeros(CoreLocalMem<uint32_t>(face_l1), face_bytes);
                }
                continue;
            }
            if (vc < face_rows) {
                for (uint32_t r = 0; r < vr; ++r) {
                    dataflow_kernel_lib::fill_l1_range<elem_bytes>(
                        face_l1 + r * face_row_bytes + vc * elem_bytes, (face_rows - vc) * elem_bytes, 0);
                }
            }
            if (whole && vr < face_rows) {  // the face's padding rows
                noc.async_write_zeros(
                    CoreLocalMem<uint32_t>(face_l1 + vr * face_row_bytes), (face_rows - vr) * face_row_bytes);
            }
        }
    }
}

// Fill the valid part (rows [0, rows) x columns [0, cols)) of an L1 tile with an element's bits (RISC-V stores: one
// range per face, or per face row of a face with padding columns). The padding is left as it is.
template <uint32_t face_bytes, uint32_t face_row_bytes>
inline void fill_valid(uint32_t l1, uint32_t rows, uint32_t cols, uint32_t value_bits) {
    constexpr uint32_t face_rows = face_bytes / face_row_bytes;
    constexpr uint32_t elem_bytes = face_row_bytes / face_rows;
    for (uint32_t rh = 0; rh < 2; ++rh) {
        const uint32_t vr = half_valid(rows, rh);
        for (uint32_t ch = 0; ch < 2; ++ch) {
            const uint32_t face_l1 = l1 + (2 * rh + ch) * face_bytes;
            const uint32_t vc = half_valid(cols, ch);
            if (vr == 0 || vc == 0) {
                continue;
            }
            if (vc == face_rows) {
                dataflow_kernel_lib::fill_l1_range<elem_bytes>(face_l1, vr * face_row_bytes, value_bits);
                continue;
            }
            for (uint32_t r = 0; r < vr; ++r) {
                dataflow_kernel_lib::fill_l1_range<elem_bytes>(
                    face_l1 + r * face_row_bytes, vc * elem_bytes, value_bits);
            }
        }
    }
}

}  // namespace partial_tile
