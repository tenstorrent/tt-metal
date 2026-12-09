// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0

// aten_softmax — tile padding of a non-aligned x / output (R5), dataflow side only: the compute is identical for
// aligned and non-aligned shapes.
//
// An image (x's last two dims, H x W; rank 1 (W,) is one (1, W) row) spans ht_count x wt_count tiles; only its last
// tile row holds padding rows (rows >= h_last) and only its last tile column padding columns (columns >= w_last).
//   reader  `mask_*`: writes -inf into the padding that lies ALONG dim of each partial tile, in L1 after the read
//           barrier and before the push, so it drops out of every max (max(-inf, .) = .) and sum (exp(-inf) = 0) —
//           a fill, never a multiplied mask (the padding may hold NaN, and NaN * 0 = NaN). Only the valid lines are
//           masked: a padding row / column off dim is its own (garbage) row, computed and then zeroed by the writer.
//   writer  `zero_padding`: zeroes the output tile's whole padding (rows >= h_last, and columns >= w_last of the
//           valid rows) in the CB slot before its DRAM write.
// Both decompose a tile rectangle into per-face runs (four 16x16 row-major faces): a run that spans whole face rows is
// one contiguous range, merged with the next face's when they touch (the writer zeroes it with ONE NoC loopback read
// from a pre-zeroed scratch tile, 16 B aligned since a face row is 32 B in bfloat16 and 64 B in float32); a narrower
// one is one RISC store run per row (fill_l1_range).

#pragma once

#include <cstdint>

#include "api/core_local_mem.h"
#include "api/dataflow/noc.h"
#include "ttnn/cpp/ttnn/kernel_lib/l1_helpers.hpp"
#include "ttnn/cpp/ttnn/operations/aten_softmax/device/kernels/aten_softmax_tile_layout.hpp"

namespace aten_softmax {

// -inf in a tile element of elem_bytes (Float32 / Float16_b), in fill_l1_range's encoding (the low elem_bytes bytes).
template <uint32_t elem_bytes>
constexpr uint32_t neg_inf_bits() {
    static_assert(elem_bytes == 4 || elem_bytes == 2, "aten_softmax padding: Float32 or Float16_b tiles only");
    return elem_bytes == 4 ? 0xFF800000u : 0xFF80u;
}

// The padding geometry of one image (the host's TilePadding). Whether H / W are padded is compile-time (it gates the
// code: an aligned shape compiles every padding step out); the extents are common runtime args, so shapes that differ
// only in them share one program (the column family's runtime page strides keep their program-cache hits).
template <bool pad_rows, bool pad_cols>
struct TilePadding {
    static constexpr bool rows_padded = pad_rows;
    static constexpr bool cols_padded = pad_cols;
    static constexpr bool any = rows_padded || cols_padded;
    uint32_t image_tile_rows;  // ht: tile rows of an image
    uint32_t image_tile_cols;  // wt: tile columns of an image
    uint32_t h_last;           // valid rows of the image's last tile row, [1, 32]
    uint32_t w_last;           // valid columns of its last tile column, [1, 32]

    // The four values at common runtime args [first, first + 4), in TilePadding's field order.
    static TilePadding from_common_args(uint32_t first) {
        return {
            get_common_arg_val<uint32_t>(first),
            get_common_arg_val<uint32_t>(first + 1),
            get_common_arg_val<uint32_t>(first + 2),
            get_common_arg_val<uint32_t>(first + 3)};
    }
    // Valid rows of a tile in image tile row `ht`, valid columns of one in image tile column `wt`.
    uint32_t rows(uint32_t ht) const { return rows_padded && ht == image_tile_rows - 1 ? h_last : TILE_DIM; }
    uint32_t cols(uint32_t wt) const { return cols_padded && wt == image_tile_cols - 1 ? w_last : TILE_DIM; }
};

// Calls run(byte_offset, n_bytes, whole_face_rows) for every contiguous run of the tile rectangle [r0, r1) x [c0, c1)
// (elem_bytes-wide elements). whole_face_rows: the run covers whole 16-element face rows (contiguous across rows);
// whole runs that touch in memory (a face's tail rows and the next face from its row 0) are merged into one.
template <uint32_t elem_bytes, typename Run>
inline void for_each_rect_run(uint32_t r0, uint32_t r1, uint32_t c0, uint32_t c1, Run&& run) {
    constexpr uint32_t face_row_bytes = FACE_DIM * elem_bytes;
    uint32_t whole_offset = 0, whole_bytes = 0;  // the pending whole-face-row run
    auto flush_whole = [&]() {
        if (whole_bytes != 0) {
            run(whole_offset, whole_bytes, true);
            whole_bytes = 0;
        }
    };
    for (uint32_t fr = 0; fr < 2; ++fr) {
        const uint32_t fr0 = r0 > fr * FACE_DIM ? r0 : fr * FACE_DIM;
        const uint32_t fr1 = r1 < (fr + 1) * FACE_DIM ? r1 : (fr + 1) * FACE_DIM;
        if (fr0 >= fr1) {
            continue;
        }
        for (uint32_t fc = 0; fc < 2; ++fc) {
            const uint32_t fc0 = c0 > fc * FACE_DIM ? c0 : fc * FACE_DIM;
            const uint32_t fc1 = c1 < (fc + 1) * FACE_DIM ? c1 : (fc + 1) * FACE_DIM;
            if (fc0 >= fc1) {
                continue;
            }
            const uint32_t face_bytes = (fr * 2 + fc) * FACE_WORDS * elem_bytes;
            const uint32_t first_row_bytes = face_bytes + (fr0 - fr * FACE_DIM) * face_row_bytes;
            if (fc1 - fc0 == FACE_DIM) {
                if (whole_bytes == 0 || whole_offset + whole_bytes != first_row_bytes) {
                    flush_whole();
                    whole_offset = first_row_bytes;
                }
                whole_bytes += (fr1 - fr0) * face_row_bytes;
            } else {
                const uint32_t col_bytes = (fc0 - fc * FACE_DIM) * elem_bytes;
                for (uint32_t r = fr0; r < fr1; ++r) {
                    run(first_row_bytes + (r - fr0) * face_row_bytes + col_bytes, (fc1 - fc0) * elem_bytes, false);
                }
            }
        }
    }
    flush_whole();
}

// Reader: -inf into [r0, r1) x [c0, c1) of the tile at L1 address tile_addr (RISC stores; the caller has waited for
// the tile's read).
template <uint32_t elem_bytes>
inline void fill_neg_inf(uint32_t tile_addr, uint32_t r0, uint32_t r1, uint32_t c0, uint32_t c1) {
    for_each_rect_run<elem_bytes>(r0, r1, c0, c1, [&](uint32_t offset, uint32_t n_bytes, bool) {
        dataflow_kernel_lib::fill_l1_range<elem_bytes>(tile_addr + offset, n_bytes, neg_inf_bits<elem_bytes>());
    });
}

// dim last: the padding columns of the valid rows.
template <uint32_t elem_bytes>
inline void mask_row_tile(uint32_t tile_addr, uint32_t valid_rows, uint32_t valid_cols) {
    fill_neg_inf<elem_bytes>(tile_addr, 0, valid_rows, valid_cols, TILE_DIM);
}

// dim second_last: the padding rows of the valid columns.
template <uint32_t elem_bytes>
inline void mask_col_tile(uint32_t tile_addr, uint32_t valid_rows, uint32_t valid_cols) {
    fill_neg_inf<elem_bytes>(tile_addr, valid_rows, TILE_DIM, 0, valid_cols);
}

// Writer: zero the padding of the output tile at L1 address tile_addr whose valid extent is valid_rows x valid_cols.
// Whole-face-row runs are NoC loopback reads from `zero_src`, a pre-zeroed L1 scratch at least one tile long (a merged
// run is shorter than a tile), so a run is ONE transaction whatever its length; the rest is RISC stores. Returns true
// when it issued NoC reads: the caller then calls noc_async_read_barrier() before reading the tile out.
template <uint32_t elem_bytes>
inline bool zero_padding(uint32_t zero_src, uint32_t tile_addr, uint32_t valid_rows, uint32_t valid_cols) {
    bool issued = false;
    const uint64_t zero_src_noc = get_noc_addr(zero_src);
    auto zero_run = [&](uint32_t offset, uint32_t n_bytes, bool whole_face_rows) {
        if (whole_face_rows) {
            noc_async_read(zero_src_noc, tile_addr + offset, n_bytes);
            issued = true;
        } else {
            dataflow_kernel_lib::fill_l1_range<elem_bytes>(tile_addr + offset, n_bytes, 0);
        }
    };
    if (valid_rows < TILE_DIM) {
        for_each_rect_run<elem_bytes>(valid_rows, TILE_DIM, 0, TILE_DIM, zero_run);
    }
    if (valid_cols < TILE_DIM) {
        for_each_rect_run<elem_bytes>(0, valid_rows, valid_cols, TILE_DIM, zero_run);
    }
    return issued;
}

}  // namespace aten_softmax
