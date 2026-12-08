// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#pragma once

// aten_gather / row_gather — the COLUMN-RESIDENT realization's unit walk and face-row moves from a resident table tile
// column (Perf 1, graduated from perf_experiments/opt_column_resident; kernel: row_gather_column.cpp).
//
// Work unit: one output tile, walked COLUMN-MAJOR by key. A key = one x tile column (x matrix xm, tile column c); its
// units are every output tile that reads it: (output matrix m of the key, output tile row R), W = mpk * row_tiles of
// them (embedding: mpk = every output matrix shares the one table; index_select: mpk = 1, output matrix m = x matrix
// m). u = key * W + w, key = xm * col_tiles + c, w = (m - xm * mpk) * row_tiles + R. A core owns a contiguous unit
// range, so its tiles read as few x tile columns as possible (one, when the host's grouped walk aligns the ranges to
// the keys).

#include <stdint.h>

#include "api/dataflow/dataflow_api.h"
#include "api/core_local_mem.h"
#include "ttnn/cpp/ttnn/kernel_lib/local_copy_helpers_dataflow.hpp"
#include "row_gather_common.hpp"

namespace col_resident {

using row_gather::FACE_WIDTH;
using row_gather::TILE_HEIGHT;
using row_gather::TILE_WIDTH;

struct Unit {
    uint32_t key;         // x tile column key = xm * col_tiles + c
    uint32_t xm;          // x matrix (embedding: 0)
    uint32_t c;           // tile column
    uint32_t m;           // output matrix
    uint32_t tile_row;    // R
    uint32_t block_rows;  // valid rows of output tile row R
    uint32_t out_page;    // (m * row_tiles + R) * col_tiles + c
};

struct Walk {
    uint32_t units_per_key;  // W
    uint32_t mpk;            // output matrices per key
    uint32_t col_tiles;
    uint32_t row_tiles;
    uint32_t tensor_rows;

    Unit at(uint32_t u) const {
        Unit r;
        r.key = u / units_per_key;
        const uint32_t w = u - r.key * units_per_key;
        r.xm = r.key / col_tiles;
        r.c = r.key - r.xm * col_tiles;
        const uint32_t ml = w / row_tiles;
        r.tile_row = w - ml * row_tiles;
        r.m = r.xm * mpk + ml;
        r.out_page = (r.m * row_tiles + r.tile_row) * col_tiles + r.c;
        const uint32_t rows_left = tensor_rows - r.tile_row * TILE_HEIGHT;
        r.block_rows = rows_left < TILE_HEIGHT ? rows_left : TILE_HEIGHT;
        return r;
    }
};

// Moves of rows [t0, t1) of an output tile: row t's face 0 / 2 part from L1 address src[t] (a row of a resident x tile:
// its face 1 / 3 part is face_bytes further, as in the output tile) to output row t of the tile at out_slot, with
// self-aimed one-packet NoC reads on `noc` (the caller tags and waits them). cols < 32 (the partial last tile column)
// moves only the valid columns' bytes (issue_row_moves' rule; both ends start a face row: 16-B congruent).
template <uint32_t elem_bytes, uint32_t face_row_bytes, uint32_t face_bytes, typename Src>
inline void move_rows(const Noc& noc, Src src, uint32_t out_slot, uint32_t t0, uint32_t t1, uint32_t cols) {
    const uint8_t noc_id = noc.get_noc_id();
    const UnicastEndpoint self_ep;
    auto move_part = [&](uint32_t part_off, uint32_t bytes) {
        noc.set_async_read_state<NocOptions::DEFAULT, face_row_bytes>(
            self_ep, bytes, dataflow_kernel_lib::local_addr(out_slot, noc_id));
        for (uint32_t t = t0; t < t1; ++t) {
            const uint32_t dst = out_slot + row_gather::row_offset<face_row_bytes, face_bytes>(t) + part_off;
            noc.async_read_with_state<NocOptions::DEFAULT, face_row_bytes>(
                self_ep,
                CoreLocalMem<uint32_t>(dst),
                bytes,
                dataflow_kernel_lib::local_addr(src[t] + part_off, noc_id),
                {});
        }
    };
    if (cols >= TILE_WIDTH) {
        noc.set_async_read_state<NocOptions::DEFAULT, face_row_bytes>(
            self_ep, face_row_bytes, dataflow_kernel_lib::local_addr(out_slot, noc_id));
        for (uint32_t t = t0; t < t1; ++t) {
            const uint32_t s = src[t];
            const uint32_t dst = out_slot + row_gather::row_offset<face_row_bytes, face_bytes>(t);
            noc.async_read_with_state<NocOptions::DEFAULT, face_row_bytes>(
                self_ep, CoreLocalMem<uint32_t>(dst), face_row_bytes, dataflow_kernel_lib::local_addr(s, noc_id), {});
            noc.async_read_with_state<NocOptions::DEFAULT, face_row_bytes>(
                self_ep,
                CoreLocalMem<uint32_t>(dst + face_bytes),
                face_row_bytes,
                dataflow_kernel_lib::local_addr(s + face_bytes, noc_id),
                {});
        }
    } else {
        move_part(0, (cols < FACE_WIDTH ? cols : FACE_WIDTH) * elem_bytes);
        if (cols > FACE_WIDTH) {
            move_part(face_bytes, (cols - FACE_WIDTH) * elem_bytes);
        }
    }
}

}  // namespace col_resident
