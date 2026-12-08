// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#pragma once

// aten_gather — the output-tile-row segment walk and the small pieces every regime's kernels share.
//
// Work unit (row_gather, col_select): one output tile u, flattened row-major (matrix, tile_row, tile_col):
//     u = (m * tensor_row_tiles + R) * tensor_col_tiles + c
// A core owns the contiguous range [core_first_tile, core_first_tile + core_num_tiles). A SEGMENT (the block of the
// Blocking Model) is this core's tiles of one output tile row of one matrix: it ends at the last tile column or at the
// end of the range. Its extents are
//     block_matrices  = 1               (structural: a segment never crosses a matrix)
//     block_tile_rows = 1               (structural: a segment never crosses a tile row)
//     block_cols      = num_cols        (the whole segment: every tile this core owns in the tile row)
//     block_rows      = valid_rows(R) = min(TILE_HEIGHT, tensor_rows - TILE_HEIGHT * R)
// Both kernels of a regime derive the same segments from the same RT args, so their quanta agree by construction.

#include <stdint.h>

#include "api/dataflow/dataflow_api.h"
#include "api/core_local_mem.h"
#include "ttnn/cpp/ttnn/kernel_lib/local_copy_helpers_dataflow.hpp"
#include "gather_pick.hpp"  // zero_face_row_tail, tile_cols (TRISC-safe: one definition for every kernel)

// Per-stage device zones (Perf 1). PERMANENT — never remove them: the macro is free when the profiler is off
// (DeviceZoneScopedN compiles to nothing), and the zones are how every later perf round reads this op's stages.
// MaybeDeviceZoneScope is the perf-instrumentation contract's spelling (kernel_lib/perf_instrumentation.hpp, absent
// from this checkout, defines it as a direct alias of DeviceZoneScopedN); defined here for every kernel of the op.
// Each zone needs its own brace scope (the macro declares locals). Budget: 250 markers per RISC per dispatch = 125
// zone executions, and exhaustion is SILENT (later zones simply vanish) — so zones sit at block / tile granularity,
// never per row or per element, and the per-tile zones are at most 2-3 per RISC.
#ifndef MaybeDeviceZoneScope
#define MaybeDeviceZoneScope(name) DeviceZoneScopedN(name)
#endif

namespace row_gather {

using gather::tile_cols;
using gather::zero_face_row_tail;

constexpr uint32_t TILE_HEIGHT = 32;
constexpr uint32_t TILE_WIDTH = 32;
constexpr uint32_t FACE_HEIGHT = 16;
constexpr uint32_t FACE_WIDTH = 16;

struct Segment {
    uint32_t matrix;      // m: output matrix (row_gather: selects the ids row and, for index_select, x's matrix)
    uint32_t tile_row;    // R: output tile row within its matrix
    uint32_t first_col;   // c of the segment's first tile
    uint32_t num_cols;    // block_cols
    uint32_t block_rows;  // valid output rows of tile row R (the rest of the tile is zero padding)
};

// The segment that starts at unit u of a range ending at `end`.
inline Segment segment_at(
    uint32_t u, uint32_t end, uint32_t tensor_rows, uint32_t tensor_row_tiles, uint32_t tensor_col_tiles) {
    const uint32_t row_tile = u / tensor_col_tiles;  // m * tensor_row_tiles + R
    Segment s;
    s.first_col = u - row_tile * tensor_col_tiles;
    s.matrix = row_tile / tensor_row_tiles;
    s.tile_row = row_tile - s.matrix * tensor_row_tiles;
    const uint32_t to_row_end = tensor_col_tiles - s.first_col;
    const uint32_t to_range_end = end - u;
    s.num_cols = to_row_end < to_range_end ? to_row_end : to_range_end;
    const uint32_t rows_left = tensor_rows - s.tile_row * TILE_HEIGHT;
    s.block_rows = rows_left < TILE_HEIGHT ? rows_left : TILE_HEIGHT;
    return s;
}

// cb_output_tiles (row_gather, reader -> writer) slot protocol: the writer pops tile k - out_pop_lag only once its own
// DRAM write of that tile has left L1 (lagged, so the write drains while later tiles are assembled). While it waits for
// tile k's push it therefore holds out_pop_lag - 1 pushed tiles, and only out_depth - (out_pop_lag - 1) slots are free
// to the reader: the reader may hold at most out_reader_window reserved slots (its unpushed tiles + the next one), or
// its cb_reserve_back waits on the writer while the writer waits on a tile the reader has not pushed (deadlock).
constexpr uint32_t out_pop_lag(uint32_t out_depth) { return out_depth - 1; }
constexpr uint32_t out_reader_window(uint32_t out_depth) { return out_depth - (out_pop_lag(out_depth) - 1); }

// Byte offset of element row r (its face 0 / face 2 row) inside a tile: rows r < 16 live in faces 0 and 1, rows
// r >= 16 in faces 2 and 3; the face 1 / 3 half of the row is face_bytes further.
template <uint32_t face_row_bytes, uint32_t face_bytes>
constexpr uint32_t row_offset(uint32_t r) {
    return (r >= FACE_HEIGHT ? 2 * face_bytes : 0) + (r & (FACE_HEIGHT - 1)) * face_row_bytes;
}

// Byte offset of int32 index entry (row b, column t) inside an index tile (both < 32).
template <uint32_t ids_face_row_bytes, uint32_t ids_face_bytes>
constexpr uint32_t ids_entry_offset(uint32_t b, uint32_t t) {
    return row_offset<ids_face_row_bytes, ids_face_bytes>(b) + (t >= FACE_WIDTH ? ids_face_bytes : 0) +
           (t & (FACE_WIDTH - 1)) * sizeof(int32_t);
}

// Signed clamp of an index entry to [0, last]: an out-of-range entry never forms an address outside x.
inline uint32_t clamp_entry(int32_t v, int32_t last) {
    return static_cast<uint32_t>(v < 0 ? 0 : (v > last ? last : v));
}

// The two byte ranges of a tile (tile layout) holding its rows [0, vr) (valid) or [vr, 32) (padding), vr < 32: rows
// r < 16 are face row r of faces 0 / 1, rows r >= 16 face row r - 16 of faces 2 / 3. A range may be empty (len 0).
struct TileRanges {
    uint32_t off[2];
    uint32_t len[2];
};

template <uint32_t face_row_bytes, uint32_t face_bytes>
inline TileRanges valid_row_ranges(uint32_t vr) {
    if (vr <= FACE_HEIGHT) {  // face 0 rows 0..vr-1, face 1 rows 0..vr-1
        const uint32_t kept = vr * face_row_bytes;
        return {{0, face_bytes}, {kept, kept}};
    }
    const uint32_t kept = (vr - FACE_HEIGHT) * face_row_bytes;  // faces 0 / 1 + face 2 rows 0..vr-17; face 3 rows
    return {{0, 3 * face_bytes}, {2 * face_bytes + kept, kept}};
}

template <uint32_t face_row_bytes, uint32_t face_bytes>
inline TileRanges padding_row_ranges(uint32_t vr) {
    if (vr <= FACE_HEIGHT) {  // face 0 rows vr..15; face 1 rows vr..15 + faces 2 / 3
        const uint32_t kept = vr * face_row_bytes;
        return {{kept, face_bytes + kept}, {face_bytes - kept, 3 * face_bytes - kept}};
    }
    const uint32_t kept = (vr - FACE_HEIGHT) * face_row_bytes;  // face 2 rows vr-16..15; face 3 rows vr-16..15
    return {{2 * face_bytes + kept, 3 * face_bytes + kept}, {face_bytes - kept, face_bytes - kept}};
}

// Zero rows valid_rows..TILE_HEIGHT-1 of the tile at L1 address `slot` with NoC zero writes (padding_row_ranges: rows
// r < 16 are face row r of faces 0 and 1, rows r >= 16 face row r - 16 of faces 2 and 3). The caller waits with
// noc.write_zeros_l1_barrier() (a read barrier on this NoC) before the tile leaves L1.
template <uint32_t face_row_bytes, uint32_t face_bytes>
inline void zero_padding_rows(const Noc& noc, uint32_t slot, uint32_t valid_rows) {
    if (valid_rows >= TILE_HEIGHT) {
        return;
    }
    const CoreLocalMem<uint32_t> dst(slot);
    const TileRanges r = padding_row_ranges<face_row_bytes, face_bytes>(valid_rows);
    for (uint32_t i = 0; i < 2; ++i) {
        if (r.len[i] != 0) {
            noc.async_write_zeros(dst, r.len[i], {.offset_bytes = r.off[i]});
        }
    }
}

// ---- non-aligned widths (R4): the output's last tile column holds valid_cols < TILE_WIDTH columns ----
// Columns valid_cols..31 of every valid row must be zero in the output (x's padding columns, or the index's padding
// entries, must never reach it). The padding splits into
//   - whole face rows of faces 1 / 3 (valid_cols <= 16): contiguous per face, zeroed with NoC zero writes
//     (zero_padding_face_column), by an agent that writes no other byte of those rows;
//   - the tail of the partial face row (columns valid_cols % 16 .. 15 of face 0 / 2, or of face 1 / 3 when
//     valid_cols > 16): starts at a byte offset that is not 16-B aligned in general (NoC zeros need 16 B), so it is
//     zeroed with RISC stores (zero_face_row_tails) by the agent that wrote the row's valid bytes, after they landed
//     (program order on one RISC; no two agents ever write the same 16-B word of a row concurrently).

// Zero faces 1 / 3 of rows [0, valid_rows) of the tile at `slot` (the whole padding face column of a tile with
// valid_cols <= 16): <= 2 NoC zero writes; the caller waits with noc.write_zeros_l1_barrier().
template <uint32_t face_row_bytes, uint32_t face_bytes>
inline void zero_padding_face_column(const Noc& noc, uint32_t slot, uint32_t valid_rows) {
    const CoreLocalMem<uint32_t> dst(slot);
    const uint32_t top = valid_rows < FACE_HEIGHT ? valid_rows : FACE_HEIGHT;
    noc.async_write_zeros(dst, top * face_row_bytes, {.offset_bytes = face_bytes});  // face 1, rows 0..top-1
    if (valid_rows > FACE_HEIGHT) {
        noc.async_write_zeros(dst, (valid_rows - FACE_HEIGHT) * face_row_bytes, {.offset_bytes = 3 * face_bytes});
    }
}

// Zero elements [c0, FACE_WIDTH) of one face row at L1 address `row` with RISC stores (a 2-B store first when the
// tail starts mid-word, then 4-B stores).

// The face-row tails of tile rows [t0, t1) of the tile at `slot` whose valid columns are `valid_cols`: nothing when
// valid_cols is a multiple of 16 (16: the whole face 1 / 3 rows are zeroed by zero_padding_face_column).
template <uint32_t elem_bytes, uint32_t face_row_bytes, uint32_t face_bytes>
inline void zero_row_tails(uint32_t slot, uint32_t t0, uint32_t t1, uint32_t valid_cols) {
    const uint32_t c0 = valid_cols & (FACE_WIDTH - 1);
    if (c0 == 0) {
        return;
    }
    const uint32_t face_off = valid_cols > FACE_WIDTH ? face_bytes : 0;  // the partial face: 0 / 2, or 1 / 3
    for (uint32_t t = t0; t < t1; ++t) {
        zero_face_row_tail<elem_bytes, face_row_bytes>(slot + row_offset<face_row_bytes, face_bytes>(t) + face_off, c0);
    }
}

// Every padding element of a tile whose valid rows x columns are already in place (the tile is complete and no other
// agent writes it): rows valid_rows..31 and faces 1 / 3 (NoC zeros: the caller waits with write_zeros_l1_barrier()),
// then the tails of the valid rows (RISC stores).
template <uint32_t elem_bytes, uint32_t face_row_bytes, uint32_t face_bytes>
inline void zero_tile_padding(const Noc& noc, uint32_t slot, uint32_t valid_rows, uint32_t valid_cols) {
    zero_padding_rows<face_row_bytes, face_bytes>(noc, slot, valid_rows);
    if (valid_cols <= FACE_WIDTH) {
        zero_padding_face_column<face_row_bytes, face_bytes>(noc, slot, valid_rows);
    }
    if (valid_cols < TILE_WIDTH) {
        zero_row_tails<elem_bytes, face_row_bytes, face_bytes>(slot, 0, valid_rows, valid_cols);
    }
}

// Valid columns of output tile column c of a width whose last tile column holds last_cols (TILE_WIDTH: aligned).

// place_rows_block's moves of staging-page rows [i0, i1) into output rows t0 + i of the tile at out_slot (row_gather):
// each row's span sits at slot i + header[i] of the page; its face 0 / 2 part and its face 1 / 3 part (face_bytes apart
// in the span and in the tile) move with self-aimed one-packet NoC reads on `noc` (the caller tags and waits them).
// A full tile column moves whole face rows; a partial last tile column (cols < 32) only the valid columns' bytes — a
// face 0 / 2 part of min(cols, 16) elements and, when cols > 16, a face 1 / 3 part of cols - 16 (any byte count is a
// legal NoC transfer; both ends start a face row, so they stay 16-B congruent). The stateful read bakes the size into
// the command-buffer state, so the partial path programs it once per part.
template <uint32_t elem_bytes, uint32_t face_row_bytes, uint32_t face_bytes, uint32_t slot_bytes, uint32_t header_bytes>
inline void issue_row_moves(
    const Noc& noc, uint32_t page, uint32_t out_slot, uint32_t t0, uint32_t i0, uint32_t i1, uint32_t cols) {
    const uint8_t noc_id = noc.get_noc_id();
    const UnicastEndpoint self_ep;
    volatile tt_l1_ptr uint32_t* header = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(page);
    const uint32_t slots = page + header_bytes;
    auto move_part = [&](uint32_t part_off, uint32_t bytes) {
        noc.set_async_read_state<NocOptions::DEFAULT, face_row_bytes>(
            self_ep, bytes, dataflow_kernel_lib::local_addr(slots, noc_id));
        for (uint32_t i = i0; i < i1; ++i) {
            const uint32_t src = slots + i * slot_bytes + header[i] + part_off;
            const uint32_t dst = out_slot + row_offset<face_row_bytes, face_bytes>(t0 + i) + part_off;
            noc.async_read_with_state<NocOptions::DEFAULT, face_row_bytes>(
                self_ep, CoreLocalMem<uint32_t>(dst), bytes, dataflow_kernel_lib::local_addr(src, noc_id), {});
        }
    };
    if (cols >= TILE_WIDTH) {
        noc.set_async_read_state<NocOptions::DEFAULT, face_row_bytes>(
            self_ep, face_row_bytes, dataflow_kernel_lib::local_addr(slots, noc_id));
        for (uint32_t i = i0; i < i1; ++i) {
            const uint32_t src = slots + i * slot_bytes + header[i];
            const uint32_t dst = out_slot + row_offset<face_row_bytes, face_bytes>(t0 + i);
            // face 0 / 2 row, then face 1 / 3 row: face_bytes apart in the span and in the output tile
            noc.async_read_with_state<NocOptions::DEFAULT, face_row_bytes>(
                self_ep, CoreLocalMem<uint32_t>(dst), face_row_bytes, dataflow_kernel_lib::local_addr(src, noc_id), {});
            noc.async_read_with_state<NocOptions::DEFAULT, face_row_bytes>(
                self_ep,
                CoreLocalMem<uint32_t>(dst + face_bytes),
                face_row_bytes,
                dataflow_kernel_lib::local_addr(src + face_bytes, noc_id),
                {});
        }
    } else {
        move_part(0, (cols < FACE_WIDTH ? cols : FACE_WIDTH) * elem_bytes);
        if (cols > FACE_WIDTH) {
            move_part(face_bytes, (cols - FACE_WIDTH) * elem_bytes);
        }
    }
}

// A small open-addressing map uint32 key -> uint32 value (reader-private, on the stack), cleared per block: the
// source-tile dedup of tile_gather (key: source matrix) and col_select (key: source tile column). N is a power of two
// and the caller inserts at most N / 2 keys between clears, so a probe always ends at an empty bucket.
template <uint32_t N>
struct DedupTable {
    static_assert(N >= 2 && (N & (N - 1)) == 0, "N must be a power of two");
    uint32_t key[N];  // key + 1; 0 = empty
    uint32_t val[N];

    void clear() {
        for (uint32_t i = 0; i < N; ++i) {
            key[i] = 0;
        }
    }
    // The bucket of `k`: holds k (found) or is empty (where k would go).
    uint32_t probe(uint32_t k) const {
        uint32_t i = k & (N - 1);
        while (key[i] != 0 && key[i] != k + 1) {
            i = (i + 1) & (N - 1);
        }
        return i;
    }
    bool find(uint32_t k, uint32_t& v) const {
        const uint32_t i = probe(k);
        if (key[i] == 0) {
            return false;
        }
        v = val[i];
        return true;
    }
    // Returns true (and the stored value) when k is present, else stores `fresh` for k and returns false.
    bool find_or_insert(uint32_t k, uint32_t fresh, uint32_t& v) {
        const uint32_t i = probe(k);
        if (key[i] != 0) {
            v = val[i];
            return true;
        }
        key[i] = k + 1;
        val[i] = fresh;
        v = fresh;
        return false;
    }
};

}  // namespace row_gather
