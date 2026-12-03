// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0

// Output row writes shared by the writer (NoC1) and the reader's tail share (NoC0, tail_split.hpp).
// One output tile row segment of a block: `cols` consecutive block columns of tile row `trow` of the folded output
// ((lead * img_m) x out_n tiles, page = trow * out_n + col), from L1 tiles packed `tile_bytes` apart.
#pragma once
#include <cstdint>
#include "api/dataflow/dataflow_api.h"
#include "ttnn/ttnn/operations/gen_dit_minimal_matmul_addcmul_fused/kernels/bank_perm.hpp"

#ifndef GM_OUT_ROTATE
#define GM_OUT_ROTATE 0
#endif

namespace out_rows {

// Write the tiles `owns(n)` selects (n = 0 .. cols-1, block-relative) of row `trow` starting at output column `col0`.
// `stride` (Refinement 15, the R1b bank-local stream): block column n lands at output column col0 + n * stride.
template <typename Acc, typename Owns>
FORCE_INLINE void write_row(
    const Acc& acc,
    uint32_t out_n_tiles,
    uint32_t tile_bytes,
    uint32_t l1,
    uint32_t trow,
    uint32_t col0,
    uint32_t cols,
    Owns owns,
    uint32_t stride = 1) {
#ifdef GM_ABLATE_OUT
    return;  // perf tooling (host ABLATE_DEFINES): the output tile writes are stubbed, every handshake kept
#endif
#if GM_BANK_PERM
    // P2E1: the block's slots are in bank-run order (bank_perm.hpp); one write per tile at its permuted column
    // (`stride` is 1: the host never pairs the two).
    (void)stride;
    {
        const uint32_t row_page = trow * out_n_tiles;
        bank_perm::for_out_tiles(col0, cols, [&](uint32_t slot, uint32_t col) {
            // GM_PERM_OWNS_NAT (mode 1): the tail split's `owns` takes the NATURAL block column (col - col0), so each
            // RISC's share spreads over every bank as in the unpermuted op (by slot it would be a few runs = banks).
            if (owns((bank_perm::mode == 1 || bank_perm::mode == 3) && GM_PERM_OWNS_NAT ? col - col0 : slot)) {
                noc_async_write(l1 + slot * tile_bytes, acc.get_noc_addr(row_page + col), tile_bytes);
            }
        });
        return;
    }
#endif
    const uint32_t page = trow * out_n_tiles + col0;
#if GM_OUT_ROTATE
    // R1g (host R1G_WRITE_STAGGER): every core writes one row per M-block in near-lockstep, and with a per-core width
    // that is a multiple of the DRAM banks every core's row starts on the same bank. Start each row's writes at a
    // column rotated by the row and the core's column region so concurrent rows start on different banks (only the
    // issue order changes: `owns` and the tile -> page map are untouched).
    const uint32_t rot = cols ? (trow + col0 / cols) % cols : 0;
    for (uint32_t i = 0; i < cols; ++i) {
        const uint32_t n = (i + rot) < cols ? i + rot : i + rot - cols;
        if (owns(n)) {
            noc_async_write(l1 + n * tile_bytes, acc.get_noc_addr(page + n * stride), tile_bytes);
        }
    }
#else
    for (uint32_t n = 0; n < cols; ++n) {
        if (owns(n)) {
            noc_async_write(l1, acc.get_noc_addr(page + n * stride), tile_bytes);
        }
        l1 += tile_bytes;
    }
#endif
}

// The read twin of write_row for an output-shaped tensor (the residual, a full gate; trow 0 of a broadcast gate row):
// block slot n of tile row `trow` lands at l1 + n * tile_bytes from the SAME column the output writer writes slot n to
// (bank_perm slot order under GM_BANK_PERM, `stride` apart on the bank-local split) -- the one column map of every
// per-column epilogue read (op_design.md, Mechanism caps: epilogue column map). Slots >= cols are left untouched.
template <typename Acc>
FORCE_INLINE void read_row(
    const Acc& acc,
    uint32_t n_tiles,
    uint32_t tile_bytes,
    uint32_t l1,
    uint32_t trow,
    uint32_t col0,
    uint32_t cols,
    uint32_t stride = 1) {
#ifdef GM_ABLATE_RES
    return;  // perf tooling (host ABLATE_DEFINES): the residual / gate reads are stubbed, every handshake kept
#endif
#if GM_BANK_PERM
    (void)stride;
    {
        const uint32_t row_page = trow * n_tiles;
        bank_perm::for_out_tiles(col0, cols, [&](uint32_t slot, uint32_t col) {
            noc_async_read(acc.get_noc_addr(row_page + col), l1 + slot * tile_bytes, tile_bytes);
        });
        return;
    }
#endif
    const uint32_t page = trow * n_tiles + col0;
    for (uint32_t n = 0; n < cols; ++n) {
        noc_async_read(acc.get_noc_addr(page + n * stride), l1, tile_bytes);
        l1 += tile_bytes;
    }
}

// Chunked finish (Perf 1 round 1, kw::matmul_accumulate_chunked): one drained group of `units` output column units
// (unit u = output column col0 + u: block rows 0 .. rows-1, packed `tile_bytes` apart, at base + u * unit_bytes mod the
// ring: a group may wrap, a unit never does),
// starting at tile row `trow0`; the tiles `owns(u, r)` selects. Written row by row (units inner), so consecutive
// writes walk consecutive columns -- consecutive DRAM banks -- as the row path does (a unit's rows share one bank
// whenever out_n_tiles is a multiple of the bank count: unit-major order measured +6..11% on the M >= 1024 cells).
template <typename Acc, typename Owns>
FORCE_INLINE void write_group(
    const Acc& acc,
    uint32_t out_n_tiles,
    uint32_t tile_bytes,
    uint32_t base,
    uint32_t units,
    uint32_t unit_bytes,
    uint32_t fifo_limit,
    uint32_t fifo_size,
    uint32_t trow0,
    uint32_t rows,
    uint32_t col0,
    uint32_t col_stride,
    Owns owns,
    uint32_t perm_blk_col = 0,  // P2E1: the block's first column and width, and the group's first slot
    uint32_t perm_blk_cols = 0,
    uint32_t perm_slot0 = 0) {
#ifdef GM_ABLATE_OUT
    return;  // perf tooling (host ABLATE_DEFINES): the output tile writes are stubbed, every handshake kept
#endif
#if GM_BANK_PERM
    // P2E1: unit u is slot perm_slot0 + u of the block, at its permuted column.
    (void)col0;
    (void)col_stride;
    for (uint32_t r = 0; r < rows; ++r) {
        const uint32_t row_page = (trow0 + r) * out_n_tiles;
        bank_perm::Cursor cur(perm_blk_col, perm_blk_cols, perm_slot0);
        for (uint32_t u = 0; u < units; ++u, cur.next()) {
            if (owns(u, r)) {
                const uint32_t l1 = base + u * unit_bytes;
                noc_async_write(
                    (l1 >= fifo_limit ? l1 - fifo_size : l1) + r * tile_bytes,
                    acc.get_noc_addr(row_page + cur.col),
                    tile_bytes);
            }
        }
    }
    return;
#endif
    for (uint32_t r = 0; r < rows; ++r) {
        const uint32_t page0 = (trow0 + r) * out_n_tiles + col0;
        for (uint32_t u = 0; u < units; ++u) {
            if (owns(u, r)) {
                const uint32_t l1 = base + u * unit_bytes;
                noc_async_write(
                    (l1 >= fifo_limit ? l1 - fifo_size : l1) + r * tile_bytes,
                    acc.get_noc_addr(page0 + u * col_stride),
                    tile_bytes);
            }
        }
    }
}

}  // namespace out_rows
