// SPDX-FileCopyrightText: Copyright (c) 2026 Tenstorrent AI ULC
// SPDX-License-Identifier: Apache-2.0
//
// main_tail_rows KV core: the circular buffers beside main_tail's (its cb_pack 24 and semaphores are shared with the
// key cores' writers), and the packed-row copy from the 16 pack tiles into a row-major cache row.
#pragma once
#include <cstdint>
#include "api/dataflow/noc.h"
#include "api/core_local_mem.h"
#include "../../qsa_block/kernels/main_tail_cbs.h"
#include "../../qsa_block/kernels/tile_rows.h"

namespace rows_kv {
constexpr uint32_t cb_block = 29, cb_next = 30, cb_kv_pos = 31;
constexpr uint32_t block_pages = tile_rows::rows_per_tile;  // one 1 KB row-major page per cache row, 32 per block
// The cb_kv_pos page (128 B): the position page lands at +0 (word 0 = P; word 1 takes the block start for the writer,
// words 2..4 the placed-row counts s0, n0, n1), the row-count page at +64 -- each scalar's page read may cover up to
// 64 B, so the two never overlap (a 32 B offset let the position read overwrite the row count: R read as 0 or as
// garbage, the first device run).
constexpr uint32_t row_count_offset_bytes = 64;
#ifdef PAGED
// PAGED (compile-time define; the unpaged programs are unchanged): the cache is the page pool and a 32-row block at
// logical row `row` starts at pool row pt[row >> shift] * bs + (row & (bs - 1)) (pt = the user's int32 page table row,
// bs = 1 << shift).  cb_kv_pt (one page of KV_PT_BYTES) holds the 64-byte aligned page-table windows: 3 * 64 bytes for
// the reader (slack for the alignment) and 3 * 64 for the writer, which look up on different RISCs of the same core.
constexpr uint32_t cb_kv_pt = 32;
constexpr uint32_t pt_window_bytes = 64, pt_writer_offset = 3 * pt_window_bytes;
inline uint32_t pt_window_l1(uint32_t cb_base, uint32_t index) {
    return ((cb_base + 63) & ~63u) + index * pt_window_bytes;
}
// The window around the entry of logical row `row` -> NoC read of 64 bytes from the table's row 0 (page 0); the caller
// barriers.
template <typename PageTable>
inline void pt_window_read(const Noc& noc, const PageTable& pt, uint32_t row, uint32_t shift, uint32_t window_l1) {
    noc.async_read(
        pt,
        CoreLocalMem<uint32_t>(window_l1),
        pt_window_bytes,
        {.page_id = 0, .offset_bytes = ((row >> shift) * 4) & ~63u},
        {});
}
// The pool row of logical row `row` once its window has landed (after the barrier and invalidate_l1_cache).
inline uint32_t pt_base_row(uint32_t window_l1, uint32_t row, uint32_t shift, uint32_t block_size) {
    const uint32_t entry_byte = (row >> shift) * 4;
    const CoreLocalMem<const volatile uint32_t> window(window_l1);
    return window[(entry_byte & 63u) >> 2] * block_size + (row & (block_size - 1));
}
#endif

// Row `tile_row` of the pack tiles c0 .. c1 - 1 ([v tiles 0..7 | k tiles 8..15], TILE layout: two 16-column faces per
// row) as the 1 KB row-major cache row [v (256) | k (256)] at `row_l1`, 32-bit loads and stores: two bf16 per word,
// each half with the -0 -> +0 rule (as the chain's one-hot placement in fp32 accumulate leaves a placed element).
// Source chunks (32 B aligned) and cache rows (1 KB) are 4 B aligned.
inline void pack_row_to_rm_words(uint32_t pack_l1, uint32_t tile_row, uint32_t row_l1, uint32_t c0, uint32_t c1) {
    for (uint32_t c = c0; c < c1; ++c) {
        for (uint32_t half = 0; half < 2; ++half) {
            const CoreLocalMem<const volatile uint32_t> src_chunk(
                pack_l1 + c * tile_rows::tile_bytes + tile_rows::chunk_offset(tile_row, half));
            const CoreLocalMem<volatile uint32_t> dst_chunk(
                row_l1 + c * 2 * tile_rows::half_row_bytes + half * tile_rows::half_row_bytes);
            for (uint32_t k = 0; k < 8; ++k) {
                uint32_t word = src_chunk[k];
                if ((word & 0xFFFFu) == 0x8000u) {
                    word &= 0xFFFF0000u;
                }
                if ((word >> 16) == 0x8000u) {
                    word &= 0x0000FFFFu;
                }
                dst_chunk[k] = word;
            }
        }
    }
}
}  // namespace rows_kv
