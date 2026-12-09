// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0

// aten_scatter, the src-tile split's reader (variants index_copy_rows and index_copy_outer) — NCRISC, NoC0.
//
// Block operation `load_src_block`: for each block of `block_src_tiles` consecutive src tiles (src page order
// g = (b * Ht_s + t) * Wt + c over src's own geometry: n = src_rows, Ht_s = src_tile_rows, Wt = src_tile_cols), one
// read per tile of the tile's valid-row span — rows j < v_t = min(32, n - 32 t) —
// from tile offset 0 into the tile's CB slot at offset 0 (the same offset mod 64 on both sides: Blackhole's DRAM read
// alignment). One reserve / one read barrier / one push per block, all with the nominal `block_src_tiles` (a ragged
// last block narrows only the reads).
//
// partial_tiles (R5): a tile of src's last tile column with `src_cols_valid` < 32 holds src's padding columns, and
// (CT whole_tiles, the outer variant) a tile of a matrix's last tile row holds padding rows. After the block's read
// barrier their padding inside the bytes the writer moves is zeroed (partial_tile::zero_padding: the rows writer's
// face rows of rows < v_t; outer's whole tiles), then one more barrier (the NoC zeros) before the push. x's padding may
// become zero, never src's fill. CT `partial` (host: src's columns or, outer, a matrix's rows end mid-tile) compiles
// the pass in; an aligned call's kernel has none of it.
//
// Refinement 6 (rows only; outer passes 0 for both):
//   CT split_writes (host knob ROWS_SPLIT_WRITES; catalog `split_reader`): after its block is read and pushed, this
//     RISC may issue the second share of the block's x writes (index_copy_rows_store.hpp, Share::second: the upper half
//     of each band segment's tile columns), on NoC0, from the same L1 pages, while the writer issues the first share.
//     It reads no index itself: once the writer's index slots have landed (cb_index_ready, one signal page per block)
//     it reads the writer's slots in place — read-only on both sides, the clamp is inline — and reaches the writer's
//     per-block split decision from the same entries. When a next block exists it hands the slots back
//     (cb_index_free) before the writer reloads them. Its writes leave L1 before the next block's reserve
//     (flush_block) and complete before the kernel ends (write barrier).
//   CT tight_rows (host knob ROWS_TIGHT_SPAN_MAX_ROWS): a tile of the last band with v_t <= tight_rows valid rows is
//     read as its valid face rows only (two reads of v_t face rows for v_t <= 16; faces 0-1 whole plus two reads of
//     v_t - 16 face rows otherwise) instead of one span from offset 0 that carries face 0's padding rows. 0: the span.
//
// Helper note: no kernel_lib helper applies — this is a raw byte move of partial-tile spans out of DRAM pages, never
// unpacked (op_design.md, "Helpers considered and rejected").

#include "api/dataflow/dataflow_api.h"
#include "index_copy_rows_args.hpp"
#include "index_copy_rows_store.hpp"
#include "partial_tile.hpp"

#include "aten_scatter_args.hpp"

using namespace index_copy_rows;
namespace rct = aten_scatter::src_reader_ct;
namespace tail = aten_scatter::reader_tail;

void kernel_main() {
    constexpr uint32_t cb_src_block = get_compile_time_arg_val(rct::CB_SRC_BLOCK);
    constexpr uint32_t tile_bytes = get_compile_time_arg_val(rct::TILE_BYTES);
    constexpr uint32_t face_bytes = get_compile_time_arg_val(rct::FACE_BYTES);
    constexpr uint32_t face_row_bytes = get_compile_time_arg_val(rct::FACE_ROW_BYTES);
    constexpr bool whole_tiles = get_compile_time_arg_val(rct::WHOLE_TILES) != 0;  // outer: every tile written whole
    constexpr bool partial = get_compile_time_arg_val(rct::PARTIAL) != 0;          // partial_tiles: padding to zero
    constexpr auto src_args = TensorAccessorArgs<rct::COUNT>();
    constexpr uint32_t rows_ct = src_args.next_compile_time_args_offset();  // Refinement 6 (rows; outer: 0s)
    constexpr bool split_writes = get_compile_time_arg_val(rows_ct + tail::SPLIT_WRITES) != 0;
    constexpr uint32_t tight_rows = get_compile_time_arg_val(rows_ct + tail::TIGHT_ROWS);
    constexpr uint32_t cb_index_entries = get_compile_time_arg_val(rows_ct + tail::CB_INDEX_ENTRIES);
    constexpr uint32_t cb_index_ready = get_compile_time_arg_val(rows_ct + tail::CB_INDEX_READY);
    constexpr uint32_t cb_index_free = get_compile_time_arg_val(rows_ct + tail::CB_INDEX_FREE);
    constexpr uint32_t index_face_bytes = get_compile_time_arg_val(rows_ct + tail::INDEX_FACE_BYTES);
    constexpr uint32_t index_face_row_bytes = get_compile_time_arg_val(rows_ct + tail::INDEX_FACE_ROW_BYTES);
    constexpr bool posted = get_compile_time_arg_val(rows_ct + tail::POSTED) != 0;
    [[maybe_unused]] constexpr auto x_args = TensorAccessorArgs<rows_ct + tail::COUNT>();
    static_assert(!(split_writes && whole_tiles), "the write split is the rows variant's");

    constexpr uint32_t face_rows = face_bytes / face_row_bytes;  // 16
    constexpr uint32_t tile_rows = 2 * face_rows;                // 32

    const uint32_t core_src_tiles = get_arg_val<uint32_t>(core_arg::core_src_tiles);
    if (core_src_tiles == 0) {
        return;  // a launch-rectangle core with no work: no CB operations at all
    }
    const uint32_t g_begin = get_arg_val<uint32_t>(core_arg::g_begin);

    const uint32_t src_addr = get_common_arg_val<uint32_t>(reader_arg::src_addr);
    const uint32_t n = get_common_arg_val<uint32_t>(reader_arg::src_rows);
    const uint32_t Ht_s = get_common_arg_val<uint32_t>(reader_arg::src_tile_rows);
    const uint32_t Wt = get_common_arg_val<uint32_t>(reader_arg::src_tile_cols);
    const uint32_t block_src_tiles = get_common_arg_val<uint32_t>(reader_arg::block_src_tiles);
    const uint32_t cols_valid = get_common_arg_val<uint32_t>(reader_arg::src_cols_valid);

    const auto src = TensorAccessor(src_args, src_addr, tile_bytes);

    // Valid-row span of a src tile with v valid rows: rows 0..v-1 of faces 0/1 (v <= 16) or all of faces 0/1 plus
    // rows 0..v-17 of faces 2/3. Rows j >= v (src's padding) are never written to x (the writer addresses j < v only).
    // Bands t < Ht_s - 1 are full (32 rows); only the last band of each matrix can be partial.
    const uint32_t v_last = band_valid_rows(n, Ht_s - 1, tile_rows);
    const uint32_t span_full = tile_bytes;
    const uint32_t span_last = v_last == tile_rows   ? tile_bytes
                               : v_last <= face_rows ? face_bytes + v_last * face_row_bytes
                                                     : 3 * face_bytes + (v_last - face_rows) * face_row_bytes;

    // tight_rows: the last band's valid face rows only (DRAM reads at tile offsets 0 / 1-3 faces: multiples of 64)
    const bool tight_last = tight_rows != 0 && v_last <= tight_rows && v_last < tile_rows;
    auto read_tile = [&](uint32_t g, uint32_t l1, bool last_band) {
        if constexpr (tight_rows != 0) {
            if (last_band && tight_last) {
                if (v_last <= face_rows) {
                    noc_async_read(src.get_noc_addr(g), l1, v_last * face_row_bytes);
                    noc_async_read(src.get_noc_addr(g, face_bytes), l1 + face_bytes, v_last * face_row_bytes);
                } else {
                    const uint32_t lower = (v_last - face_rows) * face_row_bytes;
                    noc_async_read(src.get_noc_addr(g), l1, 2 * face_bytes);
                    noc_async_read(src.get_noc_addr(g, 2 * face_bytes), l1 + 2 * face_bytes, lower);
                    noc_async_read(src.get_noc_addr(g, 3 * face_bytes), l1 + 3 * face_bytes, lower);
                }
                return;
            }
        }
        noc_async_read(src.get_noc_addr(g), l1, last_band ? span_last : span_full);
    };

    const uint32_t blocks = num_blocks(core_src_tiles, block_src_tiles);

    // load_src_block over the core's blocks; `after_issue(block)` runs while the block's src reads are in flight,
    // `after_push(block, block_l1)` once the block is visible to the writer.
    auto load_blocks = [&](auto&& after_issue, auto&& after_push) {
        // Walk (t, c) of the current tile incrementally: g's band and column, without a division per tile.
        uint32_t g = g_begin;
        uint32_t c = g_begin % Wt;
        uint32_t t = (g_begin / Wt) % Ht_s;

        for (uint32_t block = 0; block < blocks; ++block) {
            const uint32_t extent = block_extent(core_src_tiles, block_src_tiles, block);

            // load_src_block
            uint32_t block_l1;
            {
                ROWS_ZONE("R_LOAD");
                cb_reserve_back(cb_src_block, block_src_tiles);
                block_l1 = get_write_ptr(cb_src_block);
                const uint32_t t_first = t, c_first = c;
                uint32_t l1 = block_l1;
                for (uint32_t i = 0; i < extent; ++i) {
                    read_tile(g, l1, t == Ht_s - 1);
                    l1 += tile_bytes;
                    ++g;
                    if (++c == Wt) {
                        c = 0;
                        if (++t == Ht_s) {
                            t = 0;
                        }
                    }
                }
                after_issue(block);
                noc_async_read_barrier();
                if constexpr (partial) {
                    // zero_tile_padding over the block's tiles of the last tile row / column
                    uint32_t tz = t_first, cz = c_first;
                    for (uint32_t i = 0; i < extent; ++i) {
                        const bool last_col = cz + 1 == Wt;
                        const bool last_row = tz + 1 == Ht_s;
                        if ((last_col && cols_valid < tile_rows) || (whole_tiles && last_row && v_last < tile_rows)) {
                            partial_tile::zero_padding<face_bytes, face_row_bytes>(
                                block_l1 + i * tile_bytes,
                                last_row ? v_last : tile_rows,
                                last_col ? cols_valid : tile_rows,
                                whole_tiles);
                        }
                        if (++cz == Wt) {
                            cz = 0;
                            if (++tz == Ht_s) {
                                tz = 0;
                            }
                        }
                    }
                    noc_async_read_barrier();  // the NoC zeros landed (Noc::write_zeros_l1_barrier)
                    invalidate_l1_cache();     // the zeroing stores reach L1 before the writer's NoC reads the tiles
                }
                cb_push_back(cb_src_block, block_src_tiles);
            }
            after_push(block, block_l1);
        }
    };

    if constexpr (split_writes) {
        // The second share of the block's writes (the writer's common args follow the reader's).
        const auto x =
            TensorAccessor(x_args, get_common_arg_val<uint32_t>(reader_arg::count + common_arg::x_addr), tile_bytes);
        RowsStore<
            tile_bytes,
            face_bytes,
            face_row_bytes,
            index_face_bytes,
            index_face_row_bytes,
            /*src_is_value=*/false,
            partial,
            posted,
            Share::second>
            store;  // set up while block 0's src reads are in flight
        load_blocks(
            [&](uint32_t block) {
                if (block == 0) {
                    store.init(reader_arg::count, get_write_ptr(cb_index_entries), 0);
                }
            },
            [&](uint32_t block, uint32_t block_l1) {
                cb_wait_front(cb_index_ready, 1);  // the writer's slots of this block landed
                invalidate_l1_cache();             // the NoC rewrote them (a previous block's lines may be cached)
                if (store.split_block(block)) {
                    ROWS_ZONE("R_STORE");
                    store.store_rows_block(x, block, block_l1, true);
                    store.flush_block();  // the writes left L1 before this RISC refills a page
                }
                cb_pop_front(cb_index_ready, 1);
                if (block + 1 < blocks) {  // done with the slots: the writer may load the next block's
                    cb_reserve_back(cb_index_free, 1);
                    cb_push_back(cb_index_free, 1);
                }
            });
        ROWS_ZONE("R_WRITE_BARRIER");
        noc_async_write_barrier();
    } else {
        load_blocks([](uint32_t) {}, [](uint32_t, uint32_t) {});
    }
}
