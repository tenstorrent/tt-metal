// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0

// aten_scatter, variant index_copy_rows — writer (BRISC, NoC1).
//
// Per block of `block_src_tiles` src tiles (op_design.md, "Block schedule"; the block operations live in
// index_copy_rows_store.hpp, shared with the reader when it takes half of the writes):
//   load_index_block  — the index face rows of every band the block touches -> cb_index_entries (writer scratch: one
//                       32-entry slot per band; face 0 row 0 = entries 0..15, face 1 row 0 = entries 16..31, the
//                       latter read only when the band has > 16 entries). One read barrier per block. Issued for
//                       block i+1 right after block i's writes are issued, inside block i's write flush.
//   plan_band_writes  — per band segment (consecutive tiles of the block sharing one (matrix, band)), entries clamped
//                       to [0, H - 1] (signed) as they are read, the whole-tile test and the runs, each computed once
//                       and applied to every tile column of the segment this RISC stores.
//   store_rows_block  — straight from cb_src_block into x (no output CB): one tile_bytes write per tile for an
//                       aligned band of 32 consecutive positions, else per run per tile column two face-row-run writes
//                       (faces f and f+1), or one for a run of a whole half. One flush + one pop per block; one write
//                       barrier per kernel.
//
// Refinement 6, CT `share` (host knob ROWS_SPLIT_WRITES): Share::all — this RISC issues every write of the block;
// Share::first — a block whose estimated writes reach `split_min_writes` is split: the reader RISC issues the second
// half of each band segment's tile columns after its reads (catalog `split_reader`: the writer RISC was issue-bound on
// many-run cells). The reader reads this kernel's index slots in place once they landed (cb_index_ready) and hands
// them back before they are reloaded (cb_index_free); both RISCs reach the same per-block answer from the same entries.
// CT `posted` (ROWS_POSTED_WRITES): posted data writes plus a non-posted fence per DRAM bank
// (index_copy_rows_store.hpp).
//
// Only src rows j < v_t are ever addressed (src's padding never reaches x), only entries j < v_t are ever read as a
// position (the index's padding is never used), and x is never read (written rows are whole face rows, 16-B aligned).
//
// value_src (R2, CT src_is_value): a Python-number src. No reader runs; this kernel fills one tile of cb_src_block with
// the value's bits once (kernel_lib fill_l1_range, in the shadow of the first index read) and every write takes its
// bytes from that tile (source stride 0 instead of tile_bytes). No cb_src_block wait / pop.
//
// partial_tiles (R5): a row width W ending mid-tile leaves Wv = W - 32 (Wt - 1) valid columns in the last tile column.
// Its tiles' padding columns arrive zeroed (the reader; for a number src the second tile of cb_src_block, the value in
// columns < Wv and zeros past them). With Wv <= 16 its right faces hold no valid column and are never written (a run
// writes face f only; a whole tile goes as faces 0 and 2), so x keeps its own padding there.
//
// Helper note: no kernel_lib helper applies to the moves — raw byte moves of face rows into DRAM tiles in place; any
// unpack/pack path would rewrite NaN payloads / subnormals / -0.0 (op_design.md, "Helpers considered and rejected").

#include <cstdint>

#include "api/dataflow/dataflow_api.h"
#include "index_copy_rows_args.hpp"
#include "index_copy_rows_store.hpp"
#include "partial_tile.hpp"
#include "ttnn/cpp/ttnn/kernel_lib/l1_helpers.hpp"

#include "aten_scatter_args.hpp"

using namespace index_copy_rows;
namespace wct = aten_scatter::src_writer_ct;
namespace tail = aten_scatter::rows_writer_tail;

void kernel_main() {
    constexpr uint32_t cb_src_block = get_compile_time_arg_val(wct::CB_SRC_BLOCK);
    constexpr uint32_t cb_index_entries = get_compile_time_arg_val(wct::CB_INDEX_ENTRIES);
    constexpr uint32_t tile_bytes = get_compile_time_arg_val(wct::TILE_BYTES);
    constexpr uint32_t face_bytes = get_compile_time_arg_val(wct::FACE_BYTES);
    constexpr uint32_t face_row_bytes = get_compile_time_arg_val(wct::FACE_ROW_BYTES);
    constexpr uint32_t index_tile_bytes = get_compile_time_arg_val(wct::INDEX_TILE_BYTES);
    constexpr uint32_t index_face_bytes = get_compile_time_arg_val(wct::INDEX_FACE_BYTES);
    constexpr uint32_t index_face_row_bytes = get_compile_time_arg_val(wct::INDEX_FACE_ROW_BYTES);
    constexpr bool src_is_value = get_compile_time_arg_val(wct::SRC_IS_VALUE) != 0;
    constexpr bool partial_cols = get_compile_time_arg_val(wct::PARTIAL) != 0;  // partial_tiles: W ends mid-tile
    constexpr auto index_args = TensorAccessorArgs<wct::COUNT>();
    constexpr auto x_args = TensorAccessorArgs<index_args.next_compile_time_args_offset()>();
    constexpr uint32_t rows_ct = x_args.next_compile_time_args_offset();  // the rows-only CT args
    constexpr Share share = static_cast<Share>(get_compile_time_arg_val(rows_ct + tail::SHARE));
    constexpr bool posted = get_compile_time_arg_val(rows_ct + tail::POSTED) != 0;
    constexpr uint32_t cb_index_ready = get_compile_time_arg_val(rows_ct + tail::CB_INDEX_READY);
    constexpr uint32_t cb_index_free = get_compile_time_arg_val(rows_ct + tail::CB_INDEX_FREE);

    constexpr uint32_t face_rows = face_bytes / face_row_bytes;  // 16
    constexpr uint32_t tile_rows = 2 * face_rows;                // 32
    constexpr uint32_t elem_bytes = face_row_bytes / face_rows;

    if (get_arg_val<uint32_t>(core_arg::core_src_tiles) == 0) {
        return;  // a launch-rectangle core with no work: no CB operations at all
    }
    const uint32_t index_addr = get_common_arg_val<uint32_t>(common_arg::index_addr);
    const uint32_t x_addr = get_common_arg_val<uint32_t>(common_arg::x_addr);
    const uint32_t value_bits = get_common_arg_val<uint32_t>(common_arg::value_bits);
    // value_src: the last tile column's source tile (value in columns < Wv, zeros past them)
    const uint32_t value_last_l1 = get_write_ptr(cb_src_block) + (partial_cols ? tile_bytes : 0);

    const auto index = TensorAccessor(index_args, index_addr, index_tile_bytes);
    const auto x = TensorAccessor(x_args, x_addr, tile_bytes);

    RowsStore<
        tile_bytes,
        face_bytes,
        face_row_bytes,
        index_face_bytes,
        index_face_row_bytes,
        src_is_value,
        partial_cols,
        posted,
        share>
        store;
    store.init(0, get_write_ptr(cb_index_entries), value_last_l1);
    const uint32_t blocks = store.blocks();

    if constexpr (src_is_value) {
        if constexpr (partial_cols) {  // the last tile column's source tile: zeros first (NoC), the value over them
            Noc().async_write_zeros(CoreLocalMem<uint32_t>(value_last_l1), tile_bytes);
            noc_async_read_barrier();
        }
    }
    store.issue_index_block(index, 0);
    if constexpr (src_is_value) {
        // value_src: the source tile(s), filled while the first index read is in flight
        dataflow_kernel_lib::fill_l1_range<elem_bytes>(get_write_ptr(cb_src_block), tile_bytes, value_bits);
        if constexpr (partial_cols) {
            partial_tile::fill_valid<face_bytes, face_row_bytes>(value_last_l1, tile_rows, store.Wv, value_bits);
        }
    }
    for (uint32_t block = 0; block < blocks; ++block) {
        {
            ROWS_ZONE("W_INDEX_WAIT");
            noc_async_read_barrier();
            invalidate_l1_cache();  // the NoC may have rewritten slots this RISC read for the previous block
        }
        if constexpr (share == Share::first) {  // the reader reads these slots in place
            cb_reserve_back(cb_index_ready, 1);
            cb_push_back(cb_index_ready, 1);
        }
        const bool split = store.split_block(block);  // in the shadow of the src wait
        if constexpr (!src_is_value) {
            ROWS_ZONE("W_SRC_WAIT");
            cb_wait_front(cb_src_block, store.block_src_tiles);
        }
        {
            ROWS_ZONE("W_STORE");
            store.store_rows_block(x, block, get_read_ptr(cb_src_block), split);
        }
        if (block + 1 < blocks) {
            if constexpr (share == Share::first) {  // the reader is done with this block's slots
                cb_wait_front(cb_index_free, 1);
                cb_pop_front(cb_index_free, 1);
            }
            store.issue_index_block(index, block + 1);  // positions are consumed at issue time: the slots are free
        }
        if constexpr (!src_is_value) {
            ROWS_ZONE("W_FLUSH");
            store.flush_block();  // the reader may refill these pages only after the writes left L1
            cb_pop_front(cb_src_block, store.block_src_tiles);
        }
    }
    if constexpr (src_is_value) {
        store.flush_block();  // posted: the fence writes
    }
    ROWS_ZONE("W_WRITE_BARRIER");
    noc_async_write_barrier();
}
