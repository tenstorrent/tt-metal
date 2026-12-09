// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0

// aten_scatter, variant index_copy_outer (regime outer_tile_move) — writer (BRISC, NoC1).
//
// The src-tile split and its reader are index_copy_rows' (index_copy_rows_reader.cpp, the same cb_src_block
// handshake: one wait / pop of the nominal `block_src_tiles` per block). Only the destination map differs: along a
// dim before the last two with x's last two dims tile-aligned, every src tile is a whole x tile —
//   src page g = (a * n + k) * slice_tiles + s  ->  x page (a * D + clamp(index[k])) * slice_tiles + s
// (a: the dims before dim, k: the entry, s: the tile inside one slice). One entry per slice, one tile_bytes write per
// src tile.
//
// Per block (op_design.md, "Block schedule", outer row):
//   load_index_block  — the index bands (32-entry slots: face 0 row 0, and face 1 row 0 iff the band has > 16
//                       entries) of the block's slices, in slice order, a new slot only when the band changes. One read
//                       barrier per block, issued while the reader's src reads are in flight.
//   store_tiles_block — clamp each slice's entry once (signed, before any address), then one whole-tile write per src
//                       tile straight from cb_src_block into x. One writes_flushed + one pop per block; one write
//                       barrier per kernel.
//
// value_src (R2, CT src_is_value): a Python-number src. No reader runs; this kernel fills one tile of cb_src_block with
// the value's bits once (kernel_lib fill_l1_range, in the shadow of the first index read) and every whole-tile write
// takes it as its source (source stride 0). No cb_src_block wait / pop.
//
// partial_tiles (R5): matrices ending mid-tile (Hv valid rows in the last tile row, Wv valid columns in the last tile
// column). A src tensor's tiles arrive with their padding zeroed (the reader, CT whole_tiles). For a number src
// cb_src_block holds four source tiles, variant = (last tile row ? 1 : 0) + (last tile column ? 2 : 0): the value over
// the variant's valid part, zeros elsewhere (NoC zeros first, then partial_tile::fill_valid); each tile's write takes
// its variant's.
//
// Helper note: no kernel_lib helper applies to the moves — raw whole-tile byte moves into DRAM pages in place; any
// unpack/pack path would rewrite NaN payloads / subnormals / -0.0 (op_design.md, "Helpers considered and rejected").

#include <cstdint>

#include "api/dataflow/dataflow_api.h"
#include "index_copy_rows_args.hpp"
#include "partial_tile.hpp"
#include "ttnn/cpp/ttnn/kernel_lib/l1_helpers.hpp"

#include "aten_scatter_args.hpp"

using namespace index_copy_rows;
namespace wct = aten_scatter::src_writer_ct;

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
    constexpr bool partial = get_compile_time_arg_val(wct::PARTIAL) != 0;  // partial_tiles: a matrix ends mid-tile
    constexpr auto index_args = TensorAccessorArgs<wct::COUNT>();
    constexpr auto x_args = TensorAccessorArgs<index_args.next_compile_time_args_offset()>();

    constexpr uint32_t entries_per_face_row = index_face_row_bytes / sizeof(int32_t);  // 16
    constexpr uint32_t slot_entries = 2 * entries_per_face_row;                        // 32: one index band
    constexpr uint32_t slot_bytes = 2 * index_face_row_bytes;                          // 128
    constexpr uint32_t elem_bytes = face_row_bytes / (face_bytes / face_row_bytes);
    constexpr uint32_t src_stride = src_is_value ? 0 : tile_bytes;  // source bytes of consecutive tiles

    const uint32_t core_src_tiles = get_arg_val<uint32_t>(core_arg::core_src_tiles);
    if (core_src_tiles == 0) {
        return;  // a launch-rectangle core with no work: no CB operations at all
    }
    const uint32_t g_begin = get_arg_val<uint32_t>(core_arg::g_begin);

    const uint32_t index_addr = get_common_arg_val<uint32_t>(outer_arg::index_addr);
    const uint32_t x_addr = get_common_arg_val<uint32_t>(outer_arg::x_addr);
    const uint32_t n = get_common_arg_val<uint32_t>(outer_arg::n);
    const uint32_t D = get_common_arg_val<uint32_t>(outer_arg::D);
    const uint32_t slice_tiles = get_common_arg_val<uint32_t>(outer_arg::slice_tiles);
    const uint32_t block_src_tiles = get_common_arg_val<uint32_t>(outer_arg::block_src_tiles);
    const uint32_t value_bits = get_common_arg_val<uint32_t>(outer_arg::value_bits);
    const uint32_t Ht = get_common_arg_val<uint32_t>(outer_arg::Ht);
    const uint32_t Wt = get_common_arg_val<uint32_t>(outer_arg::Wt);
    const uint32_t Hv = get_common_arg_val<uint32_t>(outer_arg::Hv);
    const uint32_t Wv = get_common_arg_val<uint32_t>(outer_arg::Wv);
    constexpr uint32_t tile_dim = partial_tile::TILE_DIM;
    // value_src variant of a tile: its tile row / column ends mid-tile (bit 0 / bit 1); 0 for an aligned matrix
    const uint32_t row_bit = Hv < tile_dim ? 1u : 0u;
    const uint32_t col_bit = Wv < tile_dim ? 2u : 0u;

    const auto index = TensorAccessor(index_args, index_addr, index_tile_bytes);
    const auto x = TensorAccessor(x_args, x_addr, tile_bytes);

    const uint32_t entries_l1 = get_write_ptr(cb_index_entries);  // raw scratch: this kernel owns both ends
    volatile tt_l1_ptr int32_t* entries = reinterpret_cast<volatile tt_l1_ptr int32_t*>(entries_l1);
    const int32_t d_last = static_cast<int32_t>(D) - 1;
    const uint32_t blocks = num_blocks(core_src_tiles, block_src_tiles);

    if constexpr (src_is_value && partial) {  // the variant tiles: zeros first (NoC), the value over them below
        Noc().async_write_zeros(CoreLocalMem<uint32_t>(get_write_ptr(cb_src_block) + tile_bytes), 3 * tile_bytes);
        noc_async_read_barrier();
    }
    for (uint32_t block = 0; block < blocks; ++block) {
        const uint32_t first = g_begin + block * block_src_tiles;
        const uint32_t extent = block_extent(core_src_tiles, block_src_tiles, block);
        const uint32_t q_first = first / slice_tiles;  // slice = a * n + k
        const uint32_t q_last = (first + extent - 1) / slice_tiles;

        // load_index_block: one slot per band change along the block's slices (k wraps to 0 at the next a).
        {
            uint32_t slot = 0;
            uint32_t prev_band = 0xFFFFFFFFu;
            for (uint32_t q = q_first; q <= q_last; ++q) {
                const uint32_t band = (q % n) / slot_entries;
                if (band == prev_band) {
                    continue;
                }
                const uint32_t slot_l1 = entries_l1 + slot * slot_bytes;
                noc_async_read(index.get_noc_addr(band), slot_l1, index_face_row_bytes);
                if (band_valid_rows(n, band, slot_entries) > entries_per_face_row) {
                    noc_async_read(
                        index.get_noc_addr(band, index_face_bytes),
                        slot_l1 + index_face_row_bytes,
                        index_face_row_bytes);
                }
                prev_band = band;
                ++slot;
            }
        }
        if (src_is_value && block == 0) {
            // value_src: the source tile(s), filled while the first index read is in flight
            const uint32_t value_l1 = get_write_ptr(cb_src_block);
            dataflow_kernel_lib::fill_l1_range<elem_bytes>(value_l1, tile_bytes, value_bits);
            for (uint32_t variant = 1; partial && variant < 4; ++variant) {
                if ((variant & ~(row_bit | col_bit)) != 0) {
                    continue;  // a variant no tile takes
                }
                partial_tile::fill_valid<face_bytes, face_row_bytes>(
                    value_l1 + variant * tile_bytes,
                    (variant & 1u) ? Hv : tile_dim,
                    (variant & 2u) ? Wv : tile_dim,
                    value_bits);
            }
        }
        noc_async_read_barrier();
        invalidate_l1_cache();  // the NoC may have rewritten slots this RISC read for the previous block

        // store_tiles_block: walk (a, k, s) of the block's tiles incrementally.
        uint32_t k = q_first % n;
        uint32_t a = q_first / n;
        uint32_t s = first % slice_tiles;
        uint32_t slot = 0;
        uint32_t band = k / slot_entries;
        auto position = [&]() -> uint32_t {  // clamp(index[k]), signed, before any address
            const int32_t e = entries[slot * slot_entries + k % slot_entries];
            return static_cast<uint32_t>(e < 0 ? 0 : (e > d_last ? d_last : e));
        };
        uint32_t page = (a * D + position()) * slice_tiles + s;

        if constexpr (!src_is_value) {
            cb_wait_front(cb_src_block, block_src_tiles);
        }
        uint32_t l1 = get_read_ptr(cb_src_block);
        // value_src: the tile's (row, column) inside its matrix picks its source variant
        uint32_t tc = s % Wt;
        uint32_t tr = (s / Wt) % Ht;
        for (uint32_t i = 0; i < extent; ++i) {
            if constexpr (src_is_value && partial) {
                const uint32_t variant = (tr + 1 == Ht ? row_bit : 0u) | (tc + 1 == Wt ? col_bit : 0u);
                noc_async_write(l1 + variant * tile_bytes, x.get_noc_addr(page), tile_bytes);
                if (++tc == Wt) {
                    tc = 0;
                    if (++tr == Ht) {
                        tr = 0;
                    }
                }
            } else {
                noc_async_write(l1, x.get_noc_addr(page), tile_bytes);
            }
            l1 += src_stride;
            ++page;
            if (++s == slice_tiles) {  // the next slice: the next entry (and the next a after the last entry)
                s = 0;
                if (++k == n) {
                    k = 0;
                    ++a;
                }
                const uint32_t next_band = k / slot_entries;
                if (next_band != band) {
                    band = next_band;
                    ++slot;
                }
                if (i + 1 < extent) {
                    page = (a * D + position()) * slice_tiles;
                }
            }
        }
        if constexpr (!src_is_value) {
            noc_async_writes_flushed();  // the reader may refill these pages only after the writes left L1
            cb_pop_front(cb_src_block, block_src_tiles);
        }
    }
    noc_async_write_barrier();
}
