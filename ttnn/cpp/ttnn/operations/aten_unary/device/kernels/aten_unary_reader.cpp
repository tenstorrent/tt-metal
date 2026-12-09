// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0

// aten_unary — reader kernel (NCRISC, NoC0): load_block.
//
// This core owns the contiguous range [start_tile, start_tile + core_tiles) of the folded tile axis
// (image x tile_row x tile_col, contiguous in interleaved page order). It walks that range in blocks of block_tiles
// tiles. Per block: 1 cb_reserve_back(block_tiles), then ALL block_extent page reads are issued back to back (the NoC
// never idles inside a block), then the block is released to compute in groups of release_tiles tiles: each group's
// reads carry their own NoC transaction id, and the reader waits on just that id before pushing the group. With
// release_tiles == block_tiles this is the one-barrier-per-block reader; with release_tiles == 1 compute starts on
// the first tile as soon as it lands instead of waiting for the whole block (op_design.md, Perf lamps: "per-tile push
// via read transaction IDs"). Transaction ids cycle through 1..NOC_MAX_TRANSACTION_ID; groups sharing an id are
// simply retired together (the wait is in issue order, so it only over-waits).
//
// Issue order (R3, CT arg bank_stagger): inside each block the tiles are issued in the order of
// aten_unary::for_each_block_tile — block tiles rotation .. block_extent-1, then 0 .. rotation-1, rotation = core index
// mod block_tiles (host) — so cores whose blocks start on the same DRAM bank issue their first reads to different
// banks. Issue slot s lands in CB page s; compute is order-agnostic and the writer walks the same order. bank_stagger =
// 0 (and every block of one tile) is the natural page order.
//
// Ring-wrap: the CB holds cb_depth * block_tiles pages. Every block except the core's last pushes exactly block_tiles
// pages in total (in groups), so a block always starts on a block boundary and the write pointer lands exactly on
// fifo_limit. The final block pushes last_block_extent (<= block_tiles) pages and is the last handshake on this CB.
//
// edge_tile_stream (R2, CT arg has_edge_tiles): the same loop nest, plus a position cursor (aten_unary_edge_tiles.hpp)
// so each tile reads only the faces that hold logical data — one read per contiguous face run: faces {0..3} (interior
// tile, = the whole page), {0,1} (rows_valid <= 16), {0} (rows and columns <= 16), or faces 0 and 2 as two reads
// (cols_valid <= 16 < rows_valid). Face offsets are multiples of 512 B (bf16) / 1 KiB (f32, int32), DRAM-aligned, and
// land at the same offsets in the CB page. Skipped faces keep stale CB bytes; compute runs on them and the writer
// zero-fills every padding element of the output tile, so nothing read or left here can reach the output padding.
// has_edge_tiles = 0 (tile_aligned) compiles the Phase-0 whole-page reader unchanged.
//
// Raw dataflow API: no kernel_lib dataflow helper streams interleaved DRAM pages into a CB (op_design.md, "Helpers
// considered and rejected"); the transaction-id tag/wait pair is the kernel_lib helper
// (dataflow_kernel_lib::set_read_trid / async_read_barrier_with_trid).
//
// Sub-tile units (R7 half_tile_units, Perf 1, CT arg unit_shift = 1 / 2): the work unit is HALF a tile (faces 0-1 or
// 2-3, a contiguous half page) or a QUARTER (one face), so the busiest core of a compute-bound cell at a ragged tile
// count carries ceil(2T / cores) halves (ceil(4T / cores) quarters) instead of ceil(T / cores) tiles. Every tile count
// below (start_tile, core_tiles, block_tiles, release_tiles, lead_tiles) then counts units; each unit still takes one
// whole CB page and its data lands at the page's front, where compute runs VectorMode::R / None. unit_shift = 0
// compiles the per-tile reader unchanged.
// Perf 2 (edge_subtile_units): sub-tile units on edge_tile_stream too. The unit cursor (aten_unary::EdgeUnitCursor)
// walks the unit axis with every empty unit dropped; each unit reads its logical faces from its tile at offset
// sub * unit_bytes; start_tile is then the core's first unit's tile page and start_sub (the last RT arg) its unit.
//
// Runtime args (aten_unary_args.hpp): per core, the edge cursor's position (start_row, start_col), start_tile,
// core_tiles, rotation (read only when bank_stagger), start_sub; common, the edge cursor's image geometry
// (tensor_row_tiles, tensor_col_tiles, last_row_valid, last_col_valid), src_addr, block_tiles, release_tiles,
// lead_tiles, dst_addr, window_groups.
// Compile-time args: cb_input_tiles, has_edge_tiles, bank_stagger, empty_faces_by_reader, cb_zero_faces, unit_shift,
// has_row_tails, stage_column_tails (row_tail_zero_page: the zero spans this kernel issues under
// empty_faces_by_reader), TensorAccessorArgs(x), TensorAccessorArgs(y).

#include <cstdint>

#include "api/dataflow/dataflow_api.h"
#include "api/dataflow/dataflow_buffer.h"
#include "ttnn/cpp/ttnn/kernel_lib/local_copy_helpers_dataflow.hpp"
#include "ttnn/cpp/ttnn/kernel_lib/perf_instrumentation.hpp"

#include "aten_unary_args.hpp"
#include "aten_unary_edge_tiles.hpp"

// Transaction ids 1..NOC_MAX_TRANSACTION_ID in cycle (0 = untagged).
FORCE_INLINE uint32_t next_trid(uint32_t trid) { return trid == NOC_MAX_TRANSACTION_ID ? 1 : trid + 1; }

// Release the next `tiles` issued tiles of the block to compute, group by group in issue order: wait on each group's
// transaction id, push the group. `trid` is the id of the last group released (0 before the block's first).
FORCE_INLINE void release_groups(
    const Noc& noc, uint32_t cb_input_tiles, uint32_t tiles, uint32_t release_tiles, uint32_t& trid) {
    while (tiles > 0) {
        const uint32_t group_extent = tiles < release_tiles ? tiles : release_tiles;
        trid = next_trid(trid);
        MaybeDeviceZoneScope("reader_land");  // wait for this group's reads to land + push (per release group)
        dataflow_kernel_lib::async_read_barrier_with_trid(noc, trid);
        cb_push_back(cb_input_tiles, group_extent);
        tiles -= group_extent;
    }
}

template <
    bool has_edge_tiles,
    bool empty_faces_by_reader,
    uint32_t unit_shift,
    bool has_row_tails,
    bool stage_column_tails,
    typename Accessor,
    typename OutAccessor,
    typename UnitCursor>
FORCE_INLINE void load_block(
    const Noc& noc,
    uint32_t cb_input_tiles,
    const Accessor& src,
    const OutAccessor& dst,
    uint32_t zero_faces_addr,
    uint32_t page_bytes,
    uint32_t first_tile,
    uint32_t block_extent,
    uint32_t block_tiles,
    uint32_t release_tiles,
    uint32_t lead_tiles,
    uint32_t window_groups,
    uint32_t rotation,
    aten_unary::EdgeTileCursor& cursor,
    UnitCursor& unit_cursor) {
    {
        MaybeDeviceZoneScope("reader_reserve");  // back-pressure: compute has not freed the block's pages yet
        cb_reserve_back(cb_input_tiles, block_tiles);
    }
    const uint32_t l1_block_base = get_write_ptr(cb_input_tiles);
    const uint32_t face_bytes = page_bytes / aten_unary::FACES_PER_TILE;
    [[maybe_unused]] const uint32_t unit_bytes = page_bytes >> unit_shift;  // half_tile_units: half a page
    [[maybe_unused]] const UnitCursor block_cursor = unit_cursor;           // the block's first unit (edge_tile_stream)

    // Issue every read of the block (issue order: for_each_block_tile); the tiles of release group g carry transaction
    // id g (cycled). Issue slot s lands in CB page s, which is the order compute and the writer consume.
    // Read lead (R6, lead_tiles > 0: the core's first block only): the first lead_tiles tiles (whole release groups) go
    // out alone and are released before the rest of the block is issued.
    // Read window (R7, window_groups > 0): at most window_groups release groups in flight; opening one more first waits
    // for and releases the oldest. Every core's next tile then queues at the DRAM banks ahead of every core's later
    // ones, instead of the whole block landing as one grid-wide burst in which each core's second tile is as late as
    // its last.
    uint32_t trid = 0;
    uint32_t release_trid = 0;
    uint32_t tiles_left_in_group = 0;
    uint32_t issued = 0;    // tiles of this block issued
    uint32_t released = 0;  // tiles of this block released to compute
    {
        // Issue loop of the block (address generation + NoC read commands); the lead / window releases inside it are
        // nested reader_land zones.
        MaybeDeviceZoneScope("reader_issue");
        // Per issue slot: the lead / window releases, then the slot's release-group transaction id (written out in
        // each walk's lambda: a shared nested lambda capturing these counters by reference keeps them in memory).
#define ATEN_UNARY_OPEN_SLOT(slot)                                                           \
    if ((slot) == lead_tiles && (slot) != 0) {                                               \
        release_groups(noc, cb_input_tiles, lead_tiles, release_tiles, release_trid);        \
        released = lead_tiles;                                                               \
    }                                                                                        \
    if (tiles_left_in_group == 0) {                                                          \
        if (window_groups != 0 && issued - released == window_groups * release_tiles) {      \
            release_groups(noc, cb_input_tiles, release_tiles, release_tiles, release_trid); \
            released += release_tiles;                                                       \
        }                                                                                    \
        trid = next_trid(trid);                                                              \
        dataflow_kernel_lib::set_read_trid(noc, trid);                                       \
        tiles_left_in_group = release_tiles;                                                 \
    }
        if constexpr (has_edge_tiles) {
            // edge_tile_stream (tiles, or edge_subtile_units' halves / quarters): the unit's logical faces, one read
            // per contiguous run, from its tile at offset sub * unit_bytes to the front of its CB page.
            aten_unary::for_each_block_unit(
                unit_cursor, block_extent, rotation, [&](uint32_t slot, aten_unary::EdgeUnit unit) {
                    ATEN_UNARY_OPEN_SLOT(slot)
                    [[maybe_unused]] const uint32_t l1_write_addr = l1_block_base + slot * page_bytes;
#ifndef ATEN_UNARY_ABLATE_READS
                    const uint32_t unit_offset = unit_shift == 0 ? 0 : unit.sub * unit_bytes;
                    aten_unary::for_each_logical_face_run(
                        face_bytes, unit.rows, unit.cols, [&](uint32_t offset, uint32_t bytes) {
                            noc_async_read(
                                src.get_noc_addr(unit.tile, unit_offset + offset), l1_write_addr + offset, bytes);
                        });
#endif
                    ++issued;
                    --tiles_left_in_group;
                });
        } else {
            aten_unary::for_each_block_tile<false>(
                cursor,
                block_extent,
                rotation,
                [&](uint32_t slot, uint32_t tile_in_block, uint32_t /*rows_valid*/, uint32_t /*cols_valid*/) {
                    ATEN_UNARY_OPEN_SLOT(slot)
                    [[maybe_unused]] const uint32_t page = first_tile + tile_in_block;
                    [[maybe_unused]] const uint32_t l1_write_addr = l1_block_base + slot * page_bytes;
#ifndef ATEN_UNARY_ABLATE_READS
                    if constexpr (unit_shift == 0) {
                        noc_async_read_page(page, src, l1_write_addr);
                    } else {
                        // half / quarter units (R7, Perf 1): `page` counts units; unit u is part (u & mask) of tile
                        // u >> unit_shift, read to the front of its CB page.
                        noc_async_read(
                            src.get_noc_addr(page >> unit_shift, (page & ((1u << unit_shift) - 1)) * unit_bytes),
                            l1_write_addr,
                            unit_bytes);
                    }
#endif
                    ++issued;
                    --tiles_left_in_group;
                });
        }
#undef ATEN_UNARY_OPEN_SLOT
    }

    // R6 (empty_faces_by_reader): the block's empty-face writes go out on this NoC behind its reads (x and y share the
    // page size), while compute works on the landed tiles; the writer's NoC carries only the logical faces.
    if constexpr (empty_faces_by_reader) {
        MaybeDeviceZoneScope("reader_empty_faces");
        aten_unary::write_empty_faces_block_units<has_row_tails, stage_column_tails>(
            dst, zero_faces_addr, face_bytes, block_extent, rotation, block_cursor);
    }

    // Release the (rest of the) block to compute group by group, in issue order.
    release_groups(noc, cb_input_tiles, block_extent - released, release_tiles, release_trid);
}

void kernel_main() {
    using namespace aten_unary;
    const uint32_t src_addr = get_common_arg_val<uint32_t>(reader_common::SRC_ADDR);
    const uint32_t start_tile = get_arg_val<uint32_t>(reader_rt::START_TILE);
    const uint32_t core_tiles = get_arg_val<uint32_t>(reader_rt::CORE_TILES);
    const uint32_t block_tiles = get_common_arg_val<uint32_t>(reader_common::BLOCK_TILES);
    const uint32_t release_tiles = get_common_arg_val<uint32_t>(reader_common::RELEASE_TILES);

    aten_unary::EdgeTileCursor cursor = aten_unary::EdgeTileCursor::from_args();

    constexpr uint32_t cb_input_tiles = get_compile_time_arg_val(reader_ct::CB_INPUT_TILES);
    static_assert(cb_input_tiles == cb::INPUT_TILES, "aten_unary reader: input CB id");
    constexpr bool has_edge_tiles = get_compile_time_arg_val(reader_ct::HAS_EDGE_TILES) != 0;
    constexpr bool bank_stagger = get_compile_time_arg_val(reader_ct::BANK_STAGGER) != 0;
    constexpr bool empty_faces_by_reader =
        has_edge_tiles && get_compile_time_arg_val(reader_ct::EMPTY_FACES_BY_READER) != 0;
    constexpr uint32_t cb_zero_faces = get_compile_time_arg_val(reader_ct::CB_ZERO_FACES);
    // half_tile_units (R7): log2 of work units per tile (0: units are tiles; 1: half tiles, tile_aligned only).
    constexpr uint32_t unit_shift = get_compile_time_arg_val(reader_ct::UNIT_SHIFT);
    constexpr bool has_row_tails = get_compile_time_arg_val(reader_ct::HAS_ROW_TAILS) != 0;
    constexpr bool stage_column_tails = get_compile_time_arg_val(reader_ct::STAGE_COLUMN_TAILS) != 0;
    constexpr auto src_args = TensorAccessorArgs<reader_ct::COUNT>();
    constexpr auto dst_args = TensorAccessorArgs<src_args.next_compile_time_args_offset()>();
    // bank_stagger: this core's issue-order rotation inside each block; off -> natural page order (constant 0).
    const uint32_t rotation = bank_stagger ? get_arg_val<uint32_t>(reader_rt::ROTATION) : 0;
    // Read lead (R6): tiles of the core's first block issued and released ahead of the rest (0 = off).
    const uint32_t lead_tiles = get_common_arg_val<uint32_t>(reader_common::LEAD_TILES);

    // R6 (empty_faces_by_reader): y's address; this kernel then owns the persistent zero page (cb_zero_faces).
    const uint32_t dst_addr = get_common_arg_val<uint32_t>(reader_common::DST_ADDR);
    // Read window (R7): release groups in flight per block (0 = unlimited: all of a block's reads at once).
    const uint32_t window_groups = get_common_arg_val<uint32_t>(reader_common::WINDOW_GROUPS);
    // edge_tile_stream: start_tile is the first unit's tile (page); start_sub its unit inside the tile.
    using UnitCursor = aten_unary::EdgeUnitCursor<unit_shift>;
    UnitCursor unit_cursor = UnitCursor::from_args(start_tile, get_arg_val<uint32_t>(reader_rt::START_SUB));

    const uint32_t page_bytes = get_tile_size(cb_input_tiles);
    const auto src = TensorAccessor(src_args, src_addr, page_bytes);
    const auto dst = TensorAccessor(dst_args, dst_addr, page_bytes);  // y: x's dtype, so x's page size
    const Noc noc;  // this RISC's default NoC: the one noc_async_read_page issues on

    // Persistent zero page (R3 mechanism; here when the reader issues the empty faces): zeroed once by NoC loopback on
    // this NoC, by its configured page size, never modified afterwards.
    uint32_t zero_faces_addr = 0;
    if constexpr (empty_faces_by_reader) {
        DataflowBuffer zero_faces(cb_zero_faces);
        zero_faces.reserve_back(1);
        noc.async_write_zeros(zero_faces, zero_faces.get_entry_size());
        noc.write_zeros_l1_barrier();
        zero_faces_addr = zero_faces.get_write_ptr();
    }

    const uint32_t num_blocks_this_core = (core_tiles + block_tiles - 1) / block_tiles;
    for (uint32_t block_idx = 0; block_idx < num_blocks_this_core; ++block_idx) {
        const uint32_t block_offset = block_idx * block_tiles;
        const uint32_t remaining = core_tiles - block_offset;
        const uint32_t block_extent = remaining < block_tiles ? remaining : block_tiles;  // last block: ragged
        load_block<has_edge_tiles, empty_faces_by_reader, unit_shift, has_row_tails, stage_column_tails>(
            noc,
            cb_input_tiles,
            src,
            dst,
            zero_faces_addr,
            page_bytes,
            start_tile + block_offset,
            block_extent,
            block_tiles,
            release_tiles,
            block_idx == 0 ? lead_tiles : 0,
            window_groups,
            rotation,
            cursor,
            unit_cursor);
    }
    dataflow_kernel_lib::set_read_trid(noc, 0);  // restore untagged reads
    if constexpr (empty_faces_by_reader) {
        noc_async_write_barrier();  // the empty-face writes have landed before the kernel ends
    }
}
