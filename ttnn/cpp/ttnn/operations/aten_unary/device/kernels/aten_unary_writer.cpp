// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0

// aten_unary — writer kernel (BRISC, NoC1): store_block.
//
// This core owns the contiguous range [start_tile, start_tile + core_tiles) of the folded tile axis and writes it in
// blocks of block_tiles tiles. Per block: a cumulative cb_wait_front(slot + 1) per tile so each page is written as soon
// as compute packs it (no wait for the whole block), ONE noc_async_writes_flushed, ONE cb_pop_front(block_extent).
// One write barrier at kernel end. Tiles are walked in the reader's issue order (aten_unary::for_each_block_tile: CB
// page `slot` holds block tile (slot + rotation) mod block_extent; rotation = 0 unless bank_stagger, R3).
//
// Ring-wrap: compute pushes 1 page at a time; this kernel pops block_tiles pages per block (the CB holds
// cb_depth * block_tiles), so the read pointer stays on a block boundary and the block's pages are contiguous. The
// final block pops last_block_extent pages and is the last handshake on this CB in the launch.
//
// edge_tile_stream (R2, CT arg has_edge_tiles): a position cursor (aten_unary_edge_tiles.hpp) marks edge tiles, and
// every padding element of an edge tile must reach DRAM as 0 — including the faces the reader skipped (stale CB bytes)
// and x's own padding inside read faces. Interior tiles take the whole-page path; has_edge_tiles = 0 (tile_aligned)
// compiles the Phase-0 writer.
// - R3 (CT arg empty_faces_from_zero_page, default): the edge tile's EMPTY faces (no logical data: {2,3}, {1,2,3} or
//   {1} + {3}) are written to DRAM straight from a persistent zero page (cb_zero_faces, MAX_EMPTY_FACES faces, zeroed
//   once at kernel start by dataflow_kernel_lib::zero_tile), one write per contiguous run, all issued at the head of
//   the block — they depend on no input, so the writer streams them while the reader's reads and compute's first tile
//   are still in flight. Its LOGICAL faces are written from the computed page, one write per run (the reader's runs).
//   Row tails inside logical faces: see row_tail_zero_page below; column tails are stored in place (zero_column_tails).
// - R2 (empty_faces_from_zero_page = 0): zero_padding_tile — every padding element zeroed IN PLACE in the held
//   cb_output_tiles page (whole empty faces and row tails by NoC loopback zero, adjacent spans merged; column tails by
//   fill_l1_range; one write_zeros_l1_barrier per edge tile), then one whole-page write.
//
// Raw dataflow API: no kernel_lib dataflow helper streams CB pages out to interleaved DRAM (op_design.md, "Helpers
// considered and rejected"); zero_tile zeroes the zero page (a whole DFB write entry), while the in-place tails are
// sub-ranges of a consumer-side page, so they go through Noc::async_write_zeros on a CoreLocalMem. The empty-face DRAM
// writes are plain noc_async_write from the zero page: Noc::async_write_zeros' DRAM overload static_asserts a DRAM
// accessor, and the output may be L1 interleaved.
//
// Runtime args (aten_unary_args.hpp): per core, the edge cursor's position (start_row, start_col), start_tile,
// core_tiles, rotation (read only when bank_stagger), start_sub; common, the edge cursor's image geometry
// (tensor_row_tiles, tensor_col_tiles, last_row_valid, last_col_valid), dst_addr, block_tiles.
// Sub-tile units (R7 / Perf 1, CT arg unit_shift = 1 / 2; on edge_tile_stream too since Perf 2): every tile count
// counts units, and each unit's data (computed at the front of its CB page) is written to its offset in the output tile
// (see the reader); on edge_tile_stream a unit writes only its logical rows, and the tile's zero spans go out once,
// from the zero page, by the core that owns the tile's sub 0.
//
// row_tail_zero_page (perf tournament round 2): every whole padding ROW of an edge tile — its empty faces and the row
// tail (rows face_rows..15) of each logical face — goes to DRAM straight from the zero page, in contiguous runs merged
// across faces, issued with the empty faces by the owner of the tile's sub 0 at the head of its block
// (aten_unary::for_each_zero_span; by the reader under empty_faces_by_reader). A unit's data pass stores only the
// column tails of its valid rows in place (zero_column_tails: unrolled L1 stores, no barrier) and writes only its valid
// rows (aten_unary::for_each_logical_row_run): no NoC loopback zero and no write_zeros_l1_barrier on the unit path.
// Staged narrow column-edge faces keep R6's staging (their row tails are staged zeros, written whole). Geometry CT
// flags compile in only what the launch has: has_row_tails (last_row_valid % 16 != 0) and in_place_column_tails
// (last_col_valid % 16
// != 0 and those tiles not staged). Raw dataflow API: plain noc_async_write from the zero page; the column tails are
// 32-bit L1 stores unrolled per tail width (dataflow_kernel_lib::fill_l1_range's per-row call measured ~30 ns per row,
// the unrolled stores ~13; the column tails sit on the critical core's post-compute path).
//
// Compile-time args: cb_output_tiles, has_edge_tiles, elem_bytes (2 bf16, 4 f32/int32), cb_zero_faces,
// empty_faces_from_zero_page, bank_stagger, stage_column_tails, cb_tail_staging, empty_faces_by_reader, unit_shift,
// has_row_tails, in_place_column_tails, TensorAccessorArgs(output).

#include <cstdint>
#include <type_traits>

#include "api/dataflow/dataflow_api.h"
#include "api/core_local_mem.h"
#include "ttnn/cpp/ttnn/kernel_lib/l1_helpers.hpp"
#include "ttnn/cpp/ttnn/kernel_lib/perf_instrumentation.hpp"

#include "aten_unary_args.hpp"
#include "aten_unary_edge_tiles.hpp"

// row_tail_zero_page: zero `words` 32-bit words (plus one leading 16-bit element with half_head) at the same offset of
// `rows` consecutive face rows: the stores unrolled at compile time, one row-loop per (words, half_head).
template <uint32_t words, bool half_head, uint32_t face_row_bytes>
FORCE_INLINE void zero_tail_rows(uint32_t addr, uint32_t rows) {
    for (; rows != 0; --rows, addr += face_row_bytes) {
        if constexpr (half_head) {
            *reinterpret_cast<volatile tt_l1_ptr uint16_t*>(addr) = 0;
        }
        auto* p = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(addr + (half_head ? 2 : 0));
#pragma GCC unroll 16
        for (uint32_t w = 0; w < words; ++w) {
            p[w] = 0;
        }
    }
}

// Dispatch on the tail's word count (a launch constant: the column-edge tiles share last_col_valid) once per face row.
template <uint32_t face_row_bytes, bool half_head, uint32_t w = (face_row_bytes >> 2) - 1>
FORCE_INLINE void zero_tail_rows_dispatch(uint32_t words, uint32_t addr, uint32_t rows) {
    if (words == w) {
        zero_tail_rows<w, half_head, face_row_bytes>(addr, rows);
    } else if constexpr (w > 0) {
        zero_tail_rows_dispatch<face_row_bytes, half_head, w - 1>(words, addr, rows);
    }
}

// row_tail_zero_page: the column tails of a unit's VALID rows, stored in place in its computed page (L1 stores, no
// barrier); its row tails and empty faces are not touched (their DRAM bytes come from the zero page). Caller:
// cols_valid % 16 != 0, so exactly one face column has a tail — faces 0 / 2 (<= 16 columns) or 1 / 3 — at column
// cols_valid % 16 of each of its rows_valid rows (face row 0: the first min(rows, 16), face row 1 the rest). Per row:
// one 16-bit store when the tail starts mid-word (bf16, odd columns), then 32-bit stores to the row end, unrolled.
template <uint32_t elem_bytes>
FORCE_INLINE void zero_column_tails(uint32_t page_addr, uint32_t rows_valid, uint32_t cols_valid) {
    using aten_unary::FACE_DIM;
    constexpr uint32_t face_row_bytes = FACE_DIM * elem_bytes;
    constexpr uint32_t face_bytes = FACE_DIM * face_row_bytes;
    const uint32_t data_bytes = (cols_valid & (FACE_DIM - 1)) * elem_bytes;  // valid bytes of a tail row
    const uint32_t word_start = (data_bytes + 3) & ~3u;
    const bool half_head = word_start != data_bytes;  // bf16, odd columns
    const uint32_t words = (face_row_bytes - word_start) >> 2;
    uint32_t addr = page_addr + (cols_valid > FACE_DIM ? face_bytes : 0) + (half_head ? data_bytes : word_start);
    uint32_t rows_left = rows_valid;
    while (rows_left != 0) {
        const uint32_t rows = rows_left < FACE_DIM ? rows_left : FACE_DIM;
        if constexpr (elem_bytes == 2) {
            if (half_head) {
                zero_tail_rows_dispatch<face_row_bytes, true>(words, addr, rows);
            } else {
                zero_tail_rows_dispatch<face_row_bytes, false>(words, addr, rows);
            }
        } else {
            zero_tail_rows_dispatch<face_row_bytes, false>(words, addr, rows);
        }
        rows_left -= rows;
        addr += 2 * face_bytes;  // face row 1: the same face column, two faces on
    }
}

// R2: zero every padding element of one edge tile in place in its L1 page (see the file header), empty faces included.
template <uint32_t elem_bytes>
FORCE_INLINE void zero_padding_tile(const Noc& noc, uint32_t page_addr, uint32_t rows_valid, uint32_t cols_valid) {
    using aten_unary::FACE_DIM;
    constexpr uint32_t face_row_bytes = FACE_DIM * elem_bytes;  // 32 B (bf16) / 64 B (f32, int32): 16 B-aligned
    constexpr uint32_t face_bytes = FACE_DIM * face_row_bytes;
    const CoreLocalMem<uint32_t> page(page_addr);

    // Pending loopback-zero span [span_start, span_end), page-relative; contiguous spans of consecutive faces merge.
    uint32_t span_start = 0;
    uint32_t span_end = 0;
    bool zeros_issued = false;
    for (uint32_t face = 0; face < aten_unary::FACES_PER_TILE; ++face) {
        const uint32_t face_base = face * face_bytes;
        const uint32_t face_row0 = (face >> 1) * FACE_DIM;
        const uint32_t face_col0 = (face & 1) * FACE_DIM;
        const uint32_t rows_left = rows_valid > face_row0 ? rows_valid - face_row0 : 0;
        const uint32_t cols_left = cols_valid > face_col0 ? cols_valid - face_col0 : 0;
        const uint32_t face_rows = rows_left < FACE_DIM ? rows_left : FACE_DIM;  // valid rows in this face
        const uint32_t face_cols = cols_left < FACE_DIM ? cols_left : FACE_DIM;  // valid columns in this face

        uint32_t zero_start = face_base;  // whole face is padding
        if (face_rows != 0 && face_cols != 0) {
            if (face_cols < FACE_DIM) {
                // column tail of each valid row: element-aligned, not 16 B-aligned -> L1 stores
                const uint32_t tail_bytes = (FACE_DIM - face_cols) * elem_bytes;
                uint32_t tail_addr = page_addr + face_base + face_cols * elem_bytes;
                for (uint32_t row = 0; row < face_rows; ++row, tail_addr += face_row_bytes) {
                    dataflow_kernel_lib::fill_l1_range<elem_bytes>(tail_addr, tail_bytes, 0);
                }
            }
            zero_start = face_base + face_rows * face_row_bytes;  // row tail (empty when face_rows == 16)
        }
        const uint32_t zero_end = face_base + face_bytes;
        if (zero_start == zero_end) {
            continue;
        }
        if (zero_start != span_end) {
            if (span_end != span_start) {
                noc.async_write_zeros(page, span_end - span_start, {.offset_bytes = span_start});
                zeros_issued = true;
            }
            span_start = zero_start;
        }
        span_end = zero_end;
    }
    if (span_end != span_start) {
        noc.async_write_zeros(page, span_end - span_start, {.offset_bytes = span_start});
        zeros_issued = true;
    }
    if (zeros_issued) {
        noc.write_zeros_l1_barrier();  // zeros landed before the tile's DRAM write reads the page
    }
}

// Column-tail staging (R6): build one logical face of a narrow column-edge tile in its staging face — the face_rows x
// cols_valid valid elements copied from the computed page, zeros stored in rows face_rows..15 of those columns. Columns
// cols_valid..15 of a staging face are never written after the kernel-start zero (every staged tile of the launch has
// the same cols_valid = last_col_valid), so the staged face is the tile's exact output face: data + zero padding, with
// 2 * cols_valid L1 accesses per face row instead of the (16 - cols_valid) stores of the in-place tail zero.
template <uint32_t elem_bytes>
FORCE_INLINE void stage_tail_face(
    uint32_t src_face_addr, uint32_t stage_face_addr, uint32_t face_rows, uint32_t cols_valid) {
    using Elem = std::conditional_t<elem_bytes == 4, uint32_t, uint16_t>;
    static_assert(sizeof(Elem) == elem_bytes, "column-tail staging: 2- or 4-byte elements");
    using aten_unary::FACE_DIM;
    const auto* src = reinterpret_cast<volatile tt_l1_ptr Elem*>(src_face_addr);
    auto* dst = reinterpret_cast<volatile tt_l1_ptr Elem*>(stage_face_addr);
    uint32_t row = 0;
    for (; row < face_rows; ++row, src += FACE_DIM, dst += FACE_DIM) {
        for (uint32_t col = 0; col < cols_valid; ++col) {
            dst[col] = src[col];
        }
    }
    for (; row < FACE_DIM; ++row, dst += FACE_DIM) {
        for (uint32_t col = 0; col < cols_valid; ++col) {
            dst[col] = 0;
        }
    }
}

template <
    bool has_edge_tiles,
    uint32_t elem_bytes,
    bool empty_faces_from_zero_page,
    bool empty_faces_by_reader,
    bool stage_column_tails,
    uint32_t unit_shift,
    bool has_row_tails,
    bool in_place_column_tails,
    typename Accessor,
    typename UnitCursor>
FORCE_INLINE void store_block(
    const Noc& noc,
    uint32_t cb_output_tiles,
    const Accessor& dst,
    uint32_t page_bytes,
    uint32_t zero_faces_addr,
    uint32_t tail_staging_addr,
    uint32_t tail_staging_zero_bytes,  // the core's first block: the staging faces' bytes to zero once (else 0)
    uint32_t first_tile,
    uint32_t block_extent,
    uint32_t rotation,
    aten_unary::EdgeTileCursor& cursor,
    UnitCursor& unit_cursor) {
    const uint32_t face_bytes = page_bytes / aten_unary::FACES_PER_TILE;
    const uint32_t unit_bytes = page_bytes >> unit_shift;
    if constexpr (empty_faces_from_zero_page && !empty_faces_by_reader) {
        MaybeDeviceZoneScope("writer_empty_faces");  // the block's empty-face writes from the zero page (issue only)
        aten_unary::write_empty_faces_block_units<has_row_tails, stage_column_tails>(
            dst, zero_faces_addr, face_bytes, block_extent, rotation, unit_cursor);
    }
    if constexpr (stage_column_tails) {
        if (tail_staging_zero_bytes != 0) {
            MaybeDeviceZoneScope("writer_staging_zero");
            noc.async_write_zeros(CoreLocalMem<uint32_t>(tail_staging_addr), tail_staging_zero_bytes);
            noc.write_zeros_l1_barrier();
        }
    }
    // CB page `slot` holds the unit the reader issued `slot`-th (the same block walk).
    const uint32_t l1_read_base = get_read_ptr(cb_output_tiles);
    if constexpr (has_edge_tiles) {
        static_assert(
            unit_shift == 0 || empty_faces_from_zero_page, "edge sub-tile units: empty faces from the zero page");
        aten_unary::for_each_block_unit(
            unit_cursor, block_extent, rotation, [&](uint32_t slot, aten_unary::EdgeUnit unit) {
                {
                    MaybeDeviceZoneScope("writer_wait");  // starved: compute has not packed this unit yet
                    cb_wait_front(cb_output_tiles, slot + 1);
                }
                const uint32_t page_addr = l1_read_base + slot * page_bytes;
                const uint32_t rows_valid = unit.rows;
                const uint32_t cols_valid = unit.cols;
                [[maybe_unused]] const uint32_t unit_offset =
                    unit_shift == 0 ? 0 : unit.sub * unit_bytes;  // in its tile
                if constexpr (stage_column_tails) {
                    if (cols_valid < aten_unary::FACE_DIM) {
                        MaybeDeviceZoneScope("writer_stage");  // staging copies + the staged faces' write issue
                        // Narrow column-edge unit (host gate: cols_valid <= 2): every logical face of the unit (faces 0
                        // and, for a tile unit with rows_valid > 16, 2 of its page) is built in this slot's staging
                        // faces and written from there; the computed page is only read.
                        for (uint32_t face_row = 0; face_row * aten_unary::FACE_DIM < rows_valid; ++face_row) {
                            const uint32_t rows_left = rows_valid - face_row * aten_unary::FACE_DIM;
                            const uint32_t face_rows =
                                rows_left < aten_unary::FACE_DIM ? rows_left : aten_unary::FACE_DIM;
                            const uint32_t face_offset = 2 * face_row * face_bytes;  // face 0 or face 2 of the page
                            [[maybe_unused]] const uint32_t stage_face =
                                tail_staging_addr + (2 * slot + face_row) * face_bytes;
#ifndef ATEN_UNARY_ABLATE_ZERO_FILL
                            stage_tail_face<elem_bytes>(page_addr + face_offset, stage_face, face_rows, cols_valid);
#endif
#ifndef ATEN_UNARY_ABLATE_WRITES
                            noc_async_write(
                                stage_face, dst.get_noc_addr(unit.tile, unit_offset + face_offset), face_bytes);
#endif
                        }
                        return;
                    }
                }
                if constexpr (empty_faces_from_zero_page) {
#ifndef ATEN_UNARY_ABLATE_ZERO_FILL
                    if constexpr (in_place_column_tails) {
                        if (cols_valid & (aten_unary::FACE_DIM - 1)) {
                            MaybeDeviceZoneScope(
                                "writer_fill");  // column tails of the valid rows (L1 stores, no barrier)
                            zero_column_tails<elem_bytes>(page_addr, rows_valid, cols_valid);
                        }
                    }
#endif
                    MaybeDeviceZoneScope("writer_issue");  // the unit's valid rows (issue only; no barrier here)
#ifndef ATEN_UNARY_ABLATE_WRITES
                    auto write_run = [&](uint32_t offset, uint32_t bytes) {
                        noc_async_write(page_addr + offset, dst.get_noc_addr(unit.tile, unit_offset + offset), bytes);
                    };
                    if (has_row_tails && (rows_valid & (aten_unary::FACE_DIM - 1))) {
                        aten_unary::for_each_logical_row_run(face_bytes, rows_valid, cols_valid, write_run);
                    } else {
                        aten_unary::for_each_logical_face_run(
                            face_bytes, rows_valid, cols_valid, write_run);  // no row tail
                    }
#endif
                } else {
                // R2 (tiles only): every padding element zeroed in place, then the whole page.
#ifndef ATEN_UNARY_ABLATE_ZERO_FILL
                    if (unit.edge_tile()) {
                        MaybeDeviceZoneScope("writer_fill");
                        zero_padding_tile<elem_bytes>(noc, page_addr, rows_valid, cols_valid);
                    }
#endif
                    MaybeDeviceZoneScope("writer_issue");
#ifndef ATEN_UNARY_ABLATE_WRITES
                    noc_async_write_page(unit.tile, dst, page_addr);
#endif
                }
            });
    } else {
        aten_unary::for_each_block_tile<false>(
            cursor,
            block_extent,
            rotation,
            [&](uint32_t slot, uint32_t tile_in_block, uint32_t /*rows_valid*/, uint32_t /*cols_valid*/) {
                {
                    MaybeDeviceZoneScope("writer_wait");  // starved: compute has not packed this tile yet
                    cb_wait_front(cb_output_tiles, slot + 1);
                }
                [[maybe_unused]] const uint32_t page = first_tile + tile_in_block;
                [[maybe_unused]] const uint32_t page_addr = l1_read_base + slot * page_bytes;
                MaybeDeviceZoneScope("writer_issue");  // the tile's DRAM write commands (issue only; no barrier here)
#ifndef ATEN_UNARY_ABLATE_WRITES
                if constexpr (unit_shift == 0) {
                    noc_async_write_page(page, dst, page_addr);
                } else {
                    // half / quarter units (R7, Perf 1): unit `page` = part (page & mask) of tile page >> unit_shift,
                    // computed at the CB page's front
                    noc_async_write(
                        page_addr,
                        dst.get_noc_addr(page >> unit_shift, (page & ((1u << unit_shift) - 1)) * unit_bytes),
                        unit_bytes);
                }
#endif
            });
    }
    {
        MaybeDeviceZoneScope("writer_flush");  // the block's writes have left L1 before its pages are freed
        noc_async_writes_flushed();
    }
    cb_pop_front(cb_output_tiles, block_extent);
}

void kernel_main() {
    using namespace aten_unary;
    const uint32_t dst_addr = get_common_arg_val<uint32_t>(writer_common::DST_ADDR);
    const uint32_t start_tile = get_arg_val<uint32_t>(writer_rt::START_TILE);
    const uint32_t core_tiles = get_arg_val<uint32_t>(writer_rt::CORE_TILES);
    const uint32_t block_tiles = get_common_arg_val<uint32_t>(writer_common::BLOCK_TILES);

    aten_unary::EdgeTileCursor cursor = aten_unary::EdgeTileCursor::from_args();

    constexpr uint32_t cb_output_tiles = get_compile_time_arg_val(writer_ct::CB_OUTPUT_TILES);
    static_assert(cb_output_tiles == cb::OUTPUT_TILES, "aten_unary writer: output CB id");
    constexpr bool has_edge_tiles = get_compile_time_arg_val(writer_ct::HAS_EDGE_TILES) != 0;
    constexpr uint32_t elem_bytes = get_compile_time_arg_val(writer_ct::ELEM_BYTES);
    constexpr uint32_t cb_zero_faces = get_compile_time_arg_val(writer_ct::CB_ZERO_FACES);
    constexpr bool empty_faces_from_zero_page =
        has_edge_tiles && get_compile_time_arg_val(writer_ct::EMPTY_FACES_FROM_ZERO_PAGE) != 0;
    constexpr bool bank_stagger = get_compile_time_arg_val(writer_ct::BANK_STAGGER) != 0;
    constexpr bool stage_column_tails =
        empty_faces_from_zero_page && get_compile_time_arg_val(writer_ct::STAGE_COLUMN_TAILS) != 0;
    constexpr uint32_t cb_tail_staging = get_compile_time_arg_val(writer_ct::CB_TAIL_STAGING);
    // R6: the reader owns the zero page and issues the empty-face writes on its NoC; this kernel writes logical faces.
    constexpr bool empty_faces_by_reader =
        empty_faces_from_zero_page && get_compile_time_arg_val(writer_ct::EMPTY_FACES_BY_READER) != 0;
    // half_tile_units (R7): log2 of work units per tile (0: tiles; 1: half tiles, tile_aligned only; see the reader).
    constexpr uint32_t unit_shift = get_compile_time_arg_val(writer_ct::UNIT_SHIFT);
    // row_tail_zero_page geometry flags (see the file header).
    constexpr bool has_row_tails = get_compile_time_arg_val(writer_ct::HAS_ROW_TAILS) != 0;
    constexpr bool in_place_column_tails = get_compile_time_arg_val(writer_ct::IN_PLACE_COLUMN_TAILS) != 0;
    constexpr auto dst_args = TensorAccessorArgs<writer_ct::COUNT>();
    // bank_stagger: the issue-order rotation the reader uses (same RT value), so CB page s holds the same tile here.
    const uint32_t rotation = bank_stagger ? get_arg_val<uint32_t>(writer_rt::ROTATION) : 0;
    // edge_tile_stream: start_tile is the first unit's tile (page); start_sub its unit inside the tile.
    using UnitCursor = aten_unary::EdgeUnitCursor<unit_shift>;
    UnitCursor unit_cursor = UnitCursor::from_args(start_tile, get_arg_val<uint32_t>(writer_rt::START_SUB));

    const uint32_t page_bytes = get_tile_size(cb_output_tiles);
    const auto dst = TensorAccessor(dst_args, dst_addr, page_bytes);
    const Noc noc;  // this RISC's default NoC: the loopback zeros and the page writes share it

    // Persistent zero page (cb_zero_faces, MAX_EMPTY_FACES faces, this kernel is its only user): zeroed once by NoC
    // loopback, never modified afterwards, so its DRAM writes need no barrier of their own.
    // Column-tail staging faces (cb_tail_staging, 2 faces per block slot, R6): zeroed once alongside it.
    // Both are zeroed by their configured page size (get_entry_size): zero_tile's get_tile_size is the dtype's whole
    // tile (4 KiB f32 / 2 KiB bf16), larger than either buffer's page, and would zero past the zero page (R3) or leave
    // the staging buffer partly unzeroed.
    // The staging zero is issued by the first store_block after its empty-face writes (they need only the zero page),
    // so the writer's DRAM stream starts without waiting on it.
    uint32_t zero_faces_addr = 0;
    uint32_t tail_staging_addr = 0;
    if constexpr (empty_faces_from_zero_page && !empty_faces_by_reader) {
        DataflowBuffer zero_faces(cb_zero_faces);
        zero_faces.reserve_back(1);
        noc.async_write_zeros(zero_faces, zero_faces.get_entry_size());
        noc.write_zeros_l1_barrier();
        zero_faces_addr = zero_faces.get_write_ptr();
    }
    uint32_t tail_staging_bytes = 0;
    if constexpr (stage_column_tails) {
        DataflowBuffer tail_staging(cb_tail_staging);
        tail_staging.reserve_back(1);
        tail_staging_addr = tail_staging.get_write_ptr();
        tail_staging_bytes = tail_staging.get_entry_size();
    }

    const uint32_t num_blocks_this_core = (core_tiles + block_tiles - 1) / block_tiles;
    for (uint32_t block_idx = 0; block_idx < num_blocks_this_core; ++block_idx) {
        const uint32_t block_offset = block_idx * block_tiles;
        const uint32_t remaining = core_tiles - block_offset;
        const uint32_t block_extent = remaining < block_tiles ? remaining : block_tiles;  // last block: ragged
        store_block<
            has_edge_tiles,
            elem_bytes,
            empty_faces_from_zero_page,
            empty_faces_by_reader,
            stage_column_tails,
            unit_shift,
            has_row_tails,
            in_place_column_tails>(
            noc,
            cb_output_tiles,
            dst,
            page_bytes,
            zero_faces_addr,
            tail_staging_addr,
            block_idx == 0 ? tail_staging_bytes : 0,
            start_tile + block_offset,
            block_extent,
            rotation,
            cursor,
            unit_cursor);
    }
    {
        MaybeDeviceZoneScope("writer_barrier");  // the last writes acknowledged
        noc_async_write_barrier();
    }
}
