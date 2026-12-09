// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <cstdint>

// Circular buffers, argument slots and kernel indices of the aten_strided_copy kernels. The program factory and
// the planner (host) and the kernels index every slot through these names. Values are the ones the generic_op
// version used; nothing is renumbered.
namespace aten_strided_copy {

// ---- circular buffers (dense from 0, the generic op's ids) ----
namespace cb {
constexpr uint32_t TILE_BLOCK = 0;   // finished output tiles: reader (transpose: compute) -> writer
constexpr uint32_t SRC_STAGING = 1;  // row_gather staged bands; element SEGMENT staged-tile cache; window staging
constexpr uint32_t GATHER_PLAN = 2;  // row_gather: one band-plan page per block, reader -> writer
constexpr uint32_t SRC_TILES = 3;    // tile_transpose / row_shuffle / window: reader -> compute
constexpr uint32_t ZERO_HALF = 4;    // row_shuffle: a zeroed half tile
constexpr uint32_t WINDOW_SYNC = 5;  // transposed window: the writer's half-tile signal to the compute stage
constexpr uint32_t LAST = WINDOW_SYNC;
constexpr uint32_t NO_CB = 0xFF;  // a CB compile-time arg naming no CB
}  // namespace cb

// ---- layout constants shared by the host and the kernels ----
constexpr uint32_t MAX_WALK_RANK = 8;  // walk-descriptor slots, always emitted in full
constexpr uint32_t MAX_DATA_RUNS = 4;
constexpr uint32_t MAX_ZERO_RUNS = 4;
constexpr uint32_t ROW_PARTIAL = 1;
constexpr uint32_t COL_PARTIAL = 2;
constexpr uint32_t NUM_PARTIAL_CLASSES = 3;
constexpr uint32_t CLASS_TABLE_WORDS = 2 + MAX_DATA_RUNS + MAX_ZERO_RUNS;  // partial_tile::ClassRuns::WORDS
// packed words the host writes and the kernels unpack: a class run is (start byte << RUN_START_SHIFT) | length, a
// share-group core is noc_x | (noc_y << NOC_Y_SHIFT)
constexpr uint32_t RUN_START_SHIFT = 16;
constexpr uint32_t RUN_LENGTH_MASK = (1u << RUN_START_SHIFT) - 1;
constexpr uint32_t NOC_Y_SHIFT = 16;
constexpr uint32_t NOC_X_MASK = (1u << NOC_Y_SHIFT) - 1;
constexpr uint32_t CLASS_TABLES_WORDS = NUM_PARTIAL_CLASSES * CLASS_TABLE_WORDS;
constexpr uint32_t POS_WORDS = 3;   // (matrix, row, col)
constexpr uint32_t SPLIT_ARGS = 7;  // work_split::SPLIT_ARGS: [row_width, busy, n1, u1, u2, split_unit, live_rank]
constexpr uint32_t PLAN_HEADER_WORDS = 9;
constexpr uint32_t PLAN_BAND_WORDS = 5;
constexpr uint32_t ROW_SHUFFLE_GEOMETRY_ARGS = 13;  // row_shuffle::GEOMETRY_ARGS
// per-core start-table entry words (common args, after the start args)
constexpr uint32_t TILE_START_ENTRY = 5;     // tile_copy reader
constexpr uint32_t FACE_START_ENTRY = 7;     // element FACE reader
constexpr uint32_t SEGMENT_START_ENTRY = 8;  // element SEGMENT reader / writer
constexpr uint32_t LIGHT_START_ENTRY = 4;    // row light kernel
constexpr uint32_t WINDOW_START_ENTRY = 7;   // transposed-window kernels

// ---- kernel indices in ProgramDescriptor::kernels (every program pushes in this order) ----
namespace kernel {
enum : uint32_t { READER, WRITER, COMPUTE };  // tile family, row_shuffle, transposed window
enum : uint32_t { LIGHT = 0 };                // row light: its one kernel
}  // namespace kernel

// ======================= compile-time args =======================
// aten_strided_copy_reader.cpp (tile_copy / tile_copy_repeat); src accessor at COUNT
namespace tile_reader_ct {
enum : uint32_t {
    CB_OUT,
    BLOCK_TILES,
    TILE_BYTES,
    MAX_WALK_RANK,
    MAX_DATA_RUNS,
    MAX_ZERO_RUNS,
    ROW_PARTIAL,
    COL_PARTIAL,
    ZERO_FILL_IN_WRITER,
    START_FROM_INDEX,
    STAGGER_WIDTH,
    PUSH_TILES,
    COUNT
};
}  // namespace tile_reader_ct

// aten_strided_copy_element_gather_reader.cpp / _element_segment_reader.cpp; src accessor at COUNT, then (SEGMENT)
// HALVES right after the accessor args
namespace element_reader_ct {
enum : uint32_t {
    CB_OUT,
    BLOCK_TILES,
    TILE_BYTES,
    FACE_MODE,
    CB_STAGING,
    STAGE_TILES,
    MAX_WALK_RANK,
    MAX_DATA_RUNS,
    MAX_ZERO_RUNS,
    ROW_PARTIAL,
    COL_PARTIAL,
    ZERO_FILL_IN_WRITER,
    START_FROM_INDEX,
    COUNT
};
}  // namespace element_reader_ct

// aten_strided_copy_row_gather_reader.cpp; src accessor at COUNT, then GENERAL_RUNS right after it
namespace row_gather_reader_ct {
enum : uint32_t {
    CB_OUT,
    BLOCK_TILES,
    TILE_BYTES,
    CB_STAGING,
    STAGE_HALF_BYTES,
    STAGE_BYTES,
    GATHER_CHUNK_ROWS,
    CB_PLAN,
    PLAN_PAGE_BYTES,
    GATHER_MERGE_ROWS,
    SPLIT_ROWS,
    MAX_WALK_RANK,
    MAX_DATA_RUNS,
    MAX_ZERO_RUNS,
    ROW_PARTIAL,
    COL_PARTIAL,
    ZERO_FILL_IN_WRITER,
    START_FROM_INDEX,
    SHARE_STAGING,
    PLAN_TILES,
    SHARE_SEM_ID,
    SHARE_STAGERS,
    COUNT
};
}  // namespace row_gather_reader_ct

// aten_strided_copy_writer.cpp (and the head of _element_segment_writer.cpp); out accessor at COUNT. The segment
// writer then continues after the out accessor with segment_writer_tail_ct, then the src accessor.
namespace tile_writer_ct {
enum : uint32_t {
    CB_IN,
    BLOCK_TILES,
    TILE_BYTES,
    REPEAT_WALK,
    MAX_WALK_RANK,
    ZERO_FILL_IN_WRITER,
    MAX_DATA_RUNS,
    MAX_ZERO_RUNS,
    ROW_PARTIAL,
    COL_PARTIAL,
    START_FROM_INDEX,
    STAGGER_WIDTH,
    PUSH_TILES,
    COUNT
};
}  // namespace tile_writer_ct
namespace segment_writer_tail_ct {
enum : uint32_t { READER_ARG0, CB_STAGING, STAGE_TILES, COUNT };  // offsets after the out accessor args
}  // namespace segment_writer_tail_ct

// aten_strided_copy_row_gather_writer.cpp; out accessor at COUNT, then the src accessor
namespace row_gather_writer_ct {
enum : uint32_t {
    CB_IN,
    BLOCK_TILES,
    TILE_BYTES,
    CB_STAGING,
    CB_PLAN,
    GATHER_CHUNK_ROWS,
    MAX_WALK_RANK,
    ZERO_FILL_IN_WRITER,
    MAX_DATA_RUNS,
    MAX_ZERO_RUNS,
    ROW_PARTIAL,
    COL_PARTIAL,
    START_FROM_INDEX,
    SHARE_STAGING,
    PLAN_TILES,
    SHARE_SEM_ID,
    SHARE_STAGERS,
    COUNT
};
}  // namespace row_gather_writer_ct

// aten_strided_copy_transpose_compute.cpp
namespace transpose_compute_ct {
enum : uint32_t { CB_IN, CB_OUT, BLOCK_TILES, PUSH_TILES, CB_SYNC, COUNT };
}  // namespace transpose_compute_ct

// aten_strided_copy_row_shuffle_{reader,writer,compute}.cpp; reader: src accessor at COUNT, writer: dst at COUNT
namespace shuffle_reader_ct {
enum : uint32_t { CB_IN, FACE_BYTES, PUSH_PAGES, TILE_BYTES, ORDER, NQ, PAGE_FACES, PARTIAL_A, COUNT };
}  // namespace shuffle_reader_ct
namespace shuffle_writer_ct {
enum : uint32_t { CB_OUT, CB_ZERO, FACE_BYTES, HALVES, TILE_BYTES, HAS_ZERO, NQ, WS, COUNT };
}  // namespace shuffle_writer_ct
namespace shuffle_compute_ct {
enum : uint32_t { CB_IN, CB_OUT, KF, PUSH_PAGES, SPLIT_PUSH, ORDER, NQ, WS, WIDE, COUNT };
}  // namespace shuffle_compute_ct

// aten_strided_copy_row_light.cpp; src accessor at COUNT, then the dst accessor
namespace light_ct {
enum : uint32_t {
    TILE_BYTES,
    MAX_WALK_RANK,
    CB_SLOTS,
    BLOCK_TILES,
    PITCH,
    ROW_PARTIAL,
    COL_PARTIAL,
    MAX_DATA_RUNS,
    MAX_ZERO_RUNS,
    COUNT
};
}  // namespace light_ct

// aten_strided_copy_transpose_window_reader.cpp; src accessor at COUNT
namespace window_reader_ct {
enum : uint32_t {
    CB_SRC,
    BLOCK_TILES,
    TILE_BYTES,
    CB_STAGE,
    STAGE_HALF,
    MAX_WALK_RANK,
    ROW_PARTIAL,
    COL_PARTIAL,
    MAX_DATA_RUNS,
    MAX_ZERO_RUNS,
    SPLIT_ROW,
    COUNT
};
}  // namespace window_reader_ct
// aten_strided_copy_transpose_window_writer.cpp; dst accessor at COUNT, then the src accessor
namespace window_writer_ct {
enum : uint32_t {
    CB_OUT,
    BLOCK_TILES,
    TILE_BYTES,
    MAX_WALK_RANK,
    ROW_PARTIAL,
    COL_PARTIAL,
    MAX_DATA_RUNS,
    MAX_ZERO_RUNS,
    CB_SRC,
    SPLIT_ROW,
    CB_STAGE,
    STAGE_HALF,
    CB_SYNC,
    COUNT
};
}  // namespace window_writer_ct

// ======================= common runtime args =======================
// The program key leaves stride and storage_offset out, so a hit rewrites every common and per-core word from the
// call's plan, then the two tensor addresses into the address slots below. The kernels read every section at these
// offsets (they static_assert that their MAX_WALK_RANK and class-table words match the ones here), and the planner
// checks each section boundary of the vectors it fills against them.

// tile_copy reader: [SRC_ADDR, VALID_ROWS, VALID_COLS, walk extents (R), walk src-tile strides (R), class tables,
// (from index) START: src_base_tile, repeat_extent, then SPLIT: SPLIT_ARGS (the last is the live rank), then the start
// table: rect_w + TILE_START_ENTRY / core]
namespace tile_reader_common {
enum : uint32_t { SRC_ADDR, VALID_ROWS, VALID_COLS, WALK_EXTENT };
constexpr uint32_t WALK_STRIDE = WALK_EXTENT + MAX_WALK_RANK;
constexpr uint32_t CLASS_TABLES = WALK_STRIDE + MAX_WALK_RANK;
constexpr uint32_t START = CLASS_TABLES + CLASS_TABLES_WORDS;
constexpr uint32_t SPLIT = START + 2;
constexpr uint32_t LIVE_RANK = SPLIT + SPLIT_ARGS - 1;
constexpr uint32_t START_TABLE = SPLIT + SPLIT_ARGS;
}  // namespace tile_reader_common

// element FACE / SEGMENT reader (the segment writer carries a copy at its READER_ARG0)
namespace element_reader_common {
enum : uint32_t { SRC_ADDR, VALID_ROWS, VALID_COLS, W, H, SRC_TILE_COLS, SRC_TILES_PER_MATRIX, STEPS };
constexpr uint32_t SEGMENT_TABLES = STEPS + 4 * POS_WORDS;  // row, column, face-row, face-column steps
constexpr uint32_t WALK_EXTENT = SEGMENT_TABLES + 8;        // two 16-entry byte tables, 4 per word
constexpr uint32_t WALK_DELTA = WALK_EXTENT + MAX_WALK_RANK;
constexpr uint32_t CLASS_TABLES = WALK_DELTA + POS_WORDS * MAX_WALK_RANK;
constexpr uint32_t START = CLASS_TABLES + CLASS_TABLES_WORDS;  // (from index) storage_offset, repeat_extent
constexpr uint32_t SPLIT = START + 2;                          // SPLIT_ARGS, the last is the live rank
constexpr uint32_t LIVE_RANK = SPLIT + SPLIT_ARGS - 1;
constexpr uint32_t START_TABLE = SPLIT + SPLIT_ARGS;
}  // namespace element_reader_common

// row_gather reader: then (from index) [storage_offset, SPLIT_ARGS], then (share) [n, c, rect_w, NoC xy per busy core]
namespace row_gather_reader_common {
enum : uint32_t {
    SRC_ADDR,
    VALID_ROWS,
    VALID_COLS,
    W,
    H,
    SRC_TILE_COLS,
    SRC_TILES_PER_MATRIX,
    COL_DIM,
    ROW_DIM,
    ROW_DELTA,  // POS_WORDS
    UNIFORM_ROWS = ROW_DELTA + POS_WORDS,
    ROW_TILE_STEP,
    WALK_EXTENT
};
constexpr uint32_t WALK_DELTA = WALK_EXTENT + MAX_WALK_RANK;
constexpr uint32_t CLASS_TABLES = WALK_DELTA + POS_WORDS * MAX_WALK_RANK;
constexpr uint32_t START = CLASS_TABLES + CLASS_TABLES_WORDS;  // (from index) storage_offset
constexpr uint32_t SPLIT = START + 1;                          // (from index) SPLIT_ARGS
// the shared-staging args, after the start args when the view derives its start on the core
constexpr uint32_t share_offset(bool from_index) { return START + (from_index ? 1 + SPLIT_ARGS : 0); }
}  // namespace row_gather_reader_common

// tile_copy writer (and the segment writer's own part): [DST_ADDR], then (REPEAT_WALK) [NUM_REPEAT_DIMS, the dst-page
// walk: extents (R), dst-page strides (R)], then (ZERO_FILL_IN_WRITER) the fill block [valid rows, valid cols, the
// reader walk's tile columns, its tile rows, class tables], then (from index) [SPLIT_ARGS, repeat extent]
namespace tile_writer_common {
enum : uint32_t { DST_ADDR, NUM_REPEAT_DIMS, WALK_EXTENT };
constexpr uint32_t WALK_STRIDE = WALK_EXTENT + MAX_WALK_RANK;
// offsets inside the fill block
enum : uint32_t { FILL_VALID_ROWS, FILL_VALID_COLS, FILL_TILE_COLS, FILL_TILE_ROWS, FILL_CLASS_TABLES };
constexpr uint32_t FILL_WORDS = FILL_CLASS_TABLES + CLASS_TABLES_WORDS;
constexpr uint32_t fill_offset(bool repeat_walk) { return repeat_walk ? WALK_STRIDE + MAX_WALK_RANK : DST_ADDR + 1; }
constexpr uint32_t start_offset(bool repeat_walk, bool zero_fill) {
    return fill_offset(repeat_walk) + (zero_fill ? FILL_WORDS : 0);
}
}  // namespace tile_writer_common

// row_gather writer: [DST_ADDR, SRC_ADDR, VALID_COLS, extents (R), dst strides (R)], then (ZERO_FILL_IN_WRITER) the
// fill block [valid rows, walk dim of the tile column, class tables], then (from index) SPLIT_ARGS, then (share)
// [n, c, rect_w, NoC xy per busy core]
namespace row_gather_writer_common {
enum : uint32_t { DST_ADDR, SRC_ADDR, VALID_COLS, WALK_EXTENT };
constexpr uint32_t WALK_STRIDE = WALK_EXTENT + MAX_WALK_RANK;
constexpr uint32_t FILL = WALK_STRIDE + MAX_WALK_RANK;
enum : uint32_t { FILL_VALID_ROWS, FILL_COL_DIM, FILL_CLASS_TABLES };  // in the fill block
constexpr uint32_t FILL_WORDS = FILL_CLASS_TABLES + CLASS_TABLES_WORDS;
constexpr uint32_t split_offset(bool zero_fill) { return FILL + (zero_fill ? FILL_WORDS : 0); }
constexpr uint32_t share_offset(bool zero_fill, bool from_index) {
    return split_offset(zero_fill) + (from_index ? SPLIT_ARGS : 0);
}
}  // namespace row_gather_writer_common

// transpose compute: [SPLIT_ARGS, repeat_extent]
namespace transpose_compute_common {
constexpr uint32_t SPLIT = 0;
constexpr uint32_t REPEAT_EXTENT = SPLIT_ARGS;
constexpr uint32_t COUNT = REPEAT_EXTENT + 1;
}  // namespace transpose_compute_common

// row_shuffle: reader [SRC_ADDR, geometry], writer [DST_ADDR, geometry], compute [geometry]
namespace shuffle_common {
enum : uint32_t { ADDR, GEOMETRY };
constexpr uint32_t COMPUTE_GEOMETRY = 0;  // the compute kernel has no address slot
}  // namespace shuffle_common

// row light (row_light::Args): [SRC_ADDR, DST_ADDR, ...]; transposed window (transpose_window::Args), both kernels
namespace light_common {
enum : uint32_t { SRC_ADDR, DST_ADDR };
}  // namespace light_common
namespace window_common {
enum : uint32_t { SRC_ADDR, DST_ADDR };
}  // namespace window_common

}  // namespace aten_strided_copy
