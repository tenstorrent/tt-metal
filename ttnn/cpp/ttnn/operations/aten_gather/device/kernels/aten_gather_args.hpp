// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <cstdint>

// Circular buffers, compile-time-arg positions, runtime-arg slots and kernel indices of every aten_gather program.
// The kernels and the program factory index through these names only.
//
// Runtime args: values the Python gave every core alike are COMMON args (get_common_arg_val); the per-core lists keep
// only what differs by core, in the Python's order. Where a kernel also reads a NoC-coordinate table from its common
// args (col_select's row stage, the gather group share), the table starts at the kernel's NOC_TABLE slot: walk
// position p is common arg NOC_TABLE + p (the kernels' get_common_arg_val(p) becomes get_common_arg_val(NOC_TABLE +
// p)). Compile-time args: TensorAccessorArgs follow COUNT in the order the comment of each enum gives.
namespace aten_gather {

// ---------------------------------------------------------------------------------------------------------------
// Shared device geometry (gather_pick.hpp)
// ---------------------------------------------------------------------------------------------------------------
constexpr uint32_t MAX_MAP_DIMS = 6;                          // gather::MAX_MAP_DIMS: rank <= 8, <= 6 leading dims
constexpr uint32_t GEOMETRY_WORDS = 12 + (4 * MAX_MAP_DIMS);  // gather::Geometry::WORDS: 12 scalars, two maps
constexpr uint32_t GEOMETRY_HEAD_WORDS = 2;                   // core_first, core_num
constexpr uint32_t GEOMETRY_SHARED_WORDS = GEOMETRY_WORDS - GEOMETRY_HEAD_WORDS;
constexpr uint32_t CS_MASK_WORDS = 4;       // CsBlock::MASK_WORDS: groups of <= 128 participants
constexpr uint32_t GS_MASK_WORDS = 4;       // GsBlock::MASK_WORDS: groups of <= 128 participants
constexpr uint32_t CS_STAGE_DEPTH = 2;      // col_select row stage: CsBlock entries per core
constexpr uint32_t GS_BLOCKS = 2;           // gather group share: GsBlock entries per core
constexpr uint32_t DIRECT_LANE_BYTES = 64;  // gather_direct::LANE: landing bytes per element

// The words of one CsBlock (col_select_share.hpp): the planner writes them at these offsets, CsBlock::load reads.
namespace cs_block {
enum : uint32_t { P0, P1, FIRST_SLOT, T0, T1, EXPECT, MASK, WORDS = MASK + CS_MASK_WORDS };
}  // namespace cs_block
// The words of one GsBlock (gather_group_share.hpp): the planner writes them at these offsets, GsBlock::load reads.
namespace gs_block {
enum : uint32_t { P0, P1, FIRST_SLOT, U0, NU, OFF, BYTES, MASK, WORDS = MASK + GS_MASK_WORDS };
}  // namespace gs_block
constexpr uint32_t CS_BLOCK_WORDS = cs_block::WORDS;  // CsBlock::WORDS
constexpr uint32_t GS_BLOCK_WORDS = gs_block::WORDS;  // GsBlock::WORDS

// gather_pick.hpp regimes (CT arg REGIME)
namespace regime {
constexpr uint32_t COLS = 0;
constexpr uint32_t ROWS = 1;
constexpr uint32_t OUTER = 2;
}  // namespace regime

// Named compile-time args.
namespace named {
constexpr const char* IDS_MCAST = "ids_mcast";      // row_gather reader channel prefix
constexpr const char* STAGE_MCAST = "stage_mcast";  // gather reader channel prefix
constexpr const char* GS_SHARE = "gs_share";
constexpr const char* GS_SEM0 = "gs_sem0";
constexpr const char* GS_LANDED0 = "gs_landed0";
constexpr const char* GS_STAGE_PAGE_BYTES = "gs_stage_page_bytes";
constexpr const char* BANDS = "bands";
constexpr const char* BAND_ROWS = "band_rows";
}  // namespace named

// ===============================================================================================================
// row_gather, span realization (row_gather_reader.cpp / row_gather_writer.cpp)
// ===============================================================================================================
namespace row_gather {
namespace cb {
constexpr uint32_t IDS = 0;
constexpr uint32_t STAGING = 1;
constexpr uint32_t OUTPUT_TILES = 2;
}  // namespace cb
// Kernel order in the descriptor: west (or only) reader / writer, then, with the NoC read split, east reader / writer.
namespace kernel {
enum : uint32_t { READER, WRITER, READER_EAST, WRITER_EAST };
}  // namespace kernel
// Reader CT args; then TensorAccessorArgs of x, index, output.
namespace reader_ct {
enum : uint32_t {
    CB_IDS,
    CB_STAGING,
    IDS_DEPTH,
    STAGING_DEPTH,
    STAGING_ROWS,
    FACE_ROW_BYTES,
    FACE_BYTES,
    SPAN_BYTES,
    SLOT_BYTES,
    HEADER_BYTES,
    LANDING_ALIGN,
    IDS_FACE_ROW_BYTES,
    IDS_FACE_BYTES,
    IDS_SPAN_BYTES,
    X_PAGE_BYTES,
    INDEX_PAGE_BYTES,
    CB_OUTPUT_TILES,
    READER_MOVE_ROWS,
    IDS_SPLIT_READ,
    LAST_COLS,
    ELEM_BYTES,
    DIRECT,
    OUT_DEPTH,
    TILE_BYTES,
    IDS_KEY_BYTES,
    SPARSE_WRITE,
    COUNT
};
}  // namespace reader_ct
namespace reader_common {
enum : uint32_t {
    X_ADDR,
    INDEX_ADDR,
    TABLE_ROWS,
    TENSOR_ROWS,
    TENSOR_ROW_TILES,
    TENSOR_COL_TILES,
    X_MATRIX_PAGES,
    IDS_ROWS,
    IDS_B,
    IDS_ROW_TILES,
    IDS_COL_TILES,
    IDS_KEYS,
    OUT_ADDR,
    COUNT
};
}  // namespace reader_common
// Per-core; the ids_mcast channel (when attached) appends its args after these (named CT arg ids_mcast_rt_offset).
namespace reader_rt {
enum : uint32_t { FIRST_TILE, NUM_TILES, COUNT };
}  // namespace reader_rt
// Writer CT args; then TensorAccessorArgs of output.
namespace writer_ct {
enum : uint32_t {
    CB_STAGING,
    CB_OUTPUT_TILES,
    OUT_DEPTH,
    STAGING_ROWS,
    FACE_ROW_BYTES,
    FACE_BYTES,
    SLOT_BYTES,
    HEADER_BYTES,
    TILE_BYTES,
    READER_MOVE_ROWS,
    LAST_COLS,
    ELEM_BYTES,
    DIRECT,
    SPARSE_WRITE,
    COUNT
};
}  // namespace writer_ct
namespace writer_common {
enum : uint32_t { OUT_ADDR, TENSOR_ROWS, TENSOR_ROW_TILES, TENSOR_COL_TILES, COUNT };
}  // namespace writer_common
namespace writer_rt {
enum : uint32_t { FIRST_TILE, NUM_TILES, COUNT };
}  // namespace writer_rt
}  // namespace row_gather

// ===============================================================================================================
// row_gather, column-resident realization (row_gather_column.cpp on both RISCs)
// ===============================================================================================================
namespace row_gather_column {
namespace cb {
constexpr uint32_t IDS = 0;
constexpr uint32_t TABLE = 1;
constexpr uint32_t OUT = 2;
constexpr uint32_t SRC = 3;
}  // namespace cb
namespace kernel {
enum : uint32_t { READER, WRITER };
}  // namespace kernel
// CT args; then TensorAccessorArgs of x, index, output.
namespace ct {
enum : uint32_t {
    LOADER,
    CB_IDS,
    CB_COL,
    CB_OUT,
    CB_SRC,
    RES_BATCH,
    OUT_DEPTH,
    FACE_ROW_BYTES,
    FACE_BYTES,
    ELEM_BYTES,
    LAST_COLS,
    X_PAGE_BYTES,
    TILE_BYTES,
    IDS_FACE_ROW_BYTES,
    IDS_FACE_BYTES,
    INDEX_PAGE_BYTES,
    MAX_KEYS,
    MC_CHUNKS,
    COUNT
};
}  // namespace ct
// One group's multicast (the same for every core of the group; its root multicasts): the receivers' rectangle in
// virtual NoC coordinates, the destination count and the loopback flag. One row of common args per group.
namespace mc_row {
enum : uint32_t { X0, Y0, X1, Y1, DESTS, LOOPBACK, WORDS };
}  // namespace mc_row
// Common (the same layout and values on both kernels; addresses as Buffer*), then one mc_row per multicast group
// (key) from MC_ROWS.
namespace common {
enum : uint32_t {
    X_ADDR,
    INDEX_ADDR,
    OUT_ADDR,
    TABLE_ROWS,
    TENSOR_ROWS,
    TENSOR_ROW_TILES,
    TENSOR_COL_TILES,
    X_MATRIX_PAGES,
    IDS_ROWS,
    IDS_B,
    IDS_ROW_TILES,
    IDS_COL_TILES,
    X_TILE_ROWS,
    UNITS_PER_KEY,
    MPK,
    SEM_ID,
    MC_ROWS,
    COUNT = MC_ROWS
};
}  // namespace common
// Per-core (the same layout on both kernels). MC_ROW: the common-arg slot of the core's group's mc_row (a core of a
// multicast group; 0 for a core that loads its own column).
namespace rt {
enum : uint32_t { FIRST_UNIT, NUM_UNITS, SHARE_ROLE, MC_ROW, MY_FIRST, MY_N, COUNT };
}  // namespace rt
}  // namespace row_gather_column

// ===============================================================================================================
// tile_gather (tile_gather_reader.cpp / tile_gather_writer.cpp)
// ===============================================================================================================
namespace tile_gather {
namespace cb {
constexpr uint32_t IDS = 0;
constexpr uint32_t TILES = 1;
}  // namespace cb
namespace kernel {
enum : uint32_t { READER, WRITER };
}  // namespace kernel
// Reader CT args; then TensorAccessorArgs of x, index.
namespace reader_ct {
enum : uint32_t {
    CB_IDS,
    CB_TILES,
    IDS_DEPTH,
    TILES_DEPTH,
    HEADER_BYTES,
    TILE_BYTES,
    IDS_FACE_ROW_BYTES,
    IDS_FACE_BYTES,
    IDS_SPAN_BYTES,
    X_PAGE_BYTES,
    INDEX_PAGE_BYTES,
    COUNT
};
}  // namespace reader_ct
namespace reader_common {
enum : uint32_t { X_ADDR, INDEX_ADDR, SRC_DIM, NUM_IDS, QT_TILES, COUNT };
}  // namespace reader_common
namespace reader_rt {
enum : uint32_t { FIRST_TILE, NUM_TILES, COUNT };
}  // namespace reader_rt
// Writer CT args; then TensorAccessorArgs of output.
namespace writer_ct {
enum : uint32_t { CB_TILES, HEADER_BYTES, TILE_BYTES, PARTIAL, ELEM_BYTES, COUNT };
}  // namespace writer_ct
namespace writer_common {
enum : uint32_t { OUT_ADDR, QT_TILES, TILES_PER_MATRIX, MAT_COL_TILES, LAST_ROWS, LAST_COLS, COUNT };
}  // namespace writer_common
namespace writer_rt {
enum : uint32_t { NUM_TILES, COUNT };
}  // namespace writer_rt
}  // namespace tile_gather

// ===============================================================================================================
// col_select (col_select_reader.cpp / col_select_writer.cpp / col_select_trisc.cpp)
// ===============================================================================================================
namespace col_select {
namespace cb {
constexpr uint32_t IDS = 0;
constexpr uint32_t X_SLOTS = 1;
constexpr uint32_t OUT = 2;
constexpr uint32_t PLAN = 3;
constexpr uint32_t READY = 4;
constexpr uint32_t DONE0 = 5;  // DONE0 .. DONE0 + 3
constexpr uint32_t SLICE = 9;  // row stage only
}  // namespace cb
namespace kernel {
enum : uint32_t { READER, WRITER, TRISC };
}  // namespace kernel
// stage_mode values
namespace stage {
constexpr uint32_t DEDUP = 0;
constexpr uint32_t ROW = 1;
}  // namespace stage
// Reader CT args; then TensorAccessorArgs of x, index.
namespace reader_ct {
enum : uint32_t {
    CB_IDS,
    CB_X_SLOTS,
    CB_OUT,
    IDS_DEPTH,
    X_SLOTS,
    BLOCK_SLOTS,
    READ_AHEAD,
    ELEM_BYTES,
    FACE_ROW_BYTES,
    FACE_BYTES,
    TILE_BYTES,
    IDS_FACE_ROW_BYTES,
    IDS_FACE_BYTES,
    IDS_SPAN_BYTES,
    X_PAGE_BYTES,
    INDEX_PAGE_BYTES,
    DEDUP_BUCKETS,
    STAGE_MODE,
    CB_PLAN,
    PLAN_DEPTH,
    NUM_TRISC,
    WRITER_PICKS,
    CUM1,
    CB_READY,
    CB_DONE0,
    CB_SLICE,
    SEM0,
    ROW_BYTES,
    RSPLIT,
    COUNT
};
}  // namespace reader_ct
// Common: fixed slots, then (row stage) the NoC table of the walk from NOC_TABLE.
namespace reader_common {
enum : uint32_t {
    X_ADDR,
    INDEX_ADDR,
    X_COLS,
    X_COL_TILES,
    TENSOR_ROWS,
    TENSOR_ROW_TILES,
    OUT_COL_TILES,
    NUM_IDS,
    NOC_TABLE,
    COUNT = NOC_TABLE
};
}  // namespace reader_common
// Per-core: then (row stage) CS_STAGE_DEPTH CsBlocks of CS_BLOCK_WORDS from BLOCKS.
namespace reader_rt {
enum : uint32_t { FIRST_TILE, NUM_TILES, ME, BLOCKS, COUNT = BLOCKS };
}  // namespace reader_rt
// Writer CT args; then TensorAccessorArgs of output.
namespace writer_ct {
enum : uint32_t {
    CB_OUT,
    FACE_ROW_BYTES,
    FACE_BYTES,
    TILE_BYTES,
    LAST_COLS,
    ELEM_BYTES,
    CB_PLAN,
    PLAN_DEPTH,
    NUM_TRISC,
    WRITER_PICKS,
    CUM1,
    CUM2,
    CB_READY,
    CB_DONE0,
    STAGE_MODE,
    CB_STAGE,
    STAGE_DEPTH,
    ROW_BYTES,
    CB_SLICE,
    SEM0,
    RSPLIT,
    COUNT
};
}  // namespace writer_ct
namespace writer_common {
enum : uint32_t { OUT_ADDR, TENSOR_ROWS, TENSOR_ROW_TILES, OUT_COL_TILES, NUM_IDS, NOC_TABLE, COUNT = NOC_TABLE };
}  // namespace writer_common
namespace writer_rt {
enum : uint32_t { FIRST_TILE, NUM_TILES, ME, BLOCKS, COUNT = BLOCKS };
}  // namespace writer_rt
namespace trisc_ct {
enum : uint32_t {
    CB_OUT,
    CB_PLAN,
    PLAN_DEPTH,
    OUT_DEPTH,
    ELEM_BYTES,
    FACE_ROW_BYTES,
    FACE_BYTES,
    TILE_BYTES,
    CB_READY,
    CB_DONE0,
    CUM2,
    CUM3,
    CUM4,
    CUM5,
    RSPLIT,
    COUNT
};
}  // namespace trisc_ct
namespace trisc_common {
enum : uint32_t { TENSOR_ROWS, TENSOR_ROW_TILES, OUT_COL_TILES, NUM_IDS, COUNT };
}  // namespace trisc_common
namespace trisc_rt {
enum : uint32_t { FIRST_TILE, NUM_TILES, COUNT };
}  // namespace trisc_rt
}  // namespace col_select

// ===============================================================================================================
// gather, staged realization (gather_reader.cpp / gather_writer.cpp / gather_trisc.cpp)
// ===============================================================================================================
namespace gather_staged {
namespace cb {
constexpr uint32_t IDX = 0;
constexpr uint32_t STAGE = 1;
constexpr uint32_t OUT = 2;
constexpr uint32_t READY = 3;
constexpr uint32_t DONE0 = 4;  // DONE0 .. DONE0 + 2
}  // namespace cb
// TRISC only when the plan has TRISC pickers.
namespace kernel {
enum : uint32_t { READER, WRITER, TRISC };
}  // namespace kernel
// Reader CT args; then TensorAccessorArgs of x, index. Named: stage_mcast_*, gs_share, gs_sem0, gs_landed0, bands,
// band_rows.
namespace reader_ct {
enum : uint32_t {
    REGIME,
    CB_IDX,
    CB_STAGE,
    CB_OUT,
    IDX_DEPTH,
    STAGE_DEPTH,
    WRITER_PICKS,
    ELEM_BYTES,
    FACE_ROW_BYTES,
    FACE_BYTES,
    TILE_BYTES,
    IDS_FACE_ROW_BYTES,
    IDS_FACE_BYTES,
    IDX_PAGE_BYTES,
    STAGE_PAGE_BYTES,
    LANDING_ALIGN,
    COMPACT,
    MAX_READS_PER_TRID,
    X_PAGE_BYTES,
    INDEX_PAGE_BYTES,
    PICK_BATCH,
    LAST_COLS,
    GATHER_SEM_ID,
    IDX_FACE_ROWS_MAX,
    PAD_GATE,
    GATE_SEM_ID,
    CUM1,
    NUM_TRISC,
    CB_READY,
    COUNT
};
}  // namespace reader_ct
// Common: addresses, the shared row's root core (NoC coordinates), the Geometry's shared words
// (GEOMETRY_SHARED_WORDS) from GEOMETRY_SHARED, then (group share) the NoC table from NOC_TABLE.
namespace reader_common {
enum : uint32_t {
    X_ADDR,
    INDEX_ADDR,
    ROOT_X,
    ROOT_Y,
    GEOMETRY_SHARED,
    NOC_TABLE = GEOMETRY_SHARED + GEOMETRY_SHARED_WORDS,
    COUNT = NOC_TABLE
};
}  // namespace reader_common
// Per-core: the Geometry's head (GEOMETRY_HEAD_WORDS) from GEOMETRY, the shared-row slots, then (group share) GS_ME
// and GS_BLOCKS GsBlocks of GS_BLOCK_WORDS; the stage_mcast channel (when attached) appends after them.
namespace reader_rt {
enum : uint32_t {
    GEOMETRY,
    SLICE_FIRST = GEOMETRY + GEOMETRY_HEAD_WORDS,
    SLICE_UNITS,
    GATHERED,
    GS_ME,
    GS_BLOCK0,
    COUNT = GS_ME  // without the group share
};
}  // namespace reader_rt
// Writer CT args; then TensorAccessorArgs of output. Named: gs_*, bands, band_rows, gs_stage_page_bytes.
namespace writer_ct {
enum : uint32_t {
    REGIME,
    CB_IDX,
    CB_STAGE,
    CB_OUT,
    WRITER_PICKS,
    ELEM_BYTES,
    FACE_ROW_BYTES,
    FACE_BYTES,
    TILE_BYTES,
    IDS_FACE_ROW_BYTES,
    IDS_FACE_BYTES,
    LANDING_ALIGN,
    COMPACT,
    PICK_BATCH,
    LAST_COLS,
    SPARSE_WRITES,
    OUT_DEPTH,
    GATE_SEM_ID,
    CUM1,
    CUM2,
    NUM_TRISC,
    CB_DONE0,
    COUNT
};
}  // namespace writer_ct
// Common: as the reader's (OUT_ADDR in place of the inputs' addresses).
namespace writer_common {
enum : uint32_t { OUT_ADDR, GEOMETRY_SHARED, NOC_TABLE = GEOMETRY_SHARED + GEOMETRY_SHARED_WORDS, COUNT = NOC_TABLE };
}  // namespace writer_common
namespace writer_rt {
enum : uint32_t { GEOMETRY, GS_ME = GEOMETRY + GEOMETRY_HEAD_WORDS, GS_BLOCK0, COUNT = GS_ME };
}  // namespace writer_rt
namespace trisc_ct {
enum : uint32_t {
    REGIME,
    CB_IDX,
    CB_STAGE,
    CB_OUT,
    IDX_DEPTH,
    STAGE_DEPTH,
    OUT_DEPTH,
    ELEM_BYTES,
    FACE_ROW_BYTES,
    FACE_BYTES,
    TILE_BYTES,
    IDS_FACE_ROW_BYTES,
    IDS_FACE_BYTES,
    IDX_PAGE_BYTES,
    STAGE_PAGE_BYTES,
    LANDING_ALIGN,
    COMPACT,
    PICK_BATCH,
    LAST_COLS,
    CB_READY,
    CB_DONE0,
    CUM2,
    CUM3,
    CUM4,
    CUM5,
    BANDS,
    BAND_ROWS,
    COUNT
};
}  // namespace trisc_ct
// TRISC: the Geometry's shared words (inner .. map_b, GEOMETRY_SHARED_WORDS) are common args from 0; the per-core list
// holds core_first, core_num.
namespace trisc_common {
enum : uint32_t { GEOMETRY_SHARED, COUNT = GEOMETRY_SHARED_WORDS };
}  // namespace trisc_common
namespace trisc_rt {
enum : uint32_t { CORE_FIRST, CORE_NUM, COUNT };
}  // namespace trisc_rt
}  // namespace gather_staged

// ===============================================================================================================
// gather_cols, direct realization (gather_direct_reader.cpp / gather_direct_writer.cpp)
// ===============================================================================================================
namespace gather_direct {
namespace cb {
constexpr uint32_t IDX = 0;
constexpr uint32_t SCRATCH = 1;
constexpr uint32_t OUT = 2;
}  // namespace cb
namespace kernel {
enum : uint32_t { READER, WRITER };
}  // namespace kernel
// Reader CT args; then TensorAccessorArgs of x, index.
namespace reader_ct {
enum : uint32_t {
    CB_IDX,
    CB_SCRATCH,
    CB_OUT,
    IDX_DEPTH,
    WRITER_PICKS,
    ELEM_BYTES,
    FACE_ROW_BYTES,
    FACE_BYTES,
    TILE_BYTES,
    IDS_FACE_ROW_BYTES,
    IDS_FACE_BYTES,
    IDX_PAGE_BYTES,
    X_PAGE_BYTES,
    INDEX_PAGE_BYTES,
    LAST_COLS,
    SLOT_ELEMS,
    SLOT_BYTES,
    MAX_READS_PER_TRID,
    IDX_FACE_ROWS_MAX,
    COUNT
};
}  // namespace reader_ct
// Common: addresses, then the Geometry's shared words (GEOMETRY_SHARED_WORDS) from GEOMETRY_SHARED.
namespace reader_common {
enum : uint32_t { X_ADDR, INDEX_ADDR, GEOMETRY_SHARED, COUNT = GEOMETRY_SHARED + GEOMETRY_SHARED_WORDS };
}  // namespace reader_common
// Per-core: the Geometry's head (GEOMETRY_HEAD_WORDS).
namespace reader_rt {
enum : uint32_t { GEOMETRY, COUNT = GEOMETRY_HEAD_WORDS };
}  // namespace reader_rt
// Writer CT args; then TensorAccessorArgs of output, x.
namespace writer_ct {
enum : uint32_t {
    CB_IDX,
    CB_SCRATCH,
    CB_OUT,
    IDX_DEPTH,
    WRITER_PICKS,
    ELEM_BYTES,
    FACE_ROW_BYTES,
    FACE_BYTES,
    TILE_BYTES,
    IDS_FACE_ROW_BYTES,
    IDS_FACE_BYTES,
    IDX_PAGE_BYTES,
    X_PAGE_BYTES,
    LAST_COLS,
    SLOT_ELEMS,
    SLOT_BYTES,
    MAX_READS_PER_TRID,
    SPARSE_WRITES,
    OUT_DEPTH,
    COUNT
};
}  // namespace writer_ct
// Common: addresses, then the Geometry's shared words from GEOMETRY_SHARED.
namespace writer_common {
enum : uint32_t { OUT_ADDR, X_ADDR, GEOMETRY_SHARED, COUNT = GEOMETRY_SHARED + GEOMETRY_SHARED_WORDS };
}  // namespace writer_common
// Per-core: the Geometry's head (GEOMETRY_HEAD_WORDS).
namespace writer_rt {
enum : uint32_t { GEOMETRY, COUNT = GEOMETRY_HEAD_WORDS };
}  // namespace writer_rt
}  // namespace gather_direct

}  // namespace aten_gather
