// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <cstdint>

// Circular buffers, compile-time-arg positions and common-runtime-arg slots of the aten_cat kernels. The kernels
// (aten_cat_reader.cpp, aten_cat_writer.cpp, aten_cat_common.hpp, aten_cat_w_compose.hpp) and the program factory
// index every slot through these names. There are no per-core runtime args: every core derives its output-page range
// and walker state from its logical index and the common args, so a dispatch writes no per-core record.
namespace aten_cat {

// Dense from 0, the generic op's ids.
namespace cb {
constexpr uint32_t OUTPUT_TILES = 0;   // a block of output tiles: filled by the reader, drained by the writer
constexpr uint32_t STAGING_TILES = 1;  // assemble only: staged source tiles (assemble_w: + one pre-zeroed scratch tile)
}  // namespace cb

// The reader's CT `regime` (the program variant), also the writer's CT REGIME.
namespace regime {
constexpr uint32_t TILE_RUNS = 0;
constexpr uint32_t ASSEMBLE_H = 1;
constexpr uint32_t ASSEMBLE_W = 2;
}  // namespace regime

// Blocking knobs (one definition each, shared by the host and the kernels' static_asserts).
constexpr uint32_t BLOCK_TILES = 8;      // output pages per CB handshake / read barrier / write flush
constexpr uint32_t CB_DEPTH_BLOCKS = 2;  // cb::OUTPUT_TILES depth in blocks (assemble_h writer staging needs 2)
constexpr uint32_t STAGING_SOURCES_PER_TILE = 2;  // cb::STAGING_TILES holds this x BLOCK_TILES staged source tiles
constexpr uint32_t MAX_BANK_CLASSES = 2;          // DRAM columns the class records hold

// tile_runs: one DRAM bank class record, class h at tile_runs_arg::CLASS + CLASS_STRIDE * h (an unused class: all 0).
namespace class_field {
enum : uint32_t {
    FIRST_COLUMN,      // x0: the class's logical worker columns are [x0, x0 + cols)
    COLUMNS,           // cols
    PAGES_PER_CORE,    // bank-affine split: class pages per core ...
    CORES_WITH_EXTRA,  // ... and how many of the class's cores hold one more (both 0 without the split)
    BANK_MASK,         // bit b: bank b belongs to the class
    BANK_COUNT,        // banks in the class
    WORDS
};
}  // namespace class_field
constexpr uint32_t CLASS_STRIDE = class_field::WORDS;

// The per-input tables: input k's record at TABLE + STRIDE * k (tile_runs_arg::TABLE / assemble_arg::TABLE).
namespace run_record {
enum : uint32_t { INPUT_ADDR, RUN_PAGES, WORDS };  // tile_runs: (addr_k, run_k)
}  // namespace run_record
namespace assemble_record {
enum : uint32_t { INPUT_ADDR, ALONG_DIM, DIM_OFFSET, WORDS };  // assemble: (addr_k, along_k, off_k)
}  // namespace assemble_record
constexpr uint32_t TABLE_STRIDE = run_record::WORDS;
constexpr uint32_t ASSEMBLE_TABLE_STRIDE = assemble_record::WORDS;

// Reader (NCRISC) compile-time args; TensorAccessorArgs of the inputs' shared spec (kept[0]) start at COUNT.
namespace reader_ct {
enum : uint32_t {
    CB_OUTPUT_TILES,
    BLOCK_TILES,
    TILE_BYTES,
    ELEM_BYTES,
    MASK_PADDING,
    REGIME,
    CB_STAGING_TILES,
    STAGING_TILES,
    WRITER_ZEROS,
    WRITER_SHARES,
    CB_DEPTH_BLOCKS,
    HANDSHAKE_TILES,
    READ_AHEAD,
    BANK_SPLIT,
    COUNT  // = 14: TensorAccessorArgs(input) follow
};
}  // namespace reader_ct

// Writer (BRISC) compile-time args; TensorAccessorArgs(output) start at COUNT, the inputs' shared spec after them.
namespace writer_ct {
enum : uint32_t {
    CB_OUTPUT_TILES,
    BLOCK_TILES,
    TILE_BYTES,
    ELEM_BYTES,
    ZERO_PADDING,
    WRITER_SHARES,
    HANDSHAKE_TILES,
    BANK_SPLIT,
    BANK_NOCS,
    REGIME,
    CB_STAGING_TILES,
    STAGING_TILES,
    COUNT  // = 12: TensorAccessorArgs(output), then TensorAccessorArgs(input)
};
}  // namespace writer_ct

// Common runtime args of the reader (base 0). The writer's are [OUT_ADDR] followed by the reader's whole list
// (base writer_arg::READER_BASE).
namespace common_arg {
enum : uint32_t {
    N_INPUTS,
    HT,
    WT,
    VALID_ROWS_LAST,
    VALID_COLS_LAST,
    GRID_X,       // core idx = y * grid_x + x (row-wise) ...
    BASE_TILES,   // ... holds base_tiles + (idx < extra_tiles) output pages,
    EXTRA_TILES,  // starting at idx * base_tiles + min(idx, extra_tiles)
    GEOMETRY_COUNT
};
}  // namespace common_arg

// tile_runs: after the shared geometry.
namespace tile_runs_arg {
enum : uint32_t {
    RUN_OUT = common_arg::GEOMETRY_COUNT,            // sum of run_k
    BANKS,                                           // page p sits in bank p mod banks (1 without bank classes)
    CLASS,                                           // CLASS_STRIDE x MAX_BANK_CLASSES words; unused class: all 0
    TABLE = CLASS + CLASS_STRIDE * MAX_BANK_CLASSES  // (addr_k, run_k) x n_inputs; addr_k at TABLE + TABLE_STRIDE*k
};
}  // namespace tile_runs_arg

// assemble_h / assemble_w: after the shared geometry.
namespace assemble_arg {
enum : uint32_t {
    OUT_ALONG_TILES = common_arg::GEOMETRY_COUNT,
    INNER,
    TOTAL_ALONG,
    TABLE  // (addr_k, along_k, off_k) x n_inputs; addr_k at TABLE + ASSEMBLE_TABLE_STRIDE*k
};
}  // namespace assemble_arg

// Writer common args: the output address, then the reader's common args.
namespace writer_arg {
enum : uint32_t { OUT_ADDR, READER_BASE };
}  // namespace writer_arg

// Kernel order in the ProgramDescriptor (no compute kernel: bits move unchanged).
namespace kernel_index {
enum : uint32_t { READER, WRITER, COUNT };
}  // namespace kernel_index

}  // namespace aten_cat
