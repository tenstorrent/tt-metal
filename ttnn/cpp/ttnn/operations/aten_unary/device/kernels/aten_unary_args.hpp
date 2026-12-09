// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <cstdint>

// Circular buffers, kernel indices and argument slots of the aten_unary kernels. The kernels and the program
// factory index every slot through these names.
//
// Common runtime args carry what every core shares (the tensor addresses the Python gave every core, the block
// quanta); per-core runtime args carry the work split, in the Python's order with the common slots removed.
namespace aten_unary {

// The generic op's ids, unchanged (not dense: the kernels and the Python used these values).
namespace cb {
constexpr uint32_t INPUT_TILES = 0;    // x units: reader -> compute
constexpr uint32_t OUTPUT_TILES = 16;  // y units: compute -> writer
constexpr uint32_t ZERO_FACES = 17;    // persistent zero page (edge_tile_stream with empty faces from the zero page)
constexpr uint32_t TAIL_STAGING = 18;  // column-tail staging faces (narrow column edges)
}  // namespace cb

// Order of ProgramDescriptor::kernels: a kernel's handle in the cached Program.
namespace kernel_index {
enum : uint32_t { READER, WRITER, COMPUTE, COUNT };
}  // namespace kernel_index

// llk VectorMode values (tt_llk llk_defs.h): the compute kernel's SFPU_VECTOR_MODE compile-time arg.
namespace vector_mode {
constexpr uint32_t FACE0 = 0;
constexpr uint32_t R = 1;
constexpr uint32_t C = 2;
constexpr uint32_t RC = 4;
}  // namespace vector_mode

// ---- Reader (NCRISC) ----
// Compile-time args; TensorAccessorArgs(x) starts at COUNT, TensorAccessorArgs(y) right after it.
namespace reader_ct {
enum : uint32_t {
    CB_INPUT_TILES,
    HAS_EDGE_TILES,
    BANK_STAGGER,
    EMPTY_FACES_BY_READER,
    CB_ZERO_FACES,
    UNIT_SHIFT,
    HAS_ROW_TAILS,
    STAGE_COLUMN_TAILS,
    COUNT
};
}  // namespace reader_ct

// Per-core runtime args. START_ROW .. LAST_COL_VALID are the edge cursor's six consecutive args
// (aten_unary::EdgeTileCursor::from_args(reader_rt::START_ROW)). DST_ADDR is y's address (a Buffer* binding).
namespace reader_rt {
enum : uint32_t {
    START_TILE,
    CORE_TILES,
    START_ROW,
    START_COL,
    TENSOR_ROW_TILES,
    TENSOR_COL_TILES,
    LAST_ROW_VALID,
    LAST_COL_VALID,
    ROTATION,
    LEAD_TILES,
    DST_ADDR,
    WINDOW_GROUPS,
    START_SUB,
    COUNT
};
}  // namespace reader_rt

// Common runtime args of the reader. SRC_ADDR is x's address (a Buffer* binding).
namespace reader_common {
enum : uint32_t { SRC_ADDR, BLOCK_TILES, RELEASE_TILES, COUNT };
}  // namespace reader_common

// ---- Writer (BRISC) ----
// Compile-time args; TensorAccessorArgs(y) starts at COUNT.
namespace writer_ct {
enum : uint32_t {
    CB_OUTPUT_TILES,
    HAS_EDGE_TILES,
    ELEM_BYTES,
    CB_ZERO_FACES,
    EMPTY_FACES_FROM_ZERO_PAGE,
    BANK_STAGGER,
    STAGE_COLUMN_TAILS,
    CB_TAIL_STAGING,
    EMPTY_FACES_BY_READER,
    UNIT_SHIFT,
    HAS_ROW_TAILS,
    IN_PLACE_COLUMN_TAILS,
    COUNT
};
}  // namespace writer_ct

// Per-core runtime args; START_ROW .. LAST_COL_VALID are the edge cursor's six consecutive args.
namespace writer_rt {
enum : uint32_t {
    START_TILE,
    CORE_TILES,
    START_ROW,
    START_COL,
    TENSOR_ROW_TILES,
    TENSOR_COL_TILES,
    LAST_ROW_VALID,
    LAST_COL_VALID,
    ROTATION,
    START_SUB,
    COUNT
};
}  // namespace writer_rt

// Common runtime args of the writer. DST_ADDR is y's address (a Buffer* binding).
namespace writer_common {
enum : uint32_t { DST_ADDR, BLOCK_TILES, COUNT };
}  // namespace writer_common

// ---- Compute (TRISC) ----
namespace compute_ct {
enum : uint32_t { CB_INPUT_TILES, CB_OUTPUT_TILES, SFPU_VECTOR_MODE, SFPU_ROW_ITERATIONS, COUNT };
}  // namespace compute_ct

namespace compute_rt {
enum : uint32_t { CORE_TILES, COUNT };
}  // namespace compute_rt

}  // namespace aten_unary
