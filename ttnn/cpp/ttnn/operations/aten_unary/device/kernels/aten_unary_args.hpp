// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <cstdint>

// Circular buffers, kernel indices and argument slots of the aten_unary kernels. The kernels and the program
// factory index every slot through these names.
//
// Common runtime args carry what every core shares (the tensor addresses, the block quanta, the image geometry);
// per-core runtime args carry what differs by core (its share of the work split and its issue-order rotation).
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

// The edge cursor's args (aten_unary::EdgeTileCursor::from_args) lead the reader's and the writer's argument lists:
// the core's start position its per-core args, the image geometry (the same on every core) its common args. Each
// kernel's own slots continue after them.
namespace edge_position {
enum : uint32_t { START_ROW, START_COL, COUNT };
}  // namespace edge_position

namespace edge_geometry {
enum : uint32_t { TENSOR_ROW_TILES, TENSOR_COL_TILES, LAST_ROW_VALID, LAST_COL_VALID, COUNT };
}  // namespace edge_geometry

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

// Per-core runtime args, after edge_position. ROTATION is read only when bank_stagger.
namespace reader_rt {
enum : uint32_t { START_TILE = edge_position::COUNT, CORE_TILES, ROTATION, START_SUB, COUNT };
}  // namespace reader_rt

// Common runtime args of the reader, after edge_geometry. SRC_ADDR and DST_ADDR are x's and y's addresses (Buffer*
// bindings); DST_ADDR serves the empty-face writes the reader issues under empty_faces_by_reader.
namespace reader_common {
enum : uint32_t {
    SRC_ADDR = edge_geometry::COUNT,
    BLOCK_TILES,
    RELEASE_TILES,
    LEAD_TILES,
    DST_ADDR,
    WINDOW_GROUPS,
    COUNT
};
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

// Per-core runtime args, after edge_position. ROTATION is read only when bank_stagger.
namespace writer_rt {
enum : uint32_t { START_TILE = edge_position::COUNT, CORE_TILES, ROTATION, START_SUB, COUNT };
}  // namespace writer_rt

// Common runtime args of the writer, after edge_geometry. DST_ADDR is y's address (a Buffer* binding).
namespace writer_common {
enum : uint32_t { DST_ADDR = edge_geometry::COUNT, BLOCK_TILES, COUNT };
}  // namespace writer_common

// ---- Compute (TRISC) ----
namespace compute_ct {
enum : uint32_t { CB_INPUT_TILES, CB_OUTPUT_TILES, SFPU_VECTOR_MODE, SFPU_ROW_ITERATIONS, COUNT };
}  // namespace compute_ct

namespace compute_rt {
enum : uint32_t { CORE_TILES, COUNT };
}  // namespace compute_rt

}  // namespace aten_unary
