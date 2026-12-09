// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <cstdint>

// Circular buffers, argument slots and kernel indices of the aten_binary kernels. The kernels and the host
// (program factory) index every slot through these names.
//
//   * common runtime args: what is the same on every core (buffer addresses, the walker's geometry, the
//     per-call scalar words);
//   * per-core runtime args: the work split and each core's walker start.
namespace aten_binary {

// Dense from 0, the generic op's ids.
namespace cb {
constexpr uint32_t A_TILES = 0;    // a tiles: reader -> compute
constexpr uint32_t B_TILES = 1;    // b tiles (one per a tile, or one per held run): reader -> compute
constexpr uint32_t OUT_TILES = 2;  // result tiles: compute -> writer
}  // namespace cb

// Order of the kernels in ProgramDescriptor::kernels (= their handles in the cached Program).
namespace kernel_index {
enum : uint32_t { READER, WRITER, COMPUTE, COUNT };
}  // namespace kernel_index

// Fixed width of the reader's broadcast-walker lead-group arrays.
constexpr uint32_t MAX_B_LEAD_GROUPS = 4;

// How the reader delivers b (reader CT arg B_SOURCE).
namespace b_source {
constexpr uint32_t PAGED = 0;  // one b page per a tile
constexpr uint32_t NONE = 1;   // Python-number b: no b CB, no b reads
constexpr uint32_t HELD = 2;   // one b page per run of tiles sharing it
}  // namespace b_source

// b's intra-tile broadcast (= ckl::BroadcastDim values).
namespace bcast {
constexpr uint32_t NONE = 0;
constexpr uint32_t COL = 1;
constexpr uint32_t ROW = 2;
constexpr uint32_t SCALAR = 3;
}  // namespace bcast

// Compute CT arg OP_CODE.
namespace op_code {
constexpr uint32_t ADD = 0;
constexpr uint32_t SUB = 1;
constexpr uint32_t MUL = 2;
constexpr uint32_t DIV = 3;
}  // namespace op_code

// ---- Reader (RISCV_1) ----
// Compile-time args; a's TensorAccessorArgs start at COUNT, b's follow them (a's again as a placeholder when b is a
// Python number).
namespace reader_ct {
enum : uint32_t {
    CB_A,
    CB_B,
    BLOCK_TILES,
    B_SOURCE,
    B_BCAST,
    ELEM_BYTES,
    SUBBLOCK_TILES,
    TRIM_ROWS,
    RING_PAGES,
    COL_WALK,
    NOC_SPLIT,
    COUNT
};
}  // namespace reader_ct

// Common: the walker geometry, then the MAX_B_LEAD_GROUPS lead-group extents and strides, then held b's run length.
namespace reader_common {
enum : uint32_t {
    A_ADDR,
    B_ADDR,
    TILE_COLS,
    TILE_ROWS,
    B_COL_STEP,
    B_ROW_STEP,
    B_TILE_COLS,
    LEAD_EXT,
    LEAD_STRIDE = LEAD_EXT + MAX_B_LEAD_GROUPS,
    RUN_LEN = LEAD_STRIDE + MAX_B_LEAD_GROUPS,
    COUNT
};
}  // namespace reader_common

// Per-core: LEAD_IDX0 starts the core's MAX_B_LEAD_GROUPS lead-group start indices.
namespace reader_rt {
enum : uint32_t {
    CORE_START_TILE,
    CORE_FLAT_TILES,
    C0,
    R0,
    B_PAGE0,
    LEAD_IDX0,
    RUN_POS0 = LEAD_IDX0 + MAX_B_LEAD_GROUPS,
    A_PAGE0,
    COUNT
};
}  // namespace reader_rt

// ---- Writer (RISCV_0) ----
// out's TensorAccessorArgs start at COUNT.
namespace writer_ct {
enum : uint32_t { CB_OUT, BLOCK_TILES, SUBBLOCK_TILES, COL_WALK, NOC_SPLIT, COUNT };
}  // namespace writer_ct

namespace writer_common {
enum : uint32_t { OUT_ADDR, TILE_COLS, TILE_ROWS, COUNT };
}  // namespace writer_common

namespace writer_rt {
enum : uint32_t { CORE_START_TILE, CORE_FLAT_TILES, R0, C0, A_PAGE0, COUNT };
}  // namespace writer_rt

// ---- Compute ----
namespace compute_ct {
enum : uint32_t {
    CB_A,
    CB_B,
    CB_OUT,
    BLOCK_TILES,  // the handoff sub-block
    OP_CODE,
    SYNC_QUANTUM,
    HAS_ALPHA,
    B_IS_SCALAR,
    FUSED_RNE,
    B_BCAST,
    B_HELD,
    RING_PAGES,
    COUNT
};
}  // namespace compute_ct

namespace compute_common {
enum : uint32_t { ALPHA_BITS, B_SCALAR_BITS, RUN_LEN, COUNT };
}  // namespace compute_common

namespace compute_rt {
enum : uint32_t { CORE_FLAT_TILES, RUN_POS0, COUNT };
}  // namespace compute_rt

}  // namespace aten_binary
