// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <cstdint>

#include "aten_compare_walk.hpp"

// Circular buffers, argument slots, variant codes and kernel indices of the aten_compare kernels. The kernels and
// the program factory index every slot through these names (host and device include this one header).
//
// Common runtime args carry what is the same on every core (the walk geometry, the tensor addresses and, on the
// compute kernel, the Python number b's bits and class, per call and rewritten on a cache hit); per-core runtime
// args carry each core's run (tile count, first walk position, page ids there).
namespace aten_compare {

// Kernel order in the ProgramDescriptor (= kernel handle in the cached Program).
namespace kernel {
enum : uint32_t { READER, WRITER, COMPUTE, COUNT };
}  // namespace kernel

// The generic op's ids, unchanged (slot 3 is unused since cb_zero_fill left).
namespace cb {
constexpr uint32_t A_TILES = 0;      // a's tiles, reader -> compute
constexpr uint32_t B_TILES = 1;      // b's tiles, reader -> compute (absent when b is a number)
constexpr uint32_t OUT_TILES = 2;    // result tiles (BFLOAT16 1.0 / 0.0), compute -> writer
constexpr uint32_t OUT_STAGING = 4;  // row1_gather: writer-private ring of pre-zeroed output pages
constexpr uint32_t MAX_ID = OUT_STAGING;
}  // namespace cb

// Reader expansion modes (per operand, compile time).
constexpr uint32_t EXPAND_NONE = 0;    // stream operand: one page per output tile (none / batch kinds)
constexpr uint32_t EXPAND_ROWS = 1;    // row 0 replicated down (row kind)
constexpr uint32_t EXPAND_COLS = 2;    // col 0 replicated across (col kind)
constexpr uint32_t EXPAND_BOTH = 3;    // element (0,0) replicated (scalar kind)
constexpr uint32_t EXPAND_ABSENT = 4;  // no tensor operand (b is a Python number)

// Compute op codes.
constexpr uint32_t CMP_EQ = 0;
constexpr uint32_t CMP_NE = 1;
constexpr uint32_t CMP_LT = 2;
constexpr uint32_t CMP_LE = 3;
constexpr uint32_t CMP_GT = 4;
constexpr uint32_t CMP_GE = 5;
constexpr uint32_t LOGICAL_AND = 6;
constexpr uint32_t LOGICAL_OR = 7;
constexpr uint32_t LOGICAL_XOR = 8;

// Comparison domain (the compute's `holder` CT arg).
constexpr uint32_t HOLDER_BF16_AS_UINT16 = 0;
constexpr uint32_t HOLDER_FLOAT32 = 1;
constexpr uint32_t HOLDER_INT32 = 2;

// Operand load kinds (per operand compute CT args).
constexpr uint32_t KIND_BF16_SM16 = 0;
constexpr uint32_t KIND_FLOAT32 = 1;
constexpr uint32_t KIND_INT32 = 2;
constexpr uint32_t KIND_BF16_WIDE = 3;
constexpr uint32_t KIND_INT32_TO_FLOAT32 = 4;
constexpr uint32_t KIND_INT32_TO_BF16 = 5;

// number_class of a Python number b.
constexpr uint32_t NUMBER_IN_RANGE = 0;
constexpr uint32_t NUMBER_ABOVE_ALL = 1;
constexpr uint32_t NUMBER_BELOW_ALL = 2;

// Compute load broadcast codes (ckl::BroadcastDim); 0 = no broadcast in the load (reader expands in L1).
constexpr uint32_t BCAST_NONE = 0;
constexpr uint32_t BCAST_COL = 1;
constexpr uint32_t BCAST_ROW = 2;
constexpr uint32_t BCAST_SCALAR = 3;

// ---- reader ----
namespace reader_ct {
enum : uint32_t {
    BLOCK_TILES,
    CB_DEPTH,
    READ_AHEAD,
    CB_A,
    CB_B,
    A_EXPAND,
    B_EXPAND,
    A_ELEM_BYTES,
    B_ELEM_BYTES,
    HT_LEVEL,
    A_PAGES,
    B_PAGES,
    LINEAR,
    BOTTOM_EDGE,
    GATHER_TILES,
    GATHER_ROW_STRIDE,
    GATHER_BREAKS,
    NOC1_SHARE_NUM,
    NOC1_SHARE_DEN,
    A_L1_EXPAND,
    B_L1_EXPAND,
    SPLIT_STREAM,
    RES_SHARE_NUM,
    RES_SHARE_DEN,
    COUNT  // a's TensorAccessorArgs start here, b's (a's again when b is a number) follow
};
}  // namespace reader_ct

namespace reader_rt {
enum : uint32_t {
    CORE_TILES,
    CTR,  // WALK_DIMS words: the core's first walk position
    A_IDX = CTR + WALK_DIMS,
    B_IDX,
    RES_PHASE,
    COUNT
};
}  // namespace reader_rt

namespace reader_common {
enum : uint32_t {
    EXT,  // WALK_DIMS words
    A_DELTA = EXT + WALK_DIMS,
    B_DELTA = A_DELTA + WALK_DIMS,
    LAST_ROW_VALID_ROWS = B_DELTA + WALK_DIMS,
    LINEAR_STRIDE,
    A_ADDR,
    B_ADDR,  // 0 when b is a number
    COUNT
};
}  // namespace reader_common

// ---- writer ----
namespace writer_ct {
enum : uint32_t {
    BLOCK_TILES,
    CB_OUT,
    HT_LEVEL,
    LINEAR,
    GATHER_TILES,
    GATHER_ROW_STRIDE,
    GATHER_BREAKS,
    CB_STAGING,
    STAGING_TILES,
    STAGING_BATCH,
    NOC0_SHARE_NUM,
    NOC0_SHARE_DEN,
    FLUSH_BLOCKS,
    OUT_RING_PAGES,
    COUNT  // the output's TensorAccessorArgs start here
};
}  // namespace writer_ct

namespace writer_rt {
enum : uint32_t {
    CORE_TILES,
    CTR,  // WALK_DIMS words
    OUT_IDX = CTR + WALK_DIMS,
    COUNT
};
}  // namespace writer_rt

namespace writer_common {
enum : uint32_t {
    EXT,  // WALK_DIMS words
    OUT_DELTA = EXT + WALK_DIMS,
    LAST_ROW_VALID_ROWS = OUT_DELTA + WALK_DIMS,
    LAST_COL_VALID_COLS,
    LINEAR_STRIDE,
    OUT_ADDR,
    COUNT
};
}  // namespace writer_common

// ---- compute ----
namespace compute_ct {
enum : uint32_t {
    BLOCK_TILES,
    OP_CODE,
    HOLDER,
    CB_A,
    CB_B,
    CB_OUT,
    A_RESIDENT,
    B_RESIDENT,
    B_IS_NUMBER,
    GATHER_TILES,
    GATHER_BREAKS,
    A_KIND,
    B_KIND,
    A_BCAST,
    B_BCAST,
    PADDED,
    HT_LEVEL,
    COUNT
};
}  // namespace compute_ct

namespace compute_rt {
enum : uint32_t {
    CORE_TILES,
    CTR,  // WALK_DIMS words
    A_IDX = CTR + WALK_DIMS,
    B_IDX,
    COUNT
};
}  // namespace compute_rt

namespace compute_common {
enum : uint32_t {
    EXT,  // WALK_DIMS words
    A_DELTA = EXT + WALK_DIMS,
    B_DELTA = A_DELTA + WALK_DIMS,
    LAST_ROW_VALID_ROWS = B_DELTA + WALK_DIMS,
    LAST_COL_VALID_COLS,
    NUMBER_BITS,   // b a number: its bits in the comparison dtype (per call, rewritten on a cache hit); else 0
    NUMBER_CLASS,  // b a number: its NUMBER_* class (per call, rewritten on a cache hit); else 0
    COUNT
};
}  // namespace compute_common

}  // namespace aten_compare
