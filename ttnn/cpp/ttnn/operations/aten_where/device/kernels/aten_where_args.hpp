// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <cstdint>

// Circular buffers, argument slots and mode constants of the aten_where kernels. The kernels (through
// aten_where_walk.hpp, which includes this header) and the host program factory index every slot and compare
// every mode through these names, so the two sides agree by construction.
namespace aten_where {

// ---- Circular buffers: the generic op's ids, dense from 0. The kernels take them at the CT positions below. ----
namespace cb {
constexpr uint32_t COND = 0;
constexpr uint32_t A = 1;
constexpr uint32_t B = 2;
constexpr uint32_t OUT = 3;
}  // namespace cb

// ---- Kernel order in the ProgramDescriptor (= kernel handle in the cached Program). ----
namespace kernel_index {
enum : uint32_t { READER, WRITER, COMPUTE, COUNT };
}  // namespace kernel_index

// ---- Walk orders (CT arg WALK_ORDER). ----
constexpr uint32_t WALK_W_INNER = 0;    // (m, h, w): page order
constexpr uint32_t WALK_H_INNER = 1;    // (m, w, h)
constexpr uint32_t WALK_MAT_INNER = 2;  // (h, w, m)

// ---- Operand reader modes (CT arg per operand). ----
constexpr uint32_t MODE_STREAM = 0;        // kind "none": one page per output tile
constexpr uint32_t MODE_ELEMENT = 1;       // one-element tensor: one 64-B page, read by the writer on NoC1
constexpr uint32_t MODE_BCAST_BATCH = 2;   // whole tile, reused over the leading dims it broadcasts over
constexpr uint32_t MODE_BCAST_ROW = 3;     // row 0, expanded in DEST by compute
constexpr uint32_t MODE_BCAST_COL = 4;     // column 0, expanded in DEST by compute
constexpr uint32_t MODE_BCAST_SCALAR = 5;  // element (0,0) per matrix (numel > 1)
constexpr uint32_t MODE_NUMBER = 6;        // Python number: no CB, its DEST word is a compute common arg
constexpr uint32_t MODE_STREAM_NOC1 = 7;   // MODE_STREAM read by the writer on NoC1 (split reader)

// ---- Compute paths (CT arg COMPUTE_PATH). V = value holder width, C = cond holder width. ----
constexpr uint32_t PATH_V32_C16 = 0;
constexpr uint32_t PATH_V32_C32 = 1;
constexpr uint32_t PATH_V16_C16 = 2;
constexpr uint32_t PATH_V16_C32 = 3;

// ---- Cond masks by cond holder (CT arg COND_MASK): true iff (bits & mask) != 0. ----
constexpr uint32_t COND_MASK_NONE = 0;          // int32 cond: every bit counts
constexpr uint32_t COND_MASK_BF16 = 0x7FFF;     // bfloat16 cond: the value bits (-0.0 false)
constexpr uint32_t COND_MASK_F32 = 0x7FFFFFFF;  // float32 cond: every bit but the sign

// DEST slots one output tile occupies in the select chain (cond, a, b).
constexpr uint32_t DEST_SLOTS_PER_TILE = 3;
// A one-element tensor's read: one 64-B aligned DRAM read, the element is word 0 (also its CB page size).
constexpr uint32_t ELEM_READ_BYTES = 64;

// ---- Reader (NCRISC, NoC0) ----
// Compile-time args; the lead table (NUM_LEAD sizes, then NUM_LEAD strides each for cond, a, b) starts at
// LEAD_TABLE, then the TensorAccessorArgs of cond, a, b (an absent operand: the placeholder).
namespace reader_ct {
enum : uint32_t {
    CB_COND,
    CB_A,
    CB_B,
    BLOCK_TILES,
    PUSH_TILES,
    WALK_ORDER,
    TENSOR_MAT,
    TENSOR_HT,
    TENSOR_WT,
    MODE_COND,
    MODE_A,
    MODE_B,
    COND_PAGE_BYTES,
    VALUE_PAGE_BYTES,
    NUM_LEAD,
    LEAD_TABLE,  // = COUNT: first slot of the variable-length tail
    COUNT = LEAD_TABLE,
};
}  // namespace reader_ct
// Per-core runtime args; the tail at LEAD_DIGITS holds num_lead digits, then m_cond, m_a, m_b.
namespace reader_rt {
enum : uint32_t {
    M,
    H,
    W,
    CORE_TILES,
    LEAD_DIGITS,
    COUNT = LEAD_DIGITS,
};
}  // namespace reader_rt
// Common runtime args (same on every core): the operand addresses (0 for a number operand).
namespace reader_common {
enum : uint32_t { COND_ADDR, A_ADDR, B_ADDR, COUNT };
}  // namespace reader_common

// ---- Writer (BRISC, NoC1) ----
// Compile-time args, then the TensorAccessorArgs of out, cond, a, b.
namespace writer_ct {
enum : uint32_t {
    CB_OUT,
    BLOCK_TILES,
    PUSH_TILES,
    WALK_ORDER,
    TENSOR_MAT,
    TENSOR_HT,
    TENSOR_WT,
    OUT_PAGE_BYTES,
    VALID_ROWS_LAST,
    VALID_COLS_LAST,
    CB_COND,
    CB_A,
    CB_B,
    MODE_COND,
    MODE_A,
    MODE_B,
    COND_PAGE_BYTES,
    VALUE_PAGE_BYTES,
    COUNT,
};
}  // namespace writer_ct
namespace writer_rt {
enum : uint32_t { M, H, W, CORE_TILES, COUNT };
}  // namespace writer_rt
// Common runtime args (same on every core): every tensor address (0 for a number operand).
namespace writer_common {
enum : uint32_t { OUT_ADDR, COND_ADDR, A_ADDR, B_ADDR, COUNT };
}  // namespace writer_common

// ---- Compute ----
namespace compute_ct {
enum : uint32_t {
    CB_COND,
    CB_A,
    CB_B,
    CB_OUT,
    BLOCK_TILES,
    PUSH_TILES,
    COMPUTE_PATH,
    COND_MASK,
    MODE_COND,
    MODE_A,
    MODE_B,
    DEST_BLOCK,
    COUNT,
};
}  // namespace compute_ct
namespace compute_rt {
enum : uint32_t { CORE_TILES, COUNT };
}  // namespace compute_rt
// Common runtime args: the numbers' DEST words (0 when that operand is a tensor).
namespace compute_common {
enum : uint32_t { WORD_A, WORD_B, COUNT };
}  // namespace compute_common

}  // namespace aten_where
