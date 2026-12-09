// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <cstdint>

// Circular buffers, compile-time-arg positions and runtime-arg slots of the aten_pool kernels. The kernels
// (through aten_pool_common.hpp) and the program factory index every slot through these names.
//
// Host code lives in ttnn::operations::aten_pool, so it names this namespace `::aten_pool`.
namespace aten_pool {

// The generic op's ids, dense from 0, unchanged.
namespace cb {
constexpr uint32_t IN_TILES = 0;           // reader -> P1
constexpr uint32_t COLS_RM = 1;            // P1 -> P2 (alias group A)
constexpr uint32_t WPOOL_TILES = 2;        // P2 -> P2b
constexpr uint32_t WPOOL_RM = 3;           // P2b -> P3 (alias group A)
constexpr uint32_t OUT_TILES = 4;          // P3 -> writer
constexpr uint32_t WPOOL_IDX_TILES = 5;    // *_IDX unpacked index tiles
constexpr uint32_t WPOOL_IDX_RM = 6;       // *_IDX unpacked index RM rows
constexpr uint32_t OUT_IDX_TILES = 7;      // P3 -> writer: index tiles
constexpr uint32_t COLS_RS = 8;            // ragged W re-stride
constexpr uint32_t WPOOL_RS = 9;           // ragged H re-stride
constexpr uint32_t WPOOL_IDX_RS = 10;      // ragged H re-stride, indices
constexpr uint32_t GW_PLANE_SLOTS = 11;    // global_window: reader -> compute
constexpr uint32_t GW_VALUES = 12;         // global_window: compute -> writer
constexpr uint32_t GW_OUT_STAGING = 13;    // global_window: writer only
constexpr uint32_t GW_ZERO_BODY = 14;      // global_window: reader only
constexpr uint32_t MAX_ID = GW_ZERO_BODY;  // checked against hal::get_num_dataflow_buffers()
}  // namespace cb

// Compile-time args shared by all three kernels, in the generic op's order (aten_pool_common.hpp).
// The reader continues at COUNT with TensorAccessorArgs(x) then TensorAccessorArgs(out); the writer with
// TensorAccessorArgs(out) then TensorAccessorArgs(out_idx, or out when there are no indices). Compute has none.
namespace shared_ct {
enum : uint32_t {
    CB_IN_TILES,            // 0
    CB_COLS_RM,             // 1
    CB_WPOOL_TILES,         // 2
    CB_WPOOL_RM,            // 3
    CB_OUT_TILES,           // 4
    H,                      // 5
    W,                      // 6
    OH,                     // 7
    OW,                     // 8
    KH,                     // 9
    KW,                     // 10
    SH,                     // 11
    SW,                     // 12
    PT,                     // 13
    PL,                     // 14
    DH,                     // 15
    DW,                     // 16
    PLANES,                 // 17
    BLOCK_PLANES,           // 18 sections per block
    BLOCK_OUT_H_TILES,      // 19
    BLOCK_OUT_W_TILES,      // 20
    BLOCK_IN_H_TILES,       // 21
    BLOCK_IN_W_TILES,       // 22
    PRE_TILE_ROWS_H,        // 23
    POST_TILE_ROWS_H,       // 24
    PRE_TILE_ROWS_W,        // 25
    POST_TILE_ROWS_W,       // 26
    ALIAS_PAGES,            // 27
    IN_PAGE_BYTES,          // 28
    OUT_PAGE_BYTES,         // 29
    IN_ROWS_PER_BATCH,      // 30
    IN_ROWS_IN_FLIGHT,      // 31
    IN_W_VALID_ROWS,        // 32 W % 32
    IN_H_VALID_ROWS,        // 33 H % 32
    FILL_IDENTITY_W,        // 34
    FILL_IDENTITY_H,        // 35
    OUT_VALID_ROWS,         // 36 OH % 32
    OUT_VALID_COLS,         // 37 OW % 32
    VALUE_32BIT,            // 38
    INT_VALUES,             // 39
    WITH_INDICES,           // 40
    CB_WPOOL_IDX_TILES,     // 41
    CB_WPOOL_IDX_RM,        // 42
    CB_OUT_IDX_TILES,       // 43
    ALIAS_PAGES_WPOOL,      // 44
    IDX_PAGE_BYTES,         // 45
    TRIM_LAST_ROW,          // 46
    TRIM_LAST_COL,          // 47
    READ_BATCHES_ON_WIRE,   // 48
    DEPTH_FOLD,             // 49
    D,                      // 50
    OD,                     // 51
    KD,                     // 52
    SD,                     // 53
    PD,                     // 54
    DD,                     // 55
    AVG,                    // 56
    COUNT_INCLUDE_PAD,      // 57
    OVERRIDE_RECIP_BITS,    // 58
    AVG_TAPS_PER_PASS,      // 59
    IDENTITY_ROWS_ONCE,     // 60
    RAGGED_H,               // 61
    RAGGED_W,               // 62
    RAGGED_D,               // 63
    ADAPTIVE,               // 64
    CB_COLS_RS,             // 65
    CB_WPOOL_RS,            // 66
    CB_WPOOL_IDX_RS,        // 67
    RS_TILE_ROWS_W,         // 68
    RS_TILE_ROWS_H,         // 69
    GLOBAL_WINDOW,          // 70
    GW_SLOT_ROWS,           // 71
    GW_PLANES_PER_TILE,     // 72
    CB_GW_PLANE_SLOTS,      // 73
    CB_GW_VALUES,           // 74
    CB_GW_OUT_STAGING,      // 75
    GW_IN_TILES_IN_FLIGHT,  // 76
    GW_READ_TILES_ON_WIRE,  // 77
    GW_OUT_SLOTS,           // 78
    GW_ZERO_FIRST,          // 79
    GW_READER_BODY_STRIDE,  // 80
    CB_GW_ZERO_BODY,        // 81
    PACKED_INDEX,           // 82
    OUT_ROT_BANKS,          // 83
    COUNT                   // 84 = num_shared_ct_args
};
}  // namespace shared_ct

// Per-core runtime args, the same layout on all three kernels: this core owns units
// UNIT_START + i * UNIT_STRIDE, i < NUM_UNITS (UNIT_STRIDE, the core count, is a common arg of each kernel).
// Fixed by the cache key: a hit never rewrites them.
namespace core_rt {
enum : uint32_t { UNIT_START, NUM_UNITS, COUNT };
}  // namespace core_rt

// Common runtime args of the reader (the generic op's per-core slots 0, 4 and 3, the same on every core).
// UNIT_STRIDE is fixed by the cache key; a hit rewrites only the addresses.
namespace reader_common {
enum : uint32_t { X_ADDR, OUT_ADDR, UNIT_STRIDE, COUNT };
}  // namespace reader_common

// Common runtime args of the writer (the generic op's per-core slots 0, 3 and 4). IDX_ADDR is 0 without indices.
namespace writer_common {
enum : uint32_t { OUT_ADDR, IDX_ADDR, UNIT_STRIDE, COUNT };
}  // namespace writer_common

// Common runtime args of the compute kernel (the generic op's per-core slot 2, the same on every core).
namespace compute_common {
enum : uint32_t { UNIT_STRIDE, COUNT };
}  // namespace compute_common

// global_window: an output tile's head (the value at (0, 0) and zeros) is its first face row rounded up to this many
// bytes, a DRAM write burst; the writer's staging ring holds one head per slot (aten_pool_common.hpp gw_head_bytes),
// and the host sizes cb::GW_OUT_STAGING from the same quantum.
constexpr uint32_t GW_HEAD_QUANTUM_BYTES = 64;

// Kernel order in the ProgramDescriptor (its index in the cached Program).
namespace kernel_index {
enum : uint32_t { READER, WRITER, COMPUTE, COUNT };
}  // namespace kernel_index

}  // namespace aten_pool
