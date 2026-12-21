// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <cstdint>

// Circular buffers, argument slots and kernel geometry of the ds41_kv_compressor kernels. The kernels and the
// program factory index every slot through these names.
//
// Runtime args are split by how they vary:
//   * common args: what every core gets (tensor addresses, valid, eps), rewritten on a cache hit;
//   * per-core args: the unit range a core owns, fixed by (ratio, rows) in the cache key.
namespace ds41_kv_compressor {

// Op geometry (the golden's fixed widths).
constexpr uint32_t D = 512;               // values per compressed row
constexpr uint32_t ROPE = 64;             // RoPE columns (the last 64 of a row)
constexpr uint32_t RECORD_BYTES = 320;    // one bfloat4_b row record
constexpr uint32_t UNIT_TOKENS = 8;       // tokens (p rows) per work unit: one 512-B half face of an fp32 tile
constexpr uint32_t P_DEPTH = 2;           // units of input buffered (reader runs one unit ahead)
constexpr uint32_t OUT_DEPTH = 2;         // units of output buffered (writer drains one unit behind)
constexpr uint32_t NSPLIT = 2;            // a unit is pushed in two parts
constexpr uint32_t SCRATCH_PAGE = 1024;   // writer scratch page bytes (also the raw norm_weight row: D * 2 B)
constexpr uint32_t ROPE_TABLE_TILES = 2;  // cos + sin tiles per unit

// Circular-buffer ids: the generic op's, dense from 0.
namespace cb {
constexpr uint32_t P_CHUNKS = 0;
constexpr uint32_t ROPE_TABLES = 1;
constexpr uint32_t WEIGHT_TILES = 2;
constexpr uint32_t LATENT_OUT = 3;
constexpr uint32_t RECORD_WORDS = 4;
constexpr uint32_t WRITER_SCRATCH = 5;
}  // namespace cb

// Kernel order in the ProgramDescriptor (= kernel handle in the cached Program).
namespace kernel_index {
enum : uint32_t { READER, WRITER, COMPUTE, COUNT };
}  // namespace kernel_index

// Reader compile-time args; TensorAccessorArgs of p, cos, sin, records follow from COUNT.
// SEM_* are semaphore ids taken from the descriptor (find_available_semaphore_id).
namespace reader_ct {
enum : uint32_t {
    RATIO,
    CB_P_CHUNKS,
    CB_ROPE_TABLES,
    TILES_IN,
    P_WT,
    UNIT_TOKENS,
    NSPLIT,
    BRISC_COLS,
    SEM_GATHER,
    CB_RECORD_WORDS,
    CB_WRITER_SCRATCH,
    R_TILES,
    ROWS_PER_UNIT,
    RECORD_BYTES,
    NC_ROWS,
    SEM_REC_READY,
    SEM_REC_DONE,
    COUNT
};
}  // namespace reader_ct

// Writer compile-time args; TensorAccessorArgs of norm_weight, latent, records, p follow from COUNT.
namespace writer_ct {
enum : uint32_t {
    RATIO,
    CB_WEIGHT_TILES,
    CB_LATENT_OUT,
    CB_RECORD_WORDS,
    CB_WRITER_SCRATCH,
    X_TILES,
    R_TILES,
    W_TILES,
    ROWS_PER_UNIT,
    RECORD_BYTES,
    CB_P_CHUNKS,
    TILES_IN,
    P_WT,
    NSPLIT,
    BRISC_COLS,
    SEM_GATHER,
    NC_ROWS,
    SEM_REC_READY,
    SEM_REC_DONE,
    OUT_DEPTH,
    COUNT
};
}  // namespace writer_ct

// Compute compile-time args.
namespace compute_ct {
enum : uint32_t {
    RATIO,
    CB_P_CHUNKS,
    CB_ROPE_TABLES,
    CB_WEIGHT_TILES,
    CB_LATENT_OUT,
    CB_RECORD_WORDS,
    TILES_IN,
    X_TILES,
    R_TILES,
    W_TILES,
    NSPLIT,
    COUNT
};
}  // namespace compute_ct

// Reader runtime args: per core (the Python's order, the common slots removed) and common.
namespace reader_rt {
enum : uint32_t { FIRST, COUNT_UNITS, COUNT };
}  // namespace reader_rt
namespace reader_common {
enum : uint32_t { P_ADDR, COS_ADDR, SIN_ADDR, REC_ADDR, VALID, COUNT };
}  // namespace reader_common

// Writer runtime args.
namespace writer_rt {
enum : uint32_t { FIRST, COUNT_UNITS, COUNT };
}  // namespace writer_rt
namespace writer_common {
enum : uint32_t { W_ADDR, LAT_ADDR, REC_ADDR, VALID, P_ADDR, COUNT };
}  // namespace writer_common

// Compute runtime args. EPS_BITS is the fp32 bit pattern of eps.
namespace compute_rt {
enum : uint32_t { COUNT_UNITS, COUNT };
}  // namespace compute_rt
namespace compute_common {
enum : uint32_t { EPS_BITS, COUNT };
}  // namespace compute_common

}  // namespace ds41_kv_compressor
