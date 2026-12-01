// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <cstdint>

// Circular buffers, argument slots and kernel order of the groupnorm_sc_N_1_HW_C_b kernels. The kernels and the
// program factory index every slot through these names.
//
// Kernel order in the descriptor (and so the kernel's handle in the cached Program): the readers, then the writers,
// then the compute kernels, each group holding only the kernels its variant creates (Plan::n_reader_kernels,
// n_writer_kernels, n_compute_kernels in device/groupnorm_sc_N_1_HW_C_b_planner.hpp):
//   readers  [NoC pairing (read NOC0, write NOC1), swapped pairing (read NOC1)]
//   writers  [root, root swapped, member, member swapped]
//   compute  [root, member]
// Every kernel of one role has the same per-core slot layout below, so a cache hit walks the role's index range.
namespace groupnorm_sc_N_1_HW_C_b {

// The generic op's ids, unchanged.
namespace cb {
constexpr uint32_t INPUT_RM = 0;
constexpr uint32_t OUTPUT_RM = 1;     // sharded RM: the output shard
constexpr uint32_t INPUT_TILES = 2;   // input ring, pass-1 view (alias group A)
constexpr uint32_t INPUT_KEEP = 3;    // input ring, pass-2 view (alias group A)
constexpr uint32_t OUTPUT_TILES = 5;  // interleaved: the writer's output share; sharded TILE: the output shard
constexpr uint32_t NEG_ONE = 6;       // constant -1 (bf16)
constexpr uint32_t SUM_ACC = 7;       // alias group E
constexpr uint32_t SUMSQ_ACC = 8;     // alias group C
constexpr uint32_t CHAN_SCALE = 9;    // alias group E
constexpr uint32_t CHAN_WORK = 10;    // alias group C
constexpr uint32_t GROUP_MAP = 12;
constexpr uint32_t GAMMA_ROWS = 13;  // gamma map (+ beta map)
constexpr uint32_t LOCAL_PARTIALS = 15;
constexpr uint32_t GATHERED_PARTIALS = 16;
constexpr uint32_t STATS_OUT = 19;
constexpr uint32_t GROUP_STATS = 20;
constexpr uint32_t AFFINE_STAGING = 21;
constexpr uint32_t PILOT_ROWS = 22;
constexpr uint32_t GROUP_SHIFT = 24;
constexpr uint32_t RM_STAGE_IN = 25;   // alias group F
constexpr uint32_t RM_STAGE_OUT = 26;  // alias group F
constexpr uint32_t OUTPUT_B = 27;      // interleaved: the reader's output share
constexpr uint32_t OUT_SEQ_A = 28;     // -> writer
constexpr uint32_t OUT_SEQ_B = 29;     // -> reader
constexpr uint32_t MAX_ID = OUT_SEQ_B;
}  // namespace cb

// Sequence word closing a block's output share.
constexpr uint32_t OUT_SEQ_END = 0xFFFFFFFFu;
// The writer's gather semaphore: the first semaphore of the descriptor (the factory checks the id it was given).
constexpr uint32_t GATHER_SEMAPHORE_ID = 0;

// Sharded op words (compute per-core tail): bits 0..15 = tile rows.
constexpr uint32_t OP_ROWS = 0xFFFFu;
constexpr uint32_t OP_STAGED = 1u << 16;
constexpr uint32_t OP_SEG_END = 1u << 17;
constexpr uint32_t OP_SKIP = 1u << 18;

// Words per entry of the variable per-core tails.
constexpr uint32_t PILOT_CORE_WORDS = 2;  // reader: virtual (x, y) of a pilot source core
constexpr uint32_t STAGED_ROW_WORDS = 3;  // reader / writer: (shard stick, position in its tile row, sticks)

// ---------------- Compile-time args ----------------
// Reader: these slots, then TensorAccessorArgs of input, gamma, beta (a placeholder when absent), then
// OUT_PAGE_BYTES (one word) and the output's TensorAccessorArgs.
namespace reader_ct {
enum : uint32_t {
    W,
    CHUNK_HT,
    IS_RM,
    HAS_GAMMA,
    HAS_BETA,
    R,
    CG,
    WT_TOTAL,
    HT,
    GX,
    IN_PAGE_BYTES,
    MAP_PERIOD,
    SHARDED,
    CHUNK_ZONES,
    HAS_STAGE,
    OPS,
    IN_TILE_BYTES,
    AFF_ELEM,
    AFF_TILE,
    AFF_PAGE_BYTES,
    HW,
    VC_LAST,
    IN_BFP8,
    AFF_BFP8,
    COUNT  // first TensorAccessorArgs slot (input)
};
}  // namespace reader_ct

namespace compute_ct {
enum : uint32_t {
    W,
    CHUNK_HT,
    IS_RM,
    HAS_GAMMA,
    HAS_BETA,
    R,
    SHARDED,
    IS_ROOT,
    CHUNK_ZONES,
    NU,
    MAP_PERIOD,
    COL_MASK,
    HAS_STAGE,
    OPS,
    GX,
    VC_LAST,
    GATHER_ROWS,
    EXACT_MOMENTS,
    COUNT
};
}  // namespace compute_ct

// Writer: these slots, then the output's TensorAccessorArgs, then the Mcast helper's (named "mcast_ct_offset").
namespace writer_ct {
enum : uint32_t {
    W,
    CHUNK_HT,
    R,
    WT_TOTAL,
    HT,
    GX,
    OUT_PAGE_BYTES,
    IS_ROOT,
    IS_RM,
    SHARDED,
    CHUNK_ZONES,
    NU,
    HAS_STAGE,
    OPS,
    MAP_PERIOD,
    VC_LAST,
    GATHER_ROWS_PER_CORE,
    COUNT  // the output's TensorAccessorArgs
};
}  // namespace writer_ct

// ---------------- Per-core runtime args ----------------
// Reader: these slots, then PILOT_CORE_WORDS per pilot core (N_COLS of them), then the staged-row count and
// STAGED_ROW_WORDS per staged row.
namespace reader_rt {
enum : uint32_t {
    IN_ADDR,
    GAMMA_ADDR,
    BETA_ADDR,
    UNIT_START,
    NUM_BLOCKS,
    ROW_START,
    ROWS_CORE,
    RESIDENT_CHUNKS,
    IS_ROOT,
    ROOT_X,
    ROOT_Y,
    OUT_ADDR,
    XS,
    VC,
    L0,
    OFF0,
    G_UNIT,
    RM_CREDIT_PAGES,
    N_COLS,
    COUNT  // first pilot-core word
};
}  // namespace reader_rt

// Compute: these slots, then N_OPS op words.
namespace compute_rt {
enum : uint32_t {
    NUM_BLOCKS,
    ROWS_CORE,
    RESIDENT_CHUNKS,
    INV_N_BITS,
    EPS_BITS,
    N_IMG,
    SEG_IMG0,
    W_VALID,
    VC,
    UNIT_START,
    N_OPS,
    COUNT  // first op word
};
}  // namespace compute_rt

// Writer: these slots, then STAGED_ROW_WORDS per staged row (N_STAGED of them), then the Mcast helper's args
// (named "mcast_rt_offset"; it pads every core's list to the kernel's longest first).
namespace writer_rt {
enum : uint32_t {
    OUT_ADDR,
    UNIT_START,
    NUM_BLOCKS,
    ROW_START,
    ROWS_CORE,
    RESIDENT_CHUNKS,
    SLOT,
    ROOT_X,
    ROOT_Y,
    CPI,
    N_IMG,
    N_SEG,
    SEG_IMG0,
    RM_CREDIT_PAGES,
    N_STAGED,
    COUNT  // first staged-row word
};
}  // namespace writer_rt

}  // namespace groupnorm_sc_N_1_HW_C_b
