// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <cstdint>

// The default tile's dimensions: the device header in kernels, the host header in the program factory and planner.
#if defined(KERNEL_BUILD) || defined(FW_BUILD)
#include "api/tile_constants.h"
#else
#include <tt-metalium/data_formats/tile_constants.hpp>
#endif

// Circular buffers, argument slots and kernel order of the group_norm kernels. The kernels and the
// program factory index every slot through these names.
//
// Kernel order the program factory must create (and so each kernel's handle in the cached Program): the readers
// (NCRISC), then the writers (BRISC), then the compute kernels, each group holding only the kernels its variant
// creates:
//   readers  [NoC pairing (read NOC0, write NOC1), swapped pairing (read NOC1)]
//   writers  [root, root swapped, member, member swapped]
//   compute  [root, member]
// Every kernel of one role has the same per-core slot layout below, so a program-cache hit can update the runtime
// arguments of a role's kernels without knowing which variant each one is.
namespace groupnorm_kernel_args {

// CB ids. CBs commented with the same alias group letter share one allocation.
namespace cb {
constexpr uint32_t INPUT_RM = 0;
constexpr uint32_t OUTPUT_RM = 1;     // sharded RM: the output shard
constexpr uint32_t INPUT_TILES = 2;   // input ring, pass-1 view (alias group A)
constexpr uint32_t INPUT_KEEP = 3;    // input ring, pass-2 view (alias group A)
constexpr uint32_t INPUT_F32 = 4;     // input ring, Float32 input's UnpackToDestFp32 view (alias group A)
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
// TILE: the segment holds its image's last, partly padded tile row (H*W % 32 != 0; compute define GN_PAD_HR).
constexpr uint32_t OP_PAD_END = 1u << 19;

// Words per entry of the variable per-core tails.
constexpr uint32_t PILOT_CORE_WORDS = 2;  // reader: virtual (x, y) of a pilot source core
constexpr uint32_t STAGED_ROW_WORDS = 3;  // reader / writer: (shard stick, position in its tile row, sticks)

// ---------------- Byte layout the kernels use and the planner sizes the CBs and staging by ----------------
// One default tile of bf16 (group map, -1, pilot rows) and of fp32 (the statistics CBs).
constexpr uint32_t BF16_BYTES = static_cast<uint32_t>(sizeof(uint16_t));
constexpr uint32_t F32_BYTES = static_cast<uint32_t>(sizeof(uint32_t));
constexpr uint32_t BF16_TILE_BYTES = tt::constants::TILE_HW * BF16_BYTES;
constexpr uint32_t F32_TILE_BYTES = tt::constants::TILE_HW * F32_BYTES;
// Group lanes of one tile row.
constexpr uint32_t MAX_GROUP_LANES = tt::constants::TILE_WIDTH;
// TILE pilot / gamma: one read of a face's row 0 (one fp32 face row; bf16: rows 0-1).
constexpr uint32_t ROW0_READ_BYTES = tt::constants::FACE_WIDTH * F32_BYTES;
// Sharded TILE pilot: one 16 B read (the L1 NoC read alignment) per group lane.
constexpr uint32_t PILOT_SLOT_BYTES = 16;
// Start and length alignment of the ROW_MAJOR affine staging reads: 64 B, the largest DRAM read alignment of the
// supported architectures (Blackhole), so one staging layout serves all of them.
constexpr uint32_t AFFINE_READ_ALIGN = 64;

// Pilot / affine staging of one TILE: row 0 of faces 0 and 1, plus bfloat8_b's exponent section.
constexpr uint32_t tile_stage_bytes(bool bfp8) { return (bfp8 ? 3 : 2) * ROW0_READ_BYTES; }

// One affine tensor's staging slot. TILE: `w` tiles of `aff_tile_stage` bytes; ROW_MAJOR: the slice's `map_period`
// channels of `aff_elem` bytes from an AFFINE_READ_ALIGN-aligned start.
constexpr uint32_t affine_stage_bytes(
    bool aff_tile, uint32_t w, uint32_t aff_tile_stage, uint32_t map_period, uint32_t aff_elem) {
    if (aff_tile) {
        return w * aff_tile_stage;
    }
    const uint32_t aligned = ((map_period * aff_elem + AFFINE_READ_ALIGN - 1) / AFFINE_READ_ALIGN) * AFFINE_READ_ALIGN;
    return aligned + AFFINE_READ_ALIGN;
}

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
    SFPU_SHIFT,  // compute_ct::SFPU_SHIFT: Float32 k and Float32 pilot rows
    COUNT        // first TensorAccessorArgs slot (input)
};
}  // namespace reader_ct

// reader_ct::HAS_GAMMA value for beta without gamma: the reader writes 1.0 into the gamma map instead of reading a
// gamma tensor. Compute gets HAS_GAMMA = 1 and runs the gamma + beta program unchanged; its products by 1.0 are exact,
// so the result is bit-identical to passing gamma = ones.
constexpr uint32_t GAMMA_ONES = 2;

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
    NU,
    MAP_PERIOD,
    COL_MASK,
    HAS_STAGE,
    OPS,
    GX,
    VC_LAST,
    GATHER_ROWS,
    EXACT_MOMENTS,
    SFPU_SHIFT,
    GATHERED_ROWS,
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

}  // namespace groupnorm_kernel_args
