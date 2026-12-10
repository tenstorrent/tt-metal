// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <cstdint>

// Circular buffers, semaphores and argument slots of the three aten_group_norm programs. The kernels and the program
// factory index every slot through these names. The kernels take CB ids, semaphore ids and scalars as NAMED
// compile-time args (the strings are the kernels' own: "cb_x", "sem_stats", ...); the factory emits each name with
// the constant below. Positional compile-time args are only TensorAccessorArgs blocks, in the order noted per kernel.
// Per-call values (buffer addresses) are common runtime args; per-core args are the work split.
namespace aten_group_norm {

// ===================================================================================================================
// LANES program (lanes_group_norm_{reader,writer,compute}.cpp): contiguous rank 2 / 3, channels_last with padding.
// ===================================================================================================================
namespace lanes {

namespace cb {
constexpr uint32_t X = 0;               // "cb_x": the unit's x tiles (resident) or the ring (streamed)
constexpr uint32_t OUT = 1;             // "cb_out"
constexpr uint32_t PIVOTS = 2;          // "cb_pivots": float32 pivot table per moment window
constexpr uint32_t PARTIALS = 3;        // "cb_partials": ROWS / COLS row / column sums
constexpr uint32_t COEFS = 4;           // "cb_coefs"
constexpr uint32_t GSTATS = 5;          // "cb_gstats": GRID mean / rstd per group
constexpr uint32_t GSTATS_OUT = 6;      // "cb_gstats_out": GRID with statistics
constexpr uint32_t STAGE = 7;           // "cb_stage": reader scratch
constexpr uint32_t STATS_INBOX = 8;     // "cb_stats_inbox": core 0 (ROWS / COLS with statistics)
constexpr uint32_t STATS_TILES = 9;     // "cb_stats_tiles": the (N, G) tile images
constexpr uint32_t LAST = STATS_TILES;  // highest id: checked against hal::get_num_dataflow_buffers()
}  // namespace cb

namespace sem {
constexpr uint32_t STATS = 0;  // "sem_stats": core 0, records arrived (the id find_available_semaphore_id returns)
}  // namespace sem

// "mode" named compile-time arg.
namespace mode {
constexpr uint32_t ROWS = 0;  // contiguous rank 3
constexpr uint32_t COLS = 1;  // channels_last
constexpr uint32_t GRID = 2;  // contiguous rank 2
}  // namespace mode

// Kernel order of the descriptor (its index is the handle in the cached Program).
namespace kernel {
enum : uint32_t { READER, WRITER, COMPUTE, COUNT };
}  // namespace kernel

// Reader: compile-time TensorAccessorArgs x, weight, bias (absent: the null-Buffer placeholder).
namespace reader_rt {
enum : uint32_t { UNIT_FIRST, UNIT_COUNT, COUNT };
}  // namespace reader_rt
// stats core's NoC coordinates are the same on every core: common args after the addresses.
namespace reader_common {
enum : uint32_t { X_ADDR, WEIGHT_ADDR, BIAS_ADDR, STATS_X, STATS_Y, COUNT };
}  // namespace reader_common

// Writer: compile-time TensorAccessorArgs out, mean, rstd.
namespace writer_rt {
enum : uint32_t { UNIT_FIRST, UNIT_COUNT, IS_STATS_CORE, COUNT };
}  // namespace writer_rt
namespace writer_common {
enum : uint32_t { OUT_ADDR, MEAN_ADDR, RSTD_ADDR, COUNT };
}  // namespace writer_common

namespace compute_rt {
enum : uint32_t { UNIT_FIRST, UNIT_COUNT, COUNT };
}  // namespace compute_rt

}  // namespace lanes

// ===================================================================================================================
// NCHW program (nchw_group_norm_{reader,writer,compute}.cpp): contiguous rank >= 4.
// ===================================================================================================================
namespace nchw {

namespace cb {
constexpr uint32_t X = 0;             // "cb_x"
constexpr uint32_t OUT = 1;           // "cb_out"
constexpr uint32_t PARTIALS = 2;      // "cb_partials"
constexpr uint32_t PIVOTS = 3;        // "cb_pivots"
constexpr uint32_t COEFS = 4;         // "cb_coefs"
constexpr uint32_t STAGE = 5;         // "cb_stage"
constexpr uint32_t SEGS = 6;          // "cb_segs"
constexpr uint32_t GATHER = 7;        // "cb_gather"
constexpr uint32_t RESULT = 8;        // "cb_result"
constexpr uint32_t STATS_INBOX = 9;   // "cb_stats_inbox"
constexpr uint32_t STATS_TILES = 10;  // "cb_stats_tiles"
constexpr uint32_t X_RING = 11;       // "cb_x_ring" (streamed only)
constexpr uint32_t LAST = X_RING;
}  // namespace cb

namespace sem {
constexpr uint32_t GATHER = 0;  // "sem_gather"
constexpr uint32_t RESULT = 1;  // "sem_result"
constexpr uint32_t STATS = 2;   // "sem_stats"
}  // namespace sem

// Kernel order: per (read NoC, write NoC) set of the plan (NchwPlan::noc_sets order) a READER then a WRITER, then
// one COMPUTE last. Kernel index of set s: reader 2 s, writer 2 s + 1; compute: 2 * noc_sets.
namespace kernel {
constexpr uint32_t PER_NOC_SET = 2;
constexpr uint32_t READER_IN_SET = 0;
constexpr uint32_t WRITER_IN_SET = 1;
}  // namespace kernel

// Reader: compile-time TensorAccessorArgs x, weight, bias, mean, rstd. Per-core: the fixed slots, then NUM_REMOTE
// (x, y) NoC pairs from REMOTE_BASE (RTArgList::append).
namespace reader_rt {
enum : uint32_t { START, COUNT_TILES, RANK, ROOT_X, ROOT_Y, STATS_X, STATS_Y, NUM_REMOTE, REMOTE_BASE };
}  // namespace reader_rt
namespace reader_common {
enum : uint32_t { X_ADDR, WEIGHT_ADDR, BIAS_ADDR, MEAN_ADDR, RSTD_ADDR, COUNT };
}  // namespace reader_common

// Writer: compile-time TensorAccessorArgs out.
namespace writer_rt {
enum : uint32_t { START, COUNT_TILES, ABLATE_BANK, WRITE_NOC_MASK, COUNT };
}  // namespace writer_rt
namespace writer_common {
enum : uint32_t { OUT_ADDR, COUNT };
}  // namespace writer_common

namespace compute_rt {
enum : uint32_t { START, COUNT_TILES, COUNT };
}  // namespace compute_rt

// "write_noc_policy": the Python's WRITE_NOC_POLICY is only ever "fixed".
constexpr uint32_t WRITE_NOC_POLICY_FIXED = 0;

}  // namespace nchw

// ===================================================================================================================
// ENGINE program (aten_group_norm_{reader,writer,compute}.cpp): channels_last, tile-aligned, interleaved.
// ===================================================================================================================
namespace engine {

namespace cb {
constexpr uint32_t INPUT_TILES = 0;
constexpr uint32_t CENTRED_TILES = 1;  // alias of INPUT_TILES
constexpr uint32_t OUTPUT_TILES = 2;
constexpr uint32_t PIVOT_SRC_TILES = 3;
constexpr uint32_t AFFINE_ROWS = 4;
constexpr uint32_t SCALER = 5;
constexpr uint32_t GROUP_SPREAD = 6;
constexpr uint32_t HANDOFF_OUT = 7;
constexpr uint32_t BCAST_IN = 8;
constexpr uint32_t GATHER = 9;
constexpr uint32_t WORK_A = 10;
constexpr uint32_t WORK_B = 11;
constexpr uint32_t TAIL_MASK = 12;
constexpr uint32_t INPUT_STICKS = 13;
constexpr uint32_t NORMALIZED_TILES = 14;
constexpr uint32_t OUTPUT_STICKS = 15;
constexpr uint32_t INPUT_SHARD = 16;
constexpr uint32_t OUTPUT_SHARD = 17;
constexpr uint32_t ROW_PACK = 18;
constexpr uint32_t ROW_UNPACK = 19;
constexpr uint32_t LOAD_CREDIT = 20;
constexpr uint32_t SPREAD_OUT = 21;
constexpr uint32_t SPREAD_IN = 22;
constexpr uint32_t PACKED_IN = 23;
constexpr uint32_t PACKED_OUT = 24;
constexpr uint32_t PACKED_LANDING = 25;
constexpr uint32_t SHIFT_ROWS = 26;
constexpr uint32_t PIVOT_REP = 27;
constexpr uint32_t PIVOT_FULL = 28;
constexpr uint32_t PIVOT_SRC_EXACT = 29;
constexpr uint32_t WORK_A_FP32 = 30;
constexpr uint32_t WORK_B_FP32 = 31;
constexpr uint32_t SCALE_SHIFT_FP32 = 32;
constexpr uint32_t STATS_ROWS = 33;
constexpr uint32_t STATS_STAGE = 34;
constexpr uint32_t PIVOT_STATS_FP32 = 35;
constexpr uint32_t LAST = PIVOT_STATS_FP32;
}  // namespace cb

// Page bytes of the two byte-sized CB pages (load credit; the stats stage minimum) and the regime word's run.
constexpr uint32_t LOAD_CREDIT_PAGE_BYTES = 32;
constexpr uint32_t STATS_STAGE_MIN_BYTES = 64;
constexpr uint32_t PIVOT_FLAG_BYTES = 64;
// Structure constants of the scheme (named compile-time args "num_stats", "spread_matrices").
constexpr uint32_t NUM_STATS = 2;
constexpr uint32_t SPREAD_MATRICES = 2;
constexpr uint32_t TILE_ROWS = 32;

namespace sem {
constexpr uint32_t GATHER = 0;      // "sem_gather"
constexpr uint32_t SPREAD = 1;      // "sem_spread"
constexpr uint32_t STATS = 2;       // "sem_stats"
constexpr uint32_t MCAST_BASE = 3;  // the Mcast channel's first semaphore id (attach)
}  // namespace sem

constexpr const char* MCAST_PREFIX = "mcast";

// Kernel order: per variant present (root first, then worker: EnginePlan::variants), READER, WRITER, COMPUTE.
// Kernel index of variant v: 3 v + role.
namespace kernel {
enum : uint32_t { READER, WRITER, COMPUTE, PER_VARIANT };
}  // namespace kernel

// Reader: compile-time TensorAccessorArgs input, weight, bias, mean, rstd. Per-core: the fixed slots; a root of a
// program that writes mean / rstd appends the stats slots from STATS_BASE.
namespace reader_rt {
enum : uint32_t {
    NUM_BLOCKS,
    FIRST_TILE_ROW,
    BLOCK_ROWS_TILES,
    BLOCK_COL_START,
    MASKS_TAIL,
    AFFINE_STICK_START,
    STAGGER_COL,
    LOAD_AHEAD_CHUNKS,
    NUM_SLOTS,
    LAST_SLOT_ROWS,
    STATS_BASE,
    STATS_SAMPLE = STATS_BASE,
    STATS_G_LO,
    STATS_G_HI,
    STATS_RANK,
    STATS_OWNER_X,
    STATS_OWNER_Y,
    STATS_CONTRIBUTORS,
    COUNT_WITH_STATS
};
}  // namespace reader_rt
namespace reader_common {
enum : uint32_t { INPUT_ADDR, WEIGHT_ADDR, BIAS_ADDR, MEAN_ADDR, RSTD_ADDR, COUNT };
}  // namespace reader_common

// Writer: compile-time TensorAccessorArgs output, then the Mcast's (attach). Per-core: the fixed slots; a root of a
// spread exchange appends its peer index at SPREAD_BASE and (x, y) NoC pairs of its period's roots; the Mcast
// appends its own after the longest list.
namespace writer_rt {
enum : uint32_t {
    NUM_BLOCKS,
    FIRST_TILE_ROW,
    BLOCK_ROWS_TILES,
    BLOCK_COL_START,
    INDEX_IN_GROUP,
    ROOT_X,
    ROOT_Y,
    STAGGER_COL,
    MOMENT_CHUNK_COLS,
    NUM_SLOTS,
    LAST_SLOT_ROWS,
    SPREAD_BASE,
    SPREAD_PEER_INDEX = SPREAD_BASE,
    SPREAD_PEERS_BASE
};
}  // namespace writer_rt
namespace writer_common {
enum : uint32_t { OUTPUT_ADDR, COUNT };
}  // namespace writer_common

namespace compute_rt {
enum : uint32_t {
    NUM_BLOCKS,
    BLOCK_ROWS_TILES,
    MASKS_TAIL,
    STAGGER_COL,
    MOMENT_CHUNK_COLS,
    LOAD_AHEAD_CHUNKS,
    NUM_SLOTS,
    LAST_SLOT_ROWS,
    COUNT
};
}  // namespace compute_rt

}  // namespace engine

}  // namespace aten_group_norm
