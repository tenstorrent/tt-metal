// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <cstdint>

// Circular buffers and argument slots of the aten_layer_norm kernels (gen_layer_norm_reader.cpp,
// gen_layer_norm_writer.cpp, gen_layer_norm_compute.cpp). The kernels and the program factory index every slot
// through these names. The values are the ones the kernels used under the Python generic_op.
//
// Only the exact-statistics path of `row_resident` is reachable from aten_layer_norm (TILE, bfloat16 / float32,
// interleaved, no residual, fp32 DEST): the combine kernel (width_split_combine) is never placed.
//
// Runtime args split by how often they change:
//   * common runtime args: the tensor addresses (readers, writers) and epsilon (compute), refreshed on a hit;
//   * per-core runtime args: the work split, fixed by the cache key.
namespace aten_layer_norm {

// Dense from 0, as the generic op had them. Nothing renumbers them.
namespace cb {
constexpr uint32_t INPUT_TILES = 0;
constexpr uint32_t REDUCE_MASK = 1;
constexpr uint32_t WEIGHT = 2;
constexpr uint32_t BIAS = 3;
constexpr uint32_t ROW_STAT = 4;
constexpr uint32_t ROW_SCRATCH = 5;
constexpr uint32_t CENTERED = 6;
constexpr uint32_t ROW_MEAN = 7;  // exact path: the stats tile (mean | rstd), unpack-to-DEST
constexpr uint32_t ROW_MEAN_LO = 8;
constexpr uint32_t ROW_TAIL = 9;
constexpr uint32_t ROW_SUM = 10;
constexpr uint32_t RSTD_IN = 11;
constexpr uint32_t PARTIAL = 12;  // exact width split: this slice's partial (compute -> writer)
constexpr uint32_t PARTIAL_EXACT = 13;
constexpr uint32_t GATHER = 14;  // exact width split: the group's partials of a row (writer -> compute)
constexpr uint32_t COMBINED = 15;
constexpr uint32_t OUTPUT_TILES = 16;
constexpr uint32_t INPUT_STICKS = 17;
constexpr uint32_t OUTPUT_STICKS = 18;
constexpr uint32_t INPUT_STREAM = 19;
constexpr uint32_t RESIDUAL_STREAM = 20;
constexpr uint32_t BIAS_EXPANDED = 21;
constexpr uint32_t NORMALIZE_WINDOW = 22;
constexpr uint32_t ROW_MEAN_FPU = 23;
constexpr uint32_t PARTIAL_EXACT_FPU = 24;
constexpr uint32_t AFFINE_PACKED = 25;   // exact path: packed w / b tiles
constexpr uint32_t STATISTICS_OUT = 26;  // stats=True: mean / rstd tiles on their way to the writer
constexpr uint32_t LAST = STATISTICS_OUT;
}  // namespace cb

// Pages of cb::STATISTICS_OUT per tile-row (mean, then rstd), and the column tiles of w / b one packed affine tile of
// cb::AFFINE_PACKED holds: the kernels' quanta, which the factory sizes those CBs (and the planner its footprint) by.
constexpr uint32_t STATISTICS_OUT_TILES = 2;
constexpr uint32_t AFFINE_TILES_PER_PACKED = 2;

// ---- reader (gen_layer_norm_reader.cpp, RISCV_1) ----
// Compile-time args; four TensorAccessorArgs follow from COUNT: input, weight, bias, residual (a null Buffer*
// placeholder for an absent one, so the offsets never move).
namespace reader_ct {
enum : uint32_t {
    BLOCK_HEIGHT,
    BLOCK_WIDTH_TILES,
    READ_BATCH_TILES,
    HAS_WEIGHT,  // operands THIS kernel loads
    HAS_BIAS,
    REDUCE_MASK_VALID,
    SHARD_INPUT,
    INPUT_ROW_STRIDE,
    ROW_MAJOR,
    IMAGE_HEIGHT,
    AFFINE_STICKS,
    BIAS_VALID_COLUMNS,
    TENSOR_WIDTH_TILES,
    HAS_RESIDUAL,
    RESIDUAL_BATCH_TILES,
    READ_TRID_DEPTH,
    INPUT_PUSH_TILES,
    READ_WAVES,
    READ_WAVE_SEM_ID,
    WAVE_RELEASE_TILES,
    SANITIZE_COLUMNS,
    AFFINE_WHOLE_TILES,
    COUNT
};
}  // namespace reader_ct

// Per-core runtime args. The four wave slots exist only when the plan reads in waves (READ_WAVES != 0); then
// every core of the kernel has WAVE_COUNT args, else BASE_COUNT.
namespace reader_rt {
enum : uint32_t {
    FIRST_TILE_ROW,
    TILE_ROWS,
    AFFINE_ROTATION,
    FIRST_WIDTH_TILE,
    BASE_COUNT,
    WAVE_WAITS = BASE_COUNT,
    WAVE_SIGNALS,
    WAVE_NEXT_X,  // NoC coordinates of the next core of the chain
    WAVE_NEXT_Y,
    WAVE_COUNT
};
}  // namespace reader_rt

// Common runtime args: addresses (0 for an absent optional; RESIDUAL_ADDR is always 0 here).
namespace reader_common {
enum : uint32_t { INPUT_ADDR, WEIGHT_ADDR, BIAS_ADDR, RESIDUAL_ADDR, COUNT };
}  // namespace reader_common

// ---- writer (gen_layer_norm_writer.cpp, RISCV_0) ----
// Compile-time args; four TensorAccessorArgs follow from COUNT: output, weight, bias, statistics (mean's; a
// placeholder when stats=False). The affine_mcast channel's args are appended after them by Mcast::attach (or
// attach_absent_mcast), located through the named args "affine_mcast_ct_offset" / "affine_mcast_rt_offset".
namespace writer_ct {
enum : uint32_t {
    BLOCK_WIDTH_TILES,
    WRITE_BATCH_TILES,
    HAS_WEIGHT,  // operands THIS kernel loads (affine broadcast)
    HAS_BIAS,
    ROW_MAJOR,
    IMAGE_HEIGHT,
    AFFINE_STICKS,
    BIAS_VALID_COLUMNS,
    EMIT_STATISTICS,
    AFFINE_WHOLE_TILES,
    SPLIT_GROUP,
    SPLIT_DEPTH,
    SPLIT_SEMAPHORE_ID,
    TENSOR_WIDTH_TILES,
    DEFERRED_STATISTICS_POP,
    PACKED_AFFINE_BROADCAST,
    COUNT
};
}  // namespace writer_ct

// Per-core runtime args. Exact width split: from PEERS on, the group's cores in member order as NoC (x, y) pairs
// (2 x SPLIT_GROUP words); otherwise nothing follows MEMBER. The multicast's own args come after (Mcast::attach).
namespace writer_rt {
enum : uint32_t { FIRST_TILE_ROW, TILE_ROWS, AFFINE_ROTATION, FIRST_WIDTH_TILE, MEMBER, PEERS };
}  // namespace writer_rt

namespace writer_common {
enum : uint32_t { OUTPUT_ADDR, WEIGHT_ADDR, BIAS_ADDR, MEAN_ADDR, RSTD_ADDR, COUNT };
}  // namespace writer_common

// ---- compute (gen_layer_norm_compute.cpp) ----
namespace compute_ct {
enum : uint32_t {
    BLOCK_HEIGHT,
    BLOCK_WIDTH_TILES,
    HAS_WEIGHT,
    HAS_BIAS,
    PARTIAL_WIDTH,
    LOGICAL_WIDTH,  // W, a group's N, or the slice's valid elements (exact width split)
    EXACT_INPUT,
    HAS_MASK_TILE,
    WIDTH_SPLIT,
    INPUT_ROW_STRIDE,
    GROUP_SIZE,
    ROW_MAJOR,
    HAS_RESIDUAL,
    RESIDENT_SHARD,
    AFFINE_ROUND_TRIP,
    STAT_COLUMN_SCOPE,
    AFFINE_FULL_ROW,
    AFFINE_FUSED,
    BIAS_EXPAND_EARLY,
    NORMALIZE_SUBBLOCK_TILES,
    CHAIN_BLOCK_TILES,
    OUTPUT_BLOCKED,
    MEAN_STREAMED,
    MEAN_ACCUMULATE_TILES,
    PACKED_GATHER,
    SHARE_LO_DIRECT,
    OUTLINED_BLOCK_OPS,
    CENTER_MODE,
    CENTER_WINDOW_TILES,
    STAT_WINDOW_TILES,
    PASS_WINDOW_TILES,
    OUTPUT_WINDOW_TILES,
    STAT_VIEWS,
    BLOCK_UNPACK,
    TRUNCATED_INTAKES,
    EXACT_STATISTICS,
    EXACT_NORMALIZE_WINDOW,
    EMIT_STATISTICS,
    IMAGE_HEIGHT,
    GROUP_WIDTH_TILES,
    EXACT_SPLIT,
    SPLIT_COUNT,
    SPLIT_BODY_COUNT,
    SPLIT_LAST_COUNT,
    ONE_PASS_STATISTICS,
    PACKED_AFFINE_BROADCAST,
    COUNT
};
}  // namespace compute_ct

// Per-core runtime args. ROOT / FIRST_WIDTH_TILE / TILES_AFTER belong to width_split_combine and are 0 here.
namespace compute_rt {
enum : uint32_t { TILE_ROWS, ROOT, FIRST_WIDTH_TILE, TILES_AFTER, FIRST_TILE_ROW, IS_INJECTOR, COUNT };
}  // namespace compute_rt

// Common runtime args: epsilon as the bit pattern of an fp32 (float(eps) rounded once from the double).
namespace compute_common {
enum : uint32_t { EPSILON_BITS, COUNT };
}  // namespace compute_common

}  // namespace aten_layer_norm
