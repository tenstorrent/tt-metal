// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <cstdint>

// Circular buffers, kernel indices and argument slots of the aten_softmax kernels. The program factory and the
// kernels index every slot through these names; the values are the ones the generic op used.
namespace aten_softmax {

// Kernel order in the ProgramDescriptor (a kernel's handle in the cached Program is its value here).
namespace kernel {
enum : uint32_t { READER, WRITER, COMPUTE, COUNT };
}  // namespace kernel

// Circular-buffer ids: dense from 0, exactly the generic op's. COMBINE_MAX / COMBINE_TERMS are unallocated but keep
// their exchange arg slots.
namespace cb {
constexpr uint32_t INPUT_TILES = 0;        // x tiles of the current block / chunk (reader -> compute)
constexpr uint32_t REDUCE_SCALER = 1;      // constant reduce scaler tile (bfloat16)
constexpr uint32_t ROW_MAX = 2;            // per-row max, col-0 valid
constexpr uint32_t EXP_TILES = 3;          // exp(x - max) of the current block
constexpr uint32_t ROW_NORM = 4;           // 1/sum, log sum or exchange factor
constexpr uint32_t OUTPUT_TILES = 5;       // output tiles (compute -> writer)
constexpr uint32_t LANE_MAX = 6;           // lane-wise max
constexpr uint32_t LANE_SUM = 7;           // lane-wise exp sums
constexpr uint32_t STATS_LOCAL = 8;        // exchange: this core's (m_j, s_j)
constexpr uint32_t GATHER_MAX = 9;         // exchange: the group's m_j rows (root)
constexpr uint32_t GATHER_SUM = 10;        // exchange: the group's s_j rows (root)
constexpr uint32_t COMBINE_MAX = 11;       // unallocated
constexpr uint32_t COMBINE_TERMS = 12;     // unallocated
constexpr uint32_t STATS_GLOBAL_OUT = 13;  // exchange: (M, normalizer) from root compute
constexpr uint32_t GLOBAL_MAX = 14;        // exchange: M, col-0 valid
constexpr uint32_t GLOBAL_NORM = 15;       // exchange: normalizer, col-0 valid
constexpr uint32_t STATS_LANDING = 16;     // exchange: multicast landing (2 fp32 tiles in one page)
constexpr uint32_t STATS_STAGE = 17;       // exchange: writer's face-row chunks (one page)
constexpr uint32_t PAD_ZEROS = 18;         // non_aligned output: one zeroed tile (writer scratch)
constexpr uint32_t INPUT_TAIL = 19;        // ragged split: second piece's x
constexpr uint32_t ROW_MAX_TAIL = 20;      // ragged split: second piece's max
constexpr uint32_t MAX_ID = ROW_MAX_TAIL;  // checked against hal::get_num_dataflow_buffers()
}  // namespace cb

// Slots of the exchange CB ids inside each kernel's EXCHANGE_CBS block (EXCHANGE_CB_IDS order).
namespace exchange_cb {
enum : uint32_t {
    LANE_MAX,
    LANE_SUM,
    STATS_LOCAL,
    GATHER_MAX,
    GATHER_SUM,
    COMBINE_MAX,
    COMBINE_TERMS,
    STATS_GLOBAL_OUT,
    GLOBAL_MAX,
    GLOBAL_NORM,
    STATS_LANDING,
    STATS_STAGE,
    COUNT,
};
}  // namespace exchange_cb

// The exchange CB ids, in the order every kernel receives them as positional compile-time args (exchange_cb order).
// Unsized, so a list that is one role short is rejected below rather than zero-filled.
constexpr uint32_t EXCHANGE_CB_IDS[] = {
    cb::LANE_MAX,
    cb::LANE_SUM,
    cb::STATS_LOCAL,
    cb::GATHER_MAX,
    cb::GATHER_SUM,
    cb::COMBINE_MAX,
    cb::COMBINE_TERMS,
    cb::STATS_GLOBAL_OUT,
    cb::GLOBAL_MAX,
    cb::GLOBAL_NORM,
    cb::STATS_LANDING,
    cb::STATS_STAGE};
constexpr uint32_t NUM_EXCHANGE_CBS = sizeof(EXCHANGE_CB_IDS) / sizeof(EXCHANGE_CB_IDS[0]);
static_assert(NUM_EXCHANGE_CBS == exchange_cb::COUNT, "aten_softmax: EXCHANGE_CB_IDS needs one id per exchange slot");
// The list above is positional: each exchange_cb slot must hold the CB of the same name.
static_assert(
    EXCHANGE_CB_IDS[exchange_cb::LANE_MAX] == cb::LANE_MAX && EXCHANGE_CB_IDS[exchange_cb::LANE_SUM] == cb::LANE_SUM &&
        EXCHANGE_CB_IDS[exchange_cb::STATS_LOCAL] == cb::STATS_LOCAL &&
        EXCHANGE_CB_IDS[exchange_cb::GATHER_MAX] == cb::GATHER_MAX &&
        EXCHANGE_CB_IDS[exchange_cb::GATHER_SUM] == cb::GATHER_SUM &&
        EXCHANGE_CB_IDS[exchange_cb::COMBINE_MAX] == cb::COMBINE_MAX &&
        EXCHANGE_CB_IDS[exchange_cb::COMBINE_TERMS] == cb::COMBINE_TERMS &&
        EXCHANGE_CB_IDS[exchange_cb::STATS_GLOBAL_OUT] == cb::STATS_GLOBAL_OUT &&
        EXCHANGE_CB_IDS[exchange_cb::GLOBAL_MAX] == cb::GLOBAL_MAX &&
        EXCHANGE_CB_IDS[exchange_cb::GLOBAL_NORM] == cb::GLOBAL_NORM &&
        EXCHANGE_CB_IDS[exchange_cb::STATS_LANDING] == cb::STATS_LANDING &&
        EXCHANGE_CB_IDS[exchange_cb::STATS_STAGE] == cb::STATS_STAGE,
    "aten_softmax: EXCHANGE_CB_IDS is out of exchange_cb order");

// Mode ids (compute CT mode_id, compared against the MODE table the host passes).
namespace mode_id {
enum : uint32_t { SOFTMAX = 0, SAFE_SOFTMAX = 1, LOG_SOFTMAX = 2 };
}  // namespace mode_id

// Regime ids (CT regime_id; the dim-last ids positionally, the column family's as named args).
namespace regime_id {
enum : uint32_t {
    LAST_RESIDENT = 0,
    LAST_SPLIT_ROW = 1,
    LAST_STREAMING = 2,
    SECOND_LAST_RESIDENT = 3,
    SECOND_LAST_STREAMING = 4,
    OUTER_RESIDENT = 5,
    OUTER_STREAMING = 6,
};
}  // namespace regime_id

// Semaphore id the members bump at the root (from find_available_semaphore_id; the generic op used 0).
// The multicast's semaphores follow it.

// ---- Compile-time args (positional) ----
// The block every kernel shares after its own leading slots (fill_shared_ct writes it; a kernel's enum names each
// slot SHARED + shared_ct::X, SHARED being its first slot).
namespace shared_ct {
enum : uint32_t {
    ROW_TILES,
    BLOCK_ROW_TILES,
    BLOCK_TILE_ROWS,
    GROUP_SIZE,
    GATHER_TILES,
    SEM_GATHER,
    REGIME_ID,
    REGIME_RESIDENT,
    REGIME_SPLIT_ROW,
    REGIME_STREAMING,
    EXCHANGE_CBS,                             // NUM_EXCHANGE_CBS slots, exchange_cb order
    COUNT = EXCHANGE_CBS + NUM_EXCHANGE_CBS,  // = 22
};
}  // namespace shared_ct

// reader: cb_input_tiles, cb_reduce_scaler, then the shared block, then TensorAccessorArgs(x) at COUNT, then the
// multicast's args (named offsets mcast_ct_offset / mcast_rt_offset).
namespace reader_ct {
enum : uint32_t {
    CB_INPUT_TILES,
    CB_REDUCE_SCALER,
    SHARED,
    ROW_TILES = SHARED + shared_ct::ROW_TILES,
    BLOCK_ROW_TILES = SHARED + shared_ct::BLOCK_ROW_TILES,
    BLOCK_TILE_ROWS = SHARED + shared_ct::BLOCK_TILE_ROWS,
    GROUP_SIZE = SHARED + shared_ct::GROUP_SIZE,
    GATHER_TILES = SHARED + shared_ct::GATHER_TILES,
    SEM_GATHER = SHARED + shared_ct::SEM_GATHER,
    REGIME_ID = SHARED + shared_ct::REGIME_ID,
    REGIME_RESIDENT = SHARED + shared_ct::REGIME_RESIDENT,
    REGIME_SPLIT_ROW = SHARED + shared_ct::REGIME_SPLIT_ROW,
    REGIME_STREAMING = SHARED + shared_ct::REGIME_STREAMING,
    EXCHANGE_CBS = SHARED + shared_ct::EXCHANGE_CBS,
    COUNT = SHARED + shared_ct::COUNT,  // = 24: TensorAccessorArgs(x) start here
};
}  // namespace reader_ct

// writer: cb_output_tiles, out_batch_tiles, the shared block, TensorAccessorArgs(out) at COUNT.
namespace writer_ct {
enum : uint32_t {
    CB_OUTPUT_TILES,
    OUT_BATCH_TILES,
    SHARED,
    ROW_TILES = SHARED + shared_ct::ROW_TILES,
    BLOCK_ROW_TILES = SHARED + shared_ct::BLOCK_ROW_TILES,
    BLOCK_TILE_ROWS = SHARED + shared_ct::BLOCK_TILE_ROWS,
    GROUP_SIZE = SHARED + shared_ct::GROUP_SIZE,
    GATHER_TILES = SHARED + shared_ct::GATHER_TILES,
    SEM_GATHER = SHARED + shared_ct::SEM_GATHER,
    REGIME_ID = SHARED + shared_ct::REGIME_ID,
    REGIME_RESIDENT = SHARED + shared_ct::REGIME_RESIDENT,
    REGIME_SPLIT_ROW = SHARED + shared_ct::REGIME_SPLIT_ROW,
    REGIME_STREAMING = SHARED + shared_ct::REGIME_STREAMING,
    EXCHANGE_CBS = SHARED + shared_ct::EXCHANGE_CBS,
    COUNT = SHARED + shared_ct::COUNT,  // = 24
};
}  // namespace writer_ct

namespace compute_ct {
enum : uint32_t {
    CB_INPUT_TILES,
    CB_REDUCE_SCALER,
    CB_ROW_MAX,
    CB_EXP_TILES,
    CB_ROW_NORM,
    CB_OUTPUT_TILES,
    EXP_BLOCK_LANES,
    EMIT_LANES,
    SHARED,
    ROW_TILES = SHARED + shared_ct::ROW_TILES,
    BLOCK_ROW_TILES = SHARED + shared_ct::BLOCK_ROW_TILES,
    BLOCK_TILE_ROWS = SHARED + shared_ct::BLOCK_TILE_ROWS,
    GROUP_SIZE = SHARED + shared_ct::GROUP_SIZE,
    GATHER_TILES = SHARED + shared_ct::GATHER_TILES,
    SEM_GATHER = SHARED + shared_ct::SEM_GATHER,
    REGIME_ID = SHARED + shared_ct::REGIME_ID,
    REGIME_RESIDENT = SHARED + shared_ct::REGIME_RESIDENT,
    REGIME_SPLIT_ROW = SHARED + shared_ct::REGIME_SPLIT_ROW,
    REGIME_STREAMING = SHARED + shared_ct::REGIME_STREAMING,
    EXCHANGE_CBS = SHARED + shared_ct::EXCHANGE_CBS,
    MODE_ID = SHARED + shared_ct::COUNT,  // = 30
    MODE_SOFTMAX,
    MODE_SAFE_SOFTMAX,
    MODE_LOG_SOFTMAX,
    COUNT,
};
}  // namespace compute_ct

// Named compile-time args (every kernel: the column regime table and the shared knobs; reader / writer also the
// padding; compute also the row scope). Names as the kernels spell them.
namespace named_ct {
constexpr const char* REGIME_SECOND_LAST_RESIDENT = "regime_second_last_resident";
constexpr const char* REGIME_SECOND_LAST_STREAMING = "regime_second_last_streaming";
constexpr const char* REGIME_OUTER_RESIDENT = "regime_outer_resident";
constexpr const char* REGIME_OUTER_STREAMING = "regime_outer_streaming";
constexpr const char* SPLIT_ROWS_PER_GROUP = "split_rows_per_group";
constexpr const char* CB_INPUT_TAIL = "cb_input_tail";
constexpr const char* CB_ROW_MAX_TAIL = "cb_row_max_tail";
constexpr const char* OUT_RING_TILES = "out_ring_tiles";
constexpr const char* READ_BATCH_TILES = "read_batch_tiles";
constexpr const char* READ_WINDOW_BATCHES = "read_window_batches";
constexpr const char* MAX_ON_ARRIVAL = "max_on_arrival";
constexpr const char* READ_NOCS = "read_nocs";
constexpr const char* PREZERO = "prezero";
// reader / writer only
constexpr const char* PAD_ROWS = "pad_rows";
constexpr const char* PAD_COLS = "pad_cols";
constexpr const char* CB_PAD_ZEROS = "cb_pad_zeros";
// compute only
constexpr const char* ROWS_VALID = "rows_valid";
constexpr const char* IMAGE_TILE_ROWS = "image_tile_rows";
// the multicast channel's prefix (Mcast::attach / attach_absent_mcast on the reader)
constexpr const char* MCAST_PREFIX = "mcast";
}  // namespace named_ct

// Compute define of the SFPI exp-core carve-out.
constexpr const char* EXP_SFPI_DEFINE = "ATEN_SOFTMAX_EXP_SFPI";

// ---- Common runtime args: the image's tile padding (TilePadding field order), then the tensor's address ----
// The address is the same on every core, so it is a common arg (a Buffer* binding) and a hit rewrites one slot.
namespace reader_common {
enum : uint32_t { HT, WT, H_LAST, W_LAST, X_ADDR, COUNT };
}  // namespace reader_common

namespace writer_common {
enum : uint32_t { HT, WT, H_LAST, W_LAST, OUT_ADDR, COUNT };
}  // namespace writer_common

// ---- Per-core runtime args ----
// Every list keeps the generic op's per-core order, less its leading tensor address (a common arg above).
// dim last, long rows (last_split_row / last_streaming): reader.
namespace reader_rt {
enum : uint32_t {
    START_TILE_ROW,
    CORE_TILE_ROWS,
    SEG_START,
    SEG_TILES,
    IS_ROOT,
    GATHER_COUNT,
    LANDING_ROW,
    TAIL_TILE_ROW,
    TAIL_SEG_START,
    TAIL_TILES,
    TAIL_LANDING_ROW,
    COUNT,                         // the multicast channel's per-core args follow (mcast_rt_offset)
    RESIDENT_COUNT = IS_ROOT + 1,  // last_resident: [start, rows, 0, row_tiles, 0]
};
}  // namespace reader_rt

// column family: reader.
namespace reader_col_rt {
enum : uint32_t { START_LINE, CORE_LINES, LINES_PER_BATCH, ELEM_PAGE_STRIDE, BATCH_PAGE_STRIDE, COUNT };
}  // namespace reader_col_rt

namespace writer_rt {
enum : uint32_t {
    START_TILE_ROW,
    CORE_TILE_ROWS,
    SEG_START,
    SEG_TILES,
    ROOT_X,  // virtual NoC coordinates of the group root
    ROOT_Y,
    GATHER_TILE,
    GATHER_ROW,
    PAD_TILES,
    TAIL_TILE_ROW,
    TAIL_SEG_START,
    TAIL_TILES,
    TAIL_GATHER_TILE,
    TAIL_GATHER_ROW,
    TAIL_PAD_TILES,
    COUNT,
    RESIDENT_COUNT = GATHER_TILE,  // last_resident: [start, rows, 0, row_tiles, 0, 0]
};
}  // namespace writer_rt

namespace writer_col_rt {
enum : uint32_t {
    START_LINE,
    CORE_LINES,
    LINES_PER_BATCH,
    ELEM_PAGE_STRIDE,
    BATCH_PAGE_STRIDE,
    UNUSED_0,
    UNUSED_1,
    COUNT,
};
}  // namespace writer_col_rt

namespace compute_rt {
enum : uint32_t {
    CORE_TILE_ROWS,
    SEG_TILES,
    IS_ROOT,
    TAIL_TILES,
    START_TILE_ROW,
    TAIL_TILE_ROW,
    COUNT,
    RESIDENT_COUNT = TAIL_TILE_ROW,  // last_resident: [rows, 0, 0, 0, start]
};
}  // namespace compute_rt

namespace compute_col_rt {
enum : uint32_t { CORE_LINES, UNUSED_0, UNUSED_1, COUNT };
}  // namespace compute_col_rt

// The kernels read a core's first unit and unit count through the row layout's names in every regime, so the
// column layouts keep those two slots at the same positions.
static_assert(
    static_cast<uint32_t>(reader_rt::START_TILE_ROW) == static_cast<uint32_t>(reader_col_rt::START_LINE) &&
        static_cast<uint32_t>(reader_rt::CORE_TILE_ROWS) == static_cast<uint32_t>(reader_col_rt::CORE_LINES),
    "aten_softmax: reader_rt and reader_col_rt disagree on the start / count slots");
static_assert(
    static_cast<uint32_t>(writer_rt::START_TILE_ROW) == static_cast<uint32_t>(writer_col_rt::START_LINE) &&
        static_cast<uint32_t>(writer_rt::CORE_TILE_ROWS) == static_cast<uint32_t>(writer_col_rt::CORE_LINES),
    "aten_softmax: writer_rt and writer_col_rt disagree on the start / count slots");
static_assert(
    static_cast<uint32_t>(compute_rt::CORE_TILE_ROWS) == static_cast<uint32_t>(compute_col_rt::CORE_LINES),
    "aten_softmax: compute_rt and compute_col_rt disagree on the count slot");

}  // namespace aten_softmax
