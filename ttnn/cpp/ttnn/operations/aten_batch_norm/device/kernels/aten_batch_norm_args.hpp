// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <cstdint>

// Circular buffers, kernel indices and argument slots of the aten_batch_norm kernels, shared by the kernels
// (channel_window.hpp's bn::cb_* take these values) and the program factories. Tensor accessor args follow each
// kernel's compile-time COUNT in the listed order (an absent parameter binds x's accessor as a placeholder).
namespace aten_batch_norm {

namespace kernel_index {
enum : uint32_t { READER, WRITER, COMPUTE, COUNT };
}  // namespace kernel_index

// The generic op's ids, unchanged.
namespace cb {
constexpr uint32_t X_TILES = 0;
constexpr uint32_t OUT_TILES = 1;
constexpr uint32_t PARAM_ROWS = 2;
constexpr uint32_t CHANNEL_SCALE = 3;
constexpr uint32_t CHANNEL_SHIFT = 4;
constexpr uint32_t SAVE_ROWS = 5;
constexpr uint32_t SAVE_MEAN_VALUES = 6;
constexpr uint32_t SAVE_INVSTD_VALUES = 7;
constexpr uint32_t SAVE_TILES = 8;
constexpr uint32_t STAT_PARTIALS = 9;
constexpr uint32_t MOMENTS_RAW = 10;
constexpr uint32_t MOMENTS = 11;
constexpr uint32_t CHANNEL_SCALARS = 12;
constexpr uint32_t GATHER_VALUES = 13;
constexpr uint32_t STAT_GATHER = 14;
constexpr uint32_t STAT_ROWS = 15;
constexpr uint32_t OPERAND_SCALE = 16;
constexpr uint32_t OPERAND_SHIFT = 17;
constexpr uint32_t SAMPLE_SHIFT = 18;
constexpr uint32_t MOMENTS_INBOX = 19;
constexpr uint32_t SCALARS_INBOX = 20;
constexpr uint32_t MOMENTS_SUM = 21;
constexpr uint32_t PART_SCALARS = 22;
constexpr uint32_t SAMPLES = 23;
constexpr uint32_t PARAM_LANDING = 24;
constexpr uint32_t MAX_ID = PARAM_LANDING;
}  // namespace cb

// Page counts and record sizes the kernels (channel_window.hpp's bn:: names) and the program factory both size by.
namespace sizes {
constexpr uint32_t SAVE_SCRATCH_PAGES = 2;  // cb_save_tiles: page 0 save_mean, page 1 save_invstd
constexpr uint32_t SAVE_ROWS_PARAMS = 2;    // cb_save_rows (eval): running_mean, then running_var staging areas
// cb_stat_partials / cb_moments_raw / cb_moments / cb_channel_scalars / cb_moments_sum
constexpr uint32_t STAT_PARTIAL_PAGES = 2;
constexpr uint32_t GROUP_CHANNELS = 32;  // channels of one save page (and one running-stat page)
constexpr uint32_t RECORD_WORDS = 4;     // one channel's fp32 {mean, invstd, running_mean_new, running_var_new}
constexpr uint32_t RECORD_BYTES = RECORD_WORDS * 4;
constexpr uint32_t GROUP_RECORD_BYTES = GROUP_CHANNELS * RECORD_BYTES;  // one cb_stat_gather page
constexpr uint32_t SPLIT_RECORD_BYTES = 16;  // one train_split_combine inbox record (two fp32, padded to 16 B)
}  // namespace sizes

// Prefix of the eval reader's ttnn Mcast named compile-time args (param_mcast_ct_offset / _rt_offset).
constexpr const char* PARAM_MCAST_PREFIX = "param_mcast";

// ================================ eval ================================
// reader CT; accessors after COUNT: x, weight, bias, running_mean, running_var
namespace eval_reader_ct {
enum : uint32_t {
    BLOCK_TILES,
    PLANE_TILES,
    NUM_UNITS,
    HT_TILES,
    WT_TILES,
    H_VALID_LAST,
    W_VALID_LAST,
    HAS_ROW_PAD,
    HAS_COL_PAD,
    TABLE_TILES,
    SLOT_BYTES,
    WINDOW_UNITS_MAX,
    WINDOW_PARAM_TILES_MAX,
    NUM_PARAMS,
    WEIGHT_SLOT,
    BIAS_SLOT,
    RMEAN_SLOT,
    RVAR_SLOT,
    READ_VALID_ROWS,
    X_ELEM_BYTES,
    X_PAGE_BYTES,
    PARAM_ELEM_BYTES,
    PARAM_PAGE_BYTES,
    HAS_WEIGHT,
    HAS_BIAS,
    LAYOUT,
    PARAM_MCAST,
    COUNT
};
}  // namespace eval_reader_ct
// the parameters' addresses are 0 when absent
namespace eval_reader_common {
enum : uint32_t { X_ADDR, WEIGHT_ADDR, BIAS_ADDR, RMEAN_ADDR, RVAR_ADDR, COUNT };
}  // namespace eval_reader_common
// per core (Mcast appends its own runtime args after COUNT)
namespace eval_reader_rt {
enum : uint32_t { TILE_START, CORE_TILES, SAVE_LO, SAVE_COUNT, COUNT };
}  // namespace eval_reader_rt

namespace eval_compute_ct {
enum : uint32_t {
    BLOCK_TILES,
    PLANE_TILES,
    NUM_UNITS,
    HT_TILES,
    WT_TILES,
    HAS_ROW_PAD,
    HAS_COL_PAD,
    TABLE_TILES,
    SLOT_ELEMS,
    WINDOW_UNITS_MAX,
    WINDOW_PARAM_TILES_MAX,
    NUM_PARAMS,
    WEIGHT_SLOT,
    BIAS_SLOT,
    RMEAN_SLOT,
    RVAR_SLOT,
    SLOTS_PER_STAGE_TILE,
    HAS_WEIGHT,
    HAS_BIAS,
    H_VALID_LAST,
    W_VALID_LAST,
    LAYOUT,
    PARAM_MCAST,
    COUNT
};
}  // namespace eval_compute_ct
namespace eval_compute_common {
enum : uint32_t { EPS_BITS, COUNT };
}  // namespace eval_compute_common
namespace eval_compute_rt {
enum : uint32_t { TILE_START, CORE_TILES, SAVE_COUNT, COUNT };
}  // namespace eval_compute_rt

// writer CT; accessors after COUNT: out, save_mean, save_invstd
namespace eval_writer_ct {
enum : uint32_t {
    BLOCK_TILES,
    TABLE_TILES,
    SLOT_ELEMS,
    WINDOW_PARAM_TILES_MAX,
    CHANNELS,
    PARAM_TILES,
    OUT_PAGE_BYTES,
    SAVE_PAGE_BYTES,
    FLUSH_PER_BLOCK,
    LAYOUT,
    PLANE_TILES,
    NUM_UNITS,
    COUNT
};
}  // namespace eval_writer_ct
namespace eval_writer_common {
enum : uint32_t { OUT_ADDR, SAVE_MEAN_ADDR, SAVE_INVSTD_ADDR, COUNT };
}  // namespace eval_writer_common
namespace eval_writer_rt {
enum : uint32_t { TILE_START, CORE_TILES, SAVE_LO, SAVE_COUNT, COUNT };
}  // namespace eval_writer_rt

// ================================ training ================================
// reader CT; accessors after COUNT: x, weight, bias, running_mean, running_var
namespace train_reader_ct {
enum : uint32_t {
    BLOCK_TILES,
    PLANE_TILES,
    NUM_UNITS,
    HT_TILES,
    WT_TILES,
    H_VALID_LAST,
    W_VALID_LAST,
    HAS_ROW_PAD,
    HAS_COL_PAD,
    TABLE_TILES,
    SLOT_BYTES,
    WINDOW_UNITS_MAX,
    NUM_PARAMS,
    WEIGHT_SLOT,
    BIAS_SLOT,
    RMEAN_SLOT,
    RVAR_SLOT,
    READ_VALID_ROWS,
    X_ELEM_BYTES,
    X_PAGE_BYTES,
    PARAM_ELEM_BYTES,
    PARAM_PAGE_BYTES,
    HAS_WEIGHT,
    HAS_BIAS,
    HAS_STATS,
    CHANNEL_TILES,
    RESIDENT,
    LAYOUT,
    READS_DONE_SEM_ID,
    X_RING_TILES,
    READ_DEPTH,
    SPLIT_MODE,
    COUNT
};
}  // namespace train_reader_ct
// the parameters' addresses are 0 when absent
namespace train_reader_common {
enum : uint32_t { X_ADDR, WEIGHT_ADDR, BIAS_ADDR, RMEAN_ADDR, RVAR_ADDR, COUNT };
}  // namespace train_reader_common
// per core; split mode: NUM_PARTS then (c, i_lo, i_count) per slice from PARTS (non-split lists stop at FIXED_COUNT)
namespace train_reader_rt {
enum : uint32_t {
    C_LO,
    C_COUNT,
    WAIT_FOR_PREDECESSOR,
    SIGNAL_SUCCESSOR,
    SUCCESSOR_X,
    SUCCESSOR_Y,
    FIXED_COUNT,
    NUM_PARTS = FIXED_COUNT,
    PARTS
};
constexpr uint32_t PART_WORDS = 3;
}  // namespace train_reader_rt

// outer compute (aten_batch_norm_train_compute.cpp)
namespace train_compute_ct {
enum : uint32_t {
    BLOCK_TILES,
    PLANE_TILES,
    HT_TILES,
    WT_TILES,
    HAS_ROW_PAD,
    HAS_COL_PAD,
    TABLE_TILES,
    SLOT_ELEMS,
    WINDOW_CHANNELS_MAX,
    NUM_PARAMS,
    WEIGHT_SLOT,
    BIAS_SLOT,
    RMEAN_SLOT,
    RVAR_SLOT,
    HAS_WEIGHT,
    HAS_BIAS,
    HAS_STATS,
    CHANNEL_TILES,
    RESIDENT,
    NUM_UNITS,
    X_IS_FP32,
    PARAM_IS_FP32,
    NUM_GATHER_VALUES,
    H_VALID_LAST,
    W_VALID_LAST,
    STATS_PASSES,
    SPLIT_MODE,
    MAX_PARTS,
    COUNT
};
}  // namespace train_compute_ct
// rowcol compute (aten_batch_norm_train_rowcol_compute.cpp)
namespace train_rowcol_compute_ct {
enum : uint32_t {
    BLOCK_TILES,
    PLANE_TILES,
    NUM_UNITS,
    HAS_ROW_PAD,
    HAS_COL_PAD,
    H_VALID_LAST,
    W_VALID_LAST,
    TABLE_TILES,
    WINDOW_UNITS_MAX,
    NUM_PARAMS,
    WEIGHT_SLOT,
    BIAS_SLOT,
    RMEAN_SLOT,
    RVAR_SLOT,
    HAS_WEIGHT,
    HAS_BIAS,
    HAS_STATS,
    CHANNEL_TILES,
    RESIDENT,
    LAYOUT,
    NUM_GATHER_VALUES,
    COUNT
};
}  // namespace train_rowcol_compute_ct
// both training compute kernels
namespace train_compute_common {
enum : uint32_t { EPS_BITS, N_COUNT, MOMENTUM_BITS, UNBIAS_BITS, COUNT };
}  // namespace train_compute_common
// per core; split mode: NUM_PARTS then (c, i_lo, i_count) per slice from PARTS (non-split lists stop at FIXED_COUNT)
namespace train_compute_rt {
enum : uint32_t { C_LO, C_COUNT, FIXED_COUNT, NUM_PARTS = FIXED_COUNT, PARTS };
constexpr uint32_t PART_WORDS = 3;
}  // namespace train_compute_rt

// writer CT; accessors after COUNT: out, save_mean, save_invstd, running_mean, running_var
namespace train_writer_ct {
enum : uint32_t {
    BLOCK_TILES,
    PLANE_TILES,
    NUM_UNITS,
    CHANNEL_TILES,
    OUT_PAGE_BYTES,
    SAVE_PAGE_BYTES,
    HAS_STATS,
    STAT_ELEM_BYTES,
    STAT_PAGE_BYTES,
    NUM_GATHER_VALUES,
    GATHER_VALUE_PAGE_BYTES,
    ARRIVALS_SEM_ID,
    LAYOUT,
    CHANNELS,
    FLUSH_PER_BLOCK,
    SPLIT_MODE,
    OUT_RING_TILES,
    MOMENTS_SEM_ID,
    SCALARS_SEM_ID,
    COUNT
};
}  // namespace train_writer_ct
namespace train_writer_common {
enum : uint32_t { OUT_ADDR, SAVE_MEAN_ADDR, SAVE_INVSTD_ADDR, RMEAN_ADDR, RVAR_ADDR, COUNT };
}  // namespace train_writer_common
// per core; from TOUCHED: (noc_x, noc_y, gather page) per touched group (outer only), then the split tail
// (num_parts, 6 words per slice, root_slots, per rooted channel: slices then 3 words per slice).
namespace train_writer_rt {
enum : uint32_t { C_LO, C_COUNT, OWNED_FIRST_GROUP, OWNED_GROUPS, EXPECTED_RECORDS, TOUCHED_FIRST_GROUP, TOUCHED };
constexpr uint32_t TOUCHED_WORDS = 3;
constexpr uint32_t SPLIT_PART_WORDS = 6;
}  // namespace train_writer_rt

}  // namespace aten_batch_norm
