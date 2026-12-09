// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <cstdint>

// Circular buffers, argument slots and mode codes of the aten_reduce kernels. The kernels and the program factory
// index every slot through these names, so the two sides agree by construction.
namespace aten_reduce {

// The generic op's ids, unchanged (2 is unused, as it was).
namespace cb {
constexpr uint32_t INPUT_TILES = 0;
constexpr uint32_t REDUCE_SCALER = 1;
constexpr uint32_t GATHERED_PARTIALS = 3;
constexpr uint32_t OUTPUT_TILES = 4;
constexpr uint32_t UNIT_RESULTS = 5;
constexpr uint32_t ASSEMBLY_SCRATCH = 6;
constexpr uint32_t SLICE_ACCUMULATOR = 7;
constexpr uint32_t UNIT_INDICES = 8;
constexpr uint32_t INDEX_SCRATCH = 9;
constexpr uint32_t GATHERED_INDICES = 10;
constexpr uint32_t OUTPUT_INDICES = 11;
constexpr uint32_t ROW_LANDING = 12;
constexpr uint32_t COLLAPSED_PARTIAL = 13;
constexpr uint32_t MAX_ID = COLLAPSED_PARTIAL;
}  // namespace cb

// Mode codes the host emits as compile-time args and the kernels compare against.
namespace face_sparse {
constexpr uint32_t OFF = 0;
constexpr uint32_t OT = 1;   // H kept: OT axis n_ot - fs_axis
constexpr uint32_t RED = 2;  // H reduced: reduction axis fs_axis
}  // namespace face_sparse
namespace collapse {
constexpr uint32_t NONE = 0;
constexpr uint32_t ROW = 1;
constexpr uint32_t COL = 2;
constexpr uint32_t SCALAR = 3;
}  // namespace collapse
namespace place {
constexpr uint32_t DIRECT = 0;
constexpr uint32_t COL_TO_COL = 1;
constexpr uint32_t COL_TO_ROW = 2;
constexpr uint32_t ROW_TO_ROW = 3;
constexpr uint32_t POINT = 4;
}  // namespace place
namespace gather_signal {
constexpr uint32_t COUNTER = 0;
constexpr uint32_t FLAGS = 1;
}  // namespace gather_signal
namespace fold {
constexpr uint32_t XF_NONE = 0;
constexpr uint32_t XF_NONZERO = 1;
constexpr uint32_t XF_ZERO = 2;
constexpr uint32_t C_IADD = 0;
constexpr uint32_t C_OR = 1;
constexpr uint32_t C_FMUL = 2;
constexpr uint32_t C_IMUL = 3;
constexpr uint32_t P_NONE = 0;
constexpr uint32_t P_ISZERO = 1;
constexpr uint32_t P_NONZERO = 2;
constexpr uint32_t FLOAT32_ONE_BITS = 0x3F800000;
}  // namespace fold

constexpr uint32_t MAX_STREAM_AXES = 8;             // reader / compute cursor arrays
constexpr uint32_t LAST_DIM_PARTIALS_PER_PAGE = 4;  // last-dim W split: collapsed partials per gather page

// ---- reader (NCRISC) ----
namespace reader_ct {
enum : uint32_t {
    CB_INPUT_TILES,
    CB_GATHERED_PARTIALS,
    READ_BATCH_TILES,
    INPUT_BUFFER_DEPTH,
    CORES_PER_ROW,
    SEM_GATHER_ID,
    X_PAGE_BYTES,
    MASK_W_COLS,
    MASK_H_ROWS,
    H_AXIS,
    IDENTITY_BITS,
    ROW_CURSOR,
    GATHER_SIGNAL,
    SEM_FLAG_BASE,
    CB_GATHERED_INDICES,
    WITH_INDICES,
    FACE_SPARSE,
    ROW_PACKED,
    CB_ROW_LANDING,
    LANDING_SLOTS,
    LANDING_ROWS,
    FS_KIND,
    FS_AXIS,
    SUM_PER_PAGE,
    COUNT  // x's TensorAccessorArgs follow
};
}  // namespace reader_ct
// Per-core args (the Python's slots 1..8, x_addr moved to the common args).
namespace reader_rt {
enum : uint32_t { OT_START, U0, S0, STREAM_TILES, IS_ROOT, GATHER_PAGES, GATHER_COUNT, READ_ROTATION, COUNT };
}  // namespace reader_rt
// Common args: x's address, then the stream geometry (StreamGeometry.reader_args(): n_ot, (extent, stride) x n_ot,
// out_h, out_w, unit_row_stride, unit_col_stride, n_red, (extent, stride) x n_red), a variable-length tail.
namespace reader_common {
enum : uint32_t { X_ADDR, GEOMETRY };
}  // namespace reader_common

// ---- writer (BRISC) ----
namespace writer_ct {
enum : uint32_t {
    CB_OUTPUT_TILES,
    CB_COLLAPSED_PARTIAL,
    CB_GATHERED_PARTIALS,
    CB_REDUCE_SCALER,
    CORES_PER_ROW,
    SEM_GATHER_ID,
    OUT_PAGE_BYTES,
    PARTIAL_PAGE_BYTES,
    H_VALID_ROWS,
    GENERAL_DIMS,
    CB_UNIT_RESULTS,
    CB_ASSEMBLY_SCRATCH,
    PLACEMENT,
    OUT_H_VALID,
    OUT_W_VALID,
    GATHER_SIGNAL,
    SEM_FLAG_SOURCE,
    SEM_FLAG_BASE,
    EMIT_VALUES,
    WITH_INDICES,
    CB_UNIT_INDICES,
    CB_INDEX_SCRATCH,
    CB_GATHERED_INDICES,
    CB_OUTPUT_INDICES,
    UNIT_PAGE_BYTES,
    IDX_PAGE_BYTES,
    ZERO_ROOT_PADDING,
    POINT_GATHER,
    SUM_ROWS,
    SUM_PER_PAGE,
    VALUE_DIRECT,
    COUNT  // the primary output's TensorAccessorArgs, then the indices output's (the primary's when none)
};
}  // namespace writer_ct
// Common args: the primary output (values; argmax / argmin: indices), then the variant's tail.
namespace writer_common {
enum : uint32_t { OUT_ADDR, COUNT };
}  // namespace writer_common
// Common tail, general dims: the output-tile geometry (the Python's per-core slots 8..13, the same on every core),
// then the indices output (the Python's slot 14), emitted only when the op has an indices output.
namespace writer_general_common {
enum : uint32_t {
    OUT_TILE_ROWS = writer_common::COUNT,
    OUT_TILE_COLS,
    OUT_H,
    OUT_W,
    HAS_UNIT_ROWS,
    HAS_UNIT_COLS,
    IDX_ADDR,  // with an indices output only
    COUNT
};
}  // namespace writer_general_common
// Common tail, last-dim keepdim variant: tile rows per image (the Python's per-core slot 7).
namespace writer_last_dim_common {
enum : uint32_t { H_TILES = writer_common::COUNT, COUNT };
}  // namespace writer_last_dim_common
// Per-core args, general dims (the Python's slots 1..7).
namespace writer_general_rt {
enum : uint32_t { OT_START, U0, N_UNITS, IS_ROOT, MEMBER, ROOT_X, ROOT_Y, COUNT };
}  // namespace writer_general_rt
// Per-core args, last-dim keepdim variant (the Python's slots 1..6 and 8).
namespace writer_last_dim_rt {
enum : uint32_t { OT_START, NUM_OUT_TILES, IS_ROOT, MEMBER, ROOT_X, ROOT_Y, ROW_IN_IMAGE, COUNT };
}  // namespace writer_last_dim_rt

// ---- compute ----
namespace compute_ct {
enum : uint32_t {
    CB_INPUT_TILES,
    CB_REDUCE_SCALER,
    CB_GATHERED_PARTIALS,
    CB_OUTPUT_TILES,
    READ_BATCH_TILES,
    CORES_PER_ROW,
    GENERAL_DIMS,
    COLLAPSE,
    CB_UNIT_RESULTS,
    CB_SLICE_ACCUMULATOR,
    CB_COLLAPSED_PARTIAL,
    CB_UNIT_INDICES,
    CB_GATHERED_INDICES,
    CB_OUTPUT_INDICES,
    WITH_INDICES,
    EMIT_VALUES,
    MASK_W_COLS,
    MASK_H_ROWS,
    H_AXIS,
    BF16_INPUT,
    ROUND_BF16,
    INT_X,
    FOLD_TRANSFORM,
    FOLD_COMBINE,
    FOLD_POST,
    FOLD_ONE,
    ROW_PACKED,
    POINT_GATHER,
    SUM_ROWS,
    SUM_PER_PAGE,
    VALUE_DIRECT,
    COUNT
};
}  // namespace compute_ct
// Per-core args, general dims: the fixed head, then (sum / mean) the core's tail.
namespace compute_general_rt {
enum : uint32_t { S0, STREAM_TILES, IS_ROOT, GATHER_COUNT, TAIL };
}  // namespace compute_general_rt
// sum / mean per-core tail (from compute_general_rt::TAIL): the root OT's valid rows, then the PadCursor's counters.
namespace compute_sum_rt {
enum : uint32_t { ROOT_VALID_ROWS = compute_general_rt::TAIL, W_C, H_C, COUNT };
}  // namespace compute_sum_rt
// Common args, general dims: the fixed head (the same on every core), then one of two tails.
namespace compute_general_common {
enum : uint32_t { UNIT_STREAM, INV_N_BITS, TAIL };
}  // namespace compute_general_common
// sum / mean common tail (from compute_general_common::TAIL): the PadCursor's periods.
namespace compute_sum_common {
enum : uint32_t { W_MOD = compute_general_common::TAIL, H_MOD, H_THR, COUNT };
}  // namespace compute_sum_common
// select / fold common tail: lane strides, the axis count, then (extent, index stride) per reduction axis.
namespace compute_select_common {
enum : uint32_t { LANE_S_H = compute_general_common::TAIL, LANE_S_W, N_AXES, AXES };
}  // namespace compute_select_common
// Per-core args, last-dim keepdim variant.
namespace compute_last_dim_rt {
enum : uint32_t { N_UNITS, CORE_W_TILES, IS_ROOT, PAD_POS, COUNT };
}  // namespace compute_last_dim_rt
// Common args, last-dim keepdim variant.
namespace compute_last_dim_common {
enum : uint32_t { INV_N_BITS, COUNT };
}  // namespace compute_last_dim_common

// Kernel order in the ProgramDescriptor (= kernel handle in the cached Program).
namespace kernel_index {
enum : uint32_t { READER, WRITER, COMPUTE };
}  // namespace kernel_index

}  // namespace aten_reduce
