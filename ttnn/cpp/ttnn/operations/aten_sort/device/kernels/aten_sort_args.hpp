// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <cstdint>

// Circular buffers, semaphores, kernel indices and argument slots of the aten_sort kernels, shared by the host
// factory and the kernels. Values are the generic op's. Addresses (and values every core shares) are common
// runtime args; per-core lists keep the Python's order minus those.
namespace aten_sort_args {

namespace cb {
constexpr uint32_t X_TILES = 0;
constexpr uint32_t POS_BASE = 1;
constexpr uint32_t WORK_KEYS_A = 2;
constexpr uint32_t WORK_KEYS_B = 3;
constexpr uint32_t WORK_POS_A = 4;
constexpr uint32_t WORK_POS_B = 5;
constexpr uint32_t RUN_KEYS = 6;
constexpr uint32_t RUN_POS = 7;
constexpr uint32_t LAND_KEYS = 8;  // long_merge_split: SPLIT_LAND_KEYS
constexpr uint32_t LAND_POS = 9;   // long_merge_split: SPLIT_LAND_POS
constexpr uint32_t SAMP_KEYS = 10;
constexpr uint32_t SAMP_POS = 11;
constexpr uint32_t SAMP_SORTED_KEYS = 12;
constexpr uint32_t SAMP_SORTED_POS = 13;
constexpr uint32_t CTRL = 14;  // long_merge_split: SPLIT_SYNC
constexpr uint32_t SENTINEL = 15;
constexpr uint32_t VALUES_OUT = 16;
constexpr uint32_t INDICES_OUT = 17;
constexpr uint32_t NAN_FETCH = 18;
constexpr uint32_t WCTRL = 19;
constexpr uint32_t SCRATCH = 20;
constexpr uint32_t HALF_GO = 21;
constexpr uint32_t HALF_DONE = 22;
constexpr uint32_t POOL = 23;
constexpr uint32_t TASK = 24;
constexpr uint32_t TASK_DONE = 25;
constexpr uint32_t ZERO_GO = 26;
constexpr uint32_t WTASK = 27;
constexpr uint32_t WTASK_DONE = 28;
constexpr uint32_t RUN_LIN = 29;
constexpr uint32_t SPLIT_LAND_KEYS = LAND_KEYS;
constexpr uint32_t SPLIT_LAND_POS = LAND_POS;
constexpr uint32_t SPLIT_SYNC = CTRL;
constexpr uint32_t MAX_ID = RUN_LIN;
}  // namespace cb

// Semaphore roles (the ids come from find_available_semaphore_id on the host and reach the kernels through the
// compile-time slots / defines that carry them today).
namespace sem {
// long_line_sort, in creation order
enum : uint32_t { SAMPLES, TABLE, TAIL, POOL, SPLITTERS, LOADED, PULLED, LONG_SORT_COUNT };
}  // namespace sem

// Every program pushes its kernels in this order.
namespace kernel {
enum : uint32_t { READER, WRITER, COMPUTE, COUNT };
}  // namespace kernel

// Defines the host emits by name.
namespace define {
constexpr const char* FACE_SPLIT = "FACE_SPLIT";
constexpr const char* FS_PERIOD = "FS_PERIOD";
constexpr const char* FS_LAST_VALID = "FS_LAST_VALID";
constexpr const char* FS_DOWN = "FS_DOWN";
constexpr const char* LS_CB_LIN = "LS_CB_LIN";
constexpr const char* LS_CHECKIN_OFF = "LS_CHECKIN_OFF";
constexpr const char* LS_SEM_PULLED = "LS_SEM_PULLED";
constexpr const char* DENSE_ROW = "DENSE_ROW";  // compute and (new) long writer on dense_row programs
constexpr const char* TK_WALK = "TK_WALK";
constexpr const char* TK_COLLECTOR_CORE = "TK_COLLECTOR_CORE";
constexpr const char* TK_CO_OFF = "TK_CO_OFF";
}  // namespace define

constexpr uint32_t DIM_LAST = 0;
constexpr uint32_t DIM_DOWN = 1;
constexpr uint32_t DIM_ACROSS = 2;

// ===================== aten_sort_reader.cpp (short regimes, long_merge_split) =====================
namespace reader_ct {
enum : uint32_t {
    TENSOR_LINE_TILES,
    LINE_TILES_PADDED,
    CB_X_TILES,
    CB_POS_BASE,
    X_PUSH_TILES,
    GEN_POS_BASE,
    UNIT_STRIDE,
    SPLIT,
    LOG2_LINE,
    CB_LAND_KEYS,
    CB_LAND_POS,
    CB_SYNC,
    CB_WORK_KEYS,
    CB_WORK_POS,
    SEM_PARTNER_BASE,
    SPLIT_TOPK_TILES,
    COUNT  // x's TensorAccessorArgs follow
};
}  // namespace reader_ct
namespace reader_rt {
enum : uint32_t { FIRST_UNIT, CORE_UNITS, UNIT_STEP, TILE_BASE, PARTNERS /* partner_bits NoC xy words */ };
}  // namespace reader_rt
namespace reader_common {
enum : uint32_t { X_ADDR, COUNT };
}  // namespace reader_common

// ===================== aten_sort_writer.cpp =====================
namespace writer_ct {
enum : uint32_t {
    TENSOR_LINE_TILES,
    OUT_N,
    DESCENDING,
    MATRIX_ROWS,
    MATRIX_TILE_ROWS,
    NAN_FETCH_SLOTS,
    CB_VALUES_OUT,
    CB_INDICES_OUT,
    CB_NAN_FETCH,
    SLAB_TILES,
    DIM_KIND,
    UNIT_STRIDE,
    MATRIX_TILE_COLS,
    LAST_TILE_COLS,
    LOCAL_TILES,
    SPLIT,
    VALUE_KIND,
    X_PAGE_BYTES,
    COUNT  // values, indices, x TensorAccessorArgs follow
};
}  // namespace writer_ct
namespace writer_rt {
enum : uint32_t { FIRST_UNIT, CORE_UNITS, UNIT_STEP, TILE_BASE, COUNT };
}  // namespace writer_rt
namespace writer_common {
enum : uint32_t { VALUES_ADDR, INDICES_ADDR, X_ADDR, COUNT };
}  // namespace writer_common

// ===================== aten_sort_compute.cpp (every regime) =====================
namespace compute_ct {
enum : uint32_t {
    LINE_N,
    TENSOR_LINE_TILES,
    LINE_TILES_PADDED,
    LOG2_LINE,
    BLOCK_TILE_ROWS,
    DESCENDING,
    CB_X_TILES,
    CB_POS_BASE,
    CB_WORK_KEYS_A,
    CB_WORK_KEYS_B,
    CB_WORK_POS_A,
    CB_WORK_POS_B,
    CB_VALUES_OUT,
    CB_INDICES_OUT,
    SLAB_TILES,
    OUT_N,
    IS_TOPK,
    IS_LONG,
    LONG_T_A,
    LONG_T_S,
    WORK_CAP,
    LAND_CAP,
    CB_RUN_KEYS,
    CB_RUN_POS,
    CB_LAND_KEYS,
    CB_LAND_POS,
    CB_SAMP_KEYS,
    CB_SAMP_POS,
    CB_SAMP_SORTED_KEYS,
    CB_SAMP_SORTED_POS,
    CB_CTRL,
    CB_SENTINEL,
    TOPK_SELECT,
    SEL_CHUNK_TILES,
    LONG_TOPK,
    DIM_KIND,
    MATRIX_TILE_COLS,
    LAST_TILE_COLS,
    SPLIT,
    CB_SPLIT_LAND_KEYS,
    CB_SPLIT_LAND_POS,
    CB_SPLIT_SYNC,
    SPLIT_TOPK_TILES,
    VALUE_KIND,
    IO16,
    COUNT  // 45
};
}  // namespace compute_ct
// Short regimes / long_merge_split per-core args.
namespace compute_rt {
enum : uint32_t { CORE_UNITS, FIRST_UNIT, UNIT_STEP, TILE_BASE, COUNT };
}  // namespace compute_rt
// long_line_sort per-core args.
namespace compute_long_rt {
enum : uint32_t { ROUNDS, SORTS, TILE_POS2, POS2_END, COUNT };
}  // namespace compute_long_rt
// dense_row (DENSE_ROW define): per-core ROUNDS, SORTS (0), TILE_POS2 (0); POS2_END (2 n) is common.
namespace compute_dense_rt {
enum : uint32_t { ROUNDS, SORTS, TILE_POS2, COUNT };
}  // namespace compute_dense_rt
namespace compute_dense_common {
enum : uint32_t { POS2_END, COUNT };
}  // namespace compute_dense_common
// long_line_topk per-core args.
namespace compute_topk_rt {
enum : uint32_t { ROUNDS, COLLECTOR, TILE_POS2, POS2_END, SLABS, COUNT };
}  // namespace compute_topk_rt

// ===================== aten_sort_long_reader.cpp (long_line_sort) =====================
namespace long_reader_ct {
enum : uint32_t {
    TENSOR_LINE_TILES,
    LINE_N,
    MATRIX_ROWS,
    MATRIX_TILE_ROWS,
    DESCENDING,
    GROUP_SIZE,
    SAMPLES,
    T_A,
    T_S,
    LAND_CAP,
    CB_X_TILES,
    CB_RUN_KEYS,
    CB_RUN_POS,
    CB_LAND_KEYS,
    CB_LAND_POS,
    CB_SAMP_KEYS,
    CB_SAMP_POS,
    CB_SAMP_SORTED_KEYS,
    CB_SAMP_SORTED_POS,
    CB_CTRL,
    CB_WCTRL,
    CB_SENTINEL,
    CB_SCRATCH,
    TABLE_OFF,
    TABLE_STRIDE,
    SPLIT_OFF,
    SPLIT_STRIDE,
    STAGE_OFF,
    SEM_SAMPLES,
    SEM_TABLE,
    VALUE_KIND,
    SPLIT_READS,
    CB_HALF_GO,
    CB_HALF_DONE,
    POOL_SORTERS,
    HALF,
    CB_POOL,
    SEM_POOL,
    SEM_SPLITTERS,
    WRITER_ASSIST,
    CB_TASK,
    CB_TASK_DONE,
    PLAN_OFF,
    ZERO_GATE,
    CB_ZERO_GO,
    SEM_LOADED,
    GATE_OFF,
    PULL_OFF,
    ZERO_OFF,
    OUT_LINE_TILES,
    INDEX_ROWS,
    CB_WTASK,
    CB_WTASK_DONE,
    COUNT  // 53: x, values, indices TensorAccessorArgs follow, then the multicast helper's
};
}  // namespace long_reader_ct
namespace long_reader_rt {
enum : uint32_t { RANK, ROUNDS, FIRST_LINE, T0, T1, ZERO_BEGIN, ZERO_END, PEERS /* group NoC xy words */ };
}  // namespace long_reader_rt
namespace long_reader_common {
enum : uint32_t { X_ADDR, LINE_STRIDE, VALUES_ADDR, INDICES_ADDR, COUNT };
}  // namespace long_reader_common

// ===================== aten_sort_long_writer.cpp (long_line_sort, dense_row) =====================
namespace long_writer_ct {
enum : uint32_t {
    TENSOR_LINE_TILES,
    LINE_N,
    MATRIX_ROWS,
    MATRIX_TILE_ROWS,
    DESCENDING,
    GROUP_SIZE,
    NAN_FETCH_SLOTS,
    LAND_CAP,
    CB_VALUES_OUT,
    CB_INDICES_OUT,
    CB_NAN_FETCH,
    CB_WCTRL,
    CB_SCRATCH,
    INBOX_OFF,
    ZERO_OFF,
    SEM_TAIL,
    OUT_N,
    VALUE_KIND,
    SPLIT_READS,
    CB_HALF_GO,
    CB_HALF_DONE,
    T_A,
    WRITER_ASSIST,
    CB_TASK,
    CB_TASK_DONE,
    ZERO_GATE,
    CB_ZERO_GO,
    ZFRONT_OFF,
    INDEX_ROWS,
    CB_WTASK,
    CB_WTASK_DONE,
    PULL_OFF,
    COUNT  // 32: values, indices, x TensorAccessorArgs follow
};
}  // namespace long_writer_ct
// long_line_sort per-core args.
namespace long_writer_rt {
enum : uint32_t { RANK, ROUNDS, ZERO_BEGIN, ZERO_END, RIGHT_XY, FIRST_LINE, T0, T1, COUNT };
}  // namespace long_writer_rt
namespace long_writer_common {
enum : uint32_t { VALUES_ADDR, INDICES_ADDR, X_ADDR, LINE_STRIDE, COUNT };
}  // namespace long_writer_common
// dense_row (DENSE_ROW define): T1 (the whole line, tensor_line_tiles) is common too.
namespace dense_writer_rt {
enum : uint32_t { RANK, ROUNDS, ZERO_BEGIN, ZERO_END, RIGHT_XY, FIRST_LINE, T0, COUNT };
}  // namespace dense_writer_rt
namespace dense_writer_common {
enum : uint32_t { VALUES_ADDR, INDICES_ADDR, X_ADDR, LINE_STRIDE, T1, COUNT };
}  // namespace dense_writer_common

// ===================== aten_sort_dense_row_reader.cpp =====================
namespace dense_reader_ct {
enum : uint32_t {
    TENSOR_LINE_TILES,
    LINE_N,
    MATRIX_ROWS,
    MATRIX_TILE_ROWS,
    T_A,
    CB_X_TILES,
    CB_WCTRL,
    VALUE_KIND,
    SPLIT_READS,
    CB_HALF_GO,
    CB_HALF_DONE,
    INDEX_ROWS,
    CB_WTASK,
    CB_WTASK_DONE,
    COUNT  // 14: x, indices TensorAccessorArgs follow
};
}  // namespace dense_reader_ct
namespace dense_reader_rt {
enum : uint32_t { ROUNDS, FIRST_LINE, COUNT };
}  // namespace dense_reader_rt
namespace dense_reader_common {
enum : uint32_t { X_ADDR, LINE_STRIDE, INDICES_ADDR, COUNT };
}  // namespace dense_reader_common

// ===================== aten_sort_long_topk_reader.cpp =====================
namespace topk_reader_ct {
enum : uint32_t {
    TENSOR_LINE_TILES,
    LINE_N,
    MATRIX_ROWS,
    MATRIX_TILE_ROWS,
    DESCENDING,
    GROUP_SIZE,
    OUT_N,
    RUN_STRIDE,
    CB_X_TILES,
    CB_RUN_KEYS,
    CB_RUN_POS,
    CB_SCRATCH,
    LAND_OFF,
    STAGE_OFF,
    TAGS_OFF,
    TICKETS_OFF,
    RET_OFF,
    SEM_FREE,
    SPLIT_READS,
    CB_HALF_GO,
    CB_HALF_DONE,
    VALUE_KIND,
    COUNT  // 22: x TensorAccessorArgs follow
};
}  // namespace topk_reader_ct
namespace topk_reader_rt {
enum : uint32_t { RANK, ROUNDS, FIRST_LINE, T0, T1, COORD_XY, COUNT };
}  // namespace topk_reader_rt
namespace topk_reader_common {
enum : uint32_t { X_ADDR, LINE_STRIDE, COUNT };
}  // namespace topk_reader_common

// ===================== aten_sort_long_topk_writer.cpp =====================
namespace topk_writer_ct {
enum : uint32_t {
    TENSOR_LINE_TILES,
    LINE_N,
    MATRIX_ROWS,
    MATRIX_TILE_ROWS,
    DESCENDING,
    GROUP_SIZE,
    OUT_N,
    RUN_STRIDE,
    NAN_FETCH_SLOTS,
    CB_NAN_FETCH,
    CB_SCRATCH,
    LAND_OFF,
    TAGS_OFF,
    TICKETS_OFF,
    OUT_OFF,
    ZERO_OFF,
    SEM_FREE,
    SPLIT_READS,
    CB_HALF_GO,
    CB_HALF_DONE,
    VALUE_KIND,
    COUNT  // 21: values, indices, x TensorAccessorArgs follow
};
}  // namespace topk_writer_ct
namespace topk_writer_rt {
enum : uint32_t { RANK, ROUNDS, FIRST_LINE, ZERO_BEGIN, ZERO_END, T0, T1, PEERS /* workers' NoC xy words */ };
}  // namespace topk_writer_rt
namespace topk_writer_common {
enum : uint32_t { VALUES_ADDR, INDICES_ADDR, X_ADDR, LINE_STRIDE, COUNT };
}  // namespace topk_writer_common

}  // namespace aten_sort_args
