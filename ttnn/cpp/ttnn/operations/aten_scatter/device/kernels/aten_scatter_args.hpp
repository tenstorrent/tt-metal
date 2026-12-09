// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0

// aten_scatter: the circular buffers, kernel order, compile-time positions and runtime-arg slots the program factory
// and the kernels share. Host-safe (no device types). The common-arg slots of the index_copy variants and of the
// reduce stay in their kernels' headers (index_copy_rows_args.hpp, index_copy_cols_args.hpp, index_reduce_args.hpp,
// included here); the scatter kernels' whole argument layout (compile-time, common and per-core) and constants are
// scatter_route_layout.hpp's (included here). The compile-time layouts of the index_copy and reduce kernels are named
// here.

#pragma once

#include <cstdint>

#include "index_copy_cols_args.hpp"
#include "index_copy_rows_args.hpp"
#include "index_reduce_args.hpp"
#include "scatter_route_layout.hpp"

namespace aten_scatter {

// --- circular buffers: the generic op's ids, per variant -----------------------------------------------------------
namespace cb {
// index_copy rows / outer / cols
constexpr uint32_t SRC_BLOCK = 0;      // src tiles (rows / outer) or src pieces (cols), or the value tile(s)
constexpr uint32_t INDEX_ENTRIES = 1;  // writer scratch: 32-entry index slots
constexpr uint32_t X_PIECES = 2;       // cols
constexpr uint32_t COLS_PLAN = 3;      // cols
constexpr uint32_t X_READY = 4;        // cols signal writer -> reader
constexpr uint32_t PLACED = 5;         // cols signal reader -> writer
constexpr uint32_t INDEX_READY = 2;    // rows, split writes: signal writer -> reader
constexpr uint32_t INDEX_FREE = 3;     // rows, split writes: signal reader -> writer
// index_copy with a reduce (index_reduce.cpp)
constexpr uint32_t IR_ENTRIES = 0;
constexpr uint32_t IR_BUCKETS = 1;
constexpr uint32_t IR_UNITS = 2;
constexpr uint32_t IR_STAGE = 3;
constexpr uint32_t IR_SYNC = 4;
// scatter (scatter_route_*)
constexpr uint32_t SC_INDEX_BLOCK = 0;
constexpr uint32_t SC_SRC_BLOCK = 1;
constexpr uint32_t SC_REDUCE = 2;
constexpr uint32_t SC_BUCKETS = 3;
constexpr uint32_t SC_TABLE = 4;
constexpr uint32_t SC_COUNTS = 5;
constexpr uint32_t SC_SYNC_TO_WRITER = 6;
constexpr uint32_t SC_SYNC_TO_READER = 7;
constexpr uint32_t SC_IMAGE = 8;
constexpr uint32_t SC_HDR = 9;
constexpr uint32_t SC_RECV = 10;
constexpr uint32_t SC_BITMAP = 11;
constexpr uint32_t MAX_ID = SC_BITMAP;  // checked against hal::get_num_dataflow_buffers()
}  // namespace cb

constexpr uint32_t SIGNAL_PAGE_BYTES = 16;  // a signal CB's page (no payload)
constexpr uint32_t SC_SIGNAL_PAGES = 4;     // scatter signal CB depth

// --- kernel order in each variant's descriptor (a kernel's index in the cached Program) ---------------------------
namespace kernel_index {
// index_copy rows / outer with a src tensor, and cols: reader, writer
constexpr uint32_t READER = 0;
constexpr uint32_t WRITER = 1;
// index_copy rows / outer with a number src: the writer alone
constexpr uint32_t VALUE_WRITER = 0;
// reduce: role 0 (reader config), role 1 (writer config), the TRISC helpers
constexpr uint32_t IR_ROLE0 = 0;
constexpr uint32_t IR_ROLE1 = 1;
constexpr uint32_t IR_HELPER = 2;
// scatter: reader, writer, and the router (compute) kernel only when the plan has TRISC routers
constexpr uint32_t SC_READER = 0;
constexpr uint32_t SC_WRITER = 1;
constexpr uint32_t SC_ROUTER = 2;
}  // namespace kernel_index

// --- index_copy rows / outer: positional compile-time args -------------------------------------------------------
// The src-tile writer (index_copy_rows_writer.cpp, index_copy_outer_writer.cpp): these, then the index's and x's
// TensorAccessorArgs, then (rows only) rows_writer_tail.
namespace src_writer_ct {
enum : uint32_t {
    CB_SRC_BLOCK,
    CB_INDEX_ENTRIES,
    TILE_BYTES,
    FACE_BYTES,
    FACE_ROW_BYTES,
    INDEX_TILE_BYTES,
    INDEX_FACE_BYTES,
    INDEX_FACE_ROW_BYTES,
    SRC_IS_VALUE,
    PARTIAL,
    COUNT  // the index's accessor args start here
};
}  // namespace src_writer_ct
namespace rows_writer_tail {
enum : uint32_t { SHARE, CB_INDEX_READY, CB_INDEX_FREE, COUNT };  // SHARE: index_copy_rows::Share
}  // namespace rows_writer_tail
// The src-tile reader (index_copy_rows_reader.cpp): these, src's TensorAccessorArgs, reader_tail, x's accessor args.
namespace src_reader_ct {
enum : uint32_t { CB_SRC_BLOCK, TILE_BYTES, FACE_BYTES, FACE_ROW_BYTES, WHOLE_TILES, PARTIAL, COUNT };
}  // namespace src_reader_ct
namespace reader_tail {
enum : uint32_t {
    SPLIT_WRITES,
    CB_INDEX_ENTRIES,
    CB_INDEX_READY,
    CB_INDEX_FREE,
    INDEX_FACE_BYTES,
    INDEX_FACE_ROW_BYTES,
    COUNT  // x's accessor args start here
};
}  // namespace reader_tail
// Common args: the rows writer index_copy_rows::common_arg (13 slots), the outer writer index_copy_rows::outer_arg
// (11), the reader index_copy_rows::reader_arg (6; split writes: the rows writer's 13 follow at reader_arg::count).
constexpr uint32_t ROWS_WRITER_COMMON_COUNT = 13;
constexpr uint32_t OUTER_WRITER_COMMON_COUNT = 11;
// Per-core args of every src-tile kernel: index_copy_rows::core_arg {g_begin, core_src_tiles}.

// --- index_copy cols: positional compile-time args -----------------------------------------------------------------
namespace cols_reader_ct {
enum : uint32_t {
    CB_SRC_PIECES,
    FACE_BYTES,
    FACE_ROW_BYTES,
    TILE_BYTES,
    CB_X_PIECES,
    CB_COLS_PLAN,
    CB_X_READY,
    CB_PLACED,
    SRC_IS_VALUE,
    COUNT  // src's accessor args (x's for a number src)
};
}  // namespace cols_reader_ct
namespace cols_writer_ct {
enum : uint32_t {
    CB_SRC_PIECES,
    CB_INDEX_ENTRIES,
    CB_X_PIECES,
    CB_COLS_PLAN,
    FACE_BYTES,
    FACE_ROW_BYTES,
    TILE_BYTES,
    INDEX_TILE_BYTES,
    INDEX_FACE_BYTES,
    INDEX_FACE_ROW_BYTES,
    CB_X_READY,
    CB_PLACED,
    SRC_IS_VALUE,
    COUNT  // the index's, then x's accessor args
};
}  // namespace cols_writer_ct
// Common args (both kernels, the same list): index_copy_cols::common_arg (16 slots). Per-core:
// index_copy_cols::core_arg {u_begin, core_units}.
constexpr uint32_t COLS_COMMON_COUNT = 16;

// --- index_copy with a reduce -----------------------------------------------------------------------------------
// Compile-time layout of index_reduce.cpp and index_reduce_helper.cpp (the same list on all three kernels, role
// differs): these, then the index's, src's (x's for a number src) and x's accessor args.
namespace ir_ct {
enum : uint32_t {
    DIM_KIND,
    SRC_IS_VALUE,
    ELEM,
    OP,
    INCLUDE_SELF,
    ROLE,
    TILE_BYTES,
    FACE_BYTES,
    FACE_ROW_BYTES,
    INDEX_TILE_BYTES,
    INDEX_FACE_BYTES,
    INDEX_FACE_ROW_BYTES,
    CB_ENTRIES,
    CB_BUCKETS,
    CB_UNITS,
    CB_STAGE,
    PARTIAL_COLS,
    STAGE_BUFS,
    CB_SYNC,
    SEQ_LEN,
    SEQ,
    ACCESSORS  // == index_reduce ct::accessors
};
}  // namespace ir_ct
constexpr uint32_t IR_ROLE_HELPERS = 2;  // ir_ct::ROLE of the helper kernel
// Common args (all three kernels, the same list): index_reduce::common_arg (19 slots). Per-core:
// index_reduce::core_arg {u_begin, u_count}.
constexpr uint32_t IR_COMMON_COUNT = 19;
// Program semaphores 0..8 (helper protocol 0..7, SEM_IDX 8); the index multicast's (Mcast "imc") follow.
constexpr uint32_t IR_SEMS = 9;
// Elem kind (reduce_math::Elem): bfloat16 0, float32 1, int32 2.
namespace elem_kind {
constexpr uint32_t BF16 = 0;
constexpr uint32_t F32 = 1;
constexpr uint32_t I32 = 2;
}  // namespace elem_kind

// --- scatter ----------------------------------------------------------------------------------------------------
// The kernels' compile-time layout (scatter_route::ct: these, then the index's, src's (x's for a number src) and x's
// accessor args; ct::half 0 reader, 1 writer, scatter_route::DM_ROUTERS the router kernel), common args
// (scatter_route::common_arg, every kernel the same list) and per-core args (scatter_route::core_arg) are in
// scatter_route_layout.hpp. Program semaphores 0 .. scatter_route::ROUTER_SEMS - 1; the barrier multicast's (Mcast
// "mcast", attached to the writer on NOC_1) follow.
// The scatter reader's common args end with one host-only word after the core_xy tail (no kernel reads it): 1 when
// the program has the router kernel (kernel_index::SC_ROUTER), so a cache hit knows its kernel count without
// re-planning.
namespace sc_reader_tail {
enum : uint32_t { HAS_ROUTER, COUNT };
}  // namespace sc_reader_tail

}  // namespace aten_scatter
