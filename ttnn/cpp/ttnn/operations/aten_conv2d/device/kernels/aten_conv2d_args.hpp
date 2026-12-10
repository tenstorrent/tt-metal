// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <cstdint>

// Circular buffers, kernel indices and argument slots of the aten_conv2d programs. The kernels and the program
// factory both index every slot through these names.
//
// Two programs:
//   * the convolution (reader / writer / compute: conv2d_nhwc_{reader,writer,compute}.cpp): the NCHW entry
//     (aten_conv2d, nchw = 1) in three phases separated by grid barriers, or the NHWC entry (aten_conv2d_nhwc,
//     nchw = 0) on the caller's NHWC tensors, the core alone (ADDR_IN / ADDR_OUT its input / output, ys_offset 0);
//   * the weight preparation (one data-movement kernel: aten_conv2d_prepare_weight.cpp).
// The block2d kernels (conv2d_nhwc_b2d_*.cpp) serve BLOCK_SHARDED inputs only, which the ATen entry never builds.
namespace aten_conv2d {

// ---- convolution program ---------------------------------------------------------------------------------------

// Circular-buffer ids: the generic op's values, unchanged (CB_* of the Python descriptor builder).
namespace cb {
constexpr uint32_t WINDOW_CACHE = 0;     // reader-private / tfw window pages
constexpr uint32_t FILL_CONSTANTS = 1;   // zero row + bias ones panel (+ NCHW bias rows)
constexpr uint32_t IM2COL_ROWS = 2;      // reader -> compute RM panels (gather path)
constexpr uint32_t IM2COL_TILES = 3;     // tilized A K-block
constexpr uint32_t WEIGHT_TILES = 4;     // weight K-blocks (+ aliased phase CBs)
constexpr uint32_t MATMUL_PARTIALS = 5;  // spill / reload
constexpr uint32_t OUTPUT_ROWS = 6;      // compute -> writer
constexpr uint32_t WINDOW_STAGING = 7;   // RM DRAM staging (not built on the NCHW entry)
constexpr uint32_t INPUT_SHARD = 8;      // sharded input (not built on the NCHW entry)
constexpr uint32_t INPUT_TILES = 9;      // writer -> compute window-fill tiles
constexpr uint32_t INPUT_ROWS = 10;      // compute -> reader untilized rows / uiw token
constexpr uint32_t PHASE_SCRATCH = 11;   // grid-barrier poll words
constexpr uint32_t SPLIT_TOKEN = 12;     // first-fill split tokens
constexpr uint32_t PHASE_IN = 13;        // phase A / C input ring
constexpr uint32_t WL_TOKEN = 14;        // writer -> reader weight-step tokens
constexpr uint32_t PHASE_OUT = 15;       // phase A / C output ring
constexpr uint32_t WINDOW_STAGE = 16;    // progressive-fill stage tokens
constexpr uint32_t PHASE_RM = 17;        // phase row-major block
constexpr uint32_t PHASE_G = 18;         // phase A tilize -> transpose
constexpr uint32_t PHASE_TOK_C = 19;     // reader -> compute unit tokens
constexpr uint32_t PHASE_TOK_W = 20;     // reader -> writer unit tokens
constexpr uint32_t PHASE_GO = 21;        // writer -> reader l1_alias go token
constexpr uint32_t MAX_ID = PHASE_GO;    // checked against hal::get_num_dataflow_buffers()
}  // namespace cb

// Kernel order in ProgramDescriptor::kernels (= the kernel handle in the cached Program).
namespace kernel {
enum : uint32_t { READER, WRITER, COMPUTE, COUNT };
}  // namespace kernel

// Common runtime args of the reader and the writer (one layout for both, the same values): every buffer address
// (formerly conv2d_nhwc_common.hpp ADDR_*), then the per-core values the Python gave every core alike.
//   ADDR_IN     the NHWC input scratch xs (= the scratch tensor's base)
//   ADDR_OUT    the NHWC output scratch ys: the scratch tensor's base; the kernels add the named compile-time arg
//               ys_offset (ys's byte offset inside the scratch tensor, plan-fixed) to it
//   ADDR_BIAS   torch's [O] bias, 0 when absent; ADDR_NCHW_X / ADDR_NCHW_OUT torch's x / output
//   NUM_CORES   cores of the assignment (the first slot past the addresses); MASTER_X / MASTER_Y the grid-barrier
//               core's virtual NoC coordinates
namespace common_arg {
enum : uint32_t {
    ADDR_IN,
    ADDR_WEIGHT,
    ADDR_BIAS,
    ADDR_OUT,
    ADDR_NCHW_X,
    ADDR_NCHW_OUT,
    NUM_CORES,
    MASTER_X,
    MASTER_Y,
    COUNT
};
}  // namespace common_arg

// Reader per-core runtime args (the weight multicast's args are appended after COUNT by Mcast::attach).
namespace reader_rt {
enum : uint32_t { FIRST_UNIT, NUM_UNITS, OWN_SHARD_ROW, OWN_SLICE, CORE_INDEX, COUNT };
}  // namespace reader_rt

// Writer per-core runtime args; with fill_share the group tail starts at COUNT (named CT arg share_rt_base):
// the core's band index, then (x, y) virtual NoC coordinates of every group member.
namespace writer_rt {
enum : uint32_t { FIRST_UNIT, NUM_UNITS, OWN_SHARD_ROW, OWN_SLICE, WL_INJECTOR, CORE_INDEX, COUNT };
}  // namespace writer_rt

// Compute per-core runtime args and its common args.
namespace compute_rt {
enum : uint32_t { NUM_UNITS, FIRST_UNIT, CORE_INDEX, COUNT };
}  // namespace compute_rt
namespace compute_common_arg {
enum : uint32_t { NUM_CORES, COUNT };
}  // namespace compute_common_arg

// Sentinels shared by host and kernels.
constexpr uint32_t NO_SHARD = 0xFFFFFFFFu;    // OWN_SHARD_ROW / OWN_SLICE: no activation shard on this core
constexpr uint32_t ALIAS_NONE = 0xFFFFFFFFu;  // alias_off_*: the phase CB has its own allocation

// Compile-time args: the convolution kernels take named compile-time args (the Python's `common` dict, same names,
// same values) plus positional TensorAccessorArgs tails:
//   reader: in (xs), weight, bias (placeholder when absent), x, ys
//   writer: out (ys), in (xs), weight, nchw output
//   compute: none positional

// ---- weight preparation program ---------------------------------------------------------------------------------

namespace prep_cb {
constexpr uint32_t STAGE = 0;  // staged source data
constexpr uint32_t OUT = 1;    // output tiles of one tap batch
}  // namespace prep_cb

namespace prep_kernel {
enum : uint32_t { PREPARE, COUNT };
}  // namespace prep_kernel

// Common runtime args (the source weight and the prepared output) and per-core args (its unit range).
namespace prep_common_arg {
enum : uint32_t { SRC_ADDR, DST_ADDR, COUNT };
}  // namespace prep_common_arg
namespace prep_rt {
enum : uint32_t { FIRST_UNIT, NUM_UNITS, COUNT };
}  // namespace prep_rt
// Positional compile-time args: TensorAccessorArgs of the source weight, then of the prepared output; the rest are
// named (src_2d, elem_bytes, ..., cb_stage, cb_out), as the Python passed them.

}  // namespace aten_conv2d
