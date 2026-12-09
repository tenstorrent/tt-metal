// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <cstdint>

// Circular buffers, kernel indices and argument slots of the aten_conv2d kernels, included by the kernels and the
// program factory. Compile-time knobs travel as named compile-time args (names unchanged from the generic op).
namespace aten_conv2d_args {

// Conv program CB ids: the generic op's, unchanged.
namespace cb {
constexpr uint32_t WINDOW_CACHE = 0;
constexpr uint32_t FILL_CONSTANTS = 1;
constexpr uint32_t IM2COL_ROWS = 2;
constexpr uint32_t IM2COL_TILES = 3;
constexpr uint32_t WEIGHT_TILES = 4;
constexpr uint32_t MATMUL_PARTIALS = 5;
constexpr uint32_t OUTPUT_ROWS = 6;
constexpr uint32_t WINDOW_STAGING = 7;
constexpr uint32_t INPUT_SHARD = 8;
constexpr uint32_t INPUT_TILES = 9;
constexpr uint32_t INPUT_ROWS = 10;
constexpr uint32_t PHASE_SCRATCH = 11;
constexpr uint32_t SPLIT_TOKEN = 12;
constexpr uint32_t PHASE_IN = 13;
constexpr uint32_t WL_TOKEN = 14;
constexpr uint32_t PHASE_OUT = 15;
constexpr uint32_t WINDOW_STAGE = 16;
constexpr uint32_t PHASE_RM = 17;
constexpr uint32_t PHASE_G = 18;
constexpr uint32_t PHASE_TOK_C = 19;
constexpr uint32_t PHASE_TOK_W = 20;
constexpr uint32_t PHASE_GO = 21;
constexpr uint32_t COUNT = 22;  // highest id + 1 (checked against hal::get_num_dataflow_buffers())
}  // namespace cb

// Weight preparation CB ids (passed to the kernel as the named args cb_stage / cb_out, as before).
namespace prep_cb {
constexpr uint32_t STAGE = 0;
constexpr uint32_t OUT = 1;
}  // namespace prep_cb

// l1_alias: a phase CB with its own allocation.
constexpr uint32_t ALIAS_NONE = 0xFFFFFFFFu;
// Reader / writer sentinel: the core holds no activation shard.
constexpr uint32_t NO_SHARD = 0xFFFFFFFFu;

// Kernel order in the conv program descriptor (and the cached Program).
namespace kernel_index {
enum : uint32_t { READER, WRITER, COMPUTE, COUNT };
}  // namespace kernel_index

// Kernel order in the weight preparation program.
namespace prep_kernel_index {
enum : uint32_t { MAIN, COUNT };
}  // namespace prep_kernel_index

// Common runtime args of the reader and the writer (one list each, the same layout): every buffer address (the values
// conv2d_nhwc_common.hpp ADDR_* names, kept equal), then the per-core values the Python gave every core alike.
namespace common_arg {
enum : uint32_t {
    ADDR_IN,        // the NHWC input scratch (xs)
    ADDR_WEIGHT,    // the prepared weight
    ADDR_BIAS,      // torch's [O] bias (0: none)
    ADDR_OUT,       // the NHWC output scratch (ys)
    ADDR_NCHW_X,    // torch's x
    ADDR_NCHW_OUT,  // torch's output
    CORE_COUNT,     // len(assignment)
    MASTER_X,       // the grid-barrier core, virtual NoC x
    MASTER_Y,       // ... and y
    COUNT
};
}  // namespace common_arg

// Reader per-core runtime args (the weight multicast's args follow, at its weight_mcast_rt_offset).
namespace reader_rt {
enum : uint32_t { FIRST_UNIT, NUM_UNITS, OWN_SHARD_ROW, OWN_SLICE, CORE_INDEX, COUNT };
}  // namespace reader_rt

// Writer per-core runtime args; with fill_share the shared-fill tail starts at COUNT (named CT arg share_rt_base):
// its band, then the virtual NoC (x, y) of each of the num_n_blocks group members.
namespace writer_rt {
enum : uint32_t { FIRST_UNIT, NUM_UNITS, OWN_SHARD_ROW, OWN_SLICE, WL_INJECTOR, CORE_INDEX, COUNT };
}  // namespace writer_rt

// Compute per-core runtime args.
namespace compute_rt {
enum : uint32_t { NUM_UNITS, FIRST_UNIT, CORE_INDEX, COUNT };
}  // namespace compute_rt

// Compute common runtime args.
namespace compute_common {
enum : uint32_t { CORE_COUNT, COUNT };
}  // namespace compute_common

// Reader / writer compile-time args: TensorAccessorArgs blocks only, in this order (an absent tensor appends the
// interleaved placeholder). Reader: xs, weight, bias, x, ys. Writer: ys, xs, weight, output.

// Weight preparation kernel: common args, then per-core args. Compile-time: src accessor, dst accessor.
namespace prep_common {
enum : uint32_t { SRC_ADDR, DST_ADDR, COUNT };
}  // namespace prep_common
namespace prep_rt {
enum : uint32_t { FIRST_UNIT, NUM_UNITS, COUNT };
}  // namespace prep_rt

}  // namespace aten_conv2d_args
