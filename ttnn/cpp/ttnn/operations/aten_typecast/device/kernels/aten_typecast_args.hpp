// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <cstdint>

// Circular buffers, kernel indices and argument slots of the aten_typecast kernels. The kernels and the program
// factory index every slot through these names.
//
//   * common runtime args: what every core shares (buffer addresses, the block geometry);
//   * per-core runtime args: the core's block count and its page walk (the work split, fixed by the cache key).
namespace aten_typecast {

// The generic op's ids, kept as they were.
namespace cb {
constexpr uint32_t INPUT_TILES = 0;   // holder(src) tiles read from x
constexpr uint32_t OUTPUT_TILES = 1;  // holder(dst) tiles packed for out
}  // namespace cb

// The descriptor pushes its kernels in this order; a kernel's index in the cached Program is its value here.
namespace kernel_index {
enum : uint32_t { READER, WRITER, COMPUTE, COUNT };
}  // namespace kernel_index

// The PageWalk words (aten_typecast_page_walk.hpp, PageWalk::NUM_ARGS), in the order the kernels read them.
namespace walk_word {
enum : uint32_t { SEG0_PAGE, SEG0_COUNT, SEG0_RUN_POS, SEG1_PAGE, SEG1_COUNT, SEG1_RUN_POS, COUNT };
}  // namespace walk_word

// Named compile-time args of the reader and the writer: the PageWalk's bank group and the pages it skips.
constexpr const char* WALK_GROUP_NAME = "walk_group";
constexpr const char* WALK_SKIP_NAME = "walk_skip";

// ---- reader ----
// Compile-time args; x's TensorAccessorArgs follow from COUNT.
namespace reader_ct {
enum : uint32_t { CB_INPUT, IN_PAGE_BYTES, COUNT };
}  // namespace reader_ct
// Common runtime args.
namespace reader_common {
enum : uint32_t { X_ADDR, BLOCK_TILES, CB_BLOCKS, READ_DEPTH, COUNT };
}  // namespace reader_common
// Per-core runtime args: the block count, then the walk words from WALK (walk_word order).
namespace reader_rt {
enum : uint32_t { NUM_BLOCKS, WALK, COUNT = WALK + walk_word::COUNT };
}  // namespace reader_rt

// ---- writer ----
// Compile-time args; out's TensorAccessorArgs follow from COUNT.
namespace writer_ct {
enum : uint32_t { CB_OUTPUT, OUT_PAGE_BYTES, COUNT };
}  // namespace writer_ct
namespace writer_common {
enum : uint32_t { OUT_ADDR, BLOCK_TILES, COUNT };
}  // namespace writer_common
namespace writer_rt {
enum : uint32_t { NUM_BLOCKS, WALK, COUNT = WALK + walk_word::COUNT };
}  // namespace writer_rt

// ---- compute ----
// Compile-time args. Every recipe id also arrives as a named compile-time arg "recipe_<name>".
namespace compute_ct {
enum : uint32_t { CB_INPUT, CB_OUTPUT, RECIPE, COUNT };
}  // namespace compute_ct
namespace compute_common {
enum : uint32_t { BLOCK_TILES, COUNT };
}  // namespace compute_common
namespace compute_rt {
enum : uint32_t { NUM_BLOCKS, COUNT };
}  // namespace compute_rt

// Recipe ids (the host's (src, dst) -> recipe table selects one; the kernel compares by the named args).
namespace recipe_id {
constexpr uint32_t COPY = 0;
constexpr uint32_t RNE_BF16 = 1;
constexpr uint32_t TRUNC = 2;
constexpr uint32_t I2F = 3;
constexpr uint32_t I2F_RNE_BF16 = 4;
constexpr uint32_t WRAP16 = 5;
constexpr uint32_t WRAP8 = 6;
constexpr uint32_t WRAPU8 = 7;
constexpr uint32_t TRUNC_WRAP16 = 8;
constexpr uint32_t TRUNC_WRAP8 = 9;
constexpr uint32_t TRUNC_WRAPU8 = 10;
constexpr uint32_t NONZERO_F = 11;
constexpr uint32_t NONZERO_I = 12;
constexpr uint32_t E4M3 = 13;
constexpr uint32_t I2F_E4M3 = 14;
constexpr uint32_t COUNT = 15;
}  // namespace recipe_id

}  // namespace aten_typecast
