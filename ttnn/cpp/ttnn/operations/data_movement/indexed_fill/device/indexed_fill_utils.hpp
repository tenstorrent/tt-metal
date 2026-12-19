// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <optional>

#include <tt-metalium/vocabulary/core_coord.hpp>

#include "ttnn/tensor/tensor.hpp"
#include "ttnn/tensor/types.hpp"

namespace tt::tt_metal {
class MetalDeviceProperties;
}  // namespace tt::tt_metal

namespace ttnn::operations::data_movement::indexed_fill {

// Byte alignment of the ROW_MAJOR data DFB slots on the native and shard-local paths. The reader kernel's
// shard_page_stride compile-time arg (indexed_fill_reader.cpp) is derived from it, so they cannot drift apart.
inline constexpr uint32_t ROW_MAJOR_DFB_SLOT_ALIGNMENT = 32;

// Bytes in one row of `tensor_spec`'s padded shape, for a ROW_MAJOR tensor.
uint32_t row_major_row_bytes(const tt::tt_metal::TensorSpec& tensor_spec);

// Returns true if the program factory should pick the native CB-aliased fast path:
//   * input_a, batch_id and output are all L1
//   * input_a and output are HEIGHT_SHARDED with matching grid + matching shard shape
//   * input_a and output shard orientation is ROW_MAJOR (matches the row-major worker
//     enumeration the program factory uses to assign `my_batch_id = i` to each core)
//   * the shard grid covers exactly B = input_a.padded_shape()[0] cores (one batch per core)
//   * input_a sharding is even (no leftover row/col)
//   * for ROW_MAJOR: packed_shard_rows_readable() holds for input_a's shard rows
//
// `input_b` is allowed to be in DRAM or interleaved; it does not need to match the shard
// geometry of input_a. Applies to both ROW_MAJOR and TILE layouts (of the tensor data itself;
// unrelated to the shard orientation requirement above).
bool is_native_indexed_fill_sharding(
    const tt::tt_metal::TensorSpec& input_a_spec,
    const tt::tt_metal::TensorSpec& input_b_spec,
    const tt::tt_metal::TensorSpec& batch_id_spec,
    const tt::tt_metal::MemoryConfig& output_memory_config,
    const tt::tt_metal::MetalDeviceProperties& device_properties);

// Worker-grid selection priority:
//   1. explicit output shard grid (memory_config has a shard_spec) -> that grid
//   2. any sharded input (input_a > input_b > batch_id)            -> that input's shard grid
//   3. all worker cores of the device's first sub-device (default fallback)
tt::tt_metal::CoreRangeSet get_indexed_fill_worker_grid(
    const Tensor& input_tensor_a,
    const Tensor& input_tensor_b,
    const Tensor& batch_id,
    const std::optional<tt::tt_metal::MemoryConfig>& memory_config);

// Returns true if the program factory should use the "shard-local" path for WIDTH_SHARDED or
// BLOCK_SHARDED input_a.  Conditions:
//   * input_a is WIDTH_SHARDED or BLOCK_SHARDED, L1
//   * output  is the same sharding layout, L1, with the same shard grid and shard shape
//   * input_a and output shard orientation is ROW_MAJOR (matches the row-major core
//     enumeration the program factory uses to derive per-core shard/column indices)
//   * input_a sharding is even (no leftover row/col)
//   * for BLOCK_SHARDED: the shard grid is a full rectangle (matches corerange_to_cores'
//     row-major enumeration) and B (input_a.padded_shape()[0]) is divisible by the grid's
//     row count n_y
//   * for BLOCK_SHARDED: the shard grid has exactly one row per shard row of input_a
//   * input_b is either (a) WIDTH_SHARDED with the same grid, shard width, and ROW_MAJOR
//     orientation as input_a (shard height may differ, since input_b has `b` batches, not
//     `B`), or (b) INTERLEAVED
//   * for ROW_MAJOR: packed_shard_rows_readable() holds for input_a's shard rows
bool is_shard_local_indexed_fill(
    const tt::tt_metal::TensorSpec& input_a_spec,
    const tt::tt_metal::TensorSpec& input_b_spec,
    const tt::tt_metal::MemoryConfig& output_memory_config,
    const tt::tt_metal::MetalDeviceProperties& device_properties);

// Bytes in one shard row of a ROW_MAJOR sharded input_a.
uint32_t row_major_shard_row_bytes(const tt::tt_metal::TensorSpec& input_a_spec);

// The native and shard-local paths borrow the data DFB from the output, whose shard stores ROW_MAJOR
// rows packed, and read straight into it. True if rows of `row_bytes` allow that: each row starts on
// the L1 alignment, and on the DRAM alignment too when input_b is in DRAM.
bool packed_shard_rows_readable(
    uint32_t row_bytes,
    const tt::tt_metal::TensorSpec& input_b_spec,
    const tt::tt_metal::MetalDeviceProperties& device_properties);

// The two halves of packed_shard_rows_readable(), for validation messages.
bool packed_rows_l1_aligned(uint32_t row_bytes, const tt::tt_metal::MetalDeviceProperties& device_properties);
bool packed_rows_dram_readable(
    uint32_t row_bytes,
    const tt::tt_metal::TensorSpec& input_b_spec,
    const tt::tt_metal::MetalDeviceProperties& device_properties);

// True iff the tensor is sharded and the shard shape does not evenly divide the padded shape.
bool is_uneven(const tt::tt_metal::TensorSpec& t);

// Scale the input shard spec from `from_shape` to `to_shape`.
// `is_tile` controls the minimum shard dimension: TILE_{HEIGHT,WIDTH} for TILE layout, 1 for ROW_MAJOR.
tt::tt_metal::ShardSpec adjust_to_shape(
    const tt::tt_metal::ShardSpec& shard_spec,
    const ttnn::Shape& from_shape,
    const ttnn::Shape& to_shape,
    bool is_tile);

// Synthesize a populated-shard output ShardSpec for specless sharded indexed_fill outputs.
tt::tt_metal::ShardSpec generate_output_shard_spec(
    const Tensor& input_tensor,
    const ttnn::Shape& padded_out_shape,
    tt::tt_metal::TensorMemoryLayout memory_layout,
    tt::tt_metal::BufferType buffer_type,
    bool is_tile = true);

// Fills a specless sharded output MemoryConfig via adjust_to_shape (sharded input) or generate_output_shard_spec.
tt::tt_metal::MemoryConfig resolve_output_memory_config(
    const Tensor& input_tensor_a,
    const ttnn::Shape& padded_out_shape,
    const tt::tt_metal::MemoryConfig& output_mem_config);

}  // namespace ttnn::operations::data_movement::indexed_fill
