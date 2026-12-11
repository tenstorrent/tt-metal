
// SPDX-FileCopyrightText: © 2024 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <cstdint>
#include <limits>
#include <string_view>

#include "ttnn/tensor/tensor.hpp"

namespace tt::tt_metal {
class Buffer;
class MeshTensor;
}  // namespace tt::tt_metal

namespace tt::tt_metal {

enum class ReduceOpMath { SUM, AVG, MAX, MIN, STD, VAR };

enum class ReduceOpDim { H, W, HW };

enum class ReduceOpParallelizationStrategy { MULTI_CORE_H, MULTI_CORE_W, MULTI_CORE_HW, SINGLE_CORE_HW };

}  // namespace tt::tt_metal

namespace ttnn::prim::qsr {

// Identity element for the given reduction math op: -inf for MAX, +inf for MIN, 0 otherwise.
inline float get_reduce_pad_value(tt::tt_metal::ReduceOpMath reduce_math) {
    using tt::tt_metal::ReduceOpMath;
    return reduce_math == ReduceOpMath::MAX   ? -std::numeric_limits<float>::infinity()
           : reduce_math == ReduceOpMath::MIN ? std::numeric_limits<float>::infinity()
                                              : 0.0f;
}

tt::tt_metal::ReduceOpParallelizationStrategy get_parallelization_strategy(
    const ttnn::Tensor& input_tensors, tt::tt_metal::ReduceOpDim reduce_dim);

// Returns true if a fused-negate H reduce path's CBs would fit in available L1.
// On Quasar the fused-negate compute kernel is unported (negative_tile stub) and removed, so this
// always returns false and callers fall back to external negation around a non-fused (regular)
// reduce.  Retained as the gate so MIN H-reduce keeps taking the external-negate path.
bool h_reduce_negate_fits_in_l1(
    const ttnn::Tensor& input_tensor, const std::optional<tt::tt_metal::CoreRangeSet>& sub_core_grids);

// Builds a tt::tt_metal::TensorSpec for a reduction-style op output, given the already
// shape-adjusted output shape and the dimension that was reduced.
//
// `output_layout` selects the physical layout of the result (TILE by default;
// pass ROW_MAJOR for the dense RM reduce paths).
//
// Handles all currently supported output memory layouts:
//   - INTERLEAVED: returns the basic spec.
//   - WIDTH/HEIGHT/BLOCK_SHARDED: delegates to the corresponding tt::tt_metal::TensorSpec
//     builder using the grid/orientation taken from `output_mem_config` if
//     available, otherwise falling back to `input_mem_config`.
//   - ND_SHARDED (TILE output only): copies the ND shard spec (from
//     `output_mem_config` or, as a fallback, `input_mem_config`) and sets the
//     shard shape entries for the reduced dim(s) to 1.
//
// `input_mem_config` is the memory config of the reduction's input tensor and
// is only consulted as a fallback when the output config omits a shard spec.
tt::tt_metal::TensorSpec build_reduce_output_tensor_spec(
    const tt::tt_metal::Shape& output_shape,
    tt::tt_metal::DataType output_dtype,
    const tt::tt_metal::MemoryConfig& output_mem_config,
    const tt::tt_metal::MemoryConfig& input_mem_config,
    tt::tt_metal::ReduceOpDim reduce_dim,
    tt::tt_metal::Layout output_layout = tt::tt_metal::Layout::TILE);

// Enforces the documented contract that, for reduction-style ops, any sharded
// participant (input or output) must live in L1.  Sharded layouts and DRAM
// buffers use disjoint coordinate spaces (worker cores vs DRAM bank cores), so
// silently borrowing a grid across buffer types — as the shard-spec fallback
// in `build_reduce_output_tensor_spec` would otherwise allow — produces an
// invalid spec.  Pass an `op_name` (e.g. "reduce", "Std/Var reduction") for a
// readable error message.
void validate_reduce_sharded_buffer_types(
    const tt::tt_metal::MemoryConfig& input_mem_config,
    const tt::tt_metal::MemoryConfig& output_mem_config,
    std::string_view op_name);

}  // namespace ttnn::prim::qsr
