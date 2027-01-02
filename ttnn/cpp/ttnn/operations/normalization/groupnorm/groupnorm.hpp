// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <optional>

#include "device/groupnorm_v2_device_operation_types.hpp"
#include "ttnn/operations/core/compute_kernel/compute_kernel_config.hpp"
#include "ttnn/tensor/tensor.hpp"
#include "ttnn/types.hpp"

namespace ttnn {

// GroupNorm over an (N, 1, HW, C) channels-last activation.
//
//   input_tensor           bfloat16 / float32 / bfloat8_b, TILE or ROW_MAJOR; DRAM or L1 interleaved, or L1 block /
//                          height sharded
//   num_groups             >= 1, divides C
//   epsilon                any value, as native (0 gives inf / NaN on a zero-variance group, as torch)
//   weight, bias           optional (1, 1, 1, C), sharing dtype and layout. Native's packed ROW_MAJOR (1, 1, K, 32)
//                          (create_group_norm_weight_bias_rm, with exact K for the channel / shard layout) is
//                          unpacked the way native read it; deprecated, warns once
//   memory_config          interleaved input: DRAM or L1 interleaved, or a sharded config the result is moved to;
//                          nullopt = the input's own (as native). Sharded input: nullopt, the input's own config,
//                          or one placing every shard on the same core (same buffer type, memory layout, shard
//                          shape and core order, e.g. the other orientation on a one-row height-sharded grid);
//                          ignored when in place (the output is the input)
//   inplace                true: sharded input only, the result overwrites the input's shard and the input is
//                          returned. false: out of place. nullopt: out of place, as native's C++ default; where the
//                          op could run in place (default_in_place) it warns once that this default will change to
//                          in place. Python's explicit None means the same; leaving inplace out in Python runs
//                          python_group_norm instead
//   compute_kernel_config  accepted and not used: the kernels need fp32 Dest accumulation and pick their own math
//                          fidelity; warns once per process
//   mean, rstd             optional preallocated interleaved TILE [1, 1, N, num_groups] tensors in the input's dtype
//                          (bfloat16 / float32; refused for bfloat8_b or zero-volume inputs). Distinct from each
//                          other and all other operands; sharded inputs run through the DRAM interleaved fallback
//   output_tensor          preallocated output matching the spec the op would allocate (not the input)
//
// The parameter positions are the native op's, so positional C++ callers written against it keep their meaning.
// Deprecated (warn once per process each, removal tracked by #69654):
//   input_mask, negative_mask, core_grid, num_out_blocks, use_welford  ignored
//   dtype                  must equal the input's dtype, as on the native op (the output always has it)
//   output_layout          the result's layout, via ttnn::to_layout when it differs from the op's own; nullopt =
//                          the input's (as native)
//
// Refusals: std::invalid_argument (ValueError) for structural errors; UnsupportedAxisValue / ExcludedCell /
// PlanNotImplemented (NotImplementedError) for inputs outside the support contract or with no plan that fits.
Tensor group_norm(
    const Tensor& input_tensor,
    int num_groups,
    float epsilon = 1e-12,
    const std::optional<Tensor>& input_mask = std::nullopt,
    const std::optional<Tensor>& weight = std::nullopt,
    const std::optional<Tensor>& bias = std::nullopt,
    const std::optional<MemoryConfig>& memory_config = std::nullopt,
    std::optional<DataType> dtype = std::nullopt,
    std::optional<CoreGrid> core_grid = std::nullopt,
    std::optional<bool> inplace = std::nullopt,
    std::optional<Layout> output_layout = std::nullopt,
    std::optional<int> num_out_blocks = std::nullopt,
    std::optional<DeviceComputeKernelConfig> compute_kernel_config = std::nullopt,
    const std::optional<Tensor>& negative_mask = std::nullopt,
    bool use_welford = false,
    const std::optional<Tensor>& mean = std::nullopt,
    const std::optional<Tensor>& rstd = std::nullopt,
    const std::optional<Tensor>& output_tensor = std::nullopt);

}  // namespace ttnn

namespace ttnn::operations::normalization::group_norm {

// Forgets which once-per-process deprecation warnings group_norm already logged, so a test sees them fire again.
void reset_deprecation_warnings();

// Where an unset inplace prefers in place: a sharded input with no preallocated output and no layout change. Native's
// Python default (true) ran in place on exactly these inputs wherever it ran at all.
bool default_in_place(const Tensor& input, bool has_output_tensor, std::optional<Layout> output_layout);

// ttnn.group_norm with inplace left out in Python: ttnn::group_norm, except that inplace=nullopt runs in place where
// default_in_place says so, as native's Python default (true) did, and out of place where that default refused
// (interleaved or TILE input, output_tensor, a layout change).
Tensor python_group_norm(
    const Tensor& input_tensor,
    int num_groups,
    float epsilon,
    const std::optional<Tensor>& input_mask,
    const std::optional<Tensor>& weight,
    const std::optional<Tensor>& bias,
    const std::optional<MemoryConfig>& memory_config,
    std::optional<DataType> dtype,
    std::optional<CoreGrid> core_grid,
    std::optional<bool> inplace,
    std::optional<Layout> output_layout,
    std::optional<int> num_out_blocks,
    std::optional<DeviceComputeKernelConfig> compute_kernel_config,
    const std::optional<Tensor>& negative_mask,
    bool use_welford,
    const std::optional<Tensor>& mean,
    const std::optional<Tensor>& rstd,
    const std::optional<Tensor>& output_tensor);

// What ttnn::group_norm launches for plain weight / bias, with native's output memory default (the input's own)
// applied. group_norm_plan resolves through it too, so a plan describes the call that runs.
// Sharded inputs the sharded kernels cannot run while the interleaved op can: ttnn::group_norm runs them on a DRAM
// interleaved copy of the input and moves the result to the input's placement (in place: into the input's buffer).
enum class ShardedFallback {
    PaddedSticks,  // rm_shard_sticks_padded: ROW_MAJOR shard sticks stored padded to the L1 alignment
    GroupLanes,    // planner::sharded_lanes_exceed: more than 32 groups in one statistic unit
    SubTileShard,  // rm_shard_under_one_tile: a ROW_MAJOR shard smaller than one 32x32 tile
    Stats,         // mean / rstd requested: only the interleaved kernels export them
};

struct ResolvedCall {
    GroupNormParams params;  // support-checked, l1_budget measured; with sharded_fallback, the interleaved run's
    // Set when an L1 interleaved output has no plan that fits beside it (native's default; a requested one only when
    // a DRAM output plans): the op writes DRAM and the result moves here.
    std::optional<MemoryConfig> move_output_to;
    std::optional<ShardedFallback> sharded_fallback;
};
ResolvedCall resolve_call(
    const Tensor& input,
    int num_groups,
    float epsilon,
    const std::optional<Tensor>& weight,
    const std::optional<Tensor>& bias,
    bool in_place,
    const std::optional<MemoryConfig>& memory_config,
    const std::optional<Tensor>& output_tensor,
    const std::optional<Tensor>& mean = std::nullopt,
    const std::optional<Tensor>& rstd = std::nullopt);

}  // namespace ttnn::operations::normalization::group_norm
