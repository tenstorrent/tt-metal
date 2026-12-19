// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0

#include "groupnorm_program_factory.hpp"

#include <tt-metalium/memory/tensor/tensor_types.hpp>

#include "ttnn/tensor/tensor_utils.hpp"

namespace ttnn::operations::normalization::group_norm {

using namespace tt::tt_metal;

uint64_t l1_budget_before_output(const Tensor& input) { return planner::l1_cb_budget(input.device(), nullptr); }

planner::PlanInputs plan_inputs(const GroupNormParams& attrs, const GroupNormInputs& t) {
    const Tensor& input = t.input;
    const auto& shape = input.logical_shape();
    auto* device = input.device();
    const CoreCoord grid = device->compute_with_storage_grid_size();
    planner::PlanInputs in{
        .N = static_cast<uint32_t>(shape[0]),
        .HW = static_cast<uint32_t>(shape[2]),
        .C = static_cast<uint32_t>(shape[3]),
        .G = attrs.num_groups,
        .is_rm = input.layout() == Layout::ROW_MAJOR,
        .has_gamma = t.gamma.has_value() || t.beta.has_value(),
        .has_beta = t.beta.has_value(),
        .gamma_one = !t.gamma.has_value() && t.beta.has_value(),
        .in_place = attrs.in_place,
        .out_l1 = attrs.out_l1,
        .output_allocated = attrs.output_supplied,
        .fmt = planner::formats_of(input, t.gamma, t.beta),
        .grid_x = static_cast<uint32_t>(grid.x),
        .grid_y = static_cast<uint32_t>(grid.y),
        .l1_budget = attrs.l1_budget,
        .l1_num_banks = attrs.out_l1 ? static_cast<uint32_t>(device->allocator()->get_num_banks(BufferType::L1)) : 0u,
        .l1_alignment = attrs.out_l1 ? device->allocator()->get_alignment(BufferType::L1) : 0u,
    };
    const auto& mc = input.memory_config();
    if (input.is_sharded() && mc.shard_spec().has_value()) {
        const auto& spec = *mc.shard_spec();
        const CoreRange bbox = spec.grid.bounding_box();
        in.sharded = true;
        in.height_sharded = mc.memory_layout() == TensorMemoryLayout::HEIGHT_SHARDED;
        in.col_major = spec.orientation == ShardOrientation::COL_MAJOR;
        in.shard_in_l1 = mc.buffer_type() == BufferType::L1;
        in.shard_h = spec.shape[0];
        in.shard_w = spec.shape[1];
        in.shard_x0 = static_cast<uint32_t>(bbox.start_coord.x);
        in.shard_y0 = static_cast<uint32_t>(bbox.start_coord.y);
        in.shard_bw = static_cast<uint32_t>(bbox.end_coord.x - bbox.start_coord.x + 1);
        in.shard_bh = static_cast<uint32_t>(bbox.end_coord.y - bbox.start_coord.y + 1);
        in.shard_num_cores = static_cast<uint32_t>(spec.grid.num_cores());
    }
    return in;
}

// The planned op's kernels are not in the tree yet: TTNN_GROUP_NORM_IMPL=new reaches this factory and stops here.
ttnn::device_operation::ProgramArtifacts GroupNormProgramFactory::create_program_artifacts(
    const GroupNormParams&, const GroupNormInputs&, Tensor&) {
    TT_THROW("group_norm: the planned op's kernels land in a later change; unset TTNN_GROUP_NORM_IMPL");
}

ProgramRunArgs GroupNormProgramFactory::override_runtime_arguments(
    const GroupNormParams&, const GroupNormInputs&, Tensor&, const std::optional<ttnn::MeshCoordinate>&) {
    TT_THROW("group_norm: the planned op's kernels land in a later change; unset TTNN_GROUP_NORM_IMPL");
}

}  // namespace ttnn::operations::normalization::group_norm
