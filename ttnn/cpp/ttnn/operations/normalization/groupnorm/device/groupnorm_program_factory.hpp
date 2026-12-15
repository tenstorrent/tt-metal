// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <cstdint>
#include <optional>

#include <tt-metalium/workload/run_args/program_run_args.hpp>

#include "ttnn/device_operation.hpp"
#include "ttnn/distributed/types.hpp"
#include "ttnn/metal_v2_artifacts.hpp"
#include "groupnorm_v2_device_operation_types.hpp"
#include "groupnorm_planner.hpp"

namespace ttnn::operations::normalization::group_norm {

// The plan's L1 budget (attrs.l1_budget): the free L1 below every live L1 buffer, measured by the entry before the prim
// allocates the output. A caller's output_tensor is already live, so it is inside the scan
// (PlanInputs::output_allocated).
uint64_t l1_budget_before_output(const Tensor& input);

// The plan inputs of a call (tensor geometry, formats, attributes, the entry's L1 budget). Shared by
// compute_program_hash, validation and create_program_artifacts.
planner::PlanInputs plan_inputs(const GroupNormParams& attrs, const GroupNormInputs& t);

// One program for every variant (interleaved DRAM / L1, block / height sharded, TILE / RM).
//   create_program_artifacts   cache miss: looks the plan up (solve_plan), builds the work list, dataflow buffers,
//                              kernels, the gather semaphore and the stats Mcast. The shard-backed input / output
//                              buffers borrow the call's tensors, so a hit needs no buffer re-pointing.
//   override_runtime_arguments cache hit: sharded, the call's tensors (all of them: the custom path does not refresh
//                              bindings) and eps_bits; interleaved, every kernel's address arguments and compute's
//                              eps_bits. The key pins every other argument.
struct GroupNormProgramFactory {
    static ttnn::device_operation::ProgramArtifacts create_program_artifacts(
        const GroupNormParams& attrs, const GroupNormInputs& t, Tensor& output);

    static tt::tt_metal::ProgramRunArgs override_runtime_arguments(
        const GroupNormParams& attrs,
        const GroupNormInputs& t,
        Tensor& output,
        const std::optional<ttnn::MeshCoordinate>& mesh_dispatch_coordinate = std::nullopt);
};

}  // namespace ttnn::operations::normalization::group_norm
