// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <optional>

#include <tt-metalium/program.hpp>
#include <tt-metalium/program_descriptors.hpp>

#include "ttnn/distributed/types.hpp"
#include "aten_sort_device_operation_types.hpp"

namespace ttnn::operations::aten_sort {

// One factory for every regime: create_descriptor looks the plan up (aten_sort_planner.hpp, solve_plan, by
// const&) and builds the regime's descriptor (short regimes / long_merge_split, long_line_sort, long_line_topk,
// dense_row). Every program holds kernels in aten_sort::kernel order (kernels/aten_sort_args.hpp).
// override_runtime_arguments looks the same plan up (memoized, no solve on a hit) to know the regime and writes
// only the common address slots (x, values, indices) of the regime's kernels; every per-core slot is pinned by the
// key (shapes, dim, k, order, dtype, memory config).
struct AtenSortProgramFactory {
    static tt::tt_metal::ProgramDescriptor create_descriptor(
        const AtenSortParams& attrs, const AtenSortInputs& tensors, AtenSortOutputs& outputs);

    static void override_runtime_arguments(
        tt::tt_metal::Program& program,
        const AtenSortParams& attrs,
        const AtenSortInputs& tensors,
        AtenSortOutputs& outputs,
        const std::optional<ttnn::MeshCoordinate>& mesh_dispatch_coordinate = std::nullopt);
};

}  // namespace ttnn::operations::aten_sort
