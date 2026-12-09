// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <cstdint>
#include <optional>

#include <tt-metalium/program.hpp>
#include <tt-metalium/program_descriptors.hpp>

#include "ttnn/distributed/types.hpp"
#include "aten_where_device_operation_types.hpp"
#include "aten_where_planner.hpp"

namespace ttnn::operations::aten_where {

// The ttnn dtype holding a result dtype (HOLDER: bool -> BFLOAT16).
tt::tt_metal::DataType holder_dtype(ResultDtype result);

// Compute path and DEST width from the cond and value holders (_compute_path): {PATH_*, fp32_dest_acc_en}.
struct ComputePath {
    uint32_t path = 0;
    bool fp32_dest_acc_en = false;
};
ComputePath compute_path(tt::tt_metal::DataType cond_dtype, tt::tt_metal::DataType value_holder);

// The plan inputs of a call (shapes, kinds, page sizes, DRAM placement, grid, device id): the key's and the
// factory's one entry to the planner.
planner::PlanInputs plan_inputs(const AtenWhereParams& attrs, const AtenWhereInputs& t);

// Single program for every branch; kernels in kernel_index order (READER, WRITER, COMPUTE).
struct AtenWhereProgramFactory {
    static tt::tt_metal::ProgramDescriptor create_descriptor(
        const AtenWhereParams& attrs, const AtenWhereInputs& t, Tensor& output);

    // Rewrites the reader's per-core COND/A/B_ADDR slots, the writer's common addresses and the compute
    // common WORD_A / WORD_B (left out of the key); skips writing when they equal the last hit's.
    static void override_runtime_arguments(
        tt::tt_metal::Program& program,
        const AtenWhereParams& attrs,
        const AtenWhereInputs& t,
        Tensor& output,
        const std::optional<ttnn::MeshCoordinate>& mesh_dispatch_coordinate = std::nullopt);
};

}  // namespace ttnn::operations::aten_where
