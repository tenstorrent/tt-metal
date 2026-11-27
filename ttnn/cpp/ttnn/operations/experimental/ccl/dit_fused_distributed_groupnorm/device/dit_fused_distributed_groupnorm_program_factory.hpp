// SPDX-FileCopyrightText: 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <cstdint>
#include <vector>

#include <tt-metalium/workload/run_args/program_run_args.hpp>

#include "ttnn/device_operation.hpp"
#include "ttnn/distributed/types.hpp"
#include "ttnn/metal_v2_artifacts.hpp"
#include "ttnn/operation.hpp"
#include "dit_fused_distributed_groupnorm_device_operation_types.hpp"

namespace ttnn::experimental::prim {

// The reduction grid is num_virtual_cols group columns of num_virtual_rows
// cores each, laid out as (num_virtual_cols * col_replication) x
// num_actual_rows cores. It depends on the input only through the channel count
// and, for inputs with fewer tile rows than the grid has rows, the tile row
// count.
struct DitFusedDistributedGroupnormGrid {
    uint32_t num_virtual_cols = 1;
    uint32_t num_virtual_rows = 1;
    uint32_t num_actual_rows = 1;
    uint32_t col_replication = 1;
};

DitFusedDistributedGroupnormGrid gn_choose_grid(const DitFusedDistributedGroupnormParams& args, const Tensor& input);

// One program per range at ring_size == 1; one per coordinate otherwise. A cache hit rebinds the tensors and the
// caller's GlobalSemaphores and rewrites the args that depend on the input's spatial size; every other value is in
// the program hash.
struct DitFusedDistributedGroupnormMeshWorkloadFactory {
    static ttnn::device_operation::MeshWorkloadArtifacts create_mesh_workload_artifacts(
        const DitFusedDistributedGroupnormParams& operation_attributes,
        const DitFusedDistributedGroupnormInputs& tensor_args,
        std::vector<Tensor>& tensor_return_value,
        const ttnn::MeshCoordinateRangeSet& tensor_coords);

    static tt::tt_metal::ProgramRunArgs override_runtime_arguments(
        const DitFusedDistributedGroupnormParams& operation_attributes,
        const DitFusedDistributedGroupnormInputs& tensor_args,
        std::vector<Tensor>& tensor_return_value,
        const ttnn::MeshCoordinateRange& range);
};

}  // namespace ttnn::experimental::prim
