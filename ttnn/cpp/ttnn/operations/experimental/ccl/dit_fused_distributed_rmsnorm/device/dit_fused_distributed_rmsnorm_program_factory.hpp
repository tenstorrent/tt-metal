// SPDX-FileCopyrightText: 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <cstdint>
#include <optional>
#include <vector>

#include <tt-metalium/workload/run_args/program_run_args.hpp>

#include "ttnn/device_operation.hpp"
#include "ttnn/distributed/types.hpp"
#include "ttnn/metal_v2_artifacts.hpp"
#include "ttnn/operation.hpp"
#include "dit_fused_distributed_rmsnorm_device_operation_types.hpp"

namespace ttnn::experimental::prim {

// One program per range on the local path (ring_size == 1 or per_head_norm); one per coordinate on the all-gather
// path, whose programs differ in the device index, the fabric routes and which fabric sides the chip has.
struct DitFusedDistributedRmsnormMeshWorkloadFactory {
    static ttnn::device_operation::MeshWorkloadArtifacts create_mesh_workload_artifacts(
        const DitFusedDistributedRmsnormParams& operation_attributes,
        const DitFusedDistributedRmsnormInputs& tensor_args,
        std::vector<Tensor>& tensor_return_value,
        const ttnn::MeshCoordinateRangeSet& tensor_coords);

    // Re-applies the live tile-row count, which DitFusedDistributedRmsnormDeviceOperation::compute_program_hash
    // excludes from the key, and every tensor by name (two tensor arguments may share a buffer, e.g. weight and
    // bias, or rope_cos and rope_sin). The adapter rebinds the caller's GlobalSemaphore.
    static tt::tt_metal::ProgramRunArgs override_runtime_arguments(
        const DitFusedDistributedRmsnormParams& operation_attributes,
        const DitFusedDistributedRmsnormInputs& tensor_args,
        std::vector<Tensor>& tensor_return_value,
        const ttnn::MeshCoordinateRange& range);
};

}  // namespace ttnn::experimental::prim
