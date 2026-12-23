// SPDX-FileCopyrightText: © 2025 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include "all_reduce_async_device_operation_types.hpp"

#include "ttnn/metal_v2_artifacts.hpp"

#include <tt-metalium/workload/run_args/program_run_args.hpp>

#include <optional>
#include <tuple>
#include <vector>

namespace ttnn::experimental::prim {

struct AllReduceAsyncMeshWorkloadFactory {
    // One ProgramSpec per coordinate (the device index and the fabric routes differ). Allocates no GlobalSemaphores
    // and does not Synchronize.
    static ttnn::device_operation::MeshWorkloadArtifacts create_mesh_workload_artifacts(
        const AllReduceAsyncParams& operation_attributes,
        const AllReduceAsyncInputs& tensor_args,
        Tensor& output_tensor,
        const ttnn::MeshCoordinateRangeSet& tensor_coords);

    // Rebinds the tensors and the caller's GlobalSemaphore, which is not in the program-cache key.
    static tt::tt_metal::ProgramRunArgs override_runtime_arguments(
        const AllReduceAsyncParams& operation_attributes,
        const AllReduceAsyncInputs& tensor_args,
        Tensor& output_tensor,
        const ttnn::MeshCoordinateRange& range);
};

}  // namespace ttnn::experimental::prim

namespace ttnn {

std::tuple<CoreRangeSet, std::vector<CoreCoord>> ar_choose_worker_cores(
    size_t num_links, size_t num_workers_per_link, const CoreRangeSet& available_cores);

}  // namespace ttnn
