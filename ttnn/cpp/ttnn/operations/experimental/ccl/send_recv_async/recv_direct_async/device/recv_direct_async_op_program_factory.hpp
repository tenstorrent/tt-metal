// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <vector>

#include <tt-metalium/workload/run_args/program_run_args.hpp>

#include "recv_direct_async_op_device_operation_types.hpp"
#include "ttnn/device_operation.hpp"
#include "ttnn/metal_v2_artifacts.hpp"

namespace ttnn::experimental::prim {

struct RecvDirectAsyncProgramFactory {
    // One program per device that holds a receiver core of the socket: the core sets and fabric routes differ per
    // device.
    static ttnn::device_operation::MeshWorkloadArtifacts create_mesh_workload_artifacts(
        const RecvDirectAsyncParams& operation_attributes,
        const Tensor& tensor_args,
        std::vector<Tensor>& tensor_return_value,
        const ttnn::MeshCoordinateRangeSet& tensor_coords);

    // The program hash covers the socket's config, not which socket it is: every cache hit rebinds the socket and the
    // tensor.
    static tt::tt_metal::ProgramRunArgs override_runtime_arguments(
        const RecvDirectAsyncParams& operation_attributes,
        const Tensor& tensor_args,
        std::vector<Tensor>& tensor_return_value,
        const ttnn::MeshCoordinateRange& range);
};

}  // namespace ttnn::experimental::prim
