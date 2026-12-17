// SPDX-FileCopyrightText: 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <optional>
#include <vector>

#include <tt-metalium/workload/program.hpp>
#include <tt-metalium/workload/legacy/program_descriptors.hpp>

#include "ttnn/device_operation.hpp"
#include "ttnn/distributed/types.hpp"
#include "ttnn/operation.hpp"
#include "dit_fused_distributed_groupnorm_device_operation_types.hpp"

namespace ttnn::experimental::prim {

// One ProgramDescriptor per mesh coordinate. Kernels are pushed in a fixed order, which
// override_runtime_arguments() patches by index: sender reader, writer, compute, then the forwarder
// (ring_size > 1) and the receiver reader (when an mcast group has receivers).
struct DitFusedDistributedGroupnormMeshWorkloadFactory {
    static tt::tt_metal::ProgramDescriptor create_descriptor(
        const DitFusedDistributedGroupnormParams& operation_attributes,
        const DitFusedDistributedGroupnormInputs& tensor_args,
        std::vector<Tensor>& tensor_return_value,
        const std::optional<ttnn::MeshCoordinate>& mesh_dispatch_coordinate);

    // Re-applies every tensor address and the caller's out_ready GlobalSemaphore, which the program hash excludes.
    static void override_runtime_arguments(
        tt::tt_metal::Program& program,
        const DitFusedDistributedGroupnormParams& operation_attributes,
        const DitFusedDistributedGroupnormInputs& tensor_args,
        std::vector<Tensor>& tensor_return_value,
        const std::optional<ttnn::MeshCoordinate>& mesh_dispatch_coordinate);
};

}  // namespace ttnn::experimental::prim
