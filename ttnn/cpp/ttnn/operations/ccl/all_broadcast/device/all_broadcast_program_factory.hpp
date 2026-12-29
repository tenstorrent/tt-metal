// SPDX-FileCopyrightText: © 2025 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#pragma once
#include "ttnn/operations/ccl/all_broadcast/device/all_broadcast_device_operation_types.hpp"

#include "ttnn/metal_v2_artifacts.hpp"

namespace ttnn::prim {
struct AllBroadcastProgramFactory {
    // Workload-scoped Metal 2.0 factory (MeshWorkloadSpecFactoryConcept).
    //
    // create_mesh_workload_artifacts() runs ONCE per workload (cache miss):
    //   1. Allocates the two GlobalSemaphores the writer binds
    //      (out-ready drain semaphore + cross-device init barrier semaphore)
    //      and parks them on MeshWorkloadArtifacts::global_semaphores so they
    //      outlive the cached workload via the program cache.
    //   2. Runs the distributed Synchronize barrier so every device sees the
    //      semaphores before any program is dispatched.
    //   3. Loops `tensor_coords` and pushes a per-coord ProgramSpec into
    //      MeshWorkloadArtifacts::programs.  Each program depends on the
    //      sender device coordinate (ring_index + forward/backward neighbor
    //      fabric nodes), so we build one spec per coord rather than
    //      sharing one across the mesh.
    //
    // Tensors are bound as TensorParameters, so the framework re-binds them on a
    // cache hit; no override_runtime_arguments() hook is required.
    static ttnn::device_operation::MeshWorkloadArtifacts create_mesh_workload_artifacts(
        const AllBroadcastParams& operation_attributes,
        const Tensor& input,
        std::vector<Tensor>& output_tensors,
        const ttnn::MeshCoordinateRangeSet& tensor_coords);
};

}  // namespace ttnn::prim
