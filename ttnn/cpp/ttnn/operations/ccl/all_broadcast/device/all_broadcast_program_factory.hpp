// SPDX-FileCopyrightText: © 2025 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#pragma once
#include "ttnn/operations/ccl/all_broadcast/device/all_broadcast_device_operation_types.hpp"

#include "ttnn/metal_v2_artifacts.hpp"

namespace ttnn::prim {
// With a tiled interleaved input and output, the program copies the pages in
// per-link ranges that are runtime args, so one program serves every row
// count, and the hash leaves the rows out. A sharded output's accessor takes
// its shard and tensor shapes as compile-time args, which follow the rows.
bool all_broadcast_program_is_row_free(const AllBroadcastParams& operation_attributes, const Tensor& input);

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

    // On a cache hit of a row-free program, rewrites each link's page range,
    // which changes with the rows. Does nothing for any other program.
    static void override_runtime_arguments(
        tt::tt_metal::Program& program,
        const AllBroadcastParams& operation_attributes,
        const Tensor& input,
        std::vector<Tensor>& output_tensors,
        const std::optional<ttnn::MeshCoordinate>& mesh_coordinate);
};

}  // namespace ttnn::prim
