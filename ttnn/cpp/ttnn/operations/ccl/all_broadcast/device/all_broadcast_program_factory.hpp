// SPDX-FileCopyrightText: © 2025 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#pragma once
#include "ttnn/operations/ccl/all_broadcast/device/all_broadcast_device_operation_types.hpp"

#include "ttnn/metal_v2_artifacts.hpp"

namespace ttnn::prim {
// With runtime_rows and a tiled interleaved input and output, the program
// copies the pages in per-link ranges that are runtime args, so one program
// serves every row count, and the hash leaves the rows out. A sharded output is left out of
// this, because its writer's accessor takes the shard and tensor shapes as
// compile-time args, which follow the rows.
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
    // On a cache hit, override_runtime_arguments() re-binds the tensors and, for
    // a row-free program, rewrites the page ranges.
    static ttnn::device_operation::MeshWorkloadArtifacts create_mesh_workload_artifacts(
        const AllBroadcastParams& operation_attributes,
        const Tensor& input,
        std::vector<Tensor>& output_tensors,
        const ttnn::MeshCoordinateRangeSet& tensor_coords);

    // Called once per range (one sender coordinate). It supersedes the
    // framework's tensor refresh, so it re-supplies both tensor bindings; on a
    // row-free program it also rewrites each link's page range, which changes
    // with the rows. The parked GlobalSemaphores keep their bindings.
    static tt::tt_metal::ProgramRunArgs override_runtime_arguments(
        const AllBroadcastParams& operation_attributes,
        const Tensor& input,
        std::vector<Tensor>& output_tensors,
        const ttnn::MeshCoordinateRange& range);
};

}  // namespace ttnn::prim
