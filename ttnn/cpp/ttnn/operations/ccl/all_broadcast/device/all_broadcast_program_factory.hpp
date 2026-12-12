// SPDX-FileCopyrightText: © 2025 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#pragma once
#include "ttnn/operations/ccl/all_broadcast/device/all_broadcast_device_operation_types.hpp"

#include <tt-metalium/workload/legacy/program_descriptors.hpp>
#include <tt-metalium/workload/legacy/workload_descriptor.hpp>

namespace ttnn::prim {
// With runtime_rows and a tiled interleaved input and output, the program
// copies the pages in per-link ranges that are runtime args, so one program
// serves every row count, and the hash leaves the rows out. A sharded output is left out of
// this, because its writer's accessor takes the shard and tensor shapes as
// compile-time args, which follow the rows.
bool all_broadcast_program_is_row_free(const AllBroadcastParams& operation_attributes, const Tensor& input);

struct AllBroadcastProgramFactory {
    // Declarative workload-scoped factory (Contract 2).
    //
    // create_workload_descriptor() runs ONCE per workload (cache miss):
    //   1. Allocates the two GlobalSemaphores used by writer runtime args
    //      (out-ready drain semaphore + cross-device init barrier semaphore)
    //      and parks them on WorkloadDescriptor::semaphores so they outlive
    //      the cached workload via the program cache.
    //   2. Runs the distributed Synchronize barrier so every device sees the
    //      semaphores before any program is dispatched.
    //   3. Loops `tensor_coords` and pushes a per-coord ProgramDescriptor
    //      into WorkloadDescriptor::programs.  Each program depends on the
    //      sender device coordinate (ring_index + forward/backward neighbor
    //      fabric nodes), so we build one descriptor per coord rather than
    //      sharing one across the mesh.
    //
    // Buffer base addresses are bound via emplace_runtime_args() so the
    // framework patches them on a cache hit. For a row-free program,
    // override_runtime_arguments() also rewrites the page ranges.
    static tt::tt_metal::WorkloadDescriptor create_workload_descriptor(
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
