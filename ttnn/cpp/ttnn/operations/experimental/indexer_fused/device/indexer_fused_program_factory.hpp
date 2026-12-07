// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <array>
#include <optional>

#include <tt-metalium/memory/cross_program/global_semaphore.hpp>
#include <tt-metalium/workload/program.hpp>
#include <tt-metalium/workload/legacy/program_descriptors.hpp>

#include "ttnn/device_operation.hpp"
#include "ttnn/distributed/types.hpp"
#include "indexer_fused_device_operation_types.hpp"

namespace ttnn::operations::experimental::indexer_fused {

// The cores the resources live on, and the mailbox's spec in buffer_type ((1, a_region_cells * 16 / 4) uint32 per
// port-row core).
tt::tt_metal::CoreRangeSet resources_a_region(const tt::tt_metal::distributed::MeshDevice& mesh);
tt::tt_metal::CoreRangeSet resources_port_row(const tt::tt_metal::distributed::MeshDevice& mesh);
tt::tt_metal::TensorSpec resources_mailbox_spec(
    const tt::tt_metal::distributed::MeshDevice& mesh, tt::tt_metal::BufferType buffer_type);

// Creates the zeroed resources of `mesh` in `buffer_type` (L1 or L1_SMALL) and waits until they are on device (writes
// the device: not during trace capture).
IndexerFusedResources create_resources(
    tt::tt_metal::distributed::MeshDevice& mesh, tt::tt_metal::BufferType buffer_type);

// The program of one mesh coordinate (ports, peers, fabric connections and (s, t) differ per chip). The mesh
// workload merges a range's into one program.
struct IndexerFusedProgramFactory {
    static tt::tt_metal::ProgramDescriptor create_descriptor(
        const IndexerFusedParams& attrs,
        const IndexerFusedInputs& tensors,
        IndexerFusedOutputs& outputs,
        const std::optional<ttnn::MeshCoordinate>& mesh_dispatch_coordinate);

    // Writes every tensor address (common args), layer_idx and num_layers, all the same on every chip. The key pins
    // every other slot.
    static void override_runtime_arguments(
        tt::tt_metal::Program& program,
        const IndexerFusedParams& attrs,
        const IndexerFusedInputs& tensors,
        IndexerFusedOutputs& outputs);
};

// One program per range: the coordinates' create_descriptor programs merged, with (s, t), the port activity and the
// fabric connections as per-device runtime args (a program per coordinate where they do not merge).
struct IndexerFusedMeshWorkloadFactory {
    struct shared_variables_t {};
    using cached_mesh_workload_t = ttnn::device_operation::AdaptedCachedMeshWorkload<shared_variables_t>;

    static cached_mesh_workload_t create_mesh_workload(
        const IndexerFusedParams& attrs,
        const ttnn::MeshCoordinateRangeSet& tensor_coords,
        const IndexerFusedInputs& tensors,
        IndexerFusedOutputs& outputs);

    static void override_runtime_arguments(
        cached_mesh_workload_t& cached,
        const IndexerFusedParams& attrs,
        const IndexerFusedInputs& tensors,
        IndexerFusedOutputs& outputs);
};

}  // namespace ttnn::operations::experimental::indexer_fused
