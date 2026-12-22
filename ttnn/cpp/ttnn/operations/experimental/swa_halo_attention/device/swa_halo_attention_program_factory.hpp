// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <optional>

#include <tt-metalium/program.hpp>
#include <tt-metalium/workload_descriptor.hpp>
#include "ttnn/distributed/types.hpp"
#include "swa_halo_attention_device_operation_types.hpp"

namespace ttnn::experimental::prim {

// Declarative WorkloadDescriptor factory:
// - Allocates persistent scratch DRAM buffer (WorkloadBuffer) and cross-chip ready GlobalSemaphore ONCE on cache miss.
// - Merges CoreRangeSets via merge_ranges() and scopes semaphores tightly to minimize dispatch bytes.
// - Moves all uniform buffer addresses and per-chip scalars into common_runtime_args.
// - Patches only changed common-arg buffer addresses on cache hits (skip_unchanged_writes, zero allocations).
struct SwaHaloAttentionProgramFactory {
    static tt::tt_metal::WorkloadDescriptor create_workload_descriptor(
        const SwaHaloAttentionParams& attrs,
        const SwaHaloAttentionInputs& tensors,
        Tensor& output,
        const ttnn::MeshCoordinateRangeSet& tensor_coords);

    static void override_runtime_arguments(
        tt::tt_metal::Program& program,
        const SwaHaloAttentionParams& attrs,
        const SwaHaloAttentionInputs& tensors,
        Tensor& output,
        const std::optional<ttnn::MeshCoordinate>& mesh_dispatch_coordinate = std::nullopt);
};

}  // namespace ttnn::experimental::prim
