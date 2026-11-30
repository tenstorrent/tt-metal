// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <array>
#include <optional>

#include <tt-metalium/memory/cross_program/global_semaphore.hpp>
#include <tt-metalium/workload/program.hpp>
#include <tt-metalium/workload/legacy/program_descriptors.hpp>

#include "ttnn/distributed/types.hpp"
#include "indexer_fused_device_operation_types.hpp"

namespace ttnn::operations::indexer_fused {

// Per-mesh persistent state (the Python MeshResources): the four arrival counters on the whole A region
// [(k, fwd), (k, bwd), (w, fwd), (w, bwd)], the port ready counter and the port mailboxes on the whole port row.
// Created on the mesh's first call, before the call allocates any L1 tensor (scratch, outputs), zeroed and
// synchronized once, kept in a ttsl::Indestructible map keyed by the mesh id and shape. Their addresses are
// written by create_descriptor and never rewritten on a hit.
struct MeshResources {
    Tensor mailbox;  // uint32 ROW_MAJOR, HEIGHT_SHARDED on row 0, (1, a_region_cells * 16 / 4) per core
    std::array<tt::tt_metal::GlobalSemaphore, 4> arrive;
    tt::tt_metal::GlobalSemaphore ready;
};

const MeshResources& mesh_resources(tt::tt_metal::distributed::MeshDevice& mesh);

// One program per mesh coordinate (ports, peers, fabric connections and (s, t) differ per chip).
struct IndexerFusedProgramFactory {
    static tt::tt_metal::ProgramDescriptor create_descriptor(
        const IndexerFusedParams& attrs,
        const IndexerFusedInputs& tensors,
        IndexerFusedOutputs& outputs,
        const std::optional<ttnn::MeshCoordinate>& mesh_dispatch_coordinate);

    // Writes every tensor address (common args), the scratch-derived scalars (send / landing addresses), the
    // scratch-backed CBs (re-pointed only when moved), layer_idx and num_layers. The key pins every other slot.
    static void override_runtime_arguments(
        tt::tt_metal::Program& program,
        const IndexerFusedParams& attrs,
        const IndexerFusedInputs& tensors,
        IndexerFusedOutputs& outputs,
        const std::optional<ttnn::MeshCoordinate>& mesh_dispatch_coordinate);
};

}  // namespace ttnn::operations::indexer_fused
