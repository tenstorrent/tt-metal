// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <tt-metalium/workload/run_args/program_run_args.hpp>

#include "indexer_score_device_operation_types.hpp"
#include "ttnn/device_operation.hpp"
#include "ttnn/distributed/types.hpp"  // MeshCoordinate
#include "ttnn/metal_v2_artifacts.hpp"

namespace ttnn::operations::experimental::quasar::indexer_score::program {

// One program per mesh coordinate, so each device derives its own chunk_start from its coordinate. A single
// device is a 1x1 mesh, so the single-chip path flows through the same code with one coordinate.
struct IndexerScoreProgramFactory {
    static ttnn::device_operation::MeshWorkloadArtifacts create_mesh_workload_artifacts(
        const operation_attributes_t& args,
        const tensor_args_t& tensors,
        tensor_return_value_t& out,
        const ttnn::MeshCoordinateRangeSet& tensor_coords);

    // Cache hit: re-applies the q/k/weights/out bindings and the hash-excluded cache_batch_idx / kv_len /
    // chunk_start_idx (and the causal geometry derived from chunk_start_idx + this coordinate's SP/TP rank).
    static tt::tt_metal::ProgramRunArgs override_runtime_arguments(
        const operation_attributes_t& args,
        const tensor_args_t& tensors,
        tensor_return_value_t& out,
        const ttnn::MeshCoordinateRange& range);
};

}  // namespace ttnn::operations::experimental::quasar::indexer_score::program
