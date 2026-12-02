// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <cstdint>
#include <cstdlib>
#include <optional>

#include <tt-metalium/data_formats/tile_constants.hpp>
#include <tt-metalium/workload/program.hpp>
#include <tt-metalium/workload/run_args/program_run_args.hpp>

#include "ttnn/device_operation.hpp"
#include "ttnn/metal_v2_artifacts.hpp"
#include "ttnn/operation.hpp"
#include "ttnn/distributed/types.hpp"
#include "ttnn/operations/ccl/ccl_common.hpp"
#include "ttnn/operations/ccl/ccl_host_types.hpp"
#include "ttnn/operations/ccl/ccl_op_fusion.hpp"
#include "ttnn/operations/transformer/sdpa/device/exp_ring_joint_sdpa_device_operation_types.hpp"

namespace ttnn::prim {

// EXPERIMENT (TT_EXP_SDPA_MUX_BOTTOM_ROW): place the fabric MUX kernels on the BOTTOM ROW of the
// user grid instead of the reserved right column. The SDPA grid then becomes user_grid.x wide by
// user_grid.y - 2 tall (the row count is kept even so the backward/forward direction split and the
// termination groups stay uniform, requiring no kernel changes; the row between the workers and
// the MUX row is idle). Probes whether MUX-kernel placement relative to the eth cores affects the
// fabric all-gather rate. NOTE: the env var is not part of the program-cache key — use one setting
// per process. Shared by the factory build and validation so both
// derive the same grid.
inline bool exp_sdpa_mux_on_bottom_row() {
    static const bool enabled = std::getenv("TT_EXP_SDPA_MUX_BOTTOM_ROW") != nullptr;
    return enabled;
}

// EXPERIMENT (TT_EXP_SDPA_MUX_TOP_CLUSTER): keep the reserved-column MUX placement (and therefore
// the exact same SDPA schedule) but cluster the four MUX kernels at the TOP of the column — rows
// 0..3, which sit 1..4 NoC hops from the eth row (all Blackhole eth cores are at physical row 1) —
// instead of the spread rows 0 / mid-1 / mid / last, whose farthest core is ~10 hops away.
// Isolates the MUX->eth distance effect at a fixed schedule.
inline bool exp_sdpa_mux_top_cluster() {
    static const bool enabled = std::getenv("TT_EXP_SDPA_MUX_TOP_CLUSTER") != nullptr;
    return enabled;
}

struct ExpRingJointSDPAMeshWorkloadFactory {
    static ttnn::device_operation::MeshWorkloadArtifacts create_mesh_workload_artifacts(
        const ExpRingJointSDPAParams& operation_attributes,
        const ExpRingJointSDPAInputs& tensor_args,
        ExpRingJointSDPAResult& tensor_return_value,
        const ttnn::MeshCoordinateRangeSet& tensor_coords);

    // The per-link GlobalSemaphores are not in the program-cache key, so every cache hit binds them again, with
    // every tensor.
    static tt::tt_metal::ProgramRunArgs override_runtime_arguments(
        const ExpRingJointSDPAParams& operation_attributes,
        const ExpRingJointSDPAInputs& tensor_args,
        ExpRingJointSDPAResult& tensor_return_value,
        const ttnn::MeshCoordinateRange& range);
};

static_assert(ttnn::device_operation::MeshWorkloadSpecFactoryConcept<ExpRingJointSDPAMeshWorkloadFactory>);

}  // namespace ttnn::prim
