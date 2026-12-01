// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <optional>

#include <tt-metalium/program.hpp>
#include <tt-metalium/program_descriptors.hpp>

#include "ttnn/distributed/types.hpp"
#include "groupnorm_sc_N_1_HW_C_b_device_operation_types.hpp"
#include "groupnorm_sc_N_1_HW_C_b_planner.hpp"

namespace ttnn::operations::groupnorm_sc_N_1_HW_C_b {

// The plan inputs of a call (tensor geometry, formats, attributes, the L1 budget measured with the output's own
// buffer excluded unless it is the input). Shared by compute_program_hash, validation and create_descriptor.
planner::PlanInputs plan_inputs(const GroupnormScN1HwCbParams& attrs, const GroupnormScN1HwCbInputs& t);

// The plan compute_program_hash solved for the call being launched (a planner memo entry, valid for the process).
// The launch computes the key on its own thread right before the cache lookup, so a hit's
// override_runtime_arguments takes the cached program's kernel counts from it and runs no planner code.
void set_keyed_plan(const planner::Plan& plan);
const planner::Plan& keyed_plan();

// The current TUNING_OVERRIDES: the binding installs a provider that reads the Python package's dict on every call;
// without one, every override is nullopt.
using TuningProvider = TuningOverrides (*)();
void set_tuning_provider(TuningProvider provider);
TuningOverrides current_tuning();

// One factory for every variant (interleaved DRAM / L1, block / height sharded, TILE / RM).
//   create_descriptor          cache miss: looks the plan up (solve_plan), builds the work list, CBs, kernels,
//                              semaphores and the stats Mcast.
//   override_runtime_arguments cache hit: rewrites the per-core address slots (reader IN / GAMMA / BETA / OUT_ADDR,
//                              writer OUT_ADDR), compute EPS_BITS, and re-points the shard-backed CBs; the key pins
//                              every other slot.
struct GroupnormScN1HwCbProgramFactory {
    static tt::tt_metal::ProgramDescriptor create_descriptor(
        const GroupnormScN1HwCbParams& attrs, const GroupnormScN1HwCbInputs& t, Tensor& output);

    static void override_runtime_arguments(
        tt::tt_metal::Program& program,
        const GroupnormScN1HwCbParams& attrs,
        const GroupnormScN1HwCbInputs& t,
        Tensor& output,
        const std::optional<ttnn::MeshCoordinate>& mesh_dispatch_coordinate = std::nullopt);
};

}  // namespace ttnn::operations::groupnorm_sc_N_1_HW_C_b
