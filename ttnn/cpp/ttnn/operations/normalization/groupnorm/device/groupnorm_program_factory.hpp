// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <cstdint>
#include <functional>
#include <optional>
#include <vector>

#include <tt-metalium/workload/legacy/circular_buffer.hpp>
#include <tt-metalium/workload/program.hpp>
#include <tt-metalium/workload/legacy/program_descriptors.hpp>
#include <tt-metalium/workload/legacy/runtime_args_data.hpp>

#include "ttnn/device_operation.hpp"
#include "ttnn/distributed/types.hpp"
#include "groupnorm_device_operation_types.hpp"
#include "groupnorm_planner.hpp"

namespace ttnn::operations::normalization::group_norm {

// The plan's L1 budget (attrs.l1_budget), measured by the entry before the prim allocates the output: a caller's
// output_tensor in L1, unless it is the input, is excluded from the lowest-live-buffer scan.
uint64_t l1_budget_before_output(const Tensor& input, const std::optional<Tensor>& output);

// The plan inputs of a call (tensor geometry, formats, attributes, the entry's L1 budget). Shared by
// compute_program_hash, validation and create_descriptor.
planner::PlanInputs plan_inputs(const GroupNormParams& attrs, const GroupNormInputs& t);

// One program for every variant (interleaved DRAM / L1, block / height sharded, TILE / RM).
//   create_descriptor  cache miss: looks the plan up (solve_plan), builds the work list, CBs, kernels, semaphores and
//                      the stats Mcast. Every program of the cache entry comes from it; the cache hit is the mesh
//                      workload factory's below.
struct GroupNormProgramFactory {
    static tt::tt_metal::ProgramDescriptor create_descriptor(
        const GroupNormParams& attrs, const GroupNormInputs& t, Tensor& output);
};

// The cache entry: one program per mesh range from create_descriptor (the program does not depend on the
// coordinate), with what a hit writes found once at creation.
//   create_mesh_workload       cache miss: builds each range's program and keeps its per-core address / EPS_BITS
//                              argument objects and its shard-backed CB handles.
//   override_runtime_arguments cache hit: builds the call's values (the reader IN / GAMMA / BETA / OUT_ADDR and
//                              writer OUT_ADDR slots, compute EPS_BITS, the shard-backed CBs' buffers) and writes a
//                              program only when they differ from what its last completed hit wrote; the key pins
//                              every other slot.
struct GroupNormMeshWorkloadFactory {
    using descriptor_factory_t = GroupNormProgramFactory;

    // Every value a hit writes. The shard-backed CBs follow in_addr (the input's CB) and out_addr (the output's).
    struct HitValues {
        uint32_t in_addr = 0;
        uint32_t gamma_addr = 0;
        uint32_t beta_addr = 0;
        uint32_t out_addr = 0;
        uint32_t eps_bits = 0;
        bool operator==(const HitValues&) const = default;
    };

    struct shared_variables_t {
        // Every placed core's per-core args, by role. The argument objects, never their data(): dispatch may
        // relocate the payload.
        std::vector<std::reference_wrapper<tt::tt_metal::RuntimeArgsData>> reader_args;
        std::vector<std::reference_wrapper<tt::tt_metal::RuntimeArgsData>> writer_args;
        std::vector<std::reference_wrapper<tt::tt_metal::RuntimeArgsData>> compute_args;
        // The shard-backed CBs (sharded variants only): over the input's shard and over the output's.
        std::optional<tt::tt_metal::CBHandle> input_cb;
        std::optional<tt::tt_metal::CBHandle> output_cb;
        // What the last completed hit wrote to this program. Empty after the miss (the first hit always writes) and
        // while a hit is writing, so a throw part-way through leaves no stale match.
        std::optional<HitValues> applied;
    };
    using cached_mesh_workload_t = ttnn::device_operation::AdaptedCachedMeshWorkload<shared_variables_t>;

    static cached_mesh_workload_t create_mesh_workload(
        const GroupNormParams& attrs,
        const ttnn::MeshCoordinateRangeSet& tensor_coords,
        const GroupNormInputs& t,
        Tensor& output);

    static void override_runtime_arguments(
        cached_mesh_workload_t& cached, const GroupNormParams& attrs, const GroupNormInputs& t, Tensor& output);
};

}  // namespace ttnn::operations::normalization::group_norm
