// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <cstdint>
#include <functional>
#include <optional>
#include <vector>

#include <tt-metalium/program.hpp>
#include <tt-metalium/program_descriptors.hpp>
#include <tt-metalium/runtime_args_data.hpp>

#include "ttnn/device_operation.hpp"
#include "ttnn/distributed/types.hpp"
#include "aten_strided_copy_device_operation_types.hpp"

namespace ttnn::operations::aten_strided_copy {

// One descriptor for every program kind: create_descriptor builds the solved plan (aten_strided_copy_planner.hpp) into
// a descriptor on a miss. The compile-time args, CBs, core sets, arg counts and the share group are fixed by the
// program key.
struct AtenStridedCopyProgramFactory {
    static tt::tt_metal::ProgramDescriptor create_descriptor(
        const AtenStridedCopyParams& params, const AtenStridedCopyInputs& inputs, Tensor& output);
};

// The cached workload: one program per mesh range, each from AtenStridedCopyProgramFactory::create_descriptor, with
// what a hit writes kept beside it. A hit writes the runtime-arg values of the call's view (the key leaves stride and
// storage_offset out) and the two tensor addresses, and only what changed since the last completed hit.
struct AtenStridedCopyMeshWorkloadFactory {
    using descriptor_factory_t = AtenStridedCopyProgramFactory;

    // Everything a hit writes follows from these four within one cache entry: the key fixes the src spec, size, the
    // output spec and the device, so the plan's runtime-arg values depend only on stride and storage_offset.
    struct AppliedHit {
        std::vector<int64_t> stride;
        int64_t storage_offset = 0;
        uint32_t src_addr = 0;
        uint32_t dst_addr = 0;
    };
    struct AddressSlot {
        uint32_t kernel = 0;
        uint32_t slot = 0;
        bool src = false;  // the src address, else the output's
    };
    struct shared_variables_t {
        // per kernel (ProgramDescriptor::kernels order): its common args, and its per-core args in the plan's
        // core_args order (both fixed by the key)
        std::vector<std::reference_wrapper<tt::tt_metal::RuntimeArgsData>> common;
        std::vector<std::vector<std::reference_wrapper<tt::tt_metal::RuntimeArgsData>>> per_core;
        std::vector<AddressSlot> address_slots;
        // What the last completed hit wrote to this program; empty after the miss, so the first hit writes everything.
        std::optional<AppliedHit> applied;
    };
    using cached_mesh_workload_t = ttnn::device_operation::AdaptedCachedMeshWorkload<shared_variables_t>;

    static cached_mesh_workload_t create_mesh_workload(
        const AtenStridedCopyParams& params,
        const ttnn::MeshCoordinateRangeSet& tensor_coords,
        const AtenStridedCopyInputs& inputs,
        Tensor& output);

    static void override_runtime_arguments(
        cached_mesh_workload_t& cached_workload,
        const AtenStridedCopyParams& params,
        const AtenStridedCopyInputs& inputs,
        Tensor& output);
};

}  // namespace ttnn::operations::aten_strided_copy
