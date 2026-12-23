// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <array>
#include <cstdint>
#include <functional>
#include <optional>

#include <tt-metalium/memory/cross_program/global_semaphore.hpp>
#include <tt-metalium/workload/program.hpp>
#include <tt-metalium/workload/legacy/program_descriptors.hpp>

#include "ttnn/device_operation.hpp"
#include "ttnn/distributed/types.hpp"
#include "matmul_reduce_scatter_device_operation_types.hpp"

namespace ttnn::operations::matmul_reduce_scatter {

struct MatmulReduceScatterProgramFactory {
    static tt::tt_metal::ProgramDescriptor create_descriptor(
        const MatmulReduceScatterParams& attrs,
        const MatmulReduceScatterInputs& tensor_args,
        Tensor& output,
        const std::optional<ttnn::MeshCoordinate>& mesh_dispatch_coordinate);
};

// Merges per-coordinate programs across each compatible mesh sub-range into one program with per-device runtime args
// (one program for the whole mesh on Ring and G=2 Line; three merged sub-ranges on G>=3 Line for end/mid policies).
// Caches RuntimeArgsData references for A/W/output patching and skips unchanged writes on steady calls.
struct MatmulReduceScatterMeshWorkloadFactory {
    using descriptor_factory_t = MatmulReduceScatterProgramFactory;

    struct shared_variables_t {
        std::reference_wrapper<tt::tt_metal::RuntimeArgsData> reader;
        std::reference_wrapper<tt::tt_metal::RuntimeArgsData> writer;
        // Last completed hit's patched addresses (stored on the first entry; every program takes the same 3 values).
        bool applied_valid = false;
        uint32_t applied_a_addr = 0;
        uint32_t applied_w_addr = 0;
        uint32_t applied_out_addr = 0;
    };
    using cached_mesh_workload_t = ttnn::device_operation::AdaptedCachedMeshWorkload<shared_variables_t>;

    static cached_mesh_workload_t create_mesh_workload(
        const MatmulReduceScatterParams& attrs,
        const ttnn::MeshCoordinateRangeSet& tensor_coords,
        const MatmulReduceScatterInputs& tensor_args,
        Tensor& output);

    static void override_runtime_arguments(
        cached_mesh_workload_t& cached,
        const MatmulReduceScatterParams& attrs,
        const MatmulReduceScatterInputs& tensor_args,
        Tensor& output);
};

// Persistent per-mesh synchronization state (arr_fwd, arr_bwd, ready global semaphores + port mailbox in L1_SMALL/L1).
// Allocated once per mesh (keyed by mesh id + shape + worker grid), synchronized once at creation, re-armed by kernels.
struct MeshResources {
    std::array<tt::tt_metal::GlobalSemaphore, 3> sems;
    Tensor mailbox;
};
enum MeshSem : uint32_t { ARR_FWD, ARR_BWD, READY };

// Called by the public entry before launch; returns nullptr while up_front_compile::ProgramCollector is active.
MeshResources* ensure_mesh_resources(tt::tt_metal::distributed::MeshDevice* mesh);
MeshResources* lookup_mesh_resources(tt::tt_metal::distributed::MeshDevice* mesh);

}  // namespace ttnn::operations::matmul_reduce_scatter
