// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <cstdint>
#include <functional>
#include <memory>
#include <optional>
#include <vector>

#include <tt-metalium/global_semaphore.hpp>
#include <tt-metalium/mesh_device.hpp>
#include <tt-metalium/program.hpp>
#include <tt-metalium/program_descriptors.hpp>
#include <tt-metalium/runtime_args_data.hpp>

#include "ttnn/device_operation.hpp"
#include "ttnn/distributed/types.hpp"
#include "a2a_wkv_b2_device_operation_types.hpp"

namespace ttnn::operations::a2a_wkv_b2 {

// Per-mesh state that outlives a call: the ready / done handshake semaphores and one block counter per
// worker head slot. Created on the mesh's first call, before the output is allocated, and kept in a
// ttsl::Indestructible map keyed by (mesh id, mesh shape); never rewritten on a hit.
struct MeshSemaphores {
    tt::tt_metal::GlobalSemaphore ready;
    tt::tt_metal::GlobalSemaphore done;
    std::vector<tt::tt_metal::GlobalSemaphore> counters;
};
// Creates (ttnn::ccl::dataflow::make_ccl_semaphore) on first use; num_counters is
// detail::heads_per_core_upper_bound. An existing entry with at least num_counters counters is reused.
const MeshSemaphores& get_mesh_semaphores(tt::tt_metal::distributed::MeshDevice* mesh_device, uint32_t num_counters);
// True once the mesh (at its current shape) has its semaphores: the public entry sizes and creates them only then.
bool has_mesh_semaphores(const tt::tt_metal::distributed::MeshDevice* mesh_device);

// One program per mesh coordinate. create_descriptor solves the ring plan (fabric walk, miss only) and
// builds that chip's program. The cache-hit hook lives on A2aWkvB2MeshWorkloadFactory, which owns the
// programs built from these descriptors.
struct A2aWkvB2ProgramFactory {
    static tt::tt_metal::ProgramDescriptor create_descriptor(
        const A2aWkvB2Params& attrs,
        const A2aWkvB2Inputs& tensor_args,
        Tensor& output,
        const std::optional<ttnn::MeshCoordinate>& mesh_dispatch_coordinate);
};

// Owns the mesh workload: each coordinate's Program comes from A2aWkvB2ProgramFactory::create_descriptor.
// A hit writes only the tensor addresses (reader common ATTN_ADDR / W_ADDR, writer common OUT_ADDR, tx
// writer common OUT_ADDR); everything else is pinned by the key or is per-mesh state. The addresses are read
// once per call and nothing is written when they match what the last completed hit wrote.
struct A2aWkvB2MeshWorkloadFactory {
    using descriptor_factory_t = A2aWkvB2ProgramFactory;

    // The addresses every program of the workload holds after the last completed hit.
    struct WrittenAddresses {
        uint32_t attn = 0;
        uint32_t w = 0;
        uint32_t out = 0;
        bool operator==(const WrittenAddresses&) const = default;
    };

    struct shared_variables_t {
        std::reference_wrapper<tt::tt_metal::RuntimeArgsData> reader;
        std::reference_wrapper<tt::tt_metal::RuntimeArgsData> writer;
        std::reference_wrapper<tt::tt_metal::RuntimeArgsData> tx_writer;
        // One record for the whole workload, shared by every program's entry.
        std::shared_ptr<std::optional<WrittenAddresses>> last_written;
    };
    using cached_mesh_workload_t = ttnn::device_operation::AdaptedCachedMeshWorkload<shared_variables_t>;

    static cached_mesh_workload_t create_mesh_workload(
        const A2aWkvB2Params& attrs,
        const ttnn::MeshCoordinateRangeSet& tensor_coords,
        const A2aWkvB2Inputs& tensor_args,
        Tensor& output);

    static void override_runtime_arguments(
        cached_mesh_workload_t& cached_workload,
        const A2aWkvB2Params& attrs,
        const A2aWkvB2Inputs& tensor_args,
        Tensor& output);
};

}  // namespace ttnn::operations::a2a_wkv_b2
