// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <cstdint>
#include <optional>
#include <vector>

#include <tt-metalium/global_semaphore.hpp>
#include <tt-metalium/mesh_device.hpp>
#include <tt-metalium/program.hpp>
#include <tt-metalium/program_descriptors.hpp>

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
// builds that chip's program; override_runtime_arguments writes, per program, only the tensor addresses:
// reader common ATTN_ADDR / W_ADDR, writer common OUT_ADDR and every tx writer core's OUT_ADDR slot (found
// after its fabric connection block, whose length the key fixes). Everything else is pinned by the key or is
// per-mesh state.
struct A2aWkvB2ProgramFactory {
    static tt::tt_metal::ProgramDescriptor create_descriptor(
        const A2aWkvB2Params& attrs,
        const A2aWkvB2Inputs& tensor_args,
        Tensor& output,
        const std::optional<ttnn::MeshCoordinate>& mesh_dispatch_coordinate);

    static void override_runtime_arguments(
        tt::tt_metal::Program& program,
        const A2aWkvB2Params& attrs,
        const A2aWkvB2Inputs& tensor_args,
        Tensor& output,
        const std::optional<ttnn::MeshCoordinate>& mesh_dispatch_coordinate);
};

}  // namespace ttnn::operations::a2a_wkv_b2
