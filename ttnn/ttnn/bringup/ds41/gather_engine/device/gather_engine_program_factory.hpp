// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <cstdint>
#include <unordered_map>
#include <vector>

#include <tt-metalium/workload/program.hpp>
#include <tt-metalium/workload/legacy/program_descriptors.hpp>
#include <tt-metalium/workload/legacy/runtime_args_data.hpp>

#include "ttnn/device_operation.hpp"
#include "ttnn/distributed/types.hpp"
#include "gather_engine_device_operation_types.hpp"

namespace ttnn::operations::bringup::ds41::gather_engine {

// A runtime-arg slot a call rewrites: io tensor ``src``'s address, or (src >= kValue) per-call value src - kValue;
// ``common``: the kernel's common runtime args (``core`` unused).
constexpr uint32_t kValue = 1u << 16;
struct SlotRef {
    uint32_t kernel = 0;
    CoreCoord core;
    uint32_t index = 0;
    uint32_t src = 0;
    bool common = false;
};

struct GatherEngineProgramFactory {
    static tt::tt_metal::ProgramDescriptor create_descriptor(
        const GatherEngineParams& attrs,
        const GatherEngineInputs& tensor_args,
        const ttnn::MeshCoordinate& coord,
        std::vector<SlotRef>& slots);
};

// ENGINE: one program a chip (its ports and fabric connections); SIGNAL: one program for the mesh. A hit writes the
// table's address and the per-call values into every program's slots.
struct GatherEngineMeshWorkloadFactory {
    struct Patch {
        tt::tt_metal::RuntimeArgsData* args = nullptr;
        uint32_t index = 0;
        uint32_t src = 0;
    };
    struct shared_variables_t {
        std::vector<Patch> patches;
    };
    using cached_mesh_workload_t = ttnn::device_operation::AdaptedCachedMeshWorkload<shared_variables_t>;

    static cached_mesh_workload_t create_mesh_workload(
        const GatherEngineParams& attrs,
        const ttnn::MeshCoordinateRangeSet& tensor_coords,
        const GatherEngineInputs& tensor_args,
        Tensor& output);

    static void override_runtime_arguments(
        cached_mesh_workload_t& cached_workload,
        const GatherEngineParams& attrs,
        const GatherEngineInputs& tensor_args,
        Tensor& output);
};

}  // namespace ttnn::operations::bringup::ds41::gather_engine
