// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <array>
#include <cstdint>
#include <functional>
#include <memory>
#include <optional>
#include <unordered_map>
#include <vector>

#include <tt-metalium/workload/program.hpp>
#include <tt-metalium/workload/legacy/program_descriptors.hpp>

#include "ttnn/device_operation.hpp"
#include "ttnn/distributed/types.hpp"
#include "ttnn/global_semaphore.hpp"
#include "matmul_reduce_scatter_device_operation_types.hpp"
#include "matmul_reduce_scatter_planner.hpp"

namespace ttnn::operations::matmul_reduce_scatter {

// ---------------------------------------------------------------------------------------------------- per-mesh state
// Owned by the mesh (as in the Python's _RESOURCE_CACHE / _SCRATCH_CACHE): created on the mesh's first call for a
// layout, before the call allocates its output, followed by a synchronize, kept in a function-local
// ttsl::Indestructible map keyed by (mesh id, mesh shape, layout). Counters carry from call to call (every call
// re-arms them), so every call must reach the same semaphores whatever its cache entry: the mesh owns them. The first
// call cannot be inside a trace capture. Addresses never change: create_descriptor writes them, a hit leaves them.

// Only the small state that carries from call to call lives here (flags, counters, mailbox). Work buffers do not: they
// are circular buffers, or the DRAM landing pages the entry allocates for each call (landing_spec_of).

// Piece path: keyed by the port cells and the matmul rectangle.
struct PieceMeshResources {
    Tensor mailbox;                                // uint32 L1 height-sharded on the port cells
    ttnn::GlobalSemaphore ready;                   // port cells
    std::array<ttnn::GlobalSemaphore, 2> arrived;  // matmul rectangle, one per stream
};
const PieceMeshResources& piece_mesh_resources(tt::tt_metal::distributed::MeshDevice& mesh, const planner::Plan& plan);

// Strip path: the progress flags and the arrival / ready semaphores.
struct StripMeshResources {
    Tensor flags;
    std::array<ttnn::GlobalSemaphore, 2> sems;  // [0] arrival, [1] ready
};
const StripMeshResources& strip_mesh_resources(
    tt::tt_metal::distributed::MeshDevice& mesh, const planner::StripPlan& plan);

// The plan of a call, from the memo (the inputs gathered from the attributes, the tensors and the per-mesh device
// queries). Used by the entry, compute_program_hash, the factories and the hit hooks.
std::shared_ptr<const planner::Plan> plan_of(
    const MatmulReduceScatterParams& attrs, const MatmulReduceScatterInputs& t);
std::shared_ptr<const planner::StripPlan> strip_plan_of(
    const MatmulReduceScatterParams& attrs, const MatmulReduceScatterInputs& t);

// Spec of the DRAM landing pages one call needs; nullopt when its plan lands in L1.
std::optional<tt::tt_metal::TensorSpec> landing_spec_of(const planner::Plan& plan);
std::optional<tt::tt_metal::TensorSpec> landing_spec_of(const planner::StripPlan& plan);

// Kernel indices of one piece-path program: they depend on the plan (live halves, NoC-mode groups, port NoCs), so the
// descriptor records where it pushed each kernel and the hit hook indexes through this.
struct PieceKernelIndex {
    std::array<std::vector<uint32_t>, 2> readers, writers;  // per half, one per NoC-mode group
    std::array<std::optional<uint32_t>, 2> compute;
    std::vector<uint32_t> port_senders;  // one per port NoC
};
PieceKernelIndex piece_kernel_index(const planner::Plan& plan);

// ---------------------------------------------------------------------------------------------------- piece path
// The program of one mesh coordinate (the schedule tables differ per chip); the mesh workload factory below asks
// merge_per_device_program_descriptors to run a range's programs as one.
struct PieceProgramFactory {
    static tt::tt_metal::ProgramDescriptor create_descriptor(
        const MatmulReduceScatterParams& attrs,
        const MatmulReduceScatterInputs& t,
        MatmulReduceScatterOutputs& outputs,
        const std::optional<ttnn::MeshCoordinate>& mesh_dispatch_coordinate);
};

// The piece path's mesh workload: per range, the coordinates' create_descriptor programs merged into one program with
// per-device runtime args (one program per coordinate when they do not merge). A hit writes the tensor addresses
// (streamed operand, shared operand, out, out hi) into the common args of every reader / writer, which hold the same
// address on every chip and so stay outside every per-device field; the key pins every per-core arg, the piece tables
// and the per-mesh addresses.
struct PieceMeshWorkloadFactory {
    using descriptor_factory_t = PieceProgramFactory;
    struct shared_variables_t {
        // Cache the argument objects, not their data(): dispatch may relocate the payload.
        std::vector<std::reference_wrapper<tt::tt_metal::RuntimeArgsData>> readers;
        std::vector<std::reference_wrapper<tt::tt_metal::RuntimeArgsData>> writers;
        std::vector<std::reference_wrapper<tt::tt_metal::RuntimeArgsData>> port_senders;  // DRAM landing only
        bool stream_is_weight = false;  // plan.sd == -1: W streams, A is shared
    };
    using cached_mesh_workload_t = ttnn::device_operation::AdaptedCachedMeshWorkload<shared_variables_t>;

    static cached_mesh_workload_t create_mesh_workload(
        const MatmulReduceScatterParams& attrs,
        const ttnn::MeshCoordinateRangeSet& tensor_coords,
        const MatmulReduceScatterInputs& t,
        MatmulReduceScatterOutputs& outputs);

    static void override_runtime_arguments(
        cached_mesh_workload_t& cached,
        const MatmulReduceScatterParams& attrs,
        const MatmulReduceScatterInputs& t,
        MatmulReduceScatterOutputs& outputs);
};

// ---------------------------------------------------------------------------------------------------- strip path
struct StripProgramFactory {
    static tt::tt_metal::ProgramDescriptor create_descriptor(
        const MatmulReduceScatterParams& attrs,
        const MatmulReduceScatterInputs& t,
        MatmulReduceScatterOutputs& outputs,
        const std::optional<ttnn::MeshCoordinate>& mesh_dispatch_coordinate);
};

// The strip path's mesh workload, merged as the piece path's. A hit writes A (mm reader common), W (mm writer common)
// and the output (final writer common), and with a DRAM landing its address (port reader and port writer common).
struct StripMeshWorkloadFactory {
    using descriptor_factory_t = StripProgramFactory;
    struct shared_variables_t {
        std::reference_wrapper<tt::tt_metal::RuntimeArgsData> mm_reader;
        std::reference_wrapper<tt::tt_metal::RuntimeArgsData> mm_writer;
        std::reference_wrapper<tt::tt_metal::RuntimeArgsData> final_writer;
        std::reference_wrapper<tt::tt_metal::RuntimeArgsData> port_reader;
        std::reference_wrapper<tt::tt_metal::RuntimeArgsData> port_writer;
    };
    using cached_mesh_workload_t = ttnn::device_operation::AdaptedCachedMeshWorkload<shared_variables_t>;

    static cached_mesh_workload_t create_mesh_workload(
        const MatmulReduceScatterParams& attrs,
        const ttnn::MeshCoordinateRangeSet& tensor_coords,
        const MatmulReduceScatterInputs& t,
        MatmulReduceScatterOutputs& outputs);

    static void override_runtime_arguments(
        cached_mesh_workload_t& cached,
        const MatmulReduceScatterParams& attrs,
        const MatmulReduceScatterInputs& t,
        MatmulReduceScatterOutputs& outputs);
};

}  // namespace ttnn::operations::matmul_reduce_scatter
