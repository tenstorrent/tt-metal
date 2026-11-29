// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <optional>

#include <tt-metalium/workload/legacy/program_descriptors.hpp>
#include "ttnn/device_operation.hpp"
#include "ttnn/distributed/types.hpp"
#include "sparse_kv_dispatch_device_operation_types.hpp"

namespace ttnn::operations::experimental::sparse_kv_push {

struct SparseKvDispatchProgramFactory {
    static tt::tt_metal::ProgramDescriptor create_descriptor(
        const SparseKvDispatchParams& params,
        const SparseKvDispatchInputs& tensor_args,
        Tensor& output_tensor,
        const std::optional<ttnn::MeshCoordinate>& mesh_dispatch_coordinate);

    static void override_runtime_arguments(
        tt::tt_metal::Program& program,
        const SparseKvDispatchParams& params,
        const SparseKvDispatchInputs& tensor_args,
        Tensor& output_tensor,
        const std::optional<ttnn::MeshCoordinate>& mesh_dispatch_coordinate);
};

// The fewest cores the dispatch needs on `mesh` (the device op's validation): a TX and a worker a port of the most
// ports a chip has.
struct KvDispatchMesh;
uint32_t kvd3_min_port_cores(const KvDispatchMesh& mesh, uint32_t num_links);
// Whether the classes, worker and producer counts fit the kernels for a grid of `num_cores` cores (the factory's check)
bool kvd3_geometry_fits(const KvDispatchMesh& mesh, uint32_t num_links, size_t num_cores);

// A program per chip, each placing its port cores next to its own Ethernet cores (the default), or with
// single_program one program for the whole mesh: the per-chip descriptors (SparseKvDispatchProgramFactory) then place
// every kernel, CB and semaphore on the same cores on every chip and differ only in runtime-arg values (the chip's
// index, its neighbours, its fabric connections), so they merge into one program with per-device runtime args.
// The common runtime args (tensor addresses, semaphores, cache slot) are the same on every chip and are patched on a
// cache hit.
struct SparseKvDispatchMeshWorkloadFactory {
    struct shared_variables_t {};
    using cached_mesh_workload_t = ttnn::device_operation::AdaptedCachedMeshWorkload<shared_variables_t>;

    static cached_mesh_workload_t create_mesh_workload(
        const SparseKvDispatchParams& params,
        const ttnn::MeshCoordinateRangeSet& tensor_coords,
        const SparseKvDispatchInputs& tensor_args,
        Tensor& output_tensor);

    static void override_runtime_arguments(
        cached_mesh_workload_t& cached_workload,
        const SparseKvDispatchParams& params,
        const SparseKvDispatchInputs& tensor_args,
        Tensor& output_tensor);
};

}  // namespace ttnn::operations::experimental::sparse_kv_push
