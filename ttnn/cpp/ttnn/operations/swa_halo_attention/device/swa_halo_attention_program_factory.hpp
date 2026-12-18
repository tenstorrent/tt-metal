// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <optional>

#include <tt-metalium/global_semaphore.hpp>
#include <tt-metalium/program_descriptors.hpp>

#include "ttnn/device_operation.hpp"
#include "ttnn/distributed/types.hpp"
#include "swa_halo_attention_device_operation_types.hpp"

namespace ttnn::operations::swa_halo_attention {

// What the cached workload owns for its whole life (through completion and trace release): the scratch rows
// ([1, num_kv_heads, NSLOTS * 32, head_dim + v_head_dim] bf16 TILE DRAM interleaved, every chip) and the cross-chip
// `ready` GlobalSemaphore (all worker cores of the grid, initial 0; the fabric kernels reset it to 0 each call).
// Both are allocated once in create_mesh_workload, before any program is built; their addresses are baked into the
// programs and never patched. Every coordinate's shared_variables_t holds a copy of the same handles.
struct OwnedResources {
    Tensor scratch;
    tt::tt_metal::GlobalSemaphore ready;
};

// One program per mesh coordinate, built from build_program_descriptor. A hit rewrites only the common runtime
// args holding the call's buffer addresses (q, kv, sink, slot, start, end, key_ring, value_ring, out) in every
// program, read once per call.
struct SwaHaloAttentionMeshWorkloadFactory {
    struct shared_variables_t {
        OwnedResources resources;
    };
    using cached_mesh_workload_t = ttnn::device_operation::AdaptedCachedMeshWorkload<shared_variables_t>;

    static cached_mesh_workload_t create_mesh_workload(
        const SwaHaloAttentionParams& attrs,
        const ttnn::MeshCoordinateRangeSet& tensor_coords,
        const SwaHaloAttentionInputs& tensor_args,
        Tensor& output);

    static void override_runtime_arguments(
        cached_mesh_workload_t& cached_workload,
        const SwaHaloAttentionParams& attrs,
        const SwaHaloAttentionInputs& tensor_args,
        Tensor& output);
};

// Allocates the owned resources on q's mesh (called by create_mesh_workload only).
OwnedResources allocate_owned_resources(const SwaHaloAttentionParams& attrs, const SwaHaloAttentionInputs& tensor_args);

// The chip at `coord`: kernels in kernel:: order, semaphores sem::HALO..sem::QW on the union of all cores, the CBs
// of the generic op. Buffer addresses go in as Buffer* (common args); the scratch's address comes from `resources`.
tt::tt_metal::ProgramDescriptor build_program_descriptor(
    const SwaHaloAttentionParams& attrs,
    const SwaHaloAttentionInputs& tensor_args,
    const Tensor& output,
    const OwnedResources& resources,
    const ttnn::MeshCoordinate& coord);

// The Python's default_compute_kernel_config(): HiFi4, fp32_dest_acc_en = true, math_approx_mode = false.
tt::tt_metal::ComputeConfigDescriptor default_compute_kernel_config();

}  // namespace ttnn::operations::swa_halo_attention
