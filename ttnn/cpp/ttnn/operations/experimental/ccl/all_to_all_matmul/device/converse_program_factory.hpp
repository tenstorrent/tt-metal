// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <cstdint>
#include <optional>
#include <vector>

#include <tt-metalium/memory/cross_program/global_semaphore.hpp>
#include <tt-metalium/mesh/mesh_device.hpp>
#include <tt-metalium/vocabulary/core_coord.hpp>
#include <tt-metalium/workload/legacy/program_descriptors.hpp>
#include <tt-metalium/workload/legacy/workload_descriptor.hpp>

#include "ttnn/distributed/types.hpp"
#include "all_to_all_matmul_device_operation_types.hpp"

namespace ttnn::operations::experimental::ccl::all_to_all_matmul {

// Converse direction (in_dim=2 -> out_dim=1): every chip multiplies its own tokens of all H heads by the per-head
// weight first, then sends each ring chip its H/n heads' bfloat8_b result over the fabric, straight into that chip's
// L1-interleaved output (worker cores: reader / compute / writer; one fabric_tx core per ring stream: tx reader +
// tx writer). See kernels/converse_*.

// Per-mesh state that outlives a call: the ready / done handshake semaphores of the fabric_tx cores and one block
// counter per worker head slot (persistent GlobalSemaphores, every kernel resets what it waited on, so the next call
// and a trace replay start from 0). Created on the mesh's first converse call, before its output is allocated, and
// kept for the process in a map keyed by (mesh id, mesh shape).
struct ConverseMeshSemaphores {
    tt::tt_metal::GlobalSemaphore ready;
    tt::tt_metal::GlobalSemaphore done;
    std::vector<tt::tt_metal::GlobalSemaphore> counters;
    uint32_t ready_addr = 0;
    uint32_t done_addr = 0;
    std::vector<uint32_t> counter_addrs;
};
// Creates on first use (and grows the counters to num_counters); an existing entry with enough counters is reused.
const ConverseMeshSemaphores& converse_mesh_semaphores(
    tt::tt_metal::distributed::MeshDevice* mesh_device, uint32_t num_counters);
// True once the mesh (at its current shape) has its converse semaphores.
bool has_converse_mesh_semaphores(const tt::tt_metal::distributed::MeshDevice* mesh_device);

// One program per mesh coordinate, merged by the framework into one program for the whole mesh with per-device
// runtime args (ttnn/per_device_program_merge.hpp): every chip runs the same kernels on the same worker and fabric_tx
// cores with the same circular buffers; only runtime-arg values differ (ring position, head tables, read-gate roles,
// fabric routes and connections), and the read-gate semaphore sits on a different core per chip (merged by union).
// The tensor addresses are buffer bindings, patched on a cache hit; the semaphore addresses are per-mesh state.
struct AllToAllMatmulConverseProgramFactory {
    static constexpr bool merge_per_device_programs = true;
    static constexpr bool pad_per_device_runtime_args = true;

    static tt::tt_metal::WorkloadDescriptor create_workload_descriptor(
        const AllToAllMatmulParams& attrs,
        const AllToAllMatmulInputs& tensor_args,
        std::vector<Tensor>& outputs,
        const ttnn::MeshCoordinateRangeSet& tensor_coords);
};

}  // namespace ttnn::operations::experimental::ccl::all_to_all_matmul
