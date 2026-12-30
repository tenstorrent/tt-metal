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
#include "converse_planner.hpp"

namespace ttnn::operations::experimental::all_to_all_matmul {

// Converse direction (in_dim=2 -> out_dim=1): every chip multiplies its own tokens of all H heads by the per-head
// weight first, then sends each ring chip its H/n heads' bfloat8_b result over the fabric, straight into that chip's
// L1-interleaved output (worker cores: reader / compute / writer; one fabric_tx core per ring stream: tx reader +
// tx writer). See kernels/converse_*.

// The caller-owned global semaphores (all_to_all_matmul_resources makes them, zero-initialised) live on every worker
// core of the mesh's first sub-device: the ready / done handshake of the fabric_tx cores and one block counter per
// worker head slot (heads_per_core). Every kernel resets what it waited on, so the next call and a trace replay start
// from 0.
tt::tt_metal::CoreRangeSet converse_semaphore_cores(tt::tt_metal::distributed::MeshDevice* mesh_device);

struct ConverseSemaphoreAddrs {
    uint32_t ready_addr = 0;
    uint32_t done_addr = 0;
    std::vector<uint32_t> counter_addrs;  // heads_per_core block counters
};
// Splits AllToAllMatmulParams::semaphore_addresses (ready, done, then the counters).
ConverseSemaphoreAddrs converse_semaphore_addrs(const std::vector<uint32_t>& addresses, uint32_t heads_per_core);

// What every chip's program shares: the geometry, the ring plan (a fabric walk over every chip) and the core plan.
struct ConverseMeshPlan {
    converse::Geometry geom;
    converse::RingPlan ring_plan;
    converse::CorePlan core_plan;
};
ConverseMeshPlan plan_converse(
    const tt::tt_metal::distributed::MeshDevice& mesh_device,
    uint32_t cluster_axis,
    uint32_t num_links,
    const Tensor& input,
    const Tensor& weight,
    bool line = false,
    uint32_t row_blocks = 1);
// The L1 the program's circular buffers take on each program core (the same on every core and chip).
uint64_t converse_cb_bytes_per_core(const ConverseMeshPlan& plan);

// One program per mesh coordinate, merged by the framework into one program for the whole mesh with per-device
// runtime args (ttnn/per_device_program_merge.hpp): every chip runs the same kernels on the same worker and fabric_tx
// cores with the same circular buffers; only runtime-arg values differ (ring position, head tables, read-gate roles,
// fabric routes and connections), and the read-gate semaphore sits on a different core per chip (merged by union).
// The tensor addresses are buffer bindings, patched on a cache hit; the semaphore addresses are attributes (part of
// the key).
struct AllToAllMatmulConverseProgramFactory {
    static constexpr bool merge_per_device_programs = true;
    static constexpr bool pad_per_device_runtime_args = true;

    static tt::tt_metal::WorkloadDescriptor create_workload_descriptor(
        const AllToAllMatmulParams& attrs,
        const AllToAllMatmulInputs& tensor_args,
        std::vector<Tensor>& outputs,
        const ttnn::MeshCoordinateRangeSet& tensor_coords);
};

}  // namespace ttnn::operations::experimental::all_to_all_matmul
