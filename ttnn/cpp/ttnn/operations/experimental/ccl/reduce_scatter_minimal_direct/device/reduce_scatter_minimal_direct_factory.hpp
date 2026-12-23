// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include "reduce_scatter_minimal_direct_op_device_operation_types.hpp"

#include "ttnn/device_operation.hpp"

#include "ttnn/metal_v2_artifacts.hpp"

#include <tt-metalium/workload/run_args/program_run_args.hpp>

#include <utility>
#include <vector>

namespace ttnn::experimental::prim {

// Page-space geometry of the scatter, for ANY scatter dim and ANY rank.
//
// The tiled input buffer is a row-major array of pages over [d0, ..., d_{rank-3}, Ht, Wt]. Slicing it on
// dim `d` cuts a middle axis of that array, so slice j of every "outer" index (the product of the dims
// before d) is a CONTIGUOUS run of `slice_run_pages` pages starting at j * slice_run_pages, and
// consecutive runs sit `stride_pages` apart. That is the only thing the scatter dim changes: the reader
// walks (run, stride) instead of a hardcoded (slice_Wt, width_tiles) pair, and everything downstream --
// chunking, staging, the output write -- only ever sees the resulting linear page order of a slice.
// The last dim is the degenerate case with stride == one row and run == the slice's width in tiles;
// dim 0 is the other degenerate case with a single run (outer == 1), so the stride is never taken.
struct ReduceScatterDirectGeometry {
    uint32_t single_tile_bytes;        // bytes per tile
    uint32_t tile_granularity;         // tiles per chunk (compute/CB granularity)
    uint32_t interm_tiles_per_packet;  // max tiles carried in one fabric packet
    uint32_t page_bytes;               // staging row width == tile_granularity * single_tile_bytes
    uint32_t pages_per_slice;          // tiles in one slice (== output tiles)
    uint32_t chunks_per_slice;         // ceil(pages_per_slice / tile_granularity)
    uint32_t slice_run_pages;          // contiguous pages of a slice, per outer index
    uint32_t stride_pages;             // input pages between the starts of consecutive runs
};

// Single source of truth for the geometry above, shared by `compute_output_specs` (which sizes staging
// from it) and the program factory (which wires it into the kernels), so the two can never disagree.
ReduceScatterDirectGeometry reduce_scatter_direct_geometry(
    const ReduceScatterMinimalDirectParams& args, const ttnn::Tensor& input_tensor, bool fp32_dest_acc_en);

// Which fabric configurations this op can run on.
//
// Every send is a multi-hop unicast to one of the two ring directions, over a
// RoutingPlaneConnectionManager built as FabricApiType::Linear. The requirement is that the ACTIVE AXIS
// be a TORUS: it wraps, so every destination is reachable by travelling one direction along a single
// fabric dimension, with no turn (a plain 2D mesh resolves to Topology::Mesh and is rejected here).
bool reduce_scatter_direct_fabric_supported(
    const ttnn::MeshDevice& mesh_device,
    tt::tt_fabric::FabricConfig fabric_config,
    tt::tt_fabric::Topology axis_topology);

// Resolves the collective's axis the same way the factory does: the caller's cluster_axis if given,
// else the last axis with more than one device.
uint32_t reduce_scatter_direct_active_axis(const ReduceScatterMinimalDirectParams& args);

// Worker-core selection: one core per link, each owning that link's fwd + bwd connection. Factored out
// so the resolved link count and the core placement are defined in exactly one place.
uint32_t reduce_scatter_direct_num_links(const ReduceScatterMinimalDirectParams& args, uint32_t chunks_per_slice);
std::pair<CoreRangeSet, std::vector<CoreCoord>> reduce_scatter_direct_worker_cores(
    const ReduceScatterMinimalDirectParams& args, ttnn::MeshDevice* mesh_device, uint32_t chunks_per_slice);

// Direct (one-shot) reduce-scatter program factory: one ProgramSpec per coordinate. Returns two tensors -- [0]
// output slice, [1] staging for the incoming contributions.
//
struct ReduceScatterMinimalDirectProgramFactory {
    using tensor_return_value_t = std::vector<Tensor>;

    // Layout of MeshWorkloadArtifacts::global_semaphores. Kept next to the factory so the producer and every
    // consumer index it the same way.
    struct SemaphoreIndex {
        static constexpr size_t arrival_even = 0;  // arrivals of even invocations
        static constexpr size_t arrival_odd = 1;   // arrivals of odd invocations
        static constexpr size_t reader_gen = 2;
        static constexpr size_t writer_gen = 3;
        static constexpr size_t init_sync = 4;
        static constexpr size_t count = 5;
    };

    static ttnn::device_operation::MeshWorkloadArtifacts create_mesh_workload_artifacts(
        const ReduceScatterMinimalDirectParams& operation_attributes,
        const ReduceScatterMinimalDirectInputs& tensor_args,
        tensor_return_value_t& output_tensors,
        const ttnn::MeshCoordinateRangeSet& tensor_coords);

    // Binds the tensors by name: the staging and output may be the caller's persistent tensors.
    static tt::tt_metal::ProgramRunArgs override_runtime_arguments(
        const ReduceScatterMinimalDirectParams& operation_attributes,
        const ReduceScatterMinimalDirectInputs& tensor_args,
        tensor_return_value_t& output_tensors,
        const ttnn::MeshCoordinateRange& range);
};

}  // namespace ttnn::experimental::prim
