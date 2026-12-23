// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#include "reduce_scatter_minimal_direct_factory.hpp"

#include <tt-metalium/experimental/mesh_device_properties.hpp>
#include <tt-metalium/experimental/fabric/pipeline_builder.hpp>
#include <tt-metalium/experimental/metal2_host_api/fabric_connections_spec.hpp>
#include <tt-metalium/workload/specification/program_spec.hpp>
#include "ttnn/global_semaphore.hpp"
#include "ttnn/operations/ccl/ccl_common.hpp"
#include "ttnn/operations/core/data_movement_kernel/datamovement_kernel_config.hpp"

#include <algorithm>
#include <set>
#include <vector>

namespace ttnn::experimental::prim {

using namespace ::ttnn::ccl;

namespace {
// The experimental ccl library may be a unity build, so this file's names live in a per-source namespace.
namespace CMAKE_UNIQUE_NAMESPACE {
const tt::tt_metal::KernelSpecName READER{"reader"};
const tt::tt_metal::KernelSpecName WRITER{"writer"};
const tt::tt_metal::KernelSpecName REDUCER{"reducer"};
const tt::tt_metal::DFBSpecName SEND_DFB{"send"};              // local input slices queued for the fabric
const tt::tt_metal::DFBSpecName REDUCE_DFB{"reduce"};          // num_devices blocks per chunk (own + arrivals)
const tt::tt_metal::DFBSpecName INVOCATION_DFB{"invocation"};  // the reader's invocation count, for the reducer
const tt::tt_metal::DFBSpecName OUT_DFB{"out"};                // reduced result (compute -> writer)
const tt::tt_metal::TensorParamName INPUT{"input"};
const tt::tt_metal::TensorParamName STAGING{"staging"};
const tt::tt_metal::TensorParamName OUTPUT{"output"};
const tt::tt_metal::GlobalSemaphoreParamName ARRIVAL_EVEN{"arrival_even"};
const tt::tt_metal::GlobalSemaphoreParamName ARRIVAL_ODD{"arrival_odd"};
const tt::tt_metal::GlobalSemaphoreParamName READER_GEN{"reader_gen"};
const tt::tt_metal::GlobalSemaphoreParamName WRITER_GEN{"writer_gen"};
const tt::tt_metal::GlobalSemaphoreParamName INIT_SYNC{"init_sync"};
const tt::tt_metal::experimental::FabricConnectionsSpecName ROUTES{"routes"};
}  // namespace CMAKE_UNIQUE_NAMESPACE
}  // namespace

bool reduce_scatter_direct_fabric_supported(
    const ttnn::MeshDevice& mesh_device,
    tt::tt_fabric::FabricConfig fabric_config,
    tt::tt_fabric::Topology axis_topology) {
    if (!::tt::tt_fabric::is_2d_fabric_config(fabric_config)) {
        return true;  // 1D fabric: the case the kernels were written for
    }
    // See the header: on a 2D fabric the ACTIVE AXIS must be a straight wrapping line of the mesh.
    // cluster_axis already confines the collective to one axis, so the mesh's other extent is irrelevant
    // -- a 2x4 with a torus X axis is four independent 4-rings, each exactly the degenerate case the
    // kernels want. What is NOT allowed is a 1xN logical VIEW that snakes across a larger physical grid:
    // there the "ring" mixes X and Y hops, and 2D destination-node routing cannot agree with our
    // hop-count/direction model. A torus axis_topology is precisely the signal that the axis wraps within
    // its own dimension, so it is the whole test.
    (void)mesh_device;
    return ::tt::tt_fabric::is_ring_or_torus(axis_topology);
}

uint32_t reduce_scatter_direct_active_axis(const ReduceScatterMinimalDirectParams& args) {
    uint32_t active_axis = 0;
    for (uint32_t a = 0; a < 2; ++a) {
        if (args.axis_num_devices[a] > 1) {
            active_axis = a;
        }
    }
    return args.cluster_axis.value_or(active_axis);
}

ReduceScatterDirectGeometry reduce_scatter_direct_geometry(
    const ReduceScatterMinimalDirectParams& args, const ttnn::Tensor& input_tensor, bool fp32_dest_acc_en) {
    const uint32_t num_devices = args.num_devices;
    TT_FATAL(input_tensor.layout() == ttnn::TILE_LAYOUT, "reduce_scatter_minimal_direct requires TILE layout");

    const auto& padded_shape = input_tensor.padded_shape();
    const uint32_t rank = padded_shape.rank();
    TT_FATAL(rank >= 2, "reduce_scatter_minimal_direct requires a rank >= 2 input, got rank {}", rank);
    TT_FATAL(
        args.dim >= 0 && args.dim < static_cast<int32_t>(rank),
        "scatter dim {} out of range for rank {}",
        args.dim,
        rank);
    const uint32_t dim = static_cast<uint32_t>(args.dim);

    // Size of dim `d` in PAGES: the two innermost dims are counted in tiles, the rest in elements.
    const auto tile = input_tensor.tensor_spec().tile();
    const auto dim_pages = [&](uint32_t d) -> uint32_t {
        if (d == rank - 1) {
            return padded_shape[d] / tile.get_width();
        }
        if (d == rank - 2) {
            return padded_shape[d] / tile.get_height();
        }
        return padded_shape[d];
    };

    // Only the two innermost dims can carry tile padding, and scattering a padded dim would hand the
    // last device a slice of padding rather than data -- the op slices in page space.
    TT_FATAL(
        dim < rank - 2 || padded_shape[dim] == input_tensor.logical_shape()[dim],
        "scatter dim {} is tile-padded (logical {} vs padded {}); slice boundaries would not line up with "
        "the logical tensor",
        args.dim,
        input_tensor.logical_shape()[dim],
        padded_shape[dim]);

    const uint32_t dim_size_pages = dim_pages(dim);
    TT_FATAL(
        dim_size_pages % num_devices == 0,
        "scatter dim {} (padded size {}, {} pages) must split into {} whole-page slices",
        args.dim,
        padded_shape[dim],
        dim_size_pages,
        num_devices);

    uint32_t inner_pages = 1;  // pages under one index of the scatter dim
    for (uint32_t d = dim + 1; d < rank; ++d) {
        inner_pages *= dim_pages(d);
    }

    const uint32_t num_input_pages = input_tensor.mesh_buffer().num_pages();
    TT_FATAL(
        num_input_pages % num_devices == 0, "input pages {} must divide num_devices {}", num_input_pages, num_devices);

    const uint32_t single_tile_bytes = input_tensor.mesh_buffer().page_size();
    const uint32_t interm_tiles_per_packet =
        static_cast<uint32_t>(tt::tt_fabric::get_tt_fabric_channel_buffer_size_bytes(*input_tensor.device())) /
        single_tile_bytes;
    const uint32_t max_dst_size = fp32_dest_acc_en ? 4u : 8u;
    const uint32_t tile_granularity = std::min(4u * std::min(4u, interm_tiles_per_packet), max_dst_size);

    const uint32_t pages_per_slice = num_input_pages / num_devices;
    return ReduceScatterDirectGeometry{
        .single_tile_bytes = single_tile_bytes,
        .tile_granularity = tile_granularity,
        .interm_tiles_per_packet = interm_tiles_per_packet,
        .page_bytes = tile_granularity * single_tile_bytes,
        .pages_per_slice = pages_per_slice,
        .chunks_per_slice = (pages_per_slice + tile_granularity - 1) / tile_granularity,
        .slice_run_pages = (dim_size_pages / num_devices) * inner_pages,
        .stride_pages = dim_size_pages * inner_pages,
    };
}

uint32_t reduce_scatter_direct_num_links(const ReduceScatterMinimalDirectParams& args, uint32_t chunks_per_slice) {
    // Clamped to chunks_per_slice so no worker is handed zero chunks.
    return std::min(std::max(1u, args.num_links), chunks_per_slice);
}

std::pair<CoreRangeSet, std::vector<CoreCoord>> reduce_scatter_direct_worker_cores(
    const ReduceScatterMinimalDirectParams& args, ttnn::MeshDevice* mesh_device, uint32_t chunks_per_slice) {
    const uint32_t num_links = reduce_scatter_direct_num_links(args, chunks_per_slice);
    auto [all_core_range, worker_cores_vec] = ttnn::ccl::choose_worker_cores(
        num_links,
        /*num_workers_per_link=*/1,
        mesh_device,
        args.subdevice_id,
        /*core_grid_offset=*/CoreCoord{0, 0},
        args.sub_core_grid);
    TT_FATAL(
        worker_cores_vec.size() == num_links,
        "reduce_scatter_minimal_direct needs {} worker cores (one per link) but got {}",
        num_links,
        worker_cores_vec.size());

    std::set<CoreRange> worker_core_set;
    for (const auto& c : worker_cores_vec) {
        worker_core_set.emplace(c);
    }
    return {CoreRangeSet(worker_core_set), std::move(worker_cores_vec)};
}

////////////////////////////////////////////////////////////////
// Direct (one-shot) reduce-scatter.
//
// Ring devices 0..N-1. Output slice j (on device j) = sum_k X_k^j. Every device sends slice j straight to
// device j as a single multi-hop fabric unicast (num_hops = ring distance, nearest direction), landing in
// device j's staging slot indexed by the SENDER, with a fused atomic inc on the last packet. Once all N-1
// arrival counters have advanced, the destination reduces the N-1 arrivals together with its own slice and
// writes the output. No device ever relays or accumulates another device's partial: latency is one fabric
// traversal instead of the ring's N/2 store-and-forward steps, at ~2.3x the link traffic.
//
// One worker core per fabric link, owning that link's forward AND backward connection, plus a contiguous
// chunk sub-range of every slice (the only place parallelism exists -- every contribution is one hop).
// Staging is double-buffered by invocation parity so a device one invocation ahead cannot clobber data we
// have not reduced yet; see the reader kernel for the full argument.
////////////////////////////////////////////////////////////////

namespace {

// Per-coordinate ProgramSpec. Declared here, defined below create_mesh_workload_artifacts.
ttnn::device_operation::MeshWorkloadArtifacts::PerCoordProgram build_program_spec_at(
    const ReduceScatterMinimalDirectParams& operation_attributes,
    const ttnn::MeshCoordinate& sender_device_coord,
    const ReduceScatterMinimalDirectInputs& tensor_args,
    const std::vector<Tensor>& output_tensors,
    const std::vector<tt::tt_metal::GlobalSemaphore>& sems,
    bool needs_init_sync);

}  // namespace

ttnn::device_operation::MeshWorkloadArtifacts ReduceScatterMinimalDirectProgramFactory::create_mesh_workload_artifacts(
    const ReduceScatterMinimalDirectParams& operation_attributes,
    const ReduceScatterMinimalDirectInputs& tensor_args,
    tensor_return_value_t& output_tensors,
    const ttnn::MeshCoordinateRangeSet& tensor_coords) {
    ttnn::device_operation::MeshWorkloadArtifacts artifacts;

    auto* mesh_device = tensor_args.input_tensor.device();
    auto subdevice_id = operation_attributes.subdevice_id.value_or(mesh_device->get_sub_device_ids().at(0));
    auto available_cores = mesh_device->worker_cores(tt::tt_metal::HalProgrammableCoreType::TENSIX, subdevice_id);
    if (operation_attributes.sub_core_grid.has_value()) {
        available_cores = available_cores.intersection(operation_attributes.sub_core_grid.value());
    }
    ttsl::SmallVector<tt::tt_metal::SubDeviceId> subdevices = {subdevice_id};

    // One arrival counter per invocation parity (a device can run at most one invocation ahead, so it counts
    // into the other one), plus the reader's and writer's private invocation counters. Allocate in L1_SMALL
    // when available. Parked on MeshWorkloadArtifacts, which keeps them for the cached workload. Order is the
    // contract in SemaphoreIndex. Fill the vector before taking references: growing it moves its elements.
    const auto sem_buffer_type = ttnn::ccl::prefer_l1_small_buffer_type(*mesh_device);
    auto& sems = artifacts.global_semaphores;
    sems.reserve(SemaphoreIndex::count);
    for (size_t s = 0; s < SemaphoreIndex::count; ++s) {
        sems.push_back(
            ttnn::global_semaphore::create_global_semaphore(mesh_device, available_cores, 0, sem_buffer_type));
    }
    tt::tt_metal::distributed::Synchronize(*mesh_device, std::nullopt, subdevices);

    const bool needs_init_sync =
        !(tensor_args.persistent_output_tensor.has_value() && tensor_args.persistent_staging_tensor.has_value());

    artifacts.programs.reserve(tensor_coords.coords().size());
    for (const auto& coord : tensor_coords.coords()) {
        artifacts.programs.push_back(
            build_program_spec_at(operation_attributes, coord, tensor_args, output_tensors, sems, needs_init_sync));
    }

    return artifacts;
}

tt::tt_metal::ProgramRunArgs ReduceScatterMinimalDirectProgramFactory::override_runtime_arguments(
    const ReduceScatterMinimalDirectParams& /*operation_attributes*/,
    const ReduceScatterMinimalDirectInputs& tensor_args,
    tensor_return_value_t& output_tensors,
    const ttnn::MeshCoordinateRange& /*range*/) {
    using namespace CMAKE_UNIQUE_NAMESPACE;
    // Tensor args also move the reduce DFB when it is borrowed from the staging shard.
    tt::tt_metal::ProgramRunArgs run_args;
    run_args.tensor_args.emplace(INPUT, tensor_args.input_tensor.mesh_tensor());
    run_args.tensor_args.emplace(OUTPUT, output_tensors.at(0).mesh_tensor());
    run_args.tensor_args.emplace(STAGING, output_tensors.at(1).mesh_tensor());
    return run_args;
}

namespace {

ttnn::device_operation::MeshWorkloadArtifacts::PerCoordProgram build_program_spec_at(
    const ReduceScatterMinimalDirectParams& operation_attributes,
    const ttnn::MeshCoordinate& sender_device_coord,
    const ReduceScatterMinimalDirectInputs& tensor_args,
    const std::vector<Tensor>& output_tensors,
    const std::vector<tt::tt_metal::GlobalSemaphore>& sems,
    bool needs_init_sync) {
    using namespace CMAKE_UNIQUE_NAMESPACE;
    using namespace tt::tt_metal;
    using SemaphoreIndex = ReduceScatterMinimalDirectProgramFactory::SemaphoreIndex;
    const auto& input_tensor = tensor_args.input_tensor;
    const auto& output_tensor = output_tensors.at(0);
    const auto& staging = output_tensors.at(1);
    auto* mesh_device = input_tensor.device();

    const uint32_t axis = reduce_scatter_direct_active_axis(operation_attributes);
    const auto topology = operation_attributes.axis_topology[axis];
    TT_FATAL(
        reduce_scatter_direct_fabric_supported(*mesh_device, operation_attributes.fabric_config, topology),
        "reduce_scatter_minimal_direct needs a 1D fabric, or a 2D fabric that collapses to one wrapping "
        "line (torus axis + 1xN/Nx1 mesh); got fabric {} on a {} mesh with axis topology {}",
        operation_attributes.fabric_config,
        mesh_device->shape(),
        topology);
    TT_FATAL(
        tt::tt_fabric::is_ring_or_torus(topology),
        "reduce_scatter_minimal_direct supports Ring topology only (a line would need per-destination "
        "direction clamping)");

    const uint32_t num_devices = operation_attributes.num_devices;
    const uint32_t device_idx = ::ttnn::ccl::get_linearized_index_from_physical_coord(
        input_tensor, sender_device_coord, operation_attributes.cluster_axis);

    auto fwd_coord =
        ::ttnn::ccl::get_physical_neighbor_from_physical_coord(input_tensor, sender_device_coord, 1, topology, axis);
    auto bwd_coord =
        ::ttnn::ccl::get_physical_neighbor_from_physical_coord(input_tensor, sender_device_coord, -1, topology, axis);
    TT_FATAL(fwd_coord.has_value() && bwd_coord.has_value(), "ring must have both neighbors");

    // Scatter geometry in page space -- the scatter dim only shows up as the (run, stride) pair the
    // reader walks a slice with. See ReduceScatterDirectGeometry.
    const bool fp32_dest_acc_en = (input_tensor.dtype() == tt::tt_metal::DataType::FLOAT32);
    const auto geom = reduce_scatter_direct_geometry(operation_attributes, input_tensor, fp32_dest_acc_en);
    const uint32_t pages_per_slice = geom.pages_per_slice;  // tiles per slice (== output tiles)
    const uint32_t slice_run_pages = geom.slice_run_pages;
    const uint32_t stride_pages = geom.stride_pages;
    const uint32_t single_tile_bytes = geom.single_tile_bytes;
    const uint32_t tile_granularity = geom.tile_granularity;                // tiles per chunk
    const uint32_t interm_tiles_per_packet = geom.interm_tiles_per_packet;  // tiles per fabric packet
    const uint32_t chunks_per_slice = geom.chunks_per_slice;
    TT_FATAL(interm_tiles_per_packet >= 1, "a tile must fit in a fabric packet");
    const uint32_t dram_alignment = tt::tt_metal::experimental::get_device_properties(*mesh_device).dram_alignment();
    TT_FATAL(
        geom.page_bytes % dram_alignment == 0,
        "staging page_bytes {} must be a multiple of DRAM alignment {}",
        geom.page_bytes,
        dram_alignment);

    // --- Core selection: one worker core per link. Unlike the store-and-forward ring op there is no
    // per-direction core: a contribution's direction is a property of its DESTINATION, so a single worker
    // owns both of its link's connections and fans out to every destination itself. Placement is
    // deterministic, so worker `link` sits at the same logical coords on every device -- which is what lets
    // a sender target the mirror core's staging slot + arrival counter without any exchange.
    const uint32_t num_links = reduce_scatter_direct_num_links(operation_attributes, chunks_per_slice);
    auto [worker_core_range, worker_cores_vec] =
        reduce_scatter_direct_worker_cores(operation_attributes, mesh_device, chunks_per_slice);

    // Chunk partition across the per-link workers: worker l gets base_chunks (+1 for the first `extra`).
    // Only a slice's very last chunk can be partial, so only the last worker's tile_count is ever clipped.
    const uint32_t base_chunks = chunks_per_slice / num_links;
    const uint32_t extra_chunks = chunks_per_slice % num_links;

    // --- Circular buffers (real-tile granularity).
    //
    // ARRIVALS_IN_CB (staging is L1-sharded): cb_reduce IS this core's staging shard, so a sender's fabric
    // packet lands directly in the slot the reducer unpacks from and nothing reads staging on the receive
    // side. That forces the shard's exact geometry -- 2 parity halves x chunks_per_slice chunks x
    // num_devices blocks x tile_granularity tiles -- since the CB read pointer advances one N-block group
    // per chunk and the parity half is reached as a constant tile-index offset on top of it.
    //
    // Otherwise cb_reduce is an ordinary double-buffered CB the reader fills by reading staging over the
    // NoC (the fallback for shapes whose shard will not fit one core).
    const bool arrivals_in_cb = staging.memory_config().memory_layout() == TensorMemoryLayout::HEIGHT_SHARDED;
    const uint32_t half_stride_tiles = chunks_per_slice * num_devices * tile_granularity;
    const uint32_t cb_reduce_pages = arrivals_in_cb ? 2 * half_stride_tiles : 2 * num_devices * tile_granularity;
    // The parity offset every kernel applies. Zero off the aliased path: there cb_reduce is an ordinary
    // two-group CB with no parity halves to choose between, and a non-zero offset would push the reader
    // and the reducer clean off the end of it on odd invocations.
    const uint32_t parity_stride_tiles = arrivals_in_cb ? half_stride_tiles : 0u;

    const uint32_t cb_page_size = single_tile_bytes;
    tt::DataFormat df = tt::tt_metal::datatype_to_dataformat_converter(input_tensor.dtype());
    if (arrivals_in_cb) {
        TT_FATAL(
            staging.mesh_buffer().aligned_page_size() * staging.buffer()->shard_spec().shape()[0] ==
                cb_reduce_pages * cb_page_size,
            "sharded staging shard ({} rows x {} B) must be exactly the reduce CB ({} tiles x {} B); the "
            "staging spec and the factory disagree on the shard geometry",
            staging.buffer()->shard_spec().shape()[0],
            staging.mesh_buffer().aligned_page_size(),
            cb_reduce_pages,
            cb_page_size);
    }
    ProgramSpec spec{.name = "reduce_scatter_minimal_direct"};
    spec.dataflow_buffers = {
        DataflowBufferSpec{
            .unique_id = SEND_DFB,
            .entry_size = cb_page_size,
            .num_entries = 2 * tile_granularity,
            .data_format_metadata = df},
        DataflowBufferSpec{
            .unique_id = OUT_DFB,
            .entry_size = cb_page_size,
            .num_entries = 2 * tile_granularity,
            .data_format_metadata = df},
        // One word: the reducer reads it with read_tile_value and never unpacks it.
        DataflowBufferSpec{
            .unique_id = INVOCATION_DFB,
            .entry_size = tt::tt_metal::experimental::get_device_properties(*mesh_device).node_local_mem_alignment(),
            .num_entries = 1,
            .data_format_metadata = tt::DataFormat::RawUInt32},
        // On the aliased path the reduce DFB IS this core's staging shard, so it is backed by the staging buffer
        DataflowBufferSpec{
            .unique_id = REDUCE_DFB,
            .entry_size = cb_page_size,
            .num_entries = cb_reduce_pages,
            .data_format_metadata = df,
            .borrowed_from = arrivals_in_cb ? std::optional<TensorParamName>(STAGING) : std::nullopt},
    };
    spec.tensor_parameters = {
        TensorParameter{.unique_id = INPUT, .spec = input_tensor.tensor_spec()},
        TensorParameter{.unique_id = STAGING, .spec = staging.tensor_spec()},
        TensorParameter{.unique_id = OUTPUT, .spec = output_tensor.tensor_spec()},
    };
    spec.global_semaphore_parameters = {
        GlobalSemaphoreParameter{.unique_id = ARRIVAL_EVEN},
        GlobalSemaphoreParameter{.unique_id = ARRIVAL_ODD},
        GlobalSemaphoreParameter{.unique_id = READER_GEN},
        GlobalSemaphoreParameter{.unique_id = WRITER_GEN},
        GlobalSemaphoreParameter{.unique_id = INIT_SYNC},
    };

    // --- Destination order: farthest ring distance first, since a destination cannot start reducing until
    // its last contribution lands. Direction is whichever way round the ring is shorter (ties -> forward,
    // which also puts an even ring's antipode on the forward link).
    struct Dest {
        uint32_t slice;  // destination device == the input slice it wants
        uint32_t conn;   // 0 = forward connection, 1 = backward
        uint32_t hops;
        // Destination chip/mesh, for 2D fabric. 1D routing takes the distance from the packet header's
        // hop count, but a 2D fabric routes by DESTINATION NODE, so the header carries a route programmed
        // with fabric_set_unicast_route (see the writer). Resolved here because only the host knows the
        // ring's physical layout.
        uint32_t chip_id;
        uint32_t mesh_id;
    };
    std::vector<Dest> dests;
    dests.reserve(num_devices - 1);
    for (uint32_t j = 0; j < num_devices; ++j) {
        if (j == device_idx) {
            continue;
        }
        const uint32_t fwd_hops = (j + num_devices - device_idx) % num_devices;
        const uint32_t bwd_hops = (device_idx + num_devices - j) % num_devices;
        const bool use_fwd = fwd_hops <= bwd_hops;
        const uint32_t hops = use_fwd ? fwd_hops : bwd_hops;
        // Walk `hops` steps in the chosen direction to land on device j's coordinate.
        const auto dest_coord = ::ttnn::ccl::get_physical_neighbor_from_physical_coord(
            input_tensor,
            sender_device_coord,
            use_fwd ? static_cast<int>(hops) : -static_cast<int>(hops),
            topology,
            axis);
        TT_FATAL(dest_coord.has_value(), "ring neighbour {} hops away must exist", hops);
        const auto dest_node = mesh_device->get_fabric_node_id(*dest_coord);
        dests.push_back(Dest{j, use_fwd ? 0u : 1u, hops, dest_node.chip_id, static_cast<uint32_t>(*dest_node.mesh_id)});
    }
    // On a 2D fabric, WE do not get to choose the direction. Our ring arithmetic above picks the shorter way round,
    // which for an even ring's antipode (and anywhere the table breaks a tie the other way) can disagree.
    // So on 2D, re-derive conn from the fabric's own answer. Purely a direction fix -- `hops` stays as
    // computed, since 2D ignores it and 1D never reaches this block.
    if (::tt::tt_fabric::is_2d_fabric_config(operation_attributes.fabric_config)) {
        const auto self_node = mesh_device->get_fabric_node_id(sender_device_coord);
        const auto fwd_dir = tt::tt_fabric::pipeline_get_forwarding_direction(
            *mesh_device, self_node, mesh_device->get_fabric_node_id(*fwd_coord));
        const auto bwd_dir = tt::tt_fabric::pipeline_get_forwarding_direction(
            *mesh_device, self_node, mesh_device->get_fabric_node_id(*bwd_coord));

        auto assert_single_hop = [&](const ttnn::MeshCoordinate& neighbor_coord,
                                     const std::optional<tt::tt_fabric::RoutingDirection>& dir,
                                     const char* which) {
            const auto neighbor = mesh_device->get_fabric_node_id(neighbor_coord);
            TT_FATAL(
                dir.has_value(),
                "reduce_scatter_minimal_direct: no fabric route to the {} ring neighbour (chip {})",
                which,
                neighbor.chip_id);
            const auto neighbors = tt::tt_fabric::pipeline_get_chip_neighbors(*mesh_device, self_node, *dir);
            const auto it = neighbors.find(*neighbor.mesh_id);
            const bool adjacent = it != neighbors.end() &&
                                  std::find(it->second.begin(), it->second.end(), neighbor.chip_id) != it->second.end();
            TT_FATAL(
                adjacent,
                "reduce_scatter_minimal_direct: the {} ring neighbour (chip {}) is not one hop away in "
                "direction {}, so the active axis does not physically wrap even though its topology reports "
                "as a torus. This happens when the mesh VIEW's axis order does not match the fabric "
                "dimension the torus config wraps -- e.g. this 2x4 box opened as 4x2 under TORUS_Y. Open "
                "the mesh so the collective's axis is the dimension the config actually wraps.",
                which,
                neighbor.chip_id,
                static_cast<int>(*dir));
        };
        assert_single_hop(*fwd_coord, fwd_dir, "forward");
        assert_single_hop(*bwd_coord, bwd_dir, "backward");

        for (auto& d : dests) {
            const auto dir = tt::tt_fabric::pipeline_get_forwarding_direction(
                *mesh_device, self_node, tt::tt_fabric::FabricNodeId(tt::tt_fabric::MeshId{d.mesh_id}, d.chip_id));
            TT_FATAL(
                dir.has_value(),
                "no fabric route from this device to ring member {} (chip {}) on a 2D fabric",
                d.slice,
                d.chip_id);
            if (fwd_dir.has_value() && *dir == *fwd_dir) {
                d.conn = 0;
            } else if (bwd_dir.has_value() && *dir == *bwd_dir) {
                d.conn = 1;
            } else {
                TT_THROW(
                    "reduce_scatter_minimal_direct: the fabric routes to ring member {} (chip {}) via direction "
                    "{}, which is neither of this device's ring-neighbour directions (fwd {}, bwd {}). The ring "
                    "is not a straight line in one fabric dimension, so destination-node routing cannot follow "
                    "it.",
                    d.slice,
                    d.chip_id,
                    static_cast<int>(*dir),
                    fwd_dir.has_value() ? std::to_string(static_cast<int>(*fwd_dir)) : std::string("none"),
                    bwd_dir.has_value() ? std::to_string(static_cast<int>(*bwd_dir)) : std::string("none"));
            }
        }
    }
    std::stable_sort(dests.begin(), dests.end(), [](const Dest& a, const Dest& b) { return a.hops > b.hops; });
    const bool uses_backward = std::any_of(dests.begin(), dests.end(), [](const Dest& d) { return d.conn == 1; });
    const uint32_t num_connections = uses_backward ? 2u : 1u;

    // Start-barrier multicast ranges, derived from the same destination split so they cannot drift from
    // it: nearest-direction routing gives each direction a set of hops that is contiguous from 1, so a
    // direction's range is just its destination count, and the two together cover every peer exactly once.
    uint32_t mcast_range[2] = {0u, 0u};
    uint32_t max_hops[2] = {0u, 0u};
    for (const auto& d : dests) {
        ++mcast_range[d.conn];
        max_hops[d.conn] = std::max(max_hops[d.conn], d.hops);
    }
    // 1D only: on 2D the barrier sends one unicast per peer (reusing the data path's per-destination
    // routes), so it needs no contiguous hop ranges -- and the direction fix-up above can legitimately
    // split the destinations in a way these would reject.
    if (!::tt::tt_fabric::is_2d_fabric_config(operation_attributes.fabric_config)) {
        for (uint32_t c = 0; c < 2; ++c) {
            TT_FATAL(
                mcast_range[c] == max_hops[c],
                "start-barrier multicast assumes direction {}'s destinations are hops 1..{} with no gaps, but the "
                "{} destinations routed that way reach out to {} hops",
                c,
                mcast_range[c],
                mcast_range[c],
                max_hops[c]);
        }
        TT_FATAL(
            mcast_range[1] == 0 || num_connections == 2,
            "start barrier would multicast backward on a connection that was never opened");
    }

    // --- Kernels and run args ---
    const uint32_t num_dests = num_devices - 1;
    constexpr const char* kernel_dir =
        "ttnn/cpp/ttnn/operations/experimental/ccl/reduce_scatter_minimal_direct/device/kernels/";
    const auto global_sem = [](const GlobalSemaphoreParamName& name) {
        return GlobalSemaphoreBinding{.global_semaphore_parameter_name = name, .accessor_name = name.get()};
    };
    spec.kernels.push_back(KernelSpec{
        .unique_id = READER,
        .source = std::string(kernel_dir) + "reduce_scatter_minimal_direct_reader.cpp",
        .dfb_bindings =
            {ProducerOf(SEND_DFB, "send"), ProducerOf(REDUCE_DFB, "reduce"), ProducerOf(INVOCATION_DFB, "invocation")},
        .tensor_bindings =
            {TensorBinding{.tensor_parameter_name = INPUT, .accessor_name = "input"},
             TensorBinding{.tensor_parameter_name = STAGING, .accessor_name = "staging"}},
        .global_semaphore_bindings = {global_sem(ARRIVAL_EVEN), global_sem(ARRIVAL_ODD), global_sem(READER_GEN)},
        .compile_time_args =
            {{"tile_bytes", single_tile_bytes},
             {"tile_granularity", tile_granularity},
             {"chunks_per_slice", chunks_per_slice},
             {"slice_run_pages", slice_run_pages},
             {"stride_pages", stride_pages},
             {"num_devices", num_devices},
             {"arrivals_in_cb", static_cast<uint32_t>(arrivals_in_cb)},
             {"half_stride_tiles", parity_stride_tiles}},
        .runtime_arg_schema =
            {.runtime_arg_names = {"chunk_start", "chunk_count", "tile_start", "tile_count"},
             .common_runtime_arg_names = {"device_idx"},
             .common_runtime_array_args = {{.name = "dest_slices", .size = num_dests}}},
        .hw_config = ttnn::create_reader_datamovement_config(),
    });
    KernelSpec writer{
        .unique_id = WRITER,
        .source = std::string(kernel_dir) + "reduce_scatter_minimal_direct_writer.cpp",
        .dfb_bindings = {ConsumerOf(SEND_DFB, "send"), ConsumerOf(OUT_DFB, "out")},
        .tensor_bindings =
            {TensorBinding{.tensor_parameter_name = STAGING, .accessor_name = "staging"},
             TensorBinding{.tensor_parameter_name = OUTPUT, .accessor_name = "output"}},
        .global_semaphore_bindings =
            {global_sem(ARRIVAL_EVEN), global_sem(ARRIVAL_ODD), global_sem(WRITER_GEN), global_sem(INIT_SYNC)},
        .compile_time_args =
            {{"tile_bytes", single_tile_bytes},
             {"tile_granularity", tile_granularity},
             {"chunks_per_slice", chunks_per_slice},
             {"num_devices", num_devices},
             {"interm_tiles_per_packet", interm_tiles_per_packet},
             {"arrivals_in_cb", static_cast<uint32_t>(arrivals_in_cb)},
             {"half_stride_tiles", parity_stride_tiles},
             {"needs_init_sync", static_cast<uint32_t>(needs_init_sync)}},
        .runtime_arg_schema =
            {.runtime_arg_names =
                 {"chunk_start",
                  "chunk_count",
                  "tile_start",
                  "tile_count",
                  "peer_core_x",
                  "peer_core_y",
                  "staging_shard_id"},
             .common_runtime_arg_names = {"device_idx", "fwd_mcast_range", "bwd_mcast_range"},
             .common_runtime_array_args =
                 {{.name = "dest_conn", .size = num_dests},
                  {.name = "dest_hops", .size = num_dests},
                  {.name = "dest_block", .size = num_dests},
                  {.name = "dest_chip", .size = num_dests},
                  {.name = "dest_mesh", .size = num_dests}}},
        .hw_config = ttnn::create_writer_datamovement_config(),
    };
    writer.advanced_options.fabric_connection_bindings.push_back(tt::tt_metal::experimental::FabricConnectionBinding{
        .fabric_connections_spec_name = ROUTES, .accessor_name = "routes"});
    spec.kernels.push_back(std::move(writer));
    // The legacy factory's default unpack mode for the FP32 operands.
    ComputeHardwareConfig reducer_hw{.enable_32_bit_dest = fp32_dest_acc_en};
    if (fp32_dest_acc_en) {
        reducer_hw.unpack_modes[REDUCE_DFB] = UnpackMode::UnpackToSrc;
    }
    spec.kernels.push_back(KernelSpec{
        .unique_id = REDUCER,
        .source = std::string(kernel_dir) + "reduce_scatter_minimal_direct_compute.cpp",
        .dfb_bindings =
            {ConsumerOf(REDUCE_DFB, "reduce"), ConsumerOf(INVOCATION_DFB, "invocation"), ProducerOf(OUT_DFB, "out")},
        .compile_time_args =
            {{"tile_granularity", tile_granularity},
             {"num_devices", num_devices},
             {"half_stride_tiles", parity_stride_tiles}},
        .runtime_arg_schema = {.runtime_arg_names = {"chunk_count", "tile_count"}},
        // MUST match the geometry's value (it halves max_dst_size 8 -> 4); the default is false, which would
        // accumulate FLOAT32 in bf16-precision dest registers.
        .hw_config = std::move(reducer_hw),
    });
    spec.work_units = {WorkUnitSpec{
        .name = "reduce_scatter_minimal_direct",
        .kernels = {READER, WRITER, REDUCER},
        .target_nodes = worker_core_range}};

    ProgramRunArgs run_args;
    run_args.tensor_args = {
        {INPUT, input_tensor.mesh_tensor()}, {STAGING, staging.mesh_tensor()}, {OUTPUT, output_tensor.mesh_tensor()}};
    run_args.global_semaphore_args = {
        {ARRIVAL_EVEN, std::cref(sems[SemaphoreIndex::arrival_even])},
        {ARRIVAL_ODD, std::cref(sems[SemaphoreIndex::arrival_odd])},
        {READER_GEN, std::cref(sems[SemaphoreIndex::reader_gen])},
        {WRITER_GEN, std::cref(sems[SemaphoreIndex::writer_gen])},
        {INIT_SYNC, std::cref(sems[SemaphoreIndex::init_sync])},
    };

    // Per destination, in send order: its slice, connection (0 = forward, 1 = backward), hop count, our block
    // index in its N-block reduce group, and its chip/mesh for a 2D fabric. The destination lays its blocks out
    // as [own, then every other device in ascending order], so a source before it shifts up by one. Only the
    // aliased path reads the blocks (off it, the sender indexes staging by source directly).
    std::vector<uint32_t> dest_slices, dest_conn, dest_hops, dest_block, dest_chip, dest_mesh;
    for (const auto& d : dests) {
        dest_slices.push_back(d.slice);
        dest_conn.push_back(d.conn);
        dest_hops.push_back(d.hops);
        dest_block.push_back(device_idx < d.slice ? device_idx + 1 : device_idx);
        dest_chip.push_back(d.chip_id);
        dest_mesh.push_back(d.mesh_id);
    }
    KernelRunArgs reader_run_args{.kernel = READER};
    reader_run_args.common_runtime_arg_values = {{"device_idx", device_idx}};
    reader_run_args.common_runtime_array_arg_values = {{"dest_slices", dest_slices}};
    KernelRunArgs writer_run_args{.kernel = WRITER};
    writer_run_args.common_runtime_arg_values = {
        {"device_idx", device_idx}, {"fwd_mcast_range", mcast_range[0]}, {"bwd_mcast_range", mcast_range[1]}};
    writer_run_args.common_runtime_array_arg_values = {
        {"dest_conn", dest_conn},
        {"dest_hops", dest_hops},
        {"dest_block", dest_block},
        {"dest_chip", dest_chip},
        {"dest_mesh", dest_mesh}};
    KernelRunArgs reducer_run_args{.kernel = REDUCER};

    // On the aliased path a sender writes into the mirror core's staging shard, which has the same shard id.
    std::vector<uint32_t> staging_shard_ids(num_links, 0u);
    if (arrivals_in_cb) {
        const auto& staging_shard_cores = staging.buffer()->buffer_distribution_spec()->cores();
        for (uint32_t link = 0; link < num_links; ++link) {
            const auto it = std::find(staging_shard_cores.begin(), staging_shard_cores.end(), worker_cores_vec[link]);
            TT_FATAL(it != staging_shard_cores.end(), "worker core {} holds no staging shard", worker_cores_vec[link]);
            staging_shard_ids[link] = static_cast<uint32_t>(std::distance(staging_shard_cores.begin(), it));
        }
    }

    Table<NodeCoord, uint32_t> fabric_links;
    for (uint32_t link = 0; link < num_links; ++link) {
        const CoreCoord core = worker_cores_vec[link];
        const uint32_t chunk_start = link * base_chunks + std::min(link, extra_chunks);
        const uint32_t chunk_count = base_chunks + (link < extra_chunks ? 1u : 0u);
        const uint32_t tile_start = chunk_start * tile_granularity;
        const uint32_t tile_count = std::min(chunk_count * tile_granularity, pages_per_slice - tile_start);
        // Mirror core: deterministic placement means the peer's worker `link` is at these same coords.
        const CoreCoord peer_core = mesh_device->worker_core_from_logical_core(core);

        AddRuntimeArgsForNode(
            reader_run_args.runtime_arg_values,
            core,
            {{"chunk_start", chunk_start},
             {"chunk_count", chunk_count},
             {"tile_start", tile_start},
             {"tile_count", tile_count}});
        AddRuntimeArgsForNode(
            reducer_run_args.runtime_arg_values, core, {{"chunk_count", chunk_count}, {"tile_count", tile_count}});
        AddRuntimeArgsForNode(
            writer_run_args.runtime_arg_values,
            core,
            {{"chunk_start", chunk_start},
             {"chunk_count", chunk_count},
             {"tile_start", tile_start},
             {"tile_count", tile_count},
             {"peer_core_x", static_cast<uint32_t>(peer_core.x)},
             {"peer_core_y", static_cast<uint32_t>(peer_core.y)},
             {"staging_shard_id", staging_shard_ids[link]}});
        fabric_links.emplace(core, link);
    }
    run_args.kernel_run_args = {std::move(reader_run_args), std::move(writer_run_args), std::move(reducer_run_args)};

    // Fabric connections: 0 = forward neighbour, 1 = backward, both on this worker's own routing plane so the
    // links stay independent. On a 2D fabric a target is the peer itself; on a 1D fabric it is the direction of
    // the neighbour, as legacy append_routing_plane_connection_manager_rt_args resolved them.
    const auto sender_fabric_node_id = mesh_device->get_fabric_node_id(sender_device_coord);
    std::vector<tt::tt_fabric::FabricNodeId> peers = {mesh_device->get_fabric_node_id(*fwd_coord)};
    if (uses_backward) {
        peers.push_back(mesh_device->get_fabric_node_id(*bwd_coord));
    }
    tt::tt_metal::experimental::FabricTargets targets;
    if (::tt::tt_fabric::is_2d_fabric_config(operation_attributes.fabric_config)) {
        targets = tt::tt_metal::experimental::Fabric2DTargets(peers);
    } else {
        tt::tt_metal::experimental::Fabric1DTargets directions;
        for (const auto& peer : peers) {
            const auto direction =
                tt::tt_fabric::pipeline_get_forwarding_direction(*mesh_device, sender_fabric_node_id, peer);
            TT_FATAL(
                direction.has_value(), "no fabric route from {} to ring neighbour {}", sender_fabric_node_id, peer);
            directions.push_back(*direction);
        }
        targets = std::move(directions);
    }
    spec.advanced_options.fabric_connections.push_back(tt::tt_metal::experimental::FabricConnectionsSpec{
        .unique_id = ROUTES, .targets = std::move(targets), .links = std::move(fabric_links)});

    return {
        .range = ttnn::MeshCoordinateRange(sender_device_coord),
        .spec = std::move(spec),
        .run_params = std::move(run_args),
    };
}

}  // namespace

}  // namespace ttnn::experimental::prim
