// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#include "all_gather_unicast_factory.hpp"
#include "all_gather_device_operation.hpp"
#include "all_gather_factory_common.hpp"

#include <algorithm>
#include <map>
#include <set>
#include <string>

#include <fmt/format.h>
#include <tt-metalium/execution/distributed.hpp>
#include <tt-metalium/experimental/fabric/fabric.hpp>
#include <tt-metalium/experimental/metal2_host_api/fabric_connections_spec.hpp>
#include <tt-metalium/experimental/metal2_host_api/fabric_mux_spec.hpp>
#include <tt-metalium/utils/math.hpp>
#include <tt-metalium/workload/run_args/program_run_args.hpp>
#include <tt-metalium/workload/specification/program_spec.hpp>
#include "ttnn/global_semaphore.hpp"
#include "ttnn/operations/ccl/ccl_common.hpp"
#include "ttnn/operations/ccl/common/host/moe_utils.hpp"
#include "ttnn/operations/core/data_movement_kernel/datamovement_kernel_config.hpp"

namespace ttnn::operations::ccl {

using namespace ::ttnn::ccl;

namespace {

////////////////////////////////////////////////////////////////
// Store-and-forward AllGather (line/ring over a single mesh axis; for Fabric 1D and 2D)
//
// Every device relays contributions to its neighbor one hop at a time; a contribution reaches far devices by being
// re-forwarded at each hop. Forward and backward directions run on separate cores. Per direction: the reader
// (CB producer, no fabric) reads iteration 0 from local input and later iterations from what upstream relayed
// into our output; the writer (CB consumer) unicasts each packet one hop to the neighbor's output (same
// address on every device). Direction/topology are runtime args, so the reader is one kernel on all worker cores,
// and the writer one per link and direction, since each binds its own fabric mux or connection. Two semaphores:
// barrier_sem (init handshake) and data_valid_sem (relay gate + completion). Terms (relay, slice, iteration, antipode,
// ...): the glossary in shared_with_host/all_gather_walk.hpp.
////////////////////////////////////////////////////////////////

// The unicast cores, flat per link: [dir 0: cores_per_dir][dir 1: cores_per_dir]. Each direction's cores sit on one
// core row where the grid allows, directions on distinct rows first, then rows double up; otherwise they keep
// choose_worker_cores' row-major order, which also sets the core count. Much of a direction's traffic runs along its
// row's NOC links (reads into its workers, packets to its mux and on to ethernet), so directions sharing a row share
// that bandwidth, and the row-major order can put three on one row. mux_in_middle: each direction's first core (its
// mux) swaps with its middle one.
std::vector<CoreCoord> place_unicast_cores(
    const AllGatherParams& operation_attributes,
    distributed::MeshDevice* mesh_device,
    const CoreRangeSet& available_cores,
    uint32_t num_links,
    uint32_t cores_per_dir,
    bool mux_in_middle) {
    const uint32_t num_cores_per_link = 2 * cores_per_dir;
    auto cores = std::get<1>(ttnn::ccl::choose_worker_cores(
        num_links,
        num_cores_per_link,
        mesh_device,
        operation_attributes.subdevice_id,
        /*core_grid_offset=*/CoreCoord{0, 0},
        operation_attributes.sub_core_grid));
    TT_FATAL(
        cores.size() == static_cast<size_t>(num_links) * num_cores_per_link,
        "all_gather needs {} worker cores ({} links x {} cores/link) but only {} are available; provide a larger "
        "sub_core_grid.",
        static_cast<size_t>(num_links) * num_cores_per_link,
        num_links,
        num_cores_per_link,
        cores.size());

    std::map<uint32_t, std::vector<CoreCoord>> free_by_row;
    for (const auto& core : corerange_to_cores(available_cores, std::nullopt, /*row_wise=*/true)) {
        free_by_row[core.y].push_back(core);
    }
    for (auto& [y, free] : free_by_row) {
        std::sort(free.begin(), free.end(), [](const CoreCoord& a, const CoreCoord& b) { return a.x < b.x; });
    }
    std::vector<CoreCoord> grouped;
    grouped.reserve(cores.size());
    for (bool progress = true; progress && grouped.size() < cores.size();) {
        progress = false;
        for (auto& [y, free] : free_by_row) {
            if (grouped.size() < cores.size() && free.size() >= cores_per_dir) {
                grouped.insert(grouped.end(), free.begin(), free.begin() + cores_per_dir);
                free.erase(free.begin(), free.begin() + cores_per_dir);
                progress = true;
            }
        }
    }
    if (grouped.size() == cores.size()) {
        cores = std::move(grouped);
    }
    if (mux_in_middle) {
        for (size_t g = 0; g + cores_per_dir <= cores.size(); g += cores_per_dir) {
            std::swap(cores[g], cores[g + (cores_per_dir / 2)]);
        }
    }
    return cores;
}

ttnn::device_operation::MeshWorkloadArtifacts::PerCoordProgram build_unicast_program_at(
    const AllGatherParams& operation_attributes,
    const ttnn::MeshCoordinate& sender_device_coord,
    const AllGatherInputs& tensor_args,
    const Tensor& output_tensor,
    const tt::tt_metal::GlobalSemaphore& barrier_sem,
    const tt::tt_metal::GlobalSemaphore& data_valid_sem,
    const CoreRangeSet& available_cores) {
    using tt::tt_metal::AddRuntimeArgsForNode;
    using tt::tt_metal::DFBBinding;
    using tt::tt_metal::DFBEndpointType;
    using tt::tt_metal::GlobalSemaphoreBinding;
    using tt::tt_metal::GlobalSemaphoreParameter;
    using tt::tt_metal::GlobalSemaphoreParamName;
    using tt::tt_metal::KernelRunArgs;
    using tt::tt_metal::KernelSpec;
    using tt::tt_metal::KernelSpecName;
    using tt::tt_metal::TensorBinding;
    using tt::tt_metal::TensorParameter;
    using tt::tt_metal::TensorParamName;

    const KernelSpecName READER{"reader"};
    const tt::tt_metal::DFBSpecName IN0{"in0"};
    const TensorParamName INPUT{"input"};
    const TensorParamName OUTPUT{"output"};
    const GlobalSemaphoreParamName BARRIER{"barrier"};
    const GlobalSemaphoreParamName DATA_VALID{"data_valid"};

    const auto& input_tensor = tensor_args.input_tensor;
    TT_FATAL(input_tensor.is_allocated(), "all_gather unicast requires an allocated input buffer");
    TT_FATAL(output_tensor.is_allocated(), "all_gather unicast requires an allocated output buffer");
    auto* mesh_device = input_tensor.device();

    ////////////////////////////////////////////////////////////////
    // Fabric setup
    ////////////////////////////////////////////////////////////////

    TT_FATAL(!operation_attributes.is_true_2d(), "all_gather unicast algorithm does not support true 2D topologies");

    const uint32_t axis = operation_attributes.get_1d_axis();
    const auto topology = operation_attributes.axis_topology[axis];
    const bool is_ring = tt::tt_fabric::is_ring_or_torus(topology);

    const uint32_t num_devices = operation_attributes.num_devices;
    const uint32_t device_idx = ::ttnn::ccl::get_linearized_index_from_physical_coord(
        input_tensor, sender_device_coord, operation_attributes.cluster_axis);

    auto fwd_coord =
        ::ttnn::ccl::get_physical_neighbor_from_physical_coord(input_tensor, sender_device_coord, 1, topology, axis);
    auto bwd_coord =
        ::ttnn::ccl::get_physical_neighbor_from_physical_coord(input_tensor, sender_device_coord, -1, topology, axis);

    // Iterations a direction runs on a device (contributions it sends): ring -> N/2; line fwd -> d+1, bwd -> N-d; 0 at
    // a dead endpoint.
    auto relay_iters = [&](uint32_t idx, bool is_forward) -> uint32_t {
        if (is_ring) {
            return num_devices / 2;
        }
        return is_forward ? (idx + 1 < num_devices ? idx + 1 : 0) : (idx > 0 ? num_devices - idx : 0);
    };
    const uint32_t fwd_iters = relay_iters(device_idx, true);
    const uint32_t bwd_iters = relay_iters(device_idx, false);
    TT_FATAL(fwd_iters > 0 || bwd_iters > 0, "device participates in neither direction");

    // Even-sized ring: for load balancing, a contribution reaches its antipode as two halves, one over each direction.
    const bool ring_even_split = is_ring && (num_devices % 2 == 0);

    const uint32_t packet_size = operation_attributes.packet_size;

    const auto walk_geometry = compute_walk_geometry(
        input_tensor,
        output_tensor.tensor_spec(),
        operation_attributes.dim_from_end,
        num_devices,
        packet_size,
        unicast_relay_reads_output(is_ring, num_devices));
    TT_FATAL(
        walk_geometry.has_value(),
        "all_gather unicast cannot cut {} B input pages and {} B output pages on the read alignment of every buffer it "
        "reads",
        input_tensor.mesh_buffer().page_size(),
        output_tensor.mesh_buffer().page_size());
    const all_gather_walk::WalkGeometry& geo = *walk_geometry;
    const uint32_t unit_bytes = geo.unit_bytes;
    const uint32_t num_elements = num_walk_elements(geo, input_tensor);
    const uint32_t packet_cap = compute_packet_cap(geo, output_tensor);

    ////////////////////////////////////////////////////////////////
    // Core selection
    //
    // Each link runs two directions: forward (dir 0) and backward (dir 1). One worker per direction connects straight
    // to the fabric router. More workers can't each open a direct connection (an ERISC exposes one worker sender
    // channel per direction), so they share a fabric mux: one mux core per direction per link owns the connection and
    // multiplexes their traffic.
    //
    // Flat layout, per link (no mux with one worker per direction):
    //   [dir 0: mux, worker 0 .. worker W-1][dir 1: mux, worker 0 .. worker W-1]
    ////////////////////////////////////////////////////////////////

    // Fit to the available cores: links drop only when one worker per direction per link does not fit, and then each
    // keeps one worker; otherwise the workers shrink (below).
    const uint32_t num_available_cores = available_cores.num_cores();
    const uint32_t wanted_links = operation_attributes.axis_num_links[axis];
    uint32_t num_links = wanted_links;
    if (num_links * unicast_cores_per_link(1) > num_available_cores) {
        num_links = num_available_cores / unicast_cores_per_link(1);
        TT_FATAL(
            num_links > 0,
            "all_gather needs at least {} worker cores but only {} are available; provide a larger sub_core_grid.",
            unicast_cores_per_link(1),
            num_available_cores);
    }

    // Arch-dependent settings: the uncalibrated arch's values, then each calibrated arch's. The rules inside an arch
    // stay keyed on bytes, packets and links.
    const uint64_t input_bytes = static_cast<uint64_t>(num_elements) * geo.element_units * unit_bytes;
    const uint64_t busiest_link_packets =
        tt::div_up(input_bytes * (num_devices - 1), uint64_t{is_ring ? 2u : 1u} * std::max(1u, num_links) * packet_cap);
    uint32_t workers_per_dir = 1;  // worker cores per direction per link
    bool mux_in_middle = false;    // the mux between its direction's workers instead of first
    uint8_t mux_buffers_per_channel = 2;
    // Packets per CB slot: at most max_packets_per_slot, and at least min_slots slots per worker iteration.
    uint32_t max_packets_per_slot = kMaxPacketsPerSlot;
    uint32_t min_slots = all_gather_walk::kNumSlots;
    bool writer_on_noc0 = false;    // else the writer is on NOC1; the reader takes the other
    uint64_t signals_per_iter = 2;  // data_valid signals per worker iteration
    switch (mesh_device->arch()) {
        case tt::ARCH::WORMHOLE_B0: {
            const bool multi_link = num_links >= 2;
            // One link: the link caps the rate, so 2 workers keep up unless short chunks cut every packet below the
            // payload (packet_cap < max_packet_bytes: row-major rows of 1 KB or less per device, bfp8 tiles in
            // one-tile lanes); then a 3rd pays off from about 400 packets on the busiest link-direction.
            // From two links the chip's NOC caps the rate, and a 3rd worker, with the writer off NOC0, pays off from
            // 192 KB of input per link.
            constexpr uint64_t three_worker_packets = 400, three_worker_link_bytes = 192 * 1024;
            workers_per_dir =
                multi_link
                    ? (input_bytes >= three_worker_link_bytes * num_links ? 3 : 2)
                    : (packet_cap < geo.max_packet_bytes && busiest_link_packets >= three_worker_packets ? 3 : 2);
            mux_in_middle = false;
            mux_buffers_per_channel = 2;
            // One link: a ring fills more slots per worker iteration, so a short one still pipelines; a line
            // keeps 2. From two links: one packet per slot.
            max_packets_per_slot = multi_link ? 1 : kMaxPacketsPerSlot;
            min_slots = is_ring ? 8 : all_gather_walk::kNumSlots;
            // The writer is on NOC0 on a one-link ring. From two links, a NOC0 writer shares NOC0 with the 2 * links
            // mux forwarders and holds the ring back.
            writer_on_noc0 = is_ring && !multi_link;
            // A one-link line keeps 4 signals, since its slots are half an iteration.
            signals_per_iter = (is_ring || multi_link) ? 2 : 4;
            break;
        }
        case tt::ARCH::BLACKHOLE: {
            // 2 workers cannot keep up with a ring's link, nor with a line's from line_more_worker_link_bytes on the
            // busiest link-direction (below the multicast crossover). Then more workers are needed: 4 (with the mux in
            // the middle and the writer on NOC1), and a 5th when packets are 4 KB or less (short rows), which cost
            // more per byte. A 5th slows full packets.
            constexpr uint64_t line_more_worker_link_bytes = 512 * 1024;
            const uint32_t more_workers = packet_cap <= 4096 ? 5 : 4;
            const uint64_t busiest_link_bytes = input_bytes * (num_devices - 1) / std::max(1u, num_links);
            workers_per_dir = (is_ring || busiest_link_bytes >= line_more_worker_link_bytes) ? more_workers : 2;
            // The mux sits between its workers, so the worker-to-mux NOC paths are shorter and split across both
            // sides of the row.
            mux_in_middle = true;
            mux_buffers_per_channel = 3;
            max_packets_per_slot = kMaxPacketsPerSlot;
            min_slots = 4;
            writer_on_noc0 = false;
            signals_per_iter = 2;
            break;
        }
        default: break;  // uncalibrated arch: one worker per direction (no mux), the default reader/writer NOCs
    }

    // Shrink the workers to fit the available cores.
    const uint32_t wanted_workers = workers_per_dir;
    if (num_links < wanted_links) {
        workers_per_dir = 1;
    }
    while (workers_per_dir > 1 && num_links * unicast_cores_per_link(workers_per_dir) > num_available_cores) {
        --workers_per_dir;
    }
    if (workers_per_dir != wanted_workers || num_links != wanted_links) {
        log_warning(
            tt::LogOp,
            "all_gather scaled down from {} links x {} workers/direction to {} links x {} workers/direction to fit "
            "the {} available worker cores. This may lead to performance loss.",
            wanted_links,
            wanted_workers,
            num_links,
            workers_per_dir,
            num_available_cores);
    }

    constexpr uint32_t num_directions = 2;  // 0 = forward, 1 = backward
    const bool use_mux = workers_per_dir > 1;
    const uint32_t mux_per_dir = use_mux ? 1u : 0u;
    const uint32_t cores_per_dir = workers_per_dir + mux_per_dir;
    const uint32_t num_cores_per_link = unicast_cores_per_link(workers_per_dir);

    const auto all_cores = place_unicast_cores(
        operation_attributes, mesh_device, available_cores, num_links, cores_per_dir, use_mux && mux_in_middle);

    // Helpers to index into the flat core vector (dir: 0 = forward, 1 = backward).
    auto core_at = [&](uint32_t link, uint32_t dir, uint32_t idx_in_dir) -> const CoreCoord& {
        return all_cores[(link * num_cores_per_link) + (dir * cores_per_dir) + idx_in_dir];
    };
    auto mux_core = [&](uint32_t link, uint32_t dir) -> const CoreCoord& { return core_at(link, dir, 0); };
    auto worker_core = [&](uint32_t link, uint32_t dir, uint32_t w) -> const CoreCoord& {
        return core_at(link, dir, mux_per_dir + w);
    };
    auto dir_neighbor = [&](uint32_t dir) { return dir == 0 ? fwd_coord : bwd_coord; };

    ////////////////////////////////////////////////////////////////
    // DataflowBuffer and Kernel creation
    ////////////////////////////////////////////////////////////////

    // --- CB sizing ---
    // A slot (all_gather_walk::slot_offsets): up to packets_per_slot packets with their records and the writer's
    // fabric headers.
    const uint32_t total_slices = num_links * workers_per_dir;
    const uint32_t packet_header_size = tt::tt_fabric::get_tt_fabric_packet_header_size_bytes();
    const uint32_t packets_per_slot = compute_packets_per_slot(
        geo, packet_cap, total_slices, packet_header_size, input_tensor, min_slots, max_packets_per_slot);
    const uint32_t slot_bytes =
        all_gather_walk::slot_offsets(packets_per_slot, unit_bytes, packet_header_size, packet_cap).slot_bytes;

    // KERNEL CREATION
    auto reader_hw_config = ttnn::create_reader_datamovement_config();
    auto writer_hw_config = ttnn::create_writer_datamovement_config();
    writer_hw_config.config_1xx->noc = writer_on_noc0 ? tt::tt_metal::NOC::NOC_0 : tt::tt_metal::NOC::NOC_1;
    reader_hw_config.config_1xx->noc = writer_on_noc0 ? tt::tt_metal::NOC::NOC_1 : tt::tt_metal::NOC::NOC_0;

    // Reader
    KernelSpec::CompileTimeArgs reader_compile_args = {
        {"packets_per_slot", packets_per_slot}, {"packet_header_size", packet_header_size}, {"slot_bytes", slot_bytes}};
    append_walk_ct_args(reader_compile_args, geo, packet_cap);
    KernelSpec reader_kernel{
        .unique_id = READER,
        .source = "ttnn/cpp/ttnn/operations/ccl/all_gather/device/kernels/unicast_reader.cpp",
        .dfb_bindings = {DFBBinding{
            .dfb_spec_name = IN0, .accessor_name = "in0", .endpoint_type = DFBEndpointType::PRODUCER}},
        .tensor_bindings =
            {
                TensorBinding{.tensor_parameter_name = INPUT, .accessor_name = "input"},
                TensorBinding{.tensor_parameter_name = OUTPUT, .accessor_name = "output"},
            },
        .global_semaphore_bindings = {GlobalSemaphoreBinding{
            .global_semaphore_parameter_name = DATA_VALID, .accessor_name = "data_valid"}},
        .compile_time_args = std::move(reader_compile_args),
        .runtime_arg_schema =
            {
                .runtime_arg_names =
                    {"device_index_step",
                     "num_iters",
                     "total_units",
                     "slice_start",
                     "slice_count",
                     "final_skip",
                     "final_count",
                     "local_copy"},
                .common_runtime_arg_names = {"device_idx"},
            },
        .hw_config = reader_hw_config,
    };

    // The writers differ only in their fabric binding.
    const KernelSpec writer_kernel{
        .unique_id = KernelSpecName{"writer"},
        .source = "ttnn/cpp/ttnn/operations/ccl/all_gather/device/kernels/unicast_writer.cpp",
        .dfb_bindings = {DFBBinding{
            .dfb_spec_name = IN0, .accessor_name = "in0", .endpoint_type = DFBEndpointType::CONSUMER}},
        .global_semaphore_bindings =
            {
                GlobalSemaphoreBinding{.global_semaphore_parameter_name = BARRIER, .accessor_name = "barrier"},
                GlobalSemaphoreBinding{.global_semaphore_parameter_name = DATA_VALID, .accessor_name = "data_valid"},
            },
        .compile_time_args =
            {
                {"unit_bytes", unit_bytes},
                {"packet_cap", packet_cap},
                {"packets_per_slot", packets_per_slot},
                {"packet_header_size", packet_header_size},
                {"slot_bytes", slot_bytes},
            },
        .runtime_arg_schema =
            {
                .runtime_arg_names =
                    {"slice_count",
                     "final_count",
                     "barrier_sem_noc0_x",
                     "barrier_sem_noc0_y",
                     "data_valid_sem_noc0_x",
                     "data_valid_sem_noc0_y",
                     "slots_per_sync"},
                .common_runtime_arg_names = {"num_iters", "neighbor_chip_id", "neighbor_mesh_id"},
            },
        .hw_config = writer_hw_config,
    };

    ////////////////////////////////////////////////////////////////
    // Fabric muxes and connections, runtime args
    //
    // The element split is per (link, worker) -- num_links * workers_per_dir slices -- and direction-independent,
    // so a (link, worker)'s forward and backward directions relay the same slice. Core assignment is
    // deterministic, so worker w has the same coords on every device: data_valid signals target the mirror
    // worker w on the neighbor.
    ////////////////////////////////////////////////////////////////

    const auto sender_fabric_node_id = mesh_device->get_fabric_node_id(sender_device_coord);

    // A slot (all_gather_walk::slot_offsets) is untyped bytes; the format only sizes the entry.
    tt::tt_metal::ProgramSpec spec{
        .name = "all_gather_unicast",
        .kernels = {std::move(reader_kernel)},
        .dataflow_buffers =
            {
                tt::tt_metal::DataflowBufferSpec{
                    .unique_id = IN0,
                    .entry_size = slot_bytes,
                    .num_entries = all_gather_walk::kNumSlots,
                    .data_format_metadata = tt::DataFormat::RawUInt8,
                },
            },
        .tensor_parameters =
            {
                TensorParameter{.unique_id = INPUT, .spec = input_tensor.mesh_tensor().tensor_spec()},
                TensorParameter{.unique_id = OUTPUT, .spec = output_tensor.mesh_tensor().tensor_spec()},
            },
        .global_semaphore_parameters =
            {
                GlobalSemaphoreParameter{.unique_id = BARRIER},
                GlobalSemaphoreParameter{.unique_id = DATA_VALID},
            },
    };

    // One writer kernel per (link, dir), each with its direction's mux on its link, or a connection straight to the
    // router when it is the direction's only worker. A direction with no neighbor binds neither; its writer returns at
    // once.
    std::vector<KernelRunArgs> writer_run_args;  // [link * num_directions + dir]
    writer_run_args.reserve(static_cast<size_t>(num_links) * num_directions);
    for (uint32_t link = 0; link < num_links; ++link) {
        for (uint32_t dir = 0; dir < num_directions; ++dir) {
            const uint32_t num_iters = dir == 0 ? fwd_iters : bwd_iters;
            const auto neighbor = dir_neighbor(dir);
            TT_FATAL((num_iters > 0) == neighbor.has_value(), "exactly the directions with a neighbor are active");
            const auto route_node =
                neighbor.has_value() ? mesh_device->get_fabric_node_id(*neighbor) : sender_fabric_node_id;

            KernelSpec writer = writer_kernel;
            writer.unique_id = KernelSpecName{fmt::format("writer_link{}_dir{}", link, dir)};
            if (neighbor.has_value() && use_mux) {
                // The forwarder writes every packet into an ethernet core from NOC0, the mux's default NOC.
                const tt::tt_metal::experimental::FabricMuxSpecName mux{fmt::format("mux_link{}_dir{}", link, dir)};
                spec.advanced_options.fabric_muxes.push_back(tt::tt_metal::experimental::FabricMuxSpec{
                    .unique_id = mux,
                    .node = mux_core(link, dir),
                    .target = common::get_fabric_target(*mesh_device, sender_fabric_node_id, route_node),
                    .link = link,
                    .num_buffers_per_client = mux_buffers_per_channel,
                    .version_specific_config =
                        tt::tt_metal::experimental::FabricMuxSpecV2Config{.forwarder_noc = tt::tt_metal::NOC::NOC_0},
                });
                writer.advanced_options.fabric_mux_bindings.push_back(
                    tt::tt_metal::experimental::FabricMuxBinding{.fabric_mux_spec_name = mux, .accessor_name = "mux"});
            } else if (neighbor.has_value()) {
                const tt::tt_metal::experimental::FabricConnectionsSpecName router{
                    fmt::format("router_link{}_dir{}", link, dir)};
                spec.advanced_options.fabric_connections.push_back(tt::tt_metal::experimental::FabricConnectionsSpec{
                    .unique_id = router,
                    .targets = common::get_fabric_targets(*mesh_device, sender_fabric_node_id, {route_node}),
                    .links = {{worker_core(link, dir, 0), link}},
                });
                writer.advanced_options.fabric_connection_bindings.push_back(
                    tt::tt_metal::experimental::FabricConnectionBinding{
                        .fabric_connections_spec_name = router, .accessor_name = "router"});
            }

            writer_run_args.push_back(KernelRunArgs{
                .kernel = writer.unique_id,
                .common_runtime_arg_values = {
                    {"num_iters", num_iters},                                         // iterations this direction runs
                    {"neighbor_chip_id", static_cast<uint32_t>(route_node.chip_id)},  // packet header 2D route
                    {"neighbor_mesh_id", static_cast<uint32_t>(*route_node.mesh_id)},
                }});
            std::set<CoreRange> writer_cores;
            for (uint32_t w = 0; w < workers_per_dir; ++w) {
                writer_cores.emplace(worker_core(link, dir, w));
            }
            spec.work_units.push_back(tt::tt_metal::WorkUnitSpec{
                .name = fmt::format("link{}_dir{}", link, dir),
                .kernels = {READER, writer.unique_id},
                .target_nodes = CoreRangeSet(writer_cores),
            });
            spec.kernels.push_back(std::move(writer));
        }
    }

    KernelRunArgs reader_run_args{.kernel = READER};
    reader_run_args.common_runtime_arg_values = {{"device_idx", device_idx}};  // iteration 0's contribution

    // data_valid: signals_per_iter signals per worker iteration (above), every 2 to 64 packets. Each signal is a
    // packet: fewer signals save link time, more start the downstream relay sooner.
    constexpr uint64_t max_packets_per_sync = 64;
    constexpr uint64_t min_packets_per_sync = 2;

    for (uint32_t link = 0; link < num_links; ++link) {
        for (uint32_t w = 0; w < workers_per_dir; ++w) {
            const auto [slice_start, slice_count] =
                walk_slice(num_elements, total_slices, (link * workers_per_dir) + w);
            const uint32_t half = slice_count / 2;
            const uint32_t iter_units = slice_count * geo.element_units;
            const uint64_t slice_packets = tt::div_up(uint64_t{iter_units} * unit_bytes, uint64_t{packet_cap});
            const uint64_t packets_per_sync =
                std::clamp(tt::div_up(slice_packets, signals_per_iter), min_packets_per_sync, max_packets_per_sync);
            const uint32_t slots_per_sync = tt::div_up(packets_per_sync, uint64_t{packets_per_slot});

            // Both directions (dir: 0 = forward, 1 = backward). mirror_core is this core's coords, reused as the
            // data_valid_sem target on the neighbor's mirror core; partner_core is the opposite-direction worker
            // (same index w), the barrier_sem target.
            for (uint32_t dir = 0; dir < num_directions; ++dir) {
                const bool is_forward = (dir == 0);
                const CoreCoord core = worker_core(link, dir, w);
                const CoreCoord partner = worker_core(link, 1 - dir, w);
                const CoreCoord mirror_core = mesh_device->worker_core_from_logical_core(core);
                const CoreCoord partner_core = mesh_device->worker_core_from_logical_core(partner);

                const uint32_t device_index_step = is_forward ? num_devices - 1 : 1;
                const uint32_t num_iters = is_forward ? fwd_iters : bwd_iters;
                const uint32_t num_recv =
                    is_ring ? num_devices / 2 : (is_forward ? device_idx : num_devices - 1 - device_idx);
                const bool local_copy = is_forward ? (fwd_iters > 0) : (fwd_iters == 0);

                // The last iteration walks [final_skip, final_skip + final_count) of the slice: on an even ring the
                // half its antipode receives over this direction, the forward direction the first.
                uint32_t final_skip = 0;
                uint32_t final_count = num_iters == 0 ? 0 : slice_count;
                if (ring_even_split) {
                    final_skip = is_forward ? 0 : half;
                    final_count = is_forward ? half : (slice_count - half);
                }

                // Units the upstream delivers into our output: num_recv slices (relayed ones plus the last, which
                // stops here). On an even ring the last arrives as a half, so it adds final_count elements instead of
                // a whole slice.
                const uint32_t total_units =
                    num_recv * iter_units - (ring_even_split ? (slice_count - final_count) * geo.element_units : 0);

                AddRuntimeArgsForNode(
                    reader_run_args.runtime_arg_values,
                    core,
                    {
                        {"device_index_step", device_index_step},  // the relayed contribution's step per iteration
                        {"num_iters", num_iters},                  // iterations this direction runs
                        {"total_units", total_units},              // units upstream delivers (completion wait)
                        {"slice_start", slice_start},              // this worker's slice (elements)
                        {"slice_count", slice_count},
                        {"final_skip", final_skip},  // last-iteration slice skip and length (even-ring split)
                        {"final_count", final_count},
                        {"local_copy", local_copy ? 1u : 0u},  // write local data into local output on iteration 0
                    });
                AddRuntimeArgsForNode(
                    writer_run_args[(link * num_directions) + dir].runtime_arg_values,
                    core,
                    {
                        {"slice_count", slice_count},
                        {"final_count", final_count},
                        {"barrier_sem_noc0_x", static_cast<uint32_t>(partner_core.x)},
                        {"barrier_sem_noc0_y", static_cast<uint32_t>(partner_core.y)},
                        {"data_valid_sem_noc0_x", static_cast<uint32_t>(mirror_core.x)},
                        {"data_valid_sem_noc0_y", static_cast<uint32_t>(mirror_core.y)},
                        {"slots_per_sync", slots_per_sync},  // signal data_valid every this many slots
                    });
            }
        }
    }

    tt::tt_metal::ProgramRunArgs run_args;
    run_args.kernel_run_args.push_back(std::move(reader_run_args));
    for (auto& args : writer_run_args) {
        run_args.kernel_run_args.push_back(std::move(args));
    }
    run_args.tensor_args.emplace(INPUT, input_tensor.mesh_tensor());
    run_args.tensor_args.emplace(OUTPUT, output_tensor.mesh_tensor());
    run_args.global_semaphore_args.emplace(BARRIER, std::cref(barrier_sem));
    run_args.global_semaphore_args.emplace(DATA_VALID, std::cref(data_valid_sem));

    return {
        .range = ttnn::MeshCoordinateRange(sender_device_coord),
        .spec = std::move(spec),
        .run_params = std::move(run_args),
    };
}

}  // namespace

ttnn::device_operation::MeshWorkloadArtifacts AllGatherUnicastFactory::create_mesh_workload_artifacts(
    const AllGatherParams& operation_attributes,
    const AllGatherInputs& tensor_args,
    Tensor& output_tensor,
    const ttnn::MeshCoordinateRangeSet& tensor_coords) {
    ttnn::device_operation::MeshWorkloadArtifacts artifacts;

    auto* mesh_device = tensor_args.input_tensor.device();
    auto subdevice_id = operation_attributes.subdevice_id.value_or(mesh_device->get_sub_device_ids().at(0));
    const auto available_cores = get_available_worker_cores(operation_attributes, tensor_args.input_tensor);
    ttsl::SmallVector<tt::tt_metal::SubDeviceId> subdevices = {subdevice_id};

    // Kernel needs to wait to receive all remote data before exiting, and needs to wait for its neighbors to be ready
    // before sending them data.
    // Since Fabric doesn't provide such capability within kernels, we need to manually sync using global semaphores.
    // Allocate the semaphore in L1_SMALL to avoid fragmenting the larger L1 memory pool.
    // Two semaphores:
    // - barrier_sem: one-shot init handshake ("I'm alive") to the neighbor.
    // - data_valid_sem: units upstream has relayed into our output (relay gate + completion).
    const auto sem_buffer_type = ttnn::ccl::prefer_l1_small_buffer_type(*mesh_device);
    ttnn::ccl::warn_if_semaphores_fall_back_to_l1(sem_buffer_type);
    // Fill the vector before taking references: growing it moves its elements.
    artifacts.global_semaphores.push_back(
        ttnn::global_semaphore::create_global_semaphore(mesh_device, available_cores, 0, sem_buffer_type));
    artifacts.global_semaphores.push_back(
        ttnn::global_semaphore::create_global_semaphore(mesh_device, available_cores, 0, sem_buffer_type));
    const auto& barrier_sem = artifacts.global_semaphores[0];
    const auto& data_valid_sem = artifacts.global_semaphores[1];
    log_debug(tt::LogOp, "Semaphores allocated and waiting for all devices to be ready");
    tt::tt_metal::distributed::Synchronize(*mesh_device, std::nullopt, subdevices);
    log_debug(tt::LogOp, "All devices are ready, starting program execution");

    artifacts.programs.reserve(tensor_coords.coords().size());
    for (const auto& coord : tensor_coords.coords()) {
        artifacts.programs.push_back(build_unicast_program_at(
            operation_attributes, coord, tensor_args, output_tensor, barrier_sem, data_valid_sem, available_cores));
    }

    return artifacts;
}

}  // namespace ttnn::operations::ccl
