// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#include "all_gather_multicast_factory.hpp"

#include "all_gather_device_operation.hpp"
#include "all_gather_factory_common.hpp"

#include <tt-metalium/execution/distributed.hpp>
#include <tt-metalium/experimental/fabric/fabric.hpp>
#include <tt-metalium/experimental/fabric/pipeline_builder.hpp>
#include <tt-metalium/experimental/metal2_host_api/fabric_connections_spec.hpp>
#include <tt-metalium/workload/run_args/program_run_args.hpp>
#include <tt-metalium/workload/specification/program_spec.hpp>
#include "ttnn/global_semaphore.hpp"
#include "ttnn/operations/ccl/ccl_common.hpp"
#include "ttnn/operations/core/data_movement_kernel/datamovement_kernel_config.hpp"

namespace ttnn::operations::ccl {

using namespace ::ttnn::ccl;

namespace {

ttnn::device_operation::MeshWorkloadArtifacts::PerCoordProgram build_multicast_program_at(
    const AllGatherParams& operation_attributes,
    const ttnn::MeshCoordinate& sender_device_coord,
    const AllGatherInputs& tensor_args,
    const Tensor& output_tensor,
    const tt::tt_metal::GlobalSemaphore& barrier_sem,
    const tt::tt_metal::GlobalSemaphore& done_sem,
    uint32_t num_available_cores) {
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
    const KernelSpecName WRITER{"writer"};
    const tt::tt_metal::DFBSpecName IN0{"in0"};
    const TensorParamName INPUT{"input"};
    const TensorParamName OUTPUT{"output"};
    const GlobalSemaphoreParamName BARRIER{"barrier"};
    const GlobalSemaphoreParamName DONE{"done"};
    const tt::tt_metal::experimental::FabricConnectionsSpecName ROUTES{"routes"};

    const auto& input_tensor = tensor_args.input_tensor;
    TT_FATAL(input_tensor.is_allocated(), "all_gather multicast requires an allocated input buffer");
    TT_FATAL(output_tensor.is_allocated(), "all_gather multicast requires an allocated output buffer");

    ////////////////////////////////////////////////////////////////
    // Fabric setup
    ////////////////////////////////////////////////////////////////

    auto* mesh_device = input_tensor.device();
    const uint32_t num_devices = operation_attributes.num_devices;

    // Arch-dependent settings: the uncalibrated arch's values, then each calibrated arch's.
    bool writer_on_noc0 = false;  // else the writer is on NOC1; the reader takes the other
    switch (mesh_device->arch()) {
        case tt::ARCH::WORMHOLE_B0:
        case tt::ARCH::BLACKHOLE: writer_on_noc0 = true; break;
        default: break;  // uncalibrated arch: the default reader/writer NOCs
    }

    uint32_t device_idx = ::ttnn::ccl::get_linearized_index_from_physical_coord(
        input_tensor, sender_device_coord, operation_attributes.cluster_axis);

    // Compute hops + neighbors for each mesh axis.
    // Each axis ∈ {0, 1} contributes a forward/backward pair: axis 1 -> (E=fwd, W=bwd),
    // axis 0 -> (S=fwd, N=bwd). In 1D only one axis is active; in 2D both can be.
    const bool fabric_is_2d = ::tt::tt_fabric::is_2d_fabric_config(operation_attributes.fabric_config);

    std::optional<MeshCoordinate> e_coord, w_coord, n_coord, s_coord;
    uint32_t e_hops = 0, w_hops = 0, n_hops = 0, s_hops = 0;

    for (uint32_t axis = 0; axis < 2; ++axis) {
        const uint32_t axis_size = operation_attributes.axis_num_devices[axis];
        const bool is_axis_active = axis_size > 1;
        if (!is_axis_active) {
            continue;
        }
        // A true 2D collective cannot fall back to unicast, so factory selection cannot save us
        // here. No mesh view bends a true 2D axis today, so this only guards a future one.
        TT_FATAL(
            !fabric_is_2d || operation_attributes.axis_is_straight[axis],
            "AllGather 2D multicast needs mesh axis {} wired straight, but it turns corners",
            axis);

        const auto axis_topology = operation_attributes.axis_topology[axis];
        const uint32_t axis_index = sender_device_coord[axis];
        // An even ring's antipode is reached on the forward route (route 0; the alternate route reaches it backward).
        auto [fwd_hops, bwd_hops] = ::ttnn::ccl::get_forward_backward_line_mcast_distance(
            axis_size, axis_index, axis_topology, /*static_alternate=*/false);
        auto fwd_coord = ::ttnn::ccl::get_physical_neighbor_from_physical_coord(
            input_tensor, sender_device_coord, 1, axis_topology, axis);
        auto bwd_coord = ::ttnn::ccl::get_physical_neighbor_from_physical_coord(
            input_tensor, sender_device_coord, -1, axis_topology, axis);

        if (axis == 1) {
            e_hops = fwd_hops;
            w_hops = bwd_hops;
            e_coord = fwd_coord;
            w_coord = bwd_coord;
        } else {
            s_hops = fwd_hops;
            n_hops = bwd_hops;
            s_coord = fwd_coord;
            n_coord = bwd_coord;
        }
    }
    TT_FATAL(
        e_coord.has_value() || w_coord.has_value() || n_coord.has_value() || s_coord.has_value(),
        "No neighboring devices");
    // An even ring's forward route reaches N/2 devices and its backward route N/2-1. When on, the writer alternates
    // packets with a route that swaps the two hop counts and sends done on every route (the reader waits for
    // num_routes * (N-1)). Off because measured, it gained nothing and regressed slightly in edge cases: the second
    // route's done costs a fixed round trip per gather, and its bandwidth gain only shows where unicast is selected.
    // Kept as a switch to re-evaluate if that changes. Turning it on also needs the topology gate back: a single ring
    // axis of an even N >= 4 (at 2 the swapped backward route has no hop; two axes' 4 connections need more packet
    // headers than the writer's RISC has).
    constexpr bool load_balance_across_alt_routes = false;
    constexpr uint32_t num_routes = load_balance_across_alt_routes ? 2 : 1;

    // Derive {E, W, N, S} physical directions, which depend on sender's mesh position + topology.
    const auto sender_fabric_node_id = mesh_device->get_fabric_node_id(sender_device_coord);
    auto physical_dir = [&](const MeshCoordinate& neighbor) {
        const auto dir = tt::tt_fabric::get_eth_forwarding_direction(
            *mesh_device, sender_fabric_node_id, mesh_device->get_fabric_node_id(neighbor));
        TT_FATAL(
            dir.has_value() && static_cast<uint32_t>(dir.value()) < tt::tt_fabric::eth_chan_directions::Z,
            "AllGather expected a cardinal (E/W/N/S) fabric forwarding direction to a mesh neighbor");
        return static_cast<uint32_t>(dir.value());
    };
    uint32_t e_dir = 0, w_dir = 0, n_dir = 0, s_dir = 0;
    if (e_coord.has_value()) {
        e_dir = physical_dir(*e_coord);
    }
    if (w_coord.has_value()) {
        w_dir = physical_dir(*w_coord);
    }
    if (n_coord.has_value()) {
        n_dir = physical_dir(*n_coord);
    }
    if (s_coord.has_value()) {
        s_dir = physical_dir(*s_coord);
    }

    const uint32_t packet_size = operation_attributes.packet_size;

    ////////////////////////////////////////////////////////////////
    // Core selection
    ////////////////////////////////////////////////////////////////

    // We allocate one worker core per link, but not per axis.
    // Each worker handles both dirs (forward and backward) and also both axes (N/S and E/W).
    // Known limitation: when the two axes have unequal link counts, the larger axis's extra links
    // go unused. If this is ever a real use-case, we need to allocate separate worker cores per axis.
    const uint32_t links0 = operation_attributes.axis_num_links[0];
    const uint32_t links1 = operation_attributes.axis_num_links[1];
    uint32_t min_num_links = std::min(links0 > 0 ? links0 : links1, links1 > 0 ? links1 : links0);

    // Get worker cores
    uint32_t num_workers_per_link = 1;
    // Shrink core usage to fit available core grid.
    if (min_num_links * num_workers_per_link > num_available_cores) {
        const uint32_t fitted_links = num_available_cores / num_workers_per_link;
        TT_FATAL(
            fitted_links > 0,
            "all_gather needs at least {} worker core(s) but only {} are available; provide a larger sub_core_grid.",
            num_workers_per_link,
            num_available_cores);
        log_warning(
            tt::LogOp,
            "Using {} out of {} Fabric links due to limited {} worker cores. This may lead to performance loss.",
            fitted_links,
            min_num_links,
            num_available_cores);
        min_num_links = fitted_links;
    }
    // Row-major order may put every link's core on one NOC row. Unlike for unicast's link-directions, that is no
    // bottleneck: a multicast core moves far less than a row's NOC bandwidth.
    auto [worker_core_range, worker_cores] = ttnn::ccl::choose_worker_cores(
        min_num_links,
        num_workers_per_link,
        input_tensor.device(),
        operation_attributes.subdevice_id,
        /*core_grid_offset=*/CoreCoord{0, 0},
        operation_attributes.sub_core_grid);
    TT_FATAL(
        worker_cores.size() == static_cast<size_t>(min_num_links) * num_workers_per_link,
        "all_gather needs {} worker cores ({} links x {} cores/link) but only {} are available; provide a larger "
        "sub_core_grid.",
        static_cast<size_t>(min_num_links) * num_workers_per_link,
        min_num_links,
        num_workers_per_link,
        worker_cores.size());

    const auto walk_geometry = compute_walk_geometry(
        input_tensor,
        output_tensor.tensor_spec(),
        operation_attributes.dim_from_end,
        num_devices,
        packet_size,
        /*reads_output=*/false);
    TT_FATAL(
        walk_geometry.has_value(),
        "all_gather multicast cannot cut {} B input pages and {} B output pages on the NOC write alignment and the "
        "input's read alignment",
        input_tensor.mesh_buffer().page_size(),
        output_tensor.mesh_buffer().page_size());
    const all_gather_walk::WalkGeometry& geo = *walk_geometry;
    const uint32_t unit_bytes = geo.unit_bytes;
    const uint32_t num_elements = num_walk_elements(geo, input_tensor);
    const uint32_t packet_cap = compute_packet_cap(geo, output_tensor);

    // --- CB sizing ---
    // A slot (all_gather_walk::slot_offsets): up to packets_per_slot packets with their records. The writer's headers
    // come from the packet header pool, so the slot holds none.
    const uint32_t packets_per_slot =
        compute_packets_per_slot(geo, packet_cap, min_num_links, /*header_bytes=*/0, input_tensor);
    const uint32_t slot_bytes = all_gather_walk::slot_offsets(packets_per_slot, unit_bytes, 0, packet_cap).slot_bytes;

    ////////////////////////////////////////////////////////////////
    // DataflowBuffer and Kernel creation
    ////////////////////////////////////////////////////////////////

    // KERNEL CREATION
    auto reader_hw_config = ttnn::create_reader_datamovement_config();
    auto writer_hw_config = ttnn::create_writer_datamovement_config();
    writer_hw_config.config_1xx->noc = writer_on_noc0 ? tt::tt_metal::NOC::NOC_0 : tt::tt_metal::NOC::NOC_1;
    reader_hw_config.config_1xx->noc = writer_on_noc0 ? tt::tt_metal::NOC::NOC_1 : tt::tt_metal::NOC::NOC_0;

    // Reader (no fabric: reads the input, writes the local output, fills the DFB)
    tt::tt_metal::KernelDescriptor::NamedCompileTimeArgs walk_compile_args;
    append_walk_ct_args(walk_compile_args, geo, packet_cap);
    KernelSpec::CompileTimeArgs reader_compile_args = {
        {"packets_per_slot", packets_per_slot}, {"slot_bytes", slot_bytes}};
    for (const auto& [name, value] : walk_compile_args) {
        reader_compile_args.emplace(name, value);
    }

    // Writer: one connection per direction with hops. The E and W lines run along axis 1; the S and N spines run along
    // axis 0 and branch E and W at every hop, so on a 2D fabric they cover the rest of the mesh.
    const uint32_t num_connections = (e_hops > 0) + (w_hops > 0) + (s_hops > 0) + (n_hops > 0);
    KernelSpec::CompileTimeArgs writer_compile_args = {
        {"unit_bytes", unit_bytes},
        {"packet_cap", packet_cap},
        {"packets_per_slot", packets_per_slot},
        {"slot_bytes", slot_bytes},
        {"num_connections", num_connections},
        {"load_balance_across_alt_routes", static_cast<uint32_t>(load_balance_across_alt_routes)},
    };

    KernelSpec reader_kernel{
        .unique_id = READER,
        .source = "ttnn/cpp/ttnn/operations/ccl/all_gather/device/kernels/multicast_reader.cpp",
        .dfb_bindings = {DFBBinding{
            .dfb_spec_name = IN0, .accessor_name = "in0", .endpoint_type = DFBEndpointType::PRODUCER}},
        .tensor_bindings =
            {
                TensorBinding{.tensor_parameter_name = INPUT, .accessor_name = "input"},
                TensorBinding{.tensor_parameter_name = OUTPUT, .accessor_name = "output"},
            },
        .global_semaphore_bindings = {GlobalSemaphoreBinding{
            .global_semaphore_parameter_name = DONE, .accessor_name = "done"}},
        .compile_time_args = std::move(reader_compile_args),
        .runtime_arg_schema =
            {
                .runtime_arg_names = {"slice_start", "slice_count"},
                .common_runtime_arg_names = {"device_idx", "num_done_credits"},
            },
        .hw_config = reader_hw_config,
    };

    KernelSpec writer_kernel{
        .unique_id = WRITER,
        .source = "ttnn/cpp/ttnn/operations/ccl/all_gather/device/kernels/multicast_writer.cpp",
        .dfb_bindings = {DFBBinding{
            .dfb_spec_name = IN0, .accessor_name = "in0", .endpoint_type = DFBEndpointType::CONSUMER}},
        .global_semaphore_bindings =
            {
                GlobalSemaphoreBinding{.global_semaphore_parameter_name = BARRIER, .accessor_name = "barrier"},
                GlobalSemaphoreBinding{.global_semaphore_parameter_name = DONE, .accessor_name = "done"},
            },
        .compile_time_args = std::move(writer_compile_args),
        .runtime_arg_schema =
            {
                .runtime_arg_names = {"slice_count", "sem_noc0_x", "sem_noc0_y"},
                .common_runtime_arg_names =
                    {"num_init_credits", "e_hops", "w_hops", "n_hops", "s_hops", "e_dir", "w_dir", "n_dir", "s_dir"},
            },
        .hw_config = writer_hw_config,
    };
    writer_kernel.advanced_options.fabric_connection_bindings.push_back(
        tt::tt_metal::experimental::FabricConnectionBinding{
            .fabric_connections_spec_name = ROUTES,
            .accessor_name = "routes",
        });

    ////////////////////////////////////////////////////////////////
    // Runtime args
    ////////////////////////////////////////////////////////////////

    // Every route reaches every other chip once:
    //   1D: e_hops + w_hops (or n_hops + s_hops) along the active axis = axis_size - 1.
    //   2D: every chip in the mesh outside me is covered by exactly one of the 4 mcast packets.
    // Both equal num_devices - 1. Each other chip sends each worker one init credit (route 0) and one done credit
    // per route.
    const uint32_t num_peers = num_devices - 1;
    const uint32_t num_done_credits = num_routes * num_peers;

    KernelRunArgs reader_run_args{.kernel = READER};
    reader_run_args.common_runtime_arg_values = {{"device_idx", device_idx}, {"num_done_credits", num_done_credits}};
    KernelRunArgs writer_run_args{.kernel = WRITER};
    writer_run_args.common_runtime_arg_values = {
        {"num_init_credits", num_peers},
        {"e_hops", e_hops},
        {"w_hops", w_hops},
        {"n_hops", n_hops},
        {"s_hops", s_hops},
        {"e_dir", e_dir},  // fabric direction (eth_chan_directions) to the E neighbor
        {"w_dir", w_dir},
        {"n_dir", n_dir},
        {"s_dir", s_dir},
    };

    // Writer connections, in the kernel's order: the E and W lines (axis 1), then the S and N spines (axis 0).
    std::vector<tt::tt_fabric::FabricNodeId> writer_dst_nodes;
    if (e_hops > 0 && e_coord.has_value()) {
        writer_dst_nodes.push_back(mesh_device->get_fabric_node_id(*e_coord));
    }
    if (w_hops > 0 && w_coord.has_value()) {
        writer_dst_nodes.push_back(mesh_device->get_fabric_node_id(*w_coord));
    }
    if (s_hops > 0 && s_coord.has_value()) {
        writer_dst_nodes.push_back(mesh_device->get_fabric_node_id(*s_coord));
    }
    if (n_hops > 0 && n_coord.has_value()) {
        writer_dst_nodes.push_back(mesh_device->get_fabric_node_id(*n_coord));
    }
    TT_FATAL(writer_dst_nodes.size() == num_connections, "AllGather multicast: a direction with hops has no neighbor");
    // A 2D fabric connection names its peer; a 1D one, the routing direction to it.
    tt::tt_metal::experimental::FabricTargets writer_targets;
    if (fabric_is_2d) {
        writer_targets = tt::tt_metal::experimental::Fabric2DTargets(writer_dst_nodes);
    } else {
        tt::tt_metal::experimental::Fabric1DTargets directions;
        for (const auto& dst_node : writer_dst_nodes) {
            const auto direction =
                tt::tt_fabric::pipeline_get_forwarding_direction(*mesh_device, sender_fabric_node_id, dst_node);
            TT_FATAL(
                direction.has_value(), "AllGather multicast: no route from {} to {}", sender_fabric_node_id, dst_node);
            directions.push_back(*direction);
        }
        writer_targets = std::move(directions);
    }

    tt::tt_metal::Table<tt::tt_metal::NodeCoord, uint32_t> fabric_links;
    for (uint32_t link = 0; link < min_num_links; link++) {
        CoreCoord core = worker_cores[link];
        CoreCoord virtual_core = mesh_device->worker_core_from_logical_core(core);
        const auto [slice_start, slice_count] = walk_slice(num_elements, min_num_links, link);

        AddRuntimeArgsForNode(
            reader_run_args.runtime_arg_values, core, {{"slice_start", slice_start}, {"slice_count", slice_count}});
        AddRuntimeArgsForNode(
            writer_run_args.runtime_arg_values,
            core,
            {
                {"slice_count", slice_count},
                {"sem_noc0_x", static_cast<uint32_t>(virtual_core.x)},  // semaphore location
                {"sem_noc0_y", static_cast<uint32_t>(virtual_core.y)},
            });
        fabric_links.emplace(core, link);
    }

    // A slot (all_gather_walk::slot_offsets) is untyped bytes; the format only sizes the entry.
    tt::tt_metal::ProgramSpec spec{
        .name = "all_gather_multicast",
        .kernels = {std::move(reader_kernel), std::move(writer_kernel)},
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
                GlobalSemaphoreParameter{.unique_id = DONE},
            },
        .work_units =
            {
                tt::tt_metal::WorkUnitSpec{
                    .name = "all_gather_multicast",
                    .kernels = {READER, WRITER},
                    .target_nodes = worker_core_range,
                },
            },
    };
    spec.advanced_options.fabric_connections.push_back(tt::tt_metal::experimental::FabricConnectionsSpec{
        .unique_id = ROUTES,
        .targets = std::move(writer_targets),
        .links = std::move(fabric_links),
    });

    tt::tt_metal::ProgramRunArgs run_args;
    run_args.kernel_run_args = {std::move(reader_run_args), std::move(writer_run_args)};
    run_args.tensor_args.emplace(INPUT, input_tensor.mesh_tensor());
    run_args.tensor_args.emplace(OUTPUT, output_tensor.mesh_tensor());
    run_args.global_semaphore_args.emplace(BARRIER, std::cref(barrier_sem));
    run_args.global_semaphore_args.emplace(DONE, std::cref(done_sem));

    return {
        .range = ttnn::MeshCoordinateRange(sender_device_coord),
        .spec = std::move(spec),
        .run_params = std::move(run_args),
    };
}

}  // namespace

ttnn::device_operation::MeshWorkloadArtifacts AllGatherMulticastFactory::create_mesh_workload_artifacts(
    const AllGatherParams& operation_attributes,
    const AllGatherInputs& tensor_args,
    Tensor& output_tensor,
    const ttnn::MeshCoordinateRangeSet& tensor_coords) {
    ttnn::device_operation::MeshWorkloadArtifacts artifacts;

    auto* mesh_device = tensor_args.input_tensor.device();
    auto subdevice_id = operation_attributes.subdevice_id.value_or(mesh_device->get_sub_device_ids().at(0));
    const auto available_cores = get_available_worker_cores(operation_attributes, tensor_args.input_tensor);
    ttsl::SmallVector<tt::tt_metal::SubDeviceId> subdevices = {subdevice_id};

    // Kernel needs to wait to receive all remote data before exiting, and in some cases needs to wait
    // for all remote devices to be ready before beginning operation.
    // Since Fabric doesn't provide such capability within kernels, we need to manually sync using global semaphores.
    // Allocate the semaphore in L1_SMALL to avoid fragmenting the larger L1 memory pool.
    const auto sem_buffer_type = ttnn::ccl::prefer_l1_small_buffer_type(*mesh_device);
    ttnn::ccl::warn_if_semaphores_fall_back_to_l1(sem_buffer_type);
    // One semaphore per phase: on a shared one, a fast device's next-launch startup credit could stand in for
    // a slow device's completion credit, and the op would exit before that device's data has landed.
    // Fill the vector before taking references: growing it moves its elements.
    artifacts.global_semaphores.push_back(
        ttnn::global_semaphore::create_global_semaphore(mesh_device, available_cores, 0, sem_buffer_type));
    artifacts.global_semaphores.push_back(
        ttnn::global_semaphore::create_global_semaphore(mesh_device, available_cores, 0, sem_buffer_type));
    const auto& barrier_sem = artifacts.global_semaphores[0];
    const auto& done_sem = artifacts.global_semaphores[1];
    log_debug(tt::LogOp, "Semaphore allocated and waiting for all devices to be ready");
    tt::tt_metal::distributed::Synchronize(*mesh_device, std::nullopt, subdevices);
    log_debug(tt::LogOp, "All devices are ready, starting program execution");

    artifacts.programs.reserve(tensor_coords.coords().size());
    for (const auto& coord : tensor_coords.coords()) {
        artifacts.programs.push_back(build_multicast_program_at(
            operation_attributes,
            coord,
            tensor_args,
            output_tensor,
            barrier_sem,
            done_sem,
            available_cores.num_cores()));
    }

    return artifacts;
}

}  // namespace ttnn::operations::ccl
