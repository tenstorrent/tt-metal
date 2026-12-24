// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#include "all_gather_via_broadcast_factory.hpp"

#include <tt-metalium/experimental/fabric/fabric.hpp>
#include <tt-metalium/experimental/fabric/pipeline_builder.hpp>
#include <tt-metalium/experimental/metal2_host_api/fabric_connections_spec.hpp>
#include <tt-metalium/workload/run_args/program_run_args.hpp>
#include <tt-metalium/workload/specification/program_spec.hpp>
#include "ttnn/global_semaphore.hpp"
#include "ttnn/operations/core/data_movement_kernel/datamovement_kernel_config.hpp"

#include <bit>
#include <numeric>

namespace ttnn {

using namespace ccl;

namespace experimental::prim {

namespace {

// Worker-core selection close to the ethernet routers.  Preserves the
// hand-tuned core layout from the legacy factory (ethernet locality matters
// for the broadcast all-gather's fabric throughput).
CoreRangeSet get_cores_close_to_erisc(uint32_t num_workers, bool row_wise) {
    CoreRangeSet worker_cores;
    std::vector<CoreRange> desired_core_range = {CoreRange({5, 3}, {6, 3}), CoreRange({2, 8}, {3, 8})};
    for (const auto& cr : desired_core_range) {
        auto cores = corerange_to_cores(cr, std::nullopt, row_wise);
        for (const auto& core : cores) {
            worker_cores = worker_cores.merge(CoreRangeSet(CoreRange(core, core)));
            if (worker_cores.num_cores() == num_workers) {
                break;
            }
        }
        if (worker_cores.num_cores() == num_workers) {
            break;
        }
    }
    return worker_cores;
}

ttnn::device_operation::MeshWorkloadArtifacts::PerCoordProgram build_program_at(
    const AllGatherAsyncParams& operation_attributes,
    const ttnn::MeshCoordinate& sender_device_coord,
    const Tensor& input,
    const Tensor& output_tensor,
    const tt::tt_metal::GlobalSemaphore& semaphore,
    const tt::tt_metal::GlobalSemaphore& barrier_semaphore) {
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
    const GlobalSemaphoreParamName OUT_READY{"out_ready"};
    const GlobalSemaphoreParamName BARRIER{"barrier"};
    const tt::tt_metal::experimental::FabricConnectionsSpecName ROUTES{"routes"};

    const auto& input_tensor = input;
    auto* mesh_device = input_tensor.device();
    // The kernels use the 1D (linear) fabric API.
    TT_FATAL(
        !tt::tt_fabric::is_2d_fabric_config(tt::tt_fabric::GetFabricConfig(*mesh_device)),
        "all_gather_async via broadcast needs a 1D fabric");

    uint32_t ring_size = operation_attributes.ring_size;
    uint32_t ring_index = ::ttnn::ccl::get_linearized_index_from_physical_coord(
        input_tensor, sender_device_coord, operation_attributes.cluster_axis);

    [[maybe_unused]] bool is_first_chip = ring_index == 0;
    [[maybe_unused]] bool is_last_chip = ring_index == ring_size - 1;
    log_trace(
        tt::LogOp,
        "DEBUG: device coord: {}, is_first_chip: {}, is_last_chip: {}",
        sender_device_coord,
        is_first_chip,
        is_last_chip);

    std::optional<MeshCoordinate> forward_coord = ::ttnn::ccl::get_physical_neighbor_from_physical_coord(
        input_tensor, sender_device_coord, 1, operation_attributes.topology, operation_attributes.cluster_axis);
    std::optional<MeshCoordinate> backward_coord = ::ttnn::ccl::get_physical_neighbor_from_physical_coord(
        input_tensor, sender_device_coord, -1, operation_attributes.topology, operation_attributes.cluster_axis);
    TT_FATAL(forward_coord.has_value() || backward_coord.has_value(), "DEBUG: forward_coord or backward_coord is null");

    // Get OP Config, topology config
    auto [num_targets_forward, num_targets_backward] = ::ttnn::ccl::get_forward_backward_line_mcast_distance(
        ring_size, ring_index, operation_attributes.topology, true);
    // Get worker cores, assuming 1 worker per link
    uint32_t num_workers_per_link = 1;

    auto sender_worker_core_range =
        get_cores_close_to_erisc(operation_attributes.num_links * num_workers_per_link, true);
    auto sender_worker_cores = corerange_to_cores(sender_worker_core_range);

    const uint32_t MAX_PACKET_SIZE_BYTES =
        std::bit_floor(tt::tt_fabric::get_tt_fabric_channel_buffer_size_bytes(*input_tensor.device()));
    const uint32_t input_page_size = input_tensor.mesh_buffer().aligned_page_size();
    const uint32_t output_page_size = output_tensor.mesh_buffer().aligned_page_size();
    uint32_t cb_page_size = std::lcm(std::lcm(input_page_size, output_page_size), MAX_PACKET_SIZE_BYTES);

    if (input_tensor.layout() == ttnn::TILE_LAYOUT) {
        // 32^2 elements == 1/2 or 1 packet, a couple more packets per cb_page for less sync
        cb_page_size *= 4;
    }

    // Per-device page counts are defined by the local shard buffer, not by raw logical dims.
    // Converting pages via logical_shape() breaks tiled tensors and can zero out num_input_pages.
    const uint32_t num_input_pages = input_tensor.mesh_buffer().num_pages();
    TT_FATAL(num_input_pages > 0, "Broadcast all-gather requires at least one input page");
    TT_FATAL(
        (num_input_pages * input_page_size) % output_page_size == 0,
        "Broadcast all-gather requires per-device bytes ({}) to be divisible by output page size ({})",
        num_input_pages * input_page_size,
        output_page_size);
    const uint32_t num_output_pages = (num_input_pages * input_page_size) / output_page_size;
    // offset into the gathered tensor
    uint32_t write_page_offset = num_output_pages * ring_index;

    // L1 Scratch DFB Creation
    tt::DataFormat df = tt::tt_metal::datatype_to_dataformat_converter(input_tensor.dtype());

    // KERNEL CREATION
    // Reader
    KernelSpec::CompileTimeArgs reader_compile_args = {
        {"input_page_size", input_page_size},
        {"cb_page_size", cb_page_size},
    };

    // Writer kernel
    KernelSpec::CompileTimeArgs writer_compile_args = {
        {"cb_page_size", cb_page_size},
        {"out_page_size", output_page_size},
        {"packet_size", MAX_PACKET_SIZE_BYTES},
        {"num_targets_forward_direction", num_targets_forward},
        {"num_targets_backward_direction", num_targets_backward},
    };

    std::vector<uint32_t> mcast_forward_args(2, 0);
    std::vector<uint32_t> mcast_backward_args(2, 0);
    if (forward_coord.has_value()) {
        mcast_forward_args[0] = 1;
        mcast_forward_args[1] = num_targets_forward;
    }
    if (backward_coord.has_value()) {
        mcast_backward_args[0] = 1;
        mcast_backward_args[1] = num_targets_backward;
    }
    writer_compile_args.emplace("start_distance_in_hops_forward", mcast_forward_args[0]);
    writer_compile_args.emplace("range_hops_forward", mcast_forward_args[1]);
    writer_compile_args.emplace("start_distance_in_hops_backward", mcast_backward_args[0]);
    writer_compile_args.emplace("range_hops_backward", mcast_backward_args[1]);

    KernelSpec reader_kernel{
        .unique_id = READER,
        .source = "ttnn/cpp/ttnn/operations/experimental/ccl/all_gather_async/device/kernels/broadcast_rm_reader.cpp",
        .dfb_bindings = {DFBBinding{
            .dfb_spec_name = IN0, .accessor_name = "in0", .endpoint_type = DFBEndpointType::PRODUCER}},
        .tensor_bindings = {TensorBinding{.tensor_parameter_name = INPUT, .accessor_name = "input"}},
        .compile_time_args = std::move(reader_compile_args),
        .runtime_arg_schema = {.runtime_arg_names = {"input_page_id_start", "input_page_id_end"}},
        .hw_config = ttnn::create_reader_datamovement_config(),
    };

    KernelSpec writer_kernel{
        .unique_id = WRITER,
        .source = "ttnn/cpp/ttnn/operations/experimental/ccl/all_gather_async/device/kernels/broadcast_rm_writer.cpp",
        .dfb_bindings = {DFBBinding{
            .dfb_spec_name = IN0, .accessor_name = "in0", .endpoint_type = DFBEndpointType::CONSUMER}},
        .tensor_bindings = {TensorBinding{.tensor_parameter_name = OUTPUT, .accessor_name = "output"}},
        .global_semaphore_bindings =
            {
                GlobalSemaphoreBinding{.global_semaphore_parameter_name = OUT_READY, .accessor_name = "out_ready"},
                GlobalSemaphoreBinding{.global_semaphore_parameter_name = BARRIER, .accessor_name = "barrier"},
            },
        .compile_time_args = std::move(writer_compile_args),
        .runtime_arg_schema =
            {
                .runtime_arg_names =
                    {"output_page_id_start",
                     "output_page_id_end",
                     "wait_output_semaphore",
                     "reset_global_semaphore",
                     "barrier_sem_noc0_x",
                     "barrier_sem_noc0_y"},
                .common_runtime_arg_names =
                    {"out_ready_sem_noc0_x", "out_ready_sem_noc0_y", "out_ready_sem_wait_value", "num_connections"},
            },
        .hw_config = ttnn::create_writer_datamovement_config(),
    };
    writer_kernel.advanced_options.fabric_connection_bindings.push_back(
        tt::tt_metal::experimental::FabricConnectionBinding{
            .fabric_connections_spec_name = ROUTES,
            .accessor_name = "routes",
        });

    // The writer opens a connection to each neighbour that exists, forward then backward.
    const auto sender_fabric_node_id = mesh_device->get_fabric_node_id(sender_device_coord);
    std::vector<tt::tt_fabric::FabricNodeId> dst_nodes;
    if (forward_coord.has_value()) {
        dst_nodes.push_back(mesh_device->get_fabric_node_id(forward_coord.value()));
    }
    if (backward_coord.has_value()) {
        dst_nodes.push_back(mesh_device->get_fabric_node_id(backward_coord.value()));
    }
    tt::tt_metal::experimental::Fabric1DTargets fabric_directions;
    for (const auto& dst_node : dst_nodes) {
        const auto direction =
            tt::tt_fabric::pipeline_get_forwarding_direction(*mesh_device, sender_fabric_node_id, dst_node);
        TT_FATAL(
            direction.has_value(),
            "Could not find any forwarding direction from {} to {}",
            sender_fabric_node_id,
            dst_node);
        fabric_directions.push_back(*direction);
    }

    // Kernel Runtime Args
    // The first worker of each chip is the drain sync core, which holds the output ready semaphore.
    const CoreCoord drain_sync_core = mesh_device->worker_core_from_logical_core(sender_worker_cores[0]);
    const uint32_t out_ready_sem_wait_value = ring_size * operation_attributes.num_links;
    KernelRunArgs reader_run_args{.kernel = READER};
    KernelRunArgs writer_run_args{.kernel = WRITER};
    writer_run_args.common_runtime_arg_values = {
        {"out_ready_sem_noc0_x", static_cast<uint32_t>(drain_sync_core.x)},
        {"out_ready_sem_noc0_y", static_cast<uint32_t>(drain_sync_core.y)},
        {"out_ready_sem_wait_value", out_ready_sem_wait_value},
        {"num_connections", static_cast<uint32_t>(dst_nodes.size())},
    };
    tt::tt_metal::Table<tt::tt_metal::NodeCoord, uint32_t> fabric_links;
    for (uint32_t link = 0; link < operation_attributes.num_links; link++) {
        CoreCoord core = sender_worker_cores[link];
        // Each core's barrier semaphore is its own; the same core on every other chip signals it.
        const CoreCoord barrier_core = mesh_device->worker_core_from_logical_core(core);

        // Set reader runtime args
        uint32_t input_pages_per_link = num_input_pages / operation_attributes.num_links;
        uint32_t remainder = num_input_pages % operation_attributes.num_links;
        uint32_t input_tile_id_start = (link * input_pages_per_link) + std::min(link, remainder);
        uint32_t input_tile_id_end = ((link + 1) * input_pages_per_link) + std::min(link + 1, remainder);
        AddRuntimeArgsForNode(
            reader_run_args.runtime_arg_values,
            core,
            {{"input_page_id_start", input_tile_id_start}, {"input_page_id_end", input_tile_id_end}});

        // Set writer runtime args
        bool wait_output_semaphore = (link == 0);
        bool reset_global_semaphore = (link == 0);

        uint32_t output_tile_id_start = (input_tile_id_start * num_output_pages) / num_input_pages;
        uint32_t output_tile_id_end = (input_tile_id_end * num_output_pages) / num_input_pages;
        // page id in gathered tensor with the write page offset
        output_tile_id_start += write_page_offset;
        output_tile_id_end += write_page_offset;
        AddRuntimeArgsForNode(
            writer_run_args.runtime_arg_values,
            core,
            {
                {"output_page_id_start", output_tile_id_start},
                {"output_page_id_end", output_tile_id_end},
                {"wait_output_semaphore", static_cast<uint32_t>(wait_output_semaphore)},
                {"reset_global_semaphore", static_cast<uint32_t>(reset_global_semaphore)},
                {"barrier_sem_noc0_x", static_cast<uint32_t>(barrier_core.x)},
                {"barrier_sem_noc0_y", static_cast<uint32_t>(barrier_core.y)},
            });
        fabric_links.emplace(core, link);
    }

    tt::tt_metal::ProgramSpec spec{
        .name = "all_gather_via_broadcast",
        .kernels = {std::move(reader_kernel), std::move(writer_kernel)},
        .dataflow_buffers =
            {
                tt::tt_metal::DataflowBufferSpec{
                    .unique_id = IN0,
                    .entry_size = cb_page_size,
                    .num_entries = 3,
                    .data_format_metadata = df,
                },
            },
        .tensor_parameters =
            {
                TensorParameter{.unique_id = INPUT, .spec = input_tensor.mesh_tensor().tensor_spec()},
                TensorParameter{.unique_id = OUTPUT, .spec = output_tensor.mesh_tensor().tensor_spec()},
            },
        .global_semaphore_parameters =
            {
                GlobalSemaphoreParameter{.unique_id = OUT_READY},
                GlobalSemaphoreParameter{.unique_id = BARRIER},
            },
        .work_units =
            {
                tt::tt_metal::WorkUnitSpec{
                    .name = "all_gather_via_broadcast",
                    .kernels = {READER, WRITER},
                    .target_nodes = sender_worker_core_range,
                },
            },
    };
    spec.advanced_options.fabric_connections.push_back(tt::tt_metal::experimental::FabricConnectionsSpec{
        .unique_id = ROUTES,
        .targets = std::move(fabric_directions),
        .links = std::move(fabric_links),
    });

    tt::tt_metal::ProgramRunArgs run_args;
    run_args.kernel_run_args = {std::move(reader_run_args), std::move(writer_run_args)};
    run_args.tensor_args.emplace(INPUT, input_tensor.mesh_tensor());
    run_args.tensor_args.emplace(OUTPUT, output_tensor.mesh_tensor());
    run_args.global_semaphore_args.emplace(OUT_READY, std::cref(semaphore));
    run_args.global_semaphore_args.emplace(BARRIER, std::cref(barrier_semaphore));

    return {
        .range = ttnn::MeshCoordinateRange(sender_device_coord),
        .spec = std::move(spec),
        .run_params = std::move(run_args),
    };
}

}  // namespace

ttnn::device_operation::MeshWorkloadArtifacts AllGatherViaBroadcastFactory::create_mesh_workload_artifacts(
    const AllGatherAsyncParams& operation_attributes,
    const AllGatherAsyncInputs& tensor_args,
    Tensor& output_tensor,
    const ttnn::MeshCoordinateRangeSet& tensor_coords) {
    ttnn::device_operation::MeshWorkloadArtifacts artifacts;

    auto* mesh_device = tensor_args.input_tensor.device();
    auto subdevice_id = operation_attributes.sub_device_id.value_or(mesh_device->get_sub_device_ids().at(0));
    const auto available_cores = mesh_device->worker_cores(tt::tt_metal::HalProgrammableCoreType::TENSIX, subdevice_id);
    ttsl::SmallVector<tt::tt_metal::SubDeviceId> subdevices = {subdevice_id};

    // The program cache keeps these allocated for the cached workload. Both must be ready before any device starts
    // executing, hence the synchronize. Fill the vector before taking references: growing it moves its elements.
    artifacts.global_semaphores.push_back(
        ttnn::global_semaphore::create_global_semaphore(mesh_device, available_cores, 0));
    artifacts.global_semaphores.push_back(
        ttnn::global_semaphore::create_global_semaphore(mesh_device, available_cores, 0));
    const auto& init_barrier_semaphore = artifacts.global_semaphores[0];
    const auto& final_barrier_semaphore = artifacts.global_semaphores[1];
    log_debug(tt::LogOp, "Semaphores allocated and waiting for all devices to be ready");
    tt::tt_metal::distributed::Synchronize(*mesh_device, std::nullopt, subdevices);
    log_debug(tt::LogOp, "All devices are ready, starting program execution");

    artifacts.programs.reserve(tensor_coords.coords().size());
    for (const auto& coord : tensor_coords.coords()) {
        artifacts.programs.push_back(build_program_at(
            operation_attributes,
            coord,
            tensor_args.input_tensor,
            output_tensor,
            final_barrier_semaphore,
            init_barrier_semaphore));
    }

    return artifacts;
}

}  // namespace experimental::prim
}  // namespace ttnn
