// SPDX-FileCopyrightText: © 2025 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#include "all_to_all_async_program_factory.hpp"
#include "all_to_all_async_device_operation_types.hpp"

#include "ttnn/operations/ccl/ccl_common.hpp"
#include "ttnn/operations/ccl/common/host/moe_utils.hpp"
#include "ttnn/operations/core/data_movement_kernel/datamovement_kernel_config.hpp"
#include "ttnn/operations/math.hpp"
#include <tt-metalium/utils/work_split.hpp>
#include <tt-metalium/experimental/fabric/fabric.hpp>
#include <tt-metalium/experimental/metal2_host_api/fabric_connections_spec.hpp>
#include <tt-metalium/workload/run_args/program_run_args.hpp>
#include <tt-metalium/workload/specification/program_spec.hpp>
#include <tt-metalium/data_formats/tile_constants.hpp>
#include <tt-metalium/utils/math.hpp>
#include <algorithm>
#include <sstream>
#include <type_traits>
#include <ranges>
#include <optional>
#include <tuple>

using namespace tt::constants;

namespace ttnn::experimental::prim {

namespace {
// Configuration constants
constexpr uint32_t MIN_CHUNK_GRANULARITY = 4;
constexpr uint32_t MAX_CHUNKS_PER_SHARD = 30;
constexpr uint32_t TRIPLE_BUFFER_MULTIPLIER = 3;

// Calculate optimal chunk parameters to keep num_chunks < MAX_CHUNKS_PER_SHARD
std::tuple<uint32_t, uint32_t, uint32_t> calculate_chunk_params(uint32_t pages_per_shard, uint32_t pages_per_packet) {
    uint32_t chunk_granularity = MIN_CHUNK_GRANULARITY;

    while (true) {
        const uint32_t chunk_tiles = chunk_granularity * pages_per_packet;
        const uint32_t num_chunks = tt::div_up(pages_per_shard, chunk_tiles);

        if (num_chunks < MAX_CHUNKS_PER_SHARD) {
            return {chunk_granularity, chunk_tiles, num_chunks};
        }
        chunk_granularity *= 2;
    }
}

std::tuple<uint32_t, uint32_t, uint32_t, uint32_t, uint32_t, uint32_t> calculate_strides_and_offsets(
    uint32_t in_row_tiles, uint32_t in_col_tiles, uint32_t ring_size, uint32_t ring_index, uint32_t in_dim) {
    uint32_t input_row_device_stride = 0;
    uint32_t input_col_device_stride = 0;
    uint32_t out_row_start = 0;
    uint32_t out_col_start = 0;
    uint32_t input_shard_row_tiles = in_row_tiles;
    uint32_t input_shard_col_tiles = in_col_tiles;

    if (in_dim == 2) {
        // out_dim == 3
        input_col_device_stride = in_col_tiles / ring_size;
        out_row_start = ring_index * in_row_tiles;
        input_shard_col_tiles = input_col_device_stride;
    } else if (in_dim == 3) {
        // out_dim == 2
        input_row_device_stride = in_row_tiles / ring_size;
        out_col_start = ring_index * in_col_tiles;
        input_shard_row_tiles = input_row_device_stride;
    }

    return std::make_tuple(
        input_row_device_stride,
        input_col_device_stride,
        out_row_start,
        out_col_start,
        input_shard_row_tiles,
        input_shard_col_tiles);
}

ttnn::device_operation::MeshWorkloadArtifacts::PerCoordProgram build_program_at(
    const AllToAllAsyncParams& operation_attributes,
    const AllToAllAsyncInputs& tensor_args,
    const ttnn::MeshCoordinate& mesh_coordinate) {
    using tt::tt_metal::AddRuntimeArgsForNode;
    using tt::tt_metal::DataflowBufferSpec;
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

    const KernelSpecName SENDER_READER{"sender_reader"};
    const KernelSpecName SENDER_WRITER{"sender_writer"};
    const KernelSpecName RECEIVER_READER{"receiver_reader"};
    const KernelSpecName RECEIVER_WRITER{"receiver_writer"};
    const tt::tt_metal::DFBSpecName SENDER_DATA{"sender_data"};
    const tt::tt_metal::DFBSpecName RECEIVER_DATA{"receiver_data"};
    const TensorParamName INPUT{"input"};
    const TensorParamName INTERMEDIATE{"intermediate"};
    const TensorParamName OUTPUT{"output"};
    const GlobalSemaphoreParamName OUT_READY{"out_ready"};
    const tt::tt_metal::experimental::FabricConnectionsSpecName ROUTES{"routes"};

    auto* mesh_device = tensor_args.input_tensor.device();
    std::optional<MeshCoordinate> forward_coord = std::nullopt;
    std::optional<MeshCoordinate> backward_coord = std::nullopt;
    uint32_t ring_index = operation_attributes.ring_size;  // Initialize device index

    TT_FATAL(
        operation_attributes.topology == ttnn::ccl::Topology::Ring,
        "DEBUG: topology: {}",
        operation_attributes.topology);

    const auto& mesh_view = tensor_args.input_tensor.device()->get_view();
    const auto ring_coords = mesh_view.get_ring_coordinates();
    const auto fabric_node_ids = mesh_view.get_ring_fabric_node_ids();

    std::optional<tt::tt_fabric::FabricNodeId> forward_fabric_node_id = std::nullopt;
    std::optional<tt::tt_fabric::FabricNodeId> backward_fabric_node_id = std::nullopt;
    for (uint32_t i = 0; i < operation_attributes.ring_size; ++i) {
        if (ring_coords.at(i) == mesh_coordinate) {
            ring_index = i;
            if (i != 0) {
                backward_coord = ring_coords.at(i - 1);
                backward_fabric_node_id = fabric_node_ids.at(i - 1);
            } else if (operation_attributes.topology == ttnn::ccl::Topology::Ring) {
                backward_coord = ring_coords.at(operation_attributes.ring_size - 1);
                backward_fabric_node_id = fabric_node_ids.at(operation_attributes.ring_size - 1);
            }
            if (i != operation_attributes.ring_size - 1) {
                forward_coord = ring_coords.at(i + 1);
                forward_fabric_node_id = fabric_node_ids.at(i + 1);
            } else if (operation_attributes.topology == ttnn::ccl::Topology::Ring) {
                forward_coord = ring_coords.at(0);
                forward_fabric_node_id = fabric_node_ids.at(0);
            }
        }
    }

    TT_FATAL(ring_index < operation_attributes.ring_size, "DEBUG: ring_index: {}", ring_index);
    TT_FATAL(
        forward_coord.value() != backward_coord.value(),
        "DEBUG: forward and backward devices are the same: {}, {}",
        forward_coord.value(),
        backward_coord.value());
    TT_FATAL(
        forward_coord.value() != mesh_coordinate,
        "DEBUG: forward device is the same as target device: {}, {}",
        forward_coord.value(),
        mesh_coordinate);
    TT_FATAL(
        backward_coord.value() != mesh_coordinate,
        "DEBUG: backward device is the same as target device: {}, {}",
        backward_coord.value(),
        mesh_coordinate);

    MeshDevice* device = tensor_args.input_tensor.device();

    // Get OP Config, topology config
    std::vector<Tensor> input_tensors = {tensor_args.input_tensor};
    std::vector<Tensor> output_tensors = {
        tensor_args.persistent_intermediate_buffer, tensor_args.persistent_output_buffer};
    const auto& op_config = ttnn::ccl::CCLOpConfig(input_tensors, output_tensors, operation_attributes.topology);
    auto [num_targets_forward, num_targets_backward, dynamic_alternate] = ttnn::ccl::get_forward_backward_configuration(
        operation_attributes.ring_size, ring_index, operation_attributes.topology);

    log_trace(
        tt::LogOp,
        "ring_index: {}, num_targets_forward: {}, num_targets_backward: {}, dynamic_alternate: {}",
        ring_index,
        num_targets_forward,
        num_targets_backward,
        dynamic_alternate);

    TT_FATAL(!dynamic_alternate, "Dynamic alternate is not supported");

    /**
     * Get worker cores. 1 sender per link, ring_size receivers per link.
     *
     * It's ring_size rather than (ring_size-1) since this simplifies receiver
     * core coordinates. Device D always targets receiver core D on remote devices.
     */
    uint32_t num_senders_per_link = 1;
    uint32_t num_receivers_per_link = operation_attributes.ring_size;
    const auto [sender_worker_core_range, sender_worker_cores] = ttnn::ccl::choose_worker_cores(
        operation_attributes.num_links, num_senders_per_link, device, operation_attributes.sub_device_id);

    const auto [total_workers_core_range, total_workers_cores] = ttnn::ccl::choose_worker_cores(
        operation_attributes.num_links,
        (num_senders_per_link + num_receivers_per_link),
        device,
        operation_attributes.sub_device_id);

    const auto receiver_worker_core_range = total_workers_core_range.subtract(sender_worker_core_range);
    const auto receiver_worker_cores = corerange_to_cores(receiver_worker_core_range, std::nullopt, true);
    TT_FATAL(
        receiver_worker_cores.size() == operation_attributes.num_links * num_receivers_per_link,
        "Expected {} receiver cores but got {}",
        operation_attributes.num_links * num_receivers_per_link,
        receiver_worker_cores.size());

    // Calculate buffer parameters
    const size_t packet_size = tt::tt_fabric::get_tt_fabric_channel_buffer_size_bytes(*mesh_device);
    const uint32_t page_size = op_config.get_page_size();
    const uint32_t pages_per_packet = packet_size / page_size;
    const uint32_t cb_pages = TRIPLE_BUFFER_MULTIPLIER * pages_per_packet;

    tt::DataFormat data_format = tt::tt_metal::datatype_to_dataformat_converter(tensor_args.input_tensor.dtype());

    const auto [chunk_granularity, chunk_num_tiles, num_chunks_per_shard] = calculate_chunk_params(
        tensor_args.input_tensor.mesh_buffer().num_pages() /
            operation_attributes.ring_size,  // number of pages sent between each pair of devices
        pages_per_packet);

    const uint32_t contig_pages_advanced = pages_per_packet;  // Write 2 tiles per packet

    log_trace(
        tt::LogOp,
        "chunk_granularity: {}, chunk_num_tiles: {}, num_chunks_per_shard: {}",
        chunk_granularity,
        chunk_num_tiles,
        num_chunks_per_shard);

    // Verify constraints
    TT_FATAL(num_chunks_per_shard < 32, "num_chunks_per_shard must be < 32, got {}", num_chunks_per_shard);
    TT_FATAL(chunk_granularity >= 4, "chunk_granularity must be >= 4, got {}", chunk_granularity);

    // Tensor Info
    const auto input_tensor_num_pages = tensor_args.input_tensor.mesh_buffer().num_pages();

    const uint32_t N_DRAM_BANKS = device->num_dram_channels();

    TT_FATAL(
        num_chunks_per_shard < 31,
        "num_chunks_per_shard: {}, chunk_num_tiles: {}, input_tensor_num_pages: {}",
        num_chunks_per_shard,
        chunk_num_tiles,
        input_tensor_num_pages);

    // Determine output shape and fracturing
    const auto& input_shape = tensor_args.input_tensor.padded_shape();
    const auto in_row_tiles = input_shape[2] / tt::constants::TILE_HEIGHT;
    const auto in_col_tiles = input_shape[3] / tt::constants::TILE_WIDTH;
    auto output_shape = tensor_args.persistent_output_buffer.padded_shape();
    const auto out_col_tiles = output_shape[3] / tt::constants::TILE_WIDTH;

    auto
        [input_row_device_stride,
         input_col_device_stride,
         out_row_start,
         out_col_start,
         input_shard_row_tiles,
         input_shard_col_tiles] =
            calculate_strides_and_offsets(
                in_row_tiles, in_col_tiles, operation_attributes.ring_size, ring_index, operation_attributes.in_dim);

    // Check that with this static partitioning, the final packet does not overflow the intermediate buffer
    const uint32_t packets_per_row = tt::div_up(input_shard_col_tiles, contig_pages_advanced);
    const uint32_t packets_per_device_shard = packets_per_row * input_shard_row_tiles;
    const uint32_t final_packet_id = packets_per_device_shard - 1;
    const uint32_t final_packet_global_id =
        (operation_attributes.ring_size - 2) + (final_packet_id * (operation_attributes.ring_size - 1));

    const uint32_t final_packet_first_tile_id =
        (final_packet_global_id % N_DRAM_BANKS) +
        (contig_pages_advanced * N_DRAM_BANKS * (final_packet_global_id / N_DRAM_BANKS));
    const uint32_t final_packet_second_tile_id = final_packet_first_tile_id + N_DRAM_BANKS;
    TT_FATAL(
        final_packet_second_tile_id < tensor_args.persistent_intermediate_buffer.mesh_buffer().num_pages(),
        "Final packet would overflow intermediate buffer. This is unexpected and dangerous. "
        "final_packet_first_tile_id: {}, final_packet_second_tile_id: {}, "
        "intermediate_buffer.mesh_buffer().num_pages(): "
        "{}",
        final_packet_first_tile_id,
        final_packet_second_tile_id,
        tensor_args.persistent_intermediate_buffer.mesh_buffer().num_pages());

    // Device D sends to receiver core D of every other device.
    const CoreCoord receiver_core = device->worker_core_from_logical_core(receiver_worker_cores[ring_index]);

    // KERNEL CREATION
    KernelSpec sender_reader{
        .unique_id = SENDER_READER,
        .source =
            "ttnn/cpp/ttnn/operations/experimental/ccl/all_to_all_async/device/kernels/"
            "interleaved_all_to_all_reader.cpp",
        .dfb_bindings = {DFBBinding{
            .dfb_spec_name = SENDER_DATA, .accessor_name = "data", .endpoint_type = DFBEndpointType::PRODUCER}},
        .tensor_bindings = {TensorBinding{.tensor_parameter_name = INPUT, .accessor_name = "input"}},
        .compile_time_args =
            {{"my_ring_id", ring_index},
             {"ring_size", operation_attributes.ring_size},
             {"packet_size_in_pages", pages_per_packet},
             {"tensor0_page_size", page_size},
             {"num_targets_forward_direction", num_targets_forward},
             {"num_targets_backward_direction", num_targets_backward}},
        .runtime_arg_schema =
            {.common_runtime_arg_names =
                 {"in_col_tiles",
                  "input_row_device_stride",
                  "input_col_device_stride",
                  "input_shard_row_tiles",
                  "input_shard_col_tiles"}},
        .hw_config = ttnn::create_reader_datamovement_config(),
    };

    KernelSpec sender_writer{
        .unique_id = SENDER_WRITER,
        .source =
            "ttnn/cpp/ttnn/operations/experimental/ccl/all_to_all_async/device/kernels/"
            "interleaved_all_to_all_writer.cpp",
        .dfb_bindings = {DFBBinding{
            .dfb_spec_name = SENDER_DATA, .accessor_name = "data", .endpoint_type = DFBEndpointType::CONSUMER}},
        .tensor_bindings = {TensorBinding{.tensor_parameter_name = INTERMEDIATE, .accessor_name = "intermediate"}},
        .global_semaphore_bindings = {GlobalSemaphoreBinding{
            .global_semaphore_parameter_name = OUT_READY, .accessor_name = "out_ready"}},
        .compile_time_args =
            {{"my_ring_id", ring_index},
             {"ring_size", operation_attributes.ring_size},
             {"packet_size_in_pages", pages_per_packet},
             {"tensor0_page_size", page_size},
             {"num_targets_forward_direction", num_targets_forward},
             {"num_targets_backward_direction", num_targets_backward},
             {"dynamic_alternate", static_cast<uint32_t>(dynamic_alternate)},
             {"chunk_granularity", chunk_granularity},
             {"contig_pages_advanced", contig_pages_advanced},
             {"num_dram_banks", N_DRAM_BANKS}},
        .runtime_arg_schema =
            {.common_runtime_arg_names =
                 {"out_row_start",
                  "out_col_start",
                  "input_shard_row_tiles",
                  "input_shard_col_tiles",
                  "receiver_core_x",
                  "receiver_core_y"}},
        .hw_config = ttnn::create_writer_datamovement_config(),
    };
    sender_writer.advanced_options.fabric_connection_bindings.push_back(
        tt::tt_metal::experimental::FabricConnectionBinding{
            .fabric_connections_spec_name = ROUTES, .accessor_name = "routes"});

    KernelSpec receiver_reader{
        .unique_id = RECEIVER_READER,
        .source =
            "ttnn/cpp/ttnn/operations/experimental/ccl/all_to_all_async/device/kernels/"
            "interleaved_all_to_all_receiver_reader.cpp",
        .dfb_bindings = {DFBBinding{
            .dfb_spec_name = RECEIVER_DATA, .accessor_name = "data", .endpoint_type = DFBEndpointType::PRODUCER}},
        .tensor_bindings =
            {TensorBinding{.tensor_parameter_name = INPUT, .accessor_name = "input"},
             TensorBinding{.tensor_parameter_name = INTERMEDIATE, .accessor_name = "intermediate"}},
        .global_semaphore_bindings = {GlobalSemaphoreBinding{
            .global_semaphore_parameter_name = OUT_READY, .accessor_name = "out_ready"}},
        .compile_time_args =
            {{"my_ring_id", ring_index},
             {"ring_size", operation_attributes.ring_size},
             {"num_pages_per_packet", pages_per_packet},
             {"chunk_granularity", chunk_granularity},
             {"page_size", page_size},
             {"contig_pages_advanced", pages_per_packet},
             {"num_dram_banks", N_DRAM_BANKS}},
        .runtime_arg_schema =
            {.runtime_arg_names = {"out_row_start", "out_col_start", "remote_device_ring_id"},
             .common_runtime_arg_names =
                 {"in_col_tiles",
                  "input_row_device_stride",
                  "input_col_device_stride",
                  "input_shard_row_tiles",
                  "input_shard_col_tiles"}},
        .hw_config = ttnn::create_reader_datamovement_config(),
    };

    KernelSpec receiver_writer{
        .unique_id = RECEIVER_WRITER,
        .source =
            "ttnn/cpp/ttnn/operations/experimental/ccl/all_to_all_async/device/kernels/"
            "interleaved_all_to_all_receiver_writer.cpp",
        .dfb_bindings = {DFBBinding{
            .dfb_spec_name = RECEIVER_DATA, .accessor_name = "data", .endpoint_type = DFBEndpointType::CONSUMER}},
        .tensor_bindings = {TensorBinding{.tensor_parameter_name = OUTPUT, .accessor_name = "output"}},
        .compile_time_args =
            {{"my_ring_id", ring_index}, {"num_pages_per_packet", pages_per_packet}, {"page_size", page_size}},
        .runtime_arg_schema =
            {.runtime_arg_names = {"out_row_start", "out_col_start", "remote_device_ring_id"},
             .common_runtime_arg_names = {"input_shard_row_tiles", "input_shard_col_tiles", "out_col_tiles"}},
        .hw_config = ttnn::create_writer_datamovement_config(),
    };

    // Kernel Runtime Args
    KernelRunArgs sender_reader_run_args{
        .kernel = SENDER_READER,
        .common_runtime_arg_values = {
            {"in_col_tiles", in_col_tiles},
            {"input_row_device_stride", input_row_device_stride},
            {"input_col_device_stride", input_col_device_stride},
            {"input_shard_row_tiles", input_shard_row_tiles},
            {"input_shard_col_tiles", input_shard_col_tiles}}};
    KernelRunArgs sender_writer_run_args{
        .kernel = SENDER_WRITER,
        .common_runtime_arg_values = {
            {"out_row_start", out_row_start},
            {"out_col_start", out_col_start},
            {"input_shard_row_tiles", input_shard_row_tiles},
            {"input_shard_col_tiles", input_shard_col_tiles},
            {"receiver_core_x", static_cast<uint32_t>(receiver_core.x)},
            {"receiver_core_y", static_cast<uint32_t>(receiver_core.y)}}};
    KernelRunArgs receiver_reader_run_args{
        .kernel = RECEIVER_READER,
        .common_runtime_arg_values = {
            {"in_col_tiles", in_col_tiles},
            {"input_row_device_stride", input_row_device_stride},
            {"input_col_device_stride", input_col_device_stride},
            {"input_shard_row_tiles", input_shard_row_tiles},
            {"input_shard_col_tiles", input_shard_col_tiles}}};
    KernelRunArgs receiver_writer_run_args{
        .kernel = RECEIVER_WRITER,
        .common_runtime_arg_values = {
            {"input_shard_row_tiles", input_shard_row_tiles},
            {"input_shard_col_tiles", input_shard_col_tiles},
            {"out_col_tiles", out_col_tiles}}};

    // Every sender core opens the forward and backward routes on its own link.
    tt::tt_metal::Table<tt::tt_metal::NodeCoord, uint32_t> fabric_links;
    for (uint32_t link = 0; link < operation_attributes.num_links; link++) {
        fabric_links.emplace(sender_worker_cores[link], link);
    }

    // Receiver core i copies the shard of the device at ring index i, as that device's sender would.
    for (uint32_t i = 0; i < receiver_worker_cores.size(); i++) {
        const auto core = receiver_worker_cores[i];
        auto
            [receiver_input_row_device_stride,
             receiver_input_col_device_stride,
             receiver_out_row_start,
             receiver_out_col_start,
             receiver_input_shard_row_tiles,
             receiver_input_shard_col_tiles] =
                calculate_strides_and_offsets(
                    in_row_tiles, in_col_tiles, operation_attributes.ring_size, i, operation_attributes.in_dim);
        AddRuntimeArgsForNode(
            receiver_reader_run_args.runtime_arg_values,
            core,
            {{"out_row_start", receiver_out_row_start},
             {"out_col_start", receiver_out_col_start},
             {"remote_device_ring_id", i}});
        AddRuntimeArgsForNode(
            receiver_writer_run_args.runtime_arg_values,
            core,
            {{"out_row_start", receiver_out_row_start},
             {"out_col_start", receiver_out_col_start},
             {"remote_device_ring_id", i}});
    }

    const auto sender_fabric_node_id = mesh_device->get_fabric_node_id(mesh_coordinate);
    tt::tt_metal::ProgramSpec spec{
        .name = "all_to_all_async",
        .kernels =
            {std::move(sender_reader),
             std::move(sender_writer),
             std::move(receiver_reader),
             std::move(receiver_writer)},
        .dataflow_buffers =
            {DataflowBufferSpec{
                 .unique_id = SENDER_DATA,
                 .entry_size = page_size,
                 .num_entries = cb_pages,
                 .data_format_metadata = data_format},
             DataflowBufferSpec{
                 .unique_id = RECEIVER_DATA,
                 .entry_size = page_size,
                 .num_entries = pages_per_packet * TRIPLE_BUFFER_MULTIPLIER,
                 .data_format_metadata = data_format}},
        .tensor_parameters =
            {TensorParameter{.unique_id = INPUT, .spec = tensor_args.input_tensor.tensor_spec()},
             TensorParameter{
                 .unique_id = INTERMEDIATE, .spec = tensor_args.persistent_intermediate_buffer.tensor_spec()},
             TensorParameter{.unique_id = OUTPUT, .spec = tensor_args.persistent_output_buffer.tensor_spec()}},
        .global_semaphore_parameters = {GlobalSemaphoreParameter{.unique_id = OUT_READY}},
        .work_units =
            {tt::tt_metal::WorkUnitSpec{
                 .name = "sender", .kernels = {SENDER_READER, SENDER_WRITER}, .target_nodes = sender_worker_core_range},
             tt::tt_metal::WorkUnitSpec{
                 .name = "receiver",
                 .kernels = {RECEIVER_READER, RECEIVER_WRITER},
                 .target_nodes = receiver_worker_core_range}},
    };
    spec.advanced_options.fabric_connections.push_back(tt::tt_metal::experimental::FabricConnectionsSpec{
        .unique_id = ROUTES,
        .targets = ttnn::operations::ccl::common::get_fabric_targets(
            *mesh_device, sender_fabric_node_id, {forward_fabric_node_id.value(), backward_fabric_node_id.value()}),
        .links = std::move(fabric_links),
    });

    tt::tt_metal::ProgramRunArgs run_args;
    run_args.kernel_run_args = {
        std::move(sender_reader_run_args),
        std::move(sender_writer_run_args),
        std::move(receiver_reader_run_args),
        std::move(receiver_writer_run_args)};
    run_args.tensor_args.emplace(INPUT, tensor_args.input_tensor.mesh_tensor());
    run_args.tensor_args.emplace(INTERMEDIATE, tensor_args.persistent_intermediate_buffer.mesh_tensor());
    run_args.tensor_args.emplace(OUTPUT, tensor_args.persistent_output_buffer.mesh_tensor());
    run_args.global_semaphore_args.emplace(OUT_READY, std::cref(operation_attributes.global_semaphores.front()));

    return {
        .range = ttnn::MeshCoordinateRange(mesh_coordinate),
        .spec = std::move(spec),
        .run_params = std::move(run_args),
    };
}

}  // anonymous namespace

ttnn::device_operation::MeshWorkloadArtifacts AllToAllAsyncProgram::create_mesh_workload_artifacts(
    const AllToAllAsyncParams& operation_attributes,
    const AllToAllAsyncInputs& tensor_args,
    Tensor& /*tensor_return_value*/,
    const ttnn::MeshCoordinateRangeSet& tensor_coords) {
    ttnn::device_operation::MeshWorkloadArtifacts artifacts;
    artifacts.programs.reserve(tensor_coords.coords().size());
    for (const auto& coord : tensor_coords.coords()) {
        artifacts.programs.push_back(build_program_at(operation_attributes, tensor_args, coord));
    }
    return artifacts;
}

}  // namespace ttnn::experimental::prim
