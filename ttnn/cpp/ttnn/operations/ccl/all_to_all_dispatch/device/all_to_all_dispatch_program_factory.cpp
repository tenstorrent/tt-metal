// SPDX-FileCopyrightText: © 2025 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#include "all_to_all_dispatch_device_operation.hpp"
#include <tt-metalium/utils/work_split.hpp>
#include <vector>
#include "ttnn/distributed/types.hpp"
#include "ttnn/operations/ccl/common/host/moe_utils.hpp"
#include "ttnn/operations/ccl/ccl_common.hpp"
#include "cpp/ttnn/operations/ccl/shared_with_host/sharded_tensor_addr_gen.hpp"
#include "cpp/ttnn/operations/ccl/sharding_addrgen_helper.hpp"
#include <tt-metalium/vocabulary/core_coord.hpp>
#include "cpp/ttnn/operations/ccl/common/host/ccl_worker_builder.hpp"
#include "ttnn/operations/core/data_movement_kernel/datamovement_kernel_config.hpp"
#include "ttnn/global_semaphore.hpp"
#include <tt-metalium/mesh/sub_device.hpp>
#include <tt-metalium/experimental/fabric/fabric.hpp>
#include <tt-metalium/experimental/fabric/mesh_graph.hpp>
#include <tt-metalium/experimental/mesh_device_properties.hpp>
#include <tt-metalium/experimental/metal2_host_api/fabric_connections_spec.hpp>
#include <tt-metalium/workload/run_args/program_run_args.hpp>
#include <tt-metalium/workload/specification/program_spec.hpp>
#include <tt-metalium/utils/math.hpp>
#include <limits>

namespace ttnn::operations::ccl {

namespace detail {

uint32_t get_num_pages(const ttnn::Tensor& tensor) { return (uint32_t)tensor.mesh_buffer().num_pages(); }

uint32_t get_page_size(const ttnn::Tensor& tensor) { return (uint32_t)tensor.mesh_buffer().page_size(); }

uint32_t get_aligned_page_size(const ttnn::Tensor& tensor) {
    return (uint32_t)tensor.mesh_buffer().aligned_page_size();
}

uint32_t get_num_rows(const ttnn::Tensor& tensor) {
    auto logical_volume = tensor.logical_shape().volume();
    auto hidden_size = tensor.logical_shape()[-1];
    TT_FATAL(logical_volume % hidden_size == 0, "Logical volume must be divisible by hidden size");
    return logical_volume / hidden_size;
}

std::pair<std::array<uint32_t, 6>, std::array<uint32_t, 6>> get_cb_sizes(
    const ttnn::Tensor& input_tensor,
    const ttnn::Tensor& indices_tensor,
    const ttnn::Tensor& mapping_tensor,
    uint32_t num_links,
    std::optional<uint32_t> axis) {
    auto aligned_input_page_size = get_aligned_page_size(input_tensor);
    auto aligned_indices_page_size = get_aligned_page_size(indices_tensor);
    auto aligned_mapping_page_size = get_aligned_page_size(mapping_tensor);
    uint32_t tokens_per_device = get_num_rows(input_tensor);
    uint32_t tokens_per_core = tt::div_up(tokens_per_device, num_links);

    auto mapping_pages = get_num_pages(mapping_tensor);

    auto mesh_view = input_tensor.device()->get_view();
    uint32_t num_devices = mesh_view.num_devices();

    uint32_t dispatch_devices =
        axis.has_value() ? (axis.value() == 0 ? mesh_view.num_rows() : mesh_view.num_cols()) : num_devices;

    constexpr uint32_t buffering_factor = 2;
    // Headers: payload, metadata (Ring: also the positive-arc completion credit), negative-arc completion credit.
    constexpr uint32_t num_packet_headers = 3;

    auto packet_header_size_bytes = tt::tt_fabric::get_tt_fabric_packet_header_size_bytes();

    std::array<uint32_t, 6> cb_sizes = {
        buffering_factor * aligned_input_page_size,
        tokens_per_core * aligned_indices_page_size,
        mapping_pages * aligned_mapping_page_size,
        num_devices * tokens_per_core * sizeof(uint8_t),
        tokens_per_device * dispatch_devices * aligned_indices_page_size,
        num_packet_headers * packet_header_size_bytes,
    };

    std::array<uint32_t, 6> cb_page_sizes = {
        aligned_input_page_size,
        aligned_indices_page_size,
        aligned_mapping_page_size,
        tokens_per_core * sizeof(uint8_t),
        aligned_indices_page_size,
        packet_header_size_bytes,
    };

    return {cb_sizes, cb_page_sizes};
}

}  // namespace detail

namespace {

// One ProgramSpec per coordinate: src_chip_id, the linearized mesh index, the DIRECTIONS define and the fabric routes
// all depend on `mesh_coordinate`.
ttnn::device_operation::MeshWorkloadArtifacts::PerCoordProgram build_dispatch_program_at(
    const AllToAllDispatchDeviceOperation::operation_attributes_t& operation_attributes,
    const AllToAllDispatchDeviceOperation::tensor_args_t& tensor_args,
    AllToAllDispatchDeviceOperation::tensor_return_value_t& tensor_return_value,
    const ttnn::MeshCoordinate& mesh_coordinate,
    const tt::tt_metal::GlobalSemaphore& init_semaphore,
    const tt::tt_metal::GlobalSemaphore& cross_device_semaphore) {
    using namespace tt::tt_metal;
    using AllToAllTransferType = AllToAllDispatchDeviceOperation::AllToAllTransferType;

    const KernelSpecName READER{"reader"};
    const KernelSpecName WRITER{"writer"};
    const DFBSpecName INPUT_DFB{"input"};
    const DFBSpecName INDICES_DFB{"indices"};
    const DFBSpecName MAPPING_DFB{"mapping"};
    const ScratchpadSpecName SEND_PREPARATION_SP{"send_preparation"};
    const ScratchpadSpecName METADATA_SP{"metadata"};
    const TensorParamName INPUT{"input"};
    const TensorParamName INDICES{"indices"};
    const TensorParamName MAPPING{"mapping"};
    const TensorParamName OUTPUT{"output"};
    const TensorParamName METADATA{"metadata"};
    const GlobalSemaphoreParamName INIT{"init"};
    const GlobalSemaphoreParamName CROSS_DEVICE{"cross_device"};
    const tt::tt_metal::experimental::FabricConnectionsSpecName ROUTES{"routes"};

    auto input_tensor = tensor_args.input_tensor;
    auto indices_tensor = tensor_args.expert_indices_tensor;
    auto mapping_tensor = tensor_args.expert_mapping_tensor;
    const auto& output_tensor = tensor_return_value.at(0);
    const auto& metadata_tensor = tensor_return_value.at(1);
    auto num_links = operation_attributes.num_links;
    auto topology = operation_attributes.topology;

    auto* mesh_device = input_tensor.device();
    const auto& mesh_view = mesh_device->get_view();

    auto src_fabric_node_id = mesh_device->get_fabric_node_id(mesh_coordinate);
    uint32_t src_mesh_id = *src_fabric_node_id.mesh_id;
    uint32_t src_chip_id = (uint32_t)src_fabric_node_id.chip_id;
    uint32_t linearized_mesh_coord = common::get_linearized_index(mesh_coordinate, mesh_view);

    log_debug(
        tt::LogOp,
        "\nCreating all to all dispatch program for mesh coordinate: ({}, {}) with mesh id: {} "
        "chip id: {} linearized mesh coord: {}",
        mesh_coordinate[0],
        mesh_coordinate[1],
        src_mesh_id,
        src_chip_id,
        linearized_mesh_coord);

    const auto [neighbors, directions] =
        common::get_neighbors(mesh_view, mesh_coordinate, topology, operation_attributes.axis);

    auto indices_shape = indices_tensor.tensor_spec().logical_shape();

    uint32_t num_devices = mesh_view.num_devices();

    uint32_t tokens_per_device = detail::get_num_rows(input_tensor);
    uint32_t selected_experts_k = indices_shape[-1];

    auto input_page_size = detail::get_page_size(input_tensor);
    auto indices_page_size = detail::get_page_size(indices_tensor);
    auto mapping_page_size = detail::get_page_size(mapping_tensor);
    auto output_page_size = detail::get_page_size(output_tensor);
    auto metadata_page_size = detail::get_page_size(metadata_tensor);

    auto input_pages = detail::get_num_pages(input_tensor);
    auto indices_pages = detail::get_num_pages(indices_tensor);
    auto mapping_pages = detail::get_num_pages(mapping_tensor);
    auto output_pages = detail::get_num_pages(output_tensor);
    auto metadata_pages = detail::get_num_pages(metadata_tensor);

    auto input_data_format = tt::tt_metal::datatype_to_dataformat_converter(input_tensor.dtype());
    auto indices_data_format = tt::tt_metal::datatype_to_dataformat_converter(indices_tensor.dtype());
    auto mapping_data_format = tt::tt_metal::datatype_to_dataformat_converter(mapping_tensor.dtype());

    uint32_t aligned_input_page_size = detail::get_aligned_page_size(input_tensor);
    log_debug(
        tt::LogOp,
        "input shape: {}, input_pages: {}, input_page_size: {}, aligned_input_page_size: {}",
        input_tensor.logical_shape(),
        input_pages,
        input_page_size,
        aligned_input_page_size);

    uint32_t aligned_indices_page_size = detail::get_aligned_page_size(indices_tensor);
    log_debug(
        tt::LogOp,
        "indices shape: {}, indices_pages: {}, indices_page_size: {}, aligned_indices_page_size: {}",
        indices_tensor.logical_shape(),
        indices_pages,
        indices_page_size,
        aligned_indices_page_size);

    uint32_t aligned_mapping_page_size = detail::get_aligned_page_size(mapping_tensor);
    log_debug(
        tt::LogOp,
        "mapping shape: {}, mapping_pages: {}, mapping_page_size: {}, aligned_mapping_page_size: {}",
        mapping_tensor.logical_shape(),
        mapping_pages,
        mapping_page_size,
        aligned_mapping_page_size);

    uint32_t aligned_output_page_size = detail::get_aligned_page_size(output_tensor);
    log_debug(
        tt::LogOp,
        "output shape: {}, output_pages: {}, output_page_size: {}, aligned_output_page_size: {}",
        output_tensor.logical_shape(),
        output_pages,
        output_page_size,
        aligned_output_page_size);

    uint32_t aligned_metadata_page_size = detail::get_aligned_page_size(metadata_tensor);
    log_debug(
        tt::LogOp,
        "metadata shape: {}, metadata_pages: {}, metadata_page_size: {}, aligned_metadata_page_size: {}",
        metadata_tensor.logical_shape(),
        metadata_pages,
        metadata_page_size,
        aligned_metadata_page_size);

    auto [cb_sizes, cb_page_sizes] =
        detail::get_cb_sizes(input_tensor, indices_tensor, mapping_tensor, num_links, operation_attributes.axis);

    auto worker_core_range_set = operation_attributes.worker_core_range_set;

    auto subdevice_cores = corerange_to_cores(worker_core_range_set);
    TT_FATAL(
        subdevice_cores.size() >= num_links,
        "Not enough cores {} to send all links {}",
        subdevice_cores.size(),
        num_links);

    uint32_t tokens_per_core = tt::div_up(tokens_per_device, num_links);
    uint32_t num_cores = std::min(num_links, tt::div_up(tokens_per_device, tokens_per_core));
    auto sender_core_grid = tt::tt_metal::num_cores_to_corerangeset_in_subcoregrids(
        subdevice_cores.at(0), num_cores, worker_core_range_set, true);
    std::vector<CoreCoord> sender_cores = corerange_to_cores(sender_core_grid);

    // input sharded buffer
    DataflowBufferSpec input_dfb{
        .unique_id = INPUT_DFB,
        .entry_size = cb_page_sizes[0],
        .num_entries = cb_sizes[0] / cb_page_sizes[0],
        .data_format_metadata = input_data_format,
    };
    // full indices buffer
    DataflowBufferSpec indices_dfb{
        .unique_id = INDICES_DFB,
        .entry_size = cb_page_sizes[1],
        .num_entries = cb_sizes[1] / cb_page_sizes[1],
        .data_format_metadata = indices_data_format,
    };
    // full mapping buffer
    DataflowBufferSpec mapping_dfb{
        .unique_id = MAPPING_DFB,
        .entry_size = cb_page_sizes[2],
        .num_entries = cb_sizes[2] / cb_page_sizes[2],
        .data_format_metadata = mapping_data_format,
    };
    // book-keeping buffer to avoid sending the same token multiple times
    ScratchpadSpec send_preparation_sp{.unique_id = SEND_PREPARATION_SP, .size_per_node = cb_sizes[3]};
    std::vector<ScratchpadSpec> scratchpads = {send_preparation_sp};
    // FullPacket: the reader and writer share the buffer peers write metadata into before it goes out to the device
    const bool full_packet = operation_attributes.impl == AllToAllTransferType::FullPacket;
    if (full_packet) {
        ScratchpadSpec metadata_sp{.unique_id = METADATA_SP, .size_per_node = cb_sizes[4]};
        metadata_sp.advanced_options.allow_instance_multi_binding = true;
        scratchpads.push_back(std::move(metadata_sp));
    }

    // Enumerate the mesh in row-major order to populate the DEST_CHIP_ID / DEST_MESH_ID
    // define arrays consumed by the writer kernel.  Mirrors the legacy use of
    // tensor_coords.coords(), which for these CCL ops covers the entire mesh.
    std::vector<uint32_t> dest_mesh_id, dest_chip_id;
    for (const auto& coord_fabric_node_id : mesh_view.get_fabric_node_ids()) {
        dest_mesh_id.push_back(*coord_fabric_node_id.mesh_id);
        dest_chip_id.push_back((uint32_t)coord_fabric_node_id.chip_id);
    }
    log_debug(tt::LogOp, "dest_chip_id: {}", common::stringify(dest_chip_id));
    log_debug(tt::LogOp, "dest_mesh_id: {}", common::stringify(dest_mesh_id));
    log_debug(tt::LogOp, "directions: {}", common::stringify(directions));

    auto fabric_max_packet_size = tt::tt_fabric::get_tt_fabric_max_payload_size_bytes();
    const auto l1_alignment =
        tt::tt_metal::experimental::get_device_properties(*mesh_device).node_local_mem_alignment();

    // The reader and the writer share one table, as they did one positional list.
    const KernelSpec::CompileTimeArgs compile_time_args = {
        {"input_pages", input_pages},
        {"indices_pages", indices_pages},
        {"mapping_pages", mapping_pages},
        {"output_page_size", output_page_size},
        {"metadata_page_size", metadata_page_size},
        {"num_devices", num_devices},
        {"selected_experts_k", selected_experts_k},
        {"tokens_per_device", tokens_per_device},
        {"topology", static_cast<uint32_t>(topology)},
        {"src_chip_id", src_chip_id},
        {"mesh_rows", static_cast<uint32_t>(mesh_view.num_rows())},
        {"mesh_cols", static_cast<uint32_t>(mesh_view.num_cols())},
        {"aligned_indices_page_size", aligned_indices_page_size},
        {"aligned_mapping_page_size", aligned_mapping_page_size},
        {"fabric_max_packet_size", static_cast<uint32_t>(fabric_max_packet_size)},
        {"alignment", static_cast<uint32_t>(l1_alignment)},
        {"write_page_by_page", static_cast<uint32_t>(operation_attributes.impl == AllToAllTransferType::PageByPage)},
        {"linearized_mesh_coord", linearized_mesh_coord},
    };

    KernelSpec::CompilerOptions::Defines reader_defines = {
        {"AXIS", std::to_string(operation_attributes.axis.has_value() ? operation_attributes.axis.value() : -1)},
    };

    // Code-gen a mesh-position to fabric chip ID array for the writer kernel
    // Code-gen a mesh-position to mesh-id array for the writer kernel
    // Code-gen a direction array that is set to true when a direction has a valid connection (when a neighbor exists or
    // if it's along a valid cluster axis)
    KernelSpec::CompilerOptions::Defines writer_defines = {
        {"DEST_CHIP_ID", common::stringify(dest_chip_id)},
        {"DEST_MESH_ID", common::stringify(dest_mesh_id)},
        {"DIRECTIONS", common::stringify(directions)}};

    if (operation_attributes.axis.has_value()) {
        writer_defines.emplace("AXIS", std::to_string(operation_attributes.axis.value()));
    }

    // Legacy placement: the reader on RISCV_1 / NOC_1, the writer (fabric sender) on RISCV_0 / NOC_0.
    auto reader_hw_config = ttnn::create_reader_datamovement_config();
    reader_hw_config.config_1xx->noc = NOC::NOC_1;
    auto writer_hw_config = ttnn::create_writer_datamovement_config();
    writer_hw_config.config_1xx->noc = NOC::NOC_0;

    KernelSpec reader{
        .unique_id = READER,
        .source =
            "ttnn/cpp/ttnn/operations/ccl/all_to_all_dispatch/device/kernels/dataflow/reader_all_to_all_dispatch.cpp",
        .compiler_options = {.defines = std::move(reader_defines)},
        .dfb_bindings =
            {
                ProducerOf(INPUT_DFB, "input"),
                ProducerOf(INDICES_DFB, "indices"),
                ProducerOf(MAPPING_DFB, "mapping"),
            },
        .tensor_bindings =
            {
                TensorBinding{.tensor_parameter_name = INPUT, .accessor_name = "input"},
                TensorBinding{.tensor_parameter_name = INDICES, .accessor_name = "indices"},
                TensorBinding{.tensor_parameter_name = MAPPING, .accessor_name = "mapping"},
                TensorBinding{.tensor_parameter_name = METADATA, .accessor_name = "metadata"},
            },
        .global_semaphore_bindings = {GlobalSemaphoreBinding{
            .global_semaphore_parameter_name = CROSS_DEVICE, .accessor_name = "cross_device"}},
        .compile_time_args = compile_time_args,
        .runtime_arg_schema = {.runtime_arg_names = {"token_start_idx", "token_end_idx"}},
        .hw_config = reader_hw_config,
    };

    KernelSpec writer{
        .unique_id = WRITER,
        .source =
            "ttnn/cpp/ttnn/operations/ccl/all_to_all_dispatch/device/kernels/dataflow/writer_all_to_all_dispatch.cpp",
        .compiler_options = {.defines = std::move(writer_defines)},
        .dfb_bindings =
            {
                ConsumerOf(INPUT_DFB, "input"),
                ConsumerOf(INDICES_DFB, "indices"),
                ConsumerOf(MAPPING_DFB, "mapping"),
            },
        .scratchpad_bindings = {ScratchpadBinding{
            .scratchpad_spec_name = SEND_PREPARATION_SP, .accessor_name = "send_preparation"}},
        .tensor_bindings =
            {
                TensorBinding{.tensor_parameter_name = OUTPUT, .accessor_name = "output"},
                TensorBinding{.tensor_parameter_name = METADATA, .accessor_name = "metadata"},
            },
        .global_semaphore_bindings =
            {
                GlobalSemaphoreBinding{
                    .global_semaphore_parameter_name = CROSS_DEVICE, .accessor_name = "cross_device"},
                GlobalSemaphoreBinding{.global_semaphore_parameter_name = INIT, .accessor_name = "init"},
            },
        .compile_time_args = compile_time_args,
        .runtime_arg_schema = {.runtime_arg_names = {"token_start_idx", "token_end_idx"}},
        .hw_config = writer_hw_config,
    };
    writer.advanced_options.fabric_connection_bindings.push_back(tt::tt_metal::experimental::FabricConnectionBinding{
        .fabric_connections_spec_name = ROUTES, .accessor_name = "routes"});
    if (full_packet) {
        reader.scratchpad_bindings.push_back(
            ScratchpadBinding{.scratchpad_spec_name = METADATA_SP, .accessor_name = "metadata"});
        writer.scratchpad_bindings.push_back(
            ScratchpadBinding{.scratchpad_spec_name = METADATA_SP, .accessor_name = "metadata"});
    }

    KernelRunArgs reader_run_args{.kernel = READER};
    KernelRunArgs writer_run_args{.kernel = WRITER};
    Table<NodeCoord, uint32_t> fabric_links;

    uint32_t link_id = 0;
    uint32_t tokens_per_core_start = 0;
    for (const auto& sender_core : sender_cores) {
        const uint32_t token_range_start = tokens_per_core_start;
        const uint32_t token_range_end = std::min(tokens_per_core_start + tokens_per_core, tokens_per_device);
        tokens_per_core_start = token_range_end;

        AddRuntimeArgsForNode(
            reader_run_args.runtime_arg_values,
            sender_core,
            {{"token_start_idx", token_range_start}, {"token_end_idx", token_range_end}});
        AddRuntimeArgsForNode(
            writer_run_args.runtime_arg_values,
            sender_core,
            {{"token_start_idx", token_range_start}, {"token_end_idx", token_range_end}});
        log_debug(
            tt::LogOp,
            "Core {} on mesh coord ({}, {}) opens its routes on link_id {} and handles token indices from {} to {}",
            sender_core,
            mesh_coordinate[0],
            mesh_coordinate[1],
            link_id,
            token_range_start,
            token_range_end);

        // Each core opens a route to every neighbor on its own link.
        fabric_links.emplace(sender_core, link_id);
        link_id++;
    }

    std::vector<tt::tt_fabric::FabricNodeId> neighbor_fabric_ids;
    neighbor_fabric_ids.reserve(neighbors.size());
    for (const auto& neighbor_coordinate : neighbors) {
        neighbor_fabric_ids.push_back(mesh_device->get_fabric_node_id(neighbor_coordinate));
    }

    ProgramSpec spec{
        .name = "all_to_all_dispatch",
        .kernels = {std::move(reader), std::move(writer)},
        .dataflow_buffers = {input_dfb, indices_dfb, mapping_dfb},
        .scratchpads = std::move(scratchpads),
        .tensor_parameters =
            {
                TensorParameter{.unique_id = INPUT, .spec = input_tensor.tensor_spec()},
                TensorParameter{.unique_id = INDICES, .spec = indices_tensor.tensor_spec()},
                TensorParameter{.unique_id = MAPPING, .spec = mapping_tensor.tensor_spec()},
                TensorParameter{.unique_id = OUTPUT, .spec = output_tensor.tensor_spec()},
                TensorParameter{.unique_id = METADATA, .spec = metadata_tensor.tensor_spec()},
            },
        .global_semaphore_parameters =
            {
                GlobalSemaphoreParameter{.unique_id = INIT},
                GlobalSemaphoreParameter{.unique_id = CROSS_DEVICE},
            },
        .work_units =
            {
                WorkUnitSpec{.name = "dispatch", .kernels = {READER, WRITER}, .target_nodes = sender_core_grid},
            },
    };
    spec.advanced_options.fabric_connections.push_back(tt::tt_metal::experimental::FabricConnectionsSpec{
        .unique_id = ROUTES,
        .targets = common::get_fabric_targets(*mesh_device, src_fabric_node_id, neighbor_fabric_ids),
        .links = std::move(fabric_links),
    });

    ProgramRunArgs run_args;
    run_args.kernel_run_args = {std::move(reader_run_args), std::move(writer_run_args)};
    run_args.tensor_args = {
        {INPUT, input_tensor.mesh_tensor()},
        {INDICES, indices_tensor.mesh_tensor()},
        {MAPPING, mapping_tensor.mesh_tensor()},
        {OUTPUT, output_tensor.mesh_tensor()},
        {METADATA, metadata_tensor.mesh_tensor()},
    };
    run_args.global_semaphore_args.emplace(INIT, std::cref(init_semaphore));
    run_args.global_semaphore_args.emplace(CROSS_DEVICE, std::cref(cross_device_semaphore));

    return {
        .range = ttnn::MeshCoordinateRange(mesh_coordinate),
        .spec = std::move(spec),
        .run_params = std::move(run_args),
    };
}

}  // namespace

ttnn::device_operation::MeshWorkloadArtifacts
AllToAllDispatchDeviceOperation::AllToAllDispatchSparse::create_mesh_workload_artifacts(
    const operation_attributes_t& operation_attributes,
    const tensor_args_t& tensor_args,
    tensor_return_value_t& tensor_return_value,
    const ttnn::MeshCoordinateRangeSet& tensor_coords) {
    // The program cache keeps the two GlobalSemaphores allocated for the cached workload. Fill the vector before
    // taking references: growing it moves its elements.
    auto* mesh_device = tensor_args.input_tensor.device();
    ttnn::device_operation::MeshWorkloadArtifacts artifacts;
    artifacts.global_semaphores.push_back(
        ttnn::global_semaphore::create_global_semaphore(mesh_device, operation_attributes.worker_core_range_set, 0));
    artifacts.global_semaphores.push_back(
        ttnn::global_semaphore::create_global_semaphore(mesh_device, operation_attributes.worker_core_range_set, 0));
    const auto& init_barrier_semaphore = artifacts.global_semaphores[0];
    const auto& final_barrier_semaphore = artifacts.global_semaphores[1];
    tt::tt_metal::distributed::Synchronize(
        *mesh_device, std::nullopt, {});  // interaction with subdevice needs to be investigated

    artifacts.programs.reserve(tensor_coords.coords().size());
    for (const auto& coord : tensor_coords.coords()) {
        artifacts.programs.push_back(build_dispatch_program_at(
            operation_attributes,
            tensor_args,
            tensor_return_value,
            coord,
            init_barrier_semaphore,
            final_barrier_semaphore));
    }
    return artifacts;
}

}  // namespace ttnn::operations::ccl
