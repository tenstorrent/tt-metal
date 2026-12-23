// SPDX-FileCopyrightText: © 2025 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#include <tt-metalium/utils/work_split.hpp>
#include <vector>
#include "ttnn/distributed/types.hpp"
#include "ttnn/operations/ccl/ccl_common.hpp"
#include "ttnn/operations/ccl/common/host/moe_utils.hpp"
#include "cpp/ttnn/operations/ccl/all_to_all_combine/device/all_to_all_combine_device_operation.hpp"
#include "ttnn/operations/core/data_movement_kernel/datamovement_kernel_config.hpp"
#include <tt-metalium/vocabulary/core_coord.hpp>
#include <tt-metalium/mesh/sub_device.hpp>
#include <tt-metalium/experimental/fabric/fabric.hpp>
#include <tt-metalium/experimental/mesh_device_properties.hpp>
#include <tt-metalium/experimental/metal2_host_api/fabric_connections_spec.hpp>
#include <tt-metalium/workload/run_args/program_run_args.hpp>
#include <tt-metalium/workload/specification/program_spec.hpp>
#include <tt-metalium/utils/math.hpp>
#include "ttnn/global_semaphore.hpp"

namespace ttnn::operations::ccl {

namespace {

// One ProgramSpec per coordinate: src_chip_id, the linearized mesh index, the DIRECTIONS define and the fabric routes
// all depend on `mesh_coordinate`.
ttnn::device_operation::MeshWorkloadArtifacts::PerCoordProgram build_combine_program_at(
    const AllToAllCombineDeviceOperation::operation_attributes_t& operation_attributes,
    const AllToAllCombineDeviceOperation::tensor_args_t& tensor_args,
    AllToAllCombineDeviceOperation::tensor_return_value_t& tensor_return_value,
    const ttnn::MeshCoordinate& mesh_coordinate,
    const tt::tt_metal::GlobalSemaphore& init_semaphore,
    const tt::tt_metal::GlobalSemaphore& cross_device_semaphore) {
    using namespace tt::tt_metal;
    using namespace tt::tt_fabric;
    using namespace ttnn::ccl;

    const KernelSpecName READER{"reader"};
    const KernelSpecName WRITER{"writer"};
    const DFBSpecName DATA_DFB{"data"};
    const DFBSpecName LOCAL_EXPERTS_DFB{"local_experts"};
    const DFBSpecName METADATA_DFB{"metadata"};
    const ScratchpadSpecName MAPPING_SP{"mapping"};
    const TensorParamName DATA{"data"};
    const TensorParamName MAPPING{"mapping"};
    const TensorParamName METADATA{"metadata"};
    const TensorParamName OUTPUT{"output"};
    const GlobalSemaphoreParamName INIT{"init"};
    const GlobalSemaphoreParamName CROSS_DEVICE{"cross_device"};
    const tt::tt_metal::experimental::FabricConnectionsSpecName ROUTES{"routes"};

    const auto& input_tensor = tensor_args.input_tensor;
    const auto& metadata_tensor = tensor_args.metadata_tensor;
    const auto& mapping_tensor = tensor_args.mapping_tensor;
    const auto& output_tensor = tensor_return_value;
    const auto num_links = operation_attributes.num_links;
    auto topology = operation_attributes.topology;

    const auto input_dtype = input_tensor.dtype();

    auto* mesh_device = input_tensor.device();
    const auto& mesh_view = mesh_device->get_view();

    const auto fabric_node_id = mesh_device->get_fabric_node_id(mesh_coordinate);
    const uint32_t src_chip_id = (uint32_t)fabric_node_id.chip_id;

    const auto& mapping_shape = mapping_tensor.tensor_spec().logical_shape();
    const auto& metadata_shape = metadata_tensor.tensor_spec().logical_shape();

    const uint32_t num_devices = mesh_view.num_devices();
    const uint32_t batch_size = metadata_shape[1];
    const uint32_t seq_size = metadata_shape[2];
    const uint32_t selected_experts_k = metadata_shape[-1];
    const uint32_t experts = mapping_shape[-2];

    TT_FATAL(experts % num_devices == 0, "Currently assuming that experts are evenly split among devices");
    const uint32_t experts_per_device = experts / num_devices;

    const auto& input_spec = input_tensor.tensor_spec();
    const auto& mapping_spec = mapping_tensor.tensor_spec();
    const auto& metadata_spec = metadata_tensor.tensor_spec();

    const bool input_is_dram = input_tensor.memory_config().buffer_type() == BufferType::DRAM;

    const auto input_page_size_bytes = input_spec.compute_page_size_bytes();
    const auto mapping_page_size_bytes = mapping_spec.compute_page_size_bytes();
    const auto metadata_page_size_bytes = metadata_spec.compute_page_size_bytes();

    const auto device_properties = tt::tt_metal::experimental::get_device_properties(*mesh_device);
    const auto l1_alignment = device_properties.node_local_mem_alignment();
    const auto dram_alignment = device_properties.dram_alignment();

    const auto aligned_input_page_size_bytes = tt::align(input_page_size_bytes, input_is_dram? dram_alignment:l1_alignment);
    const auto aligned_mapping_page_size_bytes = tt::align(mapping_page_size_bytes, l1_alignment);
    const auto aligned_metadata_page_size_bytes = tt::align(metadata_page_size_bytes, l1_alignment);

    const auto input_data_format = datatype_to_dataformat_converter(input_tensor.dtype());
    const auto metadata_data_format = datatype_to_dataformat_converter(metadata_tensor.dtype());

    // Anything less will lead to deadlocks. It's clear why, TODO fix it.
    const uint32_t buffering_factor = experts_per_device;

    const auto subdevice_cores = corerange_to_cores(operation_attributes.worker_core_range_set);

    TT_FATAL(
        subdevice_cores.size() >= num_links,
        "Not enough cores {} to send all links {}",
        subdevice_cores.size(),
        num_links);

    // perform work-split across cores
    uint32_t tokens_per_device = batch_size * seq_size;
    uint32_t tokens_per_core = tt::div_up(tokens_per_device, num_links);
    uint32_t num_cores = std::min(num_links, tt::div_up(tokens_per_device, tokens_per_core));
    auto sender_core_grid = tt::tt_metal::num_cores_to_corerangeset_in_subcoregrids(
        subdevice_cores.at(0), num_cores, operation_attributes.worker_core_range_set, true);
    std::vector<CoreCoord> sender_cores = corerange_to_cores(sender_core_grid);

    // input sharded buffer
    DataflowBufferSpec data_dfb{
        .unique_id = DATA_DFB,
        .entry_size = aligned_input_page_size_bytes,
        .num_entries = buffering_factor,
        .data_format_metadata = input_data_format,
    };

    // full mapping buffer: only the reader reads pages into it and scans them
    ScratchpadSpec mapping_sp{.unique_id = MAPPING_SP, .size_per_node = aligned_mapping_page_size_bytes};

    // scratch space to store and share indices of per device experts
    using local_experts_t = uint16_t;
    const auto aligned_local_expert_page_size_bytes =
        tt::align(experts_per_device * sizeof(local_experts_t), l1_alignment);
    const auto local_experts_dataformat = datatype_to_dataformat_converter(convert_to_data_type<local_experts_t>());
    DataflowBufferSpec local_experts_dfb{
        .unique_id = LOCAL_EXPERTS_DFB,
        .entry_size = aligned_local_expert_page_size_bytes,
        .num_entries = 1,
        .data_format_metadata = local_experts_dataformat,
    };

    // metadata page buffer
    DataflowBufferSpec metadata_dfb{
        .unique_id = METADATA_DFB,
        .entry_size = aligned_metadata_page_size_bytes,
        .num_entries = 1,
        .data_format_metadata = metadata_data_format,
    };

    const uint32_t flat_mesh_idx = common::get_linearized_index(mesh_coordinate, mesh_view);

    const auto& axis = operation_attributes.axis;

    const auto fabric_max_packet_size_bytes = get_tt_fabric_channel_buffer_size_bytes(*mesh_device);
    const uint32_t max_packet_size_bytes =
        input_dtype == DataType::BFLOAT16 ? std::bit_floor(fabric_max_packet_size_bytes) : fabric_max_packet_size_bytes;

    // fabric routing info — enumerated for every device in the mesh in row-major order to
    // build the DEST_CHIP_ID / DEST_MESH_ID define arrays consumed by the writer kernel.
    // Mirrors the legacy use of `all_mesh_coordinates` (passed as tensor_coords.coords()),
    // which for these CCL ops covers the entire mesh.
    std::vector<uint32_t> dest_mesh_id, dest_chip_id;
    for (const auto& coord_fabric_node_id : mesh_view.get_fabric_node_ids()) {
        dest_mesh_id.push_back(*coord_fabric_node_id.mesh_id);
        dest_chip_id.push_back((uint32_t)coord_fabric_node_id.chip_id);
    }
    const auto [neighbors, directions] = common::get_neighbors(mesh_view, mesh_coordinate, topology, axis);

    KernelSpec::CompilerOptions::Defines writer_defines = {
        {"DEST_CHIP_ID", common::stringify(dest_chip_id)},
        {"DEST_MESH_ID", common::stringify(dest_mesh_id)},
        {"DIRECTIONS", common::stringify(directions)}};

    if (axis.has_value()) {
        writer_defines.emplace("REPLICATE_GROUP_AXIS", std::to_string(axis.value()));
    }

    // Legacy placement: the reader on RISCV_1 / NOC_1, the writer (fabric sender) on RISCV_0 / NOC_0.
    auto reader_hw_config = ttnn::create_reader_datamovement_config();
    reader_hw_config.config_1xx->noc = NOC::NOC_1;
    auto writer_hw_config = ttnn::create_writer_datamovement_config();
    writer_hw_config.config_1xx->noc = NOC::NOC_0;

    KernelSpec reader{
        .unique_id = READER,
        .source =
            "ttnn/cpp/ttnn/operations/ccl/all_to_all_combine/device/kernels/dataflow/reader_all_to_all_combine.cpp",
        .dfb_bindings =
            {
                ProducerOf(LOCAL_EXPERTS_DFB, "local_experts"),
                ProducerOf(METADATA_DFB, "metadata"),
                ProducerOf(DATA_DFB, "data"),
            },
        .scratchpad_bindings = {ScratchpadBinding{.scratchpad_spec_name = MAPPING_SP, .accessor_name = "mapping"}},
        .tensor_bindings =
            {
                TensorBinding{.tensor_parameter_name = DATA, .accessor_name = "data"},
                TensorBinding{.tensor_parameter_name = MAPPING, .accessor_name = "mapping"},
                TensorBinding{.tensor_parameter_name = METADATA, .accessor_name = "metadata"},
            },
        .compile_time_args =
            {{"num_local_experts", experts_per_device},
             {"batch_size", batch_size},
             {"seq_size", seq_size},
             {"num_mapping_pages", experts},
             {"linearized_mesh_coord", flat_mesh_idx},
             {"data_size_bytes", static_cast<uint32_t>(input_page_size_bytes)},
             {"selected_experts_k", selected_experts_k},
             {"mapping_page_size_bytes", static_cast<uint32_t>(mapping_page_size_bytes)},
             {"metadata_page_size_bytes", static_cast<uint32_t>(metadata_page_size_bytes)},
             {"locally_reduced", static_cast<uint32_t>(operation_attributes.locally_reduced)}},
        .runtime_arg_schema = {.runtime_arg_names = {"token_start_idx", "token_end_idx"}},
        .hw_config = reader_hw_config,
    };

    KernelSpec writer{
        .unique_id = WRITER,
        .source =
            "ttnn/cpp/ttnn/operations/ccl/all_to_all_combine/device/kernels/dataflow/writer_all_to_all_combine.cpp",
        .compiler_options = {.defines = std::move(writer_defines)},
        .dfb_bindings =
            {
                ConsumerOf(METADATA_DFB, "metadata"),
                ConsumerOf(LOCAL_EXPERTS_DFB, "local_experts"),
                ConsumerOf(DATA_DFB, "data"),
            },
        .tensor_bindings = {TensorBinding{.tensor_parameter_name = OUTPUT, .accessor_name = "output"}},
        .global_semaphore_bindings =
            {
                GlobalSemaphoreBinding{
                    .global_semaphore_parameter_name = CROSS_DEVICE, .accessor_name = "cross_device"},
                GlobalSemaphoreBinding{.global_semaphore_parameter_name = INIT, .accessor_name = "init"},
            },
        .compile_time_args =
            {{"batch_size", batch_size},
             {"seq_size", seq_size},
             {"selected_experts_k", selected_experts_k},
             {"num_local_experts", experts_per_device},
             {"num_devices", num_devices},
             {"src_chip_id", src_chip_id},
             {"data_size_bytes", static_cast<uint32_t>(input_page_size_bytes)},
             {"alignment", static_cast<uint32_t>(l1_alignment)},
             {"mesh_rows", static_cast<uint32_t>(mesh_view.num_rows())},
             {"mesh_cols", static_cast<uint32_t>(mesh_view.num_cols())},
             {"fabric_max_packet_size_bytes", max_packet_size_bytes},
             {"linearized_mesh_coord", flat_mesh_idx},
             {"topology", static_cast<uint32_t>(topology)},
             {"locally_reduced", static_cast<uint32_t>(operation_attributes.locally_reduced)}},
        .runtime_arg_schema = {.runtime_arg_names = {"token_start_idx", "token_end_idx"}},
        .hw_config = writer_hw_config,
    };
    writer.advanced_options.fabric_connection_bindings.push_back(tt::tt_metal::experimental::FabricConnectionBinding{
        .fabric_connections_spec_name = ROUTES, .accessor_name = "routes"});

    KernelRunArgs reader_run_args{.kernel = READER};
    KernelRunArgs writer_run_args{.kernel = WRITER};
    Table<NodeCoord, uint32_t> fabric_links;

    uint32_t link_id = 0;
    uint32_t tokens_per_core_start = 0;
    log_debug(tt::LogOp, "Runtime arguments are being calculated for MeshCoordinate {}", mesh_coordinate);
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
            "Setting runtime args for core {}. It will operate on tokens {} to {}. Global semaphore address: {}",
            sender_core,
            token_range_start,
            token_range_end,
            (uint32_t)cross_device_semaphore.address());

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
        .name = "all_to_all_combine",
        .kernels = {std::move(reader), std::move(writer)},
        .dataflow_buffers = {data_dfb, local_experts_dfb, metadata_dfb},
        .scratchpads = {mapping_sp},
        .tensor_parameters =
            {
                TensorParameter{.unique_id = DATA, .spec = input_spec},
                TensorParameter{.unique_id = MAPPING, .spec = mapping_spec},
                TensorParameter{.unique_id = METADATA, .spec = metadata_spec},
                TensorParameter{.unique_id = OUTPUT, .spec = output_tensor.tensor_spec()},
            },
        .global_semaphore_parameters =
            {
                GlobalSemaphoreParameter{.unique_id = INIT},
                GlobalSemaphoreParameter{.unique_id = CROSS_DEVICE},
            },
        .work_units =
            {
                WorkUnitSpec{.name = "combine", .kernels = {READER, WRITER}, .target_nodes = sender_core_grid},
            },
    };
    spec.advanced_options.fabric_connections.push_back(tt::tt_metal::experimental::FabricConnectionsSpec{
        .unique_id = ROUTES,
        .targets = common::get_fabric_targets(*mesh_device, fabric_node_id, neighbor_fabric_ids),
        .links = std::move(fabric_links),
    });

    ProgramRunArgs run_args;
    run_args.kernel_run_args = {std::move(reader_run_args), std::move(writer_run_args)};
    run_args.tensor_args = {
        {DATA, input_tensor.mesh_tensor()},
        {MAPPING, mapping_tensor.mesh_tensor()},
        {METADATA, metadata_tensor.mesh_tensor()},
        {OUTPUT, output_tensor.mesh_tensor()},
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
AllToAllCombineDeviceOperation::AllToAllCombineFromSparse::create_mesh_workload_artifacts(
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
        artifacts.programs.push_back(build_combine_program_at(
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
