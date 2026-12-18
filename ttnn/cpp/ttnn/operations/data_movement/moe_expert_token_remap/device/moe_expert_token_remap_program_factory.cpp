// SPDX-FileCopyrightText: © 2025 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#include <tt-metalium/experimental/mesh_device_properties.hpp>
#include <tt-metalium/memory/buffer/mesh_buffer.hpp>
#include <tt-metalium/workload/run_args/program_run_args.hpp>
#include <tt-metalium/workload/specification/program_spec.hpp>
#include <tt-metalium/utils/math.hpp>
#include <tt-metalium/utils/work_split.hpp>

#include "moe_expert_token_remap_device_operation.hpp"
#include "ttnn/operations/core/data_movement_kernel/datamovement_kernel_config.hpp"

namespace ttnn::operations::data_movement {

using namespace tt::tt_metal;

ttnn::device_operation::MeshWorkloadArtifacts
MoeExpertTokenRemapDeviceOperation::Multicore::create_mesh_workload_artifacts(
    const operation_attributes_t& operation_attributes,
    const tensor_args_t& tensor_args,
    tensor_return_value_t& tensor_return_value,
    const ttnn::MeshCoordinateRangeSet& tensor_coords) {
    const auto& metadata_tensor = tensor_args.metadata_tensor;
    const auto& mapping_tensor = tensor_args.mapping_tensor;
    const auto& topk_tensor = tensor_args.topk_tensor;

    const auto& metadata_tensor_shape = metadata_tensor.logical_shape();
    const auto batch_size = metadata_tensor_shape[1];
    const auto seq_size = metadata_tensor_shape[2];
    const auto selected_experts_k = metadata_tensor_shape[3];
    const auto experts = mapping_tensor.logical_shape()[-2];

    const auto& output_mapping_tensor = tensor_return_value.at(0);
    const auto& output_reduced_tensor = tensor_return_value.at(1);

    const auto experts_per_device = output_mapping_tensor.logical_shape()[-1];

    const auto l1_alignment =
        tt::tt_metal::experimental::get_device_properties(*mapping_tensor.device()).node_local_mem_alignment();

    const auto mapping_page_size_bytes = mapping_tensor.tensor_spec().compute_page_size_bytes();
    const auto aligned_mapping_page_size_bytes = tt::align(mapping_page_size_bytes, l1_alignment);

    const auto metadata_page_size_bytes = metadata_tensor.tensor_spec().compute_page_size_bytes();
    const auto aligned_metadata_page_size_bytes = tt::align(metadata_page_size_bytes, l1_alignment);

    const auto topk_page_size_bytes = topk_tensor.tensor_spec().compute_page_size_bytes();
    const auto aligned_topk_page_size_bytes = tt::align(topk_page_size_bytes, l1_alignment);

    const auto output_mapping_page_size_bytes = output_mapping_tensor.tensor_spec().compute_page_size_bytes();
    const auto output_reduced_page_size_bytes = output_reduced_tensor.tensor_spec().compute_page_size_bytes();

    // todo maybe, subdevice
    auto* mesh_device = topk_tensor.device();
    const auto grid = mesh_device->compute_with_storage_grid_size();
    // CoreCoord grid = {1,1};

    uint32_t num_cores_x = grid.x;
    uint32_t num_cores_y = grid.y;
    CoreRange total_cores({0, 0}, {num_cores_x - 1, num_cores_y - 1});

    const KernelSpecName READER{"reader"};
    const KernelSpecName WRITER{"writer"};
    const ScratchpadSpecName MAPPING_SP{"mapping"};
    const DFBSpecName LOCAL_EXPERTS_DFB{"local_experts"};
    const DFBSpecName METADATA_DFB{"metadata"};
    const DFBSpecName TOPK_DFB{"topk"};
    const ScratchpadSpecName OUTPUT_MAPPING_SP{"output_mapping"};
    const ScratchpadSpecName OUTPUT_REDUCED_SP{"output_reduced"};
    const TensorParamName TOPK{"topk"};
    const TensorParamName MAPPING{"mapping"};
    const TensorParamName METADATA{"metadata"};
    const TensorParamName OUTPUT_MAPPING{"output_mapping"};
    const TensorParamName OUTPUT_REDUCED{"output_reduced"};

    // full mapping buffer: the reader reads one mapping page at a time into it and scans it itself, so it is a
    // scratchpad.
    ScratchpadSpec mapping_sp{.unique_id = MAPPING_SP, .size_per_node = aligned_mapping_page_size_bytes};

    // scratch space to store and share indices of per device experts
    using local_experts_t = uint16_t;
    const auto aligned_local_expert_page_size_bytes =
        tt::align(experts_per_device * sizeof(local_experts_t), l1_alignment);
    const auto local_experts_dataformat =
        datatype_to_dataformat_converter(tt::tt_metal::convert_to_data_type<local_experts_t>());
    DataflowBufferSpec local_experts_dfb{
        .unique_id = LOCAL_EXPERTS_DFB,
        .entry_size = aligned_local_expert_page_size_bytes,
        .num_entries = 1,
        .data_format_metadata = local_experts_dataformat,
    };

    // metadata page buffer
    constexpr uint32_t metadata_buffer_factor = 1;
    const auto metadata_data_format = datatype_to_dataformat_converter(metadata_tensor.dtype());
    DataflowBufferSpec metadata_dfb{
        .unique_id = METADATA_DFB,
        .entry_size = aligned_metadata_page_size_bytes,
        .num_entries = metadata_buffer_factor,
        .data_format_metadata = metadata_data_format,
    };

    // topk page buffer
    constexpr uint32_t topk_buffer_factor = 2;
    const auto topk_data_format = datatype_to_dataformat_converter(topk_tensor.dtype());
    DataflowBufferSpec topk_dfb{
        .unique_id = TOPK_DFB,
        .entry_size = aligned_topk_page_size_bytes,
        .num_entries = topk_buffer_factor,
        .data_format_metadata = topk_data_format,
    };

    // output mapping and output reduced staging buffers: only the writer touches them, so they are scratchpads.
    const auto output_mapping_data_format = datatype_to_dataformat_converter(output_mapping_tensor.dtype());
    ScratchpadSpec output_mapping_sp{.unique_id = OUTPUT_MAPPING_SP, .size_per_node = output_mapping_page_size_bytes};
    ScratchpadSpec output_reduced_sp{.unique_id = OUTPUT_REDUCED_SP, .size_per_node = output_reduced_page_size_bytes};

    const auto& mesh_view = mesh_device->get_view();

    // slightly abusing this functionality since here we also have a single page if any experts are activated
    constexpr bool local_reduce = true;

    const auto output_datum_size_bytes = tt::datum_size(output_mapping_data_format);
    const auto reduction_size = operation_attributes.reduction_size;
    KernelSpec writer{
        .unique_id = WRITER,
        .source =
            "ttnn/cpp/ttnn/operations/data_movement/moe_expert_token_remap/device/kernels/dataflow/"
            "writer_moe_expert_token_remap.cpp",
        .dfb_bindings =
            {
                DFBBinding{
                    .dfb_spec_name = LOCAL_EXPERTS_DFB,
                    .accessor_name = "local_experts",
                    .endpoint_type = DFBEndpointType::CONSUMER},
                DFBBinding{
                    .dfb_spec_name = METADATA_DFB,
                    .accessor_name = "metadata",
                    .endpoint_type = DFBEndpointType::CONSUMER},
                DFBBinding{
                    .dfb_spec_name = TOPK_DFB, .accessor_name = "data", .endpoint_type = DFBEndpointType::CONSUMER},
            },
        .scratchpad_bindings =
            {
                ScratchpadBinding{.scratchpad_spec_name = OUTPUT_MAPPING_SP, .accessor_name = "output_mapping"},
                ScratchpadBinding{.scratchpad_spec_name = OUTPUT_REDUCED_SP, .accessor_name = "output_reduced"},
            },
        .tensor_bindings =
            {
                TensorBinding{.tensor_parameter_name = OUTPUT_MAPPING, .accessor_name = "output_mapping"},
                TensorBinding{.tensor_parameter_name = OUTPUT_REDUCED, .accessor_name = "output_reduced"},
            },
        .compile_time_args =
            {{"selected_experts_k", selected_experts_k},
             {"num_local_experts", experts_per_device},
             {"output_mapping_page_size_bytes", output_mapping_page_size_bytes},
             {"datum_size_bytes", output_datum_size_bytes},
             {"output_reduced_page_size_bytes", output_reduced_page_size_bytes},
             {"reduction_size", reduction_size}},
        .runtime_arg_schema = {.runtime_arg_names = {"start_idx", "end_idx", "reduce_start_idx"}},
        .hw_config = ttnn::create_writer_datamovement_config(),
    };

    // split work over metadata pages (batch*seq)
    const auto num_metadata_pages = metadata_tensor.mesh_buffer().num_pages();

    const auto [core_page_increments, all_cores] =
        split_work_to_cores_even_multiples(grid, num_metadata_pages, reduction_size);

    uint32_t page_idx_start = 0, page_idx_end = 0;
    std::vector<CoreCoord> utilized_cores = corerange_to_cores(all_cores, std::nullopt);
    TT_FATAL(utilized_cores.size() == core_page_increments.size(), "Internal error");

    // The kernels run on the whole grid; a core outside the work split gets an empty token range.
    KernelRunArgs reader_run_args{.kernel = READER};
    KernelRunArgs writer_run_args{.kernel = WRITER};
    for (const auto& core : corerange_to_cores(CoreRangeSet(total_cores), std::nullopt)) {
        AddRuntimeArgsForNode(
            reader_run_args.runtime_arg_values, core, {{"token_start_idx", 0u}, {"token_end_idx", 0u}});
        AddRuntimeArgsForNode(
            writer_run_args.runtime_arg_values, core, {{"start_idx", 0u}, {"end_idx", 0u}, {"reduce_start_idx", 0u}});
    }

    auto cit = utilized_cores.begin();
    for (auto increment : core_page_increments) {
        page_idx_end += increment;
        AddRuntimeArgsForNode(
            reader_run_args.runtime_arg_values,
            *cit,
            {{"token_start_idx", page_idx_start}, {"token_end_idx", page_idx_end}});

        const uint32_t reduction_idx_start = page_idx_start / reduction_size;

        AddRuntimeArgsForNode(
            writer_run_args.runtime_arg_values,
            *cit,
            {{"start_idx", page_idx_start}, {"end_idx", page_idx_end}, {"reduce_start_idx", reduction_idx_start}});

        page_idx_start += increment;
        ++cit;
    }

    ProgramRunArgs run_args;
    run_args.kernel_run_args = {std::move(reader_run_args), std::move(writer_run_args)};
    run_args.tensor_args = {
        {TOPK, topk_tensor.mesh_tensor()},
        {MAPPING, mapping_tensor.mesh_tensor()},
        {METADATA, metadata_tensor.mesh_tensor()},
        {OUTPUT_MAPPING, output_mapping_tensor.mesh_tensor()},
        {OUTPUT_REDUCED, output_reduced_tensor.mesh_tensor()},
    };

    // The reader bakes in the coordinate's linearized mesh index, so each coordinate gets its own program.
    ttnn::device_operation::MeshWorkloadArtifacts artifacts;
    for (const auto& coord : tensor_coords.coords()) {
        const uint32_t flat_mesh_idx = (coord[0] * mesh_view.num_cols()) + coord[1];

        KernelSpec reader{
            .unique_id = READER,
            .source =
                "ttnn/cpp/ttnn/operations/data_movement/moe_expert_token_remap/device/kernels/dataflow/"
                "reader_all_to_all_combine_metal2.cpp",
            .dfb_bindings =
                {
                    DFBBinding{
                        .dfb_spec_name = LOCAL_EXPERTS_DFB,
                        .accessor_name = "local_experts",
                        .endpoint_type = DFBEndpointType::PRODUCER},
                    DFBBinding{
                        .dfb_spec_name = METADATA_DFB,
                        .accessor_name = "metadata",
                        .endpoint_type = DFBEndpointType::PRODUCER},
                    DFBBinding{
                        .dfb_spec_name = TOPK_DFB, .accessor_name = "data", .endpoint_type = DFBEndpointType::PRODUCER},
                },
            .scratchpad_bindings =
                {
                    ScratchpadBinding{.scratchpad_spec_name = MAPPING_SP, .accessor_name = "mapping"},
                },
            .tensor_bindings =
                {
                    TensorBinding{.tensor_parameter_name = TOPK, .accessor_name = "data"},
                    TensorBinding{.tensor_parameter_name = MAPPING, .accessor_name = "mapping"},
                    TensorBinding{.tensor_parameter_name = METADATA, .accessor_name = "metadata"},
                },
            .compile_time_args =
                {{"num_local_experts", experts_per_device},
                 {"batch_size", batch_size},
                 {"seq_size", seq_size},
                 {"num_mapping_pages", experts},
                 {"linearized_mesh_coord", flat_mesh_idx},
                 {"data_size_bytes", topk_page_size_bytes},
                 {"selected_experts_k", selected_experts_k},
                 {"mapping_page_size_bytes", mapping_page_size_bytes},
                 {"metadata_page_size_bytes", metadata_page_size_bytes},
                 {"locally_reduced", local_reduce}},
            .runtime_arg_schema = {.runtime_arg_names = {"token_start_idx", "token_end_idx"}},
            .hw_config = ttnn::create_reader_datamovement_config(),
        };

        artifacts.programs.push_back({
            .range = ttnn::MeshCoordinateRange(coord),
            .spec =
                ProgramSpec{
                    .name = "moe_expert_token_remap",
                    .kernels = {std::move(reader), writer},
                    .dataflow_buffers = {local_experts_dfb, metadata_dfb, topk_dfb},
                    .scratchpads = {mapping_sp, output_mapping_sp, output_reduced_sp},
                    .tensor_parameters =
                        {
                            TensorParameter{.unique_id = TOPK, .spec = topk_tensor.tensor_spec()},
                            TensorParameter{.unique_id = MAPPING, .spec = mapping_tensor.tensor_spec()},
                            TensorParameter{.unique_id = METADATA, .spec = metadata_tensor.tensor_spec()},
                            TensorParameter{.unique_id = OUTPUT_MAPPING, .spec = output_mapping_tensor.tensor_spec()},
                            TensorParameter{.unique_id = OUTPUT_REDUCED, .spec = output_reduced_tensor.tensor_spec()},
                        },
                    .work_units =
                        {
                            WorkUnitSpec{.name = "main", .kernels = {READER, WRITER}, .target_nodes = total_cores},
                        },
                },
            .run_params = run_args,
        });
    }
    return artifacts;
}

}  // namespace ttnn::operations::data_movement
