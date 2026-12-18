// SPDX-FileCopyrightText: © 2025 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#include <tt-metalium/experimental/mesh_device_properties.hpp>
#include <tt-metalium/memory/buffer/mesh_buffer.hpp>
#include <tt-metalium/workload/run_args/program_run_args.hpp>
#include <tt-metalium/workload/specification/program_spec.hpp>
#include <tt-metalium/utils/math.hpp>

#include "moe_routing_remap_device_operation.hpp"
#include "ttnn/operations/core/data_movement_kernel/datamovement_kernel_config.hpp"

namespace {

uint32_t compute_weight_count_offset(
    const ttnn::MeshCoordinate& mesh_coordinate, uint32_t cluster_axis, uint32_t non_zero_per_device) {
    if (cluster_axis == 0) {
        return mesh_coordinate[0] * non_zero_per_device;
    }
    if (cluster_axis == 1) {
        return mesh_coordinate[1] * non_zero_per_device;
    }
    TT_THROW("Unsupported cluster axis");
    return 0;
}
}  // unnamed namespace

namespace ttnn::operations::data_movement {

using namespace tt::tt_metal;

ttnn::device_operation::MeshWorkloadArtifacts
MoeRoutingRemapDeviceOperation::SingleCore::create_mesh_workload_artifacts(
    const operation_attributes_t& operation_attributes,
    const tensor_args_t& tensor_args,
    tensor_return_value_t& tensor_return_value,
    const ttnn::MeshCoordinateRangeSet& tensor_coords) {
    const auto& routing_weights = tensor_args.input_routing_weights;
    const auto non_zero_weight_size = operation_attributes.non_zero_weight_size;
    const auto expert_parallel_size = operation_attributes.expert_parallel_size;
    const auto cluster_axis = operation_attributes.cluster_axis;
    const auto num_cluster_experts = routing_weights.logical_shape()[-1];
    const uint32_t non_zero_per_device = non_zero_weight_size / expert_parallel_size;

    const auto l1_alignment =
        tt::tt_metal::experimental::get_device_properties(*routing_weights.device()).node_local_mem_alignment();

    const auto routing_weight_page_size_bytes = routing_weights.tensor_spec().compute_page_size_bytes();
    const auto aligned_routing_weight_page_size_bytes = tt::align(routing_weight_page_size_bytes, l1_alignment);

    // single core is fine
    const NodeCoord utilized_core{0, 0};

    const KernelSpecName READER{"reader"};
    const KernelSpecName WRITER{"writer"};
    const DFBSpecName ROUTING_WEIGHTS_DFB{"routing_weights"};
    const DFBSpecName LOCAL_WEIGHTS_IDXS_DFB{"local_weights_idxs"};
    const ScratchpadSpecName LOCAL_WEIGHTS_SP{"local_weights"};
    const TensorParamName ROUTING_WEIGHTS{"routing_weights"};
    const TensorParamName LOCAL_WEIGHTS{"local_weights"};

    // input routing weight buffer
    const auto routing_weights_format = datatype_to_dataformat_converter(routing_weights.dtype());
    DataflowBufferSpec routing_weights_dfb{
        .unique_id = ROUTING_WEIGHTS_DFB,
        .entry_size = aligned_routing_weight_page_size_bytes,
        .num_entries = 1,
        .data_format_metadata = routing_weights_format,
    };

    // store indices of per device non-zero weights
    using local_weights_idxs_t = uint16_t;
    const auto aligned_local_weights_idxs_page_size_bytes =
        tt::align(non_zero_per_device * sizeof(local_weights_idxs_t), l1_alignment);
    const auto local_weights_idxs_dataformat =
        datatype_to_dataformat_converter(tt::tt_metal::convert_to_data_type<local_weights_idxs_t>());
    DataflowBufferSpec local_weights_idxs_dfb{
        .unique_id = LOCAL_WEIGHTS_IDXS_DFB,
        .entry_size = aligned_local_weights_idxs_page_size_bytes,
        .num_entries = 1,
        .data_format_metadata = local_weights_idxs_dataformat,
    };

    // output routing weight buffer
    const auto local_weights_page_size_bytes = tensor_return_value.tensor_spec().compute_page_size_bytes();
    const auto aligned_local_weights_page_size_bytes = tt::align(local_weights_page_size_bytes, l1_alignment);
    // this actually needs to be the same datatype as the input. Also checked `validate`
    const auto local_weights_format = datatype_to_dataformat_converter(tensor_return_value.dtype());

    TT_FATAL(local_weights_format == routing_weights_format, "Input and output datatypes need to be the same");

    // Only the writer touches it (zero-fill, scatter, then one NoC write out), so it is a scratchpad.
    ScratchpadSpec local_weights_sp{
        .unique_id = LOCAL_WEIGHTS_SP, .size_per_node = aligned_local_weights_page_size_bytes};

    const auto input_datum_size_bytes = tt::datum_size(local_weights_format);

    KernelSpec reader{
        .unique_id = READER,
        .source =
            "ttnn/cpp/ttnn/operations/data_movement/moe_routing_remap/device/kernels/dataflow/"
            "reader_moe_routing_remap.cpp",
        .dfb_bindings =
            {
                DFBBinding{
                    .dfb_spec_name = ROUTING_WEIGHTS_DFB,
                    .accessor_name = "routing_weights",
                    .endpoint_type = DFBEndpointType::PRODUCER},
                DFBBinding{
                    .dfb_spec_name = LOCAL_WEIGHTS_IDXS_DFB,
                    .accessor_name = "local_weights_idxs",
                    .endpoint_type = DFBEndpointType::PRODUCER},
            },
        .tensor_bindings =
            {
                TensorBinding{.tensor_parameter_name = ROUTING_WEIGHTS, .accessor_name = "routing_weights"},
            },
        .compile_time_args =
            {{"num_cluster_experts", num_cluster_experts},
             {"num_non_zero_per_device", non_zero_per_device},
             {"weight_datum_size_bytes", input_datum_size_bytes}},
        .runtime_arg_schema = {.runtime_arg_names = {"device_weights_count_offset"}},
        .hw_config = ttnn::create_reader_datamovement_config(),
    };

    KernelSpec writer{
        .unique_id = WRITER,
        .source =
            "ttnn/cpp/ttnn/operations/data_movement/moe_routing_remap/device/kernels/dataflow/"
            "writer_moe_routing_remap.cpp",
        .dfb_bindings =
            {
                DFBBinding{
                    .dfb_spec_name = ROUTING_WEIGHTS_DFB,
                    .accessor_name = "routing_weights",
                    .endpoint_type = DFBEndpointType::CONSUMER},
                DFBBinding{
                    .dfb_spec_name = LOCAL_WEIGHTS_IDXS_DFB,
                    .accessor_name = "local_weights_idxs",
                    .endpoint_type = DFBEndpointType::CONSUMER},
            },
        .scratchpad_bindings =
            {
                ScratchpadBinding{.scratchpad_spec_name = LOCAL_WEIGHTS_SP, .accessor_name = "local_weights"},
            },
        .tensor_bindings =
            {
                TensorBinding{.tensor_parameter_name = LOCAL_WEIGHTS, .accessor_name = "local_weights"},
            },
        .compile_time_args =
            {{"num_cluster_experts", num_cluster_experts},
             {"num_non_zero_per_device", non_zero_per_device},
             {"weight_datum_size_bytes", input_datum_size_bytes}},
        .hw_config = ttnn::create_writer_datamovement_config(),
    };

    const ProgramSpec spec{
        .name = "moe_routing_remap",
        .kernels = {std::move(reader), std::move(writer)},
        .dataflow_buffers = {std::move(routing_weights_dfb), std::move(local_weights_idxs_dfb)},
        .scratchpads = {std::move(local_weights_sp)},
        .tensor_parameters =
            {
                TensorParameter{.unique_id = ROUTING_WEIGHTS, .spec = routing_weights.tensor_spec()},
                TensorParameter{.unique_id = LOCAL_WEIGHTS, .spec = tensor_return_value.tensor_spec()},
            },
        .work_units =
            {
                WorkUnitSpec{.name = "main", .kernels = {READER, WRITER}, .target_nodes = utilized_core},
            },
    };

    // device_weights_count_offset is per-coord, so each coordinate gets its own program. Cache hits
    // refresh the tensor bindings and keep the per-coord offset intact.
    ttnn::device_operation::MeshWorkloadArtifacts artifacts;
    for (const auto& coord : tensor_coords.coords()) {
        const auto device_weights_count_offset = compute_weight_count_offset(coord, cluster_axis, non_zero_per_device);

        KernelRunArgs reader_run_args{.kernel = READER};
        reader_run_args.runtime_arg_values["device_weights_count_offset"][utilized_core] = device_weights_count_offset;

        ProgramRunArgs run_args;
        run_args.kernel_run_args = {std::move(reader_run_args)};
        run_args.tensor_args = {
            {ROUTING_WEIGHTS, routing_weights.mesh_tensor()},
            {LOCAL_WEIGHTS, tensor_return_value.mesh_tensor()},
        };
        artifacts.programs.push_back({
            .range = ttnn::MeshCoordinateRange(coord),
            .spec = spec,
            .run_params = std::move(run_args),
        });
    }
    return artifacts;
}

}  // namespace ttnn::operations::data_movement
