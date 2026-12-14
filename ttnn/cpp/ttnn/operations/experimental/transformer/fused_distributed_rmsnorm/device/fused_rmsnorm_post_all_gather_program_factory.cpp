// SPDX-FileCopyrightText: © 2025 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#include "fused_rmsnorm_post_all_gather_device_operation.hpp"

#include <bit>

#include <tt-metalium/utils/work_split.hpp>
#include <tt-metalium/workload/legacy/host_api.hpp>
#include <tt-metalium/data_formats/tile_constants.hpp>
#include <tt-metalium/utils/math.hpp>
#include <tt-metalium/workload/specification/program_spec.hpp>
#include <tt-metalium/workload/run_args/program_run_args.hpp>

#include "ttnn/operations/core/data_movement_kernel/datamovement_kernel_config.hpp"

namespace ttnn::experimental::prim {

ttnn::device_operation::ProgramArtifacts FusedRMSNormPostAllGatherProgramFactory::create_program_artifacts(
    const FusedRmsnormPostAllGatherParams& operation_attributes,
    const FusedRmsnormPostAllGatherInputs& tensor_args,
    Tensor& output_tensor) {
    using namespace tt::constants;
    using namespace tt::tt_metal;

    const KernelSpecName READER{"reader"};
    const KernelSpecName WRITER{"writer"};
    const KernelSpecName COMPUTE{"compute"};
    const DFBSpecName INPUT_DFB{"input"};
    const DFBSpecName STATS_DFB{"stats"};
    const DFBSpecName REDUCE_SCALAR_DFB{"reduce_scalar"};
    const DFBSpecName EPSILON_DFB{"epsilon"};
    const DFBSpecName REDUCE_RESULT_DFB{"reduce_result"};
    const DFBSpecName OUTPUT_DFB{"output"};
    const DFBSpecName WEIGHT_DFB{"weight"};
    const DFBSpecName INTERMEDIATE_DFB{"intermediate"};
    const DFBSpecName TRANSFORMATION_MAT_DFB{"transformation_mat"};
    const DFBSpecName ROPE_COS_DFB{"rope_cos"};
    const DFBSpecName ROPE_SIN_DFB{"rope_sin"};
    const DFBSpecName ROTATED_INPUT_DFB{"rotated_input"};
    const TensorParamName INPUT{"input"};
    const TensorParamName STATS{"stats"};
    const TensorParamName WEIGHT{"weight"};
    const TensorParamName TRANSFORMATION_MAT{"transformation_mat"};
    const TensorParamName ROPE_COS{"rope_cos"};
    const TensorParamName ROPE_SIN{"rope_sin"};
    const TensorParamName OUTPUT{"output"};

    const auto& input_tensor = tensor_args.input_tensor;
    const auto& stats_tensor = tensor_args.stats_tensor;
    const auto& weight_tensor = tensor_args.weight;
    const auto& transformation_mat = tensor_args.transformation_mat;
    const auto& rope_cos = tensor_args.rope_cos;
    const auto& rope_sin = tensor_args.rope_sin;

    const float eps = operation_attributes.eps;
    const uint32_t num_heads = operation_attributes.num_heads;
    const auto& compute_kernel_config = operation_attributes.compute_kernel_config;

    const bool has_weight = weight_tensor.has_value();
    const bool fuse_rope = transformation_mat.has_value();

    const auto& input_shape = input_tensor.padded_shape();
    const uint32_t W = input_shape[-1];
    const uint32_t H = input_shape[-2];

    const uint32_t num_tile_cols = W / TILE_WIDTH;
    const uint32_t num_tile_rows = H / TILE_HEIGHT;
    const uint32_t head_dim_tiles = num_tile_cols / num_heads;

    const uint32_t stats_tiles_cols = stats_tensor.padded_shape()[-1] / TILE_WIDTH;
    // AllGather results in a tensor with num_devices columns of tiles
    const uint32_t num_devices = stats_tiles_cols;
    TT_FATAL(num_devices > 0, "Number of devices must be greater than 0");

    log_debug(tt::LogOp, "W: {}", W);
    log_debug(tt::LogOp, "H: {}", H);
    log_debug(tt::LogOp, "num_tile_rows: {}", num_tile_rows);
    log_debug(tt::LogOp, "num_tile_cols: {}", num_tile_cols);
    log_debug(tt::LogOp, "stats_tiles_cols: {}", stats_tiles_cols);
    log_debug(tt::LogOp, "num_devices: {}", num_devices);
    log_debug(tt::LogOp, "has_weight: {}", has_weight);
    log_debug(tt::LogOp, "fuse_rope: {}", fuse_rope);
    log_debug(tt::LogOp, "num_heads: {}", num_heads);
    log_debug(tt::LogOp, "head_dim_tiles: {}", head_dim_tiles);

    ////////////////////////////////////////////////////////////////////////////
    //                       Device Setup
    //////////////////////////////////////////////////////////////////////////
    MeshDevice* device = input_tensor.device();
    const auto grid_size = device->compute_with_storage_grid_size();
    const auto core_grid = CoreRange({0, 0}, {grid_size.x - 1, grid_size.y - 1});
    const CoreRangeSet core_grid_set(core_grid);
    const uint32_t num_cores = core_grid.size();

    ////////////////////////////////////////////////////////////////////////////
    //                Dataflow Buffer Data Format Setup
    //////////////////////////////////////////////////////////////////////////
    auto [math_fidelity, math_approx_mode, fp32_dest_acc_en, packer_l1_acc, dst_full_sync_en] =
        get_compute_kernel_config_args(device->arch(), compute_kernel_config);

    const uint32_t dst_reg_count = get_dest_reg_count(compute_kernel_config);

    tt::DataFormat input_data_format = tt::tt_metal::datatype_to_dataformat_converter(input_tensor.dtype());
    tt::DataFormat output_data_format = tt::tt_metal::datatype_to_dataformat_converter(output_tensor.dtype());
    tt::DataFormat stats_data_format = tt::tt_metal::datatype_to_dataformat_converter(stats_tensor.dtype());
    tt::DataFormat intermediate_data_format = fp32_dest_acc_en ? tt::DataFormat::Float32 : tt::DataFormat::Float16_b;
    tt::DataFormat reduce_scalar_data_format =
        (input_tensor.dtype() == DataType::FLOAT32) ? tt::DataFormat::Float32 : tt::DataFormat::Float16_b;

    tt::DataFormat weight_data_format =
        has_weight ? tt::tt_metal::datatype_to_dataformat_converter(weight_tensor.value().dtype())
                   : tt::DataFormat::Float16_b;

    tt::DataFormat transformation_mat_data_format =
        fuse_rope ? tt::tt_metal::datatype_to_dataformat_converter(transformation_mat.value().dtype())
                  : tt::DataFormat::Float16_b;
    tt::DataFormat rope_cos_data_format = fuse_rope
                                              ? tt::tt_metal::datatype_to_dataformat_converter(rope_cos.value().dtype())
                                              : tt::DataFormat::Float16_b;
    tt::DataFormat rope_sin_data_format = fuse_rope
                                              ? tt::tt_metal::datatype_to_dataformat_converter(rope_sin.value().dtype())
                                              : tt::DataFormat::Float16_b;

    uint32_t input_tile_size = tt::tile_size(input_data_format);
    uint32_t output_tile_size = tt::tile_size(output_data_format);
    uint32_t intermediate_tile_size = tt::tile_size(intermediate_data_format);
    uint32_t reduce_scalar_tile_size = tt::tile_size(reduce_scalar_data_format);
    uint32_t stats_tile_size = tt::tile_size(stats_data_format);
    uint32_t weight_tile_size = tt::tile_size(weight_data_format);
    uint32_t transformation_mat_tile_size = tt::tile_size(transformation_mat_data_format);
    uint32_t rope_cos_tile_size = tt::tile_size(rope_cos_data_format);
    uint32_t rope_sin_tile_size = tt::tile_size(rope_sin_data_format);

    log_debug(tt::LogOp, "input_data_format: {}", input_data_format);
    log_debug(tt::LogOp, "output_data_format: {}", output_data_format);
    log_debug(tt::LogOp, "stats_data_format: {}", stats_data_format);
    log_debug(tt::LogOp, "intermediate_data_format: {}", intermediate_data_format);
    log_debug(tt::LogOp, "reduce_scalar_data_format: {}", reduce_scalar_data_format);
    log_debug(tt::LogOp, "weight_data_format: {}", weight_data_format);
    log_debug(tt::LogOp, "transformation_mat_data_format: {}", transformation_mat_data_format);
    log_debug(tt::LogOp, "rope_cos_data_format: {}", rope_cos_data_format);
    log_debug(tt::LogOp, "rope_sin_data_format: {}", rope_sin_data_format);

    ////////////////////////////////////////////////////////////////////////////
    //                         Parameters Setup
    //////////////////////////////////////////////////////////////////////////
    /*
    DFB input: input
    DFB stats: stats
    DFB reduce_scalar: reduce scalar
    DFB epsilon: epsilon
    DFB reduce_result: reduce result
    DFB output: output

    if (has_weight)
        DFB weight: weight

    if (has_weight or fuse_rope)
        DFB intermediate: intermediate hold x * RMS before applying weight or rope

    if (fuse_rope)
        DFB transformation_mat: transformation mat
        DFB rope_cos: rope cos
        DFB rope_sin: rope sin
        DFB rotated_input: rotated input
    */

    constexpr uint32_t double_buffer_constant = 2;
    const uint32_t input_dfb_num_tiles = dst_reg_count * double_buffer_constant;
    const uint32_t stats_dfb_num_tiles = stats_tiles_cols * double_buffer_constant;
    const uint32_t reduce_scalar_dfb_num_tiles = 1;
    const uint32_t epsilon_dfb_num_tiles = 1;
    const uint32_t reduce_result_dfb_num_tiles = 1;
    const uint32_t output_dfb_num_tiles = dst_reg_count * double_buffer_constant;
    // kernels use the weight DFB in granularity of dst_reg_count, so we need to size appropriately
    const uint32_t weight_dfb_num_tiles = tt::round_up(num_tile_cols, dst_reg_count);
    const uint32_t intermediate_dfb_num_tiles = dst_reg_count;
    const uint32_t transformation_mat_dfb_num_tiles = 1;
    const uint32_t rope_cos_sin_dfb_num_tiles = head_dim_tiles;

    const uint32_t epsilon_packed = std::bit_cast<uint32_t>(eps);

    // The kernels gate every use of the optional weight / ROPE buffers and tensors on these defines.
    KernelSpec::CompilerOptions::Defines fusion_defines;
    if (has_weight) {
        fusion_defines.emplace("HAS_WEIGHT", "1");
    }
    if (fuse_rope) {
        fusion_defines.emplace("FUSE_ROPE", "1");
    }

    const auto* compute_kernel_file =
        "ttnn/cpp/ttnn/operations/experimental/transformer/fused_distributed_rmsnorm/device/kernels/compute/"
        "rmsnorm_post_allgather.cpp";

    const uint32_t num_tile_rows_per_core = tt::div_up(num_tile_rows, num_cores);

    const auto cores = corerange_to_cores(core_grid, num_cores, true);

    ////////////////////////////////////////////////////////////////////////////
    //                      Build ProgramSpec
    ////////////////////////////////////////////////////////////////////////////
    // Reader kernel
    KernelSpec reader_spec{
        .unique_id = READER,
        .source =
            "ttnn/cpp/ttnn/operations/experimental/transformer/fused_distributed_rmsnorm/device/kernels/dataflow/"
            "rms_post_allgather_reader.cpp",
        .compiler_options = {.defines = fusion_defines},
        .dfb_bindings =
            {
                DFBBinding{
                    .dfb_spec_name = INPUT_DFB,
                    .accessor_name = "input",
                    .endpoint_type = DFBEndpointType::PRODUCER,
                },
                DFBBinding{
                    .dfb_spec_name = STATS_DFB,
                    .accessor_name = "stats",
                    .endpoint_type = DFBEndpointType::PRODUCER,
                },
                DFBBinding{
                    .dfb_spec_name = REDUCE_SCALAR_DFB,
                    .accessor_name = "reduce_scalar",
                    .endpoint_type = DFBEndpointType::PRODUCER,
                },
                DFBBinding{
                    .dfb_spec_name = EPSILON_DFB,
                    .accessor_name = "epsilon",
                    .endpoint_type = DFBEndpointType::PRODUCER,
                },
            },
        .tensor_bindings =
            {
                TensorBinding{
                    .tensor_parameter_name = INPUT,
                    .accessor_name = "input",
                },
                TensorBinding{
                    .tensor_parameter_name = STATS,
                    .accessor_name = "stats",
                },
            },
        .compile_time_args =
            {
                {"num_tile_cols", num_tile_cols},
                {"block_size", dst_reg_count},
                {"stats_tiles_cols", stats_tiles_cols},
                {"reduce_factor", W * num_devices},
                {"epsilon_value", epsilon_packed},
                {"head_dim_tiles", head_dim_tiles},
            },
        .runtime_arg_schema = {.runtime_arg_names = {"tile_row_start", "tile_row_end"}},
        .hw_config = ttnn::create_reader_datamovement_config(),
    };

    // Writer kernel
    KernelSpec writer_spec{
        .unique_id = WRITER,
        .source =
            "ttnn/cpp/ttnn/operations/experimental/transformer/fused_distributed_rmsnorm/device/kernels/dataflow/"
            "rms_post_allgather_writer.cpp",
        .dfb_bindings =
            {
                DFBBinding{
                    .dfb_spec_name = OUTPUT_DFB,
                    .accessor_name = "output",
                    .endpoint_type = DFBEndpointType::CONSUMER,
                },
            },
        .tensor_bindings =
            {
                TensorBinding{
                    .tensor_parameter_name = OUTPUT,
                    .accessor_name = "output",
                },
            },
        .compile_time_args =
            {
                {"num_tile_cols", num_tile_cols},
                {"block_size", dst_reg_count},
                {"head_dim_tiles", head_dim_tiles},
                {"num_heads", num_heads},
                {"num_tile_rows", num_tile_rows},
            },
        .runtime_arg_schema = {.runtime_arg_names = {"tile_row_start", "tile_row_end"}},
        .hw_config = ttnn::create_writer_datamovement_config(),
    };

    // Compute kernel
    auto compute_hw_config = ttnn::to_compute_hardware_config(compute_kernel_config);
    if (fp32_dest_acc_en) {
        // Float32 DFBs the compute kernel consumes; they unpack to SrcA/B as before.
        compute_hw_config.unpack_modes.emplace(REDUCE_RESULT_DFB, UnpackMode::UnpackToSrc);
        if (has_weight || fuse_rope) {
            compute_hw_config.unpack_modes.emplace(INTERMEDIATE_DFB, UnpackMode::UnpackToSrc);
        }
        if (stats_data_format == tt::DataFormat::Float32) {
            compute_hw_config.unpack_modes.emplace(STATS_DFB, UnpackMode::UnpackToSrc);
        }
        if (fuse_rope && rope_cos_data_format == tt::DataFormat::Float32) {
            compute_hw_config.unpack_modes.emplace(ROPE_COS_DFB, UnpackMode::UnpackToSrc);
        }
        if (fuse_rope && rope_sin_data_format == tt::DataFormat::Float32) {
            compute_hw_config.unpack_modes.emplace(ROPE_SIN_DFB, UnpackMode::UnpackToSrc);
        }
    }
    KernelSpec compute_spec{
        .unique_id = COMPUTE,
        .source = compute_kernel_file,
        .compiler_options = {.defines = fusion_defines, .opt_level = KernelBuildOptLevel::O3},
        .dfb_bindings =
            {
                DFBBinding{
                    .dfb_spec_name = INPUT_DFB,
                    .accessor_name = "input",
                    .endpoint_type = DFBEndpointType::CONSUMER,
                },
                DFBBinding{
                    .dfb_spec_name = STATS_DFB,
                    .accessor_name = "stats",
                    .endpoint_type = DFBEndpointType::CONSUMER,
                },
                DFBBinding{
                    .dfb_spec_name = REDUCE_SCALAR_DFB,
                    .accessor_name = "reduce_scalar",
                    .endpoint_type = DFBEndpointType::CONSUMER,
                },
                DFBBinding{
                    .dfb_spec_name = EPSILON_DFB,
                    .accessor_name = "epsilon",
                    .endpoint_type = DFBEndpointType::CONSUMER,
                },
                DFBBinding{
                    .dfb_spec_name = REDUCE_RESULT_DFB,
                    .accessor_name = "reduce_result",
                    .endpoint_type = DFBEndpointType::PRODUCER,
                },
                DFBBinding{
                    .dfb_spec_name = REDUCE_RESULT_DFB,
                    .accessor_name = "reduce_result",
                    .endpoint_type = DFBEndpointType::CONSUMER,
                },
                DFBBinding{
                    .dfb_spec_name = OUTPUT_DFB,
                    .accessor_name = "output",
                    .endpoint_type = DFBEndpointType::PRODUCER,
                },
            },
        .compile_time_args =
            {
                {"num_tile_cols", num_tile_cols},
                {"block_size", dst_reg_count},
                {"stats_tiles_cols", stats_tiles_cols},
                {"head_dim_tiles", head_dim_tiles},
            },
        .runtime_arg_schema = {.runtime_arg_names = {"num_tile_rows_to_process"}},
        .hw_config = compute_hw_config,
    };

    Group<DataflowBufferSpec> dataflow_buffers = {
        DataflowBufferSpec{
            .unique_id = INPUT_DFB,
            .entry_size = input_tile_size,
            .num_entries = input_dfb_num_tiles,
            .data_format_metadata = input_data_format,
        },
        DataflowBufferSpec{
            .unique_id = STATS_DFB,
            .entry_size = stats_tile_size,
            .num_entries = stats_dfb_num_tiles,
            .data_format_metadata = stats_data_format,
        },
        DataflowBufferSpec{
            .unique_id = REDUCE_SCALAR_DFB,
            .entry_size = reduce_scalar_tile_size,
            .num_entries = reduce_scalar_dfb_num_tiles,
            .data_format_metadata = reduce_scalar_data_format,
        },
        DataflowBufferSpec{
            .unique_id = EPSILON_DFB,
            .entry_size = reduce_scalar_tile_size,
            .num_entries = epsilon_dfb_num_tiles,
            .data_format_metadata = reduce_scalar_data_format,
        },
        DataflowBufferSpec{
            .unique_id = REDUCE_RESULT_DFB,
            .entry_size = intermediate_tile_size,
            .num_entries = reduce_result_dfb_num_tiles,
            .data_format_metadata = intermediate_data_format,
        },
        DataflowBufferSpec{
            .unique_id = OUTPUT_DFB,
            .entry_size = output_tile_size,
            .num_entries = output_dfb_num_tiles,
            .data_format_metadata = output_data_format,
        },
    };

    Group<TensorParameter> tensor_parameters = {
        TensorParameter{.unique_id = INPUT, .spec = input_tensor.mesh_tensor().tensor_spec()},
        TensorParameter{.unique_id = STATS, .spec = stats_tensor.mesh_tensor().tensor_spec()},
        TensorParameter{.unique_id = OUTPUT, .spec = output_tensor.mesh_tensor().tensor_spec()},
    };
    ProgramRunArgs run_args;
    run_args.tensor_args.emplace(INPUT, input_tensor.mesh_tensor());
    run_args.tensor_args.emplace(STATS, stats_tensor.mesh_tensor());
    run_args.tensor_args.emplace(OUTPUT, output_tensor.mesh_tensor());

    if (has_weight) {
        dataflow_buffers.push_back(DataflowBufferSpec{
            .unique_id = WEIGHT_DFB,
            .entry_size = weight_tile_size,
            .num_entries = weight_dfb_num_tiles,
            .data_format_metadata = weight_data_format,
        });
        reader_spec.dfb_bindings.push_back(DFBBinding{
            .dfb_spec_name = WEIGHT_DFB,
            .accessor_name = "weight",
            .endpoint_type = DFBEndpointType::PRODUCER,
        });
        compute_spec.dfb_bindings.push_back(DFBBinding{
            .dfb_spec_name = WEIGHT_DFB,
            .accessor_name = "weight",
            .endpoint_type = DFBEndpointType::CONSUMER,
        });
        reader_spec.tensor_bindings.push_back(TensorBinding{
            .tensor_parameter_name = WEIGHT,
            .accessor_name = "weight",
        });
        tensor_parameters.push_back(
            TensorParameter{.unique_id = WEIGHT, .spec = weight_tensor.value().mesh_tensor().tensor_spec()});
        run_args.tensor_args.emplace(WEIGHT, weight_tensor.value().mesh_tensor());
    }

    if (has_weight || fuse_rope) {
        dataflow_buffers.push_back(DataflowBufferSpec{
            .unique_id = INTERMEDIATE_DFB,
            .entry_size = intermediate_tile_size,
            .num_entries = intermediate_dfb_num_tiles,
            .data_format_metadata = intermediate_data_format,
        });
        compute_spec.dfb_bindings.push_back(DFBBinding{
            .dfb_spec_name = INTERMEDIATE_DFB,
            .accessor_name = "intermediate",
            .endpoint_type = DFBEndpointType::PRODUCER,
        });
        compute_spec.dfb_bindings.push_back(DFBBinding{
            .dfb_spec_name = INTERMEDIATE_DFB,
            .accessor_name = "intermediate",
            .endpoint_type = DFBEndpointType::CONSUMER,
        });
    }

    if (fuse_rope) {
        dataflow_buffers.push_back(DataflowBufferSpec{
            .unique_id = TRANSFORMATION_MAT_DFB,
            .entry_size = transformation_mat_tile_size,
            .num_entries = transformation_mat_dfb_num_tiles,
            .data_format_metadata = transformation_mat_data_format,
        });
        dataflow_buffers.push_back(DataflowBufferSpec{
            .unique_id = ROPE_COS_DFB,
            .entry_size = rope_cos_tile_size,
            .num_entries = rope_cos_sin_dfb_num_tiles,
            .data_format_metadata = rope_cos_data_format,
        });
        dataflow_buffers.push_back(DataflowBufferSpec{
            .unique_id = ROPE_SIN_DFB,
            .entry_size = rope_sin_tile_size,
            .num_entries = rope_cos_sin_dfb_num_tiles,
            .data_format_metadata = rope_sin_data_format,
        });
        dataflow_buffers.push_back(DataflowBufferSpec{
            .unique_id = ROTATED_INPUT_DFB,
            .entry_size = input_tile_size,
            .num_entries = intermediate_dfb_num_tiles,
            .data_format_metadata = input_data_format,
        });
        reader_spec.dfb_bindings.push_back(DFBBinding{
            .dfb_spec_name = TRANSFORMATION_MAT_DFB,
            .accessor_name = "transformation_mat",
            .endpoint_type = DFBEndpointType::PRODUCER,
        });
        reader_spec.dfb_bindings.push_back(DFBBinding{
            .dfb_spec_name = ROPE_COS_DFB,
            .accessor_name = "rope_cos",
            .endpoint_type = DFBEndpointType::PRODUCER,
        });
        reader_spec.dfb_bindings.push_back(DFBBinding{
            .dfb_spec_name = ROPE_SIN_DFB,
            .accessor_name = "rope_sin",
            .endpoint_type = DFBEndpointType::PRODUCER,
        });
        compute_spec.dfb_bindings.push_back(DFBBinding{
            .dfb_spec_name = TRANSFORMATION_MAT_DFB,
            .accessor_name = "transformation_mat",
            .endpoint_type = DFBEndpointType::CONSUMER,
        });
        compute_spec.dfb_bindings.push_back(DFBBinding{
            .dfb_spec_name = ROPE_COS_DFB,
            .accessor_name = "rope_cos",
            .endpoint_type = DFBEndpointType::CONSUMER,
        });
        compute_spec.dfb_bindings.push_back(DFBBinding{
            .dfb_spec_name = ROPE_SIN_DFB,
            .accessor_name = "rope_sin",
            .endpoint_type = DFBEndpointType::CONSUMER,
        });
        compute_spec.dfb_bindings.push_back(DFBBinding{
            .dfb_spec_name = ROTATED_INPUT_DFB,
            .accessor_name = "rotated_input",
            .endpoint_type = DFBEndpointType::PRODUCER,
        });
        compute_spec.dfb_bindings.push_back(DFBBinding{
            .dfb_spec_name = ROTATED_INPUT_DFB,
            .accessor_name = "rotated_input",
            .endpoint_type = DFBEndpointType::CONSUMER,
        });
        reader_spec.tensor_bindings.push_back(TensorBinding{
            .tensor_parameter_name = TRANSFORMATION_MAT,
            .accessor_name = "transformation_mat",
        });
        reader_spec.tensor_bindings.push_back(TensorBinding{
            .tensor_parameter_name = ROPE_COS,
            .accessor_name = "rope_cos",
        });
        reader_spec.tensor_bindings.push_back(TensorBinding{
            .tensor_parameter_name = ROPE_SIN,
            .accessor_name = "rope_sin",
        });
        tensor_parameters.push_back(TensorParameter{
            .unique_id = TRANSFORMATION_MAT, .spec = transformation_mat.value().mesh_tensor().tensor_spec()});
        tensor_parameters.push_back(
            TensorParameter{.unique_id = ROPE_COS, .spec = rope_cos.value().mesh_tensor().tensor_spec()});
        tensor_parameters.push_back(
            TensorParameter{.unique_id = ROPE_SIN, .spec = rope_sin.value().mesh_tensor().tensor_spec()});
        run_args.tensor_args.emplace(TRANSFORMATION_MAT, transformation_mat.value().mesh_tensor());
        run_args.tensor_args.emplace(ROPE_COS, rope_cos.value().mesh_tensor());
        run_args.tensor_args.emplace(ROPE_SIN, rope_sin.value().mesh_tensor());
    }

    // Build runtime args per core
    KernelRunArgs reader_run_args{.kernel = READER};
    KernelRunArgs writer_run_args{.kernel = WRITER};
    KernelRunArgs compute_run_args{.kernel = COMPUTE};

    for (uint32_t core_id = 0; core_id < num_cores; ++core_id) {
        CoreCoord core = cores.at(core_id);

        const uint32_t tile_row_start = std::min(core_id * num_tile_rows_per_core, num_tile_rows);
        const uint32_t tile_row_end = std::min(tile_row_start + num_tile_rows_per_core, num_tile_rows);
        const uint32_t num_tile_rows_to_process = tile_row_end - tile_row_start;

        AddRuntimeArgsForNode(
            reader_run_args.runtime_arg_values,
            core,
            {{"tile_row_start", tile_row_start}, {"tile_row_end", tile_row_end}});

        AddRuntimeArgsForNode(
            compute_run_args.runtime_arg_values, core, {{"num_tile_rows_to_process", num_tile_rows_to_process}});

        AddRuntimeArgsForNode(
            writer_run_args.runtime_arg_values,
            core,
            {{"tile_row_start", tile_row_start}, {"tile_row_end", tile_row_end}});
    }

    ProgramSpec spec{
        .name = "fused_rmsnorm_post_all_gather",
        .kernels = {std::move(reader_spec), std::move(writer_spec), std::move(compute_spec)},
        .dataflow_buffers = std::move(dataflow_buffers),
        .tensor_parameters = std::move(tensor_parameters),
        .work_units =
            {
                WorkUnitSpec{
                    .name = "main",
                    .kernels = {READER, WRITER, COMPUTE},
                    .target_nodes = core_grid_set,
                },
            },
    };

    run_args.kernel_run_args.reserve(3);
    run_args.kernel_run_args.push_back(std::move(reader_run_args));
    run_args.kernel_run_args.push_back(std::move(writer_run_args));
    run_args.kernel_run_args.push_back(std::move(compute_run_args));

    return ttnn::device_operation::ProgramArtifacts{
        .spec = std::move(spec),
        .run_params = std::move(run_args),
    };
}

}  // namespace ttnn::experimental::prim
