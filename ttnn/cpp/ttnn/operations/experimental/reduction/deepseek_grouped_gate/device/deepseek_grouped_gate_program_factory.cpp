// SPDX-FileCopyrightText: © 2025 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0

#include "deepseek_grouped_gate_device_operation.hpp"

#include <bit>
#include <string>
#include <vector>

#include <tt-metalium/data_formats/bfloat16.hpp>
#include <tt-metalium/memory/buffer/mesh_buffer.hpp>
#include <tt-metalium/workload/legacy/host_api.hpp>
#include <tt-metalium/workload/run_args/program_run_args.hpp>
#include <tt-metalium/workload/specification/program_spec.hpp>
#include <tt-metalium/utils/work_split.hpp>
#include <tt-metalium/utils/math.hpp>

#include "ttnn/operations/core/data_movement_kernel/datamovement_kernel_config.hpp"

namespace ttnn::operations::experimental::reduction {

ttnn::device_operation::ProgramArtifacts DeepseekGroupedGateDeviceOperation::ProgramFactory::create_program_artifacts(
    const operation_attributes_t& operation_attributes,
    const tensor_args_t& tensor_args,
    tensor_return_value_t& tensor_return_value) {
    using namespace tt;
    using namespace tt::tt_metal;

    const auto& scores = tensor_args.scores;
    const auto& bias = tensor_args.bias;
    auto& output_weights = tensor_return_value[0];
    auto& output_indices = tensor_return_value[1];

    TT_FATAL(output_weights.dtype() == DataType::BFLOAT16, "Output weights tensor must be BFLOAT16");
    TT_FATAL(output_weights.layout() == Layout::TILE, "Output weights tensor must be TILE layout");
    TT_FATAL(output_indices.dtype() == DataType::UINT16, "Output indices tensor must be UINT16");
    TT_FATAL(output_indices.layout() == Layout::TILE, "Output indices tensor must be TILE layout");

    auto* device = scores.device();
    TT_FATAL(device != nullptr, "Device must be non-null");

    auto grid = device->compute_with_storage_grid_size();
    auto num_tiles = scores.mesh_buffer().num_pages();
    uint32_t tile_width = scores.tensor_spec().page_config().get_tile().get_width();
    uint32_t tile_height = scores.tensor_spec().page_config().get_tile().get_height();
    auto width_tiles = scores.padded_shape()[-1] / scores.tensor_spec().page_config().get_tile().get_width();
    auto height_tiles = num_tiles / width_tiles;
    uint32_t experts = scores.logical_shape()[-1];
    uint32_t tokens = scores.logical_shape().volume() / experts;
    uint32_t seq_len = scores.logical_shape()[-2];

    log_debug(tt::LogOp, "height_tiles: {} width_tiles: {}", height_tiles, width_tiles);

    auto
        [num_cores,
         all_cores,
         core_group_1,
         core_group_2,
         num_height_tiles_per_core_group_1,
         num_height_tiles_per_core_group_2] = tt::tt_metal::split_work_to_cores(grid, height_tiles);

    uint32_t remainder_tokens_per_tile = seq_len % tile_height == 0 ? tile_height : seq_len % tile_height;

    // Resource names; the comments give the legacy CB index.
    const KernelSpecName READER{"reader"};
    const KernelSpecName WRITER{"writer"};
    const KernelSpecName COMPUTE{"compute"};
    const DFBSpecName IN_SCORES{"in_scores"};                                    // c_0
    const DFBSpecName IN_BIAS{"in_bias"};                                        // c_1
    const DFBSpecName OUT_WEIGHTS{"out_weights"};                                // c_2
    const DFBSpecName OUT_INDICES{"out_indices"};                                // c_3
    const DFBSpecName SIGMOID_SCORES{"sigmoid_scores"};                          // c_4
    const DFBSpecName BIASED_SCORES{"biased_scores"};                            // c_5
    const DFBSpecName SORTED_GROUP_SCORES{"sorted_group_scores"};                // c_6
    const DFBSpecName SORTED_EXPERT_INDICES_TEMP{"sorted_expert_indices_temp"};  // c_7
    const DFBSpecName EXPERT_INDEX_TEMPLATE{"expert_index_template"};            // c_8
    const DFBSpecName GROUP_INDEX_TEMPLATE{"group_index_template"};              // c_9
    const DFBSpecName GROUP_SUMMED_SCORES{"group_summed_scores"};                // c_10
    const DFBSpecName TOP_EXPERTS_PER_GROUP{"top_experts_per_group"};            // c_11
    const DFBSpecName SORTED_GROUP_ORDER{"sorted_group_order"};                  // c_12
    const DFBSpecName WINNING_GROUP_SCORES{"winning_group_scores"};              // c_13
    const DFBSpecName WINNING_GROUP_INDICES{"winning_group_indices"};            // c_14
    const DFBSpecName REDUCE_INTERMEDIATE{"reduce_intermediate"};                // c_15
    const DFBSpecName FINAL_INDICES_TRANSPOSED{"final_indices_transposed"};      // c_16
    const DFBSpecName REDUCE_ONES_SCALAR{"reduce_ones_scalar"};                  // c_17
    const DFBSpecName EPSILON_SCALAR{"epsilon_scalar"};                          // c_18
    const DFBSpecName ROUTE_SCALE_SCALAR{"route_scale_scalar"};                  // c_19
    const DFBSpecName NORMALIZED_SCORES{"normalized_scores"};                    // c_20
    const DFBSpecName RECIPROCAL_SUMS{"reciprocal_sums"};                        // c_21
    const DFBSpecName GATHERED_SIGMOID{"gathered_sigmoid"};                      // c_22
    const TensorParamName SCORES{"scores"};
    const TensorParamName BIAS{"bias"};
    const TensorParamName WEIGHTS{"weights"};
    const TensorParamName INDICES{"indices"};

    auto scores_data_format = tt::tt_metal::datatype_to_dataformat_converter(scores.dtype());
    auto bias_data_format = tt::tt_metal::datatype_to_dataformat_converter(bias.dtype());
    auto weights_data_format = tt::tt_metal::datatype_to_dataformat_converter(output_weights.dtype());
    auto indices_data_format = tt::tt_metal::datatype_to_dataformat_converter(output_indices.dtype());

    const uint32_t scores_page_size = static_cast<uint32_t>(scores.mesh_buffer().page_size());
    const uint32_t bias_page_size = static_cast<uint32_t>(bias.mesh_buffer().page_size());
    const uint32_t weights_page_size = static_cast<uint32_t>(output_weights.mesh_buffer().page_size());
    const uint32_t indices_page_size = static_cast<uint32_t>(output_indices.mesh_buffer().page_size());

    uint32_t n_activated_expert_tiles = tt::div_up(operation_attributes.n_activated_experts, 32);

    Group<DataflowBufferSpec> dataflow_buffers;

    // Helper lambda to build a DataflowBufferSpec of dfb_num_tiles entries of one page each.
    auto add_dfb = [&dataflow_buffers](
                       const DFBSpecName& name, uint32_t page_size, uint32_t dfb_num_tiles, tt::DataFormat format) {
        dataflow_buffers.push_back(DataflowBufferSpec{
            .unique_id = name, .entry_size = page_size, .num_entries = dfb_num_tiles, .data_format_metadata = format});
    };

    // Deadlock prevention for bias DFB:
    //   - Bias needs width_tiles capacity because:
    //       * The add_bias stage does not consume bias until ALL sigmoid tiles are ready.
    //       * The reader pushes scores and bias together.
    //   - If the bias DFB is too small, the reader can block, causing a deadlock.
    add_dfb(IN_SCORES, scores_page_size, 2 * width_tiles, scores_data_format);
    add_dfb(IN_BIAS, bias_page_size, 2 * width_tiles, bias_data_format);
    add_dfb(OUT_WEIGHTS, weights_page_size, 2 * n_activated_expert_tiles, weights_data_format);
    add_dfb(OUT_INDICES, indices_page_size, 2 * n_activated_expert_tiles, indices_data_format);

    // Sigmoid output and biased scores DFBs
    // Note: sigmoid_scores needs width_tiles capacity since add_bias waits for all tiles at once
    // and writer also needs all tiles. Don't double-buffer - it causes L1 memory pressure.
    add_dfb(SIGMOID_SCORES, scores_page_size, width_tiles, scores_data_format);
    add_dfb(BIASED_SCORES, scores_page_size, width_tiles, scores_data_format);

    // Per-group sorting DFBs
    // sorted_group_scores is consumed one tile at a time by writer's generate_summed_experts_tiles
    // sorted_expert_indices_temp is used transiently and popped immediately in process_and_sort_tiles
    // expert_index_template needs all width_tiles for generate_winning_group_tiles
    add_dfb(SORTED_GROUP_SCORES, scores_page_size, 2, scores_data_format);
    add_dfb(SORTED_EXPERT_INDICES_TEMP, scores_page_size, 2, tt::DataFormat::UInt16);
    add_dfb(EXPERT_INDEX_TEMPLATE, scores_page_size, width_tiles, tt::DataFormat::UInt16);

    // Group selection DFBs
    uint32_t num_group_tiles = tt::div_up(operation_attributes.n_groups, 32);
    add_dfb(GROUP_INDEX_TEMPLATE, scores_page_size, num_group_tiles, tt::DataFormat::UInt16);
    add_dfb(TOP_EXPERTS_PER_GROUP, scores_page_size, operation_attributes.summed_experts_per_group, scores_data_format);
    add_dfb(GROUP_SUMMED_SCORES, scores_page_size, num_group_tiles, scores_data_format);
    add_dfb(SORTED_GROUP_ORDER, indices_page_size, num_group_tiles, tt::DataFormat::UInt16);

    // Winning group processing DFBs
    add_dfb(WINNING_GROUP_SCORES, weights_page_size, operation_attributes.topk_groups, scores_data_format);
    add_dfb(WINNING_GROUP_INDICES, indices_page_size, operation_attributes.topk_groups, tt::DataFormat::UInt16);

    // Final topk intermediate DFBs
    add_dfb(REDUCE_INTERMEDIATE, scores_page_size, 2 * n_activated_expert_tiles, scores_data_format);
    add_dfb(FINAL_INDICES_TRANSPOSED, indices_page_size, 2 * n_activated_expert_tiles, tt::DataFormat::UInt16);

    // Normalization scalar DFBs
    add_dfb(REDUCE_ONES_SCALAR, scores_page_size, 1, scores_data_format);
    add_dfb(EPSILON_SCALAR, scores_page_size, 1, scores_data_format);
    add_dfb(ROUTE_SCALE_SCALAR, scores_page_size, 1, scores_data_format);

    // Normalization intermediate DFBs
    add_dfb(NORMALIZED_SCORES, scores_page_size, 2 * n_activated_expert_tiles, scores_data_format);
    add_dfb(RECIPROCAL_SUMS, scores_page_size, 2 * n_activated_expert_tiles, scores_data_format);

    // Gather DFB for selected expert sigmoid scores
    add_dfb(GATHERED_SIGMOID, scores_page_size, 2 * n_activated_expert_tiles, scores_data_format);

    ////////////////////////////////////////////////////////////////////////////
    //                      Build kernels
    ////////////////////////////////////////////////////////////////////////////

    KernelSpec reader_kernel_spec{
        .unique_id = READER,
        .source =
            "ttnn/cpp/ttnn/operations/experimental/reduction/deepseek_grouped_gate/device/kernels/dataflow/"
            "reader_deepseek_grouped_gate.cpp",
        .dfb_bindings = {ProducerOf(IN_SCORES, "in_scores"), ProducerOf(IN_BIAS, "in_bias")},
        .tensor_bindings =
            {
                TensorBinding{.tensor_parameter_name = SCORES, .accessor_name = "scores"},
                TensorBinding{.tensor_parameter_name = BIAS, .accessor_name = "bias"},
            },
        .compile_time_args =
            {
                {"width_tiles", width_tiles},
                {"scores_page_size", scores_page_size},
                {"bias_page_size", bias_page_size},
            },
        .runtime_arg_schema = {.runtime_arg_names = {"start_height_tile", "end_height_tile"}},
        .hw_config = ttnn::create_reader_datamovement_config(),
    };

    // Writer-generated templates and scalars are bound writer to compute; compute-internal buffers are
    // self-loops. sigmoid_scores and biased_scores are bound compute to writer: compute reads them in place
    // (add_bias, process_and_sort_tiles) before the writer pops them (gather, generate_winning_group_tiles).
    // The writer also reads expert_index_template in place.
    KernelSpec writer_kernel_spec{
        .unique_id = WRITER,
        .source =
            "ttnn/cpp/ttnn/operations/experimental/reduction/deepseek_grouped_gate/device/kernels/dataflow/"
            "writer_deepseek_grouped_gate.cpp",
        .dfb_bindings =
            {
                ConsumerOf(OUT_WEIGHTS, "out_weights"),
                ConsumerOf(OUT_INDICES, "out_indices"),
                ProducerOf(EXPERT_INDEX_TEMPLATE, "expert_index_template"),
                ProducerOf(GROUP_INDEX_TEMPLATE, "group_index_template"),
                ProducerOf(TOP_EXPERTS_PER_GROUP, "top_experts_per_group"),
                ConsumerOf(SORTED_GROUP_SCORES, "sorted_group_scores"),
                ConsumerOf(SORTED_GROUP_ORDER, "sorted_group_order"),
                ProducerOf(WINNING_GROUP_SCORES, "winning_group_scores"),
                ProducerOf(WINNING_GROUP_INDICES, "winning_group_indices"),
                ConsumerOf(SIGMOID_SCORES, "sigmoid_scores"),
                ConsumerOf(BIASED_SCORES, "biased_scores"),
                ProducerOf(REDUCE_ONES_SCALAR, "reduce_ones_scalar"),
                ProducerOf(EPSILON_SCALAR, "epsilon_scalar"),
                ProducerOf(ROUTE_SCALE_SCALAR, "route_scale_scalar"),
                ProducerOf(GATHERED_SIGMOID, "gathered_sigmoid"),
            },
        .tensor_bindings =
            {
                TensorBinding{.tensor_parameter_name = WEIGHTS, .accessor_name = "weights"},
                TensorBinding{.tensor_parameter_name = INDICES, .accessor_name = "indices"},
            },
        .compile_time_args =
            {
                {"weights_page_size", weights_page_size},
                {"indices_page_size", indices_page_size},
                {"experts", experts},
                {"width_tiles", width_tiles},
                {"tile_width", tile_width},
                {"tile_height", tile_height},
                {"tokens", tokens},
                {"topk_groups", operation_attributes.topk_groups},
                {"n_groups", operation_attributes.n_groups},
                {"summed_experts_per_group", operation_attributes.summed_experts_per_group},
                {"num_group_tiles", num_group_tiles},
                {"n_activated_experts", operation_attributes.n_activated_experts},
                {"packed_epsilon",
                 static_cast<uint32_t>(std::bit_cast<uint16_t>(bfloat16(operation_attributes.epsilon))) << 16},
                {"packed_route_scale",
                 static_cast<uint32_t>(std::bit_cast<uint16_t>(bfloat16(operation_attributes.route_scale))) << 16},
                {"seq_len_tiles", tt::div_up(seq_len, tile_height)},
                {"remainder_tokens_per_tile", remainder_tokens_per_tile},
                {"n_activated_expert_tiles", n_activated_expert_tiles},
            },
        .runtime_arg_schema = {.runtime_arg_names = {"start_height_tile", "end_height_tile"}},
        .hw_config = ttnn::create_writer_datamovement_config(),
    };

    // Compute kernel
    bool fp32_dest_acc_en = false;  // Needed for topK to work with uint16_t indices
    KernelSpec compute_kernel_spec{
        .unique_id = COMPUTE,
        .source =
            "ttnn/cpp/ttnn/operations/experimental/reduction/deepseek_grouped_gate/device/kernels/compute/"
            "deepseek_grouped_gate.cpp",
        .compiler_options = {.opt_level = KernelBuildOptLevel::O3},
        .dfb_bindings =
            {
                ConsumerOf(IN_SCORES, "in_scores"),
                ConsumerOf(IN_BIAS, "in_bias"),
                ProducerOf(SIGMOID_SCORES, "sigmoid_scores"),
                ProducerOf(BIASED_SCORES, "biased_scores"),
                ProducerOf(OUT_WEIGHTS, "out_weights"),
                ProducerOf(OUT_INDICES, "out_indices"),
                ProducerOf(SORTED_GROUP_SCORES, "sorted_group_scores"),
                ProducerOf(SORTED_EXPERT_INDICES_TEMP, "sorted_expert_indices_temp"),
                ConsumerOf(SORTED_EXPERT_INDICES_TEMP, "sorted_expert_indices_temp"),
                ConsumerOf(EXPERT_INDEX_TEMPLATE, "expert_index_template"),
                ConsumerOf(GROUP_INDEX_TEMPLATE, "group_index_template"),
                ProducerOf(GROUP_SUMMED_SCORES, "group_summed_scores"),
                ConsumerOf(GROUP_SUMMED_SCORES, "group_summed_scores"),
                ConsumerOf(TOP_EXPERTS_PER_GROUP, "top_experts_per_group"),
                ProducerOf(SORTED_GROUP_ORDER, "sorted_group_order"),
                ConsumerOf(WINNING_GROUP_SCORES, "winning_group_scores"),
                ConsumerOf(WINNING_GROUP_INDICES, "winning_group_indices"),
                ProducerOf(REDUCE_INTERMEDIATE, "reduce_intermediate"),
                ConsumerOf(REDUCE_INTERMEDIATE, "reduce_intermediate"),
                ProducerOf(FINAL_INDICES_TRANSPOSED, "final_indices_transposed"),
                ConsumerOf(FINAL_INDICES_TRANSPOSED, "final_indices_transposed"),
                ConsumerOf(REDUCE_ONES_SCALAR, "reduce_ones_scalar"),
                ConsumerOf(EPSILON_SCALAR, "epsilon_scalar"),
                ConsumerOf(ROUTE_SCALE_SCALAR, "route_scale_scalar"),
                ProducerOf(NORMALIZED_SCORES, "normalized_scores"),
                ConsumerOf(NORMALIZED_SCORES, "normalized_scores"),
                ProducerOf(RECIPROCAL_SUMS, "reciprocal_sums"),
                ConsumerOf(RECIPROCAL_SUMS, "reciprocal_sums"),
                ConsumerOf(GATHERED_SIGMOID, "gathered_sigmoid"),
            },
        .compile_time_args =
            {
                {"width_tiles", width_tiles},
                {"scores_page_size", scores_page_size},
                {"bias_page_size", bias_page_size},
                {"weights_page_size", weights_page_size},
                {"indices_page_size", indices_page_size},
                {"group_size", experts / operation_attributes.n_groups},
                {"log_group_size", static_cast<uint32_t>(std::countr_zero(experts / operation_attributes.n_groups))},
                {"summed_experts_per_group", operation_attributes.summed_experts_per_group},
                {"topk_groups", operation_attributes.topk_groups},
                {"n_groups", operation_attributes.n_groups},
                {"log_topk_groups", static_cast<uint32_t>(std::countr_zero(operation_attributes.topk_groups))},
                {"log_n_groups", static_cast<uint32_t>(std::countr_zero(operation_attributes.n_groups))},
                {"num_group_tiles", num_group_tiles},
                {"n_activated_experts", operation_attributes.n_activated_experts},
                {"n_activated_expert_tiles", n_activated_expert_tiles},
                {"log_n_activated_experts",
                 static_cast<uint32_t>(std::countr_zero(operation_attributes.n_activated_experts))},
            },
        .runtime_arg_schema = {.runtime_arg_names = {"start_height_tile", "end_height_tile"}},
        .hw_config =
            ComputeHardwareConfig{
                .fpu_math_fidelity = MathFidelity::HiFi4,
                .sfpu_precision_mode = Precision::Precise,
                .enable_32_bit_dest = fp32_dest_acc_en,
            },
    };

    // Build runtime args per core
    auto cores = corerange_to_cores(all_cores, std::nullopt);
    KernelRunArgs reader_run_args{.kernel = READER};
    KernelRunArgs writer_run_args{.kernel = WRITER};
    KernelRunArgs compute_run_args{.kernel = COMPUTE};

    uint32_t start_height_tile = 0;
    uint32_t end_height_tile = 0;
    for (const auto& core : cores) {
        uint32_t workload_per_core = 0;
        if (core_group_1.contains(core)) {
            workload_per_core = num_height_tiles_per_core_group_1;
        } else if (core_group_2.contains(core)) {
            workload_per_core = num_height_tiles_per_core_group_2;
        } else {
            // no-op
            workload_per_core = 0;
        }
        start_height_tile = end_height_tile;
        end_height_tile = start_height_tile + workload_per_core;

        for (auto* run_args : {&reader_run_args, &compute_run_args, &writer_run_args}) {
            AddRuntimeArgsForNode(
                run_args->runtime_arg_values,
                core,
                {{"start_height_tile", start_height_tile}, {"end_height_tile", end_height_tile}});
        }
    }

    ProgramSpec spec{
        .name = "deepseek_grouped_gate",
        .kernels = {std::move(reader_kernel_spec), std::move(writer_kernel_spec), std::move(compute_kernel_spec)},
        .dataflow_buffers = std::move(dataflow_buffers),
        .tensor_parameters =
            {
                TensorParameter{.unique_id = SCORES, .spec = scores.mesh_tensor().tensor_spec()},
                TensorParameter{.unique_id = BIAS, .spec = bias.mesh_tensor().tensor_spec()},
                TensorParameter{.unique_id = WEIGHTS, .spec = output_weights.mesh_tensor().tensor_spec()},
                TensorParameter{.unique_id = INDICES, .spec = output_indices.mesh_tensor().tensor_spec()},
            },
        .work_units = {WorkUnitSpec{
            .name = "deepseek_grouped_gate", .kernels = {READER, WRITER, COMPUTE}, .target_nodes = all_cores}},
    };

    ProgramRunArgs run_args;
    run_args.kernel_run_args = {std::move(reader_run_args), std::move(writer_run_args), std::move(compute_run_args)};
    run_args.tensor_args = {
        {SCORES, scores.mesh_tensor()},
        {BIAS, bias.mesh_tensor()},
        {WEIGHTS, output_weights.mesh_tensor()},
        {INDICES, output_indices.mesh_tensor()},
    };

    return ttnn::device_operation::ProgramArtifacts{.spec = std::move(spec), .run_params = std::move(run_args)};
}

}  // namespace ttnn::operations::experimental::reduction
