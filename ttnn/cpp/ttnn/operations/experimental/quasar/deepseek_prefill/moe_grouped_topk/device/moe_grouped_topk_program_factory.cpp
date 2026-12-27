// SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
//
// SPDX-License-Identifier: Apache-2.0

#include "moe_grouped_topk_device_operation.hpp"

#include <bit>

#include <tt-metalium/workload/legacy/host_api.hpp>
#include <tt-metalium/workload/run_args/program_run_args.hpp>
#include <tt-metalium/workload/specification/program_spec.hpp>
#include <tt-metalium/utils/work_split.hpp>
#include <tt-metalium/utils/math.hpp>

#include "ttnn/operations/core/data_movement_kernel/datamovement_kernel_config.hpp"

namespace ttnn::operations::experimental::quasar::deepseek_prefill::moe_grouped_topk {

namespace {

// floor(log2(value)). std::bit_width stays exact on powers of two; std::log2 can
// round just below the integer, and a uint32 truncation then drops the result by one.
uint32_t floor_log2(uint32_t value) {
    TT_FATAL(value > 0, "log2 input must be positive, got {}", value);
    return static_cast<uint32_t>(std::bit_width(value) - 1);
}

// ceil(log2(value)). width_tiles is not always a power of two (for example 384 experts).
uint32_t ceil_log2(uint32_t value) {
    TT_FATAL(value > 0, "log2 input must be positive, got {}", value);
    return value == 1 ? 0u : static_cast<uint32_t>(std::bit_width(value - 1u));
}

}  // namespace

ttnn::device_operation::ProgramArtifacts MoeGroupedTopkDeviceOperation::ProgramFactory::create_program_artifacts(
    const operation_attributes_t& operation_attributes,
    const tensor_args_t& tensor_args,
    tensor_return_value_t& tensor_return_value) {
    using namespace tt;
    using namespace tt::tt_metal;

    const KernelSpecName READER{"reader"};
    const KernelSpecName COMPUTE{"compute"};
    const KernelSpecName WRITER{"writer"};
    const DFBSpecName IN_SCORES{"in_scores"};
    const DFBSpecName IN_BIAS{"in_bias"};
    const DFBSpecName OUT_WEIGHTS{"out_weights"};
    const DFBSpecName OUT_INDICES{"out_indices"};
    const DFBSpecName SIGMOID_SCORES{"sigmoid_scores"};
    const DFBSpecName BIASED_SCORES{"biased_scores"};
    const DFBSpecName BIASED_DUMP{"biased_dump"};
    const DFBSpecName SORTED_GROUP_SCORES{"sorted_group_scores"};
    const DFBSpecName SORTED_EXPERT_INDICES_TEMP{"sorted_expert_indices_temp"};
    const DFBSpecName EXPERT_INDEX_TEMPLATE{"expert_index_template"};
    const DFBSpecName GROUP_INDEX_TEMPLATE{"group_index_template"};
    const DFBSpecName GROUP_SUMMED_SCORES{"group_summed_scores"};
    const DFBSpecName TOP_EXPERTS_PER_GROUP{"top_experts_per_group"};
    const DFBSpecName SORTED_GROUP_ORDER{"sorted_group_order"};
    const DFBSpecName WINNING_GROUP_SCORES{"winning_group_scores"};
    const DFBSpecName WINNING_GROUP_INDICES{"winning_group_indices"};
    const DFBSpecName REDUCE_INTERMEDIATE{"reduce_intermediate"};
    const DFBSpecName FINAL_INDICES_TRANSPOSED{"final_indices_transposed"};
    const DFBSpecName REDUCE_ONES_SCALAR{"reduce_ones_scalar"};
    const DFBSpecName EPSILON_SCALAR{"epsilon_scalar"};
    const DFBSpecName ROUTE_SCALE_SCALAR{"route_scale_scalar"};
    const DFBSpecName NORMALIZED_SCORES{"normalized_scores"};
    const DFBSpecName RECIPROCAL_SUMS{"reciprocal_sums"};
    const DFBSpecName GATHERED_SIGMOID{"gathered_sigmoid"};
    const ScratchpadSpecName PADDING_CONFIG_SCRATCH{"padding_config"};
    const TensorParamName SCORES{"scores"};
    const TensorParamName BIAS{"bias"};
    const TensorParamName WEIGHTS{"weights"};
    const TensorParamName INDICES{"indices"};
    const TensorParamName PADDING_CONFIG{"padding_config"};
    const TensorParamName BIASED{"biased"};

    const auto& scores = tensor_args.scores;
    const auto& bias = tensor_args.bias;
    const auto& padding_config = tensor_args.padding_config;
    auto& output_weights = tensor_return_value[0];
    auto& output_indices = tensor_return_value[1];

    // Test-only debug output.
    const bool dump_biased = tensor_args.biased_scores.has_value();

    TT_FATAL(output_weights.dtype() == DataType::BFLOAT16, "Output weights tensor must be BFLOAT16");
    const bool row_major_weights = output_weights.layout() == Layout::ROW_MAJOR;
    TT_FATAL(output_indices.dtype() == DataType::UINT16, "Output indices tensor must be UINT16");
    TT_FATAL(output_indices.layout() == Layout::TILE, "Output indices tensor must be TILE layout");

    auto* device = scores.device();
    TT_FATAL(device != nullptr, "Device must be non-null");

    auto grid = device->compute_with_storage_grid_size();
    auto* scores_buffer = scores.buffer();
    auto* bias_buffer = bias.buffer();
    auto* weights_buffer = output_weights.buffer();
    auto* indices_buffer = output_indices.buffer();
    TT_FATAL(scores_buffer != nullptr, "scores buffer must be allocated on device");
    TT_FATAL(bias_buffer != nullptr, "bias buffer must be allocated on device");
    TT_FATAL(weights_buffer != nullptr, "output weights buffer must be allocated on device");
    TT_FATAL(indices_buffer != nullptr, "output indices buffer must be allocated on device");

    auto num_tiles = scores_buffer->num_pages();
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

    auto scores_data_format = tt::tt_metal::datatype_to_dataformat_converter(scores.dtype());
    auto bias_data_format = tt::tt_metal::datatype_to_dataformat_converter(bias.dtype());
    auto weights_data_format = tt::tt_metal::datatype_to_dataformat_converter(output_weights.dtype());
    auto indices_data_format = tt::tt_metal::datatype_to_dataformat_converter(output_indices.dtype());

    // The whole gate pipeline computes in fp32, so every intermediate score DFB is fp32 regardless of
    // the input dtype.
    const auto compute_data_format = tt::DataFormat::Float32;
    const uint32_t compute_page_size = tt::tile_size(compute_data_format);

    uint32_t n_activated_expert_tiles = tt::div_up(operation_attributes.n_activated_experts, 32);
    // Template-side index tiles are uint32 so they reach 32-bit DEST as plain integers; outputs stay uint16.
    const uint32_t uint32_page_size = tt::tile_size(tt::DataFormat::UInt32);
    const uint32_t scores_page_size = scores_buffer->page_size();
    const uint32_t bias_page_size = bias_buffer->page_size();
    const uint32_t weights_page_size = weights_buffer->page_size();
    const uint32_t indices_page_size = indices_buffer->page_size();
    uint32_t num_group_tiles = tt::div_up(operation_attributes.n_groups, 32);

    auto make_dfb = [](const DFBSpecName& name, uint32_t page_size, uint32_t num_pages, tt::DataFormat data_format) {
        return DataflowBufferSpec{
            .unique_id = name,
            .entry_size = page_size,
            .num_entries = num_pages,
            .data_format_metadata = data_format,
        };
    };
    Group<DataflowBufferSpec> dataflow_buffers = {
        make_dfb(IN_SCORES, scores_page_size, 2 * width_tiles, scores_data_format),
        make_dfb(IN_BIAS, bias_page_size, 2 * width_tiles, bias_data_format),
        // The compute kernel reads the raw inputs straight into DEST (bf16 is exact through SrcA, fp32 inputs
        // unpack to DEST), so there are no fp32 upcast DFBs.
        make_dfb(OUT_WEIGHTS, tt::tile_size(weights_data_format), 2 * n_activated_expert_tiles, weights_data_format),
        make_dfb(OUT_INDICES, indices_page_size, 2 * n_activated_expert_tiles, indices_data_format),
        make_dfb(SIGMOID_SCORES, compute_page_size, width_tiles, compute_data_format),
        make_dfb(BIASED_SCORES, compute_page_size, width_tiles, compute_data_format),
        make_dfb(SORTED_GROUP_SCORES, compute_page_size, 2, compute_data_format),
        make_dfb(SORTED_EXPERT_INDICES_TEMP, uint32_page_size, 2, tt::DataFormat::UInt32),
        make_dfb(EXPERT_INDEX_TEMPLATE, uint32_page_size, width_tiles, tt::DataFormat::UInt32),
        make_dfb(GROUP_INDEX_TEMPLATE, uint32_page_size, num_group_tiles, tt::DataFormat::UInt32),
        make_dfb(
            TOP_EXPERTS_PER_GROUP,
            compute_page_size,
            operation_attributes.summed_experts_per_group,
            compute_data_format),
        make_dfb(GROUP_SUMMED_SCORES, compute_page_size, num_group_tiles, compute_data_format),
        make_dfb(SORTED_GROUP_ORDER, indices_page_size, num_group_tiles, tt::DataFormat::UInt16),
        make_dfb(WINNING_GROUP_SCORES, compute_page_size, operation_attributes.topk_groups, compute_data_format),
        make_dfb(WINNING_GROUP_INDICES, uint32_page_size, operation_attributes.topk_groups, tt::DataFormat::UInt32),
        make_dfb(REDUCE_INTERMEDIATE, compute_page_size, 2 * n_activated_expert_tiles, compute_data_format),
        make_dfb(FINAL_INDICES_TRANSPOSED, indices_page_size, 2 * n_activated_expert_tiles, tt::DataFormat::UInt16),
        make_dfb(REDUCE_ONES_SCALAR, compute_page_size, 1, compute_data_format),
        make_dfb(EPSILON_SCALAR, compute_page_size, 1, compute_data_format),
        make_dfb(ROUTE_SCALE_SCALAR, compute_page_size, 1, compute_data_format),
        make_dfb(NORMALIZED_SCORES, compute_page_size, 2 * n_activated_expert_tiles, compute_data_format),
        make_dfb(RECIPROCAL_SUMS, compute_page_size, 2 * n_activated_expert_tiles, compute_data_format),
        make_dfb(GATHERED_SIGMOID, compute_page_size, 2 * n_activated_expert_tiles, compute_data_format),
    };
    // Test-only debug output.
    if (dump_biased) {
        dataflow_buffers.push_back(make_dfb(BIASED_DUMP, compute_page_size, 2 * width_tiles, compute_data_format));
    }
    auto* biased_buffer = dump_biased ? tensor_args.biased_scores->buffer() : weights_buffer;
    TT_FATAL(biased_buffer != nullptr, "biased scores buffer must be allocated on device");
    uint32_t biased_page_size = biased_buffer->page_size();

    // The optional [num_real_tokens, pad_side] row is read and used by the writer only.
    Group<ScratchpadSpec> scratchpads;
    if (padding_config.has_value()) {
        auto* padding_config_buffer = padding_config->buffer();
        TT_FATAL(padding_config_buffer != nullptr, "padding config buffer must be allocated on device");
        scratchpads.push_back(ScratchpadSpec{
            .unique_id = PADDING_CONFIG_SCRATCH,
            .size_per_node = static_cast<uint32_t>(padding_config_buffer->aligned_page_size())});
    }

    KernelSpec reader_spec{
        .unique_id = READER,
        .source = std::filesystem::path(
            "ttnn/cpp/ttnn/operations/experimental/quasar/deepseek_prefill/moe_grouped_topk/device/kernels/dataflow/"
            "reader_moe_grouped_topk.cpp"),
        .dfb_bindings =
            {
                ProducerOf(IN_SCORES, "in_scores"),
                ProducerOf(IN_BIAS, "in_bias"),
            },
        .tensor_bindings =
            {
                TensorBinding{.tensor_parameter_name = SCORES, .accessor_name = "scores"},
                TensorBinding{.tensor_parameter_name = BIAS, .accessor_name = "bias"},
            },
        .compile_time_args = {{"width_tiles", width_tiles}},
        .runtime_arg_schema = {.runtime_arg_names = {"start_height_tile", "end_height_tile"}},
        .hw_config = ttnn::create_reader_datamovement_config(),
    };

    // biased_scores is consumed by the writer (grouped selection pops it after copying the winning groups);
    // compute reads it in place before that, and pops it itself on the single-group path.
    // expert_index_template is produced by the writer, which also reads it in place on the grouped path.
    KernelSpec compute_spec{
        .unique_id = COMPUTE,
        .source = std::filesystem::path(
            "ttnn/cpp/ttnn/operations/experimental/quasar/deepseek_prefill/moe_grouped_topk/device/kernels/compute/"
            "moe_grouped_topk.cpp"),
        .compiler_options = {.opt_level = KernelBuildOptLevel::O3},
        .dfb_bindings =
            {
                ConsumerOf(IN_SCORES, "in_scores"),
                ConsumerOf(IN_BIAS, "in_bias"),
                ProducerOf(SIGMOID_SCORES, "sigmoid_scores"),
                ProducerOf(BIASED_SCORES, "biased_scores"),
                ProducerOf(OUT_WEIGHTS, "out_weights"),
                ProducerOf(OUT_INDICES, "out_indices"),
                ConsumerOf(GROUP_INDEX_TEMPLATE, "group_index_template"),
                ProducerOf(GROUP_SUMMED_SCORES, "group_summed_scores"),
                ConsumerOf(GROUP_SUMMED_SCORES, "group_summed_scores"),
                ConsumerOf(TOP_EXPERTS_PER_GROUP, "top_experts_per_group"),
                ProducerOf(SORTED_GROUP_ORDER, "sorted_group_order"),
                ProducerOf(SORTED_GROUP_SCORES, "sorted_group_scores"),
                ProducerOf(SORTED_EXPERT_INDICES_TEMP, "sorted_expert_indices_temp"),
                ConsumerOf(SORTED_EXPERT_INDICES_TEMP, "sorted_expert_indices_temp"),
                ConsumerOf(EXPERT_INDEX_TEMPLATE, "expert_index_template"),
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
                {"group_size", experts / operation_attributes.n_groups},
                {"log_group_size", floor_log2(experts / operation_attributes.n_groups)},
                {"summed_experts_per_group", operation_attributes.summed_experts_per_group},
                {"topk_groups", operation_attributes.topk_groups},
                {"n_groups", operation_attributes.n_groups},
                {"log_topk_groups", floor_log2(operation_attributes.topk_groups)},
                {"log_n_groups", floor_log2(operation_attributes.n_groups)},
                {"n_activated_experts", operation_attributes.n_activated_experts},
                {"n_activated_expert_tiles", n_activated_expert_tiles},
                {"stable_sort", static_cast<uint32_t>(operation_attributes.stable_sort)},
                {"score_func", static_cast<uint32_t>(operation_attributes.score_func)},
                // blocks::topk only reads log_tiles when tiles <= 2, so a ceil-log2 is safe. Used by the
                // single-group (n_groups == 1) path which runs a plain top-k over all width_tiles.
                {"log_width_tiles", ceil_log2(static_cast<uint32_t>(width_tiles))},
            },
        .runtime_arg_schema = {.runtime_arg_names = {"start_height_tile", "end_height_tile"}},
    };
    if (dump_biased) {
        compute_spec.dfb_bindings.push_back(ProducerOf(BIASED_DUMP, "biased_dump"));
        compute_spec.compiler_options.defines.emplace("DUMP_BIASED_SCORES", "1");
    }

    // Every compute-read DFB is fp32 or 32-bit index data, so each gets an explicit unpack mode.
    ComputeHardwareConfig::ComputeUnpackModes unpack_modes;
    for (const auto& name :
         {IN_SCORES,
          IN_BIAS,
          GROUP_INDEX_TEMPLATE,
          GROUP_SUMMED_SCORES,
          TOP_EXPERTS_PER_GROUP,
          SORTED_EXPERT_INDICES_TEMP,
          EXPERT_INDEX_TEMPLATE,
          WINNING_GROUP_SCORES,
          WINNING_GROUP_INDICES,
          REDUCE_INTERMEDIATE,
          FINAL_INDICES_TRANSPOSED,
          REDUCE_ONES_SCALAR,
          EPSILON_SCALAR,
          ROUTE_SCALE_SCALAR,
          NORMALIZED_SCORES,
          RECIPROCAL_SUMS,
          GATHERED_SIGMOID}) {
        unpack_modes.insert({name, UnpackMode::UnpackToSrc});
    }
    // Raw fp32 inputs unpack straight to DEST, so the activation and the SFPU bias add see exact values.
    if (scores_data_format == tt::DataFormat::Float32) {
        unpack_modes[IN_SCORES] = UnpackMode::UnpackToDest;
    }
    if (bias_data_format == tt::DataFormat::Float32) {
        unpack_modes[IN_BIAS] = UnpackMode::UnpackToDest;
    }
    // Full-fp32 sort keys on every path: each DFB that carries routing scores into a sort or into the group
    // sum unpacks straight to DEST (SrcA would truncate it to TF32, 10 mantissa bits), transpose_tile then
    // takes the 32-bit transpose_dest path, and the group sum runs on the SFPU. The rank-tag top-k compares
    // 23 - GATE_TAG_BITS = 17 mantissa bits; exact ties still go lowest index first.
    unpack_modes[BIASED_SCORES] = UnpackMode::UnpackToDest;
    if (operation_attributes.n_groups > 1) {
        for (const auto& name : {TOP_EXPERTS_PER_GROUP, GROUP_SUMMED_SCORES, WINNING_GROUP_SCORES}) {
            unpack_modes[name] = UnpackMode::UnpackToDest;
        }
    }
    compute_spec.hw_config = ComputeHardwareConfig{
        .fpu_math_fidelity = MathFidelity::HiFi4,
        .sfpu_precision_mode = Precision::Precise,
        .enable_32_bit_dest = true,
        .double_buffer_dest = true,
        .unpack_modes = std::move(unpack_modes),
    };

    KernelSpec writer_spec{
        .unique_id = WRITER,
        .source = std::filesystem::path(
            "ttnn/cpp/ttnn/operations/experimental/quasar/deepseek_prefill/moe_grouped_topk/device/kernels/dataflow/"
            "writer_moe_grouped_topk.cpp"),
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
                {"row_major_weights", static_cast<uint32_t>(row_major_weights)},
                {"scores_page_size", scores_page_size},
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
                {"biased_page_size", biased_page_size},
                {"n_activated_experts", operation_attributes.n_activated_experts},
                {"packed_one_scalar", std::bit_cast<uint32_t>(1.0f)},
                {"packed_epsilon", std::bit_cast<uint32_t>(operation_attributes.epsilon)},
                {"packed_route_scale", std::bit_cast<uint32_t>(operation_attributes.route_scale)},
                {"seq_len_tiles", tt::div_up(seq_len, tile_height)},
                {"remainder_tokens_per_tile", remainder_tokens_per_tile},
                {"n_activated_expert_tiles", n_activated_expert_tiles},
            },
        .runtime_arg_schema = {.runtime_arg_names = {"start_height_tile", "end_height_tile"}},
        .hw_config = ttnn::create_writer_datamovement_config(),
    };
    // Optional per-device [num_real_tokens, pad_side] row: padded token rows get the sentinel index.
    if (padding_config.has_value()) {
        writer_spec.compiler_options.defines.emplace("HAS_PADDING_CONFIG", "1");
        writer_spec.scratchpad_bindings.push_back(
            ScratchpadBinding{.scratchpad_spec_name = PADDING_CONFIG_SCRATCH, .accessor_name = "padding_config"});
        writer_spec.tensor_bindings.push_back(
            TensorBinding{.tensor_parameter_name = PADDING_CONFIG, .accessor_name = "padding_config"});
    }
    // Test-only debug output.
    if (dump_biased) {
        writer_spec.compiler_options.defines.emplace("DUMP_BIASED_SCORES", "1");
        writer_spec.dfb_bindings.push_back(ConsumerOf(BIASED_DUMP, "biased_dump"));
        writer_spec.tensor_bindings.push_back(
            TensorBinding{.tensor_parameter_name = BIASED, .accessor_name = "biased"});
    }

    KernelRunArgs reader_run_args{.kernel = READER};
    KernelRunArgs compute_run_args{.kernel = COMPUTE};
    KernelRunArgs writer_run_args{.kernel = WRITER};
    uint32_t start_height_tile = 0;
    uint32_t end_height_tile = 0;
    auto cores = corerange_to_cores(all_cores, std::nullopt);
    for (const auto& core : cores) {
        uint32_t workload_per_core = 0;
        if (core_group_1.contains(core)) {
            workload_per_core = num_height_tiles_per_core_group_1;
        } else if (core_group_2.contains(core)) {
            workload_per_core = num_height_tiles_per_core_group_2;
        } else {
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
        .name = "moe_grouped_topk",
        .kernels = {std::move(reader_spec), std::move(compute_spec), std::move(writer_spec)},
        .dataflow_buffers = std::move(dataflow_buffers),
        .scratchpads = std::move(scratchpads),
        .tensor_parameters =
            {
                TensorParameter{.unique_id = SCORES, .spec = scores.mesh_tensor().tensor_spec()},
                TensorParameter{.unique_id = BIAS, .spec = bias.mesh_tensor().tensor_spec()},
                TensorParameter{.unique_id = WEIGHTS, .spec = output_weights.mesh_tensor().tensor_spec()},
                TensorParameter{.unique_id = INDICES, .spec = output_indices.mesh_tensor().tensor_spec()},
            },
        .work_units =
            {
                WorkUnitSpec{
                    .name = "main",
                    .kernels = {READER, COMPUTE, WRITER},
                    .target_nodes = all_cores,
                },
            },
    };

    ProgramRunArgs run_args;
    run_args.kernel_run_args.reserve(3);
    run_args.kernel_run_args.push_back(std::move(reader_run_args));
    run_args.kernel_run_args.push_back(std::move(compute_run_args));
    run_args.kernel_run_args.push_back(std::move(writer_run_args));
    run_args.tensor_args.emplace(SCORES, scores.mesh_tensor());
    run_args.tensor_args.emplace(BIAS, bias.mesh_tensor());
    run_args.tensor_args.emplace(WEIGHTS, output_weights.mesh_tensor());
    run_args.tensor_args.emplace(INDICES, output_indices.mesh_tensor());
    if (padding_config.has_value()) {
        spec.tensor_parameters.push_back(
            TensorParameter{.unique_id = PADDING_CONFIG, .spec = padding_config->mesh_tensor().tensor_spec()});
        run_args.tensor_args.emplace(PADDING_CONFIG, padding_config->mesh_tensor());
    }
    if (dump_biased) {
        spec.tensor_parameters.push_back(
            TensorParameter{.unique_id = BIASED, .spec = tensor_args.biased_scores->mesh_tensor().tensor_spec()});
        run_args.tensor_args.emplace(BIASED, tensor_args.biased_scores->mesh_tensor());
    }

    return ttnn::device_operation::ProgramArtifacts{
        .spec = std::move(spec),
        .run_params = std::move(run_args),
    };
}

}  // namespace ttnn::operations::experimental::quasar::deepseek_prefill::moe_grouped_topk
