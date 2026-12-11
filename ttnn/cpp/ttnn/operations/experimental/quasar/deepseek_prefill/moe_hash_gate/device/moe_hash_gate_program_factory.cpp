// SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
//
// SPDX-License-Identifier: Apache-2.0

#include "moe_hash_gate_device_operation.hpp"

#include <bit>

#include <tt-metalium/experimental/mesh_device_properties.hpp>
#include <tt-metalium/workload/legacy/host_api.hpp>
#include <tt-metalium/workload/run_args/program_run_args.hpp>
#include <tt-metalium/workload/specification/program_spec.hpp>
#include <tt-metalium/utils/work_split.hpp>
#include <tt-metalium/utils/math.hpp>

#include "ttnn/operations/core/data_movement_kernel/datamovement_kernel_config.hpp"

namespace ttnn::operations::experimental::quasar::deepseek_prefill::moe_hash_gate {

ttnn::device_operation::ProgramArtifacts MoeHashGateDeviceOperation::ProgramFactory::create_program_artifacts(
    const operation_attributes_t& operation_attributes,
    const tensor_args_t& tensor_args,
    tensor_return_value_t& tensor_return_value) {
    using namespace tt;
    using namespace tt::tt_metal;

    const KernelSpecName READER{"reader"};
    const KernelSpecName COMPUTE{"compute"};
    const KernelSpecName WRITER{"writer"};
    const DFBSpecName IN_SCORES{"in_scores"};
    const DFBSpecName OUT_WEIGHTS{"out_weights"};
    const DFBSpecName OUT_INDICES{"out_indices"};
    const DFBSpecName SIGMOID_SCORES{"sigmoid_scores"};
    const DFBSpecName REDUCE_INTERMEDIATE{"reduce_intermediate"};
    const DFBSpecName REDUCE_ONES_SCALAR{"reduce_ones_scalar"};
    const DFBSpecName EPSILON_SCALAR{"epsilon_scalar"};
    const DFBSpecName ROUTE_SCALE_SCALAR{"route_scale_scalar"};
    const DFBSpecName NORMALIZED_SCORES{"normalized_scores"};
    const DFBSpecName RECIPROCAL_SUMS{"reciprocal_sums"};
    const DFBSpecName GATHERED_SIGMOID{"gathered_sigmoid"};
    const ScratchpadSpecName INPUT_IDS_SCRATCH{"input_ids"};
    const ScratchpadSpecName TID2EID_ROWS_SCRATCH{"tid2eid_rows"};
    const ScratchpadSpecName PADDING_CONFIG_SCRATCH{"padding_config"};
    const TensorParamName SCORES{"scores"};
    const TensorParamName INPUT_IDS{"input_ids"};
    const TensorParamName TID2EID{"tid2eid"};
    const TensorParamName WEIGHTS{"weights"};
    const TensorParamName INDICES{"indices"};
    const TensorParamName PADDING_CONFIG{"padding_config"};

    const auto& scores = tensor_args.scores;
    const auto& input_ids = tensor_args.input_ids;
    const auto& tid2eid = tensor_args.tid2eid;
    const auto& padding_config = tensor_args.padding_config;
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
    auto width_tiles = scores.padded_shape()[-1] / tile_width;
    auto height_tiles = num_tiles / width_tiles;
    uint32_t experts = scores.logical_shape()[-1];
    uint32_t tokens = scores.logical_shape().volume() / experts;
    uint32_t seq_len = scores.logical_shape()[-2];

    log_debug(tt::LogOp, "moe_hash_gate height_tiles: {} width_tiles: {}", height_tiles, width_tiles);

    auto
        [num_cores,
         all_cores,
         core_group_1,
         core_group_2,
         num_height_tiles_per_core_group_1,
         num_height_tiles_per_core_group_2] = tt::tt_metal::split_work_to_cores(grid, height_tiles);

    uint32_t remainder_tokens_per_tile = seq_len % tile_height == 0 ? tile_height : seq_len % tile_height;
    uint32_t seq_len_tiles = tt::div_up(seq_len, tile_height);
    uint32_t n_activated_expert_tiles = tt::div_up(operation_attributes.n_activated_experts, 32);

    auto scores_data_format = tt::tt_metal::datatype_to_dataformat_converter(scores.dtype());
    auto weights_data_format = tt::tt_metal::datatype_to_dataformat_converter(output_weights.dtype());
    auto indices_data_format = tt::tt_metal::datatype_to_dataformat_converter(output_indices.dtype());

    auto* scores_buffer = scores.buffer();
    auto* input_ids_buffer = input_ids.buffer();
    auto* tid2eid_buffer = tid2eid.buffer();
    auto* weights_buffer = output_weights.buffer();
    auto* indices_buffer = output_indices.buffer();
    TT_FATAL(scores_buffer != nullptr, "scores buffer must be allocated on device");
    TT_FATAL(input_ids_buffer != nullptr, "input_ids buffer must be allocated on device");
    TT_FATAL(tid2eid_buffer != nullptr, "tid2eid buffer must be allocated on device");
    TT_FATAL(weights_buffer != nullptr, "output weights buffer must be allocated on device");
    TT_FATAL(indices_buffer != nullptr, "output indices buffer must be allocated on device");

    uint32_t scores_page_size = scores_buffer->page_size();
    uint32_t weights_page_size = weights_buffer->page_size();
    uint32_t indices_page_size = indices_buffer->page_size();
    uint32_t input_ids_page_size = input_ids_buffer->page_size();
    uint32_t tid2eid_page_size = tid2eid_buffer->page_size();
    // Each per-token tid2eid row lookup is a separate DRAM->L1 NoC read; the destination L1 offset
    // must be DRAM-aligned or the read silently drops (odd rows landing at 32B offsets read as zero).
    // Stride the scratch by the aligned row size so every token's destination is aligned.
    uint32_t dram_alignment = tt::tt_metal::experimental::get_device_properties(*scores.device()).dram_alignment();
    uint32_t tid2eid_row_stride = tt::align(tid2eid_page_size, dram_alignment);

    // --- Dataflow buffers (only the activation/normalize/scale + fused-lookup subset) ---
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
        make_dfb(OUT_WEIGHTS, weights_page_size, 2 * n_activated_expert_tiles, weights_data_format),
        make_dfb(OUT_INDICES, indices_page_size, 2 * n_activated_expert_tiles, indices_data_format),
        make_dfb(SIGMOID_SCORES, scores_page_size, width_tiles, scores_data_format),
        make_dfb(REDUCE_INTERMEDIATE, scores_page_size, 2 * n_activated_expert_tiles, scores_data_format),
        make_dfb(REDUCE_ONES_SCALAR, scores_page_size, 1, scores_data_format),
        make_dfb(EPSILON_SCALAR, scores_page_size, 1, scores_data_format),
        make_dfb(ROUTE_SCALE_SCALAR, scores_page_size, 1, scores_data_format),
        make_dfb(NORMALIZED_SCORES, scores_page_size, 2 * n_activated_expert_tiles, scores_data_format),
        make_dfb(RECIPROCAL_SUMS, scores_page_size, 2 * n_activated_expert_tiles, scores_data_format),
        make_dfb(GATHERED_SIGMOID, scores_page_size, 2 * n_activated_expert_tiles, scores_data_format),
    };

    // input_ids: one ROW_MAJOR page per height tile (tile_height uint32 token ids). tid2eid rows: all tile_height
    // looked-up rows of a tile, strided by the DRAM-aligned size so each per-token read lands at an aligned
    // destination. Both are filled and read by the reader only, and the padding config row by the writer only.
    Group<ScratchpadSpec> scratchpads = {
        ScratchpadSpec{.unique_id = INPUT_IDS_SCRATCH, .size_per_node = input_ids_page_size},
        ScratchpadSpec{.unique_id = TID2EID_ROWS_SCRATCH, .size_per_node = tile_height * tid2eid_row_stride},
    };
    if (padding_config.has_value()) {
        auto* padding_config_buffer = padding_config->buffer();
        TT_FATAL(padding_config_buffer != nullptr, "padding config buffer must be allocated on device");
        scratchpads.push_back(ScratchpadSpec{
            .unique_id = PADDING_CONFIG_SCRATCH,
            .size_per_node = static_cast<uint32_t>(padding_config_buffer->aligned_page_size())});
    }

    // --- Reader: logits -> in_scores; tid2eid[input_ids] -> out_indices ---
    KernelSpec reader_spec{
        .unique_id = READER,
        .source = std::filesystem::path(
            "ttnn/cpp/ttnn/operations/experimental/quasar/deepseek_prefill/moe_hash_gate/device/kernels/dataflow/"
            "reader_moe_hash_gate.cpp"),
        .dfb_bindings =
            {
                ProducerOf(IN_SCORES, "in_scores"),
                ProducerOf(OUT_INDICES, "out_indices"),
            },
        .scratchpad_bindings =
            {
                ScratchpadBinding{.scratchpad_spec_name = INPUT_IDS_SCRATCH, .accessor_name = "input_ids"},
                ScratchpadBinding{.scratchpad_spec_name = TID2EID_ROWS_SCRATCH, .accessor_name = "tid2eid_rows"},
            },
        .tensor_bindings =
            {
                TensorBinding{.tensor_parameter_name = SCORES, .accessor_name = "scores"},
                TensorBinding{.tensor_parameter_name = INPUT_IDS, .accessor_name = "input_ids"},
                TensorBinding{.tensor_parameter_name = TID2EID, .accessor_name = "tid2eid"},
            },
        .compile_time_args =
            {
                {"width_tiles", width_tiles},
                {"input_ids_page_size", input_ids_page_size},
                {"tid2eid_page_size", tid2eid_page_size},
                {"tid2eid_row_stride", tid2eid_row_stride},
                {"n_activated_experts", operation_attributes.n_activated_experts},
                {"n_activated_expert_tiles", n_activated_expert_tiles},
                {"tile_height", tile_height},
                {"seq_len_tiles", seq_len_tiles},
                {"remainder_tokens_per_tile", remainder_tokens_per_tile},
            },
        .runtime_arg_schema = {.runtime_arg_names = {"start_height_tile", "end_height_tile"}},
        .hw_config = ttnn::create_reader_datamovement_config(),
    };

    // --- Compute: apply_score_func -> normalize_scores -> scale ---
    ComputeHardwareConfig::ComputeUnpackModes unpack_modes;
    for (const auto& name :
         {IN_SCORES,
          REDUCE_INTERMEDIATE,
          REDUCE_ONES_SCALAR,
          EPSILON_SCALAR,
          ROUTE_SCALE_SCALAR,
          NORMALIZED_SCORES,
          RECIPROCAL_SUMS,
          GATHERED_SIGMOID}) {
        unpack_modes.insert({name, UnpackMode::UnpackToSrc});
    }
    KernelSpec compute_spec{
        .unique_id = COMPUTE,
        .source = std::filesystem::path(
            "ttnn/cpp/ttnn/operations/experimental/quasar/deepseek_prefill/moe_hash_gate/device/kernels/compute/"
            "moe_hash_gate.cpp"),
        .compiler_options = {.opt_level = KernelBuildOptLevel::O3},
        .dfb_bindings =
            {
                ConsumerOf(IN_SCORES, "in_scores"),
                ProducerOf(SIGMOID_SCORES, "sigmoid_scores"),
                ProducerOf(OUT_WEIGHTS, "out_weights"),
                ProducerOf(REDUCE_INTERMEDIATE, "reduce_intermediate"),
                ConsumerOf(REDUCE_INTERMEDIATE, "reduce_intermediate"),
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
                {"score_func", static_cast<uint32_t>(operation_attributes.score_func)},
            },
        .runtime_arg_schema = {.runtime_arg_names = {"start_height_tile", "end_height_tile"}},
        .hw_config =
            ComputeHardwareConfig{
                .fpu_math_fidelity = MathFidelity::HiFi4,
                .sfpu_precision_mode = Precision::Precise,
                .enable_32_bit_dest = true,
                .double_buffer_dest = true,
                .unpack_modes = std::move(unpack_modes),
            },
    };

    // --- Writer: gather + sentinel patch + write ---
    KernelSpec writer_spec{
        .unique_id = WRITER,
        .source = std::filesystem::path(
            "ttnn/cpp/ttnn/operations/experimental/quasar/deepseek_prefill/moe_hash_gate/device/kernels/dataflow/"
            "writer_moe_hash_gate.cpp"),
        .dfb_bindings =
            {
                ConsumerOf(OUT_WEIGHTS, "out_weights"),
                ConsumerOf(OUT_INDICES, "out_indices"),
                ConsumerOf(SIGMOID_SCORES, "sigmoid_scores"),
                ProducerOf(GATHERED_SIGMOID, "gathered_sigmoid"),
                ProducerOf(REDUCE_ONES_SCALAR, "reduce_ones_scalar"),
                ProducerOf(EPSILON_SCALAR, "epsilon_scalar"),
                ProducerOf(ROUTE_SCALE_SCALAR, "route_scale_scalar"),
            },
        .tensor_bindings =
            {
                TensorBinding{.tensor_parameter_name = WEIGHTS, .accessor_name = "weights"},
                TensorBinding{.tensor_parameter_name = INDICES, .accessor_name = "indices"},
            },
        .compile_time_args =
            {
                {"scores_page_size", scores_page_size},
                {"weights_page_size", weights_page_size},
                {"indices_page_size", indices_page_size},
                {"experts", experts},
                {"width_tiles", width_tiles},
                {"tile_height", tile_height},
                {"tokens", tokens},
                {"n_activated_experts", operation_attributes.n_activated_experts},
                {"n_activated_expert_tiles", n_activated_expert_tiles},
                {"packed_one_scalar", std::bit_cast<uint32_t>(1.0f)},
                {"packed_epsilon", std::bit_cast<uint32_t>(operation_attributes.epsilon)},
                {"packed_route_scale", std::bit_cast<uint32_t>(operation_attributes.route_scale)},
                {"seq_len_tiles", seq_len_tiles},
                {"remainder_tokens_per_tile", remainder_tokens_per_tile},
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
        .name = "moe_hash_gate",
        .kernels = {std::move(reader_spec), std::move(compute_spec), std::move(writer_spec)},
        .dataflow_buffers = std::move(dataflow_buffers),
        .scratchpads = std::move(scratchpads),
        .tensor_parameters =
            {
                TensorParameter{.unique_id = SCORES, .spec = scores.mesh_tensor().tensor_spec()},
                TensorParameter{.unique_id = INPUT_IDS, .spec = input_ids.mesh_tensor().tensor_spec()},
                TensorParameter{.unique_id = TID2EID, .spec = tid2eid.mesh_tensor().tensor_spec()},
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
    run_args.tensor_args.emplace(INPUT_IDS, input_ids.mesh_tensor());
    run_args.tensor_args.emplace(TID2EID, tid2eid.mesh_tensor());
    run_args.tensor_args.emplace(WEIGHTS, output_weights.mesh_tensor());
    run_args.tensor_args.emplace(INDICES, output_indices.mesh_tensor());
    if (padding_config.has_value()) {
        spec.tensor_parameters.push_back(
            TensorParameter{.unique_id = PADDING_CONFIG, .spec = padding_config->mesh_tensor().tensor_spec()});
        run_args.tensor_args.emplace(PADDING_CONFIG, padding_config->mesh_tensor());
    }

    return ttnn::device_operation::ProgramArtifacts{
        .spec = std::move(spec),
        .run_params = std::move(run_args),
    };
}

}  // namespace ttnn::operations::experimental::quasar::deepseek_prefill::moe_hash_gate
