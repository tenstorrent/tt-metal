// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#include <cstdint>
#include <cstring>
#include <optional>
#include <vector>

#include <string>
#include <utility>

#include <tt-metalium/utils/work_split.hpp>
#include <tt-metalium/data_formats/tile_constants.hpp>
#include <tt-metalium/experimental/mesh_device_properties.hpp>
#include <tt-metalium/memory/buffer/mesh_buffer.hpp>
#include <tt-metalium/utils/math.hpp>
#include <tt-metalium/workload/run_args/program_run_args.hpp>
#include <tt-metalium/workload/specification/program_spec.hpp>

#include "ttnn/operations/core/data_movement_kernel/datamovement_kernel_config.hpp"
#include "ttnn/operations/experimental/reduction/deepseek_moe_fast_reduce_nc_fused/device/deepseek_moe_fast_reduce_nc_fused_program_factory.hpp"

using namespace tt;
using namespace tt::constants;
using namespace tt::tt_metal;

namespace {

// Builds the per-mesh-coord ProgramSpec and run args.  The mesh coordinate enters via the reader's
// mesh_coord_row / mesh_coord_col runtime args, so each coord needs its own program.
ttnn::device_operation::ProgramArtifacts build_program_artifacts(
    const ttnn::experimental::prim::DeepseekMoEFastReduceNCFusedParams& operation_attributes,
    const ttnn::MeshCoordinate& mesh_coordinate,
    const ttnn::experimental::prim::DeepseekMoEFastReduceNCFusedInputs& tensor_args,
    const std::vector<ttnn::Tensor>& output_tensors) {
    ////////////////////////////////////////////////////////////////////////////
    //                      Device Setup
    ////////////////////////////////////////////////////////////////////////////
    auto* device = tensor_args.input_tensor.device();
    const uint32_t mesh_cols = device->get_view().num_cols();

    // Resource names. Function-local so the unity build cannot collide them with another op's.
    const KernelSpecName READER{"reader"};
    const KernelSpecName WRITER{"writer"};
    const KernelSpecName COMPUTE_GROUP_1{"compute_group_1"};
    const KernelSpecName COMPUTE_GROUP_2{"compute_group_2"};
    const DFBSpecName ACT_DFB{"act"};
    const DFBSpecName SCORES_DFB{"scores"};
    const DFBSpecName OUTPUT_DFB{"out"};
    const ScratchpadSpecName SCORES_RM_SCRATCH{"scores_rm"};
    const ScratchpadSpecName EXPERT_INDICES_SCRATCH{"expert_indices"};
    const ScratchpadSpecName EXPERT_MAPPING_SCRATCH{"expert_mapping"};
    const TensorParamName INPUT{"input"};
    const TensorParamName SCORES{"scores"};
    const TensorParamName EXPERT_INDICES{"expert_indices"};
    const TensorParamName EXPERT_MAPPING{"expert_mapping"};

    ////////////////////////////////////////////////////////////////////////////
    //                         Parameters Setup
    ////////////////////////////////////////////////////////////////////////////
    const ttnn::Tensor& input_tensor = tensor_args.input_tensor;
    const ttnn::Tensor& scores_tensor = tensor_args.scores_tensor;
    const ttnn::Tensor& expert_indices_tensor = tensor_args.expert_indices_tensor;
    const ttnn::Tensor& expert_mapping_tensor = tensor_args.expert_mapping_tensor;
    const auto& input_shape = input_tensor.padded_shape();
    const uint32_t input_rank = input_shape.rank();

    const uint32_t reduction_dim = operation_attributes.reduce_dim;

    const uint32_t num_tile_elements = tt::constants::TILE_HEIGHT * tt::constants::TILE_WIDTH;
    const uint32_t input_tensor_Wt = input_shape[-1] / tt::constants::TILE_WIDTH;
    const uint32_t slice_Wt = input_tensor_Wt / output_tensors.size();

    uint32_t inner_dims_product = 1;
    for (uint32_t dim = reduction_dim + 1; dim < input_rank; ++dim) {
        inner_dims_product *= input_shape[dim];
    }

    const uint32_t reduction_dim_size = input_shape[reduction_dim];  // experts_k
    const uint32_t inner_num_tiles = inner_dims_product / num_tile_elements;
    const uint32_t reduction_num_tiles = inner_num_tiles * reduction_dim_size;

    // scores shape: [tokens, 1, seq, experts_k] (ROW_MAJOR)
    const uint32_t num_tokens = scores_tensor.logical_shape()[0];  // tokens_per_device
    const uint32_t num_tokens_x32 = round_up(num_tokens, 32);
    // One score tile per (row tile, expert): the reader builds them, the compute kernel picks the group of the
    // output tile's row tile.
    const uint32_t num_row_tiles = num_tokens_x32 / tt::constants::TILE_HEIGHT;

    // Choose granularity as the largest factor of num_reduce_input_tile that is less than or equal to 8.
    // Helps with locality and increases work unit for better performance.
    uint32_t input_granularity;
    for (input_granularity = 8; input_granularity > 1; --input_granularity) {
        if (reduction_dim_size % input_granularity == 0) {
            break;
        }
    }

    ////////////////////////////////////////////////////////////////////////////
    //                         Core Setup
    ////////////////////////////////////////////////////////////////////////////
    const uint32_t num_output_tiles = input_tensor.physical_volume() / num_tile_elements / reduction_dim_size;

    auto grid = device->compute_with_storage_grid_size();
    const auto
        [num_cores, all_cores, core_group_1, core_group_2, num_cols_per_core_group_1, num_cols_per_core_group_2] =
            tt::tt_metal::split_work_to_cores(grid, num_output_tiles, /*row_wise=*/true);

    ////////////////////////////////////////////////////////////////////////////
    //                         DataflowBuffer Setup
    ////////////////////////////////////////////////////////////////////////////
    const auto input_data_format = datatype_to_dataformat_converter(input_tensor.dtype());
    const auto scores_data_format = datatype_to_dataformat_converter(scores_tensor.dtype());
    const auto output_data_format = datatype_to_dataformat_converter(output_tensors.at(0).dtype());

    const uint32_t input_page_size = input_tensor.mesh_buffer().page_size();
    const uint32_t output_page_size = output_tensors.at(0).mesh_buffer().page_size();
    const uint32_t scores_page_size = scores_tensor.mesh_buffer().page_size();
    const uint32_t l1_alignment = tt::tt_metal::experimental::get_device_properties(*device).node_local_mem_alignment();
    const uint32_t scores_cb_rm_page_size = round_up(scores_tensor.mesh_buffer().aligned_page_size(), l1_alignment);
    const uint32_t expert_indices_page_size = expert_indices_tensor.mesh_buffer().page_size();
    const uint32_t expert_mapping_page_size = expert_mapping_tensor.mesh_buffer().page_size();
    const uint32_t expert_indices_cb_page_size =
        round_up(expert_indices_tensor.mesh_buffer().aligned_page_size(), l1_alignment);
    const uint32_t expert_mapping_cb_page_size =
        round_up(expert_mapping_tensor.mesh_buffer().aligned_page_size(), l1_alignment);
    const uint32_t expert_indices_num_pages = expert_indices_tensor.mesh_buffer().num_pages();
    const uint32_t expert_mapping_num_pages = expert_mapping_tensor.mesh_buffer().num_pages();

    const uint32_t scores_rm_cb_num_pages = num_tokens;
    const uint32_t scores_tile_size = tt::tile_size(scores_data_format);

    const uint32_t input_tensor_buffer_factor = input_granularity * 2;
    const uint32_t output_tensor_buffer_factor = 2;

    Group<DataflowBufferSpec> dataflow_buffers = {
        // activation tiles (double-buffered)
        DataflowBufferSpec{
            .unique_id = ACT_DFB,
            .entry_size = input_page_size,
            .num_entries = input_tensor_buffer_factor,
            .data_format_metadata = input_data_format,
        },
        // pre-processed score tiles (one per row tile and expert), held resident during compute
        DataflowBufferSpec{
            .unique_id = SCORES_DFB,
            .entry_size = scores_tile_size,
            .num_entries = num_row_tiles * reduction_dim_size,
            .data_format_metadata = scores_data_format,
        },
        // output tiles (double-buffered)
        DataflowBufferSpec{
            .unique_id = OUTPUT_DFB,
            .entry_size = output_page_size,
            .num_entries = output_tensor_buffer_factor,
            .data_format_metadata = output_data_format,
        },
    };

    // The reader's own working memory: it fills each region and reads it back itself.
    Group<ScratchpadSpec> scratchpads = {
        // raw RM scores read from DRAM (one page = one token row)
        ScratchpadSpec{
            .unique_id = SCORES_RM_SCRATCH,
            .size_per_node = scores_rm_cb_num_pages * scores_cb_rm_page_size,
        },
        // full expert_indices_tensor mirrored in L1; the reader loads all pages up front before the
        // score-tilization prologue.
        ScratchpadSpec{
            .unique_id = EXPERT_INDICES_SCRATCH,
            .size_per_node = expert_indices_num_pages * expert_indices_cb_page_size,
        },
        // full expert_mapping_tensor mirrored in L1, same loading pattern as expert_indices.
        ScratchpadSpec{
            .unique_id = EXPERT_MAPPING_SCRATCH,
            .size_per_node = expert_mapping_num_pages * expert_mapping_cb_page_size,
        },
    };

    ////////////////////////////////////////////////////////////////////////////
    //                      DataMovementKernel SetUp
    ////////////////////////////////////////////////////////////////////////////
    // Convert the host-side float32 scale to BF16 by taking the upper 16 bits of its IEEE-754
    // representation (truncation, matching the BF16 layout used elsewhere on device).
    uint32_t shared_expert_scale_f32_bits = 0;
    const float shared_expert_scale_value = operation_attributes.shared_expert_scale;
    std::memcpy(&shared_expert_scale_f32_bits, &shared_expert_scale_value, sizeof(uint32_t));
    const uint32_t shared_expert_scale_bf16 = shared_expert_scale_f32_bits >> 16;

    // One tensor binding per output, plus a sequence over them: the writer picks the output of each tile at
    // run time.
    std::vector<TensorParamName> OUTPUTS;
    Group<TensorBinding> writer_tensor_bindings;
    std::vector<std::string> output_accessor_names;
    for (uint32_t i = 0; i < output_tensors.size(); ++i) {
        OUTPUTS.emplace_back("output_" + std::to_string(i));
        output_accessor_names.push_back("out" + std::to_string(i));
        writer_tensor_bindings.push_back(
            TensorBinding{.tensor_parameter_name = OUTPUTS.back(), .accessor_name = output_accessor_names.back()});
    }

    constexpr const char* reader_kernel_file =
        "ttnn/cpp/ttnn/operations/experimental/reduction/deepseek_moe_fast_reduce_nc_fused/device/kernels/"
        "deepseek_moe_fast_reduce_nc_fused_reader.cpp";
    constexpr const char* writer_kernel_file =
        "ttnn/cpp/ttnn/operations/experimental/reduction/deepseek_moe_fast_reduce_nc/device/kernels/"
        "deepseek_moe_fast_reduce_nc_writer.cpp";

    KernelSpec reader_spec{
        .unique_id = READER,
        .source = reader_kernel_file,
        .dfb_bindings =
            {
                ProducerOf(ACT_DFB, "act"),
                ProducerOf(SCORES_DFB, "scores"),
            },
        .scratchpad_bindings =
            {
                ScratchpadBinding{.scratchpad_spec_name = SCORES_RM_SCRATCH, .accessor_name = "scores_rm"},
                ScratchpadBinding{.scratchpad_spec_name = EXPERT_INDICES_SCRATCH, .accessor_name = "expert_indices"},
                ScratchpadBinding{.scratchpad_spec_name = EXPERT_MAPPING_SCRATCH, .accessor_name = "expert_mapping"},
            },
        .tensor_bindings =
            {
                TensorBinding{.tensor_parameter_name = INPUT, .accessor_name = "input"},
                TensorBinding{.tensor_parameter_name = SCORES, .accessor_name = "scores"},
                TensorBinding{.tensor_parameter_name = EXPERT_INDICES, .accessor_name = "expert_indices"},
                TensorBinding{.tensor_parameter_name = EXPERT_MAPPING, .accessor_name = "expert_mapping"},
            },
        .compile_time_args =
            {
                {"act_page_size", input_page_size},
                {"scores_page_size", scores_page_size},  // DRAM page size
                {"scores_tile_size", scores_tile_size},
                {"num_cores_to_be_used", num_cores},
                {"input_granularity", input_granularity},
                {"reduction_dim", reduction_dim},
                {"reduction_dim_size", reduction_dim_size},  // experts_k
                // the number of tiles in the inner dimensions: [reduction_dim+1,...,rank-1]
                {"inner_num_tiles", inner_num_tiles},
                // the number of tiles in the reduction dimension: inner_num_tiles * reduction_dim_size
                {"reduction_num_tiles", reduction_num_tiles},
                {"num_tokens", num_tokens},
                {"num_tokens_x32", num_tokens_x32},
                {"cb_scores_rm_page_size", scores_cb_rm_page_size},  // scores_rm page size: one page = one token row
                {"expert_indices_page_size", expert_indices_page_size},  // DRAM page size for expert_indices_tensor
                {"expert_mapping_page_size", expert_mapping_page_size},  // DRAM page size for expert_mapping_tensor
                {"cluster_axis", operation_attributes.cluster_axis},
                {"expert_indices_cb_page_size", expert_indices_cb_page_size},  // L1-aligned stride for expert_indices
                {"expert_mapping_cb_page_size", expert_mapping_cb_page_size},  // L1-aligned stride for expert_mapping
                {"expert_indices_num_pages", expert_indices_num_pages},
                {"expert_mapping_num_pages", expert_mapping_num_pages},
                {"mesh_cols", mesh_cols},
                {"num_shared_experts", operation_attributes.num_shared_experts},
                {"shared_expert_scale_bf16", shared_expert_scale_bf16},
            },
        .runtime_arg_schema =
            {.runtime_arg_names = {"start_tiles_read", "start_tiles_to_read", "mesh_coord_row", "mesh_coord_col"}},
        .hw_config = ttnn::create_reader_datamovement_config(),
    };

    KernelSpec writer_spec{
        .unique_id = WRITER,
        .source = writer_kernel_file,
        .dfb_bindings = {ConsumerOf(OUTPUT_DFB, "out")},
        .tensor_bindings = std::move(writer_tensor_bindings),
        .compile_time_args =
            {
                {"page_size", output_page_size},
                {"num_cores_to_be_used", num_cores},
                {"input_tensor_Wt", input_tensor_Wt},
                {"slice_Wt", slice_Wt},
            },
        .runtime_arg_schema =
            {.runtime_arg_names =
                 {"start_tiles_read", "start_tiles_to_read", "start_slice_row_offset", "start_pages_read_in_row"}},
        .hw_config = ttnn::create_writer_datamovement_config(),
        .advanced_options =
            {.tensor_binding_sequences = {tt::tt_metal::experimental::KernelAdvancedOptions::TensorBindingSequence{
                 .sequence_name = "outputs", .members = std::move(output_accessor_names)}}},
    };

    ////////////////////////////////////////////////////////////////////////////
    //                      ComputeKernel SetUp
    ////////////////////////////////////////////////////////////////////////////
    // NOTE: packer_l1_acc and dst_full_sync_en from get_compute_kernel_config_args are intentionally
    // not used here; the legacy factory did not propagate them either (double-buffered DEST).
    const auto [math_fidelity, math_approx_mode, fp32_dest_acc_en, _packer_l1_acc, _dst_full_sync_en] =
        get_compute_kernel_config_args(input_tensor.device()->arch(), operation_attributes.compute_kernel_config);
    (void)_packer_l1_acc;
    (void)_dst_full_sync_en;

    KernelSpec::CompilerOptions::Defines compute_defines;
    if (fp32_dest_acc_en) {
        compute_defines.emplace("FP32_DEST_ACC_EN", "1");
    }
    constexpr const char* compute_kernel_file =
        "ttnn/cpp/ttnn/operations/experimental/reduction/deepseek_moe_fast_reduce_nc_fused/device/kernels/"
        "deepseek_moe_fast_reduce_nc_fused_compute.cpp";

    const ComputeHardwareConfig compute_hw_config{
        .fpu_math_fidelity = math_fidelity,
        .sfpu_precision_mode = math_approx_mode ? Precision::Approximate : Precision::Precise,
        .enable_32_bit_dest = fp32_dest_acc_en,
        .double_buffer_dest = true,
    };

    const auto make_compute_spec = [&](const KernelSpecName& unique_id, uint32_t num_output_tiles) {
        return KernelSpec{
            .unique_id = unique_id,
            .source = compute_kernel_file,
            .compiler_options = {.defines = compute_defines, .opt_level = KernelBuildOptLevel::O3},
            .dfb_bindings =
                {
                    ConsumerOf(ACT_DFB, "act"),
                    ConsumerOf(SCORES_DFB, "scores"),
                    ProducerOf(OUTPUT_DFB, "out"),
                },
            .compile_time_args =
                {
                    {"num_output_tiles", num_output_tiles},
                    {"reduction_dim_size", reduction_dim_size},
                    {"input_granularity", input_granularity},
                    {"num_cores_to_be_used", num_cores},
                    {"input_tensor_Wt", input_tensor_Wt},
                    {"num_row_tiles", num_row_tiles},
                },
            .runtime_arg_schema = {.runtime_arg_names = {"start_tiles_read"}},
            .hw_config = compute_hw_config,
        };
    };

    Group<KernelSpec> kernels = {
        std::move(reader_spec), std::move(writer_spec), make_compute_spec(COMPUTE_GROUP_1, num_cols_per_core_group_1)};
    Group<WorkUnitSpec> work_units = {
        WorkUnitSpec{
            .name = "core_group_1", .kernels = {READER, WRITER, COMPUTE_GROUP_1}, .target_nodes = core_group_1},
    };
    if (!core_group_2.ranges().empty()) {
        kernels.push_back(make_compute_spec(COMPUTE_GROUP_2, num_cols_per_core_group_2));
        work_units.push_back(WorkUnitSpec{
            .name = "core_group_2", .kernels = {READER, WRITER, COMPUTE_GROUP_2}, .target_nodes = core_group_2});
    }

    Group<TensorParameter> tensor_parameters = {
        TensorParameter{.unique_id = INPUT, .spec = input_tensor.tensor_spec()},
        TensorParameter{.unique_id = SCORES, .spec = scores_tensor.tensor_spec()},
        TensorParameter{.unique_id = EXPERT_INDICES, .spec = expert_indices_tensor.tensor_spec()},
        TensorParameter{.unique_id = EXPERT_MAPPING, .spec = expert_mapping_tensor.tensor_spec()},
    };
    for (uint32_t i = 0; i < output_tensors.size(); ++i) {
        tensor_parameters.push_back(TensorParameter{.unique_id = OUTPUTS[i], .spec = output_tensors[i].tensor_spec()});
    }

    ProgramSpec spec{
        .name = "deepseek_moe_fast_reduce_nc_fused",
        .kernels = std::move(kernels),
        .dataflow_buffers = std::move(dataflow_buffers),
        .scratchpads = std::move(scratchpads),
        .tensor_parameters = std::move(tensor_parameters),
        .work_units = std::move(work_units),
    };

    ////////////////////////////////////////////////////////////////////////////
    //                      RuntimeArgs SetUp
    ////////////////////////////////////////////////////////////////////////////
    // Each core is assigned an output work unit in a row wise round robin
    // fashion. For a given core, the first index is i, and all subsequent
    // indices are increments of num_cores. The total number of
    // units is num_tiles_per_group times num_cores.
    // For example, with 130 output tiles to be processed on an 8x8 grid
    // - the increment is 64
    // - the first 2 cores will have num_tiles_per_core 3 and the rest 2
    // - core x=0,y=0 will process output tiles 0, 64, and 128
    // - core x=1,y=0 will process output tiles 1, 65, and 129
    // - core x=2,y=0 will process output tiles 2 and 66
    // - core x=3,y=0 will process output tiles 3 and 67
    // - etc
    // The first tile that needs to be reduced has the same as the output tile.
    // That is the starting point for the reader, which then processes all
    // subsequent tiles to be reduced. The increment for the input indices is
    // the size of the inner dimensions in tiles (inner_num_tiles). The number
    // of tiles to process is the size of the reduce dimension in tiles
    // (reduction_num_tiles).
    TT_FATAL(
        core_group_2.ranges().empty() || num_cols_per_core_group_1 >= num_cols_per_core_group_2,
        "num_cols_per_core_group_1 must be greater than or equal to num_cols_per_core_group_2");

    TT_FATAL(
        mesh_coordinate.dims() == 2,
        "deepseek_moe_fast_reduce_nc_fused expects a 2D mesh coordinate, got {}D",
        mesh_coordinate.dims());
    const uint32_t mesh_coord_row = mesh_coordinate[0];
    const uint32_t mesh_coord_col = mesh_coordinate[1];

    const auto core_groups = {core_group_1, core_group_2};

    KernelRunArgs reader_run_args{.kernel = READER};
    KernelRunArgs writer_run_args{.kernel = WRITER};
    KernelRunArgs compute_group_1_run_args{.kernel = COMPUTE_GROUP_1};
    KernelRunArgs compute_group_2_run_args{.kernel = COMPUTE_GROUP_2};
    uint32_t start_tiles_read = 0;
    for (const auto& core_group : core_groups) {
        if (core_group.ranges().empty()) {
            continue;
        }

        const bool is_group_1 = core_group_1.contains(core_group.ranges().at(0));
        uint32_t num_tiles_per_core = is_group_1 ? num_cols_per_core_group_1 : num_cols_per_core_group_2;
        uint32_t page_id_range_length = num_tiles_per_core * num_cores;
        KernelRunArgs& compute_run_args = is_group_1 ? compute_group_1_run_args : compute_group_2_run_args;

        for (const auto& core : corerange_to_cores(core_group)) {
            uint32_t start_tiles_to_read = start_tiles_read + page_id_range_length;

            // Compute: start_tiles_read (the core's first output tile id; the kernel derives each output tile's row
            // tile from it to pick the row tile's score tiles).
            AddRuntimeArgsForNode(compute_run_args.runtime_arg_values, core, {{"start_tiles_read", start_tiles_read}});

            uint32_t start_slice_row_offset = (start_tiles_read / input_tensor_Wt) * slice_Wt;
            uint32_t start_pages_read_in_row = start_tiles_read % input_tensor_Wt;

            AddRuntimeArgsForNode(
                reader_run_args.runtime_arg_values,
                core,
                {{"start_tiles_read", start_tiles_read},
                 {"start_tiles_to_read", start_tiles_to_read},
                 {"mesh_coord_row", mesh_coord_row},
                 {"mesh_coord_col", mesh_coord_col}});

            AddRuntimeArgsForNode(
                writer_run_args.runtime_arg_values,
                core,
                {{"start_tiles_read", start_tiles_read},
                 {"start_tiles_to_read", start_tiles_to_read},
                 {"start_slice_row_offset", start_slice_row_offset},
                 {"start_pages_read_in_row", start_pages_read_in_row}});

            start_tiles_read++;
        }
    }

    ProgramRunArgs run_args;
    run_args.kernel_run_args.push_back(std::move(reader_run_args));
    run_args.kernel_run_args.push_back(std::move(writer_run_args));
    run_args.kernel_run_args.push_back(std::move(compute_group_1_run_args));
    if (!core_group_2.ranges().empty()) {
        run_args.kernel_run_args.push_back(std::move(compute_group_2_run_args));
    }
    run_args.tensor_args.emplace(INPUT, input_tensor.mesh_tensor());
    run_args.tensor_args.emplace(SCORES, scores_tensor.mesh_tensor());
    run_args.tensor_args.emplace(EXPERT_INDICES, expert_indices_tensor.mesh_tensor());
    run_args.tensor_args.emplace(EXPERT_MAPPING, expert_mapping_tensor.mesh_tensor());
    for (uint32_t i = 0; i < output_tensors.size(); ++i) {
        run_args.tensor_args.emplace(OUTPUTS[i], output_tensors[i].mesh_tensor());
    }

    return ttnn::device_operation::ProgramArtifacts{.spec = std::move(spec), .run_params = std::move(run_args)};
}

}  // namespace

namespace ttnn::experimental::prim {

ttnn::device_operation::MeshWorkloadArtifacts
DeepseekMoEFastReduceNCFusedMeshWorkloadFactory::create_mesh_workload_artifacts(
    const DeepseekMoEFastReduceNCFusedParams& operation_attributes,
    const DeepseekMoEFastReduceNCFusedInputs& tensor_args,
    std::vector<ttnn::Tensor>& tensor_return_value,
    const ttnn::MeshCoordinateRangeSet& tensor_coords) {
    ttnn::device_operation::MeshWorkloadArtifacts artifacts;
    // Per-coord programs: each coord passes its own (row, col) in the reader's mesh_coord_row /
    // mesh_coord_col runtime args, so a single shared spec would not be correct.  Build one program
    // per individual coordinate.
    const auto coords = tensor_coords.coords();
    artifacts.programs.reserve(coords.size());
    for (const auto& coord : coords) {
        auto program = build_program_artifacts(operation_attributes, coord, tensor_args, tensor_return_value);
        artifacts.programs.push_back(
            {.range = ttnn::MeshCoordinateRange(coord),
             .spec = std::move(program.spec),
             .run_params = std::move(program.run_params)});
    }
    return artifacts;
}

}  // namespace ttnn::experimental::prim
