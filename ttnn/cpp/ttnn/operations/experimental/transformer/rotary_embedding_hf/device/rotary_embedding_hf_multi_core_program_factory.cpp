// SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
//
// SPDX-License-Identifier: Apache-2.0

#include "rotary_embedding_hf_multi_core_program_factory.hpp"
#include <bit>
#include <tt-metalium/utils/work_split.hpp>
#include <tt-metalium/data_formats/tile_constants.hpp>
#include <tt-metalium/workload/legacy/host_api.hpp>
#include <tt-metalium/workload/run_args/program_run_args.hpp>
#include <tt-metalium/workload/specification/program_spec.hpp>
#include "ttnn/operations/core/data_movement_kernel/datamovement_kernel_config.hpp"
#include "ttnn/operations/nanbeige_opt_in.hpp"

namespace ttnn::experimental::prim {

using namespace tt::constants;
using namespace tt::tt_metal;

namespace {

ttnn::device_operation::ProgramArtifacts create_single_tile_prefill_artifacts(
    const RotaryEmbeddingHfParams& operation_attributes, const RotaryEmbeddingHfInputs& tensor_args, Tensor& output) {
    const KernelSpecName READER{"reader"};
    const KernelSpecName WRITER{"writer"};
    const KernelSpecName COMPUTE_GROUP_1{"compute_group_1"};
    const KernelSpecName COMPUTE_GROUP_2{"compute_group_2"};
    const DFBSpecName INPUT_DFB{"input"};
    const DFBSpecName TRANS_MAT_DFB{"trans_mat"};
    const DFBSpecName COS_DFB{"cos"};
    const DFBSpecName SIN_DFB{"sin"};
    const DFBSpecName ROTATED_INPUT_INTERM_DFB{"rotated_input_interm"};
    const DFBSpecName COS_INTERM_DFB{"cos_interm"};
    const DFBSpecName SIN_INTERM_DFB{"sin_interm"};
    const DFBSpecName OUTPUT_DFB{"output"};
    const TensorParamName INPUT{"input"};
    const TensorParamName COS{"cos"};
    const TensorParamName SIN{"sin"};
    const TensorParamName OUTPUT{"output"};

    const auto& input = tensor_args.input_tensor;
    const auto& cos = tensor_args.cos_cache;
    const auto& sin = tensor_args.sin_cache;

    tt::DataFormat input_cb_data_format = tt::tt_metal::datatype_to_dataformat_converter(input.dtype());
    uint32_t input_single_tile_size = tt::tile_size(input_cb_data_format);

    tt::DataFormat cos_cb_data_format = tt::tt_metal::datatype_to_dataformat_converter(cos.dtype());
    uint32_t cos_single_tile_size = tt::tile_size(cos_cb_data_format);

    tt::DataFormat sin_cb_data_format = tt::tt_metal::datatype_to_dataformat_converter(sin.dtype());
    uint32_t sin_single_tile_size = tt::tile_size(sin_cb_data_format);

    tt::DataFormat trans_mat_cb_data_format = input_cb_data_format == tt::DataFormat::Bfp8_b
                                                  ? tt::DataFormat::Bfp8_b
                                              : input_cb_data_format == tt::DataFormat::Float32
                                                  ? tt::DataFormat::Float32
                                                  : tt::DataFormat::Float16_b;
    uint32_t trans_mat_single_tile_size = tt::tile_size(trans_mat_cb_data_format);

    tt::DataFormat output_cb_data_format = tt::tt_metal::datatype_to_dataformat_converter(output.dtype());
    uint32_t output_single_tile_size = tt::tile_size(output_cb_data_format);

    constexpr uint32_t Wt = 1;
    uint32_t num_rows = input.physical_volume() / input.padded_shape()[-1] / TILE_HEIGHT;
    uint32_t Ht = input.padded_shape()[-2] / TILE_HEIGHT;
    uint32_t HtWt = Ht * Wt;

    tt::tt_metal::distributed::MeshDevice* device = input.device();

    auto [math_fidelity, math_approx_mode, fp32_dest_acc_en, packer_l1_acc, dst_full_sync_en] =
        get_compute_kernel_config_args(device->arch(), operation_attributes.compute_kernel_config);

    // Opt-in (TTNN_NANBEIGE_PRECISION=1): keep BF16 operands, but defer product rounding until the final sum
    // (Float32 cos/sin products, added on the SFPU from DEST; the kernels take this path under HF_ROPE_FP32_PRODUCTS).
    const bool fp32_rotary_products =
        ttnn::nanbeige::precision() && device->arch() == tt::ARCH::BLACKHOLE && fp32_dest_acc_en &&
        input_cb_data_format == tt::DataFormat::Float16_b && cos_cb_data_format == tt::DataFormat::Float16_b &&
        sin_cb_data_format == tt::DataFormat::Float16_b && output_cb_data_format == tt::DataFormat::Float16_b;
    KernelSpec::CompilerOptions compute_compiler_options{.opt_level = KernelBuildOptLevel::O3};
    if (fp32_rotary_products) {
        compute_compiler_options.defines.emplace("HF_ROPE_FP32_PRODUCTS", "1");
    }

    auto compute_with_storage_grid_size = device->compute_with_storage_grid_size();
    const uint32_t num_cores_x = compute_with_storage_grid_size.x;
    const uint32_t num_cores_y = compute_with_storage_grid_size.y;

    bool row_major;
    uint32_t num_cores, num_rows_per_core_group_1, num_rows_per_core_group_2;
    CoreRangeSet all_cores, core_group_1, core_group_2;

    bool in_sharded = input.shard_spec().has_value();
    bool out_sharded = output.shard_spec().has_value();
    std::optional<ShardSpec> shard_spec = in_sharded ? input.shard_spec() : output.shard_spec();

    uint32_t num_input_tiles, num_output_tiles;

    if (shard_spec.has_value()) {
        row_major = shard_spec.value().orientation == ShardOrientation::ROW_MAJOR;
        all_cores = shard_spec.value().grid;
        num_cores = all_cores.num_cores();
        core_group_1 = all_cores;
        core_group_2 = CoreRangeSet();
        num_rows_per_core_group_1 = shard_spec.value().shape[0] / TILE_HEIGHT;
        num_rows_per_core_group_2 = 0;
        num_input_tiles = in_sharded ? shard_spec.value().shape[0] * shard_spec.value().shape[1] / TILE_HW : 2 * Wt;
        num_output_tiles = out_sharded ? shard_spec.value().shape[0] * shard_spec.value().shape[1] / TILE_HW : 2 * Wt;
    } else {
        row_major = true;
        std::tie(
            num_cores, all_cores, core_group_1, core_group_2, num_rows_per_core_group_1, num_rows_per_core_group_2) =
            tt::tt_metal::split_work_to_cores(compute_with_storage_grid_size, num_rows, row_major);
        num_input_tiles = 2 * Wt;
        num_output_tiles = num_input_tiles;
    }

    DataflowBufferSpec input_dfb{
        .unique_id = INPUT_DFB,
        .entry_size = input_single_tile_size,
        .num_entries = num_input_tiles,
        .data_format_metadata = input_cb_data_format,
        .borrowed_from = in_sharded ? std::optional<TensorParamName>(INPUT) : std::nullopt,
    };

    DataflowBufferSpec trans_mat_dfb{
        .unique_id = TRANS_MAT_DFB,
        .entry_size = trans_mat_single_tile_size,
        .num_entries = 1,
        .data_format_metadata = trans_mat_cb_data_format,
    };

    DataflowBufferSpec cos_dfb{
        .unique_id = COS_DFB,
        .entry_size = cos_single_tile_size,
        .num_entries = 1,
        .data_format_metadata = cos_cb_data_format,
    };

    DataflowBufferSpec sin_dfb{
        .unique_id = SIN_DFB,
        .entry_size = sin_single_tile_size,
        .num_entries = 1,
        .data_format_metadata = sin_cb_data_format,
    };

    uint32_t num_interm_tiles = 1;
    DataflowBufferSpec rotated_input_interm_dfb{
        .unique_id = ROTATED_INPUT_INTERM_DFB,
        .entry_size = input_single_tile_size,
        .num_entries = num_interm_tiles,
        .data_format_metadata = input_cb_data_format,
    };

    const auto cos_product_format = fp32_rotary_products ? tt::DataFormat::Float32 : input_cb_data_format;
    DataflowBufferSpec cos_interm_dfb{
        .unique_id = COS_INTERM_DFB,
        .entry_size = fp32_rotary_products ? tt::tile_size(cos_product_format) : input_single_tile_size,
        .num_entries = num_interm_tiles,
        .data_format_metadata = cos_product_format,
    };

    const auto sin_product_format = fp32_rotary_products ? tt::DataFormat::Float32 : input_cb_data_format;
    DataflowBufferSpec sin_interm_dfb{
        .unique_id = SIN_INTERM_DFB,
        .entry_size = fp32_rotary_products ? tt::tile_size(sin_product_format) : input_single_tile_size,
        .num_entries = num_interm_tiles,
        .data_format_metadata = sin_product_format,
    };

    DataflowBufferSpec output_dfb{
        .unique_id = OUTPUT_DFB,
        .entry_size = output_single_tile_size,
        .num_entries = num_output_tiles,
        .data_format_metadata = output_cb_data_format,
        .borrowed_from = out_sharded ? std::optional<TensorParamName>(OUTPUT) : std::nullopt,
    };

    Group<TensorBinding> reader_tensor_bindings;
    if (!in_sharded) {
        reader_tensor_bindings.push_back(TensorBinding{.tensor_parameter_name = INPUT, .accessor_name = "input"});
    }
    reader_tensor_bindings.push_back(TensorBinding{.tensor_parameter_name = COS, .accessor_name = "cos"});
    reader_tensor_bindings.push_back(TensorBinding{.tensor_parameter_name = SIN, .accessor_name = "sin"});

    Group<std::string> reader_runtime_arg_names;
    if (in_sharded) {
        reader_runtime_arg_names = {"num_rows", "start_row_id", "cos_sin_start_id"};
    } else {
        reader_runtime_arg_names = {"num_rows", "start_id", "start_row_id", "cos_sin_start_id"};
    }

    KernelSpec::CompilerOptions::Defines writer_kernel_defines;
    if (out_sharded) {
        writer_kernel_defines.emplace("OUT_SHARDED", "1");
    }

    KernelSpec reader_spec{
        .unique_id = READER,
        .source = std::filesystem::path(
            in_sharded ? "ttnn/cpp/ttnn/operations/experimental/transformer/rotary_embedding_hf/device/kernels/"
                         "dataflow/reader_rotary_embedding_hf_single_tile_interleaved_start_id_sharded.cpp"
                       : "ttnn/cpp/ttnn/operations/experimental/transformer/rotary_embedding_hf/device/kernels/"
                         "dataflow/reader_rotary_embedding_hf_single_tile_interleaved_start_id.cpp"),
        .dfb_bindings =
            {
                ProducerOf(INPUT_DFB, "input"),
                ProducerOf(COS_DFB, "cos"),
                ProducerOf(SIN_DFB, "sin"),
                ProducerOf(TRANS_MAT_DFB, "trans_mat"),
            },
        .tensor_bindings = std::move(reader_tensor_bindings),
        .compile_time_args = {{"Ht", Ht}, {"HtWt", HtWt}},
        .runtime_arg_schema = {.runtime_arg_names = std::move(reader_runtime_arg_names)},
        .hw_config = ttnn::create_reader_datamovement_config(),
    };

    KernelSpec writer_spec{
        .unique_id = WRITER,
        .source = std::filesystem::path(
            "ttnn/cpp/ttnn/operations/experimental/transformer/rotary_embedding_hf/device/kernels/dataflow/"
            "writer_rotary_embedding_hf_interleaved.cpp"),
        .compiler_options = {.defines = std::move(writer_kernel_defines)},
        .dfb_bindings = {ConsumerOf(OUTPUT_DFB, "output")},
        .tensor_bindings = {TensorBinding{.tensor_parameter_name = OUTPUT, .accessor_name = "output"}},
        .runtime_arg_schema = {.runtime_arg_names = {"num_tiles", "start_id"}},
        .hw_config = ttnn::create_writer_datamovement_config(),
    };

    // Float32 DFBs consumed with a 32-bit dest need an explicit unpack mode (UnpackToSrc, the default).
    ComputeHardwareConfig compute_hw_config{
        .fpu_math_fidelity = math_fidelity,
        .enable_32_bit_dest = fp32_dest_acc_en,
    };
    for (const auto& name :
         {INPUT_DFB, COS_DFB, SIN_DFB, TRANS_MAT_DFB, ROTATED_INPUT_INTERM_DFB, COS_INTERM_DFB, SIN_INTERM_DFB}) {
        compute_hw_config.unpack_modes.emplace(name, UnpackMode::UnpackToSrc);
    }
    if (fp32_rotary_products) {
        // The Float32 products go to DEST as they are, not through the TF32 source registers.
        compute_hw_config.unpack_modes[COS_INTERM_DFB] = UnpackMode::UnpackToDest;
        compute_hw_config.unpack_modes[SIN_INTERM_DFB] = UnpackMode::UnpackToDest;
    }

    Group<DFBBinding> compute_dfb_bindings = {
        ConsumerOf(INPUT_DFB, "input"),
        ConsumerOf(COS_DFB, "cos"),
        ConsumerOf(SIN_DFB, "sin"),
        ConsumerOf(TRANS_MAT_DFB, "trans_mat"),
        ProducerOf(OUTPUT_DFB, "output"),
    };
    for (const auto& [name, accessor] : {
             std::pair{ROTATED_INPUT_INTERM_DFB, "rotated_input_interm"},
             std::pair{COS_INTERM_DFB, "cos_interm"},
             std::pair{SIN_INTERM_DFB, "sin_interm"},
         }) {
        compute_dfb_bindings.push_back(ProducerOf(name, accessor));
        compute_dfb_bindings.push_back(ConsumerOf(name, accessor));
    }

    Group<KernelSpec> kernels = {std::move(reader_spec), std::move(writer_spec)};
    Group<WorkUnitSpec> work_units;

    KernelSpec compute_spec_g1{
        .unique_id = COMPUTE_GROUP_1,
        .source = std::filesystem::path(
            "ttnn/cpp/ttnn/operations/experimental/transformer/rotary_embedding/device/kernels/compute/"
            "rotary_embedding_single_tile.cpp"),
        .compiler_options = compute_compiler_options,
        .dfb_bindings = compute_dfb_bindings,
        .compile_time_args = {{"num_rows", num_rows_per_core_group_1}},
        .hw_config = compute_hw_config,
    };
    kernels.push_back(std::move(compute_spec_g1));
    work_units.push_back(
        WorkUnitSpec{.name = "group_1", .kernels = {READER, WRITER, COMPUTE_GROUP_1}, .target_nodes = core_group_1});

    if (!core_group_2.ranges().empty()) {
        KernelSpec compute_spec_g2{
            .unique_id = COMPUTE_GROUP_2,
            .source = std::filesystem::path(
                "ttnn/cpp/ttnn/operations/experimental/transformer/rotary_embedding/device/kernels/compute/"
                "rotary_embedding_single_tile.cpp"),
            .compiler_options = compute_compiler_options,
            .dfb_bindings = std::move(compute_dfb_bindings),
            .compile_time_args = {{"num_rows", num_rows_per_core_group_2}},
            .hw_config = compute_hw_config,
        };
        kernels.push_back(std::move(compute_spec_g2));
        work_units.push_back(WorkUnitSpec{
            .name = "group_2", .kernels = {READER, WRITER, COMPUTE_GROUP_2}, .target_nodes = core_group_2});
    }

    uint32_t g1_numcores = core_group_1.num_cores();
    const auto cores = shard_spec.has_value() ? corerange_to_cores(all_cores, num_cores, row_major)
                                              : grid_to_cores(num_cores, num_cores_x, num_cores_y, row_major);

    KernelRunArgs reader_run_args{.kernel = READER};
    KernelRunArgs writer_run_args{.kernel = WRITER};

    for (uint32_t i = 0, num_tiles_written = 0; i < num_cores; ++i) {
        const CoreCoord& core = cores.at(i);
        uint32_t num_rows_per_core = i < g1_numcores ? num_rows_per_core_group_1 : num_rows_per_core_group_2;
        uint32_t cos_sin_start_id = num_tiles_written % HtWt;

        if (in_sharded) {
            AddRuntimeArgsForNode(
                reader_run_args.runtime_arg_values,
                core,
                {{"num_rows", num_rows_per_core},
                 {"start_row_id", num_tiles_written / Wt % Ht},
                 {"cos_sin_start_id", cos_sin_start_id}});
        } else {
            AddRuntimeArgsForNode(
                reader_run_args.runtime_arg_values,
                core,
                {{"num_rows", num_rows_per_core},
                 {"start_id", num_tiles_written},
                 {"start_row_id", num_tiles_written / Wt % Ht},
                 {"cos_sin_start_id", cos_sin_start_id}});
        }

        AddRuntimeArgsForNode(
            writer_run_args.runtime_arg_values,
            core,
            {{"num_tiles", num_rows_per_core * Wt}, {"start_id", num_tiles_written}});
        num_tiles_written += num_rows_per_core * Wt;
    }

    Group<TensorParameter> tensor_parameters = {
        TensorParameter{.unique_id = INPUT, .spec = input.mesh_tensor().tensor_spec()},
        TensorParameter{.unique_id = COS, .spec = cos.mesh_tensor().tensor_spec()},
        TensorParameter{.unique_id = SIN, .spec = sin.mesh_tensor().tensor_spec()},
        TensorParameter{.unique_id = OUTPUT, .spec = output.mesh_tensor().tensor_spec()},
    };

    ProgramSpec spec{
        .name = "rotary_embedding_hf_single_tile_prefill",
        .kernels = std::move(kernels),
        .dataflow_buffers =
            {
                std::move(input_dfb),
                std::move(trans_mat_dfb),
                std::move(cos_dfb),
                std::move(sin_dfb),
                std::move(rotated_input_interm_dfb),
                std::move(cos_interm_dfb),
                std::move(sin_interm_dfb),
                std::move(output_dfb),
            },
        .tensor_parameters = std::move(tensor_parameters),
        .work_units = std::move(work_units),
    };

    ProgramRunArgs run_args;
    run_args.kernel_run_args.reserve(2);
    run_args.kernel_run_args.push_back(std::move(reader_run_args));
    run_args.kernel_run_args.push_back(std::move(writer_run_args));
    run_args.tensor_args.emplace(INPUT, input.mesh_tensor());
    run_args.tensor_args.emplace(COS, cos.mesh_tensor());
    run_args.tensor_args.emplace(SIN, sin.mesh_tensor());
    run_args.tensor_args.emplace(OUTPUT, output.mesh_tensor());

    return ttnn::device_operation::ProgramArtifacts{
        .spec = std::move(spec),
        .run_params = std::move(run_args),
    };
}

ttnn::device_operation::ProgramArtifacts create_multi_tile_artifacts(
    const RotaryEmbeddingHfParams& operation_attributes, const RotaryEmbeddingHfInputs& tensor_args, Tensor& output) {
    const KernelSpecName READER{"reader"};
    const KernelSpecName WRITER{"writer"};
    const KernelSpecName COMPUTE_GROUP_1{"compute_group_1"};
    const KernelSpecName COMPUTE_GROUP_2{"compute_group_2"};
    const DFBSpecName INPUT_DFB{"input"};
    const DFBSpecName ROTATED_INPUT_DFB{"rotated_input"};
    const DFBSpecName COS_DFB{"cos"};
    const DFBSpecName SIN_DFB{"sin"};
    const DFBSpecName SCALAR_DFB{"scalar"};
    const DFBSpecName ROTATED_INPUT_INTERM_DFB{"rotated_input_interm"};
    const DFBSpecName COS_INTERM_DFB{"cos_interm"};
    const DFBSpecName SIN_INTERM_DFB{"sin_interm"};
    const DFBSpecName OUTPUT_DFB{"output"};
    const TensorParamName INPUT{"input"};
    const TensorParamName COS{"cos"};
    const TensorParamName SIN{"sin"};
    const TensorParamName OUTPUT{"output"};

    const auto& input = tensor_args.input_tensor;
    const auto& cos = tensor_args.cos_cache;
    const auto& sin = tensor_args.sin_cache;

    tt::DataFormat input_cb_data_format = tt::tt_metal::datatype_to_dataformat_converter(input.dtype());
    uint32_t input_single_tile_size = tt::tile_size(input_cb_data_format);

    tt::DataFormat cos_cb_data_format = tt::tt_metal::datatype_to_dataformat_converter(cos.dtype());
    uint32_t cos_single_tile_size = tt::tile_size(cos_cb_data_format);

    tt::DataFormat sin_cb_data_format = tt::tt_metal::datatype_to_dataformat_converter(sin.dtype());
    uint32_t sin_single_tile_size = tt::tile_size(sin_cb_data_format);

    tt::DataFormat scalar_cb_data_format = tt::DataFormat::Float16_b;
    uint32_t scalar_single_tile_size = tt::tile_size(scalar_cb_data_format);

    tt::DataFormat output_cb_data_format = tt::tt_metal::datatype_to_dataformat_converter(output.dtype());
    uint32_t output_single_tile_size = tt::tile_size(output_cb_data_format);

    uint32_t num_rows = input.physical_volume() / input.padded_shape()[-1] / TILE_HEIGHT;
    uint32_t Ht = input.padded_shape()[-2] / TILE_HEIGHT;
    uint32_t Wt = input.padded_shape()[-1] / TILE_WIDTH;
    uint32_t half_Wt = Wt / 2;
    uint32_t HtWt = Ht * Wt;

    tt::tt_metal::distributed::MeshDevice* device = input.device();

    auto [math_fidelity, math_approx_mode, fp32_dest_acc_en, packer_l1_acc, dst_full_sync_en] =
        get_compute_kernel_config_args(device->arch(), operation_attributes.compute_kernel_config);

    // Opt-in (TTNN_NANBEIGE_PRECISION=1): keep BF16 operands, but defer product rounding until the final sum
    // (Float32 cos/sin products, added on the SFPU from DEST; the kernels take this path under HF_ROPE_FP32_PRODUCTS).
    const bool fp32_rotary_products =
        ttnn::nanbeige::precision() && device->arch() == tt::ARCH::BLACKHOLE && fp32_dest_acc_en &&
        input_cb_data_format == tt::DataFormat::Float16_b && cos_cb_data_format == tt::DataFormat::Float16_b &&
        sin_cb_data_format == tt::DataFormat::Float16_b && output_cb_data_format == tt::DataFormat::Float16_b;
    KernelSpec::CompilerOptions compute_compiler_options{.opt_level = KernelBuildOptLevel::O3};
    if (fp32_rotary_products) {
        compute_compiler_options.defines.emplace("HF_ROPE_FP32_PRODUCTS", "1");
    }

    auto compute_with_storage_grid_size = device->compute_with_storage_grid_size();
    const uint32_t num_cores_x = compute_with_storage_grid_size.x;
    const uint32_t num_cores_y = compute_with_storage_grid_size.y;

    bool row_major;
    uint32_t num_cores, num_rows_per_core_group_1, num_rows_per_core_group_2;

    CoreRangeSet all_cores, core_group_1, core_group_2;

    bool in_sharded = input.shard_spec().has_value();
    bool out_sharded = output.shard_spec().has_value();
    std::optional<ShardSpec> shard_spec = in_sharded ? input.shard_spec() : output.shard_spec();

    uint32_t num_input_tiles, num_output_tiles;

    if (shard_spec.has_value()) {
        row_major = shard_spec.value().orientation == ShardOrientation::ROW_MAJOR;
        all_cores = shard_spec.value().grid;
        num_cores = all_cores.num_cores();
        core_group_1 = all_cores;
        core_group_2 = CoreRangeSet();
        num_rows_per_core_group_1 = shard_spec.value().shape[0] / TILE_HEIGHT;
        num_rows_per_core_group_2 = 0;
        num_input_tiles = in_sharded ? shard_spec.value().shape[0] * shard_spec.value().shape[1] / TILE_HW : 2 * Wt;
        num_output_tiles = out_sharded ? shard_spec.value().shape[0] * shard_spec.value().shape[1] / TILE_HW : 2 * Wt;
    } else {
        row_major = true;
        std::tie(
            num_cores, all_cores, core_group_1, core_group_2, num_rows_per_core_group_1, num_rows_per_core_group_2) =
            tt::tt_metal::split_work_to_cores(compute_with_storage_grid_size, num_rows, row_major);
        num_input_tiles = 2 * Wt;
        num_output_tiles = num_input_tiles;
    }

    DataflowBufferSpec input_dfb{
        .unique_id = INPUT_DFB,
        .entry_size = input_single_tile_size,
        .num_entries = num_input_tiles,
        .data_format_metadata = input_cb_data_format,
        .borrowed_from = in_sharded ? std::optional<TensorParamName>(INPUT) : std::nullopt,
    };

    uint32_t num_rotated_input_tiles = 2 * Wt;
    DataflowBufferSpec rotated_input_dfb{
        .unique_id = ROTATED_INPUT_DFB,
        .entry_size = input_single_tile_size,
        .num_entries = num_rotated_input_tiles,
        .data_format_metadata = input_cb_data_format,
    };

    uint32_t num_cos_sin_tiles = 2 * Wt;
    DataflowBufferSpec cos_dfb{
        .unique_id = COS_DFB,
        .entry_size = cos_single_tile_size,
        .num_entries = num_cos_sin_tiles,
        .data_format_metadata = cos_cb_data_format,
    };

    DataflowBufferSpec sin_dfb{
        .unique_id = SIN_DFB,
        .entry_size = sin_single_tile_size,
        .num_entries = num_cos_sin_tiles,
        .data_format_metadata = sin_cb_data_format,
    };

    uint32_t num_scalar_tiles = 1;
    DataflowBufferSpec scalar_dfb{
        .unique_id = SCALAR_DFB,
        .entry_size = scalar_single_tile_size,
        .num_entries = num_scalar_tiles,
        .data_format_metadata = scalar_cb_data_format,
    };

    uint32_t num_interm_tiles = 1;
    DataflowBufferSpec rotated_input_interm_dfb{
        .unique_id = ROTATED_INPUT_INTERM_DFB,
        .entry_size = input_single_tile_size,
        .num_entries = num_interm_tiles,
        .data_format_metadata = input_cb_data_format,
    };

    const auto cos_product_format = fp32_rotary_products ? tt::DataFormat::Float32 : cos_cb_data_format;
    DataflowBufferSpec cos_interm_dfb{
        .unique_id = COS_INTERM_DFB,
        .entry_size = fp32_rotary_products ? tt::tile_size(cos_product_format) : cos_single_tile_size,
        .num_entries = num_interm_tiles,
        .data_format_metadata = cos_product_format,
    };

    const auto sin_product_format = fp32_rotary_products ? tt::DataFormat::Float32 : sin_cb_data_format;
    DataflowBufferSpec sin_interm_dfb{
        .unique_id = SIN_INTERM_DFB,
        .entry_size = fp32_rotary_products ? tt::tile_size(sin_product_format) : sin_single_tile_size,
        .num_entries = num_interm_tiles,
        .data_format_metadata = sin_product_format,
    };

    DataflowBufferSpec output_dfb{
        .unique_id = OUTPUT_DFB,
        .entry_size = output_single_tile_size,
        .num_entries = num_output_tiles,
        .data_format_metadata = output_cb_data_format,
        .borrowed_from = out_sharded ? std::optional<TensorParamName>(OUTPUT) : std::nullopt,
    };

    const uint16_t bfloat16_scalar = std::bit_cast<uint16_t>(bfloat16(-1.0f));

    KernelSpec::CompilerOptions::Defines writer_kernel_defines;
    if (out_sharded) {
        writer_kernel_defines.emplace("OUT_SHARDED", "1");
    }

    KernelSpec reader_spec{
        .unique_id = READER,
        .source = std::filesystem::path(
            "ttnn/cpp/ttnn/operations/experimental/transformer/rotary_embedding_hf/device/kernels/dataflow/"
            "reader_rotary_embedding_hf_interleaved.cpp"),
        .dfb_bindings =
            {
                ProducerOf(INPUT_DFB, "input"),
                ProducerOf(ROTATED_INPUT_DFB, "rotated_input"),
                ProducerOf(COS_DFB, "cos"),
                ProducerOf(SIN_DFB, "sin"),
                ProducerOf(SCALAR_DFB, "scalar"),
            },
        .tensor_bindings =
            {
                TensorBinding{.tensor_parameter_name = INPUT, .accessor_name = "input"},
                TensorBinding{.tensor_parameter_name = COS, .accessor_name = "cos"},
                TensorBinding{.tensor_parameter_name = SIN, .accessor_name = "sin"},
            },
        .compile_time_args =
            {
                {"scalar_value", (std::uint32_t)bfloat16_scalar},
                {"Ht", Ht},
                {"Wt", Wt},
                {"HtWt", HtWt},
                {"half_Wt", half_Wt},
            },
        .runtime_arg_schema = {.runtime_arg_names = {"num_rows", "start_id", "start_row_id", "cos_sin_start_id"}},
        .hw_config = ttnn::create_reader_datamovement_config(),
    };

    KernelSpec writer_spec{
        .unique_id = WRITER,
        .source = std::filesystem::path(
            "ttnn/cpp/ttnn/operations/experimental/transformer/rotary_embedding_hf/device/kernels/dataflow/"
            "writer_rotary_embedding_hf_interleaved.cpp"),
        .compiler_options = {.defines = std::move(writer_kernel_defines)},
        .dfb_bindings = {ConsumerOf(OUTPUT_DFB, "output")},
        .tensor_bindings = {TensorBinding{.tensor_parameter_name = OUTPUT, .accessor_name = "output"}},
        .runtime_arg_schema = {.runtime_arg_names = {"num_tiles", "start_id"}},
        .hw_config = ttnn::create_writer_datamovement_config(),
    };

    // Float32 DFBs consumed with a 32-bit dest need an explicit unpack mode (UnpackToSrc, the default).
    ComputeHardwareConfig compute_hw_config{
        .fpu_math_fidelity = math_fidelity,
        .enable_32_bit_dest = fp32_dest_acc_en,
    };
    for (const auto& name :
         {INPUT_DFB,
          ROTATED_INPUT_DFB,
          COS_DFB,
          SIN_DFB,
          SCALAR_DFB,
          ROTATED_INPUT_INTERM_DFB,
          COS_INTERM_DFB,
          SIN_INTERM_DFB}) {
        compute_hw_config.unpack_modes.emplace(name, UnpackMode::UnpackToSrc);
    }
    if (fp32_rotary_products) {
        // The Float32 products go to DEST as they are, not through the TF32 source registers.
        compute_hw_config.unpack_modes[COS_INTERM_DFB] = UnpackMode::UnpackToDest;
        compute_hw_config.unpack_modes[SIN_INTERM_DFB] = UnpackMode::UnpackToDest;
    }

    Group<DFBBinding> compute_dfb_bindings = {
        ConsumerOf(INPUT_DFB, "input"),
        ConsumerOf(ROTATED_INPUT_DFB, "rotated_input"),
        ConsumerOf(COS_DFB, "cos"),
        ConsumerOf(SIN_DFB, "sin"),
        ConsumerOf(SCALAR_DFB, "scalar"),
        ProducerOf(OUTPUT_DFB, "output"),
    };
    for (const auto& [name, accessor] : {
             std::pair{ROTATED_INPUT_INTERM_DFB, "rotated_input_interm"},
             std::pair{COS_INTERM_DFB, "cos_interm"},
             std::pair{SIN_INTERM_DFB, "sin_interm"},
         }) {
        compute_dfb_bindings.push_back(ProducerOf(name, accessor));
        compute_dfb_bindings.push_back(ConsumerOf(name, accessor));
    }

    Group<KernelSpec> kernels = {std::move(reader_spec), std::move(writer_spec)};
    Group<WorkUnitSpec> work_units;

    KernelSpec compute_spec_g1{
        .unique_id = COMPUTE_GROUP_1,
        .source = std::filesystem::path(
            "ttnn/cpp/ttnn/operations/experimental/transformer/rotary_embedding_hf/device/kernels/compute/"
            "rotary_embedding_hf.cpp"),
        .compiler_options = compute_compiler_options,
        .dfb_bindings = compute_dfb_bindings,
        .compile_time_args = {{"num_rows", num_rows_per_core_group_1}, {"Wt", Wt}, {"half_Wt", half_Wt}},
        .hw_config = compute_hw_config,
    };
    kernels.push_back(std::move(compute_spec_g1));
    work_units.push_back(
        WorkUnitSpec{.name = "group_1", .kernels = {READER, WRITER, COMPUTE_GROUP_1}, .target_nodes = core_group_1});

    if (!core_group_2.ranges().empty()) {
        KernelSpec compute_spec_g2{
            .unique_id = COMPUTE_GROUP_2,
            .source = std::filesystem::path(
                "ttnn/cpp/ttnn/operations/experimental/transformer/rotary_embedding_hf/device/kernels/compute/"
                "rotary_embedding_hf.cpp"),
            .compiler_options = compute_compiler_options,
            .dfb_bindings = std::move(compute_dfb_bindings),
            .compile_time_args = {{"num_rows", num_rows_per_core_group_2}, {"Wt", Wt}, {"half_Wt", half_Wt}},
            .hw_config = compute_hw_config,
        };
        kernels.push_back(std::move(compute_spec_g2));
        work_units.push_back(WorkUnitSpec{
            .name = "group_2", .kernels = {READER, WRITER, COMPUTE_GROUP_2}, .target_nodes = core_group_2});
    }

    uint32_t g1_numcores = core_group_1.num_cores();
    const auto cores = shard_spec.has_value() ? corerange_to_cores(all_cores, num_cores, row_major)
                                              : grid_to_cores(num_cores, num_cores_x, num_cores_y, row_major);

    KernelRunArgs reader_run_args{.kernel = READER};
    KernelRunArgs writer_run_args{.kernel = WRITER};

    for (uint32_t i = 0, num_tiles_written = 0; i < num_cores; ++i) {
        const CoreCoord& core = cores.at(i);
        uint32_t num_rows_per_core = i < g1_numcores ? num_rows_per_core_group_1 : num_rows_per_core_group_2;
        uint32_t cos_sin_start_id = num_tiles_written % HtWt;

        AddRuntimeArgsForNode(
            reader_run_args.runtime_arg_values,
            core,
            {{"num_rows", num_rows_per_core},
             {"start_id", num_tiles_written},
             {"start_row_id", num_tiles_written / Wt % Ht},
             {"cos_sin_start_id", cos_sin_start_id}});

        AddRuntimeArgsForNode(
            writer_run_args.runtime_arg_values,
            core,
            {{"num_tiles", num_rows_per_core * Wt}, {"start_id", num_tiles_written}});
        num_tiles_written += num_rows_per_core * Wt;
    }

    Group<TensorParameter> tensor_parameters = {
        TensorParameter{.unique_id = INPUT, .spec = input.mesh_tensor().tensor_spec()},
        TensorParameter{.unique_id = COS, .spec = cos.mesh_tensor().tensor_spec()},
        TensorParameter{.unique_id = SIN, .spec = sin.mesh_tensor().tensor_spec()},
        TensorParameter{.unique_id = OUTPUT, .spec = output.mesh_tensor().tensor_spec()},
    };

    ProgramSpec spec{
        .name = "rotary_embedding_hf_multi_tile",
        .kernels = std::move(kernels),
        .dataflow_buffers =
            {
                std::move(input_dfb),
                std::move(rotated_input_dfb),
                std::move(cos_dfb),
                std::move(sin_dfb),
                std::move(scalar_dfb),
                std::move(rotated_input_interm_dfb),
                std::move(cos_interm_dfb),
                std::move(sin_interm_dfb),
                std::move(output_dfb),
            },
        .tensor_parameters = std::move(tensor_parameters),
        .work_units = std::move(work_units),
    };

    ProgramRunArgs run_args;
    run_args.kernel_run_args.reserve(2);
    run_args.kernel_run_args.push_back(std::move(reader_run_args));
    run_args.kernel_run_args.push_back(std::move(writer_run_args));
    run_args.tensor_args.emplace(INPUT, input.mesh_tensor());
    run_args.tensor_args.emplace(COS, cos.mesh_tensor());
    run_args.tensor_args.emplace(SIN, sin.mesh_tensor());
    run_args.tensor_args.emplace(OUTPUT, output.mesh_tensor());

    return ttnn::device_operation::ProgramArtifacts{
        .spec = std::move(spec),
        .run_params = std::move(run_args),
    };
}

}  // namespace

ttnn::device_operation::ProgramArtifacts RotaryEmbeddingHfMultiCore::create_program_artifacts(
    const RotaryEmbeddingHfParams& operation_attributes, const RotaryEmbeddingHfInputs& tensor_args, Tensor& output) {
    const auto& input = tensor_args.input_tensor;
    if (input.padded_shape()[-1] / TILE_WIDTH == 1) {
        return create_single_tile_prefill_artifacts(operation_attributes, tensor_args, output);
    }
    return create_multi_tile_artifacts(operation_attributes, tensor_args, output);
}

}  // namespace ttnn::experimental::prim
