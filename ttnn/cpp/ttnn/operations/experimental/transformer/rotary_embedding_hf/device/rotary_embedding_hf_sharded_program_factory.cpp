// SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
//
// SPDX-License-Identifier: Apache-2.0

#include "rotary_embedding_hf_sharded_program_factory.hpp"
#include <bit>
#include <tt-metalium/utils/work_split.hpp>
#include <tt-metalium/data_formats/tile_constants.hpp>
#include <tt-metalium/data_formats/bfloat16.hpp>
#include <tt-metalium/workload/run_args/program_run_args.hpp>
#include <tt-metalium/workload/specification/program_spec.hpp>
#include "ttnn/operations/core/data_movement_kernel/datamovement_kernel_config.hpp"
#include "ttnn/operations/nanbeige_opt_in.hpp"

namespace ttnn::experimental::prim {

using namespace tt;
using namespace tt::constants;
using namespace tt::tt_metal;

namespace {

ttnn::device_operation::ProgramArtifacts create_single_tile_decode_artifacts(
    const RotaryEmbeddingHfParams& operation_attributes, const RotaryEmbeddingHfInputs& tensor_args, Tensor& output) {
    const KernelSpecName READER{"reader"};
    const KernelSpecName COMPUTE{"compute"};
    const DFBSpecName INPUT_DFB{"input"};
    const DFBSpecName COS_DFB{"cos"};
    const DFBSpecName SIN_DFB{"sin"};
    const DFBSpecName TRANS_MAT_DFB{"trans_mat"};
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

    const tt::DataFormat input_cb_data_format = tt_metal::datatype_to_dataformat_converter(input.dtype());
    const uint32_t input_single_tile_size = tt::tile_size(input_cb_data_format);

    const tt::DataFormat cos_cb_data_format = tt_metal::datatype_to_dataformat_converter(cos.dtype());
    const uint32_t cos_single_tile_size = tt::tile_size(cos_cb_data_format);

    const tt::DataFormat sin_cb_data_format = tt_metal::datatype_to_dataformat_converter(sin.dtype());
    const uint32_t sin_single_tile_size = tt::tile_size(sin_cb_data_format);

    const tt::DataFormat trans_mat_cb_data_format = input_cb_data_format == tt::DataFormat::Bfp8_b
                                                        ? tt::DataFormat::Bfp8_b
                                                    : input_cb_data_format == tt::DataFormat::Float32
                                                        ? tt::DataFormat::Float32
                                                        : tt::DataFormat::Float16_b;
    const uint32_t trans_mat_single_tile_size = tt::tile_size(trans_mat_cb_data_format);

    const tt::DataFormat output_cb_data_format = tt_metal::datatype_to_dataformat_converter(output.dtype());
    const uint32_t output_single_tile_size = tt::tile_size(output_cb_data_format);

    bool in_sharded = input.shard_spec().has_value();
    std::optional<ShardSpec> shard_spec = in_sharded ? input.shard_spec() : output.shard_spec();

    const uint32_t batch = input.padded_shape()[1];
    const uint32_t n_heads_t = shard_spec->shape[0] / constants::TILE_HEIGHT;
    const uint32_t n_heads_per_batch_t = input.padded_shape()[2] / constants::TILE_HEIGHT;
    constexpr uint32_t head_dim_t = 1;

    tt_metal::distributed::MeshDevice* device = input.device();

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

    CoreRange all_cores = shard_spec->grid.bounding_box();
    uint32_t num_cores_x = all_cores.grid_size().x;
    uint32_t num_cores_y = all_cores.grid_size().y;

    const uint32_t num_input_tiles = n_heads_t * head_dim_t;
    const uint32_t num_output_tiles = num_input_tiles;

    const uint32_t num_cores = num_cores_x * num_cores_y;
    const uint32_t batch_parallel_factor = std::min(batch, num_cores);
    const uint32_t batch_per_core = (batch + batch_parallel_factor - 1) / batch_parallel_factor;
    const uint32_t num_cos_sin_tiles = head_dim_t * batch_per_core;

    DataflowBufferSpec input_dfb{
        .unique_id = INPUT_DFB,
        .entry_size = input_single_tile_size,
        .num_entries = num_input_tiles,
        .data_format_metadata = input_cb_data_format,
        .borrowed_from = INPUT,
    };

    DataflowBufferSpec cos_dfb{
        .unique_id = COS_DFB,
        .entry_size = cos_single_tile_size,
        .num_entries = num_cos_sin_tiles,
        .data_format_metadata = cos_cb_data_format,
        .borrowed_from = COS,
    };

    DataflowBufferSpec sin_dfb{
        .unique_id = SIN_DFB,
        .entry_size = sin_single_tile_size,
        .num_entries = num_cos_sin_tiles,
        .data_format_metadata = sin_cb_data_format,
        .borrowed_from = SIN,
    };

    DataflowBufferSpec trans_mat_dfb{
        .unique_id = TRANS_MAT_DFB,
        .entry_size = trans_mat_single_tile_size,
        .num_entries = 1,
        .data_format_metadata = trans_mat_cb_data_format,
    };

    uint32_t num_interm_tiles = head_dim_t;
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
        .borrowed_from = OUTPUT,
    };

    Group<DFBBinding> compute_dfb_bindings = {ConsumerOf(TRANS_MAT_DFB, "trans_mat")};
    for (const auto& [name, accessor] : {
             std::pair{INPUT_DFB, "input"},
             std::pair{COS_DFB, "cos"},
             std::pair{SIN_DFB, "sin"},
             std::pair{ROTATED_INPUT_INTERM_DFB, "rotated_input_interm"},
             std::pair{COS_INTERM_DFB, "cos_interm"},
             std::pair{SIN_INTERM_DFB, "sin_interm"},
             std::pair{OUTPUT_DFB, "output"},
         }) {
        compute_dfb_bindings.push_back(ProducerOf(name, accessor));
        compute_dfb_bindings.push_back(ConsumerOf(name, accessor));
    }

    // Float32 DFBs consumed with a 32-bit dest need an explicit unpack mode (UnpackToSrc, the default).
    ComputeHardwareConfig compute_hw_config{
        .fpu_math_fidelity = math_fidelity,
        .enable_32_bit_dest = fp32_dest_acc_en,
    };
    for (const auto& name :
         {INPUT_DFB,
          COS_DFB,
          SIN_DFB,
          TRANS_MAT_DFB,
          ROTATED_INPUT_INTERM_DFB,
          COS_INTERM_DFB,
          SIN_INTERM_DFB,
          OUTPUT_DFB}) {
        compute_hw_config.unpack_modes.emplace(name, UnpackMode::UnpackToSrc);
    }
    if (fp32_rotary_products) {
        // The Float32 products go to DEST as they are, not through the TF32 source registers.
        compute_hw_config.unpack_modes[COS_INTERM_DFB] = UnpackMode::UnpackToDest;
        compute_hw_config.unpack_modes[SIN_INTERM_DFB] = UnpackMode::UnpackToDest;
    }

    KernelSpec compute_spec{
        .unique_id = COMPUTE,
        .source = std::filesystem::path(
            "ttnn/cpp/ttnn/operations/experimental/transformer/rotary_embedding_hf/device/kernels/compute/"
            "rotary_embedding_hf_single_tile_sharded.cpp"),
        .compiler_options = compute_compiler_options,
        .dfb_bindings = std::move(compute_dfb_bindings),
        .compile_time_args =
            {
                {"heads_per_batch_t", n_heads_per_batch_t},
                {"batch_per_core", batch_per_core},
            },
        .hw_config = compute_hw_config,
    };

    KernelSpec reader_spec{
        .unique_id = READER,
        .source = std::filesystem::path(
            "ttnn/cpp/ttnn/operations/experimental/transformer/rotary_embedding_hf/device/kernels/dataflow/"
            "reader_rotary_embedding_hf_single_tile_sharded.cpp"),
        .dfb_bindings = {ProducerOf(TRANS_MAT_DFB, "trans_mat")},
        .hw_config = ttnn::create_reader_datamovement_config(),
    };

    ProgramSpec spec{
        .name = "rotary_embedding_hf_single_tile_sharded",
        .kernels = {std::move(reader_spec), std::move(compute_spec)},
        .dataflow_buffers =
            {
                std::move(input_dfb),
                std::move(cos_dfb),
                std::move(sin_dfb),
                std::move(trans_mat_dfb),
                std::move(rotated_input_interm_dfb),
                std::move(cos_interm_dfb),
                std::move(sin_interm_dfb),
                std::move(output_dfb),
            },
        .tensor_parameters =
            {
                TensorParameter{.unique_id = INPUT, .spec = input.mesh_tensor().tensor_spec()},
                TensorParameter{.unique_id = COS, .spec = cos.mesh_tensor().tensor_spec()},
                TensorParameter{.unique_id = SIN, .spec = sin.mesh_tensor().tensor_spec()},
                TensorParameter{.unique_id = OUTPUT, .spec = output.mesh_tensor().tensor_spec()},
            },
        .work_units =
            {
                WorkUnitSpec{
                    .name = "main",
                    .kernels = {READER, COMPUTE},
                    .target_nodes = all_cores,
                },
            },
    };

    ProgramRunArgs run_args;
    run_args.tensor_args.emplace(INPUT, input.mesh_tensor());
    run_args.tensor_args.emplace(COS, cos.mesh_tensor());
    run_args.tensor_args.emplace(SIN, sin.mesh_tensor());
    run_args.tensor_args.emplace(OUTPUT, output.mesh_tensor());

    return ttnn::device_operation::ProgramArtifacts{
        .spec = std::move(spec),
        .run_params = std::move(run_args),
    };
}

ttnn::device_operation::ProgramArtifacts create_multi_tile_decode_artifacts(
    const RotaryEmbeddingHfParams& operation_attributes, const RotaryEmbeddingHfInputs& tensor_args, Tensor& output) {
    const KernelSpecName READER{"reader"};
    const KernelSpecName COMPUTE{"compute"};
    const DFBSpecName INPUT_DFB{"input"};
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

    const tt::DataFormat input_cb_data_format = tt_metal::datatype_to_dataformat_converter(input.dtype());
    const uint32_t input_single_tile_size = tt::tile_size(input_cb_data_format);

    const tt::DataFormat cos_cb_data_format = tt_metal::datatype_to_dataformat_converter(cos.dtype());
    const uint32_t cos_single_tile_size = tt::tile_size(cos_cb_data_format);

    const tt::DataFormat sin_cb_data_format = tt_metal::datatype_to_dataformat_converter(sin.dtype());
    const uint32_t sin_single_tile_size = tt::tile_size(sin_cb_data_format);

    const tt::DataFormat output_cb_data_format = tt_metal::datatype_to_dataformat_converter(output.dtype());
    const uint32_t output_single_tile_size = tt::tile_size(output_cb_data_format);

    const tt::DataFormat scalar_cb_data_format = tt::DataFormat::Float16_b;
    const uint32_t scalar_single_tile_size = tt::tile_size(scalar_cb_data_format);

    bool in_sharded = input.shard_spec().has_value();
    std::optional<ShardSpec> shard_spec = in_sharded ? input.shard_spec() : output.shard_spec();

    const uint32_t batch = input.padded_shape()[1];
    const uint32_t n_heads_t = shard_spec->shape[0] / constants::TILE_HEIGHT;
    const uint32_t n_heads_per_batch_t = input.padded_shape()[2] / constants::TILE_HEIGHT;
    const uint32_t head_dim_t = shard_spec->shape[1] / constants::TILE_WIDTH;

    tt_metal::distributed::MeshDevice* device = input.device();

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

    CoreRange all_cores = shard_spec->grid.bounding_box();
    uint32_t num_cores_x = all_cores.grid_size().x;
    uint32_t num_cores_y = all_cores.grid_size().y;

    const uint32_t num_input_tiles = n_heads_t * head_dim_t;
    const uint32_t num_output_tiles = num_input_tiles;

    const uint32_t num_cores = num_cores_x * num_cores_y;
    const uint32_t batch_parallel_factor = std::min(batch, num_cores);
    const uint32_t batch_per_core = (batch + batch_parallel_factor - 1) / batch_parallel_factor;

    const uint32_t num_sin_cos_rows_per_core = batch_per_core;
    uint32_t num_cos_sin_tiles = head_dim_t * num_sin_cos_rows_per_core;

    DataflowBufferSpec input_dfb{
        .unique_id = INPUT_DFB,
        .entry_size = input_single_tile_size,
        .num_entries = num_input_tiles,
        .data_format_metadata = input_cb_data_format,
        .borrowed_from = INPUT,
    };

    DataflowBufferSpec cos_dfb{
        .unique_id = COS_DFB,
        .entry_size = cos_single_tile_size,
        .num_entries = num_cos_sin_tiles,
        .data_format_metadata = cos_cb_data_format,
        .borrowed_from = COS,
    };

    DataflowBufferSpec sin_dfb{
        .unique_id = SIN_DFB,
        .entry_size = sin_single_tile_size,
        .num_entries = num_cos_sin_tiles,
        .data_format_metadata = sin_cb_data_format,
        .borrowed_from = SIN,
    };

    uint32_t num_scalar_tiles = 1;
    DataflowBufferSpec scalar_dfb{
        .unique_id = SCALAR_DFB,
        .entry_size = scalar_single_tile_size,
        .num_entries = num_scalar_tiles,
        .data_format_metadata = scalar_cb_data_format,
    };

    uint32_t num_interm_tiles = head_dim_t;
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
        .borrowed_from = OUTPUT,
    };

    Group<DFBBinding> compute_dfb_bindings = {ConsumerOf(SCALAR_DFB, "scalar")};
    for (const auto& [name, accessor] : {
             std::pair{INPUT_DFB, "input"},
             std::pair{COS_DFB, "cos"},
             std::pair{SIN_DFB, "sin"},
             std::pair{ROTATED_INPUT_INTERM_DFB, "rotated_input_interm"},
             std::pair{COS_INTERM_DFB, "cos_interm"},
             std::pair{SIN_INTERM_DFB, "sin_interm"},
             std::pair{OUTPUT_DFB, "output"},
         }) {
        compute_dfb_bindings.push_back(ProducerOf(name, accessor));
        compute_dfb_bindings.push_back(ConsumerOf(name, accessor));
    }

    // Float32 DFBs consumed with a 32-bit dest need an explicit unpack mode (UnpackToSrc, the default).
    ComputeHardwareConfig compute_hw_config{
        .fpu_math_fidelity = math_fidelity,
        .enable_32_bit_dest = fp32_dest_acc_en,
    };
    for (const auto& name :
         {INPUT_DFB,
          COS_DFB,
          SIN_DFB,
          SCALAR_DFB,
          ROTATED_INPUT_INTERM_DFB,
          COS_INTERM_DFB,
          SIN_INTERM_DFB,
          OUTPUT_DFB}) {
        compute_hw_config.unpack_modes.emplace(name, UnpackMode::UnpackToSrc);
    }
    if (fp32_rotary_products) {
        // The Float32 products go to DEST as they are, not through the TF32 source registers.
        compute_hw_config.unpack_modes[COS_INTERM_DFB] = UnpackMode::UnpackToDest;
        compute_hw_config.unpack_modes[SIN_INTERM_DFB] = UnpackMode::UnpackToDest;
    }

    KernelSpec compute_spec{
        .unique_id = COMPUTE,
        .source = std::filesystem::path(
            "ttnn/cpp/ttnn/operations/experimental/transformer/rotary_embedding_hf/device/kernels/compute/"
            "rotary_embedding_hf_sharded.cpp"),
        .compiler_options = compute_compiler_options,
        .dfb_bindings = std::move(compute_dfb_bindings),
        .compile_time_args =
            {
                {"Wt", head_dim_t},
                {"Ht", n_heads_t},
                {"heads_per_batch_t", n_heads_per_batch_t},
                {"batch_per_core", batch_per_core},
            },
        .hw_config = compute_hw_config,
    };

    const uint16_t bfloat16_neg_one = std::bit_cast<uint16_t>(bfloat16(-1.0f));
    KernelSpec reader_spec{
        .unique_id = READER,
        .source = std::filesystem::path(
            "ttnn/cpp/ttnn/operations/experimental/transformer/rotary_embedding_hf/device/kernels/dataflow/"
            "reader_rotary_embedding_hf_sharded.cpp"),
        .dfb_bindings = {ProducerOf(SCALAR_DFB, "scalar")},
        .compile_time_args = {{"scalar_value", (std::uint32_t)bfloat16_neg_one}},
        .hw_config = ttnn::create_reader_datamovement_config(),
    };

    ProgramSpec spec{
        .name = "rotary_embedding_hf_sharded",
        .kernels = {std::move(reader_spec), std::move(compute_spec)},
        .dataflow_buffers =
            {
                std::move(input_dfb),
                std::move(cos_dfb),
                std::move(sin_dfb),
                std::move(scalar_dfb),
                std::move(rotated_input_interm_dfb),
                std::move(cos_interm_dfb),
                std::move(sin_interm_dfb),
                std::move(output_dfb),
            },
        .tensor_parameters =
            {
                TensorParameter{.unique_id = INPUT, .spec = input.mesh_tensor().tensor_spec()},
                TensorParameter{.unique_id = COS, .spec = cos.mesh_tensor().tensor_spec()},
                TensorParameter{.unique_id = SIN, .spec = sin.mesh_tensor().tensor_spec()},
                TensorParameter{.unique_id = OUTPUT, .spec = output.mesh_tensor().tensor_spec()},
            },
        .work_units =
            {
                WorkUnitSpec{
                    .name = "main",
                    .kernels = {READER, COMPUTE},
                    .target_nodes = all_cores,
                },
            },
    };

    ProgramRunArgs run_args;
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

ttnn::device_operation::ProgramArtifacts RotaryEmbeddingHfMultiCoreSharded::create_program_artifacts(
    const RotaryEmbeddingHfParams& operation_attributes, const RotaryEmbeddingHfInputs& tensor_args, Tensor& output) {
    const auto& input = tensor_args.input_tensor;
    if (input.padded_shape()[-1] / TILE_WIDTH == 1) {
        return create_single_tile_decode_artifacts(operation_attributes, tensor_args, output);
    }
    return create_multi_tile_decode_artifacts(operation_attributes, tensor_args, output);
}

}  // namespace ttnn::experimental::prim
