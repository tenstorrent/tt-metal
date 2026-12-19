// SPDX-FileCopyrightText: © 2024 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#include <optional>

#include <tt-metalium/data_formats/tile_constants.hpp>
#include <tt-metalium/vocabulary/core_coord.hpp>
#include <tt-metalium/utils/math.hpp>
#include <tt-metalium/utils/work_split.hpp>

#include "ttnn/operations/core/data_movement_kernel/datamovement_kernel_config.hpp"
#include "ttnn/operations/embedding_backward/device/embedding_backward_device_operation.hpp"

using namespace tt;
using namespace tt::constants;
using namespace tt::tt_metal;

namespace ttnn::prim {

namespace {

// Scratch for the output-stationary reader: indices (uint32), the pair list (uint16), three uint32 arrays per
// output tile row and a 16 byte tail.
uint32_t onehot_scratch_bytes(uint32_t num_tokens, uint32_t vocab_tiles) {
    return tt::round_up(num_tokens * 4, 16) + tt::round_up(num_tokens * 2, 16) + (3 * vocab_tiles * 4) + 16;
}

}  // namespace

bool embedding_backward_uses_onehot(const Tensor& index_tensor, const Tensor& grad_tensor, uint32_t num_embeddings) {
    if (grad_tensor.dtype() != DataType::BFLOAT16) {
        return false;
    }
    const uint32_t num_tokens = index_tensor.padded_shape()[0] * index_tensor.padded_shape()[-1];
    // The pair list stores grad tile rows as uint16.
    if (num_tokens / TILE_HEIGHT >= (1u << 16)) {
        return false;
    }
    return onehot_scratch_bytes(num_tokens, tt::div_up(num_embeddings, TILE_HEIGHT)) <= 512 * 1024;
}

namespace {

// Each unit owns one output tile row and hidden chunk until all hits have been accumulated.
std::optional<ttnn::device_operation::ProgramArtifacts> create_onehot_program_artifacts(
    const EmbeddingBackwardParams& operation_attributes,
    const EmbeddingBackwardInputs& tensor_args,
    const Tensor& tensor_return_value) {
    const auto& index_tensor = tensor_args.index_tensor;
    const auto& grad_tensor = tensor_args.grad_tensor;
    if (!embedding_backward_uses_onehot(index_tensor, grad_tensor, operation_attributes.num_embeddings) ||
        tensor_return_value.dtype() != DataType::BFLOAT16) {
        return std::nullopt;
    }
    const uint32_t num_index_pages = index_tensor.padded_shape()[0];
    const uint32_t index_page_len = index_tensor.padded_shape()[-1];
    const uint32_t num_tokens = num_index_pages * index_page_len;
    const uint32_t hidden_tiles = grad_tensor.padded_shape()[-1] / TILE_WIDTH;
    const uint32_t vocab_tiles = tt::div_up(operation_attributes.num_embeddings, TILE_HEIGHT);

    // FP32 DEST holds four tiles in double-buffered mode. Use equal-width chunks to keep ring windows contiguous.
    uint32_t chunk_tiles = 4;
    while (hidden_tiles % chunk_tiles != 0) {
        --chunk_tiles;
    }
    const uint32_t num_chunks = hidden_tiles / chunk_tiles;
    const uint32_t num_units = vocab_tiles * num_chunks;

    auto* device = grad_tensor.device();
    auto grid_size = device->compute_with_storage_grid_size();
    // Assign units round-robin so the hidden chunks of a hot output row can run on different cores.
    auto [num_cores, all_cores, core_group_1, core_group_2, units_per_core_1, units_per_core_2] =
        tt::tt_metal::split_work_to_cores(grid_size, num_units);
    const uint32_t scratch_bytes = onehot_scratch_bytes(num_tokens, vocab_tiles);

    const auto& grad_mesh_tensor = grad_tensor.mesh_tensor();
    const auto& index_mesh_tensor = index_tensor.mesh_tensor();
    const auto& out_mesh_tensor = tensor_return_value.mesh_tensor();
    const TensorParamName GRAD{"grad"};
    const TensorParamName INDEX{"index"};
    const TensorParamName OUTPUT{"output"};
    const DFBSpecName GRAD_DFB{"grad"};
    const DFBSpecName ONEHOT_DFB{"onehot"};
    const DFBSpecName COUNT_DFB{"count"};
    const DFBSpecName OUT_DFB{"out"};
    const ScratchpadSpecName BUCKETS{"buckets"};
    const KernelSpecName READER{"reader"};
    const KernelSpecName COMPUTE{"compute"};
    const KernelSpecName WRITER{"writer"};

    ProgramSpec spec;
    spec.name = "embedding_backward_onehot";
    spec.tensor_parameters = {
        TensorParameter{.unique_id = GRAD, .spec = grad_mesh_tensor.tensor_spec()},
        TensorParameter{.unique_id = INDEX, .spec = index_mesh_tensor.tensor_spec()},
        TensorParameter{.unique_id = OUTPUT, .spec = out_mesh_tensor.tensor_spec()},
    };

    constexpr auto bf16 = tt::DataFormat::Float16_b;
    const uint32_t tile_bytes = tt::tile_size(bf16);
    constexpr uint32_t pair_batch = 4;
    constexpr uint32_t pair_slots = 2 * pair_batch;
    spec.dataflow_buffers = {
        DataflowBufferSpec{
            .unique_id = GRAD_DFB,
            .entry_size = tile_bytes,
            .num_entries = pair_slots * chunk_tiles,
            .data_format_metadata = bf16,
        },
        DataflowBufferSpec{
            .unique_id = ONEHOT_DFB,
            .entry_size = tile_bytes,
            .num_entries = pair_slots,
            .data_format_metadata = bf16,
        },
        DataflowBufferSpec{
            .unique_id = COUNT_DFB,
            .entry_size = 16,
            .num_entries = 2,
            .data_format_metadata = bf16,
        },
        DataflowBufferSpec{
            .unique_id = OUT_DFB,
            .entry_size = tile_bytes,
            .num_entries = 2 * chunk_tiles,
            .data_format_metadata = bf16,
        },
    };
    spec.scratchpads.push_back(ScratchpadSpec{.unique_id = BUCKETS, .size_per_node = scratch_bytes});

    auto reader_config = ttnn::create_reader_datamovement_config();
    auto writer_config = CreateWriterDataMovementConfig();
    if (device->arch() == tt::ARCH::QUASAR) {
        const DataMovementHardwareConfig::DataMovement2XXConfig explicit_sync{
            .disable_dfb_implicit_sync_for_all = true,
        };
        reader_config.config_2xx = explicit_sync;
        writer_config.config_2xx = explicit_sync;
    }

    spec.kernels.push_back(KernelSpec{
        .unique_id = READER,
        .source =
            "ttnn/cpp/ttnn/operations/embedding_backward/device/kernels/dataflow/reader_embedding_backward_onehot.cpp",
        .dfb_bindings =
            {ProducerOf(GRAD_DFB, "grad"), ProducerOf(ONEHOT_DFB, "onehot"), ProducerOf(COUNT_DFB, "count")},
        .scratchpad_bindings = {ScratchpadBinding{.scratchpad_spec_name = BUCKETS, .accessor_name = "buckets"}},
        .tensor_bindings =
            {
                TensorBinding{.tensor_parameter_name = GRAD, .accessor_name = "grad"},
                TensorBinding{.tensor_parameter_name = INDEX, .accessor_name = "index"},
            },
        .compile_time_args =
            {
                {"hidden_tiles", hidden_tiles},
                {"chunk_tiles", chunk_tiles},
                {"num_chunks", num_chunks},
                {"num_index_pages", num_index_pages},
                {"index_page_len", index_page_len},
                {"index_is_bf16", static_cast<uint32_t>(index_tensor.dtype() == DataType::BFLOAT16)},
                {"pair_batch", pair_batch},
                {"pair_slots", pair_slots},
            },
        .runtime_arg_schema = {.runtime_arg_names = {"first_unit", "unit_stride", "total_units"}},
        .hw_config = reader_config,
    });
    spec.kernels.push_back(KernelSpec{
        .unique_id = COMPUTE,
        .source = "ttnn/cpp/ttnn/operations/embedding_backward/device/kernels/compute/embedding_backward_onehot.cpp",
        .compiler_options = {.opt_level = KernelBuildOptLevel::O3},
        .dfb_bindings =
            {
                ConsumerOf(GRAD_DFB, "grad"),
                ConsumerOf(ONEHOT_DFB, "onehot"),
                ConsumerOf(COUNT_DFB, "count"),
                ProducerOf(OUT_DFB, "out"),
            },
        .compile_time_args = {{"chunk_tiles", chunk_tiles}},
        .runtime_arg_schema = {.runtime_arg_names = {"first_unit", "unit_stride", "total_units"}},
        .hw_config = ComputeHardwareConfig{.fpu_math_fidelity = MathFidelity::HiFi4, .enable_32_bit_dest = true},
    });
    spec.kernels.push_back(KernelSpec{
        .unique_id = WRITER,
        .source =
            "ttnn/cpp/ttnn/operations/embedding_backward/device/kernels/dataflow/writer_embedding_backward_onehot.cpp",
        .dfb_bindings = {ConsumerOf(OUT_DFB, "out")},
        .tensor_bindings = {TensorBinding{.tensor_parameter_name = OUTPUT, .accessor_name = "output"}},
        .compile_time_args = {{"hidden_tiles", hidden_tiles}, {"chunk_tiles", chunk_tiles}, {"num_chunks", num_chunks}},
        .runtime_arg_schema = {.runtime_arg_names = {"first_unit", "unit_stride", "total_units"}},
        .hw_config = writer_config,
    });
    spec.work_units.push_back(
        WorkUnitSpec{.name = "main", .kernels = {READER, COMPUTE, WRITER}, .target_nodes = all_cores});

    ProgramRunArgs run_args;
    KernelRunArgs reader_ra{.kernel = READER};
    KernelRunArgs compute_ra{.kernel = COMPUTE};
    KernelRunArgs writer_ra{.kernel = WRITER};
    uint32_t first_unit = 0;
    for (auto core : corerange_to_cores(all_cores)) {
        for (auto* kernel_ra : {&reader_ra, &compute_ra, &writer_ra}) {
            AddRuntimeArgsForNode(
                kernel_ra->runtime_arg_values,
                core,
                {{"first_unit", first_unit}, {"unit_stride", num_cores}, {"total_units", num_units}});
        }
        ++first_unit;
    }
    run_args.kernel_run_args.push_back(std::move(reader_ra));
    run_args.kernel_run_args.push_back(std::move(compute_ra));
    run_args.kernel_run_args.push_back(std::move(writer_ra));

    run_args.tensor_args.emplace(GRAD, TensorArgument{grad_mesh_tensor});
    run_args.tensor_args.emplace(INDEX, TensorArgument{index_mesh_tensor});
    run_args.tensor_args.emplace(OUTPUT, TensorArgument{out_mesh_tensor});
    return ttnn::device_operation::ProgramArtifacts{.spec = std::move(spec), .run_params = std::move(run_args)};
}

}  // namespace

ttnn::device_operation::ProgramArtifacts
EmbeddingBackwardDeviceOperation::EmbeddingBackwardProgramFactory::create_program_artifacts(
    const EmbeddingBackwardParams& operation_attributes,
    const EmbeddingBackwardInputs& tensor_args,
    Tensor& tensor_return_value) {
    if (auto onehot = create_onehot_program_artifacts(operation_attributes, tensor_args, tensor_return_value)) {
        return std::move(*onehot);
    }

    ////////////////////////////////////////////////////////////////////////////
    //                 Buffer Setup
    ////////////////////////////////////////////////////////////////////////////

    const auto& index_mesh_tensor = tensor_args.index_tensor.mesh_tensor();
    const auto& grad_mesh_tensor = tensor_args.grad_tensor.mesh_tensor();
    const auto& out_mesh_tensor = tensor_return_value.mesh_tensor();

    auto* device = tensor_args.grad_tensor.device();

    const auto& index_tensor = tensor_args.index_tensor;
    ////////////////////////////////////////////////////////////////////////////
    //                      Application Setup
    ////////////////////////////////////////////////////////////////////////////

    uint32_t index_element_size_bytes = index_tensor.element_size();
    constexpr uint32_t INPUT_SIZE = 32;

    tt::DataFormat grad_dfb_data_format = datatype_to_dataformat_converter(tensor_args.grad_tensor.dtype());
    uint32_t grad_single_tile_size = tt::tile_size(grad_dfb_data_format);

    uint32_t index_single_page_size =
        INPUT_SIZE * index_element_size_bytes;  // Only need 32 at most at a time, which is less than full page size

    tt::DataFormat mask_dfb_data_format = tt::DataFormat::UInt8;
    uint32_t mask_single_page_size = INPUT_SIZE * 1;  // UInt8 is 1 byte per element

    tt::DataFormat output_dfb_data_format = datatype_to_dataformat_converter(tensor_return_value.dtype());
    uint32_t output_single_tile_size = tt::tile_size(output_dfb_data_format);

    uint32_t embedding_dim = tensor_args.grad_tensor.padded_shape()[-1];
    uint32_t embedding_tiles = embedding_dim / TILE_WIDTH;

    uint32_t batch_size = tensor_args.index_tensor.padded_shape()[0];
    uint32_t seq_len_tiles = tensor_args.index_tensor.padded_shape()[-1] / TILE_WIDTH;
    uint32_t input_height_tiles = batch_size * seq_len_tiles;

    // Round up: the output is tile-padded, so a weight table whose row count is not a
    // multiple of TILE_HEIGHT still owns a full trailing tile row. Truncating here left
    // that tile row out of the reader's output zero-init loop, so it kept whatever was
    // in the freshly allocated DRAM and the accumulation added on top of garbage.
    uint32_t num_embeddings_tiles = tt::div_up(operation_attributes.num_embeddings, TILE_HEIGHT);

    // We split work based on the number of tiles in the embedding dimension
    auto grid_size = device->compute_with_storage_grid_size();
    auto [num_cores, all_cores, core_group_1, core_group_2, num_tiles_per_core_group_1, num_tiles_per_core_group_2] =
        tt::tt_metal::split_work_to_cores(grid_size, embedding_tiles);
    uint32_t max_tiles_per_core = std::max(num_tiles_per_core_group_1, num_tiles_per_core_group_2);

    log_debug(LogType::LogOp, "Embedding hidden size tiles: {}", embedding_tiles);
    log_debug(LogType::LogOp, "Num parallel cores: {}", num_cores);
    log_debug(LogType::LogOp, "Max hidden size tiles per core: {}", max_tiles_per_core);

    ////////////////////////////////////////////////////////////////////////////
    //                 Dataflow buffers
    ////////////////////////////////////////////////////////////////////////////

    const TensorParamName GRAD{"grad"};
    const TensorParamName INDEX{"index"};
    const TensorParamName OUTPUT{"output"};
    const DFBSpecName GRAD_DFB{"grad"};
    const DFBSpecName OUT_INTERMED_DFB{"out_intermed"};
    const DFBSpecName MASK_DFB{"mask"};
    const DFBSpecName CHUNK_COUNT_SCRATCH_DFB{"chunk_count_scratch"};
    const DFBSpecName OUT_DFB{"out"};
    const ScratchpadSpecName INDEX_SCRATCH{"index"};
    const KernelSpecName READER{"reader"};
    const KernelSpecName COMPUTE{"compute"};

    ProgramSpec spec;
    spec.name = "embedding_backward";

    spec.tensor_parameters.push_back(TensorParameter{.unique_id = GRAD, .spec = grad_mesh_tensor.tensor_spec()});
    spec.tensor_parameters.push_back(TensorParameter{.unique_id = INDEX, .spec = index_mesh_tensor.tensor_spec()});
    spec.tensor_parameters.push_back(TensorParameter{.unique_id = OUTPUT, .spec = out_mesh_tensor.tensor_spec()});

    // To read from grad tensor
    spec.dataflow_buffers.push_back(DataflowBufferSpec{
        .unique_id = GRAD_DFB,
        .entry_size = grad_single_tile_size,
        .num_entries = max_tiles_per_core,
        .data_format_metadata = grad_dfb_data_format,
    });

    // To store index values for a single tile (reader-only scratch)
    spec.scratchpads.push_back(ScratchpadSpec{
        .unique_id = INDEX_SCRATCH,
        .size_per_node = index_single_page_size,
    });

    // Double-buffer partial output so the next chunk can be read early.
    spec.dataflow_buffers.push_back(DataflowBufferSpec{
        .unique_id = OUT_INTERMED_DFB,
        .entry_size = output_single_tile_size,
        .num_entries = 2 * max_tiles_per_core,
        .data_format_metadata = output_dfb_data_format,
    });

    // To store mask values for a single tile
    spec.dataflow_buffers.push_back(DataflowBufferSpec{
        .unique_id = MASK_DFB,
        .entry_size = mask_single_page_size,
        .num_entries = 1,
        .data_format_metadata = mask_dfb_data_format,
    });

    // L1 scratch space to pass chunk_count from reader to UNPACK
    spec.dataflow_buffers.push_back(DataflowBufferSpec{
        .unique_id = CHUNK_COUNT_SCRATCH_DFB,
        .entry_size = 16,
        .num_entries = 1,
        // It holds an integer, so the format does not matter; a Float32 one would need an unpack mode.
        .data_format_metadata = tt::DataFormat::Float16_b,
    });

    // Double-buffer completed chunks to overlap compute and writeback.
    spec.dataflow_buffers.push_back(DataflowBufferSpec{
        .unique_id = OUT_DFB,
        .entry_size = output_single_tile_size,
        .num_entries = 2 * max_tiles_per_core,
        .data_format_metadata = output_dfb_data_format,
    });

    ////////////////////////////////////////////////////////////////////////////
    //                 Kernels
    ////////////////////////////////////////////////////////////////////////////

    // reader
    spec.kernels.push_back(KernelSpec{
        .unique_id = READER,
        .source = "ttnn/cpp/ttnn/operations/embedding_backward/device/kernels/dataflow/reader_embedding_backward.cpp",
        .dfb_bindings =
            {
                DFBBinding{
                    .dfb_spec_name = GRAD_DFB,
                    .accessor_name = "grad",
                    .endpoint_type = DFBEndpointType::PRODUCER,
                },
                DFBBinding{
                    .dfb_spec_name = OUT_INTERMED_DFB,
                    .accessor_name = "out_intermed",
                    .endpoint_type = DFBEndpointType::PRODUCER,
                },
                DFBBinding{
                    .dfb_spec_name = MASK_DFB,
                    .accessor_name = "mask",
                    .endpoint_type = DFBEndpointType::PRODUCER,
                },
                // Sync-free: the reader writes chunk_count, compute reads it after the grad DFB handshake.
                DFBBinding{
                    .dfb_spec_name = CHUNK_COUNT_SCRATCH_DFB,
                    .accessor_name = "chunk_count_scratch",
                    .endpoint_type = DFBEndpointType::PRODUCER,
                },
                DFBBinding{
                    .dfb_spec_name = OUT_DFB,
                    .accessor_name = "out",
                    .endpoint_type = DFBEndpointType::CONSUMER,
                },
            },
        .scratchpad_bindings =
            {
                ScratchpadBinding{.scratchpad_spec_name = INDEX_SCRATCH, .accessor_name = "index"},
            },
        .tensor_bindings =
            {
                TensorBinding{.tensor_parameter_name = GRAD, .accessor_name = "grad"},
                TensorBinding{.tensor_parameter_name = INDEX, .accessor_name = "index"},
                TensorBinding{.tensor_parameter_name = OUTPUT, .accessor_name = "output"},
            },
        .compile_time_args =
            {
                {"max_tiles_per_core", max_tiles_per_core},
                {"batch_size", batch_size},
                {"seq_len_tiles", seq_len_tiles},
                {"num_embeddings", num_embeddings_tiles},
                {"is_index_bfloat16", static_cast<uint32_t>(tensor_args.index_tensor.dtype() == DataType::BFLOAT16)},
            },
        .runtime_arg_schema = {.runtime_arg_names = {"tiles_per_hidden", "hidden_offset", "tiles_per_core"}},
        .hw_config = ttnn::create_reader_datamovement_config(),
    });

    const bool fp32_accumulate = tensor_return_value.dtype() == DataType::FLOAT32;
    ComputeHardwareConfig compute_config{.enable_32_bit_dest = fp32_accumulate};
    if (fp32_accumulate) {
        // Unpack partial sums directly to DEST to preserve all FP32 bits.
        compute_config.unpack_modes.emplace(OUT_INTERMED_DFB, UnpackMode::UnpackToDest);
        if (tensor_args.grad_tensor.dtype() == DataType::FLOAT32) {
            compute_config.unpack_modes.emplace(GRAD_DFB, UnpackMode::UnpackToDest);
        }
    }

    spec.kernels.push_back(KernelSpec{
        .unique_id = COMPUTE,
        .source = "ttnn/cpp/ttnn/operations/embedding_backward/device/kernels/compute/embedding_backward.cpp",
        .compiler_options =
            {
                .defines = fp32_accumulate ? KernelSpec::CompilerOptions::Defines{{"FP32_ACCUMULATE", "1"}}
                                           : KernelSpec::CompilerOptions::Defines{},
                .opt_level = KernelBuildOptLevel::O3,
            },
        .dfb_bindings =
            {
                DFBBinding{
                    .dfb_spec_name = GRAD_DFB,
                    .accessor_name = "grad",
                    .endpoint_type = DFBEndpointType::CONSUMER,
                },
                DFBBinding{
                    .dfb_spec_name = OUT_INTERMED_DFB,
                    .accessor_name = "out_intermed",
                    .endpoint_type = DFBEndpointType::CONSUMER,
                },
                DFBBinding{
                    .dfb_spec_name = MASK_DFB,
                    .accessor_name = "mask",
                    .endpoint_type = DFBEndpointType::CONSUMER,
                },
                DFBBinding{
                    .dfb_spec_name = CHUNK_COUNT_SCRATCH_DFB,
                    .accessor_name = "chunk_count_scratch",
                    .endpoint_type = DFBEndpointType::CONSUMER,
                },
                DFBBinding{
                    .dfb_spec_name = OUT_DFB,
                    .accessor_name = "out",
                    .endpoint_type = DFBEndpointType::PRODUCER,
                },
            },
        .compile_time_args =
            {
                {"max_tiles_per_core", max_tiles_per_core},
                {"input_height", input_height_tiles},
            },
        .runtime_arg_schema = {.runtime_arg_names = {"tiles_per_core"}},
        .hw_config = std::move(compute_config),
    });

    spec.work_units.push_back(WorkUnitSpec{.name = "main", .kernels = {READER, COMPUTE}, .target_nodes = all_cores});

    ////////////////////////////////////////////////////////////////////////////
    //                 Run-time arguments
    ////////////////////////////////////////////////////////////////////////////

    ProgramRunArgs run_args;
    KernelRunArgs reader_ra{.kernel = READER};
    KernelRunArgs compute_ra{.kernel = COMPUTE};

    auto cores = corerange_to_cores(all_cores);
    uint32_t offset = 0;
    for (auto core : cores) {
        uint32_t tiles_this_core = 0;
        if (core_group_1.contains(core)) {
            tiles_this_core = num_tiles_per_core_group_1;
        } else {
            tiles_this_core = num_tiles_per_core_group_2;
        }
        AddRuntimeArgsForNode(
            reader_ra.runtime_arg_values,
            core,
            {{"tiles_per_hidden", embedding_tiles}, {"hidden_offset", offset}, {"tiles_per_core", tiles_this_core}});
        AddRuntimeArgsForNode(compute_ra.runtime_arg_values, core, {{"tiles_per_core", tiles_this_core}});

        offset += tiles_this_core;
    }

    run_args.kernel_run_args.push_back(std::move(reader_ra));
    run_args.kernel_run_args.push_back(std::move(compute_ra));

    run_args.tensor_args.emplace(GRAD, TensorArgument{grad_mesh_tensor});
    run_args.tensor_args.emplace(INDEX, TensorArgument{index_mesh_tensor});
    run_args.tensor_args.emplace(OUTPUT, TensorArgument{out_mesh_tensor});

    return ttnn::device_operation::ProgramArtifacts{.spec = std::move(spec), .run_params = std::move(run_args)};
}

}  // namespace ttnn::prim
