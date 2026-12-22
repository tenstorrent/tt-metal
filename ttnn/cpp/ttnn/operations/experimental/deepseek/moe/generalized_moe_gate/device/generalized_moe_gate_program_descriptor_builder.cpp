// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#include "generalized_moe_gate_program_descriptor_builder.hpp"

#include <bit>

#include <tt-metalium/data_formats/data_format.hpp>
#include <tt-metalium/memory/buffer/buffer.hpp>
#include <tt-metalium/memory/tensor/tensor_types.hpp>
#include <tt-metalium/workload/run_args/program_run_args.hpp>
#include <tt-metalium/workload/specification/program_spec.hpp>

#include "ttnn/operations/core/data_movement_kernel/datamovement_kernel_config.hpp"

namespace ttnn::operations::experimental::deepseek::moe::generalized_moe_gate {

namespace {

constexpr const char* kGeneralizedMoeGateKernelPath =
    "ttnn/cpp/ttnn/operations/experimental/deepseek/moe/generalized_moe_gate/device/kernels/"
    "generalized_moe_gate_kernel.cpp";

// The one unified kernel source, built once per RISC.
const tt::tt_metal::KernelSpecName kReaderKernel{"reader"};
const tt::tt_metal::KernelSpecName kWriterKernel{"writer"};
const tt::tt_metal::KernelSpecName kComputeKernel{"compute"};

// Tensor-backed dataflow buffers, one per io tensor.
const tt::tt_metal::DFBSpecName kInputDfb{"input"};
const tt::tt_metal::DFBSpecName kBiasDfb{"bias"};
const tt::tt_metal::DFBSpecName kOutputDfb{"output"};
const tt::tt_metal::DFBSpecName kInputIndicesDfb{"input_indices"};
const tt::tt_metal::DFBSpecName kOutputIndicesDfb{"output_indices"};
// Multi-block combine: the per-block runs stashed in L1 (scores/bias bf16, idx uint16), then the tilize scratch
// that converts a row-major run back to tiles (bf16 for scores + bias, uint16 for the bit-preserved idx).
const tt::tt_metal::DFBSpecName kRunScoresDfb{"run_scores"};
const tt::tt_metal::DFBSpecName kRunIdxDfb{"run_idx"};
const tt::tt_metal::DFBSpecName kRunBiasDfb{"run_bias"};
const tt::tt_metal::DFBSpecName kTilizeDfb{"tilize"};
const tt::tt_metal::DFBSpecName kTilizeIdxDfb{"tilize_idx"};

uint32_t float_bits_u32(float value) {
    static_assert(sizeof(float) == sizeof(uint32_t), "float must be 32 bits to pack into a compile-time arg");
    return std::bit_cast<uint32_t>(value);
}

// A dataflow buffer on the tensor's own sharded L1 memory: the whole per-core shard, split into tile-sized
// entries (or a single entry when the tile size does not divide the shard).
tt::tt_metal::DataflowBufferSpec make_tensor_backed_dfb(
    const tt::tt_metal::DFBSpecName& dfb_name,
    const tt::tt_metal::TensorParamName& tensor_name,
    const ttnn::Tensor& tensor) {
    const auto& spec = tensor.tensor_spec();
    const auto& tile = spec.tile();
    const auto data_format = tt::tt_metal::datatype_to_dataformat_converter(spec.data_type());
    const uint32_t tile_size = tile.get_tile_size(data_format);
    const uint32_t shard_size = tensor.buffer()->aligned_size_per_bank();
    const uint32_t entry_size = (shard_size % tile_size == 0) ? tile_size : shard_size;
    return tt::tt_metal::DataflowBufferSpec{
        .unique_id = dfb_name,
        .entry_size = entry_size,
        .num_entries = shard_size / entry_size,
        .data_format_metadata = data_format,
        .tile_format_metadata = tile,
        .borrowed_from = tensor_name,
    };
}

// An intermediate L1 dataflow buffer of num_tiles tiles in fmt_tensor's format.
tt::tt_metal::DataflowBufferSpec make_intermediate_dfb(
    const tt::tt_metal::DFBSpecName& dfb_name, const ttnn::Tensor& fmt_tensor, uint32_t num_tiles) {
    const auto& spec = fmt_tensor.tensor_spec();
    const auto& tile = spec.tile();
    const auto data_format = tt::tt_metal::datatype_to_dataformat_converter(spec.data_type());
    return tt::tt_metal::DataflowBufferSpec{
        .unique_id = dfb_name,
        .entry_size = tile.get_tile_size(data_format),
        .num_entries = num_tiles,
        .data_format_metadata = data_format,
        .tile_format_metadata = tile,
    };
}

tt::tt_metal::DFBBinding dfb_binding(
    const tt::tt_metal::DFBSpecName& dfb_name, const char* accessor_name, tt::tt_metal::DFBEndpointType endpoint) {
    return tt::tt_metal::DFBBinding{
        .dfb_spec_name = dfb_name, .accessor_name = accessor_name, .endpoint_type = endpoint};
}

}  // namespace

ttnn::device_operation::ProgramArtifacts build_moe_gate_program_artifacts(
    const tensor_args_t& tensor_args, const operation_attributes_t& operation_attrs) {
    using namespace tt::tt_metal;
    constexpr auto PRODUCER = DFBEndpointType::PRODUCER;
    constexpr auto CONSUMER = DFBEndpointType::CONSUMER;

    const auto& input_tensor = tensor_args.input_tensor;
    const auto& bias_tensor = tensor_args.bias_tensor;
    const auto& input_indices_tensor = tensor_args.input_indices_tensor;
    const auto& output_tensor = tensor_args.output_tensor;
    const auto& output_indices_tensor = tensor_args.output_indices_tensor;

    // Inputs are already validated in validate_on_program_cache_miss (dtypes, sharding, shard shapes/grids/
    // orientations, tiles, num_blocks bounds, grouped -> single-block), which the framework runs before this builder.
    const auto& input_shard = input_tensor.shard_spec().value();
    const CoreRangeSet& all_cores = input_shard.grid;

    // num_blocks = how many 32x32 tiles per input shard (one 256-expert block per tile). 256->1, 512->2.
    const uint32_t input_shard_height_tiles = input_shard.shape[0] / 32;
    const uint32_t input_shard_width_tiles = input_shard.shape[1] / 32;
    const uint32_t num_blocks = input_shard_height_tiles * input_shard_width_tiles;

    ProgramSpec spec{.name = "generalized_moe_gate"};

    spec.tensor_parameters = {
        TensorParameter{.unique_id = kInputTensor, .spec = input_tensor.tensor_spec()},
        TensorParameter{.unique_id = kBiasTensor, .spec = bias_tensor.tensor_spec()},
        TensorParameter{.unique_id = kOutputTensor, .spec = output_tensor.tensor_spec()},
        TensorParameter{.unique_id = kInputIndicesTensor, .spec = input_indices_tensor.tensor_spec()},
        TensorParameter{.unique_id = kOutputIndicesTensor, .spec = output_indices_tensor.tensor_spec()},
    };

    // Declaration order is load-bearing: a dataflow buffer takes the lowest DFB id not used by the buffers declared
    // before it, so the buffers get ids 0-9 in this order, the legacy CB ids. deepseek_compute_kernel_init configures
    // unpack and pack from id 0 directly, which must be the input buffer.
    spec.dataflow_buffers = {
        make_tensor_backed_dfb(kInputDfb, kInputTensor, input_tensor),
        make_tensor_backed_dfb(kBiasDfb, kBiasTensor, bias_tensor),
        make_tensor_backed_dfb(kOutputDfb, kOutputTensor, output_tensor),
        make_tensor_backed_dfb(kInputIndicesDfb, kInputIndicesTensor, input_indices_tensor),
        make_tensor_backed_dfb(kOutputIndicesDfb, kOutputIndicesTensor, output_indices_tensor),
        make_intermediate_dfb(kRunScoresDfb, input_tensor, num_blocks),
        make_intermediate_dfb(kRunIdxDfb, input_indices_tensor, num_blocks),
        make_intermediate_dfb(kRunBiasDfb, input_tensor, num_blocks),
        // The combine tilizes score and bias of every block before the merge: 2 bf16 tiles per block.
        make_intermediate_dfb(kTilizeDfb, input_tensor, 2 * num_blocks),
        make_intermediate_dfb(kTilizeIdxDfb, input_indices_tensor, num_blocks),
    };

    // Reader: makes the resident input, bias and input-index shards available to compute. The unified kernel
    // source tells its two data-movement roles apart by MOE_GATE_READER / MOE_GATE_WRITER, which hold on any arch.
    spec.kernels.push_back(KernelSpec{
        .unique_id = kReaderKernel,
        .source = kGeneralizedMoeGateKernelPath,
        .compiler_options = {.defines = {{"MOE_GATE_READER", "1"}}},
        .dfb_bindings =
            {
                dfb_binding(kInputDfb, "moe_gate_input", PRODUCER),
                dfb_binding(kBiasDfb, "moe_gate_bias", PRODUCER),
                dfb_binding(kInputIndicesDfb, "moe_gate_input_indices", PRODUCER),
            },
        .compile_time_args = {{"moe_gate_num_blocks", num_blocks}, {"moe_gate_is_active_core", 1}},
        .hw_config = ttnn::create_reader_datamovement_config(),
    });

    // Writer: waits for the scores and indices compute packs into the resident output shards.
    spec.kernels.push_back(KernelSpec{
        .unique_id = kWriterKernel,
        .source = kGeneralizedMoeGateKernelPath,
        .compiler_options = {.defines = {{"MOE_GATE_WRITER", "1"}}},
        .dfb_bindings =
            {
                dfb_binding(kOutputDfb, "moe_gate_output", CONSUMER),
                dfb_binding(kOutputIndicesDfb, "moe_gate_output_indices", CONSUMER),
            },
        .compile_time_args = {{"moe_gate_is_active_core", 1}},
        .hw_config = ttnn::create_writer_datamovement_config(),
    });

    // Compute: the gate itself; it produces and consumes the multi-block stash and tilize scratch.
    spec.kernels.push_back(KernelSpec{
        .unique_id = kComputeKernel,
        .source = kGeneralizedMoeGateKernelPath,
        // A compute kernel built with no explicit level ran at O3 before Metal 2.0; a KernelSpec defaults to O2.
        .compiler_options = {.opt_level = KernelBuildOptLevel::O3},
        .dfb_bindings =
            {
                dfb_binding(kInputDfb, "moe_gate_input", CONSUMER),
                dfb_binding(kBiasDfb, "moe_gate_bias", CONSUMER),
                dfb_binding(kInputIndicesDfb, "moe_gate_input_indices", CONSUMER),
                dfb_binding(kOutputDfb, "moe_gate_output", PRODUCER),
                dfb_binding(kOutputIndicesDfb, "moe_gate_output_indices", PRODUCER),
                dfb_binding(kRunScoresDfb, "moe_gate_run_scores", PRODUCER),
                dfb_binding(kRunScoresDfb, "moe_gate_run_scores", CONSUMER),
                dfb_binding(kRunIdxDfb, "moe_gate_run_idx", PRODUCER),
                dfb_binding(kRunIdxDfb, "moe_gate_run_idx", CONSUMER),
                dfb_binding(kRunBiasDfb, "moe_gate_run_bias", PRODUCER),
                dfb_binding(kRunBiasDfb, "moe_gate_run_bias", CONSUMER),
                dfb_binding(kTilizeDfb, "moe_gate_tilize", PRODUCER),
                dfb_binding(kTilizeDfb, "moe_gate_tilize", CONSUMER),
                dfb_binding(kTilizeIdxDfb, "moe_gate_tilize_idx", PRODUCER),
                dfb_binding(kTilizeIdxDfb, "moe_gate_tilize_idx", CONSUMER),
            },
        .compile_time_args =
            {
                {"moe_gate_eps", float_bits_u32(operation_attrs.eps)},
                {"moe_gate_scaling_factor", float_bits_u32(operation_attrs.scaling_factor)},
                {"moe_gate_enable_sigmoid", operation_attrs.enable_sigmoid ? 1u : 0u},
                {"moe_gate_topk", operation_attrs.topk},
                {"moe_gate_softmax", operation_attrs.output_softmax ? 1u : 0u},
                {"moe_gate_ungrouped_top8", operation_attrs.grouped ? 0u : 1u},
                {"moe_gate_num_blocks", num_blocks},
                {"moe_gate_is_active_core", 1},
            },
        // Full DEST sync (single 16-tile bank; no double-buffer bank alternation across tile_regs_acquire):
        // the multi-block combine parks block0's run in DEST and reads it back in block1's separate acquire.
        .hw_config =
            ComputeHardwareConfig{
                .fpu_math_fidelity = MathFidelity::HiFi4,
                .sfpu_precision_mode = Precision::Precise,
                .enable_32_bit_dest = false,
                .double_buffer_dest = false,
            },
    });

    spec.work_units.push_back(WorkUnitSpec{
        .name = "main",
        .kernels = {kReaderKernel, kWriterKernel, kComputeKernel},
        .target_nodes = all_cores,
    });

    ProgramRunArgs run_args;
    run_args.tensor_args.emplace(kInputTensor, input_tensor.mesh_tensor());
    run_args.tensor_args.emplace(kBiasTensor, bias_tensor.mesh_tensor());
    run_args.tensor_args.emplace(kOutputTensor, output_tensor.mesh_tensor());
    run_args.tensor_args.emplace(kInputIndicesTensor, input_indices_tensor.mesh_tensor());
    run_args.tensor_args.emplace(kOutputIndicesTensor, output_indices_tensor.mesh_tensor());

    return ttnn::device_operation::ProgramArtifacts{.spec = std::move(spec), .run_params = std::move(run_args)};
}

}  // namespace ttnn::operations::experimental::deepseek::moe::generalized_moe_gate
