// SPDX-FileCopyrightText: © 2024 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#include "prefix_scan_program_factory.hpp"

#include "ttnn/tensor/tensor.hpp"
#include <tt-metalium/data_formats/tile_constants.hpp>
#include <tt-metalium/utils/math.hpp>
#include <tt-metalium/workload/run_args/program_run_args.hpp>
#include <tt-metalium/workload/specification/program_spec.hpp>

#include "ttnn/operations/core/data_movement_kernel/datamovement_kernel_config.hpp"

using namespace tt::tt_metal;

namespace ttnn::experimental::prim {

using namespace tt::constants;

ttnn::device_operation::ProgramArtifacts PrefixScanProgramFactory::create_program_artifacts(
    const PrefixScanParams& operation_attributes, const PrefixScanInputs& tensor_args, Tensor& tensor_return_value) {
    const auto& a = tensor_args.a;
    const auto& bx = tensor_args.bx;
    const auto& h_prev = tensor_args.h_prev;
    auto& output = tensor_return_value;

    TT_FATAL(a.is_allocated(), "Input a buffer should be allocated on device");
    TT_FATAL(bx.is_allocated(), "Input bx buffer should be allocated on device");
    TT_FATAL(h_prev.is_allocated(), "Input h_prev buffer should be allocated on device");
    TT_FATAL(output.is_allocated(), "Output buffer should be allocated on device");

    const auto& a_tensor = a.mesh_tensor();
    const auto& bx_tensor = bx.mesh_tensor();
    const auto& h_prev_tensor = h_prev.mesh_tensor();
    const auto& output_tensor = output.mesh_tensor();

    const tt::DataFormat input_format = tt::tt_metal::datatype_to_dataformat_converter(a.dtype());
    const uint32_t input_tile_size = tt::tile_size(input_format);

    const tt::DataFormat intermediary_format = tt::DataFormat::Float16_b;
    const uint32_t intermediary_row_size = tt::datum_size(intermediary_format) * TILE_WIDTH;
    const uint32_t intermediary_tile_size = tt::tile_size(intermediary_format);

    const auto all_cores = a.shard_spec()->grid;

    const uint32_t sharded_sequence_length = a.shard_spec()->shape[0];
    const uint32_t sharded_hidden_state_length = a.shard_spec()->shape[1];

    const uint32_t total_tiles_per_row = sharded_hidden_state_length / TILE_HEIGHT;
    const uint32_t total_tiles_per_col = sharded_sequence_length / TILE_HEIGHT;
    const uint32_t total_tiles = total_tiles_per_row * total_tiles_per_col;

    // One chunk is a row of 32 tiles where an untilize call will move each row into a separate tile
    constexpr uint32_t num_tiles_in_chunk = 32;
    const uint32_t num_chunks_per_row = tt::div_up(total_tiles_per_row, num_tiles_in_chunk);
    const uint32_t num_tiles_in_row_to_tile_dfb = 32;  // Tilizing 32 tiles will pack tensor rows into separate tiles
    const bool partial_row = (total_tiles_per_row % num_tiles_in_chunk) != 0;

    const KernelSpecName READER{"prefix_scan_reader"};
    const KernelSpecName WRITER{"prefix_scan_writer"};
    const KernelSpecName COMPUTE{"prefix_scan_compute"};

    const DFBSpecName STAGING{"staging"};
    const DFBSpecName A_TILIZE_IN{"a_tilize_in"};
    const DFBSpecName BX_TILIZE_IN{"bx_tilize_in"};
    const DFBSpecName TILIZE_OUT{"tilize_out"};
    const DFBSpecName H_PREV_DFB{"h_prev"};
    const DFBSpecName AH{"ah"};
    const DFBSpecName H{"h"};
    const DFBSpecName H_ACC{"h_acc"};
    const DFBSpecName H_FINAL{"h_final"};
    const DFBSpecName H_IN{"h_in"};
    const DFBSpecName TILIZE_SCRATCH{"tilize_scratch"};
    const DFBSpecName OUT{"out"};

    const TensorParamName A{"prefix_scan_a"};
    const TensorParamName BX{"prefix_scan_bx"};
    const TensorParamName H_PREV{"prefix_scan_h_prev"};
    const TensorParamName OUTPUT{"prefix_scan_output"};

    // Staging DFB shared between the a and bx inputs. The untilize operation always reads 32 tiles; when
    // total_tiles_per_row is not a multiple of 32 the last chunk of a shard is shorter, so the reader copies
    // each chunk into this 32-tile DFB and zero-pads it, keeping the untilize reads in bounds.
    Group<DataflowBufferSpec> dataflow_buffers = {
        DataflowBufferSpec{
            .unique_id = STAGING,
            .entry_size = input_tile_size,
            .num_entries = num_tiles_in_chunk,
            .data_format_metadata = input_format,
        },
        DataflowBufferSpec{
            .unique_id = A_TILIZE_IN,
            .entry_size = intermediary_tile_size,
            .num_entries = num_tiles_in_row_to_tile_dfb,
            .data_format_metadata = intermediary_format,
        },
        DataflowBufferSpec{
            .unique_id = BX_TILIZE_IN,
            .entry_size = intermediary_tile_size,
            .num_entries = num_tiles_in_row_to_tile_dfb,
            .data_format_metadata = intermediary_format,
        },
        DataflowBufferSpec{
            .unique_id = TILIZE_OUT,
            .entry_size = intermediary_tile_size,
            .num_entries = num_tiles_in_row_to_tile_dfb,
            .data_format_metadata = intermediary_format,
        },
        DataflowBufferSpec{
            .unique_id = H_PREV_DFB,
            .entry_size = intermediary_tile_size,
            .num_entries = 2,
            .data_format_metadata = intermediary_format,
        },
        DataflowBufferSpec{
            .unique_id = AH,
            .entry_size = intermediary_tile_size,
            .num_entries = 2,
            .data_format_metadata = intermediary_format,
        },
        DataflowBufferSpec{
            .unique_id = H,
            .entry_size = intermediary_tile_size,
            .num_entries = 2,
            .data_format_metadata = intermediary_format,
        },
        // h_final is h_acc's memory: after the last row, compute pops h_acc and pushes the same entries on h_final,
        // so the writer receives the final hidden state without a copy.
        DataflowBufferSpec{
            .unique_id = H_ACC,
            .entry_size = intermediary_tile_size,
            .num_entries = num_chunks_per_row,
            .data_format_metadata = intermediary_format,
            .advanced_options = {.alias_with = {H_FINAL}},
        },
        DataflowBufferSpec{
            .unique_id = H_FINAL,
            .entry_size = intermediary_tile_size,
            .num_entries = num_chunks_per_row,
            .data_format_metadata = intermediary_format,
            .advanced_options = {.alias_with = {H_ACC}},
        },
    };
    // Staging DFB for h_prev, one tile per chunk: the unpacker reads whole tiles, which would read past the end of an
    // h_prev shard near the L1 limit.
    dataflow_buffers.push_back(DataflowBufferSpec{
        .unique_id = H_IN,
        .entry_size = intermediary_tile_size,
        .num_entries = num_chunks_per_row,
        .data_format_metadata = intermediary_format,
    });
    // Tail chunk is shorter than 32 tiles; tilize still writes 32.
    if (partial_row) {
        dataflow_buffers.push_back(DataflowBufferSpec{
            .unique_id = TILIZE_SCRATCH,
            .entry_size = input_tile_size,
            .num_entries = num_tiles_in_chunk,
            .data_format_metadata = input_format,
        });
    }
    dataflow_buffers.push_back(DataflowBufferSpec{
        .unique_id = OUT,
        .entry_size = input_tile_size,
        .num_entries = total_tiles,
        .data_format_metadata = input_format,
        .borrowed_from = OUTPUT,
    });

    KernelSpec reader{
        .unique_id = READER,
        .source = "ttnn/cpp/ttnn/operations/experimental/ssm/prefix_scan/device/kernels/reader_ssm_prefix_scan.cpp",
        .dfb_bindings =
            {
                DFBBinding{
                    .dfb_spec_name = STAGING,
                    .accessor_name = "staging",
                    .endpoint_type = DFBEndpointType::PRODUCER,
                },
                DFBBinding{
                    .dfb_spec_name = H_IN,
                    .accessor_name = "h_in",
                    .endpoint_type = DFBEndpointType::PRODUCER,
                },
            },
        .tensor_bindings =
            {
                TensorBinding{.tensor_parameter_name = A, .accessor_name = "a"},
                TensorBinding{.tensor_parameter_name = BX, .accessor_name = "bx"},
                TensorBinding{.tensor_parameter_name = H_PREV, .accessor_name = "h_prev"},
            },
        .compile_time_args = {{"input_tile_size", input_tile_size}, {"h_page_size", intermediary_row_size}},
        .runtime_arg_schema = {.runtime_arg_names = {"total_tiles_per_row", "total_tiles_per_col"}},
        .hw_config = ttnn::create_reader_datamovement_config(),
    };

    KernelSpec writer{
        .unique_id = WRITER,
        .source = "ttnn/cpp/ttnn/operations/experimental/ssm/prefix_scan/device/kernels/writer_ssm_prefix_scan.cpp",
        .dfb_bindings =
            {
                DFBBinding{
                    .dfb_spec_name = OUT,
                    .accessor_name = "out",
                    .endpoint_type = DFBEndpointType::CONSUMER,
                },
                DFBBinding{
                    .dfb_spec_name = H_FINAL,
                    .accessor_name = "h_final",
                    .endpoint_type = DFBEndpointType::CONSUMER,
                },
            },
        .tensor_bindings = {TensorBinding{.tensor_parameter_name = H_PREV, .accessor_name = "h_prev"}},
        .runtime_arg_schema = {.runtime_arg_names = {"num_tiles_per_core", "hidden_state_len", "num_chunks_per_row"}},
        .hw_config = ttnn::create_writer_datamovement_config(),
    };

    Group<DFBBinding> compute_dfb_bindings = {
        DFBBinding{.dfb_spec_name = STAGING, .accessor_name = "staging", .endpoint_type = DFBEndpointType::CONSUMER},
        DFBBinding{.dfb_spec_name = H_IN, .accessor_name = "h_in", .endpoint_type = DFBEndpointType::CONSUMER},
        DFBBinding{
            .dfb_spec_name = A_TILIZE_IN, .accessor_name = "a_tilize_in", .endpoint_type = DFBEndpointType::PRODUCER},
        DFBBinding{
            .dfb_spec_name = A_TILIZE_IN, .accessor_name = "a_tilize_in", .endpoint_type = DFBEndpointType::CONSUMER},
        DFBBinding{
            .dfb_spec_name = BX_TILIZE_IN, .accessor_name = "bx_tilize_in", .endpoint_type = DFBEndpointType::PRODUCER},
        DFBBinding{
            .dfb_spec_name = BX_TILIZE_IN, .accessor_name = "bx_tilize_in", .endpoint_type = DFBEndpointType::CONSUMER},
        DFBBinding{
            .dfb_spec_name = TILIZE_OUT, .accessor_name = "tilize_out", .endpoint_type = DFBEndpointType::PRODUCER},
        DFBBinding{
            .dfb_spec_name = TILIZE_OUT, .accessor_name = "tilize_out", .endpoint_type = DFBEndpointType::CONSUMER},
        DFBBinding{.dfb_spec_name = H_PREV_DFB, .accessor_name = "h_prev", .endpoint_type = DFBEndpointType::PRODUCER},
        DFBBinding{.dfb_spec_name = H_PREV_DFB, .accessor_name = "h_prev", .endpoint_type = DFBEndpointType::CONSUMER},
        DFBBinding{.dfb_spec_name = AH, .accessor_name = "ah", .endpoint_type = DFBEndpointType::PRODUCER},
        DFBBinding{.dfb_spec_name = AH, .accessor_name = "ah", .endpoint_type = DFBEndpointType::CONSUMER},
        DFBBinding{.dfb_spec_name = H, .accessor_name = "h", .endpoint_type = DFBEndpointType::PRODUCER},
        DFBBinding{.dfb_spec_name = H, .accessor_name = "h", .endpoint_type = DFBEndpointType::CONSUMER},
        DFBBinding{.dfb_spec_name = H_ACC, .accessor_name = "h_acc", .endpoint_type = DFBEndpointType::PRODUCER},
        DFBBinding{.dfb_spec_name = H_ACC, .accessor_name = "h_acc", .endpoint_type = DFBEndpointType::CONSUMER},
        DFBBinding{.dfb_spec_name = H_FINAL, .accessor_name = "h_final", .endpoint_type = DFBEndpointType::PRODUCER},
        DFBBinding{.dfb_spec_name = OUT, .accessor_name = "out", .endpoint_type = DFBEndpointType::PRODUCER},
    };
    if (partial_row) {
        compute_dfb_bindings.push_back(DFBBinding{
            .dfb_spec_name = TILIZE_SCRATCH,
            .accessor_name = "tilize_scratch",
            .endpoint_type = DFBEndpointType::PRODUCER});
        compute_dfb_bindings.push_back(DFBBinding{
            .dfb_spec_name = TILIZE_SCRATCH,
            .accessor_name = "tilize_scratch",
            .endpoint_type = DFBEndpointType::CONSUMER});
    }

    KernelSpec::CompilerOptions::Defines compute_defines;
    if (partial_row) {
        compute_defines["PARTIAL_ROW"] = "1";
    }

    KernelSpec compute{
        .unique_id = COMPUTE,
        .source = "ttnn/cpp/ttnn/operations/experimental/ssm/prefix_scan/device/kernels/ssm_prefix_scan.cpp",
        .compiler_options = {.defines = std::move(compute_defines), .opt_level = KernelBuildOptLevel::O3},
        .dfb_bindings = std::move(compute_dfb_bindings),
        .runtime_arg_schema =
            {.runtime_arg_names = {"total_tiles", "total_tiles_per_row", "total_tiles_per_col", "num_chunks_per_row"}},
        .hw_config =
            ComputeHardwareConfig{
                .fpu_math_fidelity = operation_attributes.math_fidelity,
                .sfpu_precision_mode = Precision::Precise,
                .enable_32_bit_dest = false,
            },
    };

    ProgramSpec spec{
        .name = "prefix_scan",
        .kernels = {reader, writer, compute},
        .dataflow_buffers = std::move(dataflow_buffers),
        .tensor_parameters =
            {
                TensorParameter{.unique_id = A, .spec = a_tensor.tensor_spec()},
                TensorParameter{.unique_id = BX, .spec = bx_tensor.tensor_spec()},
                TensorParameter{.unique_id = H_PREV, .spec = h_prev_tensor.tensor_spec()},
                TensorParameter{.unique_id = OUTPUT, .spec = output_tensor.tensor_spec()},
            },
        .work_units = {WorkUnitSpec{.name = "main", .kernels = {READER, WRITER, COMPUTE}, .target_nodes = all_cores}},
    };

    KernelRunArgs reader_run_args{.kernel = READER};
    KernelRunArgs writer_run_args{.kernel = WRITER};
    KernelRunArgs compute_run_args{.kernel = COMPUTE};

    for (const auto& core : corerange_to_cores(all_cores, std::nullopt, /*row_wise=*/true)) {
        AddRuntimeArgsForNode(
            reader_run_args.runtime_arg_values,
            core,
            {{"total_tiles_per_row", total_tiles_per_row}, {"total_tiles_per_col", total_tiles_per_col}});

        AddRuntimeArgsForNode(
            writer_run_args.runtime_arg_values,
            core,
            {{"num_tiles_per_core", total_tiles},
             {"hidden_state_len", sharded_hidden_state_length},
             {"num_chunks_per_row", num_chunks_per_row}});

        AddRuntimeArgsForNode(
            compute_run_args.runtime_arg_values,
            core,
            {{"total_tiles", total_tiles},
             {"total_tiles_per_row", total_tiles_per_row},
             {"total_tiles_per_col", total_tiles_per_col},
             {"num_chunks_per_row", num_chunks_per_row}});
    }

    ProgramRunArgs run_args{
        .kernel_run_args = {reader_run_args, writer_run_args, compute_run_args},
        .tensor_args =
            {
                {A, a_tensor},
                {BX, bx_tensor},
                {H_PREV, h_prev_tensor},
                {OUTPUT, output_tensor},
            },
    };

    return ttnn::device_operation::ProgramArtifacts{.spec = std::move(spec), .run_params = std::move(run_args)};
}

}  // namespace ttnn::experimental::prim
