// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#include "isin_sfpu_program_factory.hpp"

#include "../isin_common.hpp"

#include <tt-metalium/memory/buffer/buffer.hpp>
#include <tt-metalium/utils/math.hpp>
#include <tt-metalium/utils/work_split.hpp>
#include <tt_stl/assert.hpp>

#include "ttnn/operations/core/data_movement_kernel/datamovement_kernel_config.hpp"

#include <algorithm>

namespace ttnn::experimental::prim {

using namespace tt::tt_metal;

ttnn::device_operation::ProgramArtifacts IsInSfpuProgramFactory::create_program_artifacts(
    const IsinParams& args, const IsinInputs& tensor_args, Tensor& output_tensor) {
    const KernelSpecName READER{"reader"};
    const KernelSpecName COMPUTE{"compute"};
    const KernelSpecName WRITER{"writer"};
    const DFBSpecName KEYS_DFB{"keys"};
    const DFBSpecName TEST_KEYS_DFB{"test_keys"};
    const DFBSpecName OUTPUT_DFB{"output"};
    const ScratchpadSpecName RAW_SP{"raw"};
    const TensorParamName ELEMENTS{"elements"};
    const TensorParamName TEST_ELEMENTS{"test_elements"};
    const TensorParamName OUTPUT{"output"};

    const auto& elements_tensor = tensor_args.elements_tensor;
    const auto& test_elements_tensor = tensor_args.test_elements_tensor;
    TT_FATAL(elements_tensor.buffer() != nullptr, "Elements tensor's buffer is null");
    TT_FATAL(test_elements_tensor.buffer() != nullptr, "Test elements tensor's buffer is null");
    TT_FATAL(output_tensor.buffer() != nullptr, "Output tensor's buffer is null");

    const uint32_t elements_datum_size = elements_tensor.element_size();
    const uint32_t output_datum_size = output_tensor.element_size();
    const auto input_data_format = datatype_to_dataformat_converter(elements_tensor.dtype());

    auto* device = elements_tensor.device();
    const auto compute_with_storage_grid_size = device->compute_with_storage_grid_size();

    constexpr uint32_t tile_size = 1024;
    constexpr uint32_t test_piece_size = 1024;
    constexpr uint32_t key_page_bytes = tile_size * sizeof(uint32_t);
    const uint32_t elements_size = elements_tensor.logical_volume();
    const uint32_t test_elements_size = test_elements_tensor.logical_volume();
    const uint32_t tiles = tt::div_up(elements_size, tile_size);
    const auto [num_cores, all_cores, core_group_1, core_group_2, tiles_per_core_group_1, tiles_per_core_group_2] =
        split_work_to_cores(compute_with_storage_grid_size, tiles);

    const KernelSpec::CompileTimeArgs compile_time_args{
        {"elements_size", elements_size},
        {"test_elements_size", test_elements_size},
        {"single_fetch_subchunk_size", tile_size},
        {"test_elements_subchunk_size", test_piece_size},
        {"test_piece_size", test_piece_size},
        {"invert", static_cast<uint32_t>(args.invert)},
        {"elements_tensor_datum_size", elements_datum_size},
        {"output_tensor_datum_size", output_datum_size},
        {"input_data_format", static_cast<uint32_t>(input_data_format)},
    };

    Group<ScratchpadSpec> scratchpads;
    scratchpads.push_back(
        ScratchpadSpec{.unique_id = RAW_SP, .size_per_node = std::max(tile_size * elements_datum_size, 64u)});

    ProgramSpec spec{
        .name = "isin_sfpu",
        .dataflow_buffers =
            {
                DataflowBufferSpec{
                    .unique_id = KEYS_DFB,
                    .entry_size = key_page_bytes,
                    .num_entries = 2,
                    .data_format_metadata = tt::DataFormat::Int32,
                },
                DataflowBufferSpec{
                    .unique_id = TEST_KEYS_DFB,
                    .entry_size = test_piece_size * static_cast<uint32_t>(sizeof(uint32_t)),
                    .num_entries = 2,
                    .data_format_metadata = tt::DataFormat::UInt32,
                },
                DataflowBufferSpec{
                    .unique_id = OUTPUT_DFB,
                    .entry_size = key_page_bytes,
                    .num_entries = 2,
                    .data_format_metadata = datatype_to_dataformat_converter(OUTPUT_TENSOR_DATA_TYPE),
                },
            },
        .scratchpads = std::move(scratchpads),
        .tensor_parameters =
            {
                TensorParameter{.unique_id = ELEMENTS, .spec = elements_tensor.mesh_tensor().tensor_spec()},
                TensorParameter{.unique_id = TEST_ELEMENTS, .spec = test_elements_tensor.mesh_tensor().tensor_spec()},
                TensorParameter{.unique_id = OUTPUT, .spec = output_tensor.mesh_tensor().tensor_spec()},
            },
        .work_units =
            {
                WorkUnitSpec{
                    .name = "isin_sfpu",
                    .kernels = {READER, COMPUTE, WRITER},
                    .target_nodes = all_cores,
                },
            },
    };

    KernelSpec reader_kernel{
        .unique_id = READER,
        .source = "ttnn/cpp/ttnn/operations/experimental/isin/device/kernels/dataflow/isin_sfpu_reader.cpp",
        .dfb_bindings =
            {
                DFBBinding{
                    .dfb_spec_name = KEYS_DFB,
                    .accessor_name = "keys",
                    .endpoint_type = DFBEndpointType::PRODUCER,
                },
                DFBBinding{
                    .dfb_spec_name = TEST_KEYS_DFB,
                    .accessor_name = "test_keys",
                    .endpoint_type = DFBEndpointType::PRODUCER,
                },
            },
        .scratchpad_bindings =
            {
                KernelSpec::ScratchpadBinding{.scratchpad_spec_name = RAW_SP, .accessor_name = "raw"},
            },
        .tensor_bindings =
            {
                TensorBinding{.tensor_parameter_name = ELEMENTS, .accessor_name = "elements"},
                TensorBinding{.tensor_parameter_name = TEST_ELEMENTS, .accessor_name = "test_elements"},
            },
        .compile_time_args = compile_time_args,
        .runtime_arg_schema = {.runtime_arg_names = {"subchunks_per_core", "subchunks_offset"}},
        .hw_config = ttnn::create_reader_datamovement_config(),
    };

    ComputeHardwareConfig::ComputeUnpackModes unpack_modes;
    unpack_modes.emplace(KEYS_DFB, tt::tt_metal::UnpackMode::UnpackToDest);
    KernelSpec compute_kernel{
        .unique_id = COMPUTE,
        .source = "ttnn/cpp/ttnn/operations/experimental/isin/device/kernels/compute/isin_sfpu_compute.cpp",
        .compiler_options = {.opt_level = KernelBuildOptLevel::O3},
        .dfb_bindings =
            {
                DFBBinding{
                    .dfb_spec_name = KEYS_DFB,
                    .accessor_name = "keys",
                    .endpoint_type = DFBEndpointType::CONSUMER,
                },
                DFBBinding{
                    .dfb_spec_name = TEST_KEYS_DFB,
                    .accessor_name = "test_keys",
                    .endpoint_type = DFBEndpointType::CONSUMER,
                },
                DFBBinding{
                    .dfb_spec_name = OUTPUT_DFB,
                    .accessor_name = "output",
                    .endpoint_type = DFBEndpointType::PRODUCER,
                },
            },
        // sizes are runtime args here, so one compute binary serves every input size
        .compile_time_args = {{"test_piece_size", test_piece_size}, {"invert", static_cast<uint32_t>(args.invert)}},
        .runtime_arg_schema = {.runtime_arg_names = {"tiles_per_core", "test_elements_size"}},
        .hw_config =
            ComputeHardwareConfig{
                .enable_32_bit_dest = true,
                .unpack_modes = std::move(unpack_modes),
            },
    };

    KernelSpec writer_kernel{
        .unique_id = WRITER,
        .source = "ttnn/cpp/ttnn/operations/experimental/isin/device/kernels/dataflow/isin_writer.cpp",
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
                TensorBinding{.tensor_parameter_name = OUTPUT, .accessor_name = "output"},
            },
        .compile_time_args = compile_time_args,
        .runtime_arg_schema = {.runtime_arg_names = {"subchunks_per_core", "subchunks_offset"}},
        .hw_config = ttnn::create_writer_datamovement_config(),
    };

    KernelRunArgs reader_run_args{.kernel = READER};
    KernelRunArgs compute_run_args{.kernel = COMPUTE};
    KernelRunArgs writer_run_args{.kernel = WRITER};
    const auto cores = grid_to_cores(num_cores, compute_with_storage_grid_size.x, compute_with_storage_grid_size.y);
    uint32_t first_tile = 0;
    for (const CoreCoord& core : cores) {
        uint32_t core_tiles = 0;
        if (core_group_1.contains(core)) {
            core_tiles = tiles_per_core_group_1;
        } else if (core_group_2.contains(core)) {
            core_tiles = tiles_per_core_group_2;
        } else {
            TT_THROW("Core not in any predefined core range.");
        }
        for (auto* run_args : {&reader_run_args, &writer_run_args}) {
            AddRuntimeArgsForNode(
                run_args->runtime_arg_values,
                core,
                {{"subchunks_per_core", core_tiles}, {"subchunks_offset", first_tile}});
        }
        AddRuntimeArgsForNode(
            compute_run_args.runtime_arg_values,
            core,
            {{"tiles_per_core", core_tiles}, {"test_elements_size", test_elements_size}});
        first_tile += core_tiles;
    }

    spec.kernels = {std::move(reader_kernel), std::move(compute_kernel), std::move(writer_kernel)};

    ProgramRunArgs run_args{
        .kernel_run_args = {std::move(reader_run_args), std::move(compute_run_args), std::move(writer_run_args)},
        .tensor_args =
            {
                {ELEMENTS, elements_tensor.mesh_tensor()},
                {TEST_ELEMENTS, test_elements_tensor.mesh_tensor()},
                {OUTPUT, output_tensor.mesh_tensor()},
            },
    };

    return ttnn::device_operation::ProgramArtifacts{
        .spec = std::move(spec),
        .run_params = std::move(run_args),
    };
}

}  // namespace ttnn::experimental::prim
