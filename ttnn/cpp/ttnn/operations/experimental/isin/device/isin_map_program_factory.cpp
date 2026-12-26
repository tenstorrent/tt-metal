// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#include "isin_map_program_factory.hpp"

#include "../isin_common.hpp"

#include <tt-metalium/memory/buffer/buffer.hpp>
#include <tt-metalium/utils/math.hpp>
#include <tt-metalium/utils/work_split.hpp>
#include <tt_stl/assert.hpp>

#include "ttnn/operations/core/data_movement_kernel/datamovement_kernel_config.hpp"

#include <algorithm>
#include <bit>

namespace ttnn::experimental::prim {

using namespace tt::tt_metal;

ttnn::device_operation::ProgramArtifacts IsInMapProgramFactory::create_program_artifacts(
    const IsinParams& args, const IsinInputs& tensor_args, Tensor& output_tensor) {
    const KernelSpecName READER{"reader"};
    const KernelSpecName WRITER{"writer"};
    const DFBSpecName ELEMENTS_DFB{"elements"};
    const DFBSpecName OUTPUT_DFB{"output"};
    const ScratchpadSpecName TABLE_SP{"table"};
    const ScratchpadSpecName TEST_STREAM_SP{"test_stream"};
    const TensorParamName ELEMENTS{"elements"};
    const TensorParamName TEST_ELEMENTS{"test_elements"};
    const TensorParamName OUTPUT{"output"};

    const auto& elements_tensor = tensor_args.elements_tensor;
    const auto& test_elements_tensor = tensor_args.test_elements_tensor;
    TT_FATAL(elements_tensor.buffer() != nullptr, "Elements tensor's buffer is null");
    TT_FATAL(test_elements_tensor.buffer() != nullptr, "Test elements tensor's buffer is null");
    TT_FATAL(output_tensor.buffer() != nullptr, "Output tensor's buffer is null");

    const uint32_t elements_datum_size = elements_tensor.element_size();
    const uint32_t test_elements_datum_size = test_elements_tensor.element_size();
    const uint32_t output_datum_size = output_tensor.element_size();

    auto* device = elements_tensor.device();
    const auto compute_with_storage_grid_size = device->compute_with_storage_grid_size();

    // elements: the same even split over all cores as the compare path
    constexpr uint32_t subchunk_alignment = 64;
    const uint32_t elements_size = elements_tensor.logical_volume();
    const uint32_t test_elements_size = test_elements_tensor.logical_volume();
    const uint32_t max_cores = compute_with_storage_grid_size.x * compute_with_storage_grid_size.y;
    const uint32_t rounds = tt::div_up(elements_size, max_cores * args.single_fetch_subchunk_size);
    const uint32_t single_fetch_subchunk_size =
        tt::round_up(tt::div_up(elements_size, max_cores * rounds), subchunk_alignment);
    const uint32_t l1_budget_bytes =
        args.single_fetch_subchunk_size * (elements_datum_size + test_elements_datum_size + output_datum_size);

    // Lookup table: a bitmap for 1- and 2-byte types, otherwise a hash set at most half full, built per test piece
    constexpr uint32_t max_stream_size = 4096;
    const uint32_t stream_size =
        std::min(std::max(tt::round_up(test_elements_size, subchunk_alignment), subchunk_alignment), max_stream_size);
    const uint32_t stream_bytes = stream_size * test_elements_datum_size;
    uint32_t table_entries = 0;
    uint32_t test_piece_size = 0;
    if (elements_datum_size < sizeof(uint32_t)) {
        table_entries = std::max((1u << (8 * elements_datum_size)) / 32, 16u);
        test_piece_size = std::max(test_elements_size, 1u);
    } else {
        const uint32_t room_bytes =
            l1_budget_bytes - single_fetch_subchunk_size * (elements_datum_size + output_datum_size) - stream_bytes;
        table_entries = std::min(std::bit_ceil(std::max(2 * test_elements_size, 64u)), std::bit_floor(room_bytes / 4u));
        test_piece_size = table_entries / 2;
    }

    const uint32_t elements_subchunk_size_bytes = single_fetch_subchunk_size * elements_datum_size;
    const uint32_t output_subchunk_size_bytes = single_fetch_subchunk_size * output_datum_size;

    const KernelSpec::CompileTimeArgs compile_time_args{
        {"elements_size", elements_size},
        {"test_elements_size", test_elements_size},
        {"single_fetch_subchunk_size", single_fetch_subchunk_size},
        {"test_elements_subchunk_size", stream_size},
        {"invert", static_cast<uint32_t>(args.invert)},
        {"elements_tensor_datum_size", elements_datum_size},
        {"output_tensor_datum_size", output_datum_size},
        {"table_entries", table_entries},
        {"test_piece_size", test_piece_size},
    };

    const uint32_t subchunks_num = tt::div_up(elements_size, single_fetch_subchunk_size);
    const auto
        [num_cores,
         all_cores,
         core_group_1,
         core_group_2,
         num_subchunks_per_core_group_1,
         num_subchunks_per_core_group_2] = split_work_to_cores(compute_with_storage_grid_size, subchunks_num);

    Group<ScratchpadSpec> scratchpads;
    scratchpads.push_back(ScratchpadSpec{.unique_id = TABLE_SP, .size_per_node = table_entries * 4u});
    scratchpads.push_back(ScratchpadSpec{.unique_id = TEST_STREAM_SP, .size_per_node = stream_bytes});

    ProgramSpec spec{
        .name = "isin_map",
        .dataflow_buffers =
            {
                DataflowBufferSpec{
                    .unique_id = ELEMENTS_DFB,
                    .entry_size = elements_subchunk_size_bytes,
                    .num_entries = 1,
                    .data_format_metadata = datatype_to_dataformat_converter(elements_tensor.dtype()),
                },
                DataflowBufferSpec{
                    .unique_id = OUTPUT_DFB,
                    .entry_size = output_subchunk_size_bytes,
                    .num_entries = 1,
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
                    .name = "isin_map",
                    .kernels = {READER, WRITER},
                    .target_nodes = all_cores,
                },
            },
    };

    KernelSpec reader_kernel{
        .unique_id = READER,
        .source = "ttnn/cpp/ttnn/operations/experimental/isin/device/kernels/dataflow/isin_map_reader.cpp",
        .dfb_bindings =
            {
                DFBBinding{
                    .dfb_spec_name = ELEMENTS_DFB,
                    .accessor_name = "elements",
                    .endpoint_type = DFBEndpointType::PRODUCER,
                },
                DFBBinding{
                    .dfb_spec_name = ELEMENTS_DFB,
                    .accessor_name = "elements",
                    .endpoint_type = DFBEndpointType::CONSUMER,
                },
                DFBBinding{
                    .dfb_spec_name = OUTPUT_DFB,
                    .accessor_name = "output",
                    .endpoint_type = DFBEndpointType::PRODUCER,
                },
            },
        .scratchpad_bindings =
            {
                KernelSpec::ScratchpadBinding{.scratchpad_spec_name = TABLE_SP, .accessor_name = "table"},
                KernelSpec::ScratchpadBinding{.scratchpad_spec_name = TEST_STREAM_SP, .accessor_name = "test_stream"},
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
    KernelRunArgs writer_run_args{.kernel = WRITER};
    const auto cores = grid_to_cores(num_cores, compute_with_storage_grid_size.x, compute_with_storage_grid_size.y);
    uint32_t subchunks_offset = 0;
    for (const CoreCoord& core : cores) {
        uint32_t subchunks_per_core = 0;
        if (core_group_1.contains(core)) {
            subchunks_per_core = num_subchunks_per_core_group_1;
        } else if (core_group_2.contains(core)) {
            subchunks_per_core = num_subchunks_per_core_group_2;
        } else {
            TT_THROW("Core not in any predefined core range.");
        }
        for (auto* run_args : {&reader_run_args, &writer_run_args}) {
            AddRuntimeArgsForNode(
                run_args->runtime_arg_values,
                core,
                {{"subchunks_per_core", subchunks_per_core}, {"subchunks_offset", subchunks_offset}});
        }
        subchunks_offset += subchunks_per_core;
    }

    spec.kernels = {std::move(reader_kernel), std::move(writer_kernel)};

    ProgramRunArgs run_args{
        .kernel_run_args = {std::move(reader_run_args), std::move(writer_run_args)},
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
