// SPDX-FileCopyrightText: © 2023 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#include "example_device_operation.hpp"
#include "ttnn/operations/core/data_movement_kernel/datamovement_kernel_config.hpp"
#include <tt-metalium/utils/work_split.hpp>
#include <tt-metalium/workload/specification/program_spec.hpp>
#include <tt-metalium/workload/run_args/program_run_args.hpp>

namespace ttnn::operations::examples {

using namespace tt;
using namespace tt::tt_metal;

ttnn::device_operation::ProgramArtifacts ExampleDeviceOperation::MultiCore::create_program_artifacts(
    const operation_attributes_t& /*operation_attributes*/,
    const tensor_args_t& tensor_args,
    tensor_return_value_t& tensor_return_value) {
    const KernelSpecName READER{"reader"};
    const KernelSpecName WRITER{"writer"};
    const KernelSpecName COMPUTE{"compute"};
    const DFBSpecName DFB_SRC0{"src0"};
    const DFBSpecName DFB_OUTPUT{"output"};
    const TensorParamName SRC{"src"};
    const TensorParamName DST{"dst"};

    const auto& input_tensor = tensor_args.input_tensor;
    auto& output_tensor = tensor_return_value;

    const auto& src_tensor = input_tensor.mesh_tensor();
    const auto& dst_tensor = output_tensor.mesh_tensor();

    tt::DataFormat dfb_data_format = datatype_to_dataformat_converter(input_tensor.dtype());
    uint32_t single_tile_size = tile_size(dfb_data_format);
    tt::DataFormat dfb_data_format_output = datatype_to_dataformat_converter(output_tensor.dtype());
    uint32_t single_tile_size_output = tt::tile_size(dfb_data_format_output);

    uint32_t num_tiles = input_tensor.physical_volume() / constants::TILE_HW;

    MeshDevice* device = input_tensor.device();
    auto compute_with_storage_grid_size = device->compute_with_storage_grid_size();
    uint32_t num_cores_y = compute_with_storage_grid_size.y;
    auto [num_cores, all_cores, core_group_1, core_group_2, num_tiles_per_core_group_1, num_tiles_per_core_group_2] =
        split_work_to_cores(compute_with_storage_grid_size, num_tiles);

    ProgramSpec spec;
    spec.name = "example";

    spec.tensor_parameters.push_back(TensorParameter{.unique_id = SRC, .spec = src_tensor.tensor_spec()});
    spec.tensor_parameters.push_back(TensorParameter{.unique_id = DST, .spec = dst_tensor.tensor_spec()});

    constexpr uint32_t num_input_tiles = 2;
    spec.dataflow_buffers.push_back(DataflowBufferSpec{
        .unique_id = DFB_SRC0,
        .entry_size = single_tile_size,
        .num_entries = num_input_tiles,
        .data_format_metadata = dfb_data_format,
    });

    constexpr uint32_t num_output_tiles = 2;
    spec.dataflow_buffers.push_back(DataflowBufferSpec{
        .unique_id = DFB_OUTPUT,
        .entry_size = single_tile_size_output,
        .num_entries = num_output_tiles,
        .data_format_metadata = dfb_data_format_output,
    });

    // Reader kernel
    KernelSpec reader{
        .unique_id = READER,
        .source =
            "ttnn/cpp/ttnn/operations/eltwise/unary/device/kernels/dataflow/"
            "reader_unary_interleaved_start_id_metal2.cpp",
        .dfb_bindings =
            {{.dfb_spec_name = DFB_SRC0, .accessor_name = "in", .endpoint_type = DFBEndpointType::PRODUCER}},
        .tensor_bindings = {{.tensor_parameter_name = SRC, .accessor_name = "src"}},
        .runtime_arg_schema = {.runtime_arg_names = {"num_pages", "start_id"}},
        .hw_config = ttnn::create_reader_datamovement_config(),
    };

    // Writer kernel
    KernelSpec writer{
        .unique_id = WRITER,
        .source =
            "ttnn/cpp/ttnn/operations/eltwise/unary/device/kernels/dataflow/"
            "writer_unary_interleaved_start_id_metal2.cpp",
        .dfb_bindings =
            {{.dfb_spec_name = DFB_OUTPUT, .accessor_name = "out", .endpoint_type = DFBEndpointType::CONSUMER}},
        .tensor_bindings = {{.tensor_parameter_name = DST, .accessor_name = "dst"}},
        .runtime_arg_schema = {.runtime_arg_names = {"num_pages", "start_id"}},
        .hw_config = ttnn::create_writer_datamovement_config(),
    };

    // Compute kernel
    KernelSpec compute{
        .unique_id = COMPUTE,
        .source = "ttnn/cpp/ttnn/operations/eltwise/unary/device/kernels/compute/eltwise_sfpu_metal2.cpp",
        // Legacy compute kernels default to -O3; Metal 2.0 defaults every kernel to -O2.
        .compiler_options = {.opt_level = KernelBuildOptLevel::O3},
        .dfb_bindings =
            {{.dfb_spec_name = DFB_SRC0, .accessor_name = "in", .endpoint_type = DFBEndpointType::CONSUMER},
             {.dfb_spec_name = DFB_OUTPUT, .accessor_name = "out", .endpoint_type = DFBEndpointType::PRODUCER}},
        .runtime_arg_schema = {.runtime_arg_names = {"num_tiles"}},
        .hw_config =
            ComputeHardwareConfig{
                .fpu_math_fidelity = MathFidelity::HiFi4,
                .sfpu_precision_mode = Precision::Precise,  // math_approx_mode = false
            },
    };

    KernelRunArgs reader_run_args{.kernel = READER};
    KernelRunArgs writer_run_args{.kernel = WRITER};
    KernelRunArgs compute_run_args{.kernel = COMPUTE};

    // Runtime args per core. Tensor addresses are not runtime args: they flow through the tensor
    // bindings, which the framework refreshes on every cache hit.
    for (uint32_t i = 0, num_tiles_written = 0; i < num_cores; i++) {
        CoreCoord core = {i / num_cores_y, i % num_cores_y};
        uint32_t num_tiles_per_core = 0;
        if (core_group_1.contains(core)) {
            num_tiles_per_core = num_tiles_per_core_group_1;
        } else if (core_group_2.contains(core)) {
            num_tiles_per_core = num_tiles_per_core_group_2;
        } else {
            TT_ASSERT(false, "Core not in specified core ranges");
        }

        AddRuntimeArgsForNode(
            reader_run_args.runtime_arg_values,
            core,
            {{"num_pages", num_tiles_per_core}, {"start_id", num_tiles_written}});
        AddRuntimeArgsForNode(
            writer_run_args.runtime_arg_values,
            core,
            {{"num_pages", num_tiles_per_core}, {"start_id", num_tiles_written}});
        AddRuntimeArgsForNode(compute_run_args.runtime_arg_values, core, {{"num_tiles", num_tiles_per_core}});

        num_tiles_written += num_tiles_per_core;
    }

    spec.kernels.push_back(std::move(reader));
    spec.kernels.push_back(std::move(writer));
    spec.kernels.push_back(std::move(compute));

    spec.work_units.push_back(WorkUnitSpec{
        .name = "example",
        .kernels = {READER, WRITER, COMPUTE},
        .target_nodes = all_cores,
    });

    ProgramRunArgs run_args;
    run_args.kernel_run_args = {
        std::move(reader_run_args),
        std::move(writer_run_args),
        std::move(compute_run_args),
    };
    run_args.tensor_args.emplace(SRC, src_tensor);
    run_args.tensor_args.emplace(DST, dst_tensor);

    return ttnn::device_operation::ProgramArtifacts{
        .spec = std::move(spec),
        .run_params = std::move(run_args),
    };
}

}  // namespace ttnn::operations::examples
