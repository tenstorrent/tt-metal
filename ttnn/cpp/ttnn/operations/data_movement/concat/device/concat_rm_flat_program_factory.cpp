// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#include "ttnn/operations/data_movement/concat/device/concat_rm_flat_program_factory.hpp"

#include <functional>
#include <string>
#include <vector>

#include "ttnn/tensor/tensor.hpp"
#include "ttnn/tensor/tensor_utils.hpp"
#include <tt-metalium/utils/math.hpp>

#include <tt-metalium/workload/run_args/program_run_args.hpp>
#include <tt-metalium/workload/specification/program_spec.hpp>
#include <tt-metalium/memory/buffer/mesh_buffer.hpp>

#include "ttnn/operations/core/data_movement_kernel/datamovement_kernel_config.hpp"
#include "ttnn/operations/data_movement/common/common.hpp"

namespace ttnn::prim {

namespace {

using tt::tt_metal::CoreCoord;
using tt::tt_metal::CoreRangeSet;
using tt::tt_metal::MeshTensor;

// More inputs would need more varargs than a concat of a few pieces needs.
constexpr uint32_t kRmFlatMaxInputs = 16;

std::vector<tt::tt_metal::TensorParamName> rm_flat_input_names(uint32_t num_input_tensors) {
    std::vector<tt::tt_metal::TensorParamName> names;
    names.reserve(num_input_tensors);
    for (uint32_t i = 0; i < num_input_tensors; ++i) {
        names.emplace_back(tt::tt_metal::TensorParamName{"input_" + std::to_string(i)});
    }
    return names;
}

uint32_t rm_flat_num_pages(const MeshTensor& t) { return t.physical_volume() / t.padded_shape()[-1]; }

// Returns the run args that depend on the page counts: each core's range of output pages, each
// input's page count, and the tensor bindings.
tt::tt_metal::ProgramRunArgs rm_flat_run_args(
    const std::vector<std::reference_wrapper<const MeshTensor>>& inputs, const MeshTensor& output) {
    using namespace tt::tt_metal;
    const KernelSpecName READER{"reader"};
    const KernelSpecName WRITER{"writer"};
    const TensorParamName OUTPUT{"output"};
    const auto INPUTS = rm_flat_input_names(inputs.size());

    experimental::AdvancedKernelRunArgs::Varargs page_varargs;
    page_varargs.reserve(inputs.size());
    for (const auto& input : inputs) {
        page_varargs.push_back(rm_flat_num_pages(input.get()));
    }

    // Splits the output pages evenly over the grid. Each core gets `base` pages, and the first
    // `extra` cores get one more. One program serves every page count, so the core set is fixed:
    // the program runs on every core of the grid, and with fewer pages than cores the last cores
    // get none.
    const uint32_t num_output_pages = rm_flat_num_pages(output);
    const CoreCoord grid = output.device().compute_with_storage_grid_size();
    const auto cores = grid_to_cores(grid.x * grid.y, grid.x, grid.y, /*row_wise=*/true);
    const uint32_t base = num_output_pages / cores.size();
    const uint32_t extra = num_output_pages % cores.size();
    KernelRunArgs reader_run_args{.kernel = READER};
    KernelRunArgs writer_run_args{.kernel = WRITER};
    reader_run_args.advanced_options.common_runtime_varargs = std::move(page_varargs);
    for (uint32_t i = 0, start = 0; i < cores.size(); ++i) {
        const uint32_t count = base + (i < extra ? 1 : 0);
        AddRuntimeArgsForNode(
            reader_run_args.runtime_arg_values, cores[i], {{"start_page", start}, {"num_pages", count}});
        AddRuntimeArgsForNode(
            writer_run_args.runtime_arg_values, cores[i], {{"num_pages", count}, {"start_id", start}});
        start += count;
    }

    ProgramRunArgs run_args;
    run_args.kernel_run_args.reserve(2);
    run_args.kernel_run_args.push_back(std::move(reader_run_args));
    run_args.kernel_run_args.push_back(std::move(writer_run_args));
    for (uint32_t i = 0; i < inputs.size(); ++i) {
        run_args.tensor_args.emplace(INPUTS[i], inputs[i].get());
    }
    run_args.tensor_args.emplace(OUTPUT, output);
    return run_args;
}

std::vector<std::reference_wrapper<const MeshTensor>> rm_flat_inputs(const ConcatInputs& tensor_args) {
    std::vector<std::reference_wrapper<const MeshTensor>> inputs;
    inputs.reserve(tensor_args.input_tensors.size());
    for (const auto& input_tensor : tensor_args.input_tensors) {
        inputs.emplace_back(input_tensor.mesh_tensor());
    }
    return inputs;
}

}  // namespace

bool can_use_rm_flat_concat(
    const std::vector<Tensor>& input_tensors,
    uint32_t normalized_dim,
    unsigned int groups,
    const tt::tt_metal::MemoryConfig& output_mem_config,
    const std::optional<tt::tt_metal::CoreRangeSet>& sub_core_grids) {
    using namespace tt::tt_metal;
    if (input_tensors.size() < 2 || input_tensors.size() > kRmFlatMaxInputs || groups != 1 ||
        sub_core_grids.has_value() || output_mem_config.is_sharded()) {
        return false;
    }
    const auto& first = input_tensors.front();
    const uint32_t rank = first.logical_shape().rank();
    if (rank < 2 || normalized_dim >= rank - 1) {
        return false;
    }
    for (const auto& input : input_tensors) {
        if (!is_device_tensor(input) || input.layout() != Layout::ROW_MAJOR || input.is_sharded() ||
            input.dtype() != first.dtype() || input.memory_config().buffer_type() != output_mem_config.buffer_type() ||
            input.logical_shape().rank() != rank || input.padded_shape() != input.logical_shape() ||
            input.padded_shape()[-1] != first.padded_shape()[-1]) {
            return false;
        }
        // If every dim before the concat dim is 1, each input is one contiguous block of the
        // output.
        for (uint32_t i = 0; i < normalized_dim; ++i) {
            if (input.logical_shape()[i] != 1) {
                return false;
            }
        }
    }
    // The reader stages one page per Dataflow Buffer entry, double-buffered.
    const uint32_t page_bytes = tt::round_up(
        static_cast<uint32_t>(first.padded_shape()[-1] * first.element_size()), first.mesh_buffer().alignment());
    return 2 * page_bytes <= ttnn::operations::data_movement::get_max_l1_space(first);
}

ttnn::device_operation::ProgramArtifacts ConcatRowMajorFlatProgramFactory::create_program_artifacts(
    const ConcatParams& /*operation_attributes*/, const ConcatInputs& tensor_args, Tensor& tensor_return_value) {
    using namespace tt::tt_metal;

    const auto& output = tensor_return_value.mesh_tensor();
    const auto inputs = rm_flat_inputs(tensor_args);
    const uint32_t num_input_tensors = inputs.size();

    const KernelSpecName READER{"reader"};
    const KernelSpecName WRITER{"writer"};
    const DFBSpecName OUT_DFB{"out"};
    const TensorParamName OUTPUT{"output"};
    const auto INPUTS = rm_flat_input_names(num_input_tensors);

    // The inputs and the output have the same buffer type, so they have the same aligned page size.
    const uint32_t page_bytes = tt::round_up(
        static_cast<uint32_t>(output.padded_shape()[-1] * output.element_size()),
        tensor_return_value.mesh_buffer().alignment());
    DataflowBufferSpec out_dfb{
        .unique_id = OUT_DFB,
        .entry_size = page_bytes,
        .num_entries = 2,
        .data_format_metadata = datatype_to_dataformat_converter(output.dtype()),
    };

    Group<TensorBinding> reader_tensor_bindings;
    std::vector<std::string> input_accessor_names;
    reader_tensor_bindings.reserve(num_input_tensors);
    input_accessor_names.reserve(num_input_tensors);
    for (uint32_t i = 0; i < num_input_tensors; ++i) {
        input_accessor_names.push_back("in" + std::to_string(i));
        reader_tensor_bindings.push_back(TensorBinding{
            .tensor_parameter_name = INPUTS[i],
            .accessor_name = input_accessor_names.back(),
        });
    }

    KernelSpec reader_spec{
        .unique_id = READER,
        .source = "ttnn/cpp/ttnn/operations/data_movement/concat/device/kernels/dataflow/reader_concat_rm_flat.cpp",
        .dfb_bindings =
            {
                DFBBinding{
                    .dfb_spec_name = OUT_DFB,
                    .accessor_name = "out",
                    .endpoint_type = DFBEndpointType::PRODUCER,
                },
            },
        .tensor_bindings = std::move(reader_tensor_bindings),
        .runtime_arg_schema =
            {
                .runtime_arg_names = {"start_page", "num_pages"},
            },
        .hw_config = ttnn::create_reader_datamovement_config(),
        .advanced_options =
            {
                // in_pages[N].
                .num_common_runtime_varargs = num_input_tensors,
                .tensor_binding_sequences =
                    {
                        experimental::KernelAdvancedOptions::TensorBindingSequence{
                            .sequence_name = "inputs",
                            .members = input_accessor_names,
                        },
                    },
            },
    };

    KernelSpec writer_spec{
        .unique_id = WRITER,
        .source =
            "ttnn/cpp/ttnn/operations/eltwise/unary/device/kernels/dataflow/"
            "writer_unary_interleaved_start_id_metal2.cpp",
        .dfb_bindings =
            {
                DFBBinding{
                    .dfb_spec_name = OUT_DFB,
                    .accessor_name = "out",
                    .endpoint_type = DFBEndpointType::CONSUMER,
                },
            },
        .tensor_bindings =
            {
                TensorBinding{.tensor_parameter_name = OUTPUT, .accessor_name = "dst"},
            },
        .runtime_arg_schema =
            {
                .runtime_arg_names = {"num_pages", "start_id"},
            },
        .hw_config = ttnn::create_writer_datamovement_config(),
    };

    Group<KernelSpec> kernels;
    kernels.reserve(2);
    kernels.push_back(std::move(reader_spec));
    kernels.push_back(std::move(writer_spec));

    // The accessors of interleaved row-major tensors stay valid for any shape with the same row
    // width.
    TensorSpecRelaxations relaxations;
    relaxations.dynamic_tensor_shape = true;
    Group<TensorParameter> tensor_parameters;
    tensor_parameters.reserve(num_input_tensors + 1);
    for (uint32_t i = 0; i < num_input_tensors; ++i) {
        tensor_parameters.push_back(TensorParameter{
            .unique_id = INPUTS[i],
            .spec = inputs[i].get().tensor_spec(),
            .relaxations = relaxations,
        });
    }
    tensor_parameters.push_back(TensorParameter{
        .unique_id = OUTPUT,
        .spec = output.tensor_spec(),
        .relaxations = relaxations,
    });

    const CoreCoord grid = output.device().compute_with_storage_grid_size();
    ProgramSpec spec{
        .name = "concat_rm_flat",
        .kernels = std::move(kernels),
        .dataflow_buffers = {std::move(out_dfb)},
        .tensor_parameters = std::move(tensor_parameters),
        .work_units =
            {
                WorkUnitSpec{
                    .name = "main",
                    .kernels = {READER, WRITER},
                    .target_nodes = CoreRangeSet(CoreRange({0, 0}, {grid.x - 1, grid.y - 1})),
                },
            },
    };

    return ttnn::device_operation::ProgramArtifacts{
        .spec = std::move(spec),
        .run_params = rm_flat_run_args(inputs, output),
    };
}

tt::tt_metal::ProgramRunArgs ConcatRowMajorFlatProgramFactory::override_runtime_arguments(
    const ConcatParams& /*operation_attributes*/,
    const ConcatInputs& tensor_args,
    Tensor& tensor_return_value,
    const std::optional<ttnn::MeshCoordinate>& /*mesh_dispatch_coordinate*/) {
    return rm_flat_run_args(rm_flat_inputs(tensor_args), tensor_return_value.mesh_tensor());
}

}  // namespace ttnn::prim
