// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#include "ttnn/operations/data_movement/slice/device/slice_program_factory_rm_flat.hpp"

#include <tt-metalium/utils/math.hpp>
#include <tt-metalium/workload/run_args/program_run_args.hpp>
#include <tt-metalium/workload/specification/program_spec.hpp>
#include <tt-metalium/memory/buffer/mesh_buffer.hpp>

#include "ttnn/operations/core/data_movement_kernel/datamovement_kernel_config.hpp"
#include "ttnn/operations/data_movement/common/common.hpp"
#include "ttnn/tensor/tensor_utils.hpp"

namespace ttnn::prim {

namespace {

using tt::tt_metal::CoreCoord;
using tt::tt_metal::CoreRangeSet;

// The dim the slice cuts: the first whose bounds are not the whole input dim, or the last but one
// when there is none.
uint32_t slice_rm_flat_dim(const SliceParams& args, const ttnn::Shape& input_shape) {
    const uint32_t rank = input_shape.rank();
    for (uint32_t i = 0; i + 1 < rank; ++i) {
        if (args.slice_start[i] != 0 || args.slice_end[i] != input_shape[i]) {
            return i;
        }
    }
    return rank - 2;
}

// The input's first page of the slice and the pages per index of the sliced dim.
std::pair<uint32_t, uint32_t> slice_rm_flat_page_range(const SliceParams& args, const ttnn::Shape& input_shape) {
    const uint32_t rank = input_shape.rank();
    const uint32_t dim = slice_rm_flat_dim(args, input_shape);
    uint32_t inner = 1;
    for (uint32_t i = dim + 1; i + 1 < rank; ++i) {
        inner *= input_shape[i];
    }
    return {args.slice_start[dim] * inner, inner};
}

tt::tt_metal::ProgramRunArgs slice_rm_flat_run_args(
    const SliceParams& args, const SliceInputs& tensor_args, const Tensor& output) {
    using namespace tt::tt_metal;
    const KernelSpecName READER{"reader"};
    const KernelSpecName WRITER{"writer"};
    const TensorParamName INPUT{"input"};
    const TensorParamName OUTPUT{"output"};

    const uint32_t first_page = slice_rm_flat_page_range(args, tensor_args.input.logical_shape()).first;
    const uint32_t offset_bytes = args.slice_start[-1] * tensor_args.input.element_size();
    const uint32_t num_output_pages = output.physical_volume() / output.padded_shape()[-1];

    // Splits the output pages evenly over the grid: each core gets `base` pages, and the first
    // `extra` cores one more. Since one program serves every page count, its core set is fixed: it
    // runs on every core of the grid whatever the page count, so with fewer pages than cores the
    // last cores get none.
    const CoreCoord grid = output.device()->compute_with_storage_grid_size();
    const auto cores = grid_to_cores(grid.x * grid.y, grid.x, grid.y, /*row_wise=*/true);
    const uint32_t base = num_output_pages / cores.size();
    const uint32_t extra = num_output_pages % cores.size();
    KernelRunArgs reader_run_args{.kernel = READER};
    KernelRunArgs writer_run_args{.kernel = WRITER};
    for (uint32_t i = 0, start = 0; i < cores.size(); ++i) {
        const uint32_t count = base + (i < extra ? 1 : 0);
        AddRuntimeArgsForNode(
            reader_run_args.runtime_arg_values,
            cores[i],
            {{"num_pages", count}, {"start_id", first_page + start}, {"offset_bytes", offset_bytes}});
        AddRuntimeArgsForNode(
            writer_run_args.runtime_arg_values, cores[i], {{"num_pages", count}, {"start_id", start}});
        start += count;
    }

    ProgramRunArgs run_args;
    run_args.kernel_run_args = {std::move(reader_run_args), std::move(writer_run_args)};
    run_args.tensor_args = {
        {INPUT, tensor_args.input.mesh_tensor()},
        {OUTPUT, output.mesh_tensor()},
    };
    return run_args;
}

}  // namespace

bool slice_rm_is_flat(const SliceParams& args, const SliceInputs& tensor_args) {
    const auto& input = tensor_args.input;
    const auto& shape = input.logical_shape();
    const uint32_t rank = shape.rank();
    if (!args.runtime_rows || input.layout() != Layout::ROW_MAJOR || input.is_sharded() || rank < 2 ||
        args.output_mem_config.is_sharded() ||
        args.output_mem_config.buffer_type() != input.memory_config().buffer_type() ||
        args.sub_core_grids.has_value() || args.use_tensor_args || tensor_args.start_tensor.has_value() ||
        tensor_args.end_tensor.has_value() || tensor_args.preallocated_output.has_value() ||
        input.padded_shape() != shape) {
        return false;
    }
    for (uint32_t i = 0; i < rank; ++i) {
        if (args.step[i] != 1) {
            return false;
        }
    }
    // With every dim before the cut one 1, its range is one range of pages. A slice of the last dim
    // only keeps every page, whatever the dims before it.
    const uint32_t dim = slice_rm_flat_dim(args, shape);
    const bool rows_cut = args.slice_start[dim] != 0 || args.slice_end[dim] != shape[dim];
    for (uint32_t i = 0; rows_cut && i < dim; ++i) {
        if (shape[i] != 1) {
            return false;
        }
    }
    for (uint32_t i = dim + 1; i + 1 < rank; ++i) {
        if (args.slice_start[i] != 0 || args.slice_end[i] != shape[i]) {
            return false;
        }
    }
    // A range of the last dim is read from each page at an offset, so it must start and end on the
    // buffer's alignment, unless it is the whole dim.
    const uint32_t alignment = input.mesh_buffer().alignment();
    const uint32_t element_size = input.element_size();
    if ((args.slice_start[-1] != 0 || args.slice_end[-1] != shape[-1]) &&
        ((args.slice_start[-1] * element_size) % alignment != 0 ||
         ((args.slice_end[-1] - args.slice_start[-1]) * element_size) % alignment != 0)) {
        return false;
    }
    // The reader stages one output page per Dataflow Buffer entry, double-buffered.
    const uint32_t page_bytes =
        tt::round_up(static_cast<uint32_t>((args.slice_end[-1] - args.slice_start[-1]) * element_size), alignment);
    return 2 * page_bytes <= ttnn::operations::data_movement::get_max_l1_space(input);
}

ttnn::device_operation::ProgramArtifacts SliceRmFlatProgramFactory::create_program_artifacts(
    const SliceParams& args, const SliceInputs& tensor_args, Tensor& output) {
    using namespace tt::tt_metal;
    const auto& input = tensor_args.input;

    const KernelSpecName READER{"reader"};
    const KernelSpecName WRITER{"writer"};
    const DFBSpecName PAGES{"pages"};
    const TensorParamName INPUT{"input"};
    const TensorParamName OUTPUT{"output"};

    // The input and the output share a buffer type, so the output's aligned page size is also what the
    // reader takes from each input page.
    const uint32_t page_bytes = tt::round_up(
        static_cast<uint32_t>(output.padded_shape()[-1] * input.element_size()), input.mesh_buffer().alignment());
    DataflowBufferSpec pages_dfb{
        .unique_id = PAGES,
        .entry_size = page_bytes,
        .num_entries = 2,
        .data_format_metadata = datatype_to_dataformat_converter(input.dtype()),
    };

    KernelSpec reader{
        .unique_id = READER,
        .source = "ttnn/cpp/ttnn/operations/data_movement/slice/device/kernels/dataflow/reader_slice_rm_flat.cpp",
        .dfb_bindings =
            {
                DFBBinding{
                    .dfb_spec_name = PAGES,
                    .accessor_name = "in",
                    .endpoint_type = DFBEndpointType::PRODUCER,
                },
            },
        .tensor_bindings =
            {
                TensorBinding{.tensor_parameter_name = INPUT, .accessor_name = "src"},
            },
        .runtime_arg_schema =
            {
                .runtime_arg_names = {"num_pages", "start_id", "offset_bytes"},
            },
        .hw_config = ttnn::create_reader_datamovement_config(),
    };

    KernelSpec writer{
        .unique_id = WRITER,
        .source =
            "ttnn/cpp/ttnn/operations/eltwise/unary/device/kernels/dataflow/"
            "writer_unary_interleaved_start_id_metal2.cpp",
        .dfb_bindings =
            {
                DFBBinding{
                    .dfb_spec_name = PAGES,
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

    // Interleaved row-major pages keep their accessors at any shape of the same row width.
    TensorSpecRelaxations relaxations;
    relaxations.dynamic_tensor_shape = true;

    const CoreCoord grid = input.device()->compute_with_storage_grid_size();
    ProgramSpec spec{
        .name = "slice_rm_flat",
        .kernels = {std::move(reader), std::move(writer)},
        .dataflow_buffers = {std::move(pages_dfb)},
        .tensor_parameters =
            {
                TensorParameter{.unique_id = INPUT, .spec = input.tensor_spec(), .relaxations = relaxations},
                TensorParameter{.unique_id = OUTPUT, .spec = output.tensor_spec(), .relaxations = relaxations},
            },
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
        .run_params = slice_rm_flat_run_args(args, tensor_args, output),
    };
}

tt::tt_metal::ProgramRunArgs SliceRmFlatProgramFactory::override_runtime_arguments(
    const SliceParams& args,
    const SliceInputs& tensor_args,
    Tensor& output,
    const std::optional<ttnn::MeshCoordinate>& /*mesh_dispatch_coordinate*/) {
    return slice_rm_flat_run_args(args, tensor_args, output);
}

}  // namespace ttnn::prim
