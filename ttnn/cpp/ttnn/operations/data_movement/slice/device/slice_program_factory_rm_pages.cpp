// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#include "ttnn/operations/data_movement/slice/device/slice_program_factory_rm_pages.hpp"

#include <array>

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

// Maps output pages to input pages. The output's dims except the last, padded with leading 1s to
// [d0, d1, d2, d3], index the output pages. Output page (i0, i1, i2, i3) is input page
// in_start + i0 * step[0] + ... + i3 * step[3].
struct SliceRmPageMap {
    std::array<uint32_t, 4> dims{1, 1, 1, 1};
    std::array<uint32_t, 4> steps{0, 0, 0, 0};
    uint32_t in_start = 0;
};

SliceRmPageMap slice_rm_page_map(const SliceParams& args, const ttnn::Shape& input_shape) {
    const int rank = static_cast<int>(input_shape.rank());
    SliceRmPageMap map;
    uint32_t stride = 1;  // input pages per index of dim i
    for (int i = rank - 2, k = 3; i >= 0; --i, --k) {
        map.dims[k] = tt::div_up(args.slice_end[i] - args.slice_start[i], args.step[i]);
        map.steps[k] = args.step[i] * stride;
        map.in_start += args.slice_start[i] * stride;
        stride *= input_shape[i];
    }
    return map;
}

tt::tt_metal::ProgramRunArgs slice_rm_pages_run_args(
    const SliceParams& args, const SliceInputs& tensor_args, const Tensor& output) {
    using namespace tt::tt_metal;
    const KernelSpecName READER{"reader"};
    const KernelSpecName WRITER{"writer"};
    const TensorParamName INPUT{"input"};
    const TensorParamName OUTPUT{"output"};

    const SliceRmPageMap map = slice_rm_page_map(args, tensor_args.input.logical_shape());
    const uint32_t num_output_pages = output.physical_volume() / output.padded_shape()[-1];

    // Splits the output pages evenly over the grid. Each core gets `base` pages, and the first
    // `extra` cores get one more. One program serves every page count, so the core set is fixed:
    // the program runs on every core of the grid, and with fewer pages than cores the last cores
    // get none.
    const CoreCoord grid = output.device()->compute_with_storage_grid_size();
    const auto cores = grid_to_cores(grid.x * grid.y, grid.x, grid.y, /*row_wise=*/true);
    const uint32_t base = num_output_pages / cores.size();
    const uint32_t extra = num_output_pages % cores.size();
    KernelRunArgs reader_run_args{.kernel = READER};
    KernelRunArgs writer_run_args{.kernel = WRITER};
    // The page map is the same on every core, so it is passed as common runtime args.
    reader_run_args.common_runtime_arg_values = {
        {"d1", map.dims[1]},
        {"d2", map.dims[2]},
        {"d3", map.dims[3]},
        {"in_start", map.in_start},
        {"step0", map.steps[0]},
        {"step1", map.steps[1]},
        {"step2", map.steps[2]},
        {"step3", map.steps[3]},
        {"offset_bytes", static_cast<uint32_t>(args.slice_start[-1] * tensor_args.input.element_size())},
    };
    for (uint32_t i = 0, start = 0; i < cores.size(); ++i) {
        const uint32_t count = base + (i < extra ? 1 : 0);
        AddRuntimeArgsForNode(
            reader_run_args.runtime_arg_values, cores[i], {{"num_pages", count}, {"start_id", start}});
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

bool slice_rm_by_pages(const SliceParams& args, const SliceInputs& tensor_args) {
    const auto& input = tensor_args.input;
    const auto& shape = input.logical_shape();
    const uint32_t rank = shape.rank();
    if (!args.runtime_rows || input.layout() != Layout::ROW_MAJOR || input.is_sharded() || rank < 2 || rank > 5 ||
        args.output_mem_config.is_sharded() ||
        args.output_mem_config.buffer_type() != input.memory_config().buffer_type() ||
        args.sub_core_grids.has_value() || args.use_tensor_args || tensor_args.start_tensor.has_value() ||
        tensor_args.end_tensor.has_value() || tensor_args.preallocated_output.has_value() ||
        input.padded_shape() != shape || args.step[-1] != 1) {
        return false;
    }
    for (uint32_t i = 0; i < rank; ++i) {
        if (args.step[i] == 0 || args.slice_end[i] <= args.slice_start[i]) {
            return false;
        }
    }
    // A range of the last dim is read from each page at an offset, so unless it is the whole dim,
    // it must start and end on the buffer's alignment.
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

ttnn::device_operation::ProgramArtifacts SliceRmPagesProgramFactory::create_program_artifacts(
    const SliceParams& args, const SliceInputs& tensor_args, Tensor& output) {
    using namespace tt::tt_metal;
    const auto& input = tensor_args.input;

    const KernelSpecName READER{"reader"};
    const KernelSpecName WRITER{"writer"};
    const DFBSpecName PAGES{"pages"};
    const TensorParamName INPUT{"input"};
    const TensorParamName OUTPUT{"output"};

    // The input and the output have the same buffer type, so the reader reads the output's aligned
    // page size from each input page.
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
        .source = "ttnn/cpp/ttnn/operations/data_movement/slice/device/kernels/dataflow/reader_slice_rm_pages.cpp",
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
                .runtime_arg_names = {"num_pages", "start_id"},
                .common_runtime_arg_names =
                    {"d1", "d2", "d3", "in_start", "step0", "step1", "step2", "step3", "offset_bytes"},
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

    // The accessors of interleaved row-major tensors stay valid for any shape with the same row
    // width.
    TensorSpecRelaxations relaxations;
    relaxations.dynamic_tensor_shape = true;

    const CoreCoord grid = input.device()->compute_with_storage_grid_size();
    ProgramSpec spec{
        .name = "slice_rm_pages",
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
        .run_params = slice_rm_pages_run_args(args, tensor_args, output),
    };
}

tt::tt_metal::ProgramRunArgs SliceRmPagesProgramFactory::override_runtime_arguments(
    const SliceParams& args,
    const SliceInputs& tensor_args,
    Tensor& output,
    const std::optional<ttnn::MeshCoordinate>& /*mesh_dispatch_coordinate*/) {
    return slice_rm_pages_run_args(args, tensor_args, output);
}

}  // namespace ttnn::prim
