// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#include "slice_write_tiled_interleaved_program_factory.hpp"

#include <algorithm>
#include <cstdint>
#include <vector>

#include <tt-metalium/memory/buffer/mesh_buffer.hpp>
#include <tt-metalium/utils/math.hpp>
#include <tt-metalium/utils/work_split.hpp>
#include <tt-metalium/workload/legacy/host_api.hpp>

#include "slice_write_device_operation_types.hpp"
#include "ttnn/operations/core/data_movement_kernel/datamovement_kernel_config.hpp"

using namespace tt::tt_metal;

namespace ttnn::experimental::prim {

namespace {
namespace tiled_interleaved {

// Cap per-core L1 DFB half-buffer bytes (16 KiB max double-buffered) and tiles per NOC barrier.
constexpr uint32_t kTargetHalfBufferBytes = 8192;
constexpr uint32_t kMaxBurstTiles = 4;

// Names shared by the spec and the run args; the cache-hit override rebuilds the run args.
const DFBSpecName kInDfb{"in"};
const TensorParamName kInput{"input"};
const TensorParamName kOutput{"output"};
const KernelSpecName kReader{"reader"};
const KernelSpecName kWriter{"writer"};

uint32_t compute_dfb_entry_size(const Tensor& input_tensor, const Tensor& output_tensor, uint32_t tile_size_bytes) {
    const uint32_t alignment =
        std::max(input_tensor.mesh_buffer().alignment(), output_tensor.mesh_buffer().alignment());
    return tt::round_up(tile_size_bytes, alignment);
}

uint32_t compute_tiles_per_barrier(uint32_t max_tiles_per_core, uint32_t dfb_entry_size) {
    const uint32_t max_burst_tiles =
        std::clamp<uint32_t>(kTargetHalfBufferBytes / dfb_entry_size, 1u, kMaxBurstTiles);
    return std::max<uint32_t>(1u, std::min(max_tiles_per_core, max_burst_tiles));
}

}  // namespace tiled_interleaved
}  // namespace

ttnn::device_operation::ProgramArtifacts SliceWriteTiledInterleavedProgramFactory::create_program_artifacts(
    const SliceWriteParams& operation_attributes, const SliceWriteInputs& tensor_args, Tensor& tensor_return_value) {
    const auto& input = tensor_args.input;
    const auto& output = tensor_return_value;
    auto* device = input.device();

    TT_FATAL(input.buffer() != nullptr, "Input buffer should be allocated on device");
    TT_FATAL(output.buffer() != nullptr, "Output buffer should be allocated on device!");

    const auto& tile = output.tensor_spec().tile();
    const uint32_t total_input_tiles = static_cast<uint32_t>(input.physical_volume() / tile.get_tile_hw());

    const auto grid = device->compute_with_storage_grid_size();
    const CoreRangeSet total_cores(CoreRange({0, 0}, {grid.x - 1, grid.y - 1}));

    auto [num_cores, all_cores, core_group_1, core_group_2, num_tiles_per_core_group_1, num_tiles_per_core_group_2] =
        tt::tt_metal::split_work_to_cores(grid, total_input_tiles);

    const tt::DataFormat data_format = tt::tt_metal::datatype_to_dataformat_converter(input.dtype());
    const uint32_t tile_size_bytes = tile.get_tile_size(data_format);
    const uint32_t dfb_entry_size = tiled_interleaved::compute_dfb_entry_size(input, output, tile_size_bytes);
    const uint32_t max_tiles_per_core = std::max(num_tiles_per_core_group_1, num_tiles_per_core_group_2);
    const uint32_t tiles_per_barrier = tiled_interleaved::compute_tiles_per_barrier(max_tiles_per_core, dfb_entry_size);
    // Double-buffer only when at least one core runs more than one burst; single-burst cores cannot overlap bursts.
    const uint32_t num_buffers = (max_tiles_per_core > tiles_per_barrier) ? 2u : 1u;

    Group<DataflowBufferSpec> dataflow_buffers;
    dataflow_buffers.push_back(DataflowBufferSpec{
        .unique_id = tiled_interleaved::kInDfb,
        .entry_size = dfb_entry_size,
        .num_entries = tiles_per_barrier * num_buffers,
        .data_format_metadata = data_format,
    });

    const uint32_t num_dims = static_cast<uint32_t>(input.padded_shape().rank());

    KernelSpec reader_kernel{
        .unique_id = tiled_interleaved::kReader,
        .source =
            "ttnn/cpp/ttnn/operations/experimental/slice_write/device/kernels/dataflow/"
            "slice_write_reader_interleaved.cpp",
        .dfb_bindings = {DFBBinding{
            .dfb_spec_name = tiled_interleaved::kInDfb,
            .accessor_name = "in0",
            .endpoint_type = DFBEndpointType::PRODUCER,
        }},
        .tensor_bindings = {TensorBinding{.tensor_parameter_name = tiled_interleaved::kInput, .accessor_name = "src"}},
        .compile_time_args = {{"page_offset", 0u}},
        .runtime_arg_schema =
            {.runtime_arg_names =
                 {"stick_size",
                  "stick_size_offset",
                  "num_sticks_per_core",
                  "num_sticks_per_core_read",
                  "num_read_per_barrier",
                  "start_id"}},
        .hw_config = ttnn::create_reader_datamovement_config(),
    };

    KernelSpec writer_kernel{
        .unique_id = tiled_interleaved::kWriter,
        .source =
            "ttnn/cpp/ttnn/operations/experimental/slice_write/device/kernels/dataflow/"
            "slice_write_writer_interleaved.cpp",
        .dfb_bindings = {DFBBinding{
            .dfb_spec_name = tiled_interleaved::kInDfb,
            .accessor_name = "out0",
            .endpoint_type = DFBEndpointType::CONSUMER,
        }},
        .tensor_bindings = {TensorBinding{.tensor_parameter_name = tiled_interleaved::kOutput, .accessor_name = "dst"}},
        .compile_time_args = {{"page_offset", 0u}},
        .runtime_arg_schema =
            {
                .runtime_arg_names =
                    {"output_stick_size",
                     "input_stick_size",
                     "stick_size_offset",
                     "num_dims",
                     "start_id",
                     "num_sticks_per_core",
                     "num_sticks_per_core_read",
                     "num_read_per_barrier",
                     "dst_page_offset"},
                .runtime_array_args = {{.name = "per_dim_args", .size = 3 * num_dims}},
            },
        .hw_config = ttnn::create_writer_datamovement_config(),
    };

    Group<KernelSpec> kernels;
    kernels.push_back(std::move(reader_kernel));
    kernels.push_back(std::move(writer_kernel));

    ProgramSpec spec{
        .name = "slice_write_tiled_interleaved",
        .kernels = std::move(kernels),
        .dataflow_buffers = std::move(dataflow_buffers),
        .tensor_parameters =
            {
                TensorParameter{.unique_id = tiled_interleaved::kInput, .spec = input.tensor_spec()},
                TensorParameter{.unique_id = tiled_interleaved::kOutput, .spec = output.tensor_spec()},
            },
        .work_units = {WorkUnitSpec{
            .name = "slice_write_tiled_interleaved",
            .kernels = {tiled_interleaved::kReader, tiled_interleaved::kWriter},
            .target_nodes = total_cores,
        }},
    };

    return ttnn::device_operation::ProgramArtifacts{
        .spec = std::move(spec),
        .run_params = override_runtime_arguments(operation_attributes, tensor_args, tensor_return_value)};
}

ProgramRunArgs SliceWriteTiledInterleavedProgramFactory::override_runtime_arguments(
    const SliceWriteParams& operation_attributes,
    const SliceWriteInputs& tensor_args,
    Tensor& tensor_return_value,
    const std::optional<ttnn::MeshCoordinate>& /*coord*/) {
    const auto& input = tensor_args.input;
    const auto& output = tensor_return_value;
    TT_FATAL(input.buffer() != nullptr, "Input buffer should be allocated on device");
    TT_FATAL(output.buffer() != nullptr, "Output buffer should be allocated on device!");

    const auto& input_padded = input.padded_shape();
    const auto& output_padded = output.padded_shape();
    const auto& output_tensor_start = operation_attributes.slice_start;
    const uint32_t num_dims = static_cast<uint32_t>(input_padded.rank());

    const auto& tile = output.tensor_spec().tile();
    const uint32_t tile_h = tile.get_height();
    const uint32_t tile_w = tile.get_width();
    const uint32_t total_input_tiles = static_cast<uint32_t>(input.physical_volume() / tile.get_tile_hw());

    const auto grid = input.device()->compute_with_storage_grid_size();
    const uint32_t num_cores_total = grid.x * grid.y;

    auto [num_cores, all_cores, core_group_1, core_group_2, num_tiles_per_core_group_1, num_tiles_per_core_group_2] =
        tt::tt_metal::split_work_to_cores(grid, total_input_tiles);

    const tt::DataFormat data_format = tt::tt_metal::datatype_to_dataformat_converter(input.dtype());
    const uint32_t tile_size_bytes = tile.get_tile_size(data_format);
    const uint32_t dfb_entry_size = tiled_interleaved::compute_dfb_entry_size(input, output, tile_size_bytes);
    const uint32_t max_tiles_per_core = std::max(num_tiles_per_core_group_1, num_tiles_per_core_group_2);
    const uint32_t tiles_per_barrier = tiled_interleaved::compute_tiles_per_barrier(max_tiles_per_core, dfb_entry_size);

    // Dimensions ordered innermost-first: inner_dim=0 is W (tiles), inner_dim=1 is H (tiles), >=2 are outer dims.
    std::vector<uint32_t> in_tiles(num_dims);
    std::vector<uint32_t> out_tiles(num_dims);
    std::vector<uint32_t> start_tiles(num_dims);
    in_tiles[0] = input_padded[-1] / tile_w;
    in_tiles[1] = input_padded[-2] / tile_h;
    out_tiles[0] = output_padded[-1] / tile_w;
    out_tiles[1] = output_padded[-2] / tile_h;
    start_tiles[0] = output_tensor_start[-1] / tile_w;
    start_tiles[1] = output_tensor_start[-2] / tile_h;
    for (uint32_t inner_dim = 2; inner_dim < num_dims; ++inner_dim) {
        const uint32_t dim_idx = num_dims - 1 - inner_dim;
        in_tiles[inner_dim] = input_padded[dim_idx];
        out_tiles[inner_dim] = output_padded[dim_idx];
        start_tiles[inner_dim] = output_tensor_start[dim_idx];
    }

    std::vector<uint32_t> out_stride(num_dims);
    std::vector<uint32_t> per_dim_args(3 * num_dims, 0u);
    out_stride[0] = 1;
    for (uint32_t inner_dim = 1; inner_dim < num_dims; ++inner_dim) {
        out_stride[inner_dim] = out_stride[inner_dim - 1] * out_tiles[inner_dim - 1];
    }
    for (uint32_t inner_dim = 0; inner_dim < num_dims; ++inner_dim) {
        per_dim_args[inner_dim] = in_tiles[inner_dim];
        per_dim_args[num_dims + inner_dim] = (out_tiles[inner_dim] - in_tiles[inner_dim]) * out_stride[inner_dim];
    }

    KernelRunArgs reader_run_args{.kernel = tiled_interleaved::kReader};
    KernelRunArgs writer_run_args{.kernel = tiled_interleaved::kWriter};
    uint32_t tiles_assigned = 0;
    for (uint32_t core_idx = 0; core_idx < num_cores_total; ++core_idx) {
        const CoreCoord core = {core_idx / grid.y, core_idx % grid.y};
        uint32_t num_tiles_this_core = 0;
        if (core_group_1.contains(core)) {
            num_tiles_this_core = num_tiles_per_core_group_1;
        } else if (core_group_2.contains(core)) {
            num_tiles_this_core = num_tiles_per_core_group_2;
        }

        const uint32_t num_iters = tt::div_up(num_tiles_this_core, tiles_per_barrier);
        uint32_t dst_start_tile_id = 0;
        if (num_tiles_this_core > 0) {
            uint32_t remaining_tiles = tiles_assigned;
            for (uint32_t inner_dim = 0; inner_dim < num_dims; ++inner_dim) {
                const uint32_t coord_in_dim = remaining_tiles % in_tiles[inner_dim];
                remaining_tiles /= in_tiles[inner_dim];
                per_dim_args[(2 * num_dims) + inner_dim] = coord_in_dim;
                dst_start_tile_id += (start_tiles[inner_dim] + coord_in_dim) * out_stride[inner_dim];
            }
        } else {
            std::fill(per_dim_args.begin() + (2 * num_dims), per_dim_args.end(), 0u);
        }

        AddRuntimeArgsForNode(
            reader_run_args.runtime_arg_values,
            core,
            {{"stick_size", tile_size_bytes},
             {"stick_size_offset", dfb_entry_size},
             {"num_sticks_per_core", num_tiles_this_core},
             {"num_sticks_per_core_read", num_iters},
             {"num_read_per_barrier", tiles_per_barrier},
             {"start_id", tiles_assigned}});
        AddRuntimeArgsForNode(
            writer_run_args.runtime_arg_values,
            core,
            {{"output_stick_size", tile_size_bytes},
             {"input_stick_size", tile_size_bytes},
             {"stick_size_offset", dfb_entry_size},
             {"num_dims", num_dims},
             {"start_id", dst_start_tile_id},
             {"num_sticks_per_core", num_tiles_this_core},
             {"num_sticks_per_core_read", num_iters},
             {"num_read_per_barrier", tiles_per_barrier},
             {"dst_page_offset", 0u}});
        writer_run_args.runtime_array_arg_values["per_dim_args"][core] = per_dim_args;
        tiles_assigned += num_tiles_this_core;
    }

    ProgramRunArgs run_args;
    run_args.kernel_run_args = {std::move(reader_run_args), std::move(writer_run_args)};
    run_args.tensor_args = {
        {tiled_interleaved::kInput, input.mesh_tensor()}, {tiled_interleaved::kOutput, output.mesh_tensor()}};
    return run_args;
}

}  // namespace ttnn::experimental::prim
