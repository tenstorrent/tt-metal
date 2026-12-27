// SPDX-FileCopyrightText: © 2025 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#include "ttnn/operations/data_movement/slice/device/slice_device_operation.hpp"
#include "ttnn/operations/data_movement/slice/device/slice_program_factory_tile_tensor_args.hpp"

#include "ttnn/operations/data_movement/slice/device/slice_program_factory_tile.hpp"
#include "ttnn/operations/data_movement/slice/device/slice_metal2_names.hpp"

#include <algorithm>
#include <optional>
#include <tt-metalium/workload/mesh_workload.hpp>
#include <span>
#include <tt-metalium/utils/work_split.hpp>
#include <tt-metalium/data_formats/tile_constants.hpp>
#include <tt-metalium/workload/specification/program_spec.hpp>
#include <tt-metalium/workload/run_args/program_run_args.hpp>

#include "ttnn/operations/core/data_movement_kernel/datamovement_kernel_config.hpp"
#include "ttnn/operations/data_movement/common/common.hpp"

using namespace tt::constants;
using namespace tt::tt_metal;

namespace ttnn::prim {

ttnn::device_operation::ProgramArtifacts SliceTileTensorArgsProgramFactory::create_program_artifacts(
    const SliceParams& args, const SliceInputs& tensor_args, Tensor& output) {
    using namespace ttnn::prim::slice_metal2;

    const auto& input_tensor = tensor_args.input;
    const auto& start_tensor = tensor_args.start_tensor.value();
    const auto& end_tensor = tensor_args.end_tensor.value();
    tt::tt_metal::distributed::MeshDevice* device = input_tensor.device();

    uint32_t num_unpadded_tiles = output.physical_volume() / TILE_HW;

    auto compute_with_storage_grid_size = device->compute_with_storage_grid_size();
    auto [num_cores, all_cores, core_group_1, core_group_2, num_tiles_per_core_group_1, num_tiles_per_core_group_2] =
        args.sub_core_grids.has_value()
            ? tt::tt_metal::split_work_to_cores(args.sub_core_grids.value(), num_unpadded_tiles)
            : tt::tt_metal::split_work_to_cores(compute_with_storage_grid_size, num_unpadded_tiles);

    TT_FATAL(input_tensor.is_allocated(), "Input buffer should be allocated on device!");
    TT_FATAL(start_tensor.is_allocated(), "Start buffer should be allocated on device!");
    TT_FATAL(end_tensor.is_allocated(), "End buffer should be allocated on device!");
    TT_FATAL(output.is_allocated(), "Output buffer should be allocated on device!");

    tt::DataFormat dfb_data_format =
        ttnn::operations::data_movement::get_slice_dfb_data_format(input_tensor.dtype(), device->arch());
    uint32_t single_tile_size = tt::tile_size(dfb_data_format);

    constexpr uint32_t num_input_tiles = 2;

    DataflowBufferSpec dfb_in{
        .unique_id = TA_IN,
        .entry_size = single_tile_size,
        .num_entries = num_input_tiles,
        .data_format_metadata = dfb_data_format,
    };
    std::uint32_t num_dims = static_cast<std::uint32_t>(input_tensor.padded_shape().rank());

    // The reader reads only the num_dims indices from page 0 of each index tensor, not a whole tile (#69788).
    const uint32_t start_read_bytes =
        ttnn::operations::data_movement::slice_index_tensor_read_bytes(start_tensor, num_dims, "start");
    const uint32_t end_read_bytes =
        ttnn::operations::data_movement::slice_index_tensor_read_bytes(end_tensor, num_dims, "end");

    // The reader reads the start index tensor and then the end index tensor into this region, copying
    // the indices out after each read. It is private to the reader and carries nothing between kernels,
    // so it is a scratchpad.
    ScratchpadSpec tensor_scratch{
        .unique_id = TA_TENSOR,
        .size_per_node = std::max(start_read_bytes, end_read_bytes),
    };
    auto tile_shape = input_tensor.tensor_spec().tile().get_tile_shape();
    uint32_t tile_width = tile_shape[1];
    uint32_t tile_height = tile_shape[0];

    // The reader walks a per-dimension tile-index odometer, incrementing it in place as it advances
    // through the source. The host seeds it with this core's starting position (the `id_per_dim`
    // vararg block below); the kernel copies that seed into this scratchpad and mutates it there.
    ScratchpadSpec id_per_dim_scratch{
        .unique_id = TA_ID_PER_DIM,
        .size_per_node = num_dims * static_cast<uint32_t>(sizeof(uint32_t)),
    };

    // Reader common runtime args layout (matches kernel):
    //   [num_unpadded_per_dim..., num_padded_per_dim..., input_shape...]
    // The three tensor base addresses are bindings, not arguments.
    const auto& input_shape = input_tensor.padded_shape();
    const auto& output_shape = output.padded_shape();
    uint32_t num_unpadded_Xt = output_shape[-1] / TILE_WIDTH;
    uint32_t num_total_Xt = input_shape[-1] / TILE_WIDTH;
    uint32_t num_padded_Xt = num_total_Xt - num_unpadded_Xt;
    uint32_t num_unpadded_Yt = output_shape[-2] / TILE_HEIGHT;
    uint32_t num_total_Yt = input_shape[-2] / TILE_HEIGHT;
    uint32_t num_padded_Yt = (num_total_Yt - num_unpadded_Yt) * num_total_Xt;

    std::vector<uint32_t> accumulated_total_per_dim(num_dims);
    accumulated_total_per_dim[0] = num_total_Xt;
    accumulated_total_per_dim[1] = num_total_Yt * num_total_Xt;

    std::vector<uint32_t> reader_common_dims(num_dims * 3);
    std::span<uint32_t> reader_common_dims_view{reader_common_dims};
    auto num_unpadded_tiles_per_dim = reader_common_dims_view.subspan(0, num_dims);
    auto num_padded_tiles_per_dim = reader_common_dims_view.subspan(num_dims, num_dims);
    auto input_shape_args = reader_common_dims_view.subspan(num_dims * 2, num_dims);
    num_unpadded_tiles_per_dim[0] = num_unpadded_Xt;
    num_unpadded_tiles_per_dim[1] = num_unpadded_Yt;
    num_padded_tiles_per_dim[0] = num_padded_Xt;
    num_padded_tiles_per_dim[1] = num_padded_Yt;
    for (int32_t i = 2; i < static_cast<int32_t>(num_dims); ++i) {
        uint32_t num_unpadded_dim = output_shape[-(i + 1)];
        uint32_t num_total_dim = input_shape[-(i + 1)];
        uint32_t num_padded_dim = (num_total_dim - num_unpadded_dim) * accumulated_total_per_dim[i - 1];
        num_unpadded_tiles_per_dim[i] = num_unpadded_dim;
        num_padded_tiles_per_dim[i] = num_padded_dim;
        accumulated_total_per_dim[i] = num_total_dim * accumulated_total_per_dim[i - 1];
    }
    for (int32_t i = 0; i < static_cast<int32_t>(num_dims); ++i) {
        input_shape_args[i] = input_shape[i];
    }

    constexpr uint32_t start_offset = 0;

    KernelSpec reader{
        .unique_id = TA_READER,
        .source =
            "ttnn/cpp/ttnn/operations/data_movement/slice/device/kernels/dataflow/"
            "reader_unary_unpad_dims_interleaved_start_id_tensor_args.cpp",
        .dfb_bindings =
            {
                DFBBinding{
                    .dfb_spec_name = TA_IN,
                    .accessor_name = "in",
                    .endpoint_type = DFBEndpointType::PRODUCER,
                },
            },
        .scratchpad_bindings =
            {
                ScratchpadBinding{
                    .scratchpad_spec_name = TA_ID_PER_DIM,
                    .accessor_name = "id_per_dim",
                },
                ScratchpadBinding{
                    .scratchpad_spec_name = TA_TENSOR,
                    .accessor_name = "tensor",
                },
            },
        .tensor_bindings =
            {
                TensorBinding{
                    .tensor_parameter_name = INPUT,
                    .accessor_name = "src",
                },
                TensorBinding{
                    .tensor_parameter_name = START_TENSOR,
                    .accessor_name = "start",
                },
                TensorBinding{
                    .tensor_parameter_name = END_TENSOR,
                    .accessor_name = "end",
                },
            },
        .compile_time_args =
            {
                {"num_dims", num_dims},
                {"tile_width", tile_width},
                {"tile_height", tile_height},
                {"start_read_bytes", start_read_bytes},
                {"end_read_bytes", end_read_bytes},
            },
        .runtime_arg_schema =
            {
                .runtime_arg_names = {"start_id", "num_tiles"},
            },
        .hw_config = ttnn::create_reader_datamovement_config(),
        .advanced_options =
            {
                // Per-core: the id_per_dim seed.
                .num_runtime_varargs = num_dims,
                // Broadcast: num_unpadded_tiles, num_padded_tiles, input_shape — one entry per
                // dimension each.
                .num_common_runtime_varargs = num_dims * 3,
            },
    };

    // The Metal 2.0 fork of eltwise/unary's shared interleaved writer. Its binding and argument
    // names (dfb::out, tensor::dst, num_pages, start_id) are the fork's interface, inherited here.
    KernelSpec writer{
        .unique_id = TA_WRITER,
        .source =
            "ttnn/cpp/ttnn/operations/eltwise/unary/device/kernels/dataflow/"
            "writer_unary_interleaved_start_id_metal2.cpp",
        .dfb_bindings =
            {
                DFBBinding{
                    .dfb_spec_name = TA_IN,
                    .accessor_name = "out",
                    .endpoint_type = DFBEndpointType::CONSUMER,
                },
            },
        .tensor_bindings =
            {
                TensorBinding{
                    .tensor_parameter_name = OUTPUT,
                    .accessor_name = "dst",
                },
            },
        .runtime_arg_schema =
            {
                .runtime_arg_names = {"num_pages", "start_id"},
            },
        .hw_config = ttnn::create_writer_datamovement_config(),
    };

    // Reader per-core: start_id, num_tiles, and the id_per_dim seed.
    // Writer per-core: num_pages, start_id.
    KernelRunArgs reader_run_args{.kernel = TA_READER};
    KernelRunArgs writer_run_args{.kernel = TA_WRITER};
    reader_run_args.advanced_options.common_runtime_varargs = reader_common_dims;

    uint32_t num_tiles_written = 0;
    for (const auto& core : corerange_to_cores(all_cores)) {
        uint32_t num_tiles_per_core;
        if (core_group_1.contains(core)) {
            num_tiles_per_core = num_tiles_per_core_group_1;
        } else if (core_group_2.contains(core)) {
            num_tiles_per_core = num_tiles_per_core_group_2;
        } else {
            // no-op core (num_tiles == 0 → address unused, but bound for a uniform arg layout)
            AddRuntimeArgsForNode(reader_run_args.runtime_arg_values, core, {{"start_id", 0u}, {"num_tiles", 0u}});
            reader_run_args.advanced_options.runtime_varargs[core] = std::vector<uint32_t>(num_dims, 0u);
            AddRuntimeArgsForNode(writer_run_args.runtime_arg_values, core, {{"num_pages", 0u}, {"start_id", 0u}});
            continue;
        }

        std::vector<uint32_t> id_per_dim(num_dims);
        id_per_dim[0] = num_tiles_written % num_unpadded_tiles_per_dim[0];
        uint32_t unpadded_written = num_tiles_written / num_unpadded_tiles_per_dim[0];
        uint32_t start_id = id_per_dim[0] + start_offset;
        for (uint32_t j = 1; j < num_dims; ++j) {
            id_per_dim[j] = unpadded_written % num_unpadded_tiles_per_dim[j];
            unpadded_written = unpadded_written / num_unpadded_tiles_per_dim[j];
            start_id += id_per_dim[j] * accumulated_total_per_dim[j - 1];
        }

        AddRuntimeArgsForNode(
            reader_run_args.runtime_arg_values, core, {{"start_id", start_id}, {"num_tiles", num_tiles_per_core}});
        reader_run_args.advanced_options.runtime_varargs[core] = std::move(id_per_dim);

        AddRuntimeArgsForNode(
            writer_run_args.runtime_arg_values,
            core,
            {{"num_pages", num_tiles_per_core}, {"start_id", num_tiles_written}});

        num_tiles_written += num_tiles_per_core;
    }

    ProgramSpec spec{
        .name = "slice_tile_tensor_args",
        .kernels = {std::move(reader), std::move(writer)},
        .dataflow_buffers = {std::move(dfb_in)},
        .scratchpads = {std::move(id_per_dim_scratch), std::move(tensor_scratch)},
        .tensor_parameters =
            {
                TensorParameter{.unique_id = INPUT, .spec = input_tensor.tensor_spec()},
                TensorParameter{.unique_id = START_TENSOR, .spec = start_tensor.tensor_spec()},
                TensorParameter{.unique_id = END_TENSOR, .spec = end_tensor.tensor_spec()},
                TensorParameter{.unique_id = OUTPUT, .spec = output.tensor_spec()},
            },
        .work_units =
            {
                WorkUnitSpec{
                    .name = "main",
                    .kernels = {TA_READER, TA_WRITER},
                    .target_nodes = all_cores,
                },
            },
    };

    ProgramRunArgs run_args;
    run_args.kernel_run_args = {std::move(reader_run_args), std::move(writer_run_args)};
    run_args.tensor_args = {
        {INPUT, input_tensor.mesh_tensor()},
        {START_TENSOR, start_tensor.mesh_tensor()},
        {END_TENSOR, end_tensor.mesh_tensor()},
        {OUTPUT, output.mesh_tensor()},
    };

    return ttnn::device_operation::ProgramArtifacts{
        .spec = std::move(spec),
        .run_params = std::move(run_args),
    };
}

SliceTileTensorArgsProgramFactory::cached_program_t SliceTileTensorArgsProgramFactory::create(
    const SliceParams& args, const SliceInputs& tensor_args, Tensor& output) {
    auto artifacts = create_program_artifacts(args, tensor_args, output);
    tt::tt_metal::Program program(*tensor_args.input.device(), artifacts.spec);
    program.set_program_run_args(artifacts.run_params);
    // Geometry is keyed; start/end values remain device-side controls. Retain owned scalar maps,
    // not non-owning references to the tensors used on the cache miss.
    artifacts.run_params.tensor_args.clear();
    return {std::move(program), {.run_args = std::move(artifacts.run_params)}};
}

void SliceTileTensorArgsProgramFactory::override_runtime_arguments(
    cached_program_t& cached_program, const SliceParams& /*args*/, const SliceInputs& tensor_args, Tensor& output) {
    using namespace ttnn::prim::slice_metal2;
    auto& run_args = cached_program.shared_variables.run_args;
    run_args.tensor_args = {
        {INPUT, tensor_args.input.mesh_tensor()},
        {OUTPUT, output.mesh_tensor()},
        {START_TENSOR, tensor_args.start_tensor.value().mesh_tensor()},
        {END_TENSOR, tensor_args.end_tensor.value().mesh_tensor()}};
    cached_program.program.update_program_run_args(run_args, ttnn::device_operation::program_args_validation_mode());
    run_args.tensor_args.clear();
}

}  // namespace ttnn::prim
