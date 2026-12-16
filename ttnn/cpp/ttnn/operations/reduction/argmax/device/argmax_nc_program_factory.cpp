// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#include "argmax_nc_device_operation.hpp"

#include <tt-metalium/workload/run_args/program_run_args.hpp>
#include <tt-metalium/workload/specification/program_spec.hpp>
#include <tt-metalium/workload/legacy/host_api.hpp>
#include <tt-metalium/data_formats/tile_constants.hpp>
#include <tt-metalium/utils/work_split.hpp>

#include "ttnn/operations/core/data_movement_kernel/datamovement_kernel_config.hpp"

#include <utility>
#include <vector>

namespace ttnn::prim {

using namespace tt;
using namespace tt::constants;
using namespace tt::tt_metal;

namespace {

// Returns {inner_tile_size, reduce_tile_size} for a TILE-layout input reducing along `dim`.
//   inner_tile_size  = product of tile counts of dims strictly inside `dim`
//                      (i.e. dims dim+1 .. rank-3) * Ht * Wt
//                    = number of output tiles per "slab" (one value of dim[dim])
//   reduce_tile_size = shape[dim] * inner_tile_size
//                    = stride between input tiles along the reduced dim,
//                      for the base `output_tile_id` inside the slab.
template <typename ShapeT>
std::pair<uint32_t, uint32_t> extract_nc_strides(const ShapeT& padded_shape, int32_t dim) {
    const int32_t rank = static_cast<int32_t>(padded_shape.rank());
    const uint32_t Wt = padded_shape[rank - 1] / TILE_WIDTH;
    const uint32_t Ht = padded_shape[rank - 2] / TILE_HEIGHT;

    uint32_t inner_dims_product = 1;
    for (int32_t i = dim + 1; i < rank - 2; ++i) {
        inner_dims_product *= padded_shape[i];
    }

    const uint32_t inner_tile_size = inner_dims_product * Ht * Wt;
    const uint32_t reduce_dim = padded_shape[dim];
    const uint32_t reduce_tile_size = reduce_dim * inner_tile_size;
    return {inner_tile_size, reduce_tile_size};
}

}  // namespace

ttnn::device_operation::ProgramArtifacts ArgMaxNCProgramFactory::create_program_artifacts(
    const ArgMaxNCParams& operation_attributes, const ArgMaxNCInputs& tensor_args, Tensor& tensor_return_value) {
    auto* device = tensor_args.input.device();

    const auto& input = tensor_args.input.mesh_tensor();
    const auto& output = tensor_return_value.mesh_tensor();

    const auto& input_shape = input.padded_shape();
    const int32_t rank = static_cast<int32_t>(input_shape.rank());
    const int32_t normalized_dim =
        operation_attributes.dim < 0 ? operation_attributes.dim + rank : operation_attributes.dim;

    const auto [inner_tile_size, reduce_tile_size] = extract_nc_strides(input_shape, normalized_dim);
    const uint32_t num_reduce_tiles = input_shape[normalized_dim];
    const uint32_t num_output_tiles = output.physical_volume() / TILE_HW;

    const DataFormat input_data_format = datatype_to_dataformat_converter(input.dtype());
    // Indices live entirely in DST: the compute kernel materializes them as
    // uint32 via fill_tile_int<UInt32> rather than staging them through a DFB.
    // The uint32 result is packed straight to the UInt32 output DFB (no typecast).
    const DataFormat output_data_format = datatype_to_dataformat_converter(output.dtype());

    const uint32_t input_tile_size = tile_size(input_data_format);
    const uint32_t output_tile_size = tile_size(output_data_format);

    // packer_l1_acc is irrelevant here: argmax packs a single index result per
    // output tile, there is nothing to accumulate across passes.
    [[maybe_unused]] auto [math_fidelity, math_approx_mode, fp32_dest_acc_en, packer_l1_acc, dst_full_sync_en] =
        get_compute_kernel_config_args(device->arch(), operation_attributes.compute_kernel_config);
    // We need 32-bit DST to hold uint32 indices in registers.
    fp32_dest_acc_en = true;

    // Split work across cores.
    const auto grid = device->compute_with_storage_grid_size();
    const uint32_t num_cores_x = grid.x;
    const bool use_sub_core_grids = operation_attributes.sub_core_grids.has_value();
    auto
        [num_cores_to_be_used,
         all_cores,
         core_group_1,
         core_group_2,
         num_tiles_per_core_group_1,
         num_tiles_per_core_group_2] =
            use_sub_core_grids ? split_work_to_cores(*operation_attributes.sub_core_grids, num_output_tiles)
                               : split_work_to_cores(grid, num_output_tiles, /*row_wise=*/true);

    // Dataflow buffers (double-buffered input so the compute kernel can overlap with reader).
    constexpr uint32_t input_dfb_depth = 2;
    constexpr uint32_t output_dfb_depth = 2;

    // Resource names. Declared function-locally: the argmax factories share a unity-build
    // translation unit, and namespace-scope `const` objects would collide by name there.
    const KernelSpecName READER{"reader"};
    const KernelSpecName WRITER{"writer"};
    const KernelSpecName COMPUTE_GROUP_1{"compute_group_1"};
    const KernelSpecName COMPUTE_GROUP_2{"compute_group_2"};
    const DFBSpecName SRC{"src"};  // legacy CBIndex::c_0
    const DFBSpecName OUT{"out"};  // legacy CBIndex::c_16
    const TensorParamName INPUT{"input"};
    const TensorParamName OUTPUT{"output"};

    DataflowBufferSpec src_dfb{
        .unique_id = SRC,
        .entry_size = input_tile_size,
        .num_entries = input_dfb_depth,
        .data_format_metadata = input_data_format,
    };
    DataflowBufferSpec out_dfb{
        .unique_id = OUT,
        .entry_size = output_tile_size,
        .num_entries = output_dfb_depth,
        .data_format_metadata = output_data_format,
    };

    // Kernels
    const auto* const reader_kernel_file =
        "ttnn/cpp/ttnn/operations/reduction/argmax/device/kernels/reader_argmax_nc.cpp";
    const auto* const writer_kernel_file =
        "ttnn/cpp/ttnn/operations/reduction/argmax/device/kernels/writer_argmax_nc.cpp";
    const auto* const compute_kernel_file =
        "ttnn/cpp/ttnn/operations/reduction/argmax/device/kernels/argmax_nc_compute.cpp";

    KernelSpec reader_kernel{
        .unique_id = READER,
        .source = reader_kernel_file,
        .dfb_bindings = {DFBBinding{
            .dfb_spec_name = SRC, .accessor_name = "in0", .endpoint_type = DFBEndpointType::PRODUCER}},
        .tensor_bindings = {TensorBinding{.tensor_parameter_name = INPUT, .accessor_name = "input"}},
        .runtime_arg_schema =
            {.runtime_arg_names =
                 {"num_output_tiles",
                  "start_id",
                  "num_reduce_tiles",
                  "reduce_tile_size",
                  "inner_tile_size",
                  "dim_is_zero"}},
        .hw_config = ttnn::create_reader_datamovement_config(),
    };

    KernelSpec writer_kernel{
        .unique_id = WRITER,
        .source = writer_kernel_file,
        .dfb_bindings = {DFBBinding{
            .dfb_spec_name = OUT, .accessor_name = "out0", .endpoint_type = DFBEndpointType::CONSUMER}},
        .tensor_bindings = {TensorBinding{.tensor_parameter_name = OUTPUT, .accessor_name = "output"}},
        .runtime_arg_schema = {.runtime_arg_names = {"num_output_tiles", "start_id"}},
        .hw_config = ttnn::create_writer_datamovement_config(),
    };

    // Route the unpacker directly to DST for the fp32 value DFB so 32-bit precision
    // is preserved end-to-end. Without this, `copy_tile` funnels data through SrcA
    // (bf16 precision) and the argmax picks a different index than torch whenever
    // two bf16-rounded values tie but their fp32 originals differ. bf16 inputs
    // don't need the override — bf16 unpack widens into the full 32-bit DST slot
    // on its own.
    ComputeHardwareConfig::ComputeUnpackModes unpack_modes;
    if (input_data_format == DataFormat::Float32) {
        unpack_modes.emplace(SRC, UnpackMode::UnpackToDest);
    }

    auto make_compute_kernel = [&](const KernelSpecName& id, uint32_t ntiles_per_core) {
        KernelSpec compute_kernel{
            .unique_id = id,
            .source = compute_kernel_file,
            .compiler_options = {.opt_level = KernelBuildOptLevel::O3},
            .dfb_bindings =
                {DFBBinding{.dfb_spec_name = SRC, .accessor_name = "val", .endpoint_type = DFBEndpointType::CONSUMER},
                 DFBBinding{.dfb_spec_name = OUT, .accessor_name = "out", .endpoint_type = DFBEndpointType::PRODUCER}},
            .compile_time_args = {{"num_output_tiles", ntiles_per_core}, {"num_reduce_tiles", num_reduce_tiles}},
            .hw_config =
                ComputeHardwareConfig{
                    .fpu_math_fidelity = math_fidelity,
                    .sfpu_precision_mode = math_approx_mode ? Precision::Approximate : Precision::Precise,
                    .enable_32_bit_dest = fp32_dest_acc_en,
                    .double_buffer_dest = !dst_full_sync_en,
                    .unpack_modes = unpack_modes,
                },
        };
        if (fp32_dest_acc_en) {
            compute_kernel.compiler_options.defines.emplace("FP32_DEST_ACC_EN", "1");
        }
        return compute_kernel;
    };

    // Runtime args per core.
    std::vector<CoreCoord> ordered_cores;
    ordered_cores.reserve(num_cores_to_be_used);
    if (use_sub_core_grids) {
        for (const auto& range : all_cores.ranges()) {
            for (auto y = range.start_coord.y; y <= range.end_coord.y; ++y) {
                for (auto x = range.start_coord.x; x <= range.end_coord.x; ++x) {
                    ordered_cores.emplace_back(x, y);
                }
            }
        }
    } else {
        for (uint32_t i = 0; i < num_cores_to_be_used; ++i) {
            ordered_cores.emplace_back(i % num_cores_x, i / num_cores_x);
        }
    }

    const uint32_t dim_is_zero = (normalized_dim == 0) ? 1u : 0u;

    KernelRunArgs reader_run_args{.kernel = READER};
    KernelRunArgs writer_run_args{.kernel = WRITER};

    uint32_t tile_offset = 0;
    for (uint32_t i = 0; i < num_cores_to_be_used; ++i) {
        const CoreCoord& core = ordered_cores[i];
        uint32_t num_tiles_this_core = 0;
        if (core_group_1.contains(core)) {
            num_tiles_this_core = num_tiles_per_core_group_1;
        } else if (core_group_2.contains(core)) {
            num_tiles_this_core = num_tiles_per_core_group_2;
        } else {
            TT_THROW("argmax_nc: core not in any core group");
        }

        AddRuntimeArgsForNode(
            reader_run_args.runtime_arg_values,
            core,
            {{"num_output_tiles", num_tiles_this_core},
             {"start_id", tile_offset},
             {"num_reduce_tiles", num_reduce_tiles},
             {"reduce_tile_size", reduce_tile_size},
             {"inner_tile_size", inner_tile_size},
             {"dim_is_zero", dim_is_zero}});

        AddRuntimeArgsForNode(
            writer_run_args.runtime_arg_values,
            core,
            {{"num_output_tiles", num_tiles_this_core}, {"start_id", tile_offset}});

        tile_offset += num_tiles_this_core;
    }

    Group<KernelSpec> kernels = {std::move(reader_kernel), std::move(writer_kernel)};
    Group<WorkUnitSpec> work_units;
    if (!core_group_1.ranges().empty()) {
        kernels.push_back(make_compute_kernel(COMPUTE_GROUP_1, num_tiles_per_core_group_1));
        work_units.push_back(WorkUnitSpec{
            .name = "argmax_nc_group_1", .kernels = {READER, WRITER, COMPUTE_GROUP_1}, .target_nodes = core_group_1});
    }
    if (!core_group_2.ranges().empty()) {
        kernels.push_back(make_compute_kernel(COMPUTE_GROUP_2, num_tiles_per_core_group_2));
        work_units.push_back(WorkUnitSpec{
            .name = "argmax_nc_group_2", .kernels = {READER, WRITER, COMPUTE_GROUP_2}, .target_nodes = core_group_2});
    }

    ProgramSpec spec{
        .name = "argmax_nc",
        .kernels = std::move(kernels),
        .dataflow_buffers = {std::move(src_dfb), std::move(out_dfb)},
        .tensor_parameters =
            {
                TensorParameter{.unique_id = INPUT, .spec = input.tensor_spec()},
                TensorParameter{.unique_id = OUTPUT, .spec = output.tensor_spec()},
            },
        .work_units = std::move(work_units),
    };

    // The compute kernels have no runtime args, so they need no KernelRunArgs entry.
    ProgramRunArgs run_args;
    run_args.kernel_run_args = {std::move(reader_run_args), std::move(writer_run_args)};
    run_args.tensor_args = {
        {INPUT, input},
        {OUTPUT, output},
    };

    return ttnn::device_operation::ProgramArtifacts{.spec = std::move(spec), .run_params = std::move(run_args)};
}

}  // namespace ttnn::prim
