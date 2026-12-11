// SPDX-FileCopyrightText: © 2024 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#include "ttnn/operations/experimental/quasar/upsample/device/upsample_device_operation.hpp"

#include <cmath>
#include <map>
#include <string>
#include <utility>

#include <tt-metalium/data_formats/tile_constants.hpp>
#include <tt-metalium/workload/specification/program_spec.hpp>
#include <tt-metalium/workload/run_args/program_run_args.hpp>
#include <tt-metalium/utils/math.hpp>
#include <tt-metalium/utils/work_split.hpp>
#include "ttnn/operations/core/core.hpp"
#include "ttnn/operations/core/data_movement_kernel/datamovement_kernel_config.hpp"
#include "ttnn/operations/experimental/quasar/upsample/device/upsample_common.hpp"
#include "ttnn/operations/reduction/generic/device/reduce_op.hpp"
#include "ttnn/operations/sliding_window/sliding_window.hpp"

namespace ttnn::prim::qsr {

using namespace tt::tt_metal;
namespace metal2 = tt::tt_metal;

using FixedPoint = int32_t;
constexpr int32_t FIXED_POINT_SHIFT = 16;
constexpr int32_t FIXED_ONE = 1 << FIXED_POINT_SHIFT;

static FixedPoint float_to_fixed(float value) { return static_cast<FixedPoint>(value * FIXED_ONE); }

ttnn::device_operation::ProgramArtifacts UpsampleBilinearProgramFactory::create_program_artifacts(
    const UpsampleParams& operation_attributes, const Tensor& input_tensor, Tensor& output_tensor) {
    const metal2::KernelSpecName READER{"upsample_bilinear_reader"};
    const metal2::KernelSpecName WRITER{"upsample_bilinear_writer"};
    const metal2::KernelSpecName COMPUTE{"upsample_bilinear_compute"};
    const metal2::DFBSpecName HALO{"upsample_bilinear_halo"};
    const metal2::DFBSpecName TILIZE_REDUCE_0{"upsample_bilinear_tilize_reduce_0"};
    const metal2::DFBSpecName TILIZE_REDUCE_1{"upsample_bilinear_tilize_reduce_1"};
    const metal2::DFBSpecName SCALAR_1{"upsample_bilinear_scalar_1"};
    const metal2::DFBSpecName SCALAR_2{"upsample_bilinear_scalar_2"};
    const metal2::DFBSpecName OUT{"upsample_bilinear_out"};
    const metal2::TensorParamName INPUT{"upsample_bilinear_input"};
    const metal2::TensorParamName OUTPUT{"upsample_bilinear_output"};

    const ttnn::Tensor& input = input_tensor;
    const ttnn::Tensor& output = output_tensor;
    // This factory only supports integer scale factors
    TT_FATAL(
        operations::experimental::quasar::upsample::is_integer_scale(operation_attributes.scale_factor_h) &&
            operations::experimental::quasar::upsample::is_integer_scale(operation_attributes.scale_factor_w),
        "Bilinear upsample factory requires integer scale factors, got scale_h={}, scale_w={}",
        operation_attributes.scale_factor_h,
        operation_attributes.scale_factor_w);
    const uint32_t scale_factor_h = static_cast<uint32_t>(operation_attributes.scale_factor_h);
    const uint32_t scale_factor_w = static_cast<uint32_t>(operation_attributes.scale_factor_w);
    const ttnn::DeviceComputeKernelConfig& compute_kernel_config = operation_attributes.compute_kernel_config;

    // Use the sliding window config passed from upsample.cpp (contains original input dimensions)
    TT_FATAL(
        operation_attributes.sliding_window_config.has_value(),
        "Bilinear upsample requires sliding_window_config to be provided");
    const ttnn::operations::sliding_window::SlidingWindowConfig sliding_window_config =
        operation_attributes.sliding_window_config.value();

    // Extract original (pre-halo) dimensions from sliding_window_config
    // These are the TRUE dimensions, not the haloed tensor dimensions
    const uint32_t in_batch_size = sliding_window_config.batch_size;
    const uint32_t in_h = sliding_window_config.input_hw.first;
    const uint32_t in_w = sliding_window_config.input_hw.second;
    const uint32_t in_channels = sliding_window_config.channels;

    // Output dimensions
    const Shape& output_shape = output.padded_shape();
    const uint32_t out_w = output_shape[2];

    const tt::DataFormat input_cb_data_format = datatype_to_dataformat_converter(input.dtype());
    const tt::DataFormat output_cb_data_format = datatype_to_dataformat_converter(output.dtype());

    TT_FATAL(in_channels % 32 == 0, "input channels should be divisible by 32");
    // NOTE: input is assumed to have channels last format: {N, H, W, C}, {N, 1, H * W, C}, {1, 1, N * H * W, C}
    // NOTE: Bfp8_b/TILE is not yet supported
    const uint32_t input_stick_nbytes = in_channels * input.element_size();
    const uint32_t output_stick_nbytes = output_shape[-1] * output.element_size();
    TT_FATAL(input_stick_nbytes == output_stick_nbytes, "Input and output sticks should have same size");

    const std::tuple<MathFidelity, bool, bool, bool, bool> compute_config_tuple =
        get_compute_kernel_config_args(input.device()->arch(), compute_kernel_config);
    const MathFidelity math_fidelity = std::get<0>(compute_config_tuple);
    const bool math_approx_mode = std::get<1>(compute_config_tuple);
    const bool fp32_dest_acc_en = std::get<2>(compute_config_tuple);

    const ShardSpec shard_spec = input.shard_spec().value();
    const CoreRangeSet all_cores = shard_spec.grid;
    const uint32_t ncores = shard_spec.num_cores();
    const uint32_t ncores_nhw = ncores;
    constexpr uint32_t MAX_TILES_PER_REDUCTION = 8;
    uint32_t input_block_size_bytes = input_stick_nbytes;
    input_block_size_bytes =
        std::min(input_block_size_bytes, MAX_TILES_PER_REDUCTION * tt::constants::TILE_WIDTH * input.element_size());

    const ttnn::Tensor& halo_in = input;
    const std::array<uint32_t, 2> halo_shard_shape = halo_in.shard_spec().value().shape;

    const std::vector<uint32_t> op_trace_metadata =
        ttnn::operations::sliding_window::generate_op_trace_metadata_bilinear(sliding_window_config);

    metal2::ProgramSpec spec{.name = "upsample_bilinear_multicore"};

    constexpr uint32_t buffering_factor = 2;

    // input data is in a sharded CB
    const uint32_t in_cb_pagesize = input_stick_nbytes;
    const uint32_t in_cb_npages = halo_shard_shape[0];
    const uint32_t in_ntiles_c = tt::div_up(in_channels, tt::constants::TILE_WIDTH);

    spec.dataflow_buffers.push_back(metal2::DataflowBufferSpec{
        .unique_id = HALO,
        .entry_size = in_cb_pagesize,
        .num_entries = in_cb_npages,
        .data_format_metadata = input_cb_data_format,
        .borrowed_from = INPUT,
    });

    // first intermediate CB (4 pixels per page are needed for intermediate tensor)
    const uint32_t in1_cb_pagesize =
        std::min(tt::constants::TILE_WIDTH * input.element_size() * MAX_TILES_PER_REDUCTION, input_stick_nbytes);
    spec.dataflow_buffers.push_back(metal2::DataflowBufferSpec{
        .unique_id = TILIZE_REDUCE_0,
        .entry_size = in1_cb_pagesize,
        .num_entries = 4 * buffering_factor,
        .data_format_metadata = input_cb_data_format,
        .tile_format_metadata = Tile({4, tt::constants::TILE_WIDTH}),
    });

    // second intermediate CB
    spec.dataflow_buffers.push_back(metal2::DataflowBufferSpec{
        .unique_id = TILIZE_REDUCE_1,
        .entry_size = in_cb_pagesize,
        .num_entries = 4 * buffering_factor,
        .data_format_metadata = input_cb_data_format,
        .tile_format_metadata = Tile({4, tt::constants::TILE_WIDTH}),
    });

    // scalar intermediate CBs
    const uint32_t in_scalar_cb_pagesize = tt::tile_size(input_cb_data_format);
    const uint32_t in_scalar_cb_npages = 1 * buffering_factor;

    spec.dataflow_buffers.push_back(metal2::DataflowBufferSpec{
        .unique_id = SCALAR_1,
        .entry_size = in_scalar_cb_pagesize,
        .num_entries = in_scalar_cb_npages,
        .data_format_metadata = input_cb_data_format,
    });

    spec.dataflow_buffers.push_back(metal2::DataflowBufferSpec{
        .unique_id = SCALAR_2,
        .entry_size = in_scalar_cb_pagesize,
        .num_entries = in_scalar_cb_npages,
        .data_format_metadata = input_cb_data_format,
    });

    // output sharded CB with upsampled data
    const uint32_t out_cb_pagesize = tt::constants::TILE_WIDTH * output.element_size();
    const uint32_t out_cb_npages = output.shard_spec().value().shape[0] * in_ntiles_c;

    spec.dataflow_buffers.push_back(metal2::DataflowBufferSpec{
        .unique_id = OUT,
        .entry_size = out_cb_pagesize,
        .num_entries = out_cb_npages,
        .data_format_metadata = output_cb_data_format,
        .tile_format_metadata = Tile({1, tt::constants::TILE_WIDTH}),
        .borrowed_from = OUTPUT,
    });

    log_debug(tt::LogOp, "input_cb: {}, npages: {}, pagesize: {}", HALO, in_cb_npages, in_cb_pagesize);
    log_debug(tt::LogOp, "output_cb: {}, npages: {}, pagesize: {}", OUT, out_cb_npages, out_cb_pagesize);
    log_debug(tt::LogOp, "input_stick_nbytes: {}, output_stick_nbytes: {}", input_stick_nbytes, output_stick_nbytes);
    log_debug(tt::LogOp, "ncores: {}", ncores);

    const float scale_h_inv = 1.0f / static_cast<float>(scale_factor_h);
    const float scale_w_inv = 1.0f / static_cast<float>(scale_factor_w);

    const float y_index = (0.5f * scale_h_inv) + 0.5f;
    const float x_index_compute = (0.5f * scale_w_inv) + 0.5f;

    const FixedPoint scale_h_inv_fixed = float_to_fixed(scale_h_inv);
    const FixedPoint scale_w_inv_fixed = float_to_fixed(scale_w_inv);
    const FixedPoint y_index_fixed = float_to_fixed(y_index);
    const FixedPoint x_index_compute_fixed = float_to_fixed(x_index_compute);

    const uint32_t num_input_width_blocks = static_cast<uint32_t>(
        std::ceil(static_cast<float>(in_channels) / (MAX_TILES_PER_REDUCTION * tt::constants::TILE_WIDTH)));

    metal2::KernelSpec::CompileTimeArgs reader_compile_time_args = {
        {"stick_nbytes", input_stick_nbytes},
        {"scale_h", scale_factor_h},
        {"scale_w", scale_factor_w},
        {"in_w", in_w},  // from sliding_window_config
        {"out_w", out_w},
        {"in_h", in_h},  // from sliding_window_config
        {"scale_h_inv_comp", static_cast<uint32_t>(scale_h_inv_fixed)},
        {"scale_w_inv_comp", static_cast<uint32_t>(scale_w_inv_fixed)},
        {"y_starting_coordinate_u32", static_cast<uint32_t>(y_index_fixed)},
        {"x_starting_coordinate_u32", static_cast<uint32_t>(x_index_compute_fixed)},
        {"is_reader", 1},
        {"blocks", num_input_width_blocks},
        {"input_block_size_bytes", input_block_size_bytes},
    };

    metal2::KernelSpec::CompileTimeArgs writer_compile_time_args = reader_compile_time_args;
    writer_compile_time_args["is_reader"] = 0;

    const std::string reader_kernel_fname =
        "ttnn/cpp/ttnn/operations/experimental/quasar/upsample/device/kernels/dataflow/"
        "reader_bilinear_multi_core_sharded.cpp";
    // Yes, the writer also runs reader_bilinear_multi_core_sharded.cpp — the kernel branches on the is_reader CT arg.
    const std::string writer_kernel_fname =
        "ttnn/cpp/ttnn/operations/experimental/quasar/upsample/device/kernels/dataflow/"
        "reader_bilinear_multi_core_sharded.cpp";
    const std::string compute_kernel_fname =
        "ttnn/cpp/ttnn/operations/experimental/quasar/upsample/device/kernels/compute/bilinear.cpp";

    metal2::KernelSpec::CompileTimeArgs compute_compile_time_args = {
        {"in_ntiles_c", in_ntiles_c},
        {"in_ntiles_hwc", 1 * in_ntiles_c},
        {"window_size_hw", 4},
        {"out_ntiles_c", tt::div_up(in_channels, tt::constants::TILE_WIDTH)},
        {"blocks", num_input_width_blocks},
        {"input_block_size_bytes", input_block_size_bytes},
    };

    // The halo DFB is the borrowed input shard, which both data-movement kernels only read.
    spec.kernels.push_back(metal2::KernelSpec{
        .unique_id = READER,
        .source = std::filesystem::path{reader_kernel_fname},
        .dfb_bindings =
            {metal2::DFBBinding{
                 .dfb_spec_name = HALO, .accessor_name = "halo", .endpoint_type = metal2::DFBEndpointType::PRODUCER},
             metal2::DFBBinding{
                 .dfb_spec_name = TILIZE_REDUCE_0,
                 .accessor_name = "tilize_reduce",
                 .endpoint_type = metal2::DFBEndpointType::PRODUCER},
             metal2::DFBBinding{
                 .dfb_spec_name = SCALAR_1,
                 .accessor_name = "scalar",
                 .endpoint_type = metal2::DFBEndpointType::PRODUCER}},
        .compile_time_args = std::move(reader_compile_time_args),
        .runtime_arg_schema = {.runtime_arg_names = {"start_output_idx", "min_input_offset", "output_shard_height"}},
        .hw_config = ttnn::create_reader_datamovement_config(),
    });

    spec.kernels.push_back(metal2::KernelSpec{
        .unique_id = WRITER,
        .source = std::filesystem::path{writer_kernel_fname},
        .dfb_bindings =
            {metal2::DFBBinding{
                 .dfb_spec_name = HALO, .accessor_name = "halo", .endpoint_type = metal2::DFBEndpointType::CONSUMER},
             metal2::DFBBinding{
                 .dfb_spec_name = TILIZE_REDUCE_1,
                 .accessor_name = "tilize_reduce",
                 .endpoint_type = metal2::DFBEndpointType::PRODUCER},
             metal2::DFBBinding{
                 .dfb_spec_name = SCALAR_2,
                 .accessor_name = "scalar",
                 .endpoint_type = metal2::DFBEndpointType::PRODUCER}},
        .compile_time_args = std::move(writer_compile_time_args),
        .runtime_arg_schema = {.runtime_arg_names = {"start_output_idx", "min_input_offset", "output_shard_height"}},
        .hw_config = ttnn::create_writer_datamovement_config(),
    });

    TT_FATAL(fp32_dest_acc_en == false, "fp32_dest_acc_en as true not supported for upsample bilinear");

    constexpr ReduceOpMath reduce_op = ReduceOpMath::SUM;
    constexpr ReduceOpDim reduce_dim = ReduceOpDim::H;

    const std::map<std::string, std::string> reduce_defines_map = reduce_op_utils::get_defines(reduce_op, reduce_dim);
    metal2::KernelSpec::CompilerOptions::Defines compute_defines;
    for (const auto& [name, value] : reduce_defines_map) {
        compute_defines[name] = value;
    }

    // The output DFB is the borrowed output shard: compute packs into it and nothing drains it, so compute is also
    // its consumer.
    spec.kernels.push_back(metal2::KernelSpec{
        .unique_id = COMPUTE,
        .source = std::filesystem::path{compute_kernel_fname},
        .compiler_options = {.defines = std::move(compute_defines), .opt_level = KernelBuildOptLevel::O3},
        .dfb_bindings =
            {metal2::DFBBinding{
                 .dfb_spec_name = TILIZE_REDUCE_0,
                 .accessor_name = "tilize_reduce_0",
                 .endpoint_type = metal2::DFBEndpointType::CONSUMER},
             metal2::DFBBinding{
                 .dfb_spec_name = TILIZE_REDUCE_1,
                 .accessor_name = "tilize_reduce_1",
                 .endpoint_type = metal2::DFBEndpointType::CONSUMER},
             metal2::DFBBinding{
                 .dfb_spec_name = SCALAR_1,
                 .accessor_name = "scalar_1",
                 .endpoint_type = metal2::DFBEndpointType::CONSUMER},
             metal2::DFBBinding{
                 .dfb_spec_name = SCALAR_2,
                 .accessor_name = "scalar_2",
                 .endpoint_type = metal2::DFBEndpointType::CONSUMER},
             metal2::DFBBinding{
                 .dfb_spec_name = OUT, .accessor_name = "out", .endpoint_type = metal2::DFBEndpointType::PRODUCER},
             metal2::DFBBinding{
                 .dfb_spec_name = OUT, .accessor_name = "out", .endpoint_type = metal2::DFBEndpointType::CONSUMER}},
        .compile_time_args = std::move(compute_compile_time_args),
        .runtime_arg_schema = {.runtime_arg_names = {"nsticks_per_core_by_nblocks"}},
        .hw_config =
            metal2::ComputeHardwareConfig{
                .fpu_math_fidelity = math_fidelity,
                .sfpu_precision_mode = math_approx_mode ? Precision::Approximate : Precision::Precise,
                .enable_32_bit_dest = fp32_dest_acc_en,
            },
    });

    spec.tensor_parameters = {
        {.unique_id = INPUT, .spec = input.mesh_tensor().tensor_spec()},
        {.unique_id = OUTPUT, .spec = output.mesh_tensor().tensor_spec()},
    };
    spec.work_units = {
        metal2::WorkUnitSpec{.name = "main", .kernels = {READER, WRITER, COMPUTE}, .target_nodes = all_cores}};

    // Calculate work distribution based on output sticks
    const uint32_t total_output_sticks = in_batch_size * output.logical_shape()[1] * output.logical_shape()[2];
    const uint32_t max_out_sticks_per_core = tt::div_up(total_output_sticks, ncores_nhw);

    log_debug(
        tt::LogOp,
        "total_output_sticks: {}, max_out_sticks_per_core: {}",
        total_output_sticks,
        max_out_sticks_per_core);

    const std::vector<CoreCoord> logical_cores = corerange_to_cores(
        shard_spec.grid, shard_spec.num_cores(), shard_spec.orientation == ShardOrientation::ROW_MAJOR);

    metal2::KernelRunArgs reader_run_args{.kernel = READER};
    metal2::KernelRunArgs writer_run_args{.kernel = WRITER};
    metal2::KernelRunArgs compute_run_args{.kernel = COMPUTE};

    uint32_t start_output_idx = 0;
    uint32_t total_sticks_processed = 0;

    for (const auto& core_coord : logical_cores) {
        // Calculate actual output sticks for this core
        const uint32_t out_sticks_this_core =
            std::min(max_out_sticks_per_core, total_output_sticks - total_sticks_processed);

        if (out_sticks_this_core == 0) {
            // No work for this core
            metal2::AddRuntimeArgsForNode(
                reader_run_args.runtime_arg_values,
                core_coord,
                {{"start_output_idx", start_output_idx}, {"min_input_offset", 0}, {"output_shard_height", 0}});
            metal2::AddRuntimeArgsForNode(
                writer_run_args.runtime_arg_values,
                core_coord,
                {{"start_output_idx", start_output_idx}, {"min_input_offset", 0}, {"output_shard_height", 0}});
            metal2::AddRuntimeArgsForNode(
                compute_run_args.runtime_arg_values, core_coord, {{"nsticks_per_core_by_nblocks", 0}});
            continue;
        }

        // Calculate the output range for this core (only after confirming there's work)
        const uint32_t output_index_start = start_output_idx;
        const uint32_t output_index_end =
            std::min(output_index_start + out_sticks_this_core, static_cast<uint32_t>(op_trace_metadata.size())) - 1;

        // Find the minimum input index for this core's output range
        const std::pair<uint32_t, uint32_t> minmax_indices =
            ttnn::operations::sliding_window::find_minmax_trace_indices(
                op_trace_metadata, output_index_start, output_index_end);
        const uint32_t min_trace_idx = minmax_indices.first;
        const uint32_t min_input_offset = op_trace_metadata[min_trace_idx];

        metal2::AddRuntimeArgsForNode(
            reader_run_args.runtime_arg_values,
            core_coord,
            {{"start_output_idx", start_output_idx},
             {"min_input_offset", min_input_offset},
             {"output_shard_height", out_sticks_this_core}});
        metal2::AddRuntimeArgsForNode(
            writer_run_args.runtime_arg_values,
            core_coord,
            {{"start_output_idx", start_output_idx},
             {"min_input_offset", min_input_offset},
             {"output_shard_height", out_sticks_this_core}});
        metal2::AddRuntimeArgsForNode(
            compute_run_args.runtime_arg_values, core_coord, {{"nsticks_per_core_by_nblocks", out_sticks_this_core}});

        // Next core starts where this core ends
        start_output_idx += out_sticks_this_core;
        total_sticks_processed += out_sticks_this_core;
    }

    metal2::ProgramRunArgs run_args;
    run_args.kernel_run_args = {std::move(reader_run_args), std::move(writer_run_args), std::move(compute_run_args)};
    run_args.tensor_args = {
        {INPUT, metal2::TensorArgument{input.mesh_tensor()}},
        {OUTPUT, metal2::TensorArgument{output.mesh_tensor()}},
    };

    return ttnn::device_operation::ProgramArtifacts{.spec = std::move(spec), .run_params = std::move(run_args)};
}

}  // namespace ttnn::prim::qsr
