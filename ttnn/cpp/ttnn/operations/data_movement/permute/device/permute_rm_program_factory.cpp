// SPDX-FileCopyrightText: © 2025 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#include "ttnn/operations/scratch_off.hpp"
#include "ttnn/operations/data_movement/permute/device/permute_device_operation.hpp"
#include <tt-metalium/host_api.hpp>
#include <tt-metalium/work_split.hpp>
#include <tt-metalium/hal.hpp>
#include <tt-metalium/workload/specification/program_spec.hpp>
#include <tt-metalium/workload/run_args/program_run_args.hpp>
#include <tt-metalium/math.hpp>
#include "ttnn/operations/core/data_movement_kernel/datamovement_kernel_config.hpp"
#include "ttnn/operations/data_movement/common/common.hpp"

namespace ttnn::operations::data_movement {

namespace detail {
uint32_t num_pages(const ttnn::Tensor& input_tensor) {
    const auto& shape = input_tensor.logical_shape();
    return shape.volume() / shape[-1];
}

uint32_t page_size(const ttnn::Tensor& input_tensor) {
    auto BUFFER_ALIGNMENT = input_tensor.memory_config().buffer_type() == tt::tt_metal::BufferType::DRAM
                                ? tt::tt_metal::hal::get_dram_alignment()
                                : tt::tt_metal::hal::get_l1_alignment();
    const auto& shape = input_tensor.logical_shape();  // in anticipation of RM padding
    return tt::round_up(shape[-1] * input_tensor.element_size(), BUFFER_ALIGNMENT);
}

std::vector<uint32_t> get_row_strides(const ttnn::Shape& shape) {
    std::vector<uint32_t> strides(shape.rank());
    strides[shape.rank() - 1] = 1;
    strides[shape.rank() - 2] = 1;
    for (int i = shape.rank() - 3; i >= 0; i--) {
        strides[i] = strides[i + 1] * shape[i + 1];
    }
    return strides;
}

}  // namespace detail

ttnn::device_operation::ProgramArtifacts PermuteDeviceOperation::MultiCoreRowInvariant::create_program_artifacts(
    const operation_attributes_t& operation_attributes,
    const tensor_args_t& tensor_args,
    tensor_return_value_t& tensor_return_value) {
    using namespace tt;
    using namespace tt::tt_metal;

    const auto& input_tensor = tensor_args.input_tensor;
    auto& output_tensor = tensor_return_value;
    const auto& input_mesh_tensor = input_tensor.mesh_tensor();
    const auto& output_mesh_tensor = output_tensor.mesh_tensor();

    tt::DataFormat cb_data_format = tt::tt_metal::datatype_to_dataformat_converter(input_tensor.dtype());
    uint32_t input_rm_page_size = detail::page_size(input_tensor);
    uint32_t output_rm_page_size = detail::page_size(tensor_return_value);

    uint32_t num_input_pages_to_read = 2;
    uint32_t num_rows = detail::num_pages(input_tensor);
    uint32_t N = operation_attributes.dims.size();

    auto compute_with_storage_grid_size = input_tensor.device()->compute_with_storage_grid_size();
    auto [num_cores, all_cores, core_group_1, core_group_2, num_tiles_per_core_group_1, num_tiles_per_core_group_2] =
        tt::tt_metal::split_work_to_cores(compute_with_storage_grid_size, num_rows);

    // ---- Resource names ----
    const TensorParamName INPUT{"input"};
    const TensorParamName OUTPUT{"output"};
    const DFBSpecName SRC_CB{"cb_src"};  // legacy c_0
    const KernelSpecName READER{"reader"};
    const KernelSpecName WRITER{"writer"};

    // ---- Dataflow buffer (legacy c_0): reader produces, writer consumes ----
    DataflowBufferSpec src_cb{
        .unique_id = SRC_CB,
        .entry_size = input_rm_page_size,
        .num_entries = num_input_pages_to_read,
        .data_format_metadata = cb_data_format,
    };

    // ---- Tensor parameters (both Case 1, via TensorAccessor) ----
    TensorParameter input_param{.unique_id = INPUT, .spec = input_mesh_tensor.tensor_spec()};
    TensorParameter output_param{.unique_id = OUTPUT, .spec = output_mesh_tensor.tensor_spec()};

    // ---- Kernels ----
    KernelSpec reader{
        .unique_id = READER,
        .source =
            "ttnn/cpp/ttnn/operations/data_movement/permute/device/kernels/dataflow/"
            "reader_permute_interleaved_rm_row_invariant.cpp",
        .dfb_bindings = {DFBBinding{
            .dfb_spec_name = SRC_CB, .accessor_name = "cb_src", .endpoint_type = DFBEndpointType::PRODUCER}},
        .tensor_bindings = {TensorBinding{.tensor_parameter_name = INPUT, .accessor_name = "input"}},
        .compile_time_args = {{"N", N}, {"page_size", input_rm_page_size}, {"num_rows", num_rows}},
        .runtime_arg_schema = {.runtime_arg_names = {"start_row", "end_row"}},
        .hw_config = ttnn::create_reader_datamovement_config(),
    };

    KernelSpec writer{
        .unique_id = WRITER,
        .source =
            "ttnn/cpp/ttnn/operations/data_movement/permute/device/kernels/dataflow/"
            "writer_permute_interleaved_rm_row_invariant.cpp",
        .dfb_bindings = {DFBBinding{
            .dfb_spec_name = SRC_CB, .accessor_name = "cb_src", .endpoint_type = DFBEndpointType::CONSUMER}},
        .tensor_bindings = {TensorBinding{.tensor_parameter_name = OUTPUT, .accessor_name = "output"}},
        .compile_time_args = {{"N", N}, {"page_size", output_rm_page_size}, {"num_rows", num_rows}},
        .runtime_arg_schema = {.runtime_arg_names = {"start_row", "end_row"}},
        // rank-length shape/perm/stride arrays (count = N, a CTA) → runtime varargs.
        .hw_config = ttnn::create_writer_datamovement_config(),
        .advanced_options = {.num_runtime_varargs = 3 * N},
    };

    // ---- Writer varargs (core-invariant): input_shape ++ perm ++ output_strides ----
    auto input_shape_view = input_tensor.logical_shape().view();
    auto output_strides = detail::get_row_strides(output_tensor.logical_shape());  // in anticipation of RM padding
    std::vector<uint32_t> writer_varargs;
    writer_varargs.reserve(input_shape_view.size() + operation_attributes.dims.size() + output_strides.size());
    writer_varargs.insert(writer_varargs.end(), input_shape_view.begin(), input_shape_view.end());
    writer_varargs.insert(writer_varargs.end(), operation_attributes.dims.begin(), operation_attributes.dims.end());
    writer_varargs.insert(writer_varargs.end(), output_strides.begin(), output_strides.end());

    // ---- Per-node runtime args (legacy node-first loop, bridged name-first) ----
    KernelRunArgs reader_run_args{.kernel = READER};
    KernelRunArgs writer_run_args{.kernel = WRITER};

    auto cores = corerange_to_cores(all_cores, std::nullopt);
    uint32_t start_row = 0;
    uint32_t num_rows_per_core = 0;
    for (const auto& core : cores) {
        if (core_group_1.contains(core)) {
            num_rows_per_core = num_tiles_per_core_group_1;
        } else if (core_group_2.contains(core)) {
            num_rows_per_core = num_tiles_per_core_group_2;
        } else {
            // no-op
            num_rows_per_core = 0;
        }
        uint32_t end_row = start_row + num_rows_per_core;
        AddRuntimeArgsForNode(
            reader_run_args.runtime_arg_values, core, {{"start_row", start_row}, {"end_row", end_row}});
        AddRuntimeArgsForNode(
            writer_run_args.runtime_arg_values, core, {{"start_row", start_row}, {"end_row", end_row}});
        writer_run_args.advanced_options.runtime_varargs.emplace(core, writer_varargs);
        start_row = end_row;
    }

    // ---- Assemble ----
    ProgramSpec spec;
    spec.name = "permute_rm_row_invariant";
    spec.kernels = {std::move(reader), std::move(writer)};
    spec.dataflow_buffers = {std::move(src_cb)};
    spec.tensor_parameters = {std::move(input_param), std::move(output_param)};
    spec.work_units = {WorkUnitSpec{.name = "main", .kernels = {READER, WRITER}, .target_nodes = all_cores}};

    ProgramRunArgs run_args;
    run_args.kernel_run_args = {std::move(reader_run_args), std::move(writer_run_args)};
    run_args.tensor_args.insert({INPUT, input_mesh_tensor});
    run_args.tensor_args.insert({OUTPUT, output_mesh_tensor});

    return ttnn::device_operation::ProgramArtifacts{.spec = std::move(spec), .run_params = std::move(run_args)};
}

namespace {

// Everything in a blocked-generic program that follows the dimension sizes: each core's block range, the
// row and block counts, and the shape and strides the kernels walk. A cache hit at another shape recomputes
// it (see permute_blocked_generic_is_shape_free).
tt::tt_metal::ProgramRunArgs blocked_generic_run_args(
    const PermuteDeviceOperation::operation_attributes_t& operation_attributes,
    const PermuteDeviceOperation::tensor_args_t& tensor_args,
    const Tensor& output_tensor) {
    using namespace tt;
    using namespace tt::tt_metal;
    const auto& input_tensor = tensor_args.input_tensor;
    const KernelSpecName READER{"reader"};
    const KernelSpecName WRITER{"writer"};
    const KernelSpecName COMPUTE{"compute"};
    const TensorParamName INPUT{"input"};
    const TensorParamName OUTPUT{"output"};

    const uint32_t w_block_size = constants::TILE_WIDTH;
    const uint32_t x_block_size = constants::TILE_HEIGHT;
    const uint32_t x_dim = operation_attributes.dims.back();
    const uint32_t X = input_tensor.logical_shape()[x_dim];
    const uint32_t W = input_tensor.logical_shape()[-1];
    const uint32_t num_rows = detail::num_pages(input_tensor);
    const uint32_t x_blocks = tt::div_up(X, x_block_size);
    const uint32_t w_blocks = tt::div_up(W, w_block_size);
    const uint32_t num_blocks_total = (num_rows / X) * x_blocks * w_blocks;
    const auto input_strides = detail::get_row_strides(input_tensor.logical_shape());
    const auto output_strides = detail::get_row_strides(output_tensor.logical_shape());

    const auto grid = input_tensor.device()->compute_with_storage_grid_size();
    auto [num_cores, all_cores, core_group_1, core_group_2, num_tiles_per_core_group_1, num_tiles_per_core_group_2] =
        tt::tt_metal::split_work_to_cores(grid, num_blocks_total);

    auto input_shape_view = input_tensor.logical_shape().view();
    std::vector<uint32_t> reader_varargs;  // input_shape ++ input_strides
    reader_varargs.reserve(input_shape_view.size() + input_strides.size());
    reader_varargs.insert(reader_varargs.end(), input_shape_view.begin(), input_shape_view.end());
    reader_varargs.insert(reader_varargs.end(), input_strides.begin(), input_strides.end());

    std::vector<uint32_t> writer_varargs;  // input_shape ++ perm ++ output_strides
    writer_varargs.reserve(input_shape_view.size() + operation_attributes.dims.size() + output_strides.size());
    writer_varargs.insert(writer_varargs.end(), input_shape_view.begin(), input_shape_view.end());
    writer_varargs.insert(writer_varargs.end(), operation_attributes.dims.begin(), operation_attributes.dims.end());
    writer_varargs.insert(writer_varargs.end(), output_strides.begin(), output_strides.end());

    KernelRunArgs reader_run_args{.kernel = READER};
    KernelRunArgs writer_run_args{.kernel = WRITER};
    KernelRunArgs compute_run_args{.kernel = COMPUTE};

    uint32_t start_block = 0;
    for (const auto& core : corerange_to_cores(all_cores, std::nullopt)) {
        uint32_t num_blocks_per_core = 0;
        if (core_group_1.contains(core)) {
            num_blocks_per_core = num_tiles_per_core_group_1;
        } else if (core_group_2.contains(core)) {
            num_blocks_per_core = num_tiles_per_core_group_2;
        }
        const uint32_t end_block = start_block + num_blocks_per_core;

        // Scratch: KLEIN_OFF=rt_permute keeps the shape-dependent counts as compile-time args (before d3dcc5cdc7a5).
        const bool ct_counts = ttnn::scratch::off("rt_permute");
        AddRuntimeArgsForNode(reader_run_args.runtime_arg_values, core, {{"start_block", start_block}, {"end_block", end_block}});
        if (!ct_counts) {
            AddRuntimeArgsForNode(
                reader_run_args.runtime_arg_values,
                core,
                {{"num_rows", num_rows}, {"x_blocks", x_blocks}, {"w_blocks", w_blocks}});
        }
        reader_run_args.advanced_options.runtime_varargs.emplace(core, reader_varargs);

        AddRuntimeArgsForNode(writer_run_args.runtime_arg_values, core, {{"start_block", start_block}, {"end_block", end_block}});
        if (!ct_counts) {
            AddRuntimeArgsForNode(
                writer_run_args.runtime_arg_values,
                core,
                {{"num_rows", num_rows}, {"X", X}, {"W", W}, {"x_blocks", x_blocks}, {"w_blocks", w_blocks}});
        }
        writer_run_args.advanced_options.runtime_varargs.emplace(core, writer_varargs);

        AddRuntimeArgsForNode(compute_run_args.runtime_arg_values, core, {{"num_blocks", num_blocks_per_core}});
        start_block = end_block;
    }

    ProgramRunArgs run_args;
    run_args.kernel_run_args = {std::move(reader_run_args), std::move(writer_run_args), std::move(compute_run_args)};
    run_args.tensor_args.insert({INPUT, input_tensor.mesh_tensor()});
    run_args.tensor_args.insert({OUTPUT, output_tensor.mesh_tensor()});
    return run_args;
}

}  // namespace

uint32_t permute_blocked_generic_num_blocks(
    const PermuteDeviceOperation::operation_attributes_t& operation_attributes,
    const PermuteDeviceOperation::tensor_args_t& tensor_args) {
    const auto& input_tensor = tensor_args.input_tensor;
    const uint32_t X = input_tensor.logical_shape()[operation_attributes.dims.back()];
    const uint32_t W = input_tensor.logical_shape()[-1];
    return (detail::num_pages(input_tensor) / X) * tt::div_up(X, tt::constants::TILE_HEIGHT) *
           tt::div_up(W, tt::constants::TILE_WIDTH);
}

bool permute_blocked_generic_is_shape_free(
    const PermuteDeviceOperation::operation_attributes_t& operation_attributes,
    const PermuteDeviceOperation::tensor_args_t& tensor_args) {
    if (ttnn::scratch::off("rs_permute") || ttnn::scratch::off("rt_permute")) {
        return false;
    }
    // A sharded output's shard spec follows the output shape, and an empty tensor has no blocks to split, so
    // both keep the full shapes in the key.
    const auto& input_tensor = tensor_args.input_tensor;
    return operation_attributes.runtime_shapes && input_tensor.layout() == tt::tt_metal::Layout::ROW_MAJOR &&
           !input_tensor.is_sharded() && !operation_attributes.output_mem_config.is_sharded() &&
           !tensor_args.optional_output_tensor.has_value() && input_tensor.logical_volume() != 0;
}

tt::tt_metal::ProgramRunArgs PermuteDeviceOperation::MultiCoreBlockedGeneric::override_runtime_arguments(
    const operation_attributes_t& operation_attributes,
    const tensor_args_t& tensor_args,
    tensor_return_value_t& tensor_return_value,
    const std::optional<ttnn::MeshCoordinate>& /*mesh_dispatch_coordinate*/) {
    if (!permute_blocked_generic_is_shape_free(operation_attributes, tensor_args)) {
        // The hash holds the full shapes, so only the tensors change.
        tt::tt_metal::ProgramRunArgs run_args;
        run_args.tensor_args.insert({tt::tt_metal::TensorParamName{"input"}, tensor_args.input_tensor.mesh_tensor()});
        run_args.tensor_args.insert({tt::tt_metal::TensorParamName{"output"}, tensor_return_value.mesh_tensor()});
        return run_args;
    }
    return blocked_generic_run_args(operation_attributes, tensor_args, tensor_return_value);
}

ttnn::device_operation::ProgramArtifacts PermuteDeviceOperation::MultiCoreBlockedGeneric::create_program_artifacts(
    const operation_attributes_t& operation_attributes,
    const tensor_args_t& tensor_args,
    tensor_return_value_t& tensor_return_value) {
    using namespace tt;
    using namespace tt::tt_metal;

    const auto& input_tensor = tensor_args.input_tensor;
    auto& output_tensor = tensor_return_value;
    const auto& input_mesh_tensor = input_tensor.mesh_tensor();
    const auto& output_mesh_tensor = output_tensor.mesh_tensor();

    tt::DataFormat cb_data_format = tt::tt_metal::datatype_to_dataformat_converter(input_tensor.dtype());
    uint32_t w_block_size = constants::TILE_WIDTH;
    uint32_t input_cb_page_size = w_block_size * input_tensor.element_size();

    tt::DataFormat cb_data_format_output = tt::tt_metal::datatype_to_dataformat_converter(output_tensor.dtype());
    uint32_t x_block_size = constants::TILE_HEIGHT;
    uint32_t output_cb_page_size = x_block_size * input_tensor.element_size();

    uint32_t num_input_pages_to_read = 2;

    // we are focused on reading one row at a time, in a pattern that allows us to write an entire output row at a time
    // if W is being swapped with another dim X (e.g. H), then we need to read X rows at a time (X is the new row
    // dimension) CB is thus X pages in size (X*W*element_size) we read in X input rows of size W, and write out W
    // output rows of size X find the new row dimension (X)

    uint32_t x_dim = operation_attributes.dims.back();
    uint32_t N = operation_attributes.dims.size();

    // The input is treated as 3D, rows * x_blocks * w_blocks. The per-core block ranges, counts and strides are
    // runtime args (blocked_generic_run_args); only the core set comes from the block count here.
    const uint32_t num_blocks_total = permute_blocked_generic_num_blocks(operation_attributes, tensor_args);
    auto compute_with_storage_grid_size = input_tensor.device()->compute_with_storage_grid_size();
    const auto all_cores =
        std::get<1>(tt::tt_metal::split_work_to_cores(compute_with_storage_grid_size, num_blocks_total));

    // ---- Resource names ----
    const TensorParamName INPUT{"input"};
    const TensorParamName OUTPUT{"output"};
    const DFBSpecName SRC_CB{"cb_in"};         // legacy c_0 (reader → compute)
    const DFBSpecName TILIZE_CB{"cb_tilize"};  // legacy c_1 (compute self-loop)
    const DFBSpecName OUT_CB{"cb_out"};        // legacy c_2 (compute → writer)
    const KernelSpecName READER{"reader"};
    const KernelSpecName WRITER{"writer"};
    const KernelSpecName COMPUTE{"compute"};

    // ---- Dataflow buffers (entry_size/num_entries carried from legacy CB total_size/page_size) ----
    DataflowBufferSpec src_cb{
        .unique_id = SRC_CB,
        .entry_size = input_cb_page_size,
        .num_entries = num_input_pages_to_read * x_block_size,
        .data_format_metadata = cb_data_format,
    };
    DataflowBufferSpec out_cb{
        .unique_id = OUT_CB,
        .entry_size = output_cb_page_size,
        .num_entries = num_input_pages_to_read * w_block_size,
        .data_format_metadata = cb_data_format,
    };
    DataflowBufferSpec tilize_cb{
        .unique_id = TILIZE_CB,
        .entry_size = x_block_size * w_block_size * input_tensor.element_size(),
        .num_entries = num_input_pages_to_read,
        .data_format_metadata = cb_data_format,
    };

    // ---- Tensor parameters ----
    // A shape-free program serves every shape of this rank, row widths and permutation (see
    // permute_blocked_generic_is_shape_free), so its tensors may differ from these in shape.
    // The row widths, and so the page sizes, stay in the key.
    TensorSpecRelaxations relaxations;
    relaxations.dynamic_tensor_shape = permute_blocked_generic_is_shape_free(operation_attributes, tensor_args);
    relaxations.match_page_size = relaxations.dynamic_tensor_shape;
    TensorParameter input_param{
        .unique_id = INPUT, .spec = input_mesh_tensor.tensor_spec(), .relaxations = relaxations};
    TensorParameter output_param{
        .unique_id = OUTPUT, .spec = output_mesh_tensor.tensor_spec(), .relaxations = relaxations};

    // ---- Kernels ----
    const bool ct_counts = ttnn::scratch::off("rt_permute");
    const uint32_t ct_X = input_tensor.logical_shape()[x_dim];
    const uint32_t ct_W = input_tensor.logical_shape()[-1];
    const uint32_t ct_num_rows = detail::num_pages(input_tensor);
    const uint32_t ct_x_blocks = tt::div_up(ct_X, x_block_size);
    const uint32_t ct_w_blocks = tt::div_up(ct_W, w_block_size);
    KernelSpec reader{
        .unique_id = READER,
        .source =
            "ttnn/cpp/ttnn/operations/data_movement/permute/device/kernels/dataflow/"
            "reader_permute_interleaved_rm_blocked_generic.cpp",
        .dfb_bindings = {DFBBinding{
            .dfb_spec_name = SRC_CB, .accessor_name = "cb_in", .endpoint_type = DFBEndpointType::PRODUCER}},
        .tensor_bindings = {TensorBinding{.tensor_parameter_name = INPUT, .accessor_name = "input"}},
        // The shape-dependent counts are runtime args, so the binary does not depend on the dimension sizes.
        .compile_time_args =
            {{"N", N},
             {"page_size", input_cb_page_size},
             {"x_dim", x_dim},
             {"x_block_size", x_block_size},
             {"w_block_size", w_block_size},
             {"element_size", input_tensor.element_size()}},
        .runtime_arg_schema = {.runtime_arg_names = {"start_block", "end_block", "num_rows", "x_blocks", "w_blocks"}},
        .hw_config = ttnn::create_reader_datamovement_config(),
        .advanced_options = {.num_runtime_varargs = 2 * N},
    };
    if (ct_counts) {
        reader.compile_time_args.insert({"num_rows", ct_num_rows});
        reader.compile_time_args.insert({"x_blocks", ct_x_blocks});
        reader.compile_time_args.insert({"w_blocks", ct_w_blocks});
        reader.runtime_arg_schema.runtime_arg_names = {"start_block", "end_block"};
    }

    KernelSpec writer{
        .unique_id = WRITER,
        .source =
            "ttnn/cpp/ttnn/operations/data_movement/permute/device/kernels/dataflow/"
            "writer_permute_interleaved_rm_blocked_generic.cpp",
        .dfb_bindings = {DFBBinding{
            .dfb_spec_name = OUT_CB, .accessor_name = "cb_out", .endpoint_type = DFBEndpointType::CONSUMER}},
        .tensor_bindings = {TensorBinding{.tensor_parameter_name = OUTPUT, .accessor_name = "output"}},
        .compile_time_args =
            {{"N", N},
             {"output_page_size", output_cb_page_size},
             {"x_dim", x_dim},
             {"element_size", input_tensor.element_size()},
             {"x_block_size", x_block_size},
             {"w_block_size", w_block_size}},
        .runtime_arg_schema =
            {.runtime_arg_names = {"start_block", "end_block", "num_rows", "X", "W", "x_blocks", "w_blocks"}},
        .hw_config = ttnn::create_writer_datamovement_config(),
        .advanced_options = {.num_runtime_varargs = 3 * N},
    };
    if (ct_counts) {
        writer.compile_time_args.insert({"num_rows", ct_num_rows});
        writer.compile_time_args.insert({"X", ct_X});
        writer.compile_time_args.insert({"W", ct_W});
        writer.compile_time_args.insert({"x_blocks", ct_x_blocks});
        writer.compile_time_args.insert({"w_blocks", ct_w_blocks});
        writer.runtime_arg_schema.runtime_arg_names = {"start_block", "end_block"};
    }

    // 8-bit ints go through 32-bit Dest; BH RM UInt8 is routed via UInt8->UInt32 at the user API.
    bool fp32_dest_acc_en = requires_32bit_dest(cb_data_format_output);
    ComputeHardwareConfig compute_cfg{.enable_32_bit_dest = fp32_dest_acc_en};
    // UnpackToDest lowers to UnpackToDestFp32; only safe for 32-bit formats. 8-bit ints must
    // stay on SrcA/int-FPU, otherwise BuildUnpackToDestModeVector corrupts the integer unpack.
    if (requires_unpack_to_dest(cb_data_format_output)) {
        compute_cfg.unpack_modes = {{SRC_CB, UnpackMode::UnpackToDest}, {TILIZE_CB, UnpackMode::UnpackToDest}};
    }

    KernelSpec compute{
        .unique_id = COMPUTE,
        .source =
            "ttnn/cpp/ttnn/operations/data_movement/permute/device/kernels/compute/"
            "transpose_xw_rm_single_tile_size.cpp",
        .compiler_options = {.opt_level = KernelBuildOptLevel::O3},
        .dfb_bindings =
            {DFBBinding{.dfb_spec_name = SRC_CB, .accessor_name = "cb_in", .endpoint_type = DFBEndpointType::CONSUMER},
             // TILIZE_CB self-loop: produced (tilize) and consumed (transpose) by this kernel alone.
             DFBBinding{
                 .dfb_spec_name = TILIZE_CB, .accessor_name = "cb_tilize", .endpoint_type = DFBEndpointType::PRODUCER},
             DFBBinding{
                 .dfb_spec_name = TILIZE_CB, .accessor_name = "cb_tilize", .endpoint_type = DFBEndpointType::CONSUMER},
             DFBBinding{
                 .dfb_spec_name = OUT_CB, .accessor_name = "cb_out", .endpoint_type = DFBEndpointType::PRODUCER}},
        .compile_time_args = {{"x_block_size", x_block_size}, {"w_block_size", w_block_size}},
        .runtime_arg_schema = {.runtime_arg_names = {"num_blocks"}},
        .hw_config = ComputeHardwareConfig{std::move(compute_cfg)},
    };

    // ---- Assemble ----
    ProgramSpec spec;
    spec.name = "permute_rm_blocked_generic";
    spec.kernels = {std::move(reader), std::move(writer), std::move(compute)};
    spec.dataflow_buffers = {std::move(src_cb), std::move(out_cb), std::move(tilize_cb)};
    spec.tensor_parameters = {std::move(input_param), std::move(output_param)};
    spec.work_units = {WorkUnitSpec{.name = "main", .kernels = {READER, WRITER, COMPUTE}, .target_nodes = all_cores}};

    return ttnn::device_operation::ProgramArtifacts{
        .spec = std::move(spec),
        .run_params = blocked_generic_run_args(operation_attributes, tensor_args, output_tensor)};
}

}  // namespace ttnn::operations::data_movement
