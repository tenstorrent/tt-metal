// SPDX-FileCopyrightText: © 2024 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#include <cmath>
#include <tuple>
#include <vector>

#include "clone_device_operation.hpp"
#include <tt-metalium/utils/work_split.hpp>
#include <tt-metalium/utils/math.hpp>
#include "ttnn/operations/math.hpp"
#include "ttnn/operations/data_movement/common/shard_extents.hpp"
#include "ttnn/operations/core/compute_kernel/compute_kernel_config.hpp"
#include "ttnn/operations/core/data_movement_kernel/datamovement_kernel_config.hpp"

namespace ttnn::operations::data_movement::clone {

using namespace tt::constants;
using namespace tt::tt_metal;

ttnn::device_operation::ProgramArtifacts CloneProgramFactory::create_program_artifacts(
    const CloneOperation::operation_attributes_t& operation_attributes,
    const CloneOperation::tensor_args_t& tensor_args,
    CloneOperation::tensor_return_value_t& output) {
    const auto& input = tensor_args.input;
    auto input_data_format = datatype_to_dataformat_converter(input.dtype());
    auto output_data_format = datatype_to_dataformat_converter(output.dtype());
    bool convert_dtype = input_data_format != output_data_format;
    bool tilized = output.layout() == Layout::TILE;
    auto compute_unit_size = [&](const auto& tensor, const auto& data_format) {
        return tilized ? tt::tile_size(data_format) : tensor.logical_shape()[-1] * tensor.element_size();
    };
    uint32_t input_unit_size = compute_unit_size(input, input_data_format);
    uint32_t output_unit_size = compute_unit_size(output, output_data_format);
    uint32_t num_units =
        tilized ? output.physical_volume() / TILE_HW : output.physical_volume() / output.logical_shape()[-1];

    auto output_memory_layout = output.memory_config().memory_layout();
    bool is_sharded = output_memory_layout != TensorMemoryLayout::INTERLEAVED;
    // The sharded kernels walk the shard resident in the core's own L1, so they only apply when both
    // sides are L1-sharded. DRAM shards go through the TensorAccessor (page-id) kernels instead.
    bool shards_in_l1 = is_sharded && input.memory_config().is_l1() && output.memory_config().is_l1();
    if (is_sharded && !shards_in_l1 && !tilized) {
        // A row-major sharded page is one shard-width stick, not a full tensor row.
        input_unit_size = input.buffer()->page_size();
        output_unit_size = output.buffer()->page_size();
        num_units = output.buffer()->num_pages();
    }

    uint32_t num_cores = 0;
    CoreRangeSet all_cores;
    CoreRangeSet core_group_1;
    CoreRangeSet core_group_2;
    uint32_t num_units_per_core_group_1 = 0;
    uint32_t num_units_per_core_group_2 = 0;
    std::vector<CoreCoord> cores;

    if (shards_in_l1) {
        auto shard_spec = output.buffer()->shard_spec();
        all_cores = shard_spec.grid();

        uint32_t shard_width = shard_spec.shape()[1];

        // For row-major sharded, the unit (stick) size must be the shard width, not the
        // full tensor width. Using tensor width causes OOB reads past the shard boundary.
        if (!tilized) {
            input_unit_size = shard_width * input.element_size();
            output_unit_size = shard_width * output.element_size();
        }
    } else if (operation_attributes.sub_core_grids.has_value()) {
        std::tie(
            num_cores, all_cores, core_group_1, core_group_2, num_units_per_core_group_1, num_units_per_core_group_2) =
            split_work_to_cores(*operation_attributes.sub_core_grids, num_units);
        // The runtime-args loop below gives the first core_group_1.num_cores() cores the group-1 share.
        cores = corerange_to_cores(core_group_1);
        const auto group_2_cores = corerange_to_cores(core_group_2);
        cores.insert(cores.end(), group_2_cores.begin(), group_2_cores.end());
    } else {
        auto compute_with_storage_grid_size = output.device()->compute_with_storage_grid_size();
        auto
            [num_cores_result,
             all_cores_result,
             core_group_1_result,
             core_group_2_result,
             num_units_per_core_group_1_result,
             num_units_per_core_group_2_result] = split_work_to_cores(compute_with_storage_grid_size, num_units);
        num_cores = num_cores_result;
        all_cores = all_cores_result;
        core_group_1 = core_group_1_result;
        core_group_2 = core_group_2_result;
        num_units_per_core_group_1 = num_units_per_core_group_1_result;
        num_units_per_core_group_2 = num_units_per_core_group_2_result;
        cores = grid_to_cores(num_cores, compute_with_storage_grid_size.x, compute_with_storage_grid_size.y);
    }

    auto alignment = input.mesh_buffer().alignment();
    uint32_t aligned_input_unit_size = tt::align(input_unit_size, alignment);
    uint32_t aligned_output_unit_size = tt::align(output_unit_size, alignment);

    // ---------------------------------------------------------------------
    // Program-scope resource names (typed handles → generated dfb:: / tensor:: tokens)
    // ---------------------------------------------------------------------
    const DFBSpecName SRC{"src"};
    const DFBSpecName DST{"dst"};
    const KernelSpecName READER{"reader"};
    const KernelSpecName WRITER{"writer"};
    const KernelSpecName COMPUTE{"compute"};
    const TensorParamName INPUT{"input"};
    const TensorParamName OUTPUT{"output"};

    // The writer consumes DST when converting dtype (compute produces DST), otherwise it
    // consumes SRC directly (reader → writer, no compute). The writer kernel names its
    // endpoint `dfb::dst` in both cases; only which DataflowBufferSpec it binds changes.
    const DFBSpecName writer_dfb = convert_dtype ? DST : SRC;

    // ---------------------------------------------------------------------
    // DataflowBufferSpecs (replaces the legacy source / dest CBs; c_4 / c_20)
    // ---------------------------------------------------------------------
    ProgramSpec spec;
    spec.name = "clone";

    spec.dataflow_buffers.push_back(DataflowBufferSpec{
        .unique_id = SRC,
        .entry_size = aligned_input_unit_size,
        .num_entries = 2,
        .data_format_metadata = input_data_format,
    });
    if (convert_dtype) {
        spec.dataflow_buffers.push_back(DataflowBufferSpec{
            .unique_id = DST,
            .entry_size = aligned_output_unit_size,
            .num_entries = 2,
            .data_format_metadata = output_data_format,
        });
    }

    // ---------------------------------------------------------------------
    // Tensor parameters (typed bindings replace the buffer-address RTA slot 0)
    // ---------------------------------------------------------------------
    spec.tensor_parameters.push_back(TensorParameter{.unique_id = INPUT, .spec = input.tensor_spec()});
    spec.tensor_parameters.push_back(TensorParameter{.unique_id = OUTPUT, .spec = output.tensor_spec()});

    // ---------------------------------------------------------------------
    // Kernel sources (per config branch)
    // ---------------------------------------------------------------------
    const char* read_kernel_path;
    const char* write_kernel_path;
    if (shards_in_l1) {
        read_kernel_path =
            tilized ? "ttnn/cpp/ttnn/operations/data_movement/clone/device/kernels/read_kernel_sharded.cpp"
                    : "ttnn/cpp/ttnn/operations/data_movement/clone/device/kernels/read_kernel_rm_sharded.cpp";
        write_kernel_path =
            tilized ? "ttnn/cpp/ttnn/operations/data_movement/clone/device/kernels/write_kernel_sharded.cpp"
                    : "ttnn/cpp/ttnn/operations/data_movement/clone/device/kernels/write_kernel_rm_sharded.cpp";
    } else {
        read_kernel_path = tilized ? "ttnn/cpp/ttnn/operations/data_movement/clone/device/kernels/read_kernel.cpp"
                                   : "ttnn/cpp/ttnn/operations/data_movement/clone/device/kernels/read_kernel_rm.cpp";
        write_kernel_path = tilized ? "ttnn/cpp/ttnn/operations/data_movement/clone/device/kernels/write_kernel.cpp"
                                    : "ttnn/cpp/ttnn/operations/data_movement/clone/device/kernels/write_kernel_rm.cpp";
    }

    // Reader / writer runtime-arg schema (buffer addresses now ride the TensorBinding;
    // the TensorAccessor paths carry a per-node start_id, the L1-sharded paths do not).
    Group<std::string> rta_names;
    if (tilized) {
        rta_names = shards_in_l1 ? Group<std::string>{"num_tile_rows", "num_tile_cols", "shard_width_tiles"}
                                 : Group<std::string>{"num_tiles", "start_id"};
    } else {
        rta_names = shards_in_l1 ? Group<std::string>{"stick_size", "stick_stride", "num_sticks"}
                                 : Group<std::string>{"stick_size", "num_sticks", "start_id"};
    }

    // ---------------------------------------------------------------------
    // Reader / writer KernelSpecs
    // ---------------------------------------------------------------------
    KernelSpec reader{
        .unique_id = READER,
        .source = read_kernel_path,
        .dfb_bindings = {DFBBinding{
            .dfb_spec_name = SRC, .accessor_name = "src", .endpoint_type = DFBEndpointType::PRODUCER}},
        .tensor_bindings = {TensorBinding{.tensor_parameter_name = INPUT, .accessor_name = "input"}},
        .runtime_arg_schema = {.runtime_arg_names = rta_names},
        .hw_config = ttnn::create_reader_datamovement_config(),
    };
    KernelSpec writer{
        .unique_id = WRITER,
        .source = write_kernel_path,
        .dfb_bindings = {DFBBinding{
            .dfb_spec_name = writer_dfb, .accessor_name = "dst", .endpoint_type = DFBEndpointType::CONSUMER}},
        .tensor_bindings = {TensorBinding{.tensor_parameter_name = OUTPUT, .accessor_name = "output"}},
        .runtime_arg_schema = {.runtime_arg_names = rta_names},
        .hw_config = ttnn::create_writer_datamovement_config(),
    };
    spec.kernels.push_back(reader);
    spec.kernels.push_back(writer);

    // ---------------------------------------------------------------------
    // Compute KernelSpec for dtype conversion
    // ---------------------------------------------------------------------
    if (convert_dtype) {
        auto compute_hw = ttnn::to_compute_hardware_config(operation_attributes.compute_kernel_config);
        // Metal 2.0 requires an explicit unpack_modes entry when a compute kernel consumes a
        // Float32 DFB with a 32-bit dest register. Legacy ComputeConfigDescriptor left
        // unpack_to_dest_mode default (== UnpackToSrc); mirror that value faithfully.
        if (input.device()->arch() != tt::ARCH::QUASAR) {
            if (input_data_format == tt::DataFormat::Float32 && compute_hw.enable_32_bit_dest) {
                compute_hw.unpack_modes = ComputeHardwareConfig::ComputeUnpackModes{{SRC, UnpackMode::UnpackToSrc}};
            }
        }

        spec.kernels.push_back(KernelSpec{
            .unique_id = COMPUTE,
            .source = "ttnn/cpp/ttnn/operations/data_movement/clone/device/kernels/compute_kernel.cpp",
            .compiler_options = {.opt_level = KernelBuildOptLevel::O3},
            .dfb_bindings =
                {DFBBinding{.dfb_spec_name = SRC, .accessor_name = "src", .endpoint_type = DFBEndpointType::CONSUMER},
                 DFBBinding{.dfb_spec_name = DST, .accessor_name = "dst", .endpoint_type = DFBEndpointType::PRODUCER}},
            .runtime_arg_schema = {.runtime_arg_names = {"num_tiles"}},
            .hw_config = compute_hw,
        });
    }

    // ---------------------------------------------------------------------
    // Work units (placement). One work unit over all_cores hosts reader + writer, plus the
    // compute kernel when converting dtype.
    // ---------------------------------------------------------------------
    WorkUnitSpec main_work_unit{.name = "main", .kernels = {READER, WRITER}, .target_nodes = all_cores};
    if (convert_dtype) {
        main_work_unit.kernels.push_back(COMPUTE);
    }
    spec.work_units.push_back(std::move(main_work_unit));

    // ---------------------------------------------------------------------
    // Runtime args (per node). Legacy node-first loop preserved; AddRuntimeArgsForNode
    // transposes into the name-first ProgramRunArgs table.
    // ---------------------------------------------------------------------
    ProgramRunArgs run_args;
    KernelRunArgs reader_ra{.kernel = READER};
    KernelRunArgs writer_ra{.kernel = WRITER};
    KernelRunArgs compute_ra{.kernel = COMPUTE};

    if (shards_in_l1) {
        // Input and output have identical shard specs and padded shapes, so the output's shard layout
        // describes both sides.
        const ShardSpecBuffer buffer_shard_spec = output.buffer()->shard_spec();
        const uint32_t shard_width_tiles = buffer_shard_spec.shape_in_pages()[1];
        // Walk the shard's own CoreRangeSet, not a bbox rectangle (wrong unless the grid is a rectangle at the origin).
        // Each core copies only the pages of its shard that lie in the tensor. Grid cores without a shard get
        // zero counts and do no transfer.
        using ttnn::operations::data_movement::common::ShardExtent;
        const std::vector<ShardExtent> core_extents = ttnn::operations::data_movement::common::shard_extents(
            output_memory_layout,
            buffer_shard_spec.grid(),
            buffer_shard_spec.orientation(),
            buffer_shard_spec.shape_in_pages(),
            buffer_shard_spec.tensor2d_shape_in_pages);
        // The kernels step one DFB tile per page, so a tile must fill its page slot exactly.
        TT_ASSERT(
            !tilized || (input_unit_size == input.buffer()->aligned_page_size() &&
                         output_unit_size == output.buffer()->aligned_page_size()),
            "Clone: a tile must be the size of an aligned shard page");
        // Row-major sticks sit in the shard at the buffer's aligned page size, which can exceed the stick size.
        const auto input_stick_stride = static_cast<uint32_t>(input.buffer()->aligned_page_size());
        const auto output_stick_stride = static_cast<uint32_t>(output.buffer()->aligned_page_size());

        for (const ShardExtent& extent : core_extents) {
            // A row-major page is one shard-wide stick, so a row-major extent has at most one column.
            const uint32_t num_pages = extent.num_rows * extent.num_cols;
            if (tilized) {
                AddRuntimeArgsForNode(
                    reader_ra.runtime_arg_values,
                    extent.core,
                    {{"num_tile_rows", extent.num_rows},
                     {"num_tile_cols", extent.num_cols},
                     {"shard_width_tiles", shard_width_tiles}});
                AddRuntimeArgsForNode(
                    writer_ra.runtime_arg_values,
                    extent.core,
                    {{"num_tile_rows", extent.num_rows},
                     {"num_tile_cols", extent.num_cols},
                     {"shard_width_tiles", shard_width_tiles}});
            } else {
                AddRuntimeArgsForNode(
                    reader_ra.runtime_arg_values,
                    extent.core,
                    {{"stick_size", input_unit_size}, {"stick_stride", input_stick_stride}, {"num_sticks", num_pages}});
                AddRuntimeArgsForNode(
                    writer_ra.runtime_arg_values,
                    extent.core,
                    {{"stick_size", output_unit_size},
                     {"stick_stride", output_stick_stride},
                     {"num_sticks", num_pages}});
            }
            if (convert_dtype) {
                AddRuntimeArgsForNode(compute_ra.runtime_arg_values, extent.core, {{"num_tiles", num_pages}});
            }
        }
    } else {
        uint32_t start_id = 0;
        uint32_t num_cores_group_1 = core_group_1.num_cores();
        for (size_t i = 0; i < cores.size(); ++i) {
            const auto& core = cores[i];
            uint32_t num_units_per_core =
                i < num_cores_group_1 ? num_units_per_core_group_1 : num_units_per_core_group_2;

            if (tilized) {
                AddRuntimeArgsForNode(
                    reader_ra.runtime_arg_values, core, {{"num_tiles", num_units_per_core}, {"start_id", start_id}});
                AddRuntimeArgsForNode(
                    writer_ra.runtime_arg_values, core, {{"num_tiles", num_units_per_core}, {"start_id", start_id}});
            } else {
                AddRuntimeArgsForNode(
                    reader_ra.runtime_arg_values,
                    core,
                    {{"stick_size", input_unit_size}, {"num_sticks", num_units_per_core}, {"start_id", start_id}});
                AddRuntimeArgsForNode(
                    writer_ra.runtime_arg_values,
                    core,
                    {{"stick_size", output_unit_size}, {"num_sticks", num_units_per_core}, {"start_id", start_id}});
            }
            if (convert_dtype) {
                AddRuntimeArgsForNode(compute_ra.runtime_arg_values, core, {{"num_tiles", num_units_per_core}});
            }
            start_id += num_units_per_core;
        }
    }

    run_args.kernel_run_args.push_back(std::move(reader_ra));
    run_args.kernel_run_args.push_back(std::move(writer_ra));
    if (convert_dtype) {
        run_args.kernel_run_args.push_back(std::move(compute_ra));
    }

    run_args.tensor_args.emplace(INPUT, TensorArgument{input.mesh_tensor()});
    run_args.tensor_args.emplace(OUTPUT, TensorArgument{output.mesh_tensor()});

    return ttnn::device_operation::ProgramArtifacts{.spec = std::move(spec), .run_params = std::move(run_args)};
}

}  // namespace ttnn::operations::data_movement::clone
