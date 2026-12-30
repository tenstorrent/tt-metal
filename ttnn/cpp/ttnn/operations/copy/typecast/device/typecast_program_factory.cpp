// SPDX-FileCopyrightText: © 2025 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#include "typecast_program_factory.hpp"
#include "typecast_kernel_format.hpp"

#include <string>

#include <tt-metalium/utils/work_split.hpp>
#include <tt-metalium/data_formats/tile_constants.hpp>
#include <tt-metalium/workload/legacy/host_api.hpp>
#include <tt-metalium/utils/math.hpp>
#include <tt-metalium/memory/buffer/mesh_buffer.hpp>

#include "ttnn/operations/core/data_movement_kernel/datamovement_kernel_config.hpp"
#include "ttnn/config.hpp"

namespace ttnn::prim {

using namespace tt::constants;
using namespace tt::tt_metal;

namespace {

// The cores of the interleaved program. split_work_to_cores gives each of its cores at least one page, so with fewer
// pages than cores the core set follows the page count. With size-dependent programs turned off the program runs on
// the whole grid instead, and the cores past the last page get none.
CoreRangeSet interleaved_cores(const CoreCoord& grid, const CoreRangeSet& split_cores) {
    if (ttnn::CONFIG.get<"size_dependent_eltwise_programs">()) {
        return split_cores;
    }
    return CoreRangeSet(CoreRange(CoreCoord{0, 0}, CoreCoord{grid.x - 1, grid.y - 1}));
}

// Kernel sources shared by both factories in this file. The two interleaved dataflow kernels are the
// shared eltwise/unary Metal 2.0 forks, so their binding names (dfb::in / dfb::out, tensor::src /
// tensor::dst, args::num_pages / args::start_id) are those kernels' interface, not this op's choice.
constexpr const char* kReaderSource =
    "ttnn/cpp/ttnn/operations/eltwise/unary/device/kernels/dataflow/reader_unary_interleaved_start_id_metal2.cpp";
constexpr const char* kWriterSource =
    "ttnn/cpp/ttnn/operations/eltwise/unary/device/kernels/dataflow/writer_unary_interleaved_start_id_metal2.cpp";
constexpr const char* kComputeSource =
    "ttnn/cpp/ttnn/operations/copy/typecast/device/kernels/compute/eltwise_typecast.cpp";

// Legacy set unpack_to_dest_mode[in_cb] = UnpackToDestFp32 when preserve_fp32_precision (a no-op in
// the JIT unless the format is Float32), leaving every other CB at Default. The named equivalent is
// an UnpackToDest entry for the input DFB. Metal 2.0 additionally *requires* an explicit entry for a
// consumed Float32 DFB when enable_32_bit_dest is set, where legacy silently defaulted — so supply
// the legacy default (UnpackToSrc, which lowers to UnpackToDestMode::Default) in that case.
// On Quasar an Int32 input must also unpack to Dest: SrcA cannot carry a 32-bit integer.
ComputeHardwareConfig::ComputeUnpackModes make_unpack_modes(
    tt::ARCH arch, const TypecastParams& args, const DFBSpecName& in_dfb, tt::DataFormat input_data_format) {
    ComputeHardwareConfig::ComputeUnpackModes unpack_modes;
    if (args.preserve_fp32_precision || (arch == tt::ARCH::QUASAR && input_data_format == tt::DataFormat::Int32)) {
        unpack_modes.emplace(in_dfb, tt::tt_metal::UnpackMode::UnpackToDest);
    } else if (args.fp32_dest_acc_en && input_data_format == tt::DataFormat::Float32) {
        unpack_modes.emplace(in_dfb, tt::tt_metal::UnpackMode::UnpackToSrc);
    }
    return unpack_modes;
}

// The legacy ComputeConfigDescriptor field values, carried over one-for-one:
//   math_fidelity=HiFi4 -> fpu_math_fidelity; fp32_dest_acc_en -> enable_32_bit_dest;
//   bfp8_pack_precise -> bfp_pack_precision_mode; math_approx_mode=false -> sfpu_precision_mode.
// dst_full_sync_en was left at its legacy default (false), which is double_buffer_dest = true (the
// Metal 2.0 default), so it needs no explicit setting.
// On Quasar (TT-2.x.x) bfp_pack_precision_mode does not exist (MXFP replaces BFP), so it is simply
// omitted there. WH/BH keep the byte-identical legacy config, with the BFP pack knob in config_1xx.
ComputeHardwareConfig make_compute_config(
    tt::ARCH arch, const TypecastParams& args, ComputeHardwareConfig::ComputeUnpackModes unpack_modes) {
    if (arch == tt::ARCH::QUASAR) {
        return ComputeHardwareConfig{
            .fpu_math_fidelity = tt::tt_metal::MathFidelity::HiFi4,
            .sfpu_precision_mode = tt::tt_metal::Precision::Precise,  // legacy math_approx_mode = false
            .enable_32_bit_dest = args.fp32_dest_acc_en,
            .unpack_modes = std::move(unpack_modes),
        };
    }
    return ComputeHardwareConfig{
        .fpu_math_fidelity = tt::tt_metal::MathFidelity::HiFi4,
        .sfpu_precision_mode = tt::tt_metal::Precision::Precise,  // legacy math_approx_mode = false
        .enable_32_bit_dest = args.fp32_dest_acc_en,
        .unpack_modes = std::move(unpack_modes),
        .config_1xx =
            ComputeHardwareConfig::Compute1XXConfig{
                .bfp_pack_precision_mode =
                    args.bfp8_pack_precise ? tt::tt_metal::Precision::Precise : tt::tt_metal::Precision::Approximate,
            },
    };
}

// Returns the interleaved factory's run args: each core's page count and start page, and the
// tensors.
ProgramRunArgs interleaved_run_args(const Tensor& input, const Tensor& output) {
    const bool is_row_major = input.layout() == Layout::ROW_MAJOR;
    const uint32_t num_pages = input.mesh_buffer().num_pages();
    const CoreCoord grid = input.device()->compute_with_storage_grid_size();
    auto [num_cores, all_cores, core_group_1, core_group_2, num_items_per_core_group_1, num_items_per_core_group_2] =
        tt::tt_metal::split_work_to_cores(grid, num_pages, is_row_major);
    (void)num_cores;

    // Use row_wise=true for row-major layout to match row distribution, false for tile layout
    const auto cores_vec = corerange_to_cores(interleaved_cores(grid, all_cores), std::nullopt, is_row_major);

    KernelRunArgs reader_run_args{.kernel = KernelSpecName{"reader"}};
    KernelRunArgs writer_run_args{.kernel = KernelSpecName{"writer"}};
    KernelRunArgs compute_run_args{.kernel = KernelSpecName{"compute"}};
    uint32_t num_items_written = 0;
    for (const auto& core : cores_vec) {
        uint32_t num_items_per_core = 0;
        if (core_group_1.contains(core)) {
            num_items_per_core = num_items_per_core_group_1;
        } else if (core_group_2.contains(core)) {
            num_items_per_core = num_items_per_core_group_2;
        } else if (!all_cores.contains(core)) {
            num_items_per_core = 0;  // a core of the whole grid past the last page (interleaved_cores)
        } else {
            TT_THROW("Core not in specified core ranges");
        }

        AddRuntimeArgsForNode(
            reader_run_args.runtime_arg_values,
            core,
            {{"num_pages", num_items_per_core}, {"start_id", num_items_written}});
        AddRuntimeArgsForNode(
            writer_run_args.runtime_arg_values,
            core,
            {{"num_pages", num_items_per_core}, {"start_id", num_items_written}});
        AddRuntimeArgsForNode(compute_run_args.runtime_arg_values, core, {{"per_core_block_cnt", num_items_per_core}});
        num_items_written += num_items_per_core;
    }

    ProgramRunArgs run_args;
    run_args.kernel_run_args = {std::move(reader_run_args), std::move(writer_run_args), std::move(compute_run_args)};
    run_args.tensor_args = {
        {TensorParamName{"input"}, input.mesh_tensor()}, {TensorParamName{"output"}, output.mesh_tensor()}};
    return run_args;
}

}  // namespace

bool typecast_tile_is_shape_free(const TypecastParams& args, const TypecastInputs& tensor_args) {
    const auto& input = tensor_args.input;
    // An interleaved tensor without tile padding has the same page for every shape,
    // so only the page counts change. A padded tensor keeps the full hash.
    return args.runtime_rows && input.layout() == Layout::TILE && !input.is_sharded() &&
           !args.sub_core_grids.has_value() && !args.output_memory_config.is_sharded() &&
           !tensor_args.preallocated_output.has_value() && input.logical_volume() != 0 &&
           input.logical_shape() == input.padded_shape();
}

ProgramRunArgs TypecastProgramFactory::override_runtime_arguments(
    const TypecastParams& args,
    const TypecastInputs& tensor_args,
    Tensor& output,
    const std::optional<ttnn::MeshCoordinate>& /*mesh_dispatch_coordinate*/) {
    if (!typecast_tile_is_shape_free(args, tensor_args)) {
        // The hash includes the full shapes, so only the tensors change.
        ProgramRunArgs run_args;
        run_args.tensor_args.insert({TensorParamName{"input"}, tensor_args.input.mesh_tensor()});
        run_args.tensor_args.insert({TensorParamName{"output"}, output.mesh_tensor()});
        return run_args;
    }
    return interleaved_run_args(tensor_args.input, output);
}

ttnn::device_operation::ProgramArtifacts TypecastProgramFactory::create_program_artifacts(
    const TypecastParams& args, const TypecastInputs& tensor_args, Tensor& output) {
    using namespace tt;
    using namespace tt::tt_metal;

    const Tensor& input = tensor_args.input;
    const bool is_row_major = input.layout() == Layout::ROW_MAJOR;

    const tt::DataFormat cb_data_format_input = cb_dataformat_for(input.dtype());
    const uint32_t single_tile_size_input = tt::tile_size(cb_data_format_input);
    const tt::DataFormat cb_data_format_output = cb_dataformat_for(output.dtype());
    const uint32_t single_tile_size_output = tt::tile_size(cb_data_format_output);

    const auto* device = input.device();

    // Get number of pages (tiles for TILE layout, rows for ROW_MAJOR layout)
    const uint32_t num_pages = input.mesh_buffer().num_pages();

    // Each DFB entry holds one tile, because the compute kernel unpacks and packs whole tiles.
    // A ROW_MAJOR page can be shorter or longer than a tile, so it takes as many entries as it needs.
    const uint32_t input_page_size = is_row_major ? input.mesh_buffer().page_size() : single_tile_size_input;
    const uint32_t output_page_size = is_row_major ? output.mesh_buffer().page_size() : single_tile_size_output;
    // Each input page is written to the output page at the same index.
    if (is_row_major) {
        const uint32_t input_elements_per_page = input_page_size / tt::datum_size(cb_data_format_input);
        const uint32_t output_elements_per_page = output_page_size / tt::datum_size(cb_data_format_output);
        TT_FATAL(
            input.mesh_buffer().num_pages() == output.mesh_buffer().num_pages() &&
                input_elements_per_page == output_elements_per_page,
            "Row-major typecast requires matching page geometry, got input {} pages of {} elements and output {} "
            "pages of {} elements",
            input.mesh_buffer().num_pages(),
            input_elements_per_page,
            output.mesh_buffer().num_pages(),
            output_elements_per_page);
    }
    const uint32_t entries_per_page =
        is_row_major ? tt::div_up(input_page_size / tt::datum_size(cb_data_format_input), TILE_HW) : 1u;

    const CoreCoord compute_with_storage_grid_size = device->compute_with_storage_grid_size();
    auto [num_cores, all_cores, core_group_1, core_group_2, num_items_per_core_group_1, num_items_per_core_group_2] =
        tt::tt_metal::split_work_to_cores(compute_with_storage_grid_size, num_pages, is_row_major);
    (void)num_cores;

    // ---- Resource names ----
    const DFBSpecName IN_DFB{"in"};    // legacy CBIndex::c_0
    const DFBSpecName OUT_DFB{"out"};  // legacy CBIndex::c_2
    const TensorParamName INPUT{"input"};
    const TensorParamName OUTPUT{"output"};
    const KernelSpecName READER{"reader"};
    const KernelSpecName WRITER{"writer"};
    const KernelSpecName COMPUTE{"compute"};

    constexpr uint32_t num_input_pages = 2;
    constexpr uint32_t num_output_pages = 2;
    const DataflowBufferSpec in_dfb{
        .unique_id = IN_DFB,
        .entry_size = single_tile_size_input,
        .num_entries = num_input_pages * entries_per_page,
        .data_format_metadata = cb_data_format_input,
    };
    const DataflowBufferSpec out_dfb{
        .unique_id = OUT_DFB,
        .entry_size = single_tile_size_output,
        .num_entries = num_output_pages * entries_per_page,
        .data_format_metadata = cb_data_format_output,
    };

    TensorSpecRelaxations relaxations;
    relaxations.dynamic_tensor_shape = typecast_tile_is_shape_free(args, tensor_args);
    relaxations.match_page_size = relaxations.dynamic_tensor_shape;
    const TensorParameter input_param{.unique_id = INPUT, .spec = input.tensor_spec(), .relaxations = relaxations};
    const TensorParameter output_param{.unique_id = OUTPUT, .spec = output.tensor_spec(), .relaxations = relaxations};

    const KernelSpec reader{
        .unique_id = READER,
        .source = kReaderSource,
        .compiler_options =
            {.defines =
                 {{"ENTRIES_PER_PAGE", std::to_string(entries_per_page)},
                  {"PAGE_BYTES", std::to_string(input_page_size)}}},
        .dfb_bindings = {DFBBinding{
            .dfb_spec_name = IN_DFB, .accessor_name = "in", .endpoint_type = DFBEndpointType::PRODUCER}},
        .tensor_bindings = {TensorBinding{.tensor_parameter_name = INPUT, .accessor_name = "src"}},
        .runtime_arg_schema = {.runtime_arg_names = {"num_pages", "start_id"}},
        .hw_config = ttnn::create_reader_datamovement_config(),
    };

    const KernelSpec writer{
        .unique_id = WRITER,
        .source = kWriterSource,
        .compiler_options =
            {.defines =
                 {{"ENTRIES_PER_PAGE", std::to_string(entries_per_page)},
                  {"PAGE_BYTES", std::to_string(output_page_size)}}},
        .dfb_bindings = {DFBBinding{
            .dfb_spec_name = OUT_DFB, .accessor_name = "out", .endpoint_type = DFBEndpointType::CONSUMER}},
        .tensor_bindings = {TensorBinding{.tensor_parameter_name = OUTPUT, .accessor_name = "dst"}},
        .runtime_arg_schema = {.runtime_arg_names = {"num_pages", "start_id"}},
        .hw_config = ttnn::create_writer_datamovement_config(),
    };

    // One compute kernel for both core groups. The item count per core is a
    // runtime arg, so the groups differ only in their runtime args and the
    // compute binary does not depend on the item count. A row-major tensor's
    // width still reaches the binaries through entries_per_page.
    const KernelSpec compute{
        .unique_id = COMPUTE,
        .source = kComputeSource,
        .compiler_options = {.opt_level = KernelBuildOptLevel::O3},
        .dfb_bindings =
            {DFBBinding{.dfb_spec_name = IN_DFB, .accessor_name = "in", .endpoint_type = DFBEndpointType::CONSUMER},
             DFBBinding{.dfb_spec_name = OUT_DFB, .accessor_name = "out", .endpoint_type = DFBEndpointType::PRODUCER}},
        .compile_time_args =
            {{"per_core_block_dim", entries_per_page},
             {"in_data_format",
              typecast_kernel_data_format(
                  datatype_to_dataformat_converter(input.dtype()), input.device()->arch() == tt::ARCH::QUASAR)},
             {"out_data_format",
              typecast_kernel_data_format(
                  datatype_to_dataformat_converter(output.dtype()), input.device()->arch() == tt::ARCH::QUASAR)}},
        .runtime_arg_schema = {.runtime_arg_names = {"per_core_block_cnt"}},
        .hw_config = make_compute_config(
            device->arch(), args, make_unpack_modes(device->arch(), args, IN_DFB, cb_data_format_input)),
    };

    Group<KernelSpec> kernels = {reader, writer, compute};
    Group<WorkUnitSpec> work_units = {
        WorkUnitSpec{
            .name = "typecast",
            .kernels = {READER, WRITER, COMPUTE},
            .target_nodes = interleaved_cores(compute_with_storage_grid_size, all_cores)}};

    ProgramSpec spec{
        .name = "typecast",
        .kernels = std::move(kernels),
        .dataflow_buffers = {in_dfb, out_dfb},
        .tensor_parameters = {input_param, output_param},
        .work_units = std::move(work_units),
    };

    return ttnn::device_operation::ProgramArtifacts{
        .spec = std::move(spec), .run_params = interleaved_run_args(input, output)};
}

// For sub_core_grids
ttnn::device_operation::ProgramArtifacts TypecastSubgridProgramFactory::create_program_artifacts(
    const TypecastParams& args, const TypecastInputs& tensor_args, Tensor& output) {
    using namespace tt;
    using namespace tt::tt_metal;

    const auto& input = tensor_args.input;
    const auto& sub_core_grids = args.sub_core_grids;

    TT_FATAL(sub_core_grids.has_value(), "sub_core_grids cannot be null");

    tt::DataFormat cb_data_format = cb_dataformat_for(input.dtype());
    uint32_t single_tile_size = tt::tile_size(cb_data_format);
    tt::DataFormat cb_data_format_output = cb_dataformat_for(output.dtype());
    uint32_t single_tile_size_output = tt::tile_size(cb_data_format_output);

    const auto* device = input.device();

    uint32_t ntiles = input.physical_volume() / tt::constants::TILE_HW;
    uint32_t ncores = sub_core_grids->num_cores();

    TT_FATAL(ncores != 0, "number of cores cannot be 0");

    for (uint32_t core_id = ncores; core_id >= 1; core_id--) {
        if (ntiles % ncores == 0) {
            break;
        }
        ncores--;
    }
    TT_FATAL(
        (ntiles % (ncores) == 0), "{} num of tiles are not split uniformly across {} num of cores", ntiles, ncores);

    auto cores = corerange_to_cores(sub_core_grids.value(), ncores, true);
    auto all_cores = num_cores_to_corerangeset_in_subcoregrids(cores[0], ncores, sub_core_grids.value(), true);
    if (ncores == 1) {
        all_cores = ttnn::CoreRangeSet(ttnn::CoreRange(cores[0]));
    }

    // ---- Resource names ----
    const DFBSpecName IN_DFB{"in"};    // legacy CBIndex::c_0
    const DFBSpecName OUT_DFB{"out"};  // legacy CBIndex::c_2
    const TensorParamName INPUT{"input"};
    const TensorParamName OUTPUT{"output"};
    const KernelSpecName READER{"reader"};
    const KernelSpecName WRITER{"writer"};
    const KernelSpecName COMPUTE{"compute"};

    constexpr uint32_t num_input_tiles = 2;
    constexpr uint32_t num_output_tiles = 2;
    const DataflowBufferSpec in_dfb{
        .unique_id = IN_DFB,
        .entry_size = single_tile_size,
        .num_entries = num_input_tiles,
        .data_format_metadata = cb_data_format,
    };
    const DataflowBufferSpec out_dfb{
        .unique_id = OUT_DFB,
        .entry_size = single_tile_size_output,
        .num_entries = num_output_tiles,
        .data_format_metadata = cb_data_format_output,
    };

    const TensorParameter input_param{.unique_id = INPUT, .spec = input.tensor_spec()};
    const TensorParameter output_param{.unique_id = OUTPUT, .spec = output.tensor_spec()};

    const KernelSpec reader{
        .unique_id = READER,
        .source = kReaderSource,
        .dfb_bindings = {DFBBinding{
            .dfb_spec_name = IN_DFB, .accessor_name = "in", .endpoint_type = DFBEndpointType::PRODUCER}},
        .tensor_bindings = {TensorBinding{.tensor_parameter_name = INPUT, .accessor_name = "src"}},
        .runtime_arg_schema = {.runtime_arg_names = {"num_pages", "start_id"}},
        .hw_config = ttnn::create_reader_datamovement_config(),
    };

    const KernelSpec writer{
        .unique_id = WRITER,
        .source = kWriterSource,
        .dfb_bindings = {DFBBinding{
            .dfb_spec_name = OUT_DFB, .accessor_name = "out", .endpoint_type = DFBEndpointType::CONSUMER}},
        .tensor_bindings = {TensorBinding{.tensor_parameter_name = OUTPUT, .accessor_name = "dst"}},
        .runtime_arg_schema = {.runtime_arg_names = {"num_pages", "start_id"}},
        .hw_config = ttnn::create_writer_datamovement_config(),
    };

    uint32_t ntiles_per_core = ntiles / ncores;
    const KernelSpec compute{
        .unique_id = COMPUTE,
        .source = kComputeSource,
        .compiler_options = {.opt_level = KernelBuildOptLevel::O3},
        .dfb_bindings =
            {DFBBinding{.dfb_spec_name = IN_DFB, .accessor_name = "in", .endpoint_type = DFBEndpointType::CONSUMER},
             DFBBinding{.dfb_spec_name = OUT_DFB, .accessor_name = "out", .endpoint_type = DFBEndpointType::PRODUCER}},
        .compile_time_args =
            {{"per_core_block_dim", 1u},
             {"in_data_format",
              typecast_kernel_data_format(
                  datatype_to_dataformat_converter(input.dtype()), input.device()->arch() == tt::ARCH::QUASAR)},
             {"out_data_format",
              typecast_kernel_data_format(
                  datatype_to_dataformat_converter(output.dtype()), input.device()->arch() == tt::ARCH::QUASAR)}},
        .runtime_arg_schema = {.runtime_arg_names = {"per_core_block_cnt"}},
        .hw_config =
            make_compute_config(device->arch(), args, make_unpack_modes(device->arch(), args, IN_DFB, cb_data_format)),
    };

    KernelRunArgs reader_run_args{.kernel = READER};
    KernelRunArgs writer_run_args{.kernel = WRITER};
    KernelRunArgs compute_run_args{.kernel = COMPUTE};
    uint32_t tile_start_id = 0;
    for (auto core : cores) {
        AddRuntimeArgsForNode(
            reader_run_args.runtime_arg_values, core, {{"num_pages", ntiles_per_core}, {"start_id", tile_start_id}});
        AddRuntimeArgsForNode(
            writer_run_args.runtime_arg_values, core, {{"num_pages", ntiles_per_core}, {"start_id", tile_start_id}});
        AddRuntimeArgsForNode(compute_run_args.runtime_arg_values, core, {{"per_core_block_cnt", ntiles_per_core}});
        tile_start_id += ntiles_per_core;
    }

    ProgramSpec spec{
        .name = "typecast_subgrid",
        .kernels = {reader, writer, compute},
        .dataflow_buffers = {in_dfb, out_dfb},
        .tensor_parameters = {input_param, output_param},
        .work_units = {WorkUnitSpec{
            .name = "typecast_subgrid", .kernels = {READER, WRITER, COMPUTE}, .target_nodes = all_cores}},
    };

    ProgramRunArgs run_args;
    run_args.kernel_run_args = {std::move(reader_run_args), std::move(writer_run_args), std::move(compute_run_args)};
    run_args.tensor_args = {{INPUT, input.mesh_tensor()}, {OUTPUT, output.mesh_tensor()}};

    return ttnn::device_operation::ProgramArtifacts{.spec = std::move(spec), .run_params = std::move(run_args)};
}

}  // namespace ttnn::prim
