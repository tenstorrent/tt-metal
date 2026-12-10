// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#include "typecast_rm_chunked_program_factory.hpp"
#include "typecast_kernel_format.hpp"

#include <tt-metalium/utils/work_split.hpp>
#include <tt-metalium/data_formats/tile_constants.hpp>
#include <tt-metalium/workload/legacy/host_api.hpp>
#include <tt-metalium/utils/math.hpp>
#include <tt-metalium/memory/buffer/mesh_buffer.hpp>
#include <tt_stl/span.hpp>

#include "ttnn/operations/core/data_movement_kernel/datamovement_kernel_config.hpp"

namespace ttnn::prim {

using namespace tt::constants;
using namespace tt::tt_metal;

namespace {
struct ChunkSizeConfig {
    uint32_t input_full_chunk_size_bytes;          // actual bytes read from DRAM per full chunk
    uint32_t output_full_chunk_size_bytes;         // actual bytes written to DRAM per full chunk
    uint32_t input_partial_chunk_size_bytes;       // actual bytes read from DRAM for partial chunk
    uint32_t output_partial_chunk_size_bytes;      // actual bytes written to DRAM for partial chunk
    uint32_t padded_input_full_chunk_size_bytes;   // CB page size (one full hardware tile)
    uint32_t padded_output_full_chunk_size_bytes;  // CB page size (one full hardware tile)
    uint32_t full_chunks_per_row;
    uint32_t partial_chunks_per_row;
};

ChunkSizeConfig calculate_chunk_config(
    uint32_t row_width_elements, uint32_t input_element_size, uint32_t output_element_size) {
    constexpr uint32_t max_elements_per_chunk = TILE_HW;
    const uint32_t elements_per_full_chunk = std::min(max_elements_per_chunk, row_width_elements);

    // Actual chunk sizes in bytes (for DRAM reads/writes)
    const uint32_t input_full_chunk_size_bytes = elements_per_full_chunk * input_element_size;
    const uint32_t output_full_chunk_size_bytes = elements_per_full_chunk * output_element_size;

    // copy_tile and pack_tile always access a full hardware tile. Keep each CB page at least
    // that large so an LLK operation cannot cross into the next double-buffered page.
    constexpr uint32_t padded_full_elements = TILE_HW;
    const uint32_t padded_input_full_chunk_size_bytes = padded_full_elements * input_element_size;
    const uint32_t padded_output_full_chunk_size_bytes = padded_full_elements * output_element_size;

    // Calculate how many chunks per row
    const uint32_t full_chunks_per_row = row_width_elements / elements_per_full_chunk;
    const uint32_t remainder = row_width_elements % elements_per_full_chunk;
    const uint32_t partial_chunks_per_row = (remainder > 0) ? 1 : 0;
    const uint32_t input_partial_chunk_size_bytes = remainder * input_element_size;
    const uint32_t output_partial_chunk_size_bytes = remainder * output_element_size;

    return ChunkSizeConfig{
        .input_full_chunk_size_bytes = input_full_chunk_size_bytes,
        .output_full_chunk_size_bytes = output_full_chunk_size_bytes,
        .input_partial_chunk_size_bytes = input_partial_chunk_size_bytes,
        .output_partial_chunk_size_bytes = output_partial_chunk_size_bytes,
        .padded_input_full_chunk_size_bytes = padded_input_full_chunk_size_bytes,
        .padded_output_full_chunk_size_bytes = padded_output_full_chunk_size_bytes,
        .full_chunks_per_row = full_chunks_per_row,
        .partial_chunks_per_row = partial_chunks_per_row,
    };
}

// This struct holds the work split, which the program
// (create_program_artifacts) and its run args (rm_chunked_run_args) share so
// the two cannot disagree on the cores. The split counts logical rows and
// width, since the kernels skip the input's padding rows and columns.
struct RmChunkedWorkSplit {
    ChunkSizeConfig chunk_config;
    CoreRangeSet all_cores;
    CoreRangeSet core_group_1;
    uint32_t num_rows_per_core_group_1;
    uint32_t num_rows_per_core_group_2;
};

RmChunkedWorkSplit rm_chunked_work_split(const Tensor& input, const Tensor& output) {
    const auto& logical_shape = input.logical_shape();
    uint32_t num_rows = 1;
    for (uint32_t i = 0; i + 1 < logical_shape.rank(); ++i) {
        num_rows *= logical_shape[i];
    }
    const ChunkSizeConfig chunk_config = calculate_chunk_config(
        logical_shape[-1],
        tt::datum_size(cb_dataformat_for(input.dtype())),
        tt::datum_size(cb_dataformat_for(output.dtype())));
    auto [num_cores, all_cores, core_group_1, core_group_2, num_rows_per_core_group_1, num_rows_per_core_group_2] =
        tt::tt_metal::split_work_to_cores(input.device()->compute_with_storage_grid_size(), num_rows, true);
    (void)num_cores;
    (void)core_group_2;
    return RmChunkedWorkSplit{
        .chunk_config = chunk_config,
        .all_cores = all_cores,
        .core_group_1 = core_group_1,
        .num_rows_per_core_group_1 = num_rows_per_core_group_1,
        .num_rows_per_core_group_2 = num_rows_per_core_group_2,
    };
}

tt::tt_metal::ProgramRunArgs rm_chunked_run_args(const Tensor& input, const Tensor& output) {
    using namespace tt::tt_metal;
    const KernelSpecName READER{"reader"};
    const KernelSpecName WRITER{"writer"};
    const KernelSpecName COMPUTE{"compute"};

    const RmChunkedWorkSplit split = rm_chunked_work_split(input, output);
    const uint32_t chunks_per_row_total =
        split.chunk_config.full_chunks_per_row + split.chunk_config.partial_chunks_per_row;

    KernelRunArgs reader_run_args{.kernel = READER};
    KernelRunArgs writer_run_args{.kernel = WRITER};
    KernelRunArgs compute_run_args{.kernel = COMPUTE};
    uint32_t row_idx = 0;
    for (const auto& core : corerange_to_cores(split.all_cores, std::nullopt, true)) {
        const uint32_t num_rows_for_core =
            split.core_group_1.contains(core) ? split.num_rows_per_core_group_1 : split.num_rows_per_core_group_2;
        AddRuntimeArgsForNode(
            reader_run_args.runtime_arg_values, core, {{"num_rows", num_rows_for_core}, {"start_row_id", row_idx}});
        AddRuntimeArgsForNode(
            writer_run_args.runtime_arg_values, core, {{"num_rows", num_rows_for_core}, {"start_row_id", row_idx}});
        AddRuntimeArgsForNode(
            compute_run_args.runtime_arg_values,
            core,
            {{"per_core_block_cnt", num_rows_for_core * chunks_per_row_total}});
        row_idx += num_rows_for_core;
    }

    ProgramRunArgs run_args;
    run_args.kernel_run_args = {std::move(reader_run_args), std::move(writer_run_args), std::move(compute_run_args)};
    run_args.tensor_args = {
        {TensorParamName{"input"}, input.mesh_tensor()}, {TensorParamName{"output"}, output.mesh_tensor()}};
    return run_args;
}

}  // anonymous namespace

bool typecast_rm_chunked_is_shape_free(const TypecastParams& args, const TypecastInputs& tensor_args) {
    const auto& input = tensor_args.input;
    // A padded input keeps the full hash, since the kernels take its logical
    // and padded heights at compile time.
    return args.runtime_shapes && input.layout() == Layout::ROW_MAJOR &&
           args.output_layout.value_or(Layout::ROW_MAJOR) == Layout::ROW_MAJOR && !input.is_sharded() &&
           !args.sub_core_grids.has_value() && !args.output_memory_config.is_sharded() &&
           !tensor_args.preallocated_output.has_value() && input.logical_volume() != 0 &&
           input.logical_shape() == input.padded_shape();
}

tt::tt_metal::ProgramRunArgs TypecastRowMajorChunkedProgramFactory::override_runtime_arguments(
    const TypecastParams& args,
    const TypecastInputs& tensor_args,
    Tensor& output,
    const std::optional<ttnn::MeshCoordinate>& /*mesh_dispatch_coordinate*/) {
    if (!typecast_rm_chunked_is_shape_free(args, tensor_args)) {
        // The hash holds the full shapes, so only the tensors change.
        tt::tt_metal::ProgramRunArgs run_args;
        run_args.tensor_args.insert({tt::tt_metal::TensorParamName{"input"}, tensor_args.input.mesh_tensor()});
        run_args.tensor_args.insert({tt::tt_metal::TensorParamName{"output"}, output.mesh_tensor()});
        return run_args;
    }
    return rm_chunked_run_args(tensor_args.input, output);
}

ttnn::device_operation::ProgramArtifacts TypecastRowMajorChunkedProgramFactory::create_program_artifacts(
    const TypecastParams& args, const TypecastInputs& tensor_args, Tensor& output) {
    using namespace tt;
    using namespace tt::tt_metal;

    const Tensor& input = tensor_args.input;
    TT_FATAL(input.layout() == Layout::ROW_MAJOR, "This factory is only for ROW_MAJOR layout");

    const tt::DataFormat cb_data_format_input = cb_dataformat_for(input.dtype());
    const tt::DataFormat cb_data_format_output = cb_dataformat_for(output.dtype());

    const auto* device = input.device();

    const auto* src_buffer = &input.mesh_buffer();
    const auto* dst_buffer = &output.mesh_buffer();

    // Chunk size uses logical W to skip inner-W input padding; the kernel remaps logical rows
    // to input/output padded page_ids. Padding-shape validation lives in validate.
    const auto& input_padded_shape = input.padded_shape();
    const auto& output_padded_shape = output.padded_shape();
    const auto& logical_shape = input.logical_shape();
    const uint32_t rank = logical_shape.rank();
    // A shape-free program serves other heights, so it must not bake one in.
    // Equal values select the kernels' identity path (page_id = row_id), which
    // is exact for every unpadded input, and shape-free inputs are unpadded.
    const bool shape_free = typecast_rm_chunked_is_shape_free(args, tensor_args);
    const uint32_t h_logical = shape_free ? 1 : (rank >= 2 ? logical_shape[rank - 2] : 1);
    const uint32_t h_padded_in = shape_free ? 1 : (rank >= 2 ? input_padded_shape[input_padded_shape.rank() - 2] : 1);
    const uint32_t h_padded_out =
        shape_free ? 1 : (rank >= 2 ? output_padded_shape[output_padded_shape.rank() - 2] : 1);

    // Split work by rows (each core handles complete rows with both full and
    // partial chunks); the rows per core are runtime args
    // (rm_chunked_run_args).
    const RmChunkedWorkSplit split = rm_chunked_work_split(input, output);
    const ChunkSizeConfig& chunk_config = split.chunk_config;
    const CoreRangeSet& all_cores = split.all_cores;

    const uint32_t input_full_chunk_size_bytes = chunk_config.input_full_chunk_size_bytes;
    const uint32_t output_full_chunk_size_bytes = chunk_config.output_full_chunk_size_bytes;
    const uint32_t input_partial_chunk_size_bytes = chunk_config.input_partial_chunk_size_bytes;
    const uint32_t output_partial_chunk_size_bytes = chunk_config.output_partial_chunk_size_bytes;
    const uint32_t padded_input_full_chunk_size_bytes = chunk_config.padded_input_full_chunk_size_bytes;
    const uint32_t padded_output_full_chunk_size_bytes = chunk_config.padded_output_full_chunk_size_bytes;
    const uint32_t full_chunks_per_row = chunk_config.full_chunks_per_row;
    const uint32_t partial_chunks_per_row = chunk_config.partial_chunks_per_row;

    // ---- Resource names ----
    const DFBSpecName IN_DFB{"in"};    // legacy CBIndex::c_0
    const DFBSpecName OUT_DFB{"out"};  // legacy CBIndex::c_2
    const TensorParamName INPUT{"input"};
    const TensorParamName OUTPUT{"output"};
    const KernelSpecName READER{"reader"};
    const KernelSpecName WRITER{"writer"};
    const KernelSpecName COMPUTE{"compute"};

    constexpr uint32_t num_input_pages = 2;   // Always use double buffering
    constexpr uint32_t num_output_pages = 2;  // Always use double buffering

    // Additionally align DFB entry sizes to the source/destination buffer alignment so that the
    // double-buffered DFB entries share the same residue (mod buffer alignment) as their DRAM pages.
    // This is required by the NOC: DRAM->L1 reads enforce (src_addr & alignment-1) ==
    // (dst_addr & alignment-1).  On Blackhole the DRAM alignment is 64B; without this an
    // 8-bit input with a 32-element padded chunk yields a 32B page, leaving the second
    // double-buffered page mis-aligned and causing ttsim NOC alignment crashes
    // (see test_typecast_row_major_vs_tile_layout[UINT8_TO_BFLOAT16-8x2x64x32]).
    const uint32_t input_cb_page_size_bytes = tt::align(padded_input_full_chunk_size_bytes, src_buffer->alignment());
    const uint32_t output_cb_page_size_bytes = tt::align(padded_output_full_chunk_size_bytes, dst_buffer->alignment());

    const DataflowBufferSpec in_dfb{
        .unique_id = IN_DFB,
        .entry_size = input_cb_page_size_bytes,
        .num_entries = num_input_pages,
        .data_format_metadata = cb_data_format_input,
    };

    const DataflowBufferSpec out_dfb{
        .unique_id = OUT_DFB,
        .entry_size = output_cb_page_size_bytes,
        .num_entries = num_output_pages,
        .data_format_metadata = cb_data_format_output,
    };

    // The row width, and so the page size, stays in the key.
    TensorSpecRelaxations relaxations;
    relaxations.dynamic_tensor_shape = shape_free;
    relaxations.match_page_size = relaxations.dynamic_tensor_shape;
    const TensorParameter input_param{.unique_id = INPUT, .spec = input.tensor_spec(), .relaxations = relaxations};
    const TensorParameter output_param{.unique_id = OUTPUT, .spec = output.tensor_spec(), .relaxations = relaxations};

    const KernelSpec reader{
        .unique_id = READER,
        .source = "ttnn/cpp/ttnn/operations/copy/typecast/device/kernels/dataflow/reader_typecast_rm_chunked.cpp",
        .dfb_bindings = {DFBBinding{
            .dfb_spec_name = IN_DFB, .accessor_name = "in", .endpoint_type = DFBEndpointType::PRODUCER}},
        .tensor_bindings = {TensorBinding{.tensor_parameter_name = INPUT, .accessor_name = "input"}},
        .compile_time_args =
            {
                {"full_chunks_per_row", full_chunks_per_row},
                {"partial_chunks_per_row", partial_chunks_per_row},            // 0 or 1
                {"full_chunk_size_bytes", input_full_chunk_size_bytes},        // DRAM read size
                {"partial_chunk_size_bytes", input_partial_chunk_size_bytes},  // DRAM read size
                {"h_logical", h_logical},
                {"h_padded", h_padded_in},
            },
        .runtime_arg_schema = {.runtime_arg_names = {"num_rows", "start_row_id"}},
        .hw_config = ttnn::create_reader_datamovement_config(),
    };

    const KernelSpec writer{
        .unique_id = WRITER,
        .source = "ttnn/cpp/ttnn/operations/copy/typecast/device/kernels/dataflow/writer_typecast_rm_chunked.cpp",
        .dfb_bindings = {DFBBinding{
            .dfb_spec_name = OUT_DFB, .accessor_name = "out", .endpoint_type = DFBEndpointType::CONSUMER}},
        .tensor_bindings = {TensorBinding{.tensor_parameter_name = OUTPUT, .accessor_name = "output"}},
        .compile_time_args =
            {
                {"full_chunks_per_row", full_chunks_per_row},
                {"partial_chunks_per_row", partial_chunks_per_row},             // 0 or 1
                {"full_chunk_size_bytes", output_full_chunk_size_bytes},        // DRAM write size
                {"partial_chunk_size_bytes", output_partial_chunk_size_bytes},  // DRAM write size
                {"h_logical", h_logical},
                {"h_padded", h_padded_out},
            },
        .runtime_arg_schema = {.runtime_arg_names = {"num_rows", "start_row_id"}},
        .hw_config = ttnn::create_writer_datamovement_config(),
    };

    // Legacy set unpack_to_dest_mode[input_cb] = UnpackToDestFp32 when preserve_fp32_precision and
    // left every other CB at Default; the named equivalent is an UnpackToDest entry for the input DFB.
    // On Quasar an Int32 input must also unpack to Dest: SrcA cannot carry a 32-bit integer.
    ComputeHardwareConfig::ComputeUnpackModes unpack_modes;
    if (args.preserve_fp32_precision ||
        (device->arch() == tt::ARCH::QUASAR && cb_data_format_input == tt::DataFormat::Int32)) {
        unpack_modes.emplace(IN_DFB, tt::tt_metal::UnpackMode::UnpackToDest);
    } else if (args.fp32_dest_acc_en && cb_data_format_input == tt::DataFormat::Float32) {
        // Metal 2.0 requires an explicit entry for a consumed Float32 DFB under a 32-bit Dest, where
        // legacy silently defaulted. UnpackToSrc is that legacy default.
        unpack_modes.emplace(IN_DFB, tt::tt_metal::UnpackMode::UnpackToSrc);
    }

    const char* const path = "ttnn/cpp/ttnn/operations/copy/typecast/device/kernels/compute/eltwise_typecast.cpp";

    // One compute kernel for both core groups. The chunk count per core (rows *
    // total chunks per row) is a runtime arg, so the groups differ only in
    // their runtime args and the binary does not depend on the row count.
    // Field values carried over from the legacy ComputeConfigDescriptor: math_fidelity=HiFi4,
    // fp32_dest_acc_en, bfp8_pack_precise, math_approx_mode=false. dst_full_sync_en was left at its
    // legacy default (false) = double_buffer_dest true, which is also the Metal 2.0 default.
    const KernelSpec compute{
        .unique_id = COMPUTE,
        .source = path,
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
        // No bfp_pack_precision_mode on Quasar (TT-2.x.x; MXFP replaces BFP). WH/BH keep the
        // legacy config, with the BFP pack knob in config_1xx.
        .hw_config = [&]() -> ComputeHardwareConfig {
            if (device->arch() == tt::ARCH::QUASAR) {
                return ComputeHardwareConfig{
                    .fpu_math_fidelity = tt::tt_metal::MathFidelity::HiFi4,
                    .sfpu_precision_mode = tt::tt_metal::Precision::Precise,  // legacy math_approx_mode = false
                    .enable_32_bit_dest = args.fp32_dest_acc_en,
                    .unpack_modes = unpack_modes,
                };
            }
            return ComputeHardwareConfig{
                .fpu_math_fidelity = tt::tt_metal::MathFidelity::HiFi4,
                .sfpu_precision_mode = tt::tt_metal::Precision::Precise,  // legacy math_approx_mode = false
                .enable_32_bit_dest = args.fp32_dest_acc_en,
                .unpack_modes = unpack_modes,
                .config_1xx =
                    ComputeHardwareConfig::Compute1XXConfig{
                        .bfp_pack_precision_mode = args.bfp8_pack_precise ? tt::tt_metal::Precision::Precise
                                                                          : tt::tt_metal::Precision::Approximate,
                    },
            };
        }(),
    };

    Group<KernelSpec> kernels = {reader, writer, compute};
    // One work unit, so the program does not follow how the rows split into the
    // two core groups.
    Group<WorkUnitSpec> work_units = {
        WorkUnitSpec{.name = "typecast_rm", .kernels = {READER, WRITER, COMPUTE}, .target_nodes = all_cores}};

    ProgramSpec spec{
        .name = "typecast_rm_chunked",
        .kernels = std::move(kernels),
        .dataflow_buffers = {in_dfb, out_dfb},
        .tensor_parameters = {input_param, output_param},
        .work_units = std::move(work_units),
    };

    return ttnn::device_operation::ProgramArtifacts{
        .spec = std::move(spec), .run_params = rm_chunked_run_args(input, output)};
}

}  // namespace ttnn::prim
