// SPDX-FileCopyrightText: © 2025 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#include "interleaved_to_sharded_partial_program_factory.hpp"
#include "interleaved_to_sharded_partial_op.hpp"

#include <cmath>

#include "ttnn/operations/math.hpp"
#include <tt-metalium/utils/work_split.hpp>
#include <tt-metalium/workload/legacy/host_api.hpp>
#include <tt-metalium/data_formats/tile_constants.hpp>
#include "ttnn/operations/data_movement/sharded/sharded_common.hpp"
#include "ttnn/operations/core/data_movement_kernel/datamovement_kernel_config.hpp"
#include "ttnn/operations/data_movement/common/common.hpp"

#include <tt-metalium/experimental/mesh_device_properties.hpp>
#include <tt-metalium/utils/math.hpp>

using namespace tt::constants;
using namespace tt::tt_metal;

namespace ttnn::prim {

namespace {

// Spec and run-args names. The cache-hit override must address the same reader and tensor parameters
// that create_program_artifacts declared, so the strings live in one place. They are plain constexpr
// strings (no global with a destructor); each method builds its own typed names from them.
constexpr char I2S_PARTIAL_READER[] = "reader";
constexpr char I2S_PARTIAL_WRITER[] = "writer";
constexpr char I2S_PARTIAL_COMPUTE[] = "compute";
constexpr char I2S_PARTIAL_INPUT[] = "input";
constexpr char I2S_PARTIAL_OUTPUT[] = "output";

}  // namespace

ttnn::device_operation::ProgramArtifacts InterleavedToShardedPartialProgramFactory::create_program_artifacts(
    const InterleavedToShardedPartialParams& params, const Tensor& input, Tensor& output) {
    const auto props = tt::tt_metal::experimental::get_device_properties(*input.device());
    // Partial op behavior
    bool keep_l1_aligned = false;

    uint32_t num_slices = params.num_slices;
    uint32_t slice_index = params.slice_index;

    uint32_t num_units_per_shard = 0;
    uint32_t input_unit_size = 0;
    uint32_t output_unit_size = 0;
    uint32_t num_units_per_shard_width = 0;
    uint32_t num_units_per_shard_height = 0;
    uint32_t num_units_offset = 0;
    uint32_t num_units_per_row = 0;
    uint32_t num_units_per_shard_height_last = 0;
    uint32_t num_units_per_shard_width_last = 0;
    uint32_t padded_offset_bytes = 0;

    tt::DataFormat input_data_format = tt::tt_metal::datatype_to_dataformat_converter(input.dtype());
    tt::DataFormat output_data_format = tt::tt_metal::datatype_to_dataformat_converter(output.dtype());

    auto shard_spec = output.shard_spec().value();
    auto shard_strategy = output.memory_config().memory_layout();

    bool rm_orientation = shard_spec.orientation == ShardOrientation::ROW_MAJOR;

    CoreCoord end_core = (*shard_spec.grid.ranges().rbegin()).end_coord;

    bool convert_df = input_data_format != output_data_format;
    auto* src_buffer = input.buffer();
    auto* dst_buffer = output.buffer();
    bool src_is_dram = src_buffer->buffer_type() == tt::tt_metal::BufferType::DRAM;
    bool dst_is_dram = dst_buffer->buffer_type() == tt::tt_metal::BufferType::DRAM;
    bool is_blackhole = (input.device()->arch() == tt::ARCH::BLACKHOLE);
    bool is_quasar = (input.device()->arch() == tt::ARCH::QUASAR);

    if (input.layout() == Layout::TILE) {
        input_unit_size = tt::tile_size(input_data_format);
        output_unit_size = tt::tile_size(output_data_format);
        TT_FATAL(
            shard_spec.shape[0] % TILE_HEIGHT == 0 && shard_spec.shape[1] % TILE_WIDTH == 0,
            "Shard shape {} must be tile {}x{} sized!",
            shard_spec.shape,
            TILE_HEIGHT,
            TILE_WIDTH);
        num_units_per_shard_height = shard_spec.shape[0] / TILE_HEIGHT;
        num_units_per_shard_width = shard_spec.shape[1] / TILE_WIDTH;
        num_units_per_shard = num_units_per_shard_height * num_units_per_shard_width;
        num_units_per_row = input.padded_shape()[-1] / TILE_WIDTH;
        num_units_offset = num_units_per_row;
        uint32_t num_units_height =
            static_cast<uint32_t>(input.physical_volume() / input.padded_shape()[-1] / TILE_HEIGHT / num_slices);
        num_units_per_shard_height_last =
            num_units_per_shard_height -
            (tt::round_up(num_units_height, num_units_per_shard_height) - num_units_height);
        num_units_per_shard_width_last =
            num_units_per_shard_width -
            (tt::round_up(num_units_per_row, num_units_per_shard_width) - num_units_per_row);
        padded_offset_bytes = (num_units_per_shard_width - num_units_per_shard_width_last) * input_unit_size;
    } else {
        input_unit_size = static_cast<uint32_t>(shard_spec.shape[1] * input.element_size());
        output_unit_size = static_cast<uint32_t>(shard_spec.shape[1] * output.element_size());
        num_units_per_shard_height = shard_spec.shape[0];
        num_units_per_shard_width = 1;
        num_units_per_shard = num_units_per_shard_height * num_units_per_shard_width;
        num_units_per_row = static_cast<uint32_t>(input.padded_shape()[-1] * input.element_size());
        num_units_offset = 1;
        uint32_t num_units_height = static_cast<uint32_t>(input.physical_volume() / input.padded_shape()[-1]);
        num_units_per_shard_height_last =
            num_units_per_shard_height -
            (tt::round_up(num_units_height, num_units_per_shard_height) - num_units_height);
        // TODO: Use a different variable name. Units refers to pages, but this is being used as size
        num_units_per_shard_width_last =
            input_unit_size - (tt::round_up(num_units_per_row, input_unit_size) - num_units_per_row);
        // Adjust accordingly to l1 alignment, do it for all archs
        if (keep_l1_aligned) {
            padded_offset_bytes = tt::align(input_unit_size, props.node_local_mem_alignment());
        } else {
            padded_offset_bytes = tt::align(input_unit_size, input.mesh_buffer().alignment());
        }
    }

    auto all_cores = shard_spec.grid;
    uint32_t num_input_units = num_units_per_shard;
    uint32_t output_page_size = tt::align(output_unit_size, dst_buffer->alignment());

    const DFBSpecName IN_DFB{"in"};               // interleaved pages streamed in; exists only when converting formats
    const DFBSpecName OUT_DFB{"out"};             // the output shard, in the output's data format
    const ScratchpadSpecName SCRATCH{"scratch"};  // DRAM->L1 alignment staging; row-major only
    const KernelSpecName READER{I2S_PARTIAL_READER};
    const KernelSpecName WRITER{I2S_PARTIAL_WRITER};
    const KernelSpecName COMPUTE{I2S_PARTIAL_COMPUTE};
    const TensorParamName INPUT{I2S_PARTIAL_INPUT};
    const TensorParamName OUTPUT{I2S_PARTIAL_OUTPUT};

    Group<DataflowBufferSpec> dataflow_buffers;
    Group<ScratchpadSpec> scratchpads;

    if (convert_df) {
        // Input DFB: the reader streams interleaved pages into it in the input format, and the compute
        // kernel converts them. Never borrowed -- the input is interleaved.
        uint32_t input_page_size = tt::align(input_unit_size, src_buffer->alignment());
        dataflow_buffers.push_back(DataflowBufferSpec{
            .unique_id = IN_DFB,
            .entry_size = input_page_size,
            .num_entries = num_input_units,
            .data_format_metadata = input_data_format,
        });
    }

    // Output DFB. When the destination is sharded (non-DRAM) it is built on the output shard's own L1
    // buffer, so the address follows the OUTPUT tensor argument on every enqueue. When the destination
    // is DRAM it allocates its own L1 and the writer drains it over the NoC. Without a format change this
    // is also the buffer the reader fills.
    dataflow_buffers.push_back(DataflowBufferSpec{
        .unique_id = OUT_DFB,
        .entry_size = output_page_size,
        .num_entries = num_input_units,
        .data_format_metadata = output_data_format,
        .borrowed_from = dst_is_dram ? std::nullopt : std::optional<TensorParamName>{OUTPUT},
    });

    uint32_t dram_alignment = props.dram_alignment();
    uint32_t l1_alignment = props.node_local_mem_alignment();
    uint32_t num_trids = 4;
    // The scratch buffer stages DRAM (64B) reads down to L1 (16B) alignment. See issue #34414. Only the
    // row-major reader uses it; the tile reader has no handle to it, so the tile path declares none.
    const bool needs_scratch =
        (src_is_dram && (input_unit_size % dram_alignment != 0)) || (is_blackhole || is_quasar) || keep_l1_aligned;
    const bool has_scratch = input.layout() != Layout::TILE && needs_scratch;
    if (has_scratch) {
        scratchpads.push_back(ScratchpadSpec{
            .unique_id = SCRATCH,
            .size_per_node = num_trids * tt::align(input_unit_size + dram_alignment, dram_alignment),
        });
    }

    // Reader kernel. Produces into the input DFB when converting formats, otherwise straight into the
    // output DFB.
    KernelSpec reader{
        .unique_id = READER,
        .dfb_bindings = {DFBBinding{
            .dfb_spec_name = convert_df ? IN_DFB : OUT_DFB,
            .accessor_name = "in",
            .endpoint_type = DFBEndpointType::PRODUCER,
        }},
        .tensor_bindings = {TensorBinding{
            .tensor_parameter_name = INPUT,
            .accessor_name = "src",
        }},
        .hw_config = ttnn::create_reader_datamovement_config(),
    };
    if (input.layout() == Layout::TILE) {
        reader.source =
            "ttnn/cpp/ttnn/operations/data_movement/sharded/device/kernels/dataflow/"
            "reader_unary_sharded_blocks_interleaved_start_id_metal2.cpp";
        // tile_bytes is the tile size of the DFB the reader fills: the input DFB when converting formats,
        // otherwise the output DFB.
        reader.compile_time_args = {
            {"num_readers", all_cores.num_cores()},
            {"tile_bytes", convert_df ? input_unit_size : output_unit_size},
        };
        reader.runtime_arg_schema.runtime_arg_names = {
            "block_height_tiles",
            "block_width_tiles",
            "padded_offset_bytes",
            "input_width_offset_tiles",
            "block_num_tiles",
            "start_id_offset",
            "start_id_base",
        };
    } else {
        reader.source =
            "ttnn/cpp/ttnn/operations/data_movement/sharded/device/kernels/dataflow/"
            "reader_unary_stick_layout_sharded_blocks_interleaved_start_id_metal2.cpp";
        reader.compile_time_args = {{"num_trids", num_trids}};
        // The kernel never read the legacy arg 1 (num_units_per_row), so the named schema has no slot
        // for it.
        reader.runtime_arg_schema.runtime_arg_names = {
            "block_height",
            "block_width_bytes",
            "padded_block_width_bytes",
            "aligned",
            "aligned_input_width_offset_bytes",
            "aligned_block_width_bytes",
            "aligned_offset",
            "start_id",
        };
        if (has_scratch) {
            reader.scratchpad_bindings.push_back(ScratchpadBinding{
                .scratchpad_spec_name = SCRATCH,
                .accessor_name = "scratch",
            });
        }
    }

    // Writer kernel. Every variant drains the output DFB; only the DRAM-destination ones carry it on
    // over the NoC into the output tensor.
    KernelSpec writer{
        .unique_id = WRITER,
        .dfb_bindings = {DFBBinding{
            .dfb_spec_name = OUT_DFB,
            .accessor_name = "out",
            .endpoint_type = DFBEndpointType::CONSUMER,
        }},
        .hw_config = ttnn::create_writer_datamovement_config(),
    };
    if (dst_is_dram) {
        writer.tensor_bindings = {TensorBinding{
            .tensor_parameter_name = OUTPUT,
            .accessor_name = "dst",
        }};
        if (input.layout() == Layout::TILE) {
            writer.source =
                "ttnn/cpp/ttnn/operations/data_movement/sharded/device/kernels/dataflow/"
                "writer_unary_sharded_blocks_start_id_metal2.cpp";
            writer.runtime_arg_schema.runtime_arg_names = {
                "block_height_tiles",
                "block_width_tiles",
                "padded_offset",
                "block_width_padded_num_tiles",
                "output_width_tiles",
                "start_id_offset",
                "start_id_base",
            };
        } else {
            writer.source =
                "ttnn/cpp/ttnn/operations/data_movement/sharded/device/kernels/dataflow/"
                "writer_unary_sharded_stick_layout_start_id_metal2.cpp";
            writer.runtime_arg_schema.runtime_arg_names = {
                "block_height",
                "block_width_bytes",
                "padded_block_width_bytes",
                "start_id",
                "output_width_in_pages",
            };
        }
    } else {
        writer.source =
            "ttnn/cpp/ttnn/operations/data_movement/sharded/device/kernels/dataflow/writer_unary_sharded_metal2.cpp";
        writer.runtime_arg_schema.runtime_arg_names = {"num_units"};
    }

    Group<KernelSpec> kernels;
    kernels.push_back(std::move(reader));
    kernels.push_back(std::move(writer));
    Group<KernelSpecName> work_unit_kernels{READER, WRITER};

    // Optional compute kernel for data-format conversion. Its tile count is a runtime arg because it
    // differs on the end core.
    if (convert_df) {
        // All-default config reproduces the legacy ComputeConfigDescriptor{}. fp32 -> bf16 (the predicate
        // excludes Quasar) keeps full fp32 in a 32-bit DEST so the SFPU typecast rounds ties to even.
        ComputeHardwareConfig compute_hw = ComputeHardwareConfig{};
        const bool round_fp32_to_bf16 = ttnn::operations::data_movement::datacopy_rounds_fp32_to_bf16(
            input.device()->arch(), input_data_format, output_data_format);
        if (round_fp32_to_bf16) {
            // UnpackToDest keeps full fp32 in DEST (UnpackToSrc truncates it to tf32); the ROUND_FP32_TO_BF16
            // kernel then rounds to bf16 with the SFPU typecast.
            compute_hw.enable_32_bit_dest = true;
            compute_hw.unpack_modes = ComputeHardwareConfig::ComputeUnpackModes{{IN_DFB, UnpackMode::UnpackToDest}};
        }
        kernels.push_back(KernelSpec{
            .unique_id = COMPUTE,
            .source = "ttnn/cpp/ttnn/operations/data_movement/sharded/device/kernels/compute/eltwise_copy_metal2.cpp",
            .compiler_options =
                {.defines = round_fp32_to_bf16 ? KernelSpec::CompilerOptions::Defines{{"ROUND_FP32_TO_BF16", "1"}}
                                               : KernelSpec::CompilerOptions::Defines{},
                 .opt_level = KernelBuildOptLevel::O3},
            .dfb_bindings =
                {DFBBinding{
                     .dfb_spec_name = IN_DFB,
                     .accessor_name = "in",
                     .endpoint_type = DFBEndpointType::CONSUMER,
                 },
                 DFBBinding{
                     .dfb_spec_name = OUT_DFB,
                     .accessor_name = "out",
                     .endpoint_type = DFBEndpointType::PRODUCER,
                 }},
            .runtime_arg_schema = {.runtime_arg_names = {"per_core_tile_cnt"}},
            .hw_config = std::move(compute_hw),
        });
        work_unit_kernels.push_back(COMPUTE);
    }

    KernelRunArgs reader_run_args{.kernel = READER};
    KernelRunArgs writer_run_args{.kernel = WRITER};
    KernelRunArgs compute_run_args{.kernel = COMPUTE};

    uint32_t starting_idx_h =
        operations::data_movement::detail::calculate_starting_idx_h(input, num_slices, slice_index);
    uint32_t curr_idx_h = 0;
    uint32_t curr_idx_w = 0;

    const auto cores = corerange_to_cores(shard_spec.grid, std::nullopt, rm_orientation);
    for (const auto& core : cores) {
        uint32_t curr_num_units_per_shard = num_units_per_shard;
        if (input.layout() == Layout::TILE) {
            uint32_t shard_height = num_units_per_shard_height;
            uint32_t shard_width = num_units_per_shard_width;
            uint32_t padded_offset = 0;
            if (shard_strategy == TensorMemoryLayout::HEIGHT_SHARDED) {
                if (core == end_core) {
                    shard_height = num_units_per_shard_height_last;
                }
            } else if (shard_strategy == TensorMemoryLayout::WIDTH_SHARDED) {
                if (core == end_core) {
                    shard_width = num_units_per_shard_width_last;
                    padded_offset = padded_offset_bytes;
                }
            } else if (shard_strategy == TensorMemoryLayout::BLOCK_SHARDED) {
                if (rm_orientation) {
                    if (core.x == end_core.x) {
                        shard_width = num_units_per_shard_width_last;
                        padded_offset = padded_offset_bytes;
                    }
                    if (core.y == end_core.y) {
                        shard_height = num_units_per_shard_height_last;
                    }
                } else {
                    if (core.y == end_core.y) {
                        shard_width = num_units_per_shard_width_last;
                        padded_offset = padded_offset_bytes;
                    }
                    if (core.x == end_core.x) {
                        shard_height = num_units_per_shard_height_last;
                    }
                }
            }
            curr_num_units_per_shard = shard_height * num_units_per_shard_width;

            // Reader run-time args. The source base address arrives with the INPUT tensor binding.
            AddRuntimeArgsForNode(
                reader_run_args.runtime_arg_values,
                core,
                {{"block_height_tiles", shard_height},
                 {"block_width_tiles", shard_width},
                 {"padded_offset_bytes", padded_offset},
                 {"input_width_offset_tiles", num_units_offset},
                 {"block_num_tiles", curr_num_units_per_shard},
                 {"start_id_offset", curr_idx_h + curr_idx_w},
                 {"start_id_base", starting_idx_h}});

            // Writer run-time args
            uint32_t pad_offset = (num_units_per_shard_width - shard_width) * output_unit_size;
            if (dst_is_dram) {
                // The output holds a single slice, so its pages start at 0. starting_idx_h is the slice's
                // offset in the input and belongs to the reader only.
                AddRuntimeArgsForNode(
                    writer_run_args.runtime_arg_values,
                    core,
                    {{"block_height_tiles", shard_height},
                     {"block_width_tiles", shard_width},
                     {"padded_offset", pad_offset},
                     {"block_width_padded_num_tiles", curr_num_units_per_shard},
                     {"output_width_tiles", num_units_offset},
                     {"start_id_offset", curr_idx_h + curr_idx_w},
                     {"start_id_base", 0u}});
            } else {
                AddRuntimeArgsForNode(
                    writer_run_args.runtime_arg_values, core, {{"num_units", curr_num_units_per_shard}});
            }

            // Update indexing
            curr_idx_w += num_units_per_shard_width;
            if (curr_idx_w >= num_units_per_row) {
                curr_idx_w = 0;
                curr_idx_h += num_units_per_row * num_units_per_shard_height;
            }
        } else {
            uint32_t shard_height = num_units_per_shard_height;
            uint32_t shard_width = input_unit_size;
            if (shard_strategy == TensorMemoryLayout::HEIGHT_SHARDED) {
                if (core.x == end_core.x && core.y == end_core.y) {
                    shard_height = num_units_per_shard_height_last;
                    curr_num_units_per_shard = shard_height * num_units_per_shard_width;
                }
            } else if (shard_strategy == TensorMemoryLayout::WIDTH_SHARDED) {
                if (core.x == end_core.x && core.y == end_core.y) {
                    shard_width = num_units_per_shard_width_last;
                }
            } else if (shard_strategy == TensorMemoryLayout::BLOCK_SHARDED) {
                if (rm_orientation) {
                    if (core.x == end_core.x) {
                        shard_width = num_units_per_shard_width_last;
                    }
                    if (core.y == end_core.y) {
                        shard_height = num_units_per_shard_height_last;
                        curr_num_units_per_shard = shard_height * num_units_per_shard_width;
                    }
                } else {
                    if (core.y == end_core.y) {
                        shard_width = num_units_per_shard_width_last;
                    }
                    if (core.x == end_core.x) {
                        shard_height = num_units_per_shard_height_last;
                        curr_num_units_per_shard = shard_height * num_units_per_shard_width;
                    }
                }
            }

            bool aligned =
                (src_is_dram ? (curr_idx_w % dram_alignment == 0) && (padded_offset_bytes % dram_alignment == 0)
                             : true);
            // for blackhole and keep_l1_aligned cases, always enforce unaligned kernel call
            aligned = aligned and !(is_blackhole || is_quasar);
            uint32_t aligned_width_offset = 0;
            uint32_t aligned_shard_width = 0;
            uint32_t aligned_offset = 0;
            if (!aligned) {
                // TODO: is this right, leaving non BH case the same for now, should investigate
                if (!(is_blackhole || is_quasar)) {
                    aligned_width_offset = tt::round_down(curr_idx_w, dram_alignment);
                } else {
                    if (src_is_dram) {
                        aligned_width_offset = tt::round_down(curr_idx_w, dram_alignment);
                    } else {
                        aligned_width_offset = tt::round_down(curr_idx_w, l1_alignment);
                    }
                }
                aligned_offset = curr_idx_w - aligned_width_offset;
                aligned_shard_width = aligned_offset + shard_width;
            } else {
                aligned_width_offset = curr_idx_w;
                aligned_shard_width = shard_width;
                aligned_offset = 0;
            }

            // Reader run-time args. The source base address arrives with the INPUT tensor binding.
            AddRuntimeArgsForNode(
                reader_run_args.runtime_arg_values,
                core,
                {{"block_height", shard_height},
                 {"block_width_bytes", shard_width},
                 {"padded_block_width_bytes", padded_offset_bytes},
                 {"aligned", static_cast<uint32_t>(aligned)},
                 {"aligned_input_width_offset_bytes", aligned_width_offset},
                 {"aligned_block_width_bytes", aligned_shard_width},
                 {"aligned_offset", aligned_offset},
                 {"start_id", curr_idx_h}});

            // Writer run-time args
            if (dst_is_dram) {
                uint32_t page_id_within_row = curr_idx_w / input_unit_size;
                uint32_t output_width_in_pages = tt::div_up(num_units_per_row, input_unit_size);
                uint32_t start_id = (curr_idx_h * output_width_in_pages) + page_id_within_row;
                AddRuntimeArgsForNode(
                    writer_run_args.runtime_arg_values,
                    core,
                    {{"block_height", shard_height},
                     {"block_width_bytes", shard_width},
                     {"padded_block_width_bytes", padded_offset_bytes},
                     {"start_id", start_id},
                     {"output_width_in_pages", output_width_in_pages}});
            } else {
                AddRuntimeArgsForNode(
                    writer_run_args.runtime_arg_values, core, {{"num_units", curr_num_units_per_shard}});
            }

            // Update indexing
            curr_idx_w += input_unit_size;
            if (curr_idx_w >= num_units_per_row) {
                curr_idx_w = 0;
                curr_idx_h += num_units_per_shard_height;
            }
        }
        if (convert_df) {
            AddRuntimeArgsForNode(
                compute_run_args.runtime_arg_values, core, {{"per_core_tile_cnt", curr_num_units_per_shard}});
        }
    }

    ProgramSpec spec{
        .name = "interleaved_to_sharded_partial",
        .kernels = std::move(kernels),
        .dataflow_buffers = std::move(dataflow_buffers),
        .scratchpads = std::move(scratchpads),
        .tensor_parameters =
            {
                // The program cache key (compute_program_hash) holds the input's padded shape and the rest
                // of its TensorLayout fixed, but not its logical shape or alignment, and holds the output's
                // padded shape and TensorLayout fixed, but not its logical shape. The factory reads only
                // padded values, so one cached program serves inputs that differ in those free terms; the
                // relaxations below match the key exactly so such a hit is accepted.
                TensorParameter{
                    .unique_id = INPUT,
                    .spec = input.tensor_spec(),
                    .relaxations = {.match_padded_shape_only = true, .relax_tensor_layout_alignment = true},
                },
                TensorParameter{
                    .unique_id = OUTPUT,
                    .spec = output.tensor_spec(),
                    .relaxations = {.match_padded_shape_only = true},
                },
            },
        .work_units = {WorkUnitSpec{
            .name = "interleaved_to_sharded_partial",
            .kernels = std::move(work_unit_kernels),
            .target_nodes = all_cores,
        }},
    };

    ProgramRunArgs run_args;
    run_args.kernel_run_args = {std::move(reader_run_args), std::move(writer_run_args)};
    if (convert_df) {
        run_args.kernel_run_args.push_back(std::move(compute_run_args));
    }
    run_args.tensor_args = {{INPUT, input.mesh_tensor()}, {OUTPUT, output.mesh_tensor()}};

    return ttnn::device_operation::ProgramArtifacts{.spec = std::move(spec), .run_params = std::move(run_args)};
}

ProgramRunArgs InterleavedToShardedPartialProgramFactory::override_runtime_arguments(
    const InterleavedToShardedPartialParams& operation_attributes,
    const Tensor& input_tensor,
    Tensor& output,
    const std::optional<ttnn::MeshCoordinate>& /*mesh_dispatch_coordinate*/) {
    // Cache-hit path. The work split (shard extents, curr_idx, num_units) is fixed by the hashed
    // shape and shard spec. What changes per dispatch is the input and output addresses and the reader's
    // slice_index-dependent starting_idx_h, so only those are refreshed. The output address reaches the
    // DRAM writer through its tensor binding and the sharded-output DFB through borrowed_from; both
    // follow the OUTPUT tensor argument.
    const uint32_t starting_idx_h = operations::data_movement::detail::calculate_starting_idx_h(
        input_tensor, operation_attributes.num_slices, operation_attributes.slice_index);

    const auto& shard_spec = operation_attributes.shard_spec;
    const bool rm_orientation = shard_spec.orientation == ShardOrientation::ROW_MAJOR;
    const auto cores = corerange_to_cores(shard_spec.grid, std::nullopt, rm_orientation);

    const TensorParamName INPUT{I2S_PARTIAL_INPUT};
    const TensorParamName OUTPUT{I2S_PARTIAL_OUTPUT};
    const KernelSpecName READER{I2S_PARTIAL_READER};

    ProgramRunArgs run_args;
    run_args.tensor_args = {
        {INPUT, input_tensor.mesh_tensor()},
        {OUTPUT, output.mesh_tensor()},
    };

    // Only the tile reader has a start_id_base argument. The row-major path cannot be reached
    // (validate_on_program_cache_miss requires a TILE input), so there is nothing to refresh there.
    if (input_tensor.layout() == Layout::TILE) {
        KernelRunArgs reader_run_args{.kernel = READER};
        for (const auto& core : cores) {
            AddRuntimeArgsForNode(reader_run_args.runtime_arg_values, core, {{"start_id_base", starting_idx_h}});
        }
        run_args.kernel_run_args = {std::move(reader_run_args)};
    }
    return run_args;
}

}  // namespace ttnn::prim
