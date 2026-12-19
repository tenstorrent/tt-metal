// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#include <algorithm>
#include <bit>
#include <cstdint>
#include <string>
#include <utility>
#include <vector>

#include <tt-metalium/data_formats/tile_constants.hpp>
#include <tt-metalium/utils/math.hpp>
#include <tt-metalium/utils/work_split.hpp>
#include <tt-metalium/workload/run_args/program_run_args.hpp>
#include <tt-metalium/workload/specification/program_spec.hpp>
#include <internal/kernel_build_options.hpp>

#include "modulated_deform_conv2d_device_operation.hpp"
#include "ttnn/operations/core/data_movement_kernel/datamovement_kernel_config.hpp"

namespace ttnn::operations::experimental::modulated_deform_conv2d {

using namespace tt::tt_metal;

// The whole conv in one program: each block's sampled columns of one chunk of channels at one kernel
// position are multiplied by that pass's chunk x C_out weight slice in the same core, so the columns
// never leave L1. Kernel positions run outermost so a core loads each weight slice once; an input
// wider than kConvMaxChunkTiles tiles takes several passes per position, one per chunk of channels.
// The work unit is a block of 32 consecutive output rows, which shares one set of offset and mask
// loads; blocks are split evenly over the cores, or by shard for a sharded input, and each core keeps
// the geometry and output accumulators of a wave of its blocks, all of them where L1 allows.
ttnn::device_operation::ProgramArtifacts
ModulatedDeformConv2dOperation::ModulatedDeformConv2dProgramFactory::create_program_artifacts(
    const operation_attributes_t& attrs, const tensor_args_t& tensor_args, Tensor& output) {
    const auto s = derive_shapes(attrs, tensor_args);

    const auto& input = tensor_args.input;
    const auto& offset_mask = tensor_args.offset_mask;
    const auto& weight = tensor_args.weight;
    const bool has_bias = tensor_args.bias.has_value();

    constexpr uint32_t TILE_ROWS = tt::constants::TILE_HEIGHT;
    constexpr uint32_t CORNERS = 4;
    constexpr uint32_t GEOM_IN_TILES = 5;
    const uint32_t channel_tiles = s.channels / tt::constants::TILE_WIDTH;
    // The widest chunk up to kConvMaxChunkTiles that splits the channels into whole chunks.
    uint32_t chunk_tiles = std::min(channel_tiles, kConvMaxChunkTiles);
    while (channel_tiles % chunk_tiles != 0) {
        --chunk_tiles;
    }
    const uint32_t chunks = channel_tiles / chunk_tiles;
    const uint32_t out_tiles = s.out_channels / tt::constants::TILE_WIDTH;
    const uint32_t num_blocks = tt::div_up(s.rows, TILE_ROWS);

    const auto tile_format = datatype_to_dataformat_converter(DataType::BFLOAT16);
    const uint32_t tile_nbytes = tt::tile_size(tile_format);
    const uint32_t fp32_tile_nbytes = tt::tile_size(tt::DataFormat::Float32);
    const uint32_t int32_tile_nbytes = tt::tile_size(tt::DataFormat::Int32);

    const uint32_t input_page_nbytes = input.buffer()->aligned_page_size();
    const uint32_t offset_mask_page_nbytes = offset_mask.buffer()->aligned_page_size();

    // Each core's blocks, in order. A height-sharded input fixes them: a core takes the blocks of its
    // own shard, so most corners lie in its own L1 or a neighbour's, and a core whose shard is empty
    // still joins the weight multicast. Otherwise the blocks spread evenly over the grid.
    const bool sharded_input = input.memory_config().is_sharded();
    CoreRangeSet all_cores;
    std::vector<CoreCoord> cores;
    std::vector<uint32_t> core_blocks;
    if (sharded_input) {
        const auto& spec = *input.shard_spec();
        all_cores = spec.grid;
        cores = corerange_to_cores(
            all_cores, all_cores.num_cores(), spec.orientation == tt::tt_metal::ShardOrientation::ROW_MAJOR);
        const uint32_t shard_blocks = spec.shape[0] / TILE_ROWS;
        for (uint32_t i = 0; i < cores.size(); ++i) {
            const uint32_t first = std::min(num_blocks, i * shard_blocks);
            core_blocks.push_back(std::min(num_blocks, first + shard_blocks) - first);
        }
    } else {
        const auto compute_grid = input.device()->compute_with_storage_grid_size();
        auto [num_cores, grid_cores, core_group_1, core_group_2, blocks_per_core_1, blocks_per_core_2] =
            split_work_to_cores(compute_grid, num_blocks);
        all_cores = grid_cores;
        cores = corerange_to_cores(all_cores, num_cores, /*row_wise=*/true);
        for (const auto& core : cores) {
            core_blocks.push_back(
                core_group_1.contains(core) ? blocks_per_core_1
                                            : (core_group_2.contains(core) ? blocks_per_core_2 : 0));
        }
    }
    const uint32_t num_cores = cores.size();
    const uint32_t max_blocks = *std::max_element(core_blocks.begin(), core_blocks.end());

    const DFBSpecName offset_mask_arena_dfb{"offset_mask_arena"};
    const DFBSpecName corner_block_dfb{"corner_block"};
    const DFBSpecName scalar_tile_dfb{"scalar_tile"};
    const DFBSpecName tiled_block_dfb{"tiled_block"};
    const DFBSpecName geom_in_dfb{"geom_in"};
    const DFBSpecName geom_index_dfb{"geom_index"};
    const DFBSpecName geom_weight_dfb{"geom_weight"};
    const DFBSpecName geom_kernel_dfb{"geom_kernel"};
    // The second reader's buffers, for the odd blocks.
    const DFBSpecName odd_corner_block_dfb{"odd_corner_block"};
    const DFBSpecName odd_scalar_tile_dfb{"odd_scalar_tile"};
    const DFBSpecName odd_geom_index_dfb{"odd_geom_index"};
    const DFBSpecName odd_geom_weight_dfb{"odd_geom_weight"};
    const DFBSpecName band_a_dfb{"band_a"};
    const DFBSpecName band_b_dfb{"band_b"};
    const DFBSpecName conv_weight_dfb{"conv_weight"};
    const DFBSpecName output_tile_dfb{"output"};
    const DFBSpecName odd_output_tile_dfb{"odd_output"};
    const DFBSpecName column_dfb{"column"};
    const DFBSpecName acc_dfb{"acc"};
    const DFBSpecName bias_dfb{"bias"};
    // The second reader stages the odd blocks' geometry inputs.
    const DFBSpecName odd_offset_mask_arena_dfb{"odd_offset_mask_arena"};
    const DFBSpecName odd_geom_in_dfb{"odd_geom_in"};
    const DFBSpecName geom_scratch_dfb{"geom_scratch"};

    ProgramSpec spec;
    spec.name = "modulated_deform_conv2d";

    // A core's blocks are consecutive output rows, which sample a band of input rows: the dilated
    // kernel's rows plus the bottom corners' row, widened by a margin on each side for the offsets.
    // The readers copy the band into L1 once and read the corners inside it from there: corner
    // reads spread over every core's L1 saturate the NoC around the first rows of cores, and those
    // cores then set the op's time. Corners outside the band are read from the input.
    const uint32_t image_rows = s.out_h * s.out_w;
    const int64_t kernel_rows = static_cast<int64_t>(attrs.dilation[0]) * (attrs.kernel_size[0] - 1) + 1;
    auto band = [&](uint32_t first_block, uint32_t blocks, uint32_t margin) -> std::pair<uint32_t, uint32_t> {
        if (blocks == 0) {
            return {0, 0};
        }
        const uint32_t first_row = first_block * TILE_ROWS;
        const uint32_t last_row = std::min(s.rows, (first_block + blocks) * TILE_ROWS) - 1;
        auto clamp_row = [&](int64_t y) { return std::clamp<int64_t>(y, 0, static_cast<int64_t>(s.in_h) - 1); };
        const int64_t top =
            static_cast<int64_t>((first_row / s.out_w) % s.out_h) * attrs.stride[0] - attrs.padding[0] - margin;
        const int64_t bottom = static_cast<int64_t>((last_row / s.out_w) % s.out_h) * attrs.stride[0] -
                               attrs.padding[0] + kernel_rows + margin;
        const uint64_t image_pages = static_cast<uint64_t>(s.in_h) * s.in_w;
        const uint64_t lo = (first_row / image_rows) * image_pages + clamp_row(top) * s.in_w;
        const uint64_t hi = (last_row / image_rows) * image_pages + (clamp_row(bottom) + 1) * s.in_w;
        return {static_cast<uint32_t>(lo), static_cast<uint32_t>(hi - lo)};
    };

    auto push_dfb = [&](const DFBSpecName& name,
                        uint32_t entries,
                        uint32_t entry_size,
                        tt::DataFormat format = tt::DataFormat::Invalid) {
        spec.dataflow_buffers.push_back(DataflowBufferSpec{
            .unique_id = name,
            .entry_size = entry_size,
            .num_entries = entries,
            .data_format_metadata = format == tt::DataFormat::Invalid ? tile_format : format,
        });
    };
    // Every DFB but the readers' outputs and the band, for waves of wave_blocks blocks.
    auto push_dfbs = [&](uint32_t wave_blocks) {
        // Each reader's staging arena, half a block's offset-mask rows.
        for (const auto* dfb : {&offset_mask_arena_dfb, &odd_offset_mask_arena_dfb}) {
            push_dfb(*dfb, TILE_ROWS / 2, offset_mask_page_nbytes);
        }
        // The four corners of a (pass, block) and one scalar tile per corner, per reader, two deep.
        for (const auto* dfb : {&corner_block_dfb, &odd_corner_block_dfb}) {
            push_dfb(*dfb, 2 * CORNERS * chunk_tiles, tile_nbytes);
        }
        for (const auto* dfb : {&scalar_tile_dfb, &odd_scalar_tile_dfb}) {
            push_dfb(*dfb, 2 * CORNERS, tile_nbytes);
        }
        push_dfb(tiled_block_dfb, CORNERS * chunk_tiles, tile_nbytes);
        // Each reader's geometry inputs, one block deep, and its blocks' geometry for the wave.
        for (const auto* dfb : {&geom_in_dfb, &odd_geom_in_dfb}) {
            push_dfb(*dfb, GEOM_IN_TILES, fp32_tile_nbytes, tt::DataFormat::Float32);
        }
        push_dfb(geom_kernel_dfb, 2, fp32_tile_nbytes, tt::DataFormat::Float32);
        // The geometry's fp32 intermediates between its rounds in dest: a block pushes five, so each
        // block starts at the front and its four last stay contiguous.
        push_dfb(geom_scratch_dfb, 5, fp32_tile_nbytes, tt::DataFormat::Float32);
        const uint32_t even_slots = std::max<uint32_t>(1, (wave_blocks + 1) / 2);
        const uint32_t odd_slots = std::max<uint32_t>(1, wave_blocks / 2);
        push_dfb(geom_index_dfb, even_slots, int32_tile_nbytes, tt::DataFormat::Int32);
        push_dfb(odd_geom_index_dfb, odd_slots, int32_tile_nbytes, tt::DataFormat::Int32);
        push_dfb(geom_weight_dfb, CORNERS * even_slots, tile_nbytes);
        push_dfb(odd_geom_weight_dfb, CORNERS * odd_slots, tile_nbytes);
        // A block's columns of one pass; two weight slices, the next loading while compute works
        // through the current one; the output of every block of the wave, accumulated across passes
        // in bfloat16 (fp32 within a pass, in dest); the bias.
        push_dfb(column_dfb, chunk_tiles, tile_nbytes);
        push_dfb(conv_weight_dfb, 2 * chunk_tiles * out_tiles, tile_nbytes);
        push_dfb(acc_dfb, wave_blocks * out_tiles, tile_nbytes);
        push_dfb(bias_dfb, out_tiles, tile_nbytes);
    };
    auto dfbs_nbytes = [&]() {
        uint64_t nbytes = 0;
        for (const auto& dfb : spec.dataflow_buffers) {
            nbytes += static_cast<uint64_t>(dfb.entry_size) * dfb.num_entries;
        }
        return nbytes;
    };

    // Each core keeps the geometry and output accumulators of the blocks it works on at once, so a
    // core runs its blocks in waves of as many as fit L1, every wave taking every pass, and the
    // weight slices are loaded again each wave. Every core runs the same number of waves, as each
    // pass's slice is multicast to all of them; a core with fewer blocks runs shorter or empty ones.
    // On a full grid one wave takes all of a core's blocks. The readers' outputs count one block deep,
    // and the band its least: its two halves take one page each even when unused, and a band of
    // pages takes both halves rounded up to whole pages.
    auto band_dfbs_nbytes = [&](uint32_t pages) -> uint64_t {
        return 2ull * std::max<uint32_t>(1, (pages + 1) / 2) * input_page_nbytes;
    };
    const uint64_t min_band_nbytes = band_dfbs_nbytes(0);
    uint32_t wave_blocks = std::max<uint32_t>(1, max_blocks);
    for (;; --wave_blocks) {
        spec.dataflow_buffers.clear();
        push_dfbs(wave_blocks);
        const uint64_t wave_dfbs = 2ull * out_tiles * tile_nbytes + min_band_nbytes + dfbs_nbytes();
        if (wave_dfbs <= attrs.l1_budget || wave_blocks == 1 || sharded_input) {
            break;
        }
    }
    const uint32_t waves = std::max<uint32_t>(1, tt::div_up(max_blocks, wave_blocks));

    const auto* device = input.device();
    const uint64_t l1_budget = attrs.l1_budget;
    uint64_t other_dfbs = dfbs_nbytes();
    // Each reader's output, two blocks deep where L1 allows; it only drains the epilogue.
    const uint32_t output_depth = other_dfbs + 4 * out_tiles * tile_nbytes + min_band_nbytes <= l1_budget ? 2 : 1;
    for (const auto* dfb : {&output_tile_dfb, &odd_output_tile_dfb}) {
        push_dfb(*dfb, output_depth * out_tiles, tile_nbytes);
        other_dfbs += output_depth * out_tiles * tile_nbytes;
    }
    // The band is optional: without room for it the readers fetch the corners from the input where it
    // is. A sharded input needs none, its corners being in the core's own shard or a neighbour's.
    // In waves the band would hold a core's whole range of input rows for any one wave's.
    const uint64_t band_budget = !sharded_input && waves == 1 && l1_budget > other_dfbs ? l1_budget - other_dfbs : 0;
    uint32_t band_margin = 0;
    uint32_t band_pages = 0;
    bool use_band = false;
    for (uint32_t margin = 0; margin <= kMaxBandMargin; ++margin) {
        uint32_t pages = 0;
        uint32_t cursor = 0;
        for (const uint32_t blocks : core_blocks) {
            pages = std::max(pages, band(cursor, blocks, margin).second);
            cursor += blocks;
        }
        if (band_dfbs_nbytes(pages) > band_budget) {
            break;
        }
        use_band = true;
        band_margin = margin;
        band_pages = pages;
    }
    const uint32_t band_half_pages = std::max<uint32_t>(1, (band_pages + 1) / 2);
    for (const auto* dfb : {&band_a_dfb, &band_b_dfb}) {
        push_dfb(*dfb, 1, band_half_pages * input_page_nbytes);
    }
    other_dfbs += band_dfbs_nbytes(band_pages);
    TT_FATAL(
        other_dfbs <= l1_budget,
        "modulated_deform_conv2d: needs {} KB of L1 per core, {} KB free: {} blocks of 32 rows per core at once, C {}, "
        "C_out {} (output accumulators {} KB, weight slices {} KB)",
        other_dfbs / 1024,
        l1_budget / 1024,
        wave_blocks,
        s.channels,
        s.out_channels,
        wave_blocks * out_tiles * tile_nbytes / 1024,
        2 * chunk_tiles * out_tiles * tile_nbytes / 1024);

    // One core reads the weight slices and multicasts them when the cores form one rectangle; the
    // multicast fills a rectangle, and a ragged set would leave it writing into idle cores' L1.
    const bool mcast_weight = all_cores.ranges().size() == 1 && num_cores > 1;
    const CoreRange core_rect = *all_cores.ranges().begin();
    const CoreCoord mcast_start = device->worker_core_from_logical_core(core_rect.start_coord);
    const CoreCoord mcast_end = device->worker_core_from_logical_core(core_rect.end_coord);
    const SemaphoreSpecName weight_sender_sem{"weight_sender"};
    const SemaphoreSpecName weight_receiver_sem{"weight_receiver"};
    for (const auto* sem : {&weight_sender_sem, &weight_receiver_sem}) {
        spec.semaphores.push_back(SemaphoreSpec{.unique_id = *sem, .target_nodes = all_cores});
    }

    const TensorParamName input_param{"input"};
    const TensorParamName offset_mask_param{"offset_mask"};
    const TensorParamName output_param{"output"};
    const TensorParamName weight_param{"weight"};
    const TensorParamName bias_param{"bias"};
    const auto& input_tensor = input.mesh_tensor();
    const auto& offset_mask_tensor = offset_mask.mesh_tensor();
    const auto& output_tensor = output.mesh_tensor();
    const auto& weight_tensor = weight.mesh_tensor();
    // Without a bias the weight stands in, so the accessor exists; the kernel never reads it.
    const auto& bias_tensor = has_bias ? tensor_args.bias->mesh_tensor() : weight_tensor;
    spec.tensor_parameters = {
        TensorParameter{.unique_id = input_param, .spec = input_tensor.tensor_spec()},
        TensorParameter{.unique_id = offset_mask_param, .spec = offset_mask_tensor.tensor_spec()},
        TensorParameter{.unique_id = output_param, .spec = output_tensor.tensor_spec()},
        TensorParameter{.unique_id = weight_param, .spec = weight_tensor.tensor_spec()},
        TensorParameter{.unique_id = bias_param, .spec = bias_tensor.tensor_spec()},
    };

    // The weight slices go to the reader with fewer blocks on the busiest cores: with an odd count
    // the even reader has one more block of corners to gather. That reader also loads the bias; the
    // other writes the kernel offset tiles.
    const uint32_t weight_parity = wave_blocks % 2;
    const KernelSpecName reader_names[2] = {KernelSpecName{"reader"}, KernelSpecName{"odd_reader"}};
    const KernelSpecName compute_name{"compute"};
    // The copy of a block parity: 0 takes the even blocks, 1 the odd ones.
    auto reader_spec = [&](uint32_t parity) {
        const bool even = parity == 0;
        const bool loads_weight = parity == weight_parity;
        KernelSpec reader{
            .unique_id = reader_names[parity],
            .source = std::string(kKernelDir) + "dataflow/reader_deform_conv.cpp",
            .dfb_bindings =
                {
                    ProducerOf(even ? offset_mask_arena_dfb : odd_offset_mask_arena_dfb, "offset_mask_arena"),
                    ConsumerOf(even ? offset_mask_arena_dfb : odd_offset_mask_arena_dfb, "offset_mask_arena"),
                    ProducerOf(even ? corner_block_dfb : odd_corner_block_dfb, "corner_block"),
                    ProducerOf(even ? scalar_tile_dfb : odd_scalar_tile_dfb, "scalar_tile"),
                    ProducerOf(even ? geom_in_dfb : odd_geom_in_dfb, "geom_in"),
                    ConsumerOf(even ? geom_index_dfb : odd_geom_index_dfb, "geom_index"),
                    ConsumerOf(even ? geom_weight_dfb : odd_geom_weight_dfb, "geom_weight"),
                    ConsumerOf(even ? output_tile_dfb : odd_output_tile_dfb, "output"),
                    // Each copy brings in its half of the band, and reads the other's once it is in.
                    ProducerOf(even ? band_a_dfb : band_b_dfb, "band_own"),
                    ConsumerOf(even ? band_b_dfb : band_a_dfb, "band_other"),
                },
            .tensor_bindings =
                {
                    TensorBinding{.tensor_parameter_name = input_param, .accessor_name = "input"},
                    TensorBinding{.tensor_parameter_name = offset_mask_param, .accessor_name = "offset_mask"},
                    TensorBinding{.tensor_parameter_name = output_param, .accessor_name = "output"},
                },
            .compile_time_args =
                {
                    {"block_parity", parity},
                    {"channels", s.channels},
                    {"in_h", s.in_h},
                    {"in_w", s.in_w},
                    {"out_h", s.out_h},
                    {"out_w", s.out_w},
                    {"kernel_w", attrs.kernel_size[1]},
                    {"kernel_positions", s.kernel_positions},
                    {"stride_h", attrs.stride[0]},
                    {"stride_w", attrs.stride[1]},
                    {"pad_h", attrs.padding[0]},
                    {"pad_w", attrs.padding[1]},
                    {"dilation_h", attrs.dilation[0]},
                    {"dilation_w", attrs.dilation[1]},
                    {"input_page_nbytes", input_page_nbytes},
                    {"offset_mask_page_nbytes", offset_mask_page_nbytes},
                    {"offset_clamp", kOffsetClampPixels},
                    {"tile_nbytes", tile_nbytes},
                    {"out_tiles", out_tiles},
                    {"chunk_tiles", chunk_tiles},
                    {"has_bias", has_bias ? 1u : 0u},
                    {"mcast_weight", mcast_weight ? 1u : 0u},
                    {"mcast_num_dests", num_cores - 1},
                    {"input_shard_pages", sharded_input ? input.shard_spec()->shape[0] : 0u},
                    {"wave_blocks", wave_blocks},
                    {"waves", waves},
                },
            .runtime_arg_schema =
                {
                    .runtime_arg_names = {"core_start_block", "core_num_blocks", "band_first_page", "band_pages"},
                    .common_runtime_arg_names = {"num_rows"},
                },
        };
        if (loads_weight) {
            reader.compiler_options.defines.emplace("LOADS_WEIGHT", "1");
            reader.dfb_bindings.push_back(ProducerOf(conv_weight_dfb, "conv_weight"));
            reader.dfb_bindings.push_back(ProducerOf(bias_dfb, "bias"));
            reader.semaphore_bindings = {
                SemaphoreBinding{.semaphore_spec_name = weight_sender_sem, .accessor_name = "weight_sender"},
                SemaphoreBinding{.semaphore_spec_name = weight_receiver_sem, .accessor_name = "weight_receiver"},
            };
            reader.tensor_bindings.push_back(
                TensorBinding{.tensor_parameter_name = weight_param, .accessor_name = "weight"});
            reader.tensor_bindings.push_back(
                TensorBinding{.tensor_parameter_name = bias_param, .accessor_name = "bias"});
            // The multicast's sender and its destination rectangle, in NoC coordinates.
            reader.runtime_arg_schema.runtime_arg_names.push_back("is_weight_sender");
            for (const char* name : {"sender_noc_x", "sender_noc_y", "mcast_x0", "mcast_y0", "mcast_x1", "mcast_y1"}) {
                reader.runtime_arg_schema.common_runtime_arg_names.push_back(name);
            }
        } else {
            reader.dfb_bindings.push_back(ProducerOf(geom_kernel_dfb, "geom_kernel"));
        }
        if (sharded_input) {
            // Both readers issue on either NoC, so each corner can take the NoC that suits its shard.
            // The second copy runs on the other data-movement RISC-V and NoC.
            reader.hw_config = DataMovementHardwareConfig{
                .config_1xx = DataMovementHardwareConfig::DataMovement1XXConfig{
                    .processor = even ? DataMovementProcessor::RISCV_1 : DataMovementProcessor::RISCV_0,
                    .noc = even ? NOC::NOC_0 : NOC::NOC_1,
                    .noc_mode = NOC_MODE::DM_DYNAMIC_NOC,
                }};
        } else {
            reader.hw_config =
                even ? ttnn::create_reader_datamovement_config() : ttnn::create_writer_datamovement_config();
        }
        return reader;
    };

    // The geometry runs in fp32: its inputs and intermediates unpack straight to dest, as srcA would
    // round them to TF32. Each pass's matmul reduction accumulates in fp32 too. Half-sync dest, four
    // fp32 tiles a half, lets math fill one half while the packer drains the other.
    // HiFi2 for the corner products and the matmul: it drops the products' low bits, which costs
    // about as much accuracy as rounding the output to bfloat16, and the cycles it saves are on the
    // conv's critical path.
    KernelSpec compute{
        .unique_id = compute_name,
        .source = std::string(kKernelDir) + "compute/compute_deform_conv.cpp",
        // Legacy compute kernels default to -O3; Metal 2.0 defaults every kernel to -O2.
        .compiler_options = {.opt_level = KernelBuildOptLevel::O3},
        .dfb_bindings =
            {
                ConsumerOf(corner_block_dfb, "corner_block"),
                ConsumerOf(scalar_tile_dfb, "scalar_tile"),
                ConsumerOf(geom_in_dfb, "geom_in"),
                ProducerOf(geom_index_dfb, "geom_index"),
                ProducerOf(geom_weight_dfb, "geom_weight"),
                ProducerOf(output_tile_dfb, "output"),
                ConsumerOf(odd_corner_block_dfb, "odd_corner_block"),
                ConsumerOf(odd_scalar_tile_dfb, "odd_scalar_tile"),
                ConsumerOf(odd_geom_in_dfb, "odd_geom_in"),
                ProducerOf(odd_geom_index_dfb, "odd_geom_index"),
                ProducerOf(odd_geom_weight_dfb, "odd_geom_weight"),
                ProducerOf(odd_output_tile_dfb, "odd_output"),
                ConsumerOf(geom_kernel_dfb, "geom_kernel"),
                ProducerOf(geom_scratch_dfb, "geom_scratch"),
                ConsumerOf(geom_scratch_dfb, "geom_scratch"),
                ProducerOf(tiled_block_dfb, "tiled_block"),
                ConsumerOf(tiled_block_dfb, "tiled_block"),
                ProducerOf(column_dfb, "column"),
                ConsumerOf(column_dfb, "column"),
                ConsumerOf(conv_weight_dfb, "conv_weight"),
                ProducerOf(acc_dfb, "acc"),
                ConsumerOf(acc_dfb, "acc"),
                ConsumerOf(bias_dfb, "bias"),
            },
        .compile_time_args =
            {
                {"chunk_tiles", chunk_tiles},
                {"chunks", chunks},
                {"kernel_positions", s.kernel_positions},
                {"out_tiles", out_tiles},
                {"has_bias", has_bias ? 1u : 0u},
                {"relu", attrs.relu ? 1u : 0u},
                {"in_h_fp32", std::bit_cast<uint32_t>(static_cast<float>(s.in_h))},
                {"in_h_less_one_fp32", std::bit_cast<uint32_t>(static_cast<float>(s.in_h) - 1.0f)},
                {"in_w_fp32", std::bit_cast<uint32_t>(static_cast<float>(s.in_w))},
                {"in_w_less_one_fp32", std::bit_cast<uint32_t>(static_cast<float>(s.in_w) - 1.0f)},
                {"wave_blocks", wave_blocks},
                {"waves", waves},
            },
        .runtime_arg_schema = {.runtime_arg_names = {"core_num_blocks"}},
        .hw_config =
            ComputeHardwareConfig{
                .fpu_math_fidelity = MathFidelity::HiFi2,
                .sfpu_precision_mode = Precision::Precise,  // legacy math_approx_mode = false
                .enable_32_bit_dest = true,
                .unpack_modes =
                    {
                        {geom_in_dfb, UnpackMode::UnpackToDest},
                        {odd_geom_in_dfb, UnpackMode::UnpackToDest},
                        {geom_kernel_dfb, UnpackMode::UnpackToDest},
                        {geom_scratch_dfb, UnpackMode::UnpackToDest},
                    },
            },
    };
    // On Wormhole the compiler's replay recordings of the geometry's SFPU loops share the replay
    // buffer with the LLK's own, which overwrite them, so a loop such as the y0 * W multiply never runs.
    if (device->arch() == tt::ARCH::WORMHOLE_B0) {
        compute.compiler_options.defines.emplace(tt::tt_metal::internal::DISABLE_SFPU_REPLAY_OPTIMIZATION_DEFINE, "1");
    }

    KernelRunArgs reader_run_args[2] = {{.kernel = reader_names[0]}, {.kernel = reader_names[1]}};
    KernelRunArgs compute_run_args{.kernel = compute_name};
    uint32_t block_cursor = 0;
    for (uint32_t i = 0; i < cores.size(); ++i) {
        const auto& core = cores[i];
        const uint32_t blocks_here = core_blocks[i];
        const auto [band_first_page, band_core_pages] =
            use_band ? band(block_cursor, blocks_here, band_margin) : std::pair<uint32_t, uint32_t>{0, 0};
        for (auto& run_args : reader_run_args) {
            AddRuntimeArgsForNode(
                run_args.runtime_arg_values,
                core,
                {{"core_start_block", block_cursor},
                 {"core_num_blocks", blocks_here},
                 {"band_first_page", band_first_page},
                 {"band_pages", band_core_pages}});
        }
        AddRuntimeArgsForNode(
            reader_run_args[weight_parity].runtime_arg_values,
            core,
            {{"is_weight_sender", core == core_rect.start_coord ? 1u : 0u}});
        AddRuntimeArgsForNode(compute_run_args.runtime_arg_values, core, {{"core_num_blocks", blocks_here}});
        block_cursor += blocks_here;
    }
    for (auto& run_args : reader_run_args) {
        run_args.common_runtime_arg_values.emplace("num_rows", s.rows);
    }
    reader_run_args[weight_parity].common_runtime_arg_values = {
        {"num_rows", s.rows},
        {"sender_noc_x", static_cast<uint32_t>(mcast_start.x)},
        {"sender_noc_y", static_cast<uint32_t>(mcast_start.y)},
        {"mcast_x0", static_cast<uint32_t>(mcast_start.x)},
        {"mcast_y0", static_cast<uint32_t>(mcast_start.y)},
        {"mcast_x1", static_cast<uint32_t>(mcast_end.x)},
        {"mcast_y1", static_cast<uint32_t>(mcast_end.y)},
    };

    spec.kernels.push_back(reader_spec(0));
    spec.kernels.push_back(std::move(compute));
    spec.kernels.push_back(reader_spec(1));
    spec.work_units.push_back(WorkUnitSpec{
        .name = "modulated_deform_conv2d",
        .kernels = {reader_names[0], compute_name, reader_names[1]},
        .target_nodes = all_cores,
    });

    ProgramRunArgs run_args;
    run_args.kernel_run_args = {
        std::move(reader_run_args[0]),
        std::move(compute_run_args),
        std::move(reader_run_args[1]),
    };
    run_args.tensor_args.emplace(input_param, input_tensor);
    run_args.tensor_args.emplace(offset_mask_param, offset_mask_tensor);
    run_args.tensor_args.emplace(output_param, output_tensor);
    run_args.tensor_args.emplace(weight_param, weight_tensor);
    run_args.tensor_args.emplace(bias_param, bias_tensor);

    return ttnn::device_operation::ProgramArtifacts{
        .spec = std::move(spec),
        .run_params = std::move(run_args),
    };
}

}  // namespace ttnn::operations::experimental::modulated_deform_conv2d
