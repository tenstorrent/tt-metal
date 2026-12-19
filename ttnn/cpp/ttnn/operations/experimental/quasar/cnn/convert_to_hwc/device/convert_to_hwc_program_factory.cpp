// SPDX-FileCopyrightText: © 2025 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#include "convert_to_hwc_program_factory.hpp"

#include "tt-metalium/data_formats/data_format.hpp"
#include <tt-metalium/mesh/allocator.hpp>
#include <tt-metalium/data_formats/tile_constants.hpp>
#include <tt-metalium/experimental/mesh_device_properties.hpp>
#include <tt-metalium/utils/math.hpp>
#include <tt-metalium/mesh/mesh_device.hpp>
#include <tt-metalium/workload/run_args/program_run_args.hpp>
#include <tt-metalium/workload/specification/program_spec.hpp>
#include <tt-logger/tt-logger.hpp>
#include <tt_stl/assert.hpp>

#include "ttnn/tensor/types.hpp"
#include "ttnn/operations/core/data_movement_kernel/datamovement_kernel_config.hpp"

#include "gather.hpp"

#include <algorithm>
#include <functional>
#include <map>

namespace ttnn::experimental::prim::qsr {

using namespace tt::constants;
using tt::tt_metal::CoreCoord;

namespace {

// Nested so they cannot collide with the convert_to_chw factory's names in the unity build.
namespace hwc {
const tt::tt_metal::KernelSpecName WRITER_0{"writer_0"};
const tt::tt_metal::KernelSpecName WRITER_1{"writer_1"};
const tt::tt_metal::KernelSpecName COMPUTE{"compute"};
const tt::tt_metal::DFBSpecName IN{"in"};
const tt::tt_metal::DFBSpecName IN_BATCH{"in_batch"};
const tt::tt_metal::DFBSpecName IN_TILED{"in_tiled"};
const tt::tt_metal::DFBSpecName IN_TRANSPOSE_0{"in_transpose_0"};
const tt::tt_metal::DFBSpecName IN_TRANSPOSE_1{"in_transpose_1"};
const tt::tt_metal::DFBSpecName OUT{"out"};
const tt::tt_metal::TensorParamName INPUT{"input"};
const tt::tt_metal::TensorParamName OUTPUT{"output"};
}  // namespace hwc

// Per-core tiling and addressing parameters used by the writers and compute kernels
struct BlockTilingParams {
    uint32_t total_tiles_per_block;
    uint32_t total_tiles_per_core;
    uint32_t tiles_per_block_writer0;
    uint32_t tiles_per_block_writer1;
    uint32_t output_addr_stride;
    uint32_t block_size_bytes;
};

struct GroupingResult {
    std::vector<std::vector<BlockedTransferGroup>> per_core_groups;
    uint32_t num_blocks;
};

inline BlockTilingParams compute_block_tiling_params(
    const ConvertToHwcConfig& config, uint32_t block_size_width, uint32_t num_blocks) {
    const uint32_t total_tiles_per_block = tt::div_up(block_size_width, TILE_HEIGHT);
    const uint32_t total_tiles_per_core = total_tiles_per_block * num_blocks;
    const uint32_t tiles_per_block_writer0 = tt::div_up(total_tiles_per_block, 2);
    const uint32_t tiles_per_block_writer1 = total_tiles_per_block - tiles_per_block_writer0;
    const uint32_t output_stride_sticks = TILE_WIDTH;
    // Inter-writer L1 output stride (bytes) between consecutive tiles written by a single writer.
    // If a block is only one tile tall, only one writer is active, so no stride is needed.
    const uint32_t output_addr_stride =
        (block_size_width != TILE_HEIGHT)
            ? output_stride_sticks * config.output_shard_width * config.output_element_size_bytes
            : 0;
    // Output shard bytes covered by one block. Writers rebase L1 write addresses
    // from this at the start of each block.
    const uint32_t block_size_bytes = block_size_width * config.output_shard_width * config.output_element_size_bytes;
    return {
        total_tiles_per_block,
        total_tiles_per_core,
        tiles_per_block_writer0,
        tiles_per_block_writer1,
        output_addr_stride,
        block_size_bytes};
}

// Select an appropriate block size that evenly divides gather_l1_output_shard_width
// Tries to find a block size >= 1024 that is a multiple of 32 and divides evenly
inline uint32_t select_block_size(uint32_t gather_l1_output_shard_width) {
    const uint32_t min_block_size_width = 1024;
    uint32_t block_size_width = gather_l1_output_shard_width;
    for (uint32_t candidate = min_block_size_width; candidate <= gather_l1_output_shard_width; candidate += 32) {
        if (gather_l1_output_shard_width % candidate == 0) {
            block_size_width = candidate;
            break;
        }
    }
    return block_size_width;
}

// Generate gather transfers, group them into output column blocks, and coalesce contiguous copies.
GroupingResult group_and_coalesce_transfers(
    const ConvertToHwcConfig& config,
    const std::vector<CoreCoord>& in_cores,
    uint32_t effective_hw_for_gather,
    uint32_t block_size_width) {
    // Use the actual output shard width for transfer generation (determines which output core)
    // block_size_width is only used for grouping transfers into blocks
    const auto gather_transfers = precompute_gather_transfers(
        config.batch_size,
        config.input_channels,
        effective_hw_for_gather,
        in_cores,
        config.output_cores,
        config.gather_l1_output_shard_width);

    const auto blocked_result = group_transfers_by_output_column_blocks(
        gather_transfers,
        config.batch_size,
        config.input_channels,
        effective_hw_for_gather,
        in_cores,
        config.output_cores.size(),
        /*element_size_bytes=*/config.element_size_bytes,
        /*block_size=*/block_size_width,
        /*output_shard_width=*/config.gather_l1_output_shard_width);

    auto blocked_gather_transfers = blocked_result.blocked_transfers;
    auto per_core_blocked_gather_transfers =
        split_by_destination_core(blocked_gather_transfers, config.output_cores.size());

    // Verify all cores have the same number of blocks
    // This is critical because the compute kernel expects total_num_blocks blocks from each core
    const uint32_t expected_blocks_per_core = blocked_result.num_logical_blocks;
    for (size_t core_idx = 0; core_idx < per_core_blocked_gather_transfers.size(); core_idx++) {
        uint32_t core_blocks = static_cast<uint32_t>(per_core_blocked_gather_transfers[core_idx].size());
        TT_FATAL(
            core_blocks == expected_blocks_per_core,
            "Core {} has {} blocks but expected {} blocks per core. "
            "All cores must have the same number of blocks for the compute kernel to work correctly.",
            core_idx,
            core_blocks,
            expected_blocks_per_core);
    }

    // Coalesce contiguous transfers for each core
    for (auto& core_transfers : per_core_blocked_gather_transfers) {
        core_transfers = coalesce_contiguous_transfers(core_transfers);
    }
    return {std::move(per_core_blocked_gather_transfers), blocked_result.num_logical_blocks};
}

// Serialize grouped transfers per destination core with the provided source-address mapping.
inline std::vector<std::vector<uint32_t>> serialize_transfers_per_core(
    const std::vector<std::vector<BlockedTransferGroup>>& per_core_groups,
    const std::vector<CoreCoord>& in_cores,
    const std::function<CoreCoord(const CoreCoord&)>& logical_to_addr_id) {
    std::vector<std::vector<uint32_t>> per_core_serialized;
    per_core_serialized.resize(per_core_groups.size());
    for (size_t core_idx = 0; core_idx < per_core_groups.size(); core_idx++) {
        per_core_serialized[core_idx] =
            serialize_blocked_transfer_groups(per_core_groups[core_idx], in_cores, logical_to_addr_id);
    }
    return per_core_serialized;
}

}  // namespace

// Effective HW used by gather: always the padded capacity per input core
uint32_t calculate_effective_hw_for_sharding(
    uint32_t /*hw_total*/, uint32_t /*batch_size*/, uint32_t padded_shard_width, uint32_t num_cores) {
    // Covers both even sharding (exact fit) and uneven sharding (B=1; padded)
    return num_cores * padded_shard_width;
}

ConvertToHwcConfig ConvertToHwcConfig::create_from_tensors(const Tensor& input, const Tensor& output) {
    ConvertToHwcConfig config;

    // Input tensor properties
    config.batch_size = input.logical_shape()[1];
    config.input_channels = input.logical_shape()[2];
    config.hw_total = input.logical_shape()[3];
    config.input_format = tt::tt_metal::datatype_to_dataformat_converter(input.dtype());
    config.element_size_bytes = tt::datum_size(config.input_format);
    config.output_format = tt::tt_metal::datatype_to_dataformat_converter(output.dtype());
    config.output_element_size_bytes = tt::datum_size(config.output_format);

    // DRAM/L1 configuration
    TT_FATAL(input.is_allocated(), "Input buffer must be allocated on device");
    config.is_input_in_dram = input.buffer()->core_type() == tt::CoreType::DRAM;
    config.remote_buffer_type = input.buffer()->buffer_type();
    config.remote_core_type = input.buffer()->core_type();

    // Shard specifications
    config.output_shard_height = output.shard_spec()->shape[0];
    config.output_shard_width = output.shard_spec()->shape[1];
    config.l1_input_shard_height = config.is_input_in_dram ? input.logical_shape()[-2] : input.shard_spec()->shape[0];
    // Use input's padded sharded width (WIDTH_SHARDED) for both DRAM and L1 inputs
    config.l1_input_shard_width = input.shard_spec()->shape[1];

    // Core information
    // Kernels run on output cores; data sources are the input cores
    config.output_core_grid = output.shard_spec()->grid;
    config.output_cores = corerange_to_cores(
        config.output_core_grid,
        std::nullopt,
        output.shard_spec()->orientation == tt::tt_metal::ShardOrientation::ROW_MAJOR);

    // Always derive input core locations from the input tensor's shard grid
    config.l1_input_core_grid = input.shard_spec()->grid;
    config.l1_input_cores = corerange_to_cores(
        config.l1_input_core_grid,
        std::nullopt,
        input.shard_spec()->orientation == tt::tt_metal::ShardOrientation::ROW_MAJOR);
    config.dram_input_cores = corerange_to_cores(
        input.shard_spec()->grid,
        std::nullopt,
        input.shard_spec()->orientation == tt::tt_metal::ShardOrientation::ROW_MAJOR);

    // Gather output shard specifications (for the intermediate gather result)
    // The gather operation transforms from [B, C, HW] to [C, B, HW] layout
    // So the gather output has height=C and width=B*HW_effective/num_output_cores
    config.gather_l1_output_shard_height = config.input_channels;

    // Set per-destination-core gather width to the padded B*HW per output core (output shard height)
    config.gather_l1_output_shard_width = config.output_shard_height;

    // Alignment requirements
    config.alignment_elements = compute_alignment_requirement_in_elements(
        output.dtype(), tt::tt_metal::experimental::get_device_properties(*output.device()).node_local_mem_alignment());

    log_debug(
        tt::LogType::LogOp,
        "convert_to_hwc config: B={}, C={}, HW={}, input_in_dram={}, in_cores={}, out_cores={}, out_shard=[{}x{}], "
        "gather_width={}",
        config.batch_size,
        config.input_channels,
        config.hw_total,
        config.is_input_in_dram,
        config.l1_input_cores.size(),
        config.output_cores.size(),
        config.output_shard_height,
        config.output_shard_width,
        config.gather_l1_output_shard_width);

    return config;
}

void ConvertToHwcConfig::validate() const {
    TT_FATAL(alignment_elements != 0, "Number of alignment elements cannot be 0");
    TT_FATAL(
        output_shard_width % alignment_elements == 0,
        "Output shard width {} must be multiple of {} to satisfy alignment constraints",
        output_shard_width,
        alignment_elements);
    TT_FATAL(output_shard_height % 32 == 0, "Shard height {} must be multiple of tile width (32)", output_shard_height);
    TT_FATAL(!output_cores.empty(), "No output cores available for processing");

    // Check for uneven sharding and validate B=1 requirement
    uint32_t input_num_cores = l1_input_cores.size();
    // Uneven sharding occurs when the last core has fewer logical elements than the shard width
    uint32_t total_padded_elements = input_num_cores * l1_input_shard_width;
    bool is_uneven_sharding = hw_total < total_padded_elements;
    if (is_uneven_sharding) {
        TT_FATAL(
            batch_size == 1,
            "Uneven sharding (HW={} < total_padded_capacity={}) is only supported for batch_size=1, got batch_size={}",
            hw_total,
            total_padded_elements,
            batch_size);
    }
}

// Setup all dataflow buffers for the convert_to_hwc operation
void setup_dataflow_buffers(
    tt::tt_metal::ProgramSpec& spec, const ConvertToHwcConfig& config, uint32_t block_size_width) {
    using tt::tt_metal::DataflowBufferSpec;
    const tt::DataFormat intermediary_format = tt::DataFormat::Float16_b;
    const uint32_t intermediary_tile_size = tt::tile_size(intermediary_format);

    // in: the L1 input's shard, which the writers gather from. A DRAM input is read from its
    // banks directly, so it takes no buffer; one would hold a whole bank's shard on every core.
    if (!config.is_input_in_dram) {
        spec.dataflow_buffers.push_back(DataflowBufferSpec{
            .unique_id = hwc::IN,
            .entry_size = config.l1_input_shard_width * config.element_size_bytes,
            .num_entries = config.l1_input_shard_height,
            .data_format_metadata = config.input_format,
            .borrowed_from = hwc::INPUT,
        });
    }

    // in_batch: [C x block_size_width] staging for gathered sticks
    spec.dataflow_buffers.push_back(DataflowBufferSpec{
        .unique_id = hwc::IN_BATCH,
        .entry_size = block_size_width * config.element_size_bytes,
        .num_entries = config.gather_l1_output_shard_height,
        .data_format_metadata = config.input_format,
    });

    // in_tiled: intermediate tiles
    const uint32_t tiles_per_block = tt::div_up(block_size_width, TILE_WIDTH);
    spec.dataflow_buffers.push_back(DataflowBufferSpec{
        .unique_id = hwc::IN_TILED,
        .entry_size = intermediary_tile_size,
        .num_entries = tiles_per_block,
        .data_format_metadata = intermediary_format,
    });

    // in_transpose_[0/1]: pack_untilize writes these, so they are in the output format
    const uint32_t output_tile_size = tt::tile_size(config.output_format);
    for (const auto& name : {hwc::IN_TRANSPOSE_0, hwc::IN_TRANSPOSE_1}) {
        spec.dataflow_buffers.push_back(DataflowBufferSpec{
            .unique_id = name,
            .entry_size = output_tile_size,
            .num_entries = tiles_per_block,
            .data_format_metadata = config.output_format,
        });
    }

    // out: output shard per core
    spec.dataflow_buffers.push_back(DataflowBufferSpec{
        .unique_id = hwc::OUT,
        .entry_size = config.output_shard_width * config.output_element_size_bytes,
        .num_entries = config.output_shard_height,
        .data_format_metadata = config.output_format,
        .borrowed_from = hwc::OUTPUT,
    });
}

uint32_t compute_alignment_requirement_in_elements(tt::tt_metal::DataType output_dtype, uint32_t l1_alignment_bytes) {
    const uint32_t element_size_bytes = tt::datum_size(tt::tt_metal::datatype_to_dataformat_converter(output_dtype));
    return l1_alignment_bytes / element_size_bytes;
}

}  // namespace ttnn::experimental::prim::qsr

namespace ttnn::experimental::prim::qsr {

ttnn::device_operation::ProgramArtifacts ConvertToHWCProgramFactory::create_program_artifacts(
    const ConvertToHwcParams& /*operation_attributes*/,
    const ConvertToHwcInputs& tensor_args,
    Tensor& tensor_return_value) {
    using namespace tt::tt_metal;

    const auto& a = tensor_args.input;
    auto& output = tensor_return_value;
    TT_FATAL(output.is_allocated(), "Output buffer must be allocated on device");

    // Create configuration from input tensors
    auto config = ConvertToHwcConfig::create_from_tensors(a, output);
    config.validate();

    // Select input cores based on source memory (DRAM vs L1)
    const auto& in_cores = config.is_input_in_dram ? config.dram_input_cores : config.l1_input_cores;

    // Effective HW for gather transfers (padded capacity per input core)
    uint32_t effective_hw_for_gather = calculate_effective_hw_for_sharding(
        config.hw_total, config.batch_size, config.l1_input_shard_width, static_cast<uint32_t>(in_cores.size()));

    // Use smaller block size to reduce L1 consumption
    // Find a block size that evenly divides gather_l1_output_shard_width
    // This reduces the in_batch buffer size significantly
    const auto block_width = select_block_size(config.gather_l1_output_shard_width);

    ProgramSpec spec{.name = "convert_to_hwc"};
    spec.tensor_parameters.push_back(TensorParameter{.unique_id = hwc::INPUT, .spec = a.tensor_spec()});
    spec.tensor_parameters.push_back(TensorParameter{.unique_id = hwc::OUTPUT, .spec = output.tensor_spec()});

    // Setup dataflow buffers on the output cores (where the kernels execute)
    setup_dataflow_buffers(spec, config, block_width);
    auto grouping = group_and_coalesce_transfers(config, in_cores, effective_hw_for_gather, block_width);
    const uint32_t num_blocks = grouping.num_blocks;

    // Source-address mapping for serialization:
    // - L1 input: logical core -> worker core (x,y)
    // - DRAM input: x := bank_id, y := 0
    std::function<CoreCoord(const CoreCoord&)> logical_to_addr_id;
    if (config.is_input_in_dram) {
        std::map<std::pair<int, int>, uint32_t> bank_id_by_core;
        for (const auto& c : config.dram_input_cores) {
            auto bank_ids = a.device()->allocator()->get_bank_ids_from_logical_core(config.remote_buffer_type, c);
            uint32_t bank_id = bank_ids.empty() ? 0 : bank_ids[0];
            bank_id_by_core[{c.x, c.y}] = bank_id;
        }
        logical_to_addr_id = [bank_id_by_core = std::move(bank_id_by_core)](const CoreCoord& logical_core) {
            auto it = bank_id_by_core.find({logical_core.x, logical_core.y});
            uint32_t bank_id = (it == bank_id_by_core.end()) ? 0 : it->second;
            return CoreCoord(bank_id, 0);
        };
    } else {
        logical_to_addr_id = [&a](const CoreCoord& logical_core) {
            return a.device()->worker_core_from_logical_core(logical_core);
        };
    }

    // Serialize blocked transfer groups for each core
    auto per_core_serialized_transfers =
        serialize_transfers_per_core(grouping.per_core_groups, in_cores, logical_to_addr_id);

    // Compute per-core tiling/state based on the chosen block width
    const BlockTilingParams tiling = compute_block_tiling_params(config, block_width, num_blocks);

    // Ensure tiles divide evenly across blocks
    TT_FATAL(
        tiling.total_tiles_per_core % num_blocks == 0,
        "total_tiles_per_core={} must be divisible by num_blocks={}",
        tiling.total_tiles_per_core,
        num_blocks);

    // One array length for every core: shorter transfer lists are zero-padded, and the kernel walks
    // only as far as its block and group counts take it.
    uint32_t num_transfer_words = 0;
    for (const auto& transfer_args : per_core_serialized_transfers) {
        num_transfer_words = std::max(num_transfer_words, static_cast<uint32_t>(transfer_args.size()));
    }

    // Split tiles within each block between the two writers. Writer 0 also gathers the input.
    const auto make_writer = [&](const KernelSpecName& id,
                                 bool is_reader,
                                 const DFBSpecName& in_transpose,
                                 uint32_t tiles_per_block_for_writer,
                                 uint32_t initial_write_stick_offset) {
        // The resident shards (in, out) are only address sources: the writers reach them through their
        // pointers and nothing fills or drains them, so writer 0 is bound as producer and writer 1 as
        // consumer (a data-movement self-loop is Gen1-only).
        const DFBEndpointType shard_endpoint = is_reader ? DFBEndpointType::PRODUCER : DFBEndpointType::CONSUMER;
        KernelSpec writer{
            .unique_id = id,
            .source =
                "ttnn/cpp/ttnn/operations/experimental/quasar/cnn/convert_to_hwc/device/kernels/"
                "writer_convert_to_hwc.cpp",
            .dfb_bindings =
                {DFBBinding{
                     .dfb_spec_name = in_transpose,
                     .accessor_name = "in_transpose",
                     .endpoint_type = DFBEndpointType::CONSUMER},
                 DFBBinding{.dfb_spec_name = hwc::OUT, .accessor_name = "out", .endpoint_type = shard_endpoint}},
            .compile_time_args =
                {{"num_output_channels_padded", config.output_shard_width},
                 {"num_full_tiles", tiles_per_block_for_writer},
                 {"initial_l1_write_stick_offset", initial_write_stick_offset},
                 {"element_size_bytes", config.output_element_size_bytes},
                 {"input_num_blocks", num_blocks},
                 {"l1_write_output_addr_stride", tiling.output_addr_stride},
                 {"block_size_bytes", tiling.block_size_bytes}},
            // Stick-sized transfers into in_batch: its credits follow the explicit reserve/push.
            .hw_config = is_reader
                             ? ttnn::create_reader_datamovement_config(/*disable_dfb_implicit_sync_for_all=*/true)
                             : ttnn::create_writer_datamovement_config(/*disable_dfb_implicit_sync_for_all=*/true),
        };
        if (!config.is_input_in_dram) {
            writer.dfb_bindings.push_back(
                DFBBinding{.dfb_spec_name = hwc::IN, .accessor_name = "in", .endpoint_type = shard_endpoint});
        }
        if (is_reader) {
            writer.compiler_options.defines.emplace("IS_READER", "1");
            writer.dfb_bindings.push_back(DFBBinding{
                .dfb_spec_name = hwc::IN_BATCH,
                .accessor_name = "in_batch",
                .endpoint_type = DFBEndpointType::PRODUCER});
            writer.compile_time_args.emplace("input_block_size_sticks_per_core", config.gather_l1_output_shard_height);
            writer.runtime_arg_schema.runtime_array_args.push_back(
                ArrayArgDecl{.name = "transfers", .size = num_transfer_words});
            if (config.is_input_in_dram) {
                writer.compiler_options.defines.emplace("INPUT_IN_DRAM", "1");
                writer.tensor_bindings.push_back(
                    TensorBinding{.tensor_parameter_name = hwc::INPUT, .accessor_name = "input"});
            }
        }
        return writer;
    };
    spec.kernels.push_back(make_writer(
        hwc::WRITER_0,
        /*is_reader=*/true,
        hwc::IN_TRANSPOSE_0,
        tiling.tiles_per_block_writer0,
        /*initial_write_stick_offset=*/0));
    spec.kernels.push_back(make_writer(
        hwc::WRITER_1,
        /*is_reader=*/false,
        hwc::IN_TRANSPOSE_1,
        tiling.tiles_per_block_writer1,
        /*initial_write_stick_offset=*/tt::constants::TILE_WIDTH));

    spec.kernels.push_back(KernelSpec{
        .unique_id = hwc::COMPUTE,
        .source = "ttnn/cpp/ttnn/operations/experimental/quasar/cnn/convert_to_hwc/device/kernels/convert_to_hwc.cpp",
        // A ComputeConfigDescriptor with no opt_level builds at O3, while a KernelSpec defaults to O2.
        .compiler_options = {.opt_level = KernelBuildOptLevel::O3},
        .dfb_bindings =
            {DFBBinding{
                 .dfb_spec_name = hwc::IN_BATCH,
                 .accessor_name = "in_batch",
                 .endpoint_type = DFBEndpointType::CONSUMER},
             DFBBinding{
                 .dfb_spec_name = hwc::IN_TILED,
                 .accessor_name = "tiled_in",
                 .endpoint_type = DFBEndpointType::PRODUCER},
             DFBBinding{
                 .dfb_spec_name = hwc::IN_TILED,
                 .accessor_name = "tiled_in",
                 .endpoint_type = DFBEndpointType::CONSUMER},
             DFBBinding{
                 .dfb_spec_name = hwc::IN_TRANSPOSE_0,
                 .accessor_name = "transpose_in0",
                 .endpoint_type = DFBEndpointType::PRODUCER},
             DFBBinding{
                 .dfb_spec_name = hwc::IN_TRANSPOSE_1,
                 .accessor_name = "transpose_in1",
                 .endpoint_type = DFBEndpointType::PRODUCER}},
        .compile_time_args =
            {{"total_tiles_per_block", tiling.total_tiles_per_block},
             {"total_sticks_per_block", config.gather_l1_output_shard_height},
             {"total_num_blocks", num_blocks}},
        .hw_config =
            ComputeHardwareConfig{
                .fpu_math_fidelity = MathFidelity::HiFi4,
                .sfpu_precision_mode = Precision::Precise,
                .enable_32_bit_dest = false,
                .double_buffer_dest = true,
            },
    });

    spec.work_units.push_back(WorkUnitSpec{
        .name = "convert_to_hwc",
        .kernels = {hwc::WRITER_0, hwc::WRITER_1, hwc::COMPUTE},
        .target_nodes = config.output_core_grid,
    });

    // Per-core transfer lists depend only on the hashed tensor specs and the device, so they stay
    // valid on a cache hit; the input and output addresses come from the tensor arguments.
    KernelRunArgs writer_run_args{.kernel = hwc::WRITER_0};
    for (uint32_t core_idx = 0; core_idx < config.output_cores.size(); core_idx++) {
        std::vector<uint32_t>& transfers = per_core_serialized_transfers.at(core_idx);
        transfers.resize(num_transfer_words, 0u);
        writer_run_args.runtime_array_arg_values["transfers"][config.output_cores[core_idx]] = transfers;
    }

    ProgramRunArgs run_args;
    run_args.kernel_run_args.push_back(std::move(writer_run_args));
    run_args.tensor_args.emplace(hwc::INPUT, a.mesh_tensor());
    run_args.tensor_args.emplace(hwc::OUTPUT, output.mesh_tensor());

    return ttnn::device_operation::ProgramArtifacts{.spec = std::move(spec), .run_params = std::move(run_args)};
}

}  // namespace ttnn::experimental::prim::qsr
