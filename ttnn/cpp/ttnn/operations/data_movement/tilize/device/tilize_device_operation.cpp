// SPDX-FileCopyrightText: © 2025 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#include "tilize_device_operation.hpp"
#include "ttnn/device_operation.hpp"
#include <tt-metalium/workload/legacy/program_descriptors.hpp>
#include "tilize_multi_core_default_program_factory.hpp"
#include "tilize_multi_core_block_program_factory.hpp"
#include "tilize_single_core_program_factory.hpp"
#include "tilize_multi_core_sharded_program_factory.hpp"
#include "tilize_multi_core_sharded_retile_program_factory.hpp"
#include "tilize_multi_core_retile_program_factory.hpp"
#include <tt-metalium/data_formats/tile_constants.hpp>
#include <tt-logger/tt-logger.hpp>
#include <tt-metalium/experimental/mesh_device_properties.hpp>
#include "ttnn/operations/core/work_split/work_split_tilize.hpp"
#include "ttnn/operations/data_movement/common/common.hpp"
#include "ttnn/tensor/tensor_ops.hpp"
#include <tt-metalium/workload/legacy/host_api.hpp>
#include <tt-metalium/experimental/tensor_layout_apis_with_custom_alignment.hpp>
using namespace tt::tt_metal;

namespace ttnn::prim {

namespace {
// A "retile" tilize takes an already-tiled input whose tile shape differs from the tile shape
// requested on the op, and re-lays it out into the requested tile shape.
bool is_retile(
    const TilizeDeviceOperation::operation_attributes_t& operation_attributes,
    const TilizeDeviceOperation::tensor_args_t& tensor_args) {
    const auto& input_tensor = tensor_args.input_tensor;
    if (input_tensor.layout() != Layout::TILE) {
        return false;
    }
    const auto& input_tile = input_tensor.tensor_spec().tile();
    const auto& output_tile = operation_attributes.tile;
    return input_tile.get_width() != output_tile.get_width() || input_tile.get_height() != output_tile.get_height();
}

// A retile with more than one outer slice (the product of the dims above the last two) whose padded height differs
// between the input and the output: each slice is padded to its own height on each side, so the rows don't line up
// as one flattened matrix. output_slice_height is the padded height the output spec gives each slice.
bool retile_changes_slice_height(const Tensor& input, uint32_t output_slice_height) {
    if (input.layout() != Layout::TILE || input.logical_shape().rank() < 2) {
        return false;
    }
    const auto& padded_shape = input.padded_shape();
    const uint64_t slice_volume = static_cast<uint64_t>(padded_shape[-2]) * padded_shape[-1];
    if (slice_volume == 0 || input.physical_volume() / slice_volume <= 1) {
        return false;
    }
    return padded_shape[-2] != output_slice_height;
}

bool can_use_sharded_optimized_factories(
    const TilizeDeviceOperation::operation_attributes_t& operation_attributes,
    const TilizeDeviceOperation::tensor_args_t& tensor_args) {
    const auto& input_tensor = tensor_args.input_tensor;

    if (input_tensor.memory_config().memory_layout() == TensorMemoryLayout::ND_SHARDED) {
        return false;
    }

    // The optimized factory aliases CBs directly to the input and output shard buffers (zero-copy).
    // CBs can only reside in L1, so any DRAM-backed input or output is always incompatible.
    if (input_tensor.memory_config().buffer_type() != BufferType::L1) {
        return false;
    }
    if (operation_attributes.output_mem_config.buffer_type() != BufferType::L1) {
        return false;
    }

    auto memory_layout = input_tensor.memory_config().memory_layout();
    if (memory_layout != TensorMemoryLayout::HEIGHT_SHARDED && memory_layout != TensorMemoryLayout::WIDTH_SHARDED &&
        memory_layout != TensorMemoryLayout::BLOCK_SHARDED) {
        return false;
    }

    if (input_tensor.layout() == Layout::ROW_MAJOR && operation_attributes.tile.get_height() < tt::constants::TILE_HEIGHT) {
        return false;
    }

    if (memory_layout == TensorMemoryLayout::WIDTH_SHARDED) {
        if (operation_attributes.output_mem_config.memory_layout() == TensorMemoryLayout::ND_SHARDED ||
            operation_attributes.output_mem_config.memory_layout() == TensorMemoryLayout::INTERLEAVED) {
            return false;
        }
        const uint32_t tile_width = operation_attributes.tile.get_width();
        const uint32_t tile_height = operation_attributes.tile.get_height();
        if (operation_attributes.output_mem_config.shard_spec().value().shape[1] % tile_width != 0) {
            return false;
        }
        if (operation_attributes.output_mem_config.shard_spec().value().shape[0] % tile_height != 0) {
            return false;
        }
    }

    // HEIGHT_SHARDED supports both same-layout sharded output and INTERLEAVED L1 output.
    // The INTERLEAVED output path uses a contiguous tile-start-id assignment, which is only
    // correct for ROW_MAJOR shard orientation (shards are ordered row-wise matching the output).
    if (memory_layout == TensorMemoryLayout::HEIGHT_SHARDED) {
        const auto& shard = input_tensor.shard_spec().value();
        const uint32_t tile_width = operation_attributes.tile.get_width();
        const uint32_t tile_height = operation_attributes.tile.get_height();
        if (shard.shape[0] % tile_height != 0 || shard.shape[1] % tile_width != 0) {
            return false;  // Non-tile-aligned shard: num_tiles_per_shard would silently truncate.
        }
        const auto out_layout = operation_attributes.output_mem_config.memory_layout();
        if (out_layout == TensorMemoryLayout::INTERLEAVED) {
            if (shard.orientation != ShardOrientation::ROW_MAJOR) {
                return false;
            }
            // Every core tilizes and writes a full shard, so the shards must cover the input height
            // exactly. A partial last shard (or idle grid cores) would write tiles past the end of the
            // interleaved output. The retile factory clamps its writes itself.
            const auto physical_height = input_tensor.physical_volume() / input_tensor.padded_shape()[-1];
            if (!is_retile(operation_attributes, tensor_args) &&
                physical_height != static_cast<uint64_t>(shard.shape[0]) * shard.grid.num_cores()) {
                return false;
            }
        } else if (out_layout != TensorMemoryLayout::HEIGHT_SHARDED) {
            return false;  // Only same-layout or L1 INTERLEAVED output supported for HEIGHT_SHARDED.
        }
    }

    if (memory_layout == TensorMemoryLayout::WIDTH_SHARDED || memory_layout == TensorMemoryLayout::BLOCK_SHARDED) {
        // WIDTH_SHARDED and BLOCK_SHARDED only support same-layout sharded output.
        if (operation_attributes.output_mem_config.memory_layout() != memory_layout) {
            return false;
        }
    }

    if (memory_layout == TensorMemoryLayout::BLOCK_SHARDED) {
        const auto& out_shard = operation_attributes.output_mem_config.shard_spec().value();
        const uint32_t tile_width = operation_attributes.tile.get_width();
        const uint32_t tile_height = operation_attributes.tile.get_height();
        if (out_shard.shape[0] % tile_height != 0 || out_shard.shape[1] % tile_width != 0) {
            return false;
        }
    }

    if (operation_attributes.sub_core_grids.has_value()) {
        return false;  // Sharded tilize does not support sub core grid specification
    }

    // The sharded factory places kernels on every core in the shard grid.
    // If the grid extends beyond the compute grid (e.g. includes dispatch cores),
    // kernel placement will fail.  Fall back to the default factory which
    // distributes work across the compute grid and accesses shards via NoC.
    auto* device = input_tensor.device();
    auto grid_size = device->compute_with_storage_grid_size();
    CoreRangeSet compute_grid(CoreRange({0, 0}, {grid_size.x - 1, grid_size.y - 1}));
    const auto& shard_grid = input_tensor.shard_spec().value().grid;
    if (!compute_grid.contains(shard_grid)) {
        log_debug(
            tt::LogOp,
            "ttnn::tilize: Shard grid {} extends beyond compute grid {}x{}, falling back to default factory",
            shard_grid.str(),
            grid_size.x,
            grid_size.y);
        return false;
    }
    if (operation_attributes.output_mem_config.memory_layout() == tt::tt_metal::TensorMemoryLayout::ND_SHARDED) {
        return false;  // ND_SHARDED output should take the default factory.
    }
    return true;
}

// The legacy sharded optimized factory writes a sharded output with the input's shard spec and padded shape.
bool output_keeps_input_padded_shape(
    const TilizeDeviceOperation::operation_attributes_t& operation_attributes,
    const TilizeDeviceOperation::tensor_args_t& tensor_args) {
    const auto output_layout = operation_attributes.output_mem_config.memory_layout();
    return output_layout != TensorMemoryLayout::INTERLEAVED && output_layout != TensorMemoryLayout::ND_SHARDED &&
           can_use_sharded_optimized_factories(operation_attributes, tensor_args);
}
}  // namespace

constexpr uint32_t WIDE_ROW_TILE_THRESHOLD = 32;
constexpr uint32_t BH_MIN_BLOCK_ROW_BYTES = 1024;
constexpr uint32_t BH_IDLE_GRID_DIVISOR = 4;

void TilizeDeviceOperation::validate_on_program_cache_miss(
    const TilizeDeviceOperation::operation_attributes_t& operation_attributes,
    const TilizeDeviceOperation::tensor_args_t& tensor_args) {
    const auto& input_tensor_a = tensor_args.input_tensor;
    TT_FATAL(input_tensor_a.storage_type() == StorageType::DEVICE, "Operands to tilize need to be on device!");
    TT_FATAL(input_tensor_a.is_allocated(), "Operands to tilize need to be allocated in buffers on device!");
    TT_FATAL(
        !operation_attributes.sub_core_grids.has_value() || operation_attributes.sub_core_grids->num_cores() > 0,
        "sub_core_grids must contain at least one core");

    // The retile path accepts an already-tiled input as long as its tile shape differs from the
    // requested output tile shape. All other paths require row-major input.
    const bool retile = is_retile(operation_attributes, tensor_args);
    if (retile) {
        TT_FATAL(input_tensor_a.layout() == Layout::TILE, "Retile tilize (changing tile shape) requires a tiled input");
        // The sharded retile works shard by shard on one flattened matrix and can't move rows across slices; the
        // interleaved retile splits its work per slice.
        // The padded height compute_output_specs gives each slice: the input's padded height or the logical height,
        // rounded up to the output tile.
        const uint32_t output_slice_height = tt::round_up(
            output_keeps_input_padded_shape(operation_attributes, tensor_args) ? input_tensor_a.padded_shape()[-2]
                                                                               : input_tensor_a.logical_shape()[-2],
            operation_attributes.tile.get_height());
        TT_FATAL(
            !(input_tensor_a.is_sharded() && retile_changes_slice_height(input_tensor_a, output_slice_height)),
            "Retile of a sharded tensor with more than one outer slice needs a height ({}) that pads to the same "
            "height for the input tile ({}) and the output tile ({}); retile it from interleaved memory instead",
            input_tensor_a.logical_shape()[-2],
            input_tensor_a.tensor_spec().tile().get_height(),
            operation_attributes.tile.get_height());
    } else {
        TT_FATAL(input_tensor_a.layout() == Layout::ROW_MAJOR, "Can only tilize row major data");
    }

    const uint32_t tile_width = operation_attributes.tile.get_width();
    const uint32_t tile_height = operation_attributes.tile.get_height();

    // Tiny-tile support: the output tile height may be smaller than the standard 32, but the width
    // must remain 32 (non-32 widths are not supported by the tilize kernels).
    TT_FATAL(
        tile_width == tt::constants::TILE_WIDTH,
        "tilize requires tile width {}, got {}",
        tt::constants::TILE_WIDTH,
        tile_width);

    // Blocked (exponent-shared) formats pack a full 32-row tile; a tiny tile height would split a
    // block across faces incorrectly, so reject that combination.
    if (tile_height < tt::constants::TILE_HEIGHT) {
        const DataType out_dt = operation_attributes.output_dtype;
        TT_FATAL(
            out_dt != DataType::BFLOAT8_B && out_dt != DataType::BFLOAT4_B,
            "Tiny tile heights are not supported for blocked data types like BFLOAT8_B or BFLOAT4_B");
        // An MX tile (Quasar) shares one exponent per 32-element block of a full 32x32 tile, so it has the same limit.
        TT_FATAL(
            !tt::tt_metal::is_mx(out_dt),
            "tilize: tiny tile heights ({} rows) are not supported for an MX output ({}): an MX tile is 32x32",
            tile_height,
            out_dt);
    }

    // The sharded factories address a shard as a run of tiles of the format's tile size. An MX tile (Quasar) is 32 B
    // of block exponents plus the elements, which is not a multiple of every buffer alignment, so a shard whose pages
    // are padded up to the alignment would be read back at the wrong offsets. Reject that instead of writing it.
    if (tt::tt_metal::is_mx(operation_attributes.output_dtype) && operation_attributes.output_mem_config.is_sharded()) {
        const uint32_t mx_tile_size =
            tt::tile_size(tt::tt_metal::datatype_to_dataformat_converter(operation_attributes.output_dtype));
        const uint32_t alignment =
            input_tensor_a.device()->allocator()->get_alignment(operation_attributes.output_mem_config.buffer_type());
        TT_FATAL(
            mx_tile_size % alignment == 0,
            "tilize: a sharded MX output ({}) is not supported in this buffer type: the {} B tile is not a multiple of "
            "the {} B buffer alignment. Use an interleaved or L1 sharded output.",
            operation_attributes.output_dtype,
            mx_tile_size,
            alignment);
    }

    TT_FATAL(
        input_tensor_a.padded_shape()[-1] % tile_width == 0,
        "Input tensor width ({}) must be divisible by tile width ({})",
        input_tensor_a.padded_shape()[-1],
        tile_width);
    TT_FATAL(
        retile || input_tensor_a.padded_shape()[-2] % tile_height == 0,
        "Input tensor height ({}) must be divisible by tile height ({})",
        input_tensor_a.padded_shape()[-2],
        tile_height);

    auto width = input_tensor_a.padded_shape()[-1];
    uint32_t stick_s = width;
    TT_FATAL(
        input_tensor_a.dtype() == DataType::BFLOAT16 or input_tensor_a.dtype() == DataType::FLOAT32 or
            input_tensor_a.dtype() == DataType::UINT32 or input_tensor_a.dtype() == DataType::INT32 or
            input_tensor_a.dtype() == DataType::UINT16 or input_tensor_a.dtype() == DataType::UINT8 or
            input_tensor_a.dtype() == DataType::FP8_E4M3,
        "data type must be bfloat16, float32, uint32, int32, uint16, uint8, or fp8_e4m3");
    // Quasar tilizes FLOAT32 and INT32 straight into DEST, a path that handles 32x32 tiles only.
    // A retile always has a non-32x32 tile on one side.
    TT_FATAL(
        !(input_tensor_a.device()->arch() == tt::ARCH::QUASAR &&
          (input_tensor_a.dtype() == DataType::FLOAT32 || input_tensor_a.dtype() == DataType::INT32) &&
          (retile || tile_height < tt::constants::TILE_HEIGHT)),
        "{} tilize into tiny tiles ({} rows) or retile is not supported on Quasar",
        input_tensor_a.dtype(),
        tile_height);
    // Quasar's packer cannot convert Int32 in DEST to a float format.
    TT_FATAL(
        !(input_tensor_a.device()->arch() == tt::ARCH::QUASAR && input_tensor_a.dtype() == DataType::INT32 &&
          operation_attributes.output_dtype != DataType::INT32),
        "INT32 tilize to {} is not supported on Quasar; the output must be INT32",
        operation_attributes.output_dtype);
    // fp8 tile INPUT unpacks to fp32 in DEST and packs to any float TILE format. Reject non-float outputs:
    // fp8 itself is ROW_MAJOR-only, and integer outputs are meaningless for a float input.
    {
        const DataType out_dt = operation_attributes.output_dtype;
        // Valid TILE float output = a float dtype other than FP8_E4M3 (which is itself ROW_MAJOR-only).
        TT_FATAL(
            input_tensor_a.dtype() != DataType::FP8_E4M3 || (is_floating_point(out_dt) && out_dt != DataType::FP8_E4M3),
            "FP8_E4M3 input to tilize requires a float TILE output (FLOAT32, BFLOAT16, BFLOAT8_B, or BFLOAT4_B)");
        // Datacopy via unpack/pack cannot convert values across int<->float or the uint16<->{int32,uint32}
        // pairs; forbid those pairs the same way FP8 is forbidden above.
        TT_FATAL(
            ttnn::operations::data_movement::is_datacopy_safe_dtype_conversion(input_tensor_a.dtype(), out_dt),
            "tilize: datacopy cannot convert {} -> {} (reinterprets bits); use ttnn.typecast.",
            input_tensor_a.dtype(),
            out_dt);
        // The Blackhole 8-bit unpack-tilize path corrupts odd rows when the block is a single column
        // tile (ct_dim == 1, i.e. one tile per row); wider outputs are correct. Reject the broken
        // narrow case for fp8 to avoid silently-wrong data (tt-llk narrow 8-bit tilize bug).
        TT_FATAL(
            input_tensor_a.dtype() != DataType::FP8_E4M3 || (width / tile_width) > 1,
            "FP8_E4M3 tilize requires more than one tile per row (padded width {} must exceed one tile of {}); "
            "the single-tile-per-row 8-bit unpack-tilize path is currently broken on this architecture",
            width,
            tile_width);
    }

    uint32_t stick_size = stick_s * input_tensor_a.element_size();  // Assuming bfloat16 dataformat

    TT_FATAL((stick_size % 2) == 0, "Stick size must be divisible by 2");

    if (input_tensor_a.memory_config().is_sharded()) {
        TT_FATAL(operation_attributes.use_multicore == true, "Multicore must be enabled for sharded input");

        const uint32_t shard_width = tilize_shard_width(input_tensor_a);
        const uint32_t page_size_bytes = input_tensor_a.mesh_buffer().page_size();
        const uint32_t alignment_requirement =
            tt::tt_metal::experimental::get_device_properties(*input_tensor_a.device()).node_local_mem_alignment();
        TT_FATAL(
            page_size_bytes == input_tensor_a.mesh_buffer().aligned_page_size(),
            "Input row-major shard width {} bytes gives page size {} bytes, which must be aligned to {} bytes L1 SRAM "
            "buffer alignment "
            "requirement",
            shard_width,
            page_size_bytes,
            alignment_requirement);  // The shard width must be an aligned size, or we will face alignment issues
                                     // when the reader tries to write to the CB.
    }
}

TilizeDeviceOperation::spec_return_value_t TilizeDeviceOperation::compute_output_specs(
    const TilizeDeviceOperation::operation_attributes_t& operation_attributes,
    const TilizeDeviceOperation::tensor_args_t& tensor_args) {
    const auto& input_tensor = tensor_args.input_tensor;
    // The legacy shard-spec override only applies when the output is also sharded (same layout).
    // For the HEIGHT_SHARDED → INTERLEAVED path the output_mem_config is respected as-is.
    if (output_keeps_input_padded_shape(operation_attributes, tensor_args)) {
        log_warning(
            tt::LogOp,
            "ttnn::tilize: Using input shard spec for output tensor because the legacy sharded optimized program "
            "factory is being used");
        auto mem_config = tt::tt_metal::MemoryConfig(
            input_tensor.memory_config().memory_layout(),
            operation_attributes.output_mem_config.buffer_type(),
            input_tensor.memory_config().shard_spec());  // If the input is using the legacy sharded optimized program
                                                         // factory, the output has the same shard spec as the input.
        return {tt::tt_metal::TensorSpec(
            input_tensor.logical_shape(),
            tt::tt_metal::experimental::tensor_layout_from_padded_shape(
                operation_attributes.output_dtype,
                PageConfig(Layout::TILE, operation_attributes.tile),
                mem_config,
                input_tensor.logical_shape(),
                input_tensor.padded_shape()))};
    }

    auto output_layout = TensorLayout(
        operation_attributes.output_dtype,
        PageConfig(Layout::TILE, operation_attributes.tile),
        operation_attributes.output_mem_config);
    return {tt::tt_metal::TensorSpec(
        input_tensor.logical_shape(),
        TensorLayout(
            operation_attributes.output_dtype,
            PageConfig(Layout::TILE, operation_attributes.tile),
            operation_attributes.output_mem_config))};
}

ttsl::hash::hash_t TilizeDeviceOperation::compute_program_hash(
    const operation_attributes_t& operation_attributes, const tensor_args_t& tensor_args) {
    // On Quasar the default multi-core program can run one or two readers depending on the L1 that is free when
    // it is built, so two calls with the same attributes and tensor specs can need different programs.
    const uint32_t reader_threads =
        tensor_args.input_tensor.device()->arch() == tt::ARCH::QUASAR &&
                std::holds_alternative<TilizeMultiCoreDefaultProgramFactory>(
                    select_program_factory(operation_attributes, tensor_args))
            ? TilizeMultiCoreDefaultProgramFactory::num_reader_threads(operation_attributes, tensor_args)
            : 1;
    return ttsl::hash::hash_objects_with_default_seed(
        ttsl::hash::type_hash<TilizeDeviceOperation>, operation_attributes, tensor_args, reader_threads);
}

TilizeDeviceOperation::program_factory_t TilizeDeviceOperation::select_program_factory(
    const TilizeDeviceOperation::operation_attributes_t& operation_attributes,
    const TilizeDeviceOperation::tensor_args_t& tensor_args) {
    const auto& input_tensor_a = tensor_args.input_tensor;

    // A tiled input whose tile shape differs from the requested tile shape is re-laid out by the
    // dedicated retile factory.
    if (is_retile(operation_attributes, tensor_args)) {
        // A sharded input can be re-tiled in place (zero-copy) when the shard geometry is
        // compatible with the optimized sharded path; otherwise fall back to the interleaved retile.
        if (input_tensor_a.memory_config().is_sharded() &&
            can_use_sharded_optimized_factories(operation_attributes, tensor_args)) {
            return ttnn::prim::TilizeMultiCoreShardedRetileProgramFactory{};
        }
        return ttnn::prim::TilizeMultiCoreRetileProgramFactory{};
    }

    // On Blackhole, UINT8 rows narrower than the 64-byte DRAM read granularity can land on a
    // misaligned DRAM page, causing the NOC to corrupt adjacent L1 data.
    // TilizeMultiCoreBlockProgramFactory uses reader_unary_pad_multicore_both_dims which has
    // an alignment-aware staging buffer (c_1) that handles this correctly.
    // Route all non-sharded UINT8 inputs on Blackhole here regardless of use_multicore;
    // the combination was broken before this fix so overriding the single-core hint is safe.
    if (input_tensor_a.device()->arch() == tt::ARCH::BLACKHOLE && input_tensor_a.dtype() == DataType::UINT8 &&
        !input_tensor_a.memory_config().is_sharded()) {
        return ttnn::prim::TilizeMultiCoreBlockProgramFactory{};
    }

    // The single-core factory reads one full-width stick from a single page, which is only correct
    // when a logical row lives in one page: interleaved input, or a sharded input whose shard is as
    // wide as the row. A sharded input whose row spans several shards (WIDTH or BLOCK sharded, or
    // ND sharded with narrow shards) must use the sharded-aware multi-core factory even when the
    // caller asks for one core.
    bool row_spans_shards = false;
    if (input_tensor_a.memory_config().is_sharded()) {
        const uint32_t logical_width = input_tensor_a.logical_shape()[-1];
        const uint32_t shard_width = tilize_shard_width(input_tensor_a);
        row_spans_shards = shard_width < logical_width;
    }
    bool use_single_core = !row_spans_shards &&
                           ((operation_attributes.use_low_perf) || (!operation_attributes.use_multicore) ||
                            (operation_attributes.sub_core_grids.has_value() &&
                             (operation_attributes.sub_core_grids.value().num_cores() < 2)));
    if (use_single_core) {
        return ttnn::prim::TilizeSingleCoreProgramFactory{};
    }

    if (input_tensor_a.memory_config().is_sharded()) {
        if (can_use_sharded_optimized_factories(operation_attributes, tensor_args)) {
            return ttnn::prim::TilizeMultiCoreShardedProgramFactory{};
        }
        return ttnn::prim::TilizeMultiCoreDefaultProgramFactory{};
    }
    if (!operation_attributes.enough_space_height) {
        return ttnn::prim::TilizeMultiCoreBlockProgramFactory{};
    }
    auto sub_core_grids = operation_attributes.sub_core_grids;

    const uint32_t tile_width = operation_attributes.tile.get_width();
    const uint32_t tile_height = operation_attributes.tile.get_height();
    const uint32_t tile_hw = operation_attributes.tile.get_tile_hw();

    uint32_t num_tiles_per_row = input_tensor_a.padded_shape()[-1] / tile_width;

    uint32_t num_tiles_per_col = input_tensor_a.padded_shape()[-2] / tile_height;

    int32_t ntiles = input_tensor_a.physical_volume() / tile_hw;
    uint32_t ntiles_per_block = input_tensor_a.padded_shape()[-1] / tile_width;
    uint32_t nblocks = std::ceil(static_cast<float>(ntiles) / ntiles_per_block);

    auto* device = input_tensor_a.device();
    auto grid_size = device->compute_with_storage_grid_size();
    CoreRange default_cores({0, 0}, {grid_size.x - 1, grid_size.y - 1});
    CoreRangeSet default_grid(default_cores);
    CoreRangeSet available_grid = sub_core_grids.has_value() ? sub_core_grids.value() : default_grid;

    size_t grid_area = available_grid.num_cores();
    auto [ncores, nblocks_per_core] = compute_ncores(grid_area, nblocks);
    constexpr uint32_t threshold_row_block = WIDE_ROW_TILE_THRESHOLD;
    if (num_tiles_per_row > threshold_row_block &&
        (num_tiles_per_col > threshold_row_block || num_tiles_per_row > num_tiles_per_col)) {
        uint32_t num_blocks_block =
            (input_tensor_a.padded_shape()[-1] * input_tensor_a.padded_shape()[-2]) / (tile_height * tile_width);
        auto ncores_wh = compute_ncores_wh(grid_area, num_blocks_block, num_tiles_per_row, num_tiles_per_col);
        // On Blackhole the block factory is slower than the default one when its per-core row
        // segments are shorter than 1 KB, unless the default factory would use under a quarter of the grid.
        const uint32_t block_row_bytes = ncores_wh.single_block_size * tile_width * input_tensor_a.element_size();
        const bool short_segments = device->arch() == tt::ARCH::BLACKHOLE && block_row_bytes < BH_MIN_BLOCK_ROW_BYTES;
        if (ncores < ncores_wh.ncores && (ncores < grid_area / BH_IDLE_GRID_DIVISOR || !short_segments)) {
            return ttnn::prim::TilizeMultiCoreBlockProgramFactory{};
        }
    }
    return ttnn::prim::TilizeMultiCoreDefaultProgramFactory{};
}

TilizeDeviceOperation::tensor_return_value_t TilizeDeviceOperation::create_output_tensors(
    const TilizeDeviceOperation::operation_attributes_t& args,
    const TilizeDeviceOperation::tensor_args_t& tensor_args) {
    return create_device_tensor(compute_output_specs(args, tensor_args), tensor_args.input_tensor.device());
}

ttnn::Tensor tilize(
    const Tensor& input_tensor,
    const std::optional<MemoryConfig>& output_mem_config,
    const std::optional<DataType>& output_dtype,
    bool use_multicore,
    bool enough_space_height,
    bool use_low_perf,
    const Tile& tile,
    const std::optional<CoreRangeSet>& sub_core_grids) {
    return ttnn::device_operation::launch<TilizeDeviceOperation>(
        TilizeParams{
            .output_mem_config = output_mem_config.value_or(input_tensor.memory_config()),
            // FP8_E4M3 is ROW_MAJOR-only, so it can never be the TILE output dtype. When the caller
            // doesn't request a specific output dtype, default an FP8 input to FLOAT32 (the format it
            // unpacks to in DEST) instead of echoing the illegal FP8 dtype.
            .output_dtype = output_dtype.value_or(
                input_tensor.dtype() == DataType::FP8_E4M3 ? DataType::FLOAT32 : input_tensor.dtype()),
            .use_multicore = use_multicore,
            .enough_space_height = enough_space_height,
            .use_low_perf = use_low_perf,
            .tile = tile,
            .sub_core_grids = sub_core_grids,
        },
        TilizeInputs{input_tensor, std::nullopt});
}
}  // namespace ttnn::prim
