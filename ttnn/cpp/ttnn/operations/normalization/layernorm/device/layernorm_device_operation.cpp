// SPDX-FileCopyrightText: © 2025 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#include "layernorm_device_operation.hpp"
#include "ttnn/tensor/tensor_ops.hpp"

#include "ttnn/device_operation.hpp"
#include "ttnn/tensor/tensor_utils.hpp"
#include "ttnn/operations/math.hpp"
#include "ttnn/operations/normalization/shard_spec_validation.hpp"
#include "ttnn/operations/normalization/layernorm/device/layernorm_common.hpp"
#include <tt-metalium/utils/work_split.hpp>
#include <tt-metalium/utils/math.hpp>
#include <tt-metalium/experimental/tensor_layout_apis_with_custom_alignment.hpp>
using uint32_t = std::uint32_t;
using namespace tt::tt_metal;

namespace ttnn::prim {

namespace {

// The sharded program also runs an interleaved input, split into the program config's blocks.
bool uses_sharded_program(const LayerNormParams& operation_attributes, const LayerNormInputs& tensor_args) {
    return tensor_args.input.is_sharded() ||
           std::holds_alternative<LayerNormShardedMultiCoreProgramConfig>(operation_attributes.program_config);
}

}  // namespace

LayerNormDeviceOperation::program_factory_t LayerNormDeviceOperation::select_program_factory(
    const operation_attributes_t& operation_attributes, const tensor_args_t& tensor_args) {
    if (uses_sharded_program(operation_attributes, tensor_args)) {
        return LayerNormShardedProgramFactory{};
    }
    return LayerNormMultiCoreProgramFactory{};
}

ttsl::hash::hash_t LayerNormDeviceOperation::compute_program_hash(
    const operation_attributes_t& operation_attributes, const tensor_args_t& tensor_args) {
    if (uses_sharded_program(operation_attributes, tensor_args)) {
        return ttsl::hash::hash_objects_with_default_seed(
            ttsl::hash::type_hash<LayerNormDeviceOperation>, operation_attributes, tensor_args);
    }
    const auto plan = LayerNormMultiCoreProgramFactory::select_plan(operation_attributes, tensor_args);
    return ttsl::hash::hash_objects_with_default_seed(
        ttsl::hash::type_hash<LayerNormDeviceOperation>,
        operation_attributes,
        tensor_args,
        plan.use_welford,
        plan.large_tensor,
        plan.compact_fp32_finalizer,
        plan.fused_pre_add_replay,
        plan.affine_mcast,
        plan.accumulate_squares,
        plan.pipelined_reader,
        plan.affine_chunk_tiles,
        plan.width_block_tiles,
        plan.input_tiles,
        plan.residual_tiles,
        plan.output_tiles,
        plan.centred_tiles,
        plan.squared_tiles,
        plan.gamma_tiles,
        plan.beta_tiles,
        plan.residual_value_tiles);
}

void LayerNormDeviceOperation::validate_on_program_cache_miss(
    const operation_attributes_t& operation_attributes, const tensor_args_t& tensor_args) {
    const auto& a = tensor_args.input;
    const auto& b = tensor_args.residual_input_tensor;
    const auto& gamma = tensor_args.weight;
    const auto& beta = tensor_args.bias;
    const auto& stats = tensor_args.stats;
    const uint32_t tile_height = a.tensor_spec().tile().get_height();
    const uint32_t tile_width = a.tensor_spec().tile().get_width();
    TT_FATAL(
        a.layout() == Layout::TILE || (a.layout() == Layout::ROW_MAJOR && !a.is_sharded()),
        "Input tensor must have TILE layout (ROW_MAJOR is only supported for non-sharded tensors), got: {}",
        a.layout());
    if (a.layout() == Layout::TILE) {
        TT_FATAL(
            tile_height == tt::constants::TILE_HEIGHT && tile_width == tt::constants::TILE_WIDTH,
            "LayerNorm TILE input requires tile shape {}x{}, got: {}x{}",
            tt::constants::TILE_HEIGHT,
            tt::constants::TILE_WIDTH,
            tile_height,
            tile_width);
    }
    TT_FATAL(
        !(a.layout() == Layout::ROW_MAJOR && a.is_sharded()), "ROW_MAJOR input is not supported with sharded tensors");
    if (a.layout() == Layout::ROW_MAJOR) {
        TT_FATAL(
            a.logical_shape()[-1] % tile_width == 0,
            "ROW_MAJOR input requires W ({}) to be a multiple of tile width ({})",
            a.logical_shape()[-1],
            tile_width);
    }
    // MX (Quasar): the unpacker expands MX tiles to Float16_b and every intermediate ring is Float16_b / Float32,
    // so the kernels see MX only at the input and (for an MX output dtype) at the pack.
    TT_FATAL(
        a.dtype() == DataType::FLOAT32 or a.dtype() == DataType::BFLOAT16 or a.dtype() == DataType::BFLOAT8_B or
            is_mx(a.dtype()),
        "Input tensor must be FLOAT32, BFLOAT16, BFLOAT8_B or an MX format, got: {}",
        a.dtype());
    if (operation_attributes.dtype.has_value() && *operation_attributes.dtype != a.dtype()) {
        const auto out_dtype = *operation_attributes.dtype;
        TT_FATAL(
            out_dtype == DataType::FLOAT32 or out_dtype == DataType::BFLOAT16 or out_dtype == DataType::BFLOAT8_B or
                is_mx(out_dtype),
            "Output dtype must be FLOAT32, BFLOAT16, BFLOAT8_B or an MX format, got: {}",
            out_dtype);
        TT_FATAL(
            a.layout() == Layout::TILE,
            "An output dtype other than the input's ({}) needs a TILE input, got {} with dtype {}",
            a.dtype(),
            a.layout(),
            out_dtype);
        const auto* sharded = std::get_if<LayerNormShardedMultiCoreProgramConfig>(&operation_attributes.program_config);
        // Distributed stages keep their existing (sharded) dtype handling.
        TT_FATAL(
            operation_attributes.distributed_norm_stage != DistributedLayerNormStage::NOT_DISTRIBUTED ||
                sharded == nullptr || !sharded->inplace,
            "An inplace layernorm keeps the input dtype ({}); got output dtype {}",
            a.dtype(),
            out_dtype);
    }
    TT_FATAL(a.storage_type() == StorageType::DEVICE, "Operands to layernorm need to be on device!");
    TT_FATAL(a.is_allocated(), "Operands to layernorm need to be allocated in buffers on device!");

    if (b.has_value()) {
        TT_FATAL(
            b.value().layout() == Layout::TILE, "Residual tensor must have TILE layout, got: {}", b.value().layout());
        const auto residual_tile = b.value().tensor_spec().tile();
        TT_FATAL(
            residual_tile == a.tensor_spec().tile(),
            "Input and residual tile shapes must match, got input: {}x{} vs residual: {}x{}",
            tile_height,
            tile_width,
            residual_tile.get_height(),
            residual_tile.get_width());
        TT_FATAL(
            a.logical_shape() == b.value().logical_shape() && a.padded_shape() == b.value().padded_shape(),
            "Input and residual logical and padded shapes must match, got input: logical={} padded={} vs residual: "
            "logical={} padded={}",
            a.logical_shape(),
            a.padded_shape(),
            b.value().logical_shape(),
            b.value().padded_shape());
        TT_FATAL(b.value().is_allocated(), "Operands to layernorm need to be allocated in buffers on device!");
        TT_FATAL(a.device() == b.value().device(), "Input and residual tensors must be on same device");
    }

    if (gamma.has_value()) {
        if (gamma.value().layout() == Layout::TILE) {
            const auto gamma_tile = gamma.value().tensor_spec().tile();
            TT_FATAL(
                gamma_tile == a.tensor_spec().tile(),
                "Input and gamma tile shapes must match, got input: {}x{} vs gamma: {}x{}",
                tile_height,
                tile_width,
                gamma_tile.get_height(),
                gamma_tile.get_width());
            TT_FATAL(
                a.padded_shape()[-1] == gamma.value().padded_shape()[-1] &&
                    gamma.value().logical_shape()[-1] >= a.logical_shape()[-1],
                "Input and gamma padded widths must match and gamma logical width must be >= input logical width "
                "(otherwise valid input columns would be multiplied by gamma padding). Got input: logical[-1]={} "
                "padded[-1]={} vs gamma: logical[-1]={} padded[-1]={}",
                a.logical_shape()[-1],
                a.padded_shape()[-1],
                gamma.value().logical_shape()[-1],
                gamma.value().padded_shape()[-1]);
            TT_FATAL(gamma.value().is_allocated(), "Operands to layernorm need to be allocated in buffers on device!");
            TT_FATAL(a.device() == gamma.value().device(), "Input and gamma tensors must be on same device");
            TT_FATAL(
                gamma.value().padded_shape()[-2] == tile_height,
                "Gamma tensor height must equal tile height ({}), got: {}",
                tile_height,
                gamma.value().padded_shape()[-2]);
        } else {
            TT_FATAL(
                gamma.value().layout() == Layout::ROW_MAJOR,
                "Gamma tensor must have ROW_MAJOR layout, got: {}",
                gamma.value().layout());
            TT_FATAL(
                (gamma.value().padded_shape()[-1] == tile_width &&
                 gamma.value().physical_volume() / tile_width == a.padded_shape()[-1] / tile_width),
                "Gamma's last padded dim needs to equal tile width and gamma's volume needs to align with last padded "
                "dim of input. Error with gamma.value().padded_shape(): {}, tile_width: {}, "
                "gamma.value().physical_volume(): {}, "
                "a.padded_shape(): {}",
                gamma.value().padded_shape(),
                tile_width,
                gamma.value().physical_volume(),
                a.padded_shape());
            TT_FATAL(gamma.value().is_allocated(), "Operands to layernorm need to be allocated in buffers on device!");
            TT_FATAL(a.device() == gamma.value().device(), "Input and gamma tensors must be on same device");
            TT_FATAL(
                gamma.value().dtype() == DataType::FLOAT32 or gamma.value().dtype() == DataType::BFLOAT16,
                "Gamma tensor must be FLOAT32 or BFLOAT16, got: {}",
                gamma.value().dtype());
        }
        if (beta.has_value()) {
            TT_FATAL(gamma.value().layout() == beta.value().layout(), "Gamma and beta must have the same layout!");
        }
    }

    if (beta.has_value()) {
        if (beta.value().layout() == Layout::TILE) {
            const auto beta_tile = beta.value().tensor_spec().tile();
            TT_FATAL(
                beta_tile == a.tensor_spec().tile(),
                "Input and beta tile shapes must match, got input: {}x{} vs beta: {}x{}",
                tile_height,
                tile_width,
                beta_tile.get_height(),
                beta_tile.get_width());
            TT_FATAL(
                a.padded_shape()[-1] == beta.value().padded_shape()[-1] &&
                    beta.value().logical_shape()[-1] >= a.logical_shape()[-1],
                "Input and beta padded widths must match and beta logical width must be >= input logical width "
                "(otherwise valid input columns would be offset by beta padding). Got input: logical[-1]={} "
                "padded[-1]={} vs beta: logical[-1]={} padded[-1]={}",
                a.logical_shape()[-1],
                a.padded_shape()[-1],
                beta.value().logical_shape()[-1],
                beta.value().padded_shape()[-1]);
            TT_FATAL(beta.value().is_allocated(), "Operands to layernorm need to be allocated in buffers on device!");
            TT_FATAL(a.device() == beta.value().device(), "Input and beta tensors must be on same device");
            TT_FATAL(
                beta.value().padded_shape()[-2] == tile_height,
                "Beta tensor height must equal tile height ({}), got: {}",
                tile_height,
                beta.value().padded_shape()[-2]);
        } else {
            TT_FATAL(
                beta.value().layout() == Layout::ROW_MAJOR,
                "Beta tensor must have ROW_MAJOR layout, got: {}",
                beta.value().layout());
            TT_FATAL(
                (beta.value().padded_shape()[-1] == tile_width &&
                 beta.value().physical_volume() / tile_width == a.padded_shape()[-1] / tile_width),
                "Beta tensor dimensions must align with input tensor. Got beta padded shape: {}, physical volume: {}, "
                "input padded shape: {}, tile_width: {}",
                beta.value().padded_shape()[-1],
                beta.value().physical_volume(),
                a.padded_shape()[-1],
                tile_width);
            TT_FATAL(beta.value().is_allocated(), "Operands to layernorm need to be allocated in buffers on device!");
            TT_FATAL(a.device() == beta.value().device(), "Input and beta tensors must be on same device");
            TT_FATAL(
                beta.value().dtype() == DataType::FLOAT32 or beta.value().dtype() == DataType::BFLOAT16,
                "Beta tensor must be FLOAT32 or BFLOAT16, got: {}",
                beta.value().dtype());
        }
    }
    if (a.is_sharded()) {
        // TODO: Add support for this (should be similar to interleaved)
        TT_FATAL(
            a.memory_config().memory_layout() != TensorMemoryLayout::HEIGHT_SHARDED,
            "Height sharded inputs are not supported.");
        TT_FATAL(
            operation_attributes.output_mem_config.is_sharded() &&
                operation_attributes.output_mem_config.memory_layout() != TensorMemoryLayout::HEIGHT_SHARDED,
            "Sharded inputs require sharded outputs.");
        if (b.has_value()) {
            TT_FATAL(b.value().is_sharded(), "residual tensor b should be sharded if input a is sharded");
            TT_FATAL(b.value().shard_spec() == a.shard_spec(), "Both a and b should have the same shard spec");
            TT_FATAL(b.value().memory_config() == a.memory_config(), "Both a and b should have the same memory config");
        }
        const auto shard_spec = a.shard_spec().value();
        // The width-block count is derived from this grid and used as a divisor when reducing over the
        // logical width, so the grid must own at least one core.
        TT_FATAL(shard_spec.grid.num_cores() >= 1, "Sharded layernorm requires a non-empty shard grid");
        const auto bbox = shard_spec.grid.bounding_box();
        const CoreCoord bbox_grid_size = {
            bbox.end_coord.x - bbox.start_coord.x + 1, bbox.end_coord.y - bbox.start_coord.y + 1};
        uint32_t bbox_num_cores = bbox_grid_size.x * bbox_grid_size.y;
        if (shard_spec.grid.num_cores() != bbox_num_cores) {
            const uint32_t M = a.physical_volume() / a.padded_shape()[-1];
            const auto& sharded_pc =
                std::get<LayerNormShardedMultiCoreProgramConfig>(operation_attributes.program_config);
            TT_FATAL(
                M == sharded_pc.block_h * tile_height,
                "Sharded layernorm supports a non-rectangular core grid only when the whole height fits on "
                "one core (M == block_h), got M {} and block_h {} tiles.",
                M,
                sharded_pc.block_h);
            TT_FATAL(
                operation_attributes.distributed_norm_stage == DistributedLayerNormStage::NOT_DISTRIBUTED,
                "Sharded layernorm does not support a non-rectangular core grid for distributed norm.");
            const CoreRangeSet shard_order_prefix = num_cores_to_corerangeset_in_subcoregrids(
                bbox.start_coord,
                shard_spec.grid.num_cores(),
                CoreRangeSet(bbox),
                shard_spec.orientation == ShardOrientation::ROW_MAJOR);
            for (const auto& core : corerange_to_cores(shard_order_prefix)) {
                TT_FATAL(
                    shard_spec.grid.contains(core),
                    "Sharded layernorm requires a non-rectangular core grid to fill its {} x {} bounding box in "
                    "shard order, leaving the unused cores at the end. Got grid {}, which is missing core "
                    "({}, {}).",
                    bbox_grid_size.x,
                    bbox_grid_size.y,
                    shard_spec.grid.str(),
                    core.x,
                    core.y);
            }
        }

        const auto& sharded_pc = std::get<LayerNormShardedMultiCoreProgramConfig>(operation_attributes.program_config);
        // block_w is the per-core width in tiles and is used as a modulo divisor when indexing the
        // per-tile column mask, so it must be at least one tile.
        TT_FATAL(sharded_pc.block_w >= 1, "Sharded layernorm requires block_w >= 1 (per-core width in tiles)");
        ttnn::operations::normalization::detail::validate_sharded_input(a, sharded_pc.compute_with_storage_grid_size);
    } else if (
        const auto* sharded_pc =
            std::get_if<LayerNormShardedMultiCoreProgramConfig>(&operation_attributes.program_config)) {
        // An interleaved input under a sharded program config: the writer streams each core's block of the
        // (Kt / block_w) x (Mt / block_h) grid in and out by tile id. Only the plain norm takes this path.
        TT_FATAL(a.layout() == Layout::TILE, "Sharded layernorm over an interleaved input needs TILE layout");
        // The writer copies whole tiles (input, and TILE gamma/beta) into buffers with the default tile ordering.
        const auto untransposed = [](const Tensor& t) {
            return t.layout() != Layout::TILE || (!t.tensor_spec().tile().get_transpose_within_face() &&
                                                  !t.tensor_spec().tile().get_transpose_of_faces());
        };
        TT_FATAL(
            untransposed(a) && (!gamma.has_value() || untransposed(gamma.value())) &&
                (!beta.has_value() || untransposed(beta.value())),
            "Sharded layernorm over an interleaved input does not support transposed tiles");
        TT_FATAL(
            !operation_attributes.output_mem_config.is_sharded(),
            "Sharded layernorm over an interleaved input writes an interleaved output, got {}",
            operation_attributes.output_mem_config);
        TT_FATAL(!b.has_value(), "Sharded layernorm over an interleaved input does not fuse a residual add");
        TT_FATAL(
            operation_attributes.distributed_norm_stage == DistributedLayerNormStage::NOT_DISTRIBUTED,
            "Sharded layernorm over an interleaved input does not support distributed layernorm");
        TT_FATAL(!sharded_pc->use_welford, "Sharded layernorm over an interleaved input does not support Welford");
        TT_FATAL(!sharded_pc->inplace, "Sharded layernorm over an interleaved input cannot run in place");
        TT_FATAL(
            sharded_pc->subblock_w > 0 && sharded_pc->block_w % sharded_pc->subblock_w == 0,
            "block_w ({}) must be divisible by subblock_w ({})",
            sharded_pc->block_w,
            sharded_pc->subblock_w);
        const auto grid = interleaved_block_shard_spec(a, *sharded_pc).grid.bounding_box().grid_size();
        const auto device_grid = a.device()->compute_with_storage_grid_size();
        TT_FATAL(
            grid.x <= sharded_pc->compute_with_storage_grid_size.x &&
                grid.y <= sharded_pc->compute_with_storage_grid_size.y && grid.x <= device_grid.x &&
                grid.y <= device_grid.y,
            "Sharded layernorm over an interleaved input splits it into a {} x {} block grid, which must fit the "
            "program config grid {} and the device grid {}",
            grid.x,
            grid.y,
            sharded_pc->compute_with_storage_grid_size,
            device_grid);
    }
    if (operation_attributes.distributed_norm_stage == DistributedLayerNormStage::PRE_ALL_GATHER ||
        operation_attributes.distributed_norm_stage == DistributedLayerNormStage::POST_ALL_GATHER) {
        // The distributed kernels reduce a single tile row per call. More rows (a batched input, so block_h >= 2)
        // make more than one core gather the partial results, which those kernels do not handle: they hang.
        const auto rows = [](const Tensor& t) { return t.physical_volume() / t.padded_shape()[-1]; };
        TT_FATAL(
            rows(a) == tile_height,
            "Distributed layernorm only supports activations with {} rows (one tile row), got {} (padded shape {})",
            tile_height,
            rows(a),
            a.padded_shape());
        if (b.has_value()) {
            TT_FATAL(
                rows(b.value()) == tile_height,
                "Distributed layernorm only supports residual tensors with {} rows (one tile row), got {} (padded "
                "shape {})",
                tile_height,
                rows(b.value()),
                b.value().padded_shape());
        }
    }
    if (operation_attributes.distributed_norm_stage == DistributedLayerNormStage::POST_ALL_GATHER) {
        TT_FATAL(stats.has_value(), "Post all gather layernorm requires stats");
        TT_FATAL(stats.value().is_sharded(), "Stats must be sharded");
        TT_FATAL(stats.value().layout() == Layout::TILE, "Only tile layout is supported for stats");
        TT_FATAL(stats.value().dtype() == DataType::BFLOAT16, "Only bfloat16 is supported for stats");
        TT_FATAL(stats.value().storage_type() == StorageType::DEVICE, "Operands to layernorm need to be on device!");
        TT_FATAL(stats.value().is_allocated(), "Operands to layernorm need to be allocated in buffers on device!");
        if (operation_attributes.norm_type == LayerNormType::LAYERNORM) {
            TT_FATAL(
                stats.value().padded_shape()[-1] % (2 * tile_width) == 0,
                "Stats is expected to have E(x) and E(x^2) for each device stacked interleaved in the last dimension");
        } else {
            TT_FATAL(
                stats.value().padded_shape()[-1] % tile_width == 0,
                "Stats is expected to have E(x) for each device stacked in the last dimension");
        }
    }
    if (operation_attributes.fused_activation.has_value()) {
        TT_FATAL(
            operation_attributes.norm_type == LayerNormType::RMSNORM,
            "Fused activation only supported for fused rms norm + unary");
        TT_FATAL(
            operation_attributes.distributed_norm_stage == DistributedLayerNormStage::NOT_DISTRIBUTED,
            "Fused activation is not supported for distributed layernorm");
    }

    const bool use_welford = std::visit(
        [](const auto& program_config) { return program_config.use_welford; }, operation_attributes.program_config);
    if (use_welford) {
        TT_FATAL(
            a.device()->arch() != tt::ARCH::QUASAR,
            "LayerNorm with use_welford=True is not supported on Quasar; the two-pass SFPU implementation "
            "currently supports Wormhole and Blackhole only.");
        TT_FATAL(
            a.layout() == Layout::TILE,
            "LayerNorm with use_welford=True requires TILE input; the SFPU two-pass kernels do not implement "
            "ROW_MAJOR input tilization.");
        TT_FATAL(
            operation_attributes.norm_type != LayerNormType::RMSNORM,
            "Welford's algorithm is not supported for RMSNorm");
    }

    std::visit(
        [&](const auto& program_config) {
            using ProgramConfigType = std::decay_t<decltype(program_config)>;
            if constexpr (std::is_same_v<ProgramConfigType, LayerNormShardedMultiCoreProgramConfig>) {
                if (!a.is_sharded()) {
                    return;  // validated above
                }
                if (use_welford) {
                    TT_FATAL(
                        operation_attributes.distributed_norm_stage == DistributedLayerNormStage::NOT_DISTRIBUTED,
                        "Welford's algorithm is not supported for distributed layernorm");
                }
                if (program_config.inplace) {
                    TT_FATAL(
                        operation_attributes.output_mem_config.is_sharded(),
                        "Output memory config must be sharded for inplace operation");
                }
                TT_FATAL(
                    a.memory_config().buffer_type() == operation_attributes.output_mem_config.buffer_type(),
                    "Input and output buffer types must match, got input: {} vs output: {}",
                    a.memory_config().buffer_type(),
                    operation_attributes.output_mem_config.buffer_type());
                TT_FATAL(
                    a.memory_config().memory_layout() == operation_attributes.output_mem_config.memory_layout(),
                    "Input and output memory layouts must match, got input: {} vs output: {}",
                    a.memory_config().memory_layout(),
                    operation_attributes.output_mem_config.memory_layout());

                // tensor shape
                const auto& shape = a.padded_shape();
                uint32_t M = a.physical_volume() / shape[-1];
                uint32_t K = shape[-1];
                uint32_t Mt = M / tile_width;
                uint32_t Kt = K / tile_width;
                // block
                uint32_t block_h = program_config.block_h * tile_height;
                const auto shard_spec = a.shard_spec().value();
                // check dims
                // subblock_w == 0 would make the divisibility check below a modulo by zero on the host,
                // which kills the process with SIGFPE instead of raising, so it is rejected first.
                TT_FATAL(program_config.subblock_w > 0, "subblock_w must be greater than 0.");
                TT_FATAL(
                    program_config.block_w % program_config.subblock_w == 0,
                    "block_w must be divisible by subblock_w.");
                TT_FATAL(M % tile_height == 0, "M ({}) must be divisible by tile height ({})", M, tile_height);
                TT_FATAL(K % tile_width == 0, "K ({}) must be divisible by tile width ({})", K, tile_width);
                const auto bbox = shard_spec.grid.bounding_box();
                TT_FATAL(
                    bbox.end_coord.x - bbox.start_coord.x < program_config.compute_with_storage_grid_size.x &&
                        bbox.end_coord.y - bbox.start_coord.y < program_config.compute_with_storage_grid_size.y,
                    "Bounding box dimensions must be smaller than compute grid size, got bbox x: {} to {}, y: {} to {} "
                    "vs grid size x: {}, y: {}",
                    bbox.start_coord.x,
                    bbox.end_coord.x,
                    bbox.start_coord.y,
                    bbox.end_coord.y,
                    program_config.compute_with_storage_grid_size.x,
                    program_config.compute_with_storage_grid_size.y);

                bool mcast_1d = M == block_h;
                bool row_wise = shard_spec.orientation == ShardOrientation::ROW_MAJOR;
                if (mcast_1d) {
                    TT_FATAL(
                        tt::div_up(Kt, shard_spec.num_cores()) == program_config.block_w,
                        "block_w ({}) must equal to K (in tiles) / num_cores ({})",
                        program_config.block_w,
                        tt::div_up(Kt, shard_spec.num_cores()));
                    TT_FATAL(
                        Mt == program_config.block_h,
                        "block_h ({}) must equal to M (in tiles) ({})",
                        program_config.block_h,
                        Mt);
                    TT_FATAL(
                        a.memory_config().memory_layout() != TensorMemoryLayout::HEIGHT_SHARDED,
                        "Height sharded memory layout is not supported, got: {}",
                        a.memory_config().memory_layout());
                } else {
                    uint32_t num_cores_c = bbox.end_coord.x - bbox.start_coord.x + 1;
                    uint32_t num_cores_r = bbox.end_coord.y - bbox.start_coord.y + 1;
                    if (row_wise) {
                        TT_FATAL(
                            tt::div_up(Kt, num_cores_c) == program_config.block_w,
                            "block_w ({}) must equal to K (in tiles) / num_cores_c ({})",
                            program_config.block_w,
                            tt::div_up(Kt, num_cores_c));
                        TT_FATAL(
                            tt::div_up(Mt, num_cores_r) == program_config.block_h,
                            "block_h ({}) must equal ceil(Mt / num_cores_r) ({}); Mt={}, num_cores_r={}",
                            program_config.block_h,
                            tt::div_up(Mt, num_cores_r),
                            Mt,
                            num_cores_r);
                    } else {
                        TT_FATAL(
                            tt::div_up(Kt, num_cores_r) == program_config.block_w,
                            "block_w ({}) must equal to K (in tiles) / num_cores_r ({})",
                            program_config.block_w,
                            tt::div_up(Kt, num_cores_r));
                        TT_FATAL(
                            tt::div_up(Mt, num_cores_c) == program_config.block_h,
                            "block_h ({}) must equal ceil(Mt / num_cores_c) ({}); Mt={}, num_cores_c={}",
                            program_config.block_h,
                            tt::div_up(Mt, num_cores_c),
                            Mt,
                            num_cores_c);
                    }
                }
                if (b.has_value()) {
                    TT_FATAL(b.value().is_sharded(), "Residual tensor must be sharded when input is sharded");
                    TT_FATAL(
                        b.value().shard_spec() == shard_spec,
                        "Residual tensor shard spec must match input shard spec, got residual: {} vs input: {}",
                        b.value().shard_spec(),
                        shard_spec);
                }
                TT_FATAL(
                    program_config.block_h * tile_height == shard_spec.shape[0],
                    "Block height * tile_height must match shard shape[0], got {} vs {}",
                    program_config.block_h * tile_height,
                    shard_spec.shape[0]);
                TT_FATAL(
                    program_config.block_w * tile_width == shard_spec.shape[1],
                    "Block width * tile_width must match shard shape[1], got {} vs {}",
                    program_config.block_w * tile_width,
                    shard_spec.shape[1]);
                TT_FATAL(
                    program_config.block_w % program_config.subblock_w == 0,
                    "block_w must be divisible by subblock_w.");

                if (operation_attributes.distributed_norm_stage == DistributedLayerNormStage::POST_ALL_GATHER) {
                    const auto stats_shard_spec = stats.value().shard_spec().value();
                    TT_FATAL(
                        stats_shard_spec.num_cores() == 1,
                        "Stats must be sharded with num_cores = 1, got: {}",
                        stats_shard_spec.num_cores());

                    if (operation_attributes.output_mem_config.shard_spec().has_value()) {
                        const auto output_shard_spec = operation_attributes.output_mem_config.shard_spec().value();
                        TT_FATAL(
                            output_shard_spec.shape[0] == shard_spec.shape[0],
                            "Output shard spec must have the same height as input shard spec, got output: {} vs input: "
                            "{}",
                            output_shard_spec.shape[0],
                            shard_spec.shape[0]);
                    }
                }
            }
        },
        operation_attributes.program_config);
}

tt::tt_metal::TensorSpec LayerNormDeviceOperation::compute_output_specs(
    const operation_attributes_t& operation_attributes, const tensor_args_t& tensor_args) {
    const auto& input_tensor = tensor_args.input;
    auto output_shape = input_tensor.logical_shape();
    auto output_padded_shape = input_tensor.padded_shape();

    if (operation_attributes.distributed_norm_stage == DistributedLayerNormStage::PRE_ALL_GATHER) {
        const uint32_t tile_width = input_tensor.tensor_spec().tile().get_width();
        uint32_t num_tiles_w = operation_attributes.norm_type == LayerNormType::LAYERNORM ? 2 : 1;
        output_shape[3] = num_tiles_w * tile_width;
    }

    return std::visit(
        [&](const auto& program_config) -> spec_return_value_t {
            using ProgramConfigType = std::decay_t<decltype(program_config)>;
            if constexpr (std::is_same_v<ProgramConfigType, LayerNormShardedMultiCoreProgramConfig>) {
                if (operation_attributes.distributed_norm_stage == DistributedLayerNormStage::PRE_ALL_GATHER) {
                    auto shard_spec = input_tensor.shard_spec().value();
                    shard_spec.shape[1] = output_shape[3];
                    CoreCoord grid_start_core = shard_spec.grid.bounding_box().start_coord;
                    CoreRangeSet output_grid({CoreRange(grid_start_core, grid_start_core)});
                    shard_spec.grid = output_grid;
                    auto mem_config = tt::tt_metal::MemoryConfig(
                        operation_attributes.output_mem_config.memory_layout(),
                        operation_attributes.output_mem_config.buffer_type(),
                        shard_spec);
                    return tt::tt_metal::TensorSpec(
                        output_shape, TensorLayout(DataType::BFLOAT16, PageConfig(Layout::TILE), mem_config));
                }
                // POST_ALL_GATHER keeps the input's padded width even when the output shard grid is wider than the
                // tensor: that grid padding comes from the shard spec, not from the tensor's padded shape.

                if (program_config.inplace) {
                    return input_tensor.tensor_spec();
                }

                auto mem_config = operation_attributes.output_mem_config;
                if (input_tensor.is_sharded() && !mem_config.shard_spec().has_value()) {
                    mem_config = tt::tt_metal::MemoryConfig(
                        mem_config.memory_layout(), mem_config.buffer_type(), input_tensor.shard_spec());
                }

                return tt::tt_metal::TensorSpec(
                    output_shape,
                    tt::tt_metal::experimental::tensor_layout_from_padded_shape(
                        operation_attributes.dtype.value_or(input_tensor.dtype()),
                        PageConfig(Layout::TILE),
                        mem_config,
                        output_shape,
                        output_padded_shape));
            } else {
                const auto output_layout = input_tensor.layout();
                return tt::tt_metal::TensorSpec(
                    output_shape,
                    TensorLayout(
                        operation_attributes.dtype.value_or(input_tensor.dtype()),
                        PageConfig(output_layout),
                        operation_attributes.output_mem_config));
            }
        },
        operation_attributes.program_config);
}

Tensor LayerNormDeviceOperation::create_output_tensors(
    const operation_attributes_t& operation_attributes, const tensor_args_t& tensor_args) {
    return std::visit(
        [&](const auto& program_config) -> tensor_return_value_t {
            using ProgramConfigType = std::decay_t<decltype(program_config)>;
            if constexpr (std::is_same_v<ProgramConfigType, LayerNormShardedMultiCoreProgramConfig>) {
                if (operation_attributes.distributed_norm_stage != DistributedLayerNormStage::PRE_ALL_GATHER &&
                    program_config.inplace) {
                    return tensor_args.input;
                }
            }
            auto output_spec = compute_output_specs(operation_attributes, tensor_args);
            return create_device_tensor(output_spec, tensor_args.input.device());
        },
        operation_attributes.program_config);
}

Tensor layer_norm(
    const Tensor& input_tensor,
    float epsilon,
    const std::optional<const Tensor>& weight,
    const std::optional<const Tensor>& bias,
    const std::optional<const Tensor>& residual_input_tensor,
    const MemoryConfig& output_mem_config,
    const LayerNormProgramConfig& program_config,
    const DeviceComputeKernelConfig& compute_kernel_config,
    const std::optional<DataType>& dtype,
    LayerNormType norm_type,
    DistributedLayerNormStage distributed_norm_stage,
    const std::optional<const Tensor>& stats,
    const std::optional<const Tensor>& recip_tensor,
    const std::optional<operations::unary::UnaryWithParam>& fused_activation) {
    auto operation_attributes = LayerNormParams{
        .norm_type = norm_type,
        .distributed_norm_stage = distributed_norm_stage,
        .eps = epsilon,
        .output_mem_config = output_mem_config,
        .program_config = program_config,
        .compute_kernel_config = compute_kernel_config,
        .dtype = dtype,
        .fused_activation = fused_activation};
    auto tensor_args = LayerNormInputs{
        .input = input_tensor,
        .residual_input_tensor = residual_input_tensor,
        .weight = weight,
        .bias = bias,
        .stats = stats,
        .recip_tensor = recip_tensor,
    };

    return ttnn::device_operation::launch<LayerNormDeviceOperation>(operation_attributes, tensor_args);
}

}  // namespace ttnn::prim
