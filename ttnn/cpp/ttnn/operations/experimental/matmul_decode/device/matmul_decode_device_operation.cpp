// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#include "matmul_decode_device_operation.hpp"

#include "tt-metalium/utils/math.hpp"
#include "tt-metalium/data_formats/tile_constants.hpp"
#include "tt-metalium/data_formats/tile.hpp"
#include "ttnn/device_operation.hpp"
#include "ttnn/operations/matmul/device/matmul_device_operation_types.hpp"
#include "ttnn/operation.hpp"
#include "ttnn/tensor/tensor_ops.hpp"
#include "tt-metalium/utils/work_split.hpp"
#include <tt-metalium/experimental/prefetcher_pipe.hpp>
#include "ttnn/operations/ccl/ccl_common.hpp"

#include <cmath>
#include <type_traits>
#include <variant>

namespace ttnn::operations::experimental::matmul_decode {

namespace {
CoreRangeSet prefetcher_pipe_receivers(const ttnn::PrefetcherPipeList& prefetcher_pipes) {
    return tt::tt_metal::experimental::GetPrefetcherPipeReceiverCores(ttnn::prefetcher_pipe_refs(prefetcher_pipes));
}

CoreRangeSet weight_core_grid(
    const MatmulDecodeDeviceOperation::operation_attributes_t& operation_attributes, const Tensor& input_tensor_b) {
    if (!operation_attributes.prefetcher_pipes.empty()) {
        return prefetcher_pipe_receivers(operation_attributes.prefetcher_pipes);
    }
    if (operation_attributes.packed_weight.has_value()) {
        return operation_attributes.packed_weight->cores;
    }
    if (operation_attributes.dram_weight_grid.has_value()) {
        return *operation_attributes.dram_weight_grid;
    }
    return input_tensor_b.memory_config().shard_spec().value().grid;
}

void validate_in0_row_major_height_sharded(
    const MatmulDecodeDeviceOperation::operation_attributes_t& operation_attributes,
    const Tensor& input_tensor_a,
    const Tensor& input_tensor_b,
    bool batched,
    bool partial) {
    TT_FATAL(
        !partial && !operation_attributes.partial_width_sharded,
        "matmul_decode ROW_MAJOR HEIGHT_SHARDED input A is only supported on the full-width factory, not "
        "partial_width_sharded");
    TT_FATAL(
        !operation_attributes.ring_gather,
        "matmul_decode ROW_MAJOR HEIGHT_SHARDED input A is only supported with the two-hub (non-ring) gather path");
    TT_FATAL(
        is_replicated_in0(input_tensor_a),
        "matmul_decode replicated-A path requires input tensor A in ROW_MAJOR layout or TILE with an [h, 32] tile, h "
        "in {{1, 2, 4, 8}}, but got {} (tile height {}, width {})",
        input_tensor_a.layout(),
        input_tensor_a.tensor_spec().tile().get_height(),
        input_tensor_a.tensor_spec().tile().get_width());
    TT_FATAL(
        input_tensor_a.memory_config().memory_layout() == TensorMemoryLayout::HEIGHT_SHARDED,
        "matmul_decode replicated-A path requires input tensor A HEIGHT_SHARDED, but got {}",
        input_tensor_a.memory_config().memory_layout());
    TT_FATAL(
        input_tensor_a.buffer()->buffer_type() == tt::tt_metal::BufferType::L1,
        "matmul_decode replicated-A path requires input tensor A to be L1-resident");
    TT_FATAL(
        input_tensor_a.memory_config().shard_spec().has_value(),
        "matmul_decode replicated-A path requires input tensor A to carry a shard spec");
    const auto& a_shard = input_tensor_a.memory_config().shard_spec().value();
    TT_FATAL(
        a_shard.orientation == tt::tt_metal::ShardOrientation::ROW_MAJOR,
        "matmul_decode replicated-A path requires ROW_MAJOR shard orientation");
    const auto b_grid = weight_core_grid(operation_attributes, input_tensor_b);
    TT_FATAL(
        a_shard.grid.contains(b_grid),
        "matmul_decode replicated-A path requires input tensor A's core grid {} to contain input tensor B's core grid "
        "{}",
        a_shard.grid.str(),
        b_grid.str());
    TT_FATAL(
        a_shard.shape[1] == static_cast<uint32_t>(operation_attributes.K),
        "matmul_decode replicated-A path requires A's shard width {} to equal K {} (the full K is replicated on every "
        "core)",
        a_shard.shape[1],
        operation_attributes.K);
    TT_FATAL(
        a_shard.shape[1] % tt::constants::TILE_WIDTH == 0,
        "matmul_decode replicated-A path requires A's shard width {} to be divisible by the 1x32 tile width {}",
        a_shard.shape[1],
        tt::constants::TILE_WIDTH);
    const uint32_t expected_shard_h =
        batched ? static_cast<uint32_t>(operation_attributes.batch) * static_cast<uint32_t>(operation_attributes.M)
                : static_cast<uint32_t>(operation_attributes.M);
    TT_FATAL(
        a_shard.shape[0] == expected_shard_h,
        "matmul_decode replicated-A path requires A's shard height {} to equal {} (the actual [batch*]M, replicated "
        "on every core), but got {}",
        batched ? "batch * M" : "M",
        expected_shard_h,
        a_shard.shape[0]);
    const uint32_t tile_h = in0_tile_for_compute(input_tensor_a).get_height();
    if (input_tensor_a.layout() == Layout::ROW_MAJOR && !batched && operation_attributes.M > 1) {
        log_warning(
            tt::LogOp,
            "matmul_decode with ROW_MAJOR input A and M={} runs one in0 tile row per row; a TILE A with an [M, 32] "
            "tile (M in {{2, 4, 8}}) runs them as one",
            operation_attributes.M);
    }
    TT_FATAL(
        operation_attributes.M >= 1 && static_cast<uint32_t>(operation_attributes.M) % tile_h == 0 &&
            static_cast<uint32_t>(operation_attributes.M) / tile_h <= 8,
        "matmul_decode replicated-A path needs M a multiple of the in0 tile height {} with at most 8 tile rows to fit "
        "DST, but got M={}",
        tile_h,
        operation_attributes.M);
    TT_FATAL(
        input_tensor_a.logical_shape()[-1] == operation_attributes.K,
        "Input tensor A must have the same K dimension as the operation attributes");
}

void validate_rms_norm_gamma_tensor(
    const MatmulDecodeDeviceOperation::operation_attributes_t& operation_attributes,
    const Tensor& gamma,
    const Tensor& input_tensor_b) {
    const auto b_grid = weight_core_grid(operation_attributes, input_tensor_b);
    TT_FATAL(
        gamma.layout() == Layout::TILE, "matmul_decode rms_norm_gamma must be TILE layout, but got {}", gamma.layout());
    TT_FATAL(
        gamma.memory_config().memory_layout() == TensorMemoryLayout::WIDTH_SHARDED,
        "matmul_decode rms_norm_gamma must be WIDTH_SHARDED on the weight grid, but got {}",
        gamma.memory_config().memory_layout());
    TT_FATAL(
        gamma.buffer()->buffer_type() == tt::tt_metal::BufferType::L1,
        "matmul_decode rms_norm_gamma must be L1-resident");
    TT_FATAL(gamma.memory_config().shard_spec().has_value(), "matmul_decode rms_norm_gamma requires a shard spec");
    const auto& g_shard = gamma.memory_config().shard_spec().value();
    TT_FATAL(
        g_shard.grid == b_grid,
        "matmul_decode rms_norm_gamma core grid {} must match the weight core grid {}",
        g_shard.grid.str(),
        b_grid.str());
    TT_FATAL(
        g_shard.orientation == tt::tt_metal::ShardOrientation::ROW_MAJOR,
        "matmul_decode rms_norm_gamma requires ROW_MAJOR shard orientation");
    TT_FATAL(
        gamma.logical_shape()[-1] == static_cast<uint32_t>(operation_attributes.N),
        "matmul_decode rms_norm_gamma last dim {} must equal N {}",
        gamma.logical_shape()[-1],
        operation_attributes.N);
    const uint32_t num_weight_cores = b_grid.num_cores();
    TT_FATAL(num_weight_cores > 0, "matmul_decode rms_norm_gamma requires a non-empty weight grid");
    TT_FATAL(
        static_cast<uint32_t>(operation_attributes.N) % num_weight_cores == 0,
        "matmul_decode rms_norm_gamma requires N ({}) divisible by the weight core count ({})",
        operation_attributes.N,
        num_weight_cores);
    const uint32_t nc = static_cast<uint32_t>(operation_attributes.N) / num_weight_cores;
    TT_FATAL(
        g_shard.shape[0] == 1 && g_shard.shape[1] == nc,
        "matmul_decode rms_norm_gamma shard shape must be [1, {}], but got [{}, {}]",
        nc,
        g_shard.shape[0],
        g_shard.shape[1]);
    const auto& gamma_tile = gamma.tensor_spec().tile();
    TT_FATAL(
        gamma_tile.get_height() == 1 && gamma_tile.get_width() == tt::constants::TILE_WIDTH,
        "matmul_decode rms_norm_gamma requires a 1x32 tile, but got {}x{}",
        gamma_tile.get_height(),
        gamma_tile.get_width());
}

void validate_rms_norm_gamma(
    const MatmulDecodeDeviceOperation::operation_attributes_t& operation_attributes,
    const MatmulDecodeDeviceOperation::tensor_args_t& tensor_args) {
    const bool has_scalar = operation_attributes.rms_norm_gamma.has_value();
    const bool has_tensor = tensor_args.rms_norm_gamma.has_value();
    TT_FATAL(has_scalar || has_tensor, "matmul_decode rms_norm requires rms_norm_gamma");
    TT_FATAL(!(has_scalar && has_tensor), "matmul_decode rms_norm_gamma cannot be both a scalar and a tensor");
    if (has_scalar) {
        TT_FATAL(
            std::isfinite(*operation_attributes.rms_norm_gamma),
            "matmul_decode rms_norm_gamma must be finite, but got {}",
            *operation_attributes.rms_norm_gamma);
    } else {
        validate_rms_norm_gamma_tensor(operation_attributes, *tensor_args.rms_norm_gamma, tensor_args.input_tensor_b);
    }
}

void validate_rms_norm_group_size(const MatmulDecodeDeviceOperation::operation_attributes_t& operation_attributes) {
    const uint32_t group_size = operation_attributes.rms_norm_group_size;
    if (!operation_attributes.rms_norm) {
        TT_FATAL(group_size == 0, "matmul_decode rms_norm_group_size requires rms_norm");
        return;
    }
    if (group_size == 0) {
        return;
    }
    TT_FATAL(
        group_size <= static_cast<uint32_t>(operation_attributes.N),
        "matmul_decode rms_norm_group_size ({}) must be <= N ({})",
        group_size,
        operation_attributes.N);
    TT_FATAL(
        group_size % tt::constants::TILE_WIDTH == 0,
        "matmul_decode rms_norm_group_size ({}) must be divisible by {}",
        group_size,
        tt::constants::TILE_WIDTH);
    TT_FATAL(
        static_cast<uint32_t>(operation_attributes.N) % group_size == 0,
        "matmul_decode rms_norm requires N ({}) divisible by group_size ({})",
        operation_attributes.N,
        group_size);
}
}  // namespace

MatmulDecodeDeviceOperation::program_factory_t MatmulDecodeDeviceOperation::select_program_factory(
    const operation_attributes_t& operation_attributes, const tensor_args_t& /*tensor_args*/) {
    if (operation_attributes.batch > 1) {
        return BatchedWidthSharded{};
    }
    if (operation_attributes.all_gather) {
        return AllGatherFullWidth{};
    }
    if (operation_attributes.partial_width_sharded) {
        if (operation_attributes.ring_gather) {
            return PartialWidthRingGather{};
        }
        return PartialWidthSharded{};
    }
    if (operation_attributes.ring_gather) {
        return FullWidthRingGather{};
    }
    return FullWidthSharded{};
}

void MatmulDecodeDeviceOperation::validate_on_program_cache_miss(
    const operation_attributes_t& operation_attributes, const tensor_args_t& tensor_args) {
    const auto& input_tensor_a = tensor_args.input_tensor_a;
    const auto& input_tensor_b = tensor_args.input_tensor_b;

    if (operation_attributes.output_dtype.has_value()) {
        ttnn::operations::matmul::validate_matmul_output_dtype(operation_attributes.output_dtype.value());
    }

    // Mirrors select_program_factory so the geometry validated here is always the geometry the
    // chosen factory will consume. Batch comes from the weight (packed spec or folded B), not
    // from A's rank.
    const bool batched = operation_attributes.batch > 1;
    const bool partial = !batched && operation_attributes.partial_width_sharded;
    if (operation_attributes.swiglu) {
        TT_FATAL(
            !batched && !partial && !operation_attributes.all_gather && !operation_attributes.ring_gather &&
                !operation_attributes.rms_norm && !operation_attributes.output_core_grid.has_value(),
            "matmul_decode swiglu runs on the plain full-width path only (no batch, partial_width_sharded, all_gather, "
            "ring_gather, rms_norm or output_core_grid)");
    }
    if (const auto& order = operation_attributes.weight_shard_order) {
        TT_FATAL(
            operation_attributes.dram_weight_grid.has_value() && !batched && !partial,
            "matmul_decode weight_shard_order needs a DRAM weight read by the op (weight_core_grid) on the full-width "
            "path");
        const uint32_t n = operation_attributes.dram_weight_grid->num_cores();
        std::vector<bool> seen(n, false);
        TT_FATAL(
            order->size() == n,
            "matmul_decode weight_shard_order has {} entries for {} weight cores",
            order->size(),
            n);
        for (const uint32_t s : *order) {
            TT_FATAL(s < n && !seen[s], "matmul_decode weight_shard_order is not a permutation of 0..{}", n - 1);
            seen[s] = true;
        }
    }

    const auto& prefetcher_pipes = operation_attributes.prefetcher_pipes;
    if (!prefetcher_pipes.empty()) {
        const auto pipes = ttnn::prefetcher_pipe_refs(prefetcher_pipes);
        for (size_t p = 0; p < pipes.size(); ++p) {
            const tt::tt_metal::experimental::PrefetcherPipe& pipe = pipes[p];
            TT_FATAL(
                pipe.sender_core_type() == tt::tt_metal::experimental::SenderCoreType::Dram,
                "matmul_decode prefetcher_pipes must be DRAM-sender (tensor prefetcher) pipes, but pipe {} (sender "
                "{}) has a {} sender",
                p,
                pipe.sender_core().str(),
                pipe.sender_core_type());
            TT_FATAL(
                pipe.ring_size() == pipes.front().get().ring_size(),
                "matmul_decode prefetcher_pipes requires one ring size across every pipe: pipe {} has {} B, pipe 0 "
                "has {} B",
                p,
                pipe.ring_size(),
                pipes.front().get().ring_size());
        }
    }

    if (operation_attributes.dram_weight_grid.has_value()) {
        TT_FATAL(
            prefetcher_pipes.empty(),
            "matmul_decode reads a DRAM weight either through prefetcher_pipes (tensor prefetcher) or by itself, not "
            "both");
        TT_FATAL(
            !operation_attributes.packed_weight.has_value(),
            "matmul_decode packed_weight is L1-resident and cannot be combined with a DRAM weight");
        TT_FATAL(
            !operation_attributes.ring_gather,
            "matmul_decode ring_gather is not supported with a DRAM ND-sharded weight; the DRAM read lives on the "
            "two-hub gather readers");
        TT_FATAL(
            !operation_attributes.all_gather,
            "matmul_decode all_gather is not supported with a DRAM ND-sharded weight");
    }

    if (operation_attributes.rms_norm) {
        validate_rms_norm_gamma(operation_attributes, tensor_args);
        validate_rms_norm_group_size(operation_attributes);
        TT_FATAL(
            std::isfinite(operation_attributes.rms_norm_epsilon) && operation_attributes.rms_norm_epsilon >= 0.0F,
            "matmul_decode rms_norm_epsilon must be finite and non-negative, but got {}",
            operation_attributes.rms_norm_epsilon);
        TT_FATAL(!batched, "matmul_decode rms_norm is only supported on the full-width factory");
        TT_FATAL(!partial, "matmul_decode rms_norm is only supported on the full-width factory");
        TT_FATAL(!operation_attributes.all_gather, "matmul_decode rms_norm is not supported with all_gather");
        TT_FATAL(!operation_attributes.ring_gather, "matmul_decode rms_norm is not supported with ring_gather");
        TT_FATAL(
            operation_attributes.N % tt::constants::TILE_WIDTH == 0,
            "matmul_decode rms_norm requires N ({}) to be divisible by {}",
            operation_attributes.N,
            tt::constants::TILE_WIDTH);
        // The epilogue is built on the fused multiply-reduce-scalar and add_rsqrt LLKs, which exist
        // only in the Blackhole tree.
        TT_FATAL(
            input_tensor_a.device()->arch() == tt::ARCH::BLACKHOLE,
            "matmul_decode rms_norm is only supported on Blackhole");
        // Statistics come from a scalar reduction, which collapses an entire tile to one value. That
        // value is only this row's mean of squares if a tile holds exactly one row.
        // A tile height of 1 uses the scalar reduction (one row per tile). Taller custom_mm tiles
        // ([h, 32], h in {2, 4, 8}) reduce each row with a matmul against a ones tile instead.
        const uint32_t tile_height = in0_tile_for_compute(input_tensor_a).get_height();
        TT_FATAL(
            is_custom_mm_in0_tile_height(tile_height),
            "matmul_decode rms_norm requires an in0 tile height in {{1, 2, 4, 8}}, but got {}",
            tile_height);
    } else {
        TT_FATAL(
            !operation_attributes.rms_norm_gamma.has_value() && !tensor_args.rms_norm_gamma.has_value(),
            "matmul_decode rms_norm_gamma requires rms_norm");
        validate_rms_norm_group_size(operation_attributes);
    }

    if (operation_attributes.mesh_coords.has_value()) {
        TT_FATAL(!operation_attributes.mesh_coords->empty(), "matmul_decode mesh_coords cannot be empty");
        TT_FATAL(!batched, "matmul_decode mesh_coords is not supported with the batched width-sharded factory");
        TT_FATAL(
            !operation_attributes.all_gather,
            "matmul_decode mesh_coords and all_gather are mutually exclusive; broadcast the restricted result "
            "explicitly");
        TT_FATAL(
            prefetcher_pipes.empty(),
            "matmul_decode mesh_coords is not supported with prefetcher_pipes because every prefetched rank must "
            "consume its queued weight entries");
        for (const auto& coord : *operation_attributes.mesh_coords) {
            TT_FATAL(
                input_tensor_a.device()->get_view().contains(coord),
                "matmul_decode mesh coordinate {} is outside the input mesh",
                coord);
        }
    }

    if (operation_attributes.all_gather) {
        TT_FATAL(
            operation_attributes.ring_size > 1,
            "matmul_decode all_gather requires a multi-device mesh, but the input mesh has {} device(s)",
            operation_attributes.ring_size);
        TT_FATAL(
            prefetcher_pipes.empty(),
            "matmul_decode all_gather is not supported with prefetcher_pipes (tensor prefetcher)");
        TT_FATAL(!batched, "matmul_decode all_gather is not supported with the batched width-sharded factory");
        TT_FATAL(
            !partial,
            "matmul_decode all_gather is not supported with partial_width_sharded; "
            "the partial-width all-gather implementation is not available");
    }

    if (operation_attributes.ring_gather) {
        TT_FATAL(
            prefetcher_pipes.empty(),
            "matmul_decode ring_gather is not supported with prefetcher_pipes (tensor prefetcher); pipe delivery "
            "lives on the two-hub gather path");
        TT_FATAL(!batched, "matmul_decode ring_gather is not supported with the batched width-sharded factory");
    }

    if (operation_attributes.output_core_grid.has_value()) {
        TT_FATAL(!partial, "matmul_decode output_core_grid is not supported with partial_width_sharded");
        if (batched) {
            TT_FATAL(
                operation_attributes.b_blocks == operation_attributes.batch,
                "batched matmul_decode output_core_grid requires Bc = 1 (b_blocks == batch), but got batch={}, "
                "b_blocks={}",
                operation_attributes.batch,
                operation_attributes.b_blocks);
        }
        TT_FATAL(
            !operation_attributes.all_gather,
            "matmul_decode output_core_grid is mutually exclusive with fused all_gather");
        TT_FATAL(!operation_attributes.ring_gather, "matmul_decode output_core_grid is not supported with ring_gather");
        TT_FATAL(
            !operation_attributes.output_mem_config.has_value(),
            "matmul_decode output_core_grid is mutually exclusive with output_mem_config");
        const auto& grid = *operation_attributes.output_core_grid;
        TT_FATAL(!grid.empty(), "matmul_decode output_core_grid cannot be empty");
        const CoreRange bbox = grid.bounding_box();
        TT_FATAL(
            grid == CoreRangeSet(bbox) && grid.num_cores() == bbox.size(),
            "matmul_decode output_core_grid must be a filled rectangle for NOC multicast, but got {}",
            grid.str());
        if (operation_attributes.output_mcast_two_hub) {
            TT_FATAL(
                grid.num_cores() >= 2 && bbox.start_coord != bbox.end_coord,
                "matmul_decode two-hub output mcast requires output_core_grid to contain at least 2 cores");
        }
    } else {
        TT_FATAL(
            !operation_attributes.output_mcast_two_hub, "matmul_decode output_mcast_two_hub requires output_core_grid");
    }

    TT_FATAL(input_tensor_b.layout() == Layout::TILE, "Input tensor B must be in tile layout");
    if (operation_attributes.in0_row_major_height_sharded) {
        validate_in0_row_major_height_sharded(operation_attributes, input_tensor_a, input_tensor_b, batched, partial);
    } else {
        TT_FATAL(
            input_tensor_a.layout() == Layout::TILE || input_tensor_a.layout() == Layout::ROW_MAJOR,
            "Input tensor A must be TILE or ROW_MAJOR, but got {}",
            input_tensor_a.layout());
        TT_FATAL(
            input_tensor_a.memory_config().memory_layout() == TensorMemoryLayout::WIDTH_SHARDED,
            "Input tensor A must be in width sharded memory layout, but got {}",
            input_tensor_a.memory_config().memory_layout());
        if (input_tensor_a.layout() == Layout::ROW_MAJOR) {
            TT_FATAL(
                input_tensor_a.memory_config().shard_spec().has_value(),
                "ROW_MAJOR width-sharded input A requires a shard spec");
            const auto& a_shard = input_tensor_a.memory_config().shard_spec().value();
            // Each row is its own 1x32-tile row. The full-width two-hub gather and the batched gather
            // restripe several of them into whole K rows for custom_mm (reader_full_width_sharded.cpp's
            // IN0_ROW_RESTRIPE, reader_batched_width_sharded.cpp's USE_CUSTOM_MM).
            TT_FATAL(
                operation_attributes.M == 1 || (!partial && !operation_attributes.ring_gather),
                "ROW_MAJOR width-sharded input A with M > 1 is only supported by the full-width two-hub gather and "
                "the batched factory (not partial_width_sharded or ring_gather), but got M={}",
                operation_attributes.M);
            const uint32_t expected_shard_h =
                batched ? static_cast<uint32_t>(operation_attributes.batch * operation_attributes.M)
                        : static_cast<uint32_t>(operation_attributes.M);
            TT_FATAL(
                a_shard.shape[0] == expected_shard_h,
                "ROW_MAJOR width-sharded input A shard height {} must equal {}, but got {}",
                batched ? "batch * M" : "M",
                expected_shard_h,
                a_shard.shape[0]);
            TT_FATAL(
                a_shard.shape[1] % tt::constants::TILE_WIDTH == 0,
                "ROW_MAJOR width-sharded input A shard width {} must be divisible by 32",
                a_shard.shape[1]);
        }
    }
    if (operation_attributes.packed_weight.has_value()) {
        // Fused-weight path: B is one big height-sharded L1 tensor carrying many weights, so
        // nothing about this weight can be read off B's shape or shard spec. Everything the
        // legacy checks below would derive from B is instead validated against the spec here,
        // and the rest of this function is skipped -- its B checks would reject the fused
        // tensor. A's own checks are shared with the factories (they re-verify M_tiles/shard
        // geometry on the packed path too).
        const auto& pw = *operation_attributes.packed_weight;
        const auto& tile = input_tensor_b.tensor_spec().tile();
        const uint32_t tile_h = tile.get_height();
        const uint32_t tile_w = tile.get_width();

        TT_FATAL(
            input_tensor_b.buffer()->buffer_type() == tt::tt_metal::BufferType::L1,
            "matmul_decode with packed_weight requires the fused weight tensor to be L1-resident");
        TT_FATAL(
            input_tensor_b.memory_config().memory_layout() == TensorMemoryLayout::HEIGHT_SHARDED,
            "matmul_decode with packed_weight requires the fused weight tensor to be HEIGHT_SHARDED "
            "(one equal shard per core), but got {}",
            input_tensor_b.memory_config().memory_layout());
        const auto& b_shard = input_tensor_b.memory_config().shard_spec().value();
        TT_FATAL(
            b_shard.shape[1] == tile_w && b_shard.shape[0] % tile_h == 0,
            "matmul_decode with packed_weight requires one-tile-wide, tile-aligned shards (a shard is a "
            "stack of tiles), but the fused tensor's shard is [{}, {}] with tile {}x{}",
            b_shard.shape[0],
            b_shard.shape[1],
            tile_h,
            tile_w);
        TT_FATAL(
            b_shard.grid.contains(pw.cores),
            "matmul_decode with packed_weight requires the weight's cores {} to be covered by the fused "
            "tensor's shard grid {}",
            pw.cores.str(),
            b_shard.grid.str());

        TT_FATAL(
            static_cast<int>(pw.K) == operation_attributes.K && static_cast<int>(pw.N) == operation_attributes.N,
            "packed_weight [K, N] = [{}, {}] does not match the operation's [{}, {}]",
            pw.K,
            pw.N,
            operation_attributes.K,
            operation_attributes.N);
        TT_FATAL(
            pw.K % tt::constants::TILE_HEIGHT == 0 && pw.N % tt::constants::TILE_WIDTH == 0,
            "packed_weight [K, N] = [{}, {}] must be tile-aligned",
            pw.K,
            pw.N);

        // The slab shape the factory will consume, by mode; also pins down the core count.
        const uint32_t n_blocks = pw.n_blocks();
        TT_FATAL(
            n_blocks > 0 && pw.N % n_blocks == 0 && (pw.N / n_blocks) % tt::constants::TILE_WIDTH == 0,
            "packed_weight: N ({}) does not cut into {} tile-aligned N-blocks on {} cores",
            pw.N,
            n_blocks,
            pw.num_cores());
        uint32_t slab_rows = 0;
        if (batched) {
            TT_FATAL(
                static_cast<int>(pw.batch) == operation_attributes.batch &&
                    static_cast<int>(pw.b_blocks) == operation_attributes.b_blocks,
                "packed_weight batch/b_blocks ({}/{}) do not match the operation's ({}/{})",
                pw.batch,
                pw.b_blocks,
                operation_attributes.batch,
                operation_attributes.b_blocks);
            TT_FATAL(
                pw.b_blocks > 0 && pw.batch % pw.b_blocks == 0 && pw.num_cores() == pw.b_blocks * n_blocks,
                "packed_weight: batch {} on {} cores does not cut into b_blocks {} x n_blocks {}",
                pw.batch,
                pw.num_cores(),
                pw.b_blocks,
                n_blocks);
            slab_rows = (pw.batch / pw.b_blocks) * pw.K;
        } else if (partial) {
            TT_FATAL(
                pw.k_blocks > 1 && pw.K % pw.k_blocks == 0 && (pw.K / pw.k_blocks) % tt::constants::TILE_HEIGHT == 0 &&
                    pw.num_cores() == pw.k_blocks * n_blocks,
                "packed_weight: K {} on {} cores does not cut into k_blocks {} x n_blocks {} tile-aligned blocks",
                pw.K,
                pw.num_cores(),
                pw.k_blocks,
                n_blocks);
            slab_rows = pw.K / pw.k_blocks;
        } else {
            slab_rows = pw.K;
        }
        const uint32_t slab_tiles =
            (slab_rows / tt::constants::TILE_HEIGHT) * (pw.N / n_blocks / tt::constants::TILE_WIDTH);
        const uint32_t shard_tiles = b_shard.shape[0] / tile_h;
        TT_FATAL(
            pw.tile_offset + slab_tiles <= shard_tiles,
            "packed_weight region [{}, {}) does not fit in the fused tensor's {}-tile shard",
            pw.tile_offset,
            pw.tile_offset + slab_tiles,
            shard_tiles);

        TT_FATAL(
            input_tensor_a.logical_shape()[-1] == operation_attributes.K,
            "Input tensor A must have the same K dimension as the packed weight");
        if (!operation_attributes.in0_row_major_height_sharded) {
            TT_FATAL(
                input_tensor_a.logical_shape()[-2] == operation_attributes.M,
                "Input tensor A must have the same M dimension as the operation attributes");
        }
        return;
    }
    const bool b_from_pipes = !operation_attributes.prefetcher_pipes.empty();
    const bool b_from_dram = operation_attributes.dram_weight_grid.has_value();
    if (b_from_pipes || b_from_dram) {
        // A DRAM weight -- streamed by the prefetcher through pipes, or read by the op itself --
        // is an ND-sharded tensor: one contiguous slab per weight core, whose shape depends on the
        // factory that will consume it. The weight grid comes from the pipes' receivers or from
        // dram_weight_grid, not from a legacy shard spec.
        //
        // memory_layout() is deliberately not checked: TensorSpec back-fills an equivalent legacy
        // spec whenever the ND spec happens to be expressible as one (a full-height ROUND_ROBIN_1D
        // shard whose shard count fits the DRAM grid, i.e. num_receivers <= num_dram_banks), which
        // reports the layout as WIDTH_SHARDED even though the tensor was created ND-sharded. The
        // NdShardSpec below is the property this path actually needs.
        const char* source = b_from_pipes ? "prefetcher_pipes" : "a DRAM weight";
        TT_FATAL(
            input_tensor_b.buffer()->buffer_type() == tt::tt_metal::BufferType::DRAM,
            "matmul_decode with {} requires input tensor B to live in DRAM, but it is in L1",
            source);
        const int num_receivers = static_cast<int>(
            b_from_pipes ? prefetcher_pipe_receivers(operation_attributes.prefetcher_pipes).num_cores()
                         : operation_attributes.dram_weight_grid->num_cores());
        TT_FATAL(num_receivers > 0, "matmul_decode with {} requires at least one weight core", source);
        // Note: the NdShardSpec lives on the Tensor, not on the MemoryConfig, and the shard count
        // comes from the buffer's BufferDistributionSpec -- same accessors the recv-contig weight
        // validator in ttnn/core/global_circular_buffer.cpp uses.
        const auto& nd = input_tensor_b.nd_shard_spec();
        TT_FATAL(
            nd.has_value(),
            "matmul_decode with {} requires input tensor B to carry an NdShardSpec (one contiguous slab per weight "
            "core)",
            source);
        const auto& bds = input_tensor_b.buffer()->buffer_distribution_spec();
        TT_FATAL(
            bds.has_value(), "matmul_decode with {} requires input tensor B to have a BufferDistributionSpec", source);
        const int num_shards = static_cast<int>(bds->num_shards());
        TT_FATAL(
            num_shards == num_receivers,
            "matmul_decode with {} requires one weight shard per weight core, but the weight has {} shards and there "
            "are {} weight cores",
            source,
            num_shards,
            num_receivers);
        if (b_from_dram) {
            // The reader pulls a shard in one burst and compute indexes it as packed tiles, so a DRAM
            // page must carry no alignment padding.
            const uint32_t b_tile_bytes = input_tensor_b.tensor_spec().tile().get_tile_size(
                datatype_to_dataformat_converter(input_tensor_b.dtype()));
            TT_FATAL(
                input_tensor_b.buffer()->aligned_page_size() == b_tile_bytes,
                "matmul_decode with a DRAM weight requires its DRAM page ({} B) to be exactly one tile ({} B)",
                input_tensor_b.buffer()->aligned_page_size(),
                b_tile_bytes);
        }

        const int K = operation_attributes.K;
        const int N = operation_attributes.N;
        const int slab_h = static_cast<int>(nd->shard_shape[-2]);
        const int slab_w = static_cast<int>(nd->shard_shape[-1]);
        if (batched) {
            const int b_blocks = operation_attributes.b_blocks;
            const int n_blocks = operation_attributes.n_blocks;
            TT_FATAL(
                b_blocks > 0 && n_blocks > 0 && operation_attributes.batch % b_blocks == 0 && N % n_blocks == 0,
                "batched matmul_decode with {} requires b_blocks ({}) and n_blocks ({}) to be positive divisors of "
                "the batch ({}) and N ({})",
                source,
                b_blocks,
                n_blocks,
                operation_attributes.batch,
                N);
            const int Bc = operation_attributes.batch / b_blocks;
            const int Nc = N / n_blocks;
            TT_FATAL(
                slab_h == Bc * K && slab_w == Nc,
                "batched matmul_decode with {} requires each weight shard to be [Bc*K, Nc] = [{}, {}], but got [{}, "
                "{}]",
                source,
                Bc * K,
                Nc,
                slab_h,
                slab_w);
        } else if (partial) {
            TT_FATAL(
                slab_h > 0 && slab_w > 0 && K % slab_h == 0 && N % slab_w == 0,
                "partial_width_sharded matmul_decode with {} requires each weight shard to be [Kc, Nc] with Kc "
                "dividing K ({}) and Nc dividing N ({}), but got [{}, {}]",
                source,
                K,
                N,
                slab_h,
                slab_w);
        } else {
            TT_FATAL(
                N % num_receivers == 0,
                "matmul_decode with {} requires N ({}) to be divisible by the weight core count ({})",
                source,
                N,
                num_receivers);
            TT_FATAL(
                slab_h == K && slab_w == N / num_receivers,
                "full width-sharded matmul_decode with {} requires each weight shard to be [K, N/num_weight_cores] = "
                "[{}, {}], but got [{}, {}]",
                source,
                K,
                N / num_receivers,
                slab_h,
                slab_w);
        }
    } else {
        TT_FATAL(
            input_tensor_b.memory_config().memory_layout() == TensorMemoryLayout::WIDTH_SHARDED,
            "Input tensor B must be in width sharded memory layout, but got {}",
            input_tensor_b.memory_config().memory_layout());
    }
    TT_FATAL(
        input_tensor_a.logical_shape()[-1] == operation_attributes.K,
        "Input tensor A must have the same K dimension as the operation attributes");
    if (!operation_attributes.in0_row_major_height_sharded) {
        TT_FATAL(
            input_tensor_a.logical_shape()[-2] == operation_attributes.M,
            "Input tensor A must have the same M dimension as the operation attributes");
    }

    if (batched) {
        const int batch = operation_attributes.batch;
        const int b_blocks = operation_attributes.b_blocks;
        const int n_blocks = operation_attributes.n_blocks;

        if (!operation_attributes.in0_row_major_height_sharded) {
            TT_FATAL(
                input_tensor_a.logical_shape().rank() == 4 &&
                    input_tensor_a.logical_shape()[0] * input_tensor_a.logical_shape()[1] == batch,
                "Batched matmul_decode expects A leading dims to multiply to the operation batch {}",
                batch);
        }
        // A real batch (> 1) requires rank-4 weights carrying the same batch size.
        if (batch > 1) {
            TT_FATAL(
                input_tensor_b.logical_shape().rank() == 4,
                "batched matmul_decode with batch {} > 1 requires rank-4 weights, but got rank {}",
                batch,
                input_tensor_b.logical_shape().rank());
        }
        TT_FATAL(
            b_blocks > 0 && batch % b_blocks == 0,
            "Batched matmul_decode requires b_blocks {} to be a positive divisor of the batch {}",
            b_blocks,
            batch);
        TT_FATAL(
            n_blocks > 0 && operation_attributes.N % n_blocks == 0,
            "Batched matmul_decode requires n_blocks {} to be a positive divisor of N {}",
            n_blocks,
            operation_attributes.N);
        const int Bc = batch / b_blocks;
        const int Nc = operation_attributes.N / n_blocks;

        const auto a_tile = in0_tile_for_compute(input_tensor_a);
        const uint32_t a_tile_height = a_tile.get_height();
        const int M_tiles = tt::div_up(operation_attributes.M, static_cast<int>(a_tile_height));

        TT_FATAL(
            M_tiles <= 8,
            "batched matmul_decode requires M_tiles (= ceil(M / tile_height)) <= 8 so the output block fits in "
            "DST, but got M_tiles={} (M={}, tile_height={})",
            M_tiles,
            operation_attributes.M,
            a_tile_height);

        const auto& a_shard = input_tensor_a.memory_config().shard_spec().value();
        TT_FATAL(
            a_shard.shape[1] % tt::constants::TILE_WIDTH == 0,
            "Input tensor A shard width {} must be divisible by the tile width {}",
            a_shard.shape[1],
            tt::constants::TILE_WIDTH);

        // A DRAM weight carries no legacy shard spec; the branch above has already checked the
        // equivalent slab shape and block count against the weight grid.
        if (!b_from_pipes && !b_from_dram) {
            const auto& b_shard = input_tensor_b.memory_config().shard_spec().value();
            const uint32_t b_shard_h = b_shard.shape[0];
            const uint32_t b_shard_w = b_shard.shape[1];
            TT_FATAL(
                b_shard_h % tt::constants::TILE_HEIGHT == 0 && b_shard_w % tt::constants::TILE_WIDTH == 0,
                "batched matmul_decode requires B shard dims [{}, {}] to be tile-aligned (tile {}x{})",
                b_shard_h,
                b_shard_w,
                tt::constants::TILE_HEIGHT,
                tt::constants::TILE_WIDTH);
            TT_FATAL(
                b_shard_h == static_cast<uint32_t>(Bc) * operation_attributes.K,
                "batched matmul_decode expects B shard height {} to equal Bc * K = {} * {} = {}",
                b_shard_h,
                Bc,
                operation_attributes.K,
                Bc * operation_attributes.K);
            TT_FATAL(
                b_shard_w == static_cast<uint32_t>(Nc),
                "batched matmul_decode expects B shard width {} to equal Nc = N / n_blocks = {}",
                b_shard_w,
                Nc);

            const int num_B_cores = static_cast<int>(b_shard.grid.num_cores());
            TT_FATAL(
                num_B_cores == b_blocks * n_blocks,
                "batched matmul_decode expects B sharded across b_blocks * n_blocks = {} * {} = {} cores, but got {}",
                b_blocks,
                n_blocks,
                b_blocks * n_blocks,
                num_B_cores);
        }

        TT_FATAL(
            input_tensor_b.logical_shape()[-2] == Bc * operation_attributes.K,
            "batched matmul_decode expects B logical height {} to equal Bc * K = {} * {} = {}",
            input_tensor_b.logical_shape()[-2],
            Bc,
            operation_attributes.K,
            Bc * operation_attributes.K);
        TT_FATAL(
            input_tensor_b.logical_shape()[-1] == b_blocks * operation_attributes.N,
            "batched matmul_decode expects B logical width {} to equal b_blocks * N = {} * {} = {} (the weights are "
            "reshaped/permuted so the batch-blocks fold into the width)",
            input_tensor_b.logical_shape()[-1],
            b_blocks,
            operation_attributes.N,
            b_blocks * operation_attributes.N);
        return;
    }

    if (partial) {
        const auto a_tile = in0_tile_for_compute(input_tensor_a);
        const uint32_t a_tile_height = a_tile.get_height();
        const int M_tiles = tt::div_up(operation_attributes.M, static_cast<int>(a_tile_height));
        const int K_tiles = tt::div_up(operation_attributes.K, static_cast<int>(tt::constants::TILE_HEIGHT));
        const int N_tiles = tt::div_up(operation_attributes.N, static_cast<int>(tt::constants::TILE_WIDTH));

        TT_FATAL(
            M_tiles <= 8,
            "partial_width_sharded matmul_decode requires M_tiles (= ceil(M / tile_height)) <= 8 so the output "
            "block fits in DST, but got M_tiles={} (M={}, tile_height={})",
            M_tiles,
            operation_attributes.M,
            a_tile_height);

        const auto& a_shard = input_tensor_a.memory_config().shard_spec().value();
        TT_FATAL(
            a_shard.shape[0] == static_cast<uint32_t>(M_tiles) * a_tile_height,
            "Input tensor A shard height {} must equal M_tiles {} * tile height {}",
            a_shard.shape[0],
            M_tiles,
            a_tile_height);
        TT_FATAL(
            a_shard.shape[1] % tt::constants::TILE_WIDTH == 0,
            "Input tensor A shard width {} must be divisible by the tile width {}",
            a_shard.shape[1],
            tt::constants::TILE_WIDTH);

        const bool b_nd_sharded = b_from_pipes || b_from_dram;
        // A DRAM weight carries no legacy shard spec, so its [Kc, Nc] slab comes from the ND shard
        // shape the branch above validated.
        const uint32_t Kc = b_nd_sharded ? static_cast<uint32_t>(input_tensor_b.nd_shard_spec()->shard_shape[-2])
                                         : input_tensor_b.memory_config().shard_spec().value().shape[0];
        const uint32_t Nc = b_nd_sharded ? static_cast<uint32_t>(input_tensor_b.nd_shard_spec()->shard_shape[-1])
                                         : input_tensor_b.memory_config().shard_spec().value().shape[1];
        TT_FATAL(
            Kc % tt::constants::TILE_HEIGHT == 0 && Nc % tt::constants::TILE_WIDTH == 0,
            "partial_width_sharded matmul_decode requires B shard dims [{}, {}] to be tile-aligned (tile {}x{})",
            Kc,
            Nc,
            tt::constants::TILE_HEIGHT,
            tt::constants::TILE_WIDTH);
        const int Kc_tiles = static_cast<int>(Kc) / tt::constants::TILE_HEIGHT;
        const int Nc_tiles = static_cast<int>(Nc) / tt::constants::TILE_WIDTH;

        TT_FATAL(
            K_tiles % Kc_tiles == 0,
            "partial_width_sharded matmul_decode requires K_tiles {} to be divisible by the B shard height in "
            "tiles {} (Kc={})",
            K_tiles,
            Kc_tiles,
            Kc);
        const int K_blocks = K_tiles / Kc_tiles;
        // K_blocks must be even: base-core reduction sums partials pairwise.
        TT_FATAL(
            K_blocks % 2 == 0,
            "partial_width_sharded matmul_decode requires an even number of K-blocks (the cross-core reduction "
            "sums partials pairwise), but got K_blocks={}",
            K_blocks);

        TT_FATAL(
            N_tiles % Nc_tiles == 0,
            "partial_width_sharded matmul_decode requires N_tiles {} to be divisible by the B shard width in "
            "tiles {} (Nc={})",
            N_tiles,
            Nc_tiles,
            Nc);
        const int N_blocks = N_tiles / Nc_tiles;

        // A DRAM weight is a plain [K, N] tensor cut into slabs by its ND shard spec, not the
        // K-block-folded L1 layout, and its block count was checked against the weight grid above.
        if (!b_nd_sharded) {
            const int num_B_cores =
                static_cast<int>(input_tensor_b.memory_config().shard_spec().value().grid.num_cores());
            TT_FATAL(
                num_B_cores == K_blocks * N_blocks,
                "partial_width_sharded matmul_decode expects B sharded across K_blocks * N_blocks = {} * {} = {} "
                "cores, but got {}",
                K_blocks,
                N_blocks,
                K_blocks * N_blocks,
                num_B_cores);

            TT_FATAL(
                input_tensor_b.logical_shape()[-2] == static_cast<int>(Kc),
                "partial_width_sharded matmul_decode expects B logical height {} to equal the shard height Kc={}",
                input_tensor_b.logical_shape()[-2],
                Kc);
            TT_FATAL(
                input_tensor_b.logical_shape()[-1] == K_blocks * operation_attributes.N,
                "partial_width_sharded matmul_decode expects B logical width {} to equal K_blocks * N = {} * {} = {} "
                "(B is reshaped/permuted so the K-blocks fold into the width)",
                input_tensor_b.logical_shape()[-1],
                K_blocks,
                operation_attributes.N,
                K_blocks * operation_attributes.N);
        }
        return;
    }

    if (input_tensor_a.logical_shape().rank() > 2 && input_tensor_b.logical_shape().rank() > 2) {
        for (int i = 0; i < input_tensor_a.logical_shape().rank() - 2; i++) {
            TT_FATAL(
                input_tensor_a.logical_shape()[i] == input_tensor_b.logical_shape()[i],
                "Input tensor A and B must have the same shape for all dimensions except the last two, but got {} and "
                "{}",
                input_tensor_a.logical_shape(),
                input_tensor_b.logical_shape());
        }
    }
    TT_FATAL(
        input_tensor_b.logical_shape()[-2] == operation_attributes.K,
        "Input tensor B must have the same K dimension as the operation attributes");
    TT_FATAL(
        input_tensor_b.logical_shape()[-1] == operation_attributes.N,
        "Input tensor B must have the same N dimension as the operation attributes");
}

MatmulDecodeDeviceOperation::spec_return_value_t MatmulDecodeDeviceOperation::compute_output_specs(
    const operation_attributes_t& operation_attributes, const tensor_args_t& tensor_args) {
    const auto& input_tensor_a = tensor_args.input_tensor_a;
    const auto& input_tensor_b = tensor_args.input_tensor_b;
    // Use operation N (not B's logical last dim) so folded partial-B layouts still yield [..., M, N].
    // all_gather concatenates each device's N-shard, so the returned width is N * ring_size.
    const int output_N = operation_attributes.all_gather
                             ? operation_attributes.N * static_cast<int>(operation_attributes.ring_size)
                         : operation_attributes.swiglu ? operation_attributes.N / 2
                                                       : operation_attributes.N;
    ttnn::Shape output_shape(input_tensor_a.logical_shape());
    output_shape[-1] = output_N;
    if (operation_attributes.in0_row_major_height_sharded) {
        output_shape[-2] = operation_attributes.M;
    }

    const auto dtype = operation_attributes.output_dtype.value_or(input_tensor_a.dtype());
    const tt::tt_metal::Tile output_tile = in0_tile_for_compute(input_tensor_a);
    const auto output_tile_height = input_tensor_a.layout() == Layout::ROW_MAJOR ? 1 : output_tile.get_height();

    const bool batched = operation_attributes.batch > 1;
    const bool batched_out = batched && !operation_attributes.output_core_grid.has_value();
    // TILE batched output stays DRAM-interleaved. Rank-4 with batch == 1 is the full-width path.
    // ROW_MAJOR batched output is width-sharded on the weight grid in the same folded
    // [Bc*M, b_blocks*N] layout as the weights.
    if (batched_out && input_tensor_a.layout() != Layout::ROW_MAJOR) {
        const auto memory_config = operation_attributes.output_mem_config.value_or(
            MemoryConfig(TensorMemoryLayout::INTERLEAVED, BufferType::DRAM));
        return tt::tt_metal::TensorSpec(
            output_shape,
            tt::tt_metal::TensorLayout(
                dtype, tt::tt_metal::PageConfig(tt::tt_metal::Layout::TILE, output_tile), memory_config));
    }
    if (batched_out && input_tensor_a.layout() == Layout::ROW_MAJOR) {
        CoreRangeSet rm_out_grid = weight_core_grid(operation_attributes, input_tensor_b);
        const uint32_t bc = static_cast<uint32_t>(operation_attributes.batch / operation_attributes.b_blocks);
        const uint32_t nc = static_cast<uint32_t>(operation_attributes.N / operation_attributes.n_blocks);
        const uint32_t shard_height = tt::round_up(operation_attributes.M, output_tile_height) * bc;
        output_shape[-2] = static_cast<int>(shard_height);
        output_shape[-1] = operation_attributes.b_blocks * operation_attributes.N;
        for (int i = 0; i < static_cast<int>(output_shape.rank()) - 2; ++i) {
            output_shape[i] = 1;
        }
        auto shard_spec =
            tt::tt_metal::ShardSpec(rm_out_grid, {shard_height, nc}, tt::tt_metal::ShardOrientation::ROW_MAJOR);
        auto memory_config = operation_attributes.output_mem_config.value_or(
            MemoryConfig(TensorMemoryLayout::WIDTH_SHARDED, BufferType::L1, shard_spec));
        return tt::tt_metal::TensorSpec(
            output_shape,
            tt::tt_metal::TensorLayout(
                dtype, tt::tt_metal::PageConfig(tt::tt_metal::Layout::ROW_MAJOR), memory_config));
    }
    if (batched && operation_attributes.output_core_grid.has_value()) {
        // Fold the block-diagonal [Bc*M, b_blocks*N] result and replicate it on every dest core.
        const uint32_t packed_N = static_cast<uint32_t>(operation_attributes.b_blocks * operation_attributes.N);
        const auto& dest_grid = *operation_attributes.output_core_grid;
        const int dest_cores = static_cast<int>(dest_grid.num_cores());
        const uint32_t shard_height = tt::round_up(operation_attributes.M, output_tile_height);
        for (int i = 0; i < static_cast<int>(output_shape.rank()) - 2; ++i) {
            output_shape[i] = 1;
        }
        output_shape[-1] = static_cast<int>(packed_N);
        output_shape[-2] = dest_cores * operation_attributes.M;
        auto shard_spec =
            tt::tt_metal::ShardSpec(dest_grid, {shard_height, packed_N}, tt::tt_metal::ShardOrientation::ROW_MAJOR);
        auto memory_config = MemoryConfig(TensorMemoryLayout::HEIGHT_SHARDED, BufferType::L1, shard_spec);
        const auto output_page_config = input_tensor_a.layout() == Layout::ROW_MAJOR
                                            ? tt::tt_metal::PageConfig(tt::tt_metal::Layout::ROW_MAJOR)
                                            : tt::tt_metal::PageConfig(tt::tt_metal::Layout::TILE, output_tile);
        return tt::tt_metal::TensorSpec(
            output_shape, tt::tt_metal::TensorLayout(dtype, output_page_config, memory_config));
    }

    // Neither a DRAM ND-sharded weight nor a packed weight (a region of the fused L1 tensor)
    // carries a usable legacy shard spec, so the weight-holding (= output) grid comes from the
    // pipes' receivers, dram_weight_grid or the packed spec's cores instead.
    const bool is_packed = operation_attributes.packed_weight.has_value();
    CoreRangeSet output_core_range_set = weight_core_grid(operation_attributes, input_tensor_b);
    int output_num_cores = output_core_range_set.num_cores();
    if (operation_attributes.partial_width_sharded) {
        const int Nc =
            !operation_attributes.prefetcher_pipes.empty() || operation_attributes.dram_weight_grid.has_value()
                ? static_cast<int>(input_tensor_b.nd_shard_spec().value().shard_shape[-1])
            : is_packed ? static_cast<int>(operation_attributes.N / operation_attributes.packed_weight->n_blocks())
                        : static_cast<int>(input_tensor_b.memory_config().shard_spec().value().shape[1]);
        const int N_tiles = tt::div_up(operation_attributes.N, tt::constants::TILE_WIDTH);
        const int Nc_tiles = Nc / tt::constants::TILE_WIDTH;
        const int N_blocks = N_tiles / Nc_tiles;
        output_num_cores = N_blocks;
        // The factory reduces K-partials onto the k_idx == 0 row of the weight grid -- the first
        // N_blocks cores in row-major order -- and requires every one of them to be in the output
        // grid. `num_cores_to_corerangeset` on the full device grid does not match that set when
        // the device width does not divide N_blocks (e.g. 32 cores on a 12-wide Blackhole grid).
        const auto base_cores =
            tt::tt_metal::corerange_to_cores(output_core_range_set, output_num_cores, /*row_wise=*/true);
        output_core_range_set = CoreRangeSet(base_cores);
    }
    int per_core_output_width = tt::div_up(output_N, output_num_cores);
    const uint32_t shard_height = tt::round_up(operation_attributes.M, output_tile_height);
    std::array<uint32_t, 2> shard_shape = {shard_height, per_core_output_width};
    auto shard_layout = TensorMemoryLayout::WIDTH_SHARDED;
    if (operation_attributes.output_core_grid.has_value()) {
        output_core_range_set = *operation_attributes.output_core_grid;
        output_num_cores = static_cast<int>(output_core_range_set.num_cores());
        shard_shape = {shard_height, static_cast<uint32_t>(output_N)};
        shard_layout = TensorMemoryLayout::HEIGHT_SHARDED;
        // HEIGHT_SHARDED volume is dest cores × shard. Each dest core holds a full [M, N]
        // replica, so the logical height is dest_cores * M rather than M.
        output_shape[-2] = output_num_cores * operation_attributes.M;
    }
    auto shard_spec =
        tt::tt_metal::ShardSpec(output_core_range_set, shard_shape, tt::tt_metal::ShardOrientation::ROW_MAJOR);
    auto memory_config =
        operation_attributes.output_mem_config.value_or(MemoryConfig(shard_layout, BufferType::L1, shard_spec));

    // ROW_MAJOR A is consumed as 1x32 faces; those faces are 32-wide row chunks, so the output
    // matches A as ROW_MAJOR with no tile (PageConfig rejects a custom tile on ROW_MAJOR).
    const auto output_page_config = input_tensor_a.layout() == Layout::ROW_MAJOR
                                        ? tt::tt_metal::PageConfig(tt::tt_metal::Layout::ROW_MAJOR)
                                        : tt::tt_metal::PageConfig(tt::tt_metal::Layout::TILE, output_tile);

    return tt::tt_metal::TensorSpec(output_shape, tt::tt_metal::TensorLayout(dtype, output_page_config, memory_config));
}

MatmulDecodeDeviceOperation::tensor_return_value_t MatmulDecodeDeviceOperation::create_output_tensors(
    const operation_attributes_t& operation_attributes, const tensor_args_t& tensor_args) {
    auto output_spec = compute_output_specs(operation_attributes, tensor_args);
    return create_device_tensor(output_spec, tensor_args.input_tensor_a.device());
}

}  // namespace ttnn::operations::experimental::matmul_decode

namespace ttnn::prim {
ttnn::operations::experimental::matmul_decode::MatmulDecodeDeviceOperation::tensor_return_value_t matmul_decode(
    const Tensor& input_tensor_a,
    const Tensor& input_tensor_b,
    bool partial_width_sharded,
    std::optional<const DataType> dtype,
    const std::optional<MemoryConfig>& output_mem_config,
    const ttnn::PrefetcherPipeList& prefetcher_pipes,
    uint32_t prefetch_k_blocks,
    const std::optional<ttnn::operations::experimental::matmul_decode::PackedWeightSpec>& packed_weight,
    bool all_gather,
    const std::optional<std::vector<ttnn::MeshCoordinate>>& mesh_coords,
    bool ring_gather,
    const std::optional<CoreRangeSet>& output_core_grid,
    bool output_mcast_two_hub,
    bool rms_norm,
    const std::optional<std::variant<float, Tensor>>& rms_norm_gamma,
    float rms_norm_epsilon,
    uint32_t rms_norm_group_size,
    const std::optional<CoreRangeSet>& weight_core_grid,
    bool swiglu,
    std::optional<tt::tt_metal::MathFidelity> math_fidelity,
    const std::optional<std::vector<uint32_t>>& weight_shard_order) {
    using OperationType = ttnn::operations::experimental::matmul_decode::MatmulDecodeDeviceOperation;

    // A DRAM weight without pipes is read into L1 by the op itself, one ND shard per weight core.
    std::optional<CoreRangeSet> dram_weight_grid;
    if (prefetcher_pipes.empty() && !packed_weight.has_value() &&
        input_tensor_b.buffer()->buffer_type() == tt::tt_metal::BufferType::DRAM) {
        TT_FATAL(
            input_tensor_b.nd_shard_spec().has_value() &&
                input_tensor_b.buffer()->buffer_distribution_spec().has_value(),
            "matmul_decode with a DRAM weight requires input tensor B to be ND-sharded (one contiguous slab per weight "
            "core), but its memory layout is {}",
            input_tensor_b.memory_config().memory_layout());
        const uint32_t num_shards = input_tensor_b.buffer()->buffer_distribution_spec()->num_shards();
        dram_weight_grid = weight_core_grid.value_or(tt::tt_metal::num_cores_to_corerangeset(
            num_shards, input_tensor_a.device()->compute_with_storage_grid_size(), /*row_wise=*/true));
    } else {
        TT_FATAL(
            !weight_core_grid.has_value(),
            "matmul_decode weight_core_grid applies only to a DRAM ND-sharded weight read without prefetcher_pipes");
    }

    std::optional<float> rms_norm_gamma_scalar;
    std::optional<Tensor> rms_norm_gamma_tensor;
    if (rms_norm_gamma.has_value()) {
        std::visit(
            [&](const auto& value) {
                using T = std::decay_t<decltype(value)>;
                if constexpr (std::is_same_v<T, float>) {
                    rms_norm_gamma_scalar = value;
                } else {
                    rms_norm_gamma_tensor = value;
                }
            },
            *rms_norm_gamma);
    }

    auto with_all_gather = [&](OperationType::operation_attributes_t attrs) {
        attrs.all_gather = all_gather;
        attrs.ring_gather = ring_gather;
        attrs.mesh_coords = mesh_coords;
        attrs.output_core_grid = output_core_grid;
        attrs.output_mcast_two_hub = output_mcast_two_hub;
        attrs.rms_norm = rms_norm;
        attrs.rms_norm_gamma = rms_norm_gamma_scalar;
        attrs.rms_norm_epsilon = rms_norm_epsilon;
        attrs.rms_norm_group_size = rms_norm_group_size;
        attrs.dram_weight_grid = dram_weight_grid;
        attrs.swiglu = swiglu;
        attrs.math_fidelity = math_fidelity;
        attrs.weight_shard_order = weight_shard_order;
        attrs.in0_row_major_height_sharded =
            ttnn::operations::experimental::matmul_decode::is_replicated_in0(input_tensor_a);
        if (all_gather) {
            attrs.ring_size = ::ttnn::ccl::get_topological_dimension(input_tensor_a, std::nullopt);
            TT_FATAL(
                attrs.ring_size > 1,
                "matmul_decode all_gather requires a multi-device mesh, but the input mesh has {} device(s)",
                attrs.ring_size);
        }
        return attrs;
    };

    const bool in0_rm_hs = ttnn::operations::experimental::matmul_decode::is_replicated_in0(input_tensor_a);
    if (in0_rm_hs) {
        TT_FATAL(
            input_tensor_a.memory_config().shard_spec().has_value(),
            "matmul_decode ROW_MAJOR HEIGHT_SHARDED input A requires a shard spec");
    }
    const int in0_shard_h =
        in0_rm_hs ? static_cast<int>(input_tensor_a.memory_config().shard_spec().value().shape[0]) : 0;
    const int in0_M = in0_rm_hs ? in0_shard_h : input_tensor_a.logical_shape()[-2];
    auto m_from_replicated_shard = [&](int batch) {
        if (batch <= 1) {
            return in0_shard_h;
        }
        TT_FATAL(
            in0_shard_h % batch == 0,
            "matmul_decode ROW_MAJOR HEIGHT_SHARDED input A shard height {} must equal batch {} * M",
            in0_shard_h,
            batch);
        return in0_shard_h / batch;
    };

    // `compute_output_specs` runs before `validate_on_program_cache_miss` and already reads the
    // weight's ND shard shape on the pipe path, so these preconditions have to sit ahead of both --
    // otherwise a legacy-sharded weight dies there with a bare bad_optional_access.
    //
    // The per-mode "does this cut the slab evenly" checks need tile geometry and live in the
    // factories; these two only need the arguments.
    TT_FATAL(
        prefetch_k_blocks >= 1, "matmul_decode prefetch_k_blocks must be at least 1, but got {}", prefetch_k_blocks);
    // A DRAM weight streams too: its slab is read as prefetch_k_blocks pages through two pages of L1.
    TT_FATAL(
        !prefetcher_pipes.empty() || prefetch_k_blocks == 1 || dram_weight_grid.has_value(),
        "matmul_decode prefetch_k_blocks ({}) applies only to the prefetcher_pipes and DRAM-weight paths: an L1 "
        "weight is already resident and there is nothing to stream",
        prefetch_k_blocks);
    if (!prefetcher_pipes.empty()) {
        TT_FATAL(
            input_tensor_b.nd_shard_spec().has_value(),
            "matmul_decode with prefetcher_pipes requires input tensor B to be ND_SHARDED (receiver-contiguous, one "
            "shard "
            "per receiver), but its memory layout is {} and it carries no NdShardSpec",
            input_tensor_b.memory_config().memory_layout());
    }

    if (packed_weight.has_value()) {
        // Fused-weight path: B is one big height-sharded tensor and its shape says nothing about
        // this weight, so every piece of geometry the code below would infer from the operand
        // shapes comes from the spec instead. The mode is also the spec's to pick: batch > 1 is
        // batched, k_blocks > 1 is partial, otherwise full width-sharded; the
        // `partial_width_sharded` argument is ignored.
        const auto& pw = *packed_weight;
        TT_FATAL(
            prefetcher_pipes.empty(),
            "matmul_decode packed_weight and prefetcher_pipes are mutually exclusive: a packed weight is already "
            "L1-resident inside the fused tensor, there is nothing for the prefetcher to stream");
        TT_FATAL(
            pw.K > 0 && pw.N > 0 && pw.num_cores() > 0,
            "matmul_decode packed_weight must carry the weight's [K, N] and its cores, but got [{}, {}] on {} cores",
            pw.K,
            pw.N,
            pw.num_cores());

        const bool batched = pw.batch > 1;
        const int M = in0_rm_hs ? m_from_replicated_shard(static_cast<int>(pw.batch)) : in0_M;
        if (batched && !in0_rm_hs) {
            TT_FATAL(
                input_tensor_a.logical_shape().rank() == 4 &&
                    input_tensor_a.logical_shape()[0] * input_tensor_a.logical_shape()[1] == static_cast<int>(pw.batch),
                "matmul_decode packed_weight with batch {} requires a rank-4 A whose leading dims multiply to it",
                pw.batch);
        }
        const bool partial = !batched && pw.k_blocks > 1;
        log_debug(
            tt::LogOp,
            "matmul_decode (packed) M={}, N={}, K={}, tile_offset={}, cores={}, k_blocks={}, batch={}, b_blocks={}",
            M,
            pw.N,
            pw.K,
            pw.tile_offset,
            pw.num_cores(),
            pw.k_blocks,
            pw.batch,
            pw.b_blocks);
        auto operation_attributes = with_all_gather(OperationType::operation_attributes_t{
            M,
            static_cast<int>(pw.N),
            static_cast<int>(pw.K),
            output_mem_config,
            dtype.has_value() ? std::optional<DataType>(*dtype) : std::nullopt,
            partial,
            static_cast<int>(pw.batch),
            static_cast<int>(pw.b_blocks),
            static_cast<int>(pw.n_blocks()),
            /*prefetcher_pipes=*/{},
            /*prefetch_k_blocks=*/1,
            packed_weight,
        });
        auto tensor_args = OperationType::tensor_args_t{input_tensor_a, input_tensor_b, rms_norm_gamma_tensor};
        return ttnn::device_operation::launch<OperationType>(operation_attributes, tensor_args);
    }

    auto launch_batched_from_weight = [&](int M, int batch, int K) {
        TT_FATAL(
            input_tensor_b.logical_shape().rank() == 4,
            "batched matmul_decode with batch {} > 1 requires rank-4 weights, but got rank {}",
            batch,
            input_tensor_b.logical_shape().rank());
        const int weight_height = input_tensor_b.logical_shape()[-2];  // = Bc * K
        const int weight_width = input_tensor_b.logical_shape()[-1];   // = b_blocks * N
        TT_FATAL(
            K > 0 && weight_height % K == 0,
            "batched matmul_decode: weight height {} must be a multiple of K {} (weight height = Bc * K)",
            weight_height,
            K);
        const int Bc = weight_height / K;
        TT_FATAL(
            Bc > 0 && batch % Bc == 0,
            "batched matmul_decode: batch {} must be a multiple of Bc {} (Bc = weight_height / K)",
            batch,
            Bc);
        const int b_blocks = batch / Bc;
        TT_FATAL(
            weight_width % b_blocks == 0,
            "batched matmul_decode: weight width {} must be a multiple of b_blocks {} (weight width = b_blocks * N)",
            weight_width,
            b_blocks);
        const int N = weight_width / b_blocks;
        const int num_B_cores =
            !prefetcher_pipes.empty() ? static_cast<int>(tt::tt_metal::experimental::GetPrefetcherPipeReceiverCores(
                                                             ttnn::prefetcher_pipe_refs(prefetcher_pipes))
                                                             .num_cores())
            : dram_weight_grid.has_value()
                ? static_cast<int>(dram_weight_grid->num_cores())
                : static_cast<int>(input_tensor_b.memory_config().shard_spec().value().grid.num_cores());
        TT_FATAL(
            num_B_cores % b_blocks == 0,
            "batched matmul_decode: number of weight cores {} must be a multiple of b_blocks {}",
            num_B_cores,
            b_blocks);
        const int n_blocks = num_B_cores / b_blocks;
        log_debug(
            tt::LogOp,
            "matmul_decode (batched) batch={}, M={}, N={}, K={}, Bc={}, b_blocks={}, n_blocks={}",
            batch,
            M,
            N,
            K,
            Bc,
            b_blocks,
            n_blocks);
        auto operation_attributes = with_all_gather(OperationType::operation_attributes_t{
            M,
            N,
            K,
            output_mem_config,
            dtype.has_value() ? std::optional<DataType>(*dtype) : std::nullopt,
            /*partial_width_sharded=*/false,
            batch,
            b_blocks,
            n_blocks,
            prefetcher_pipes,
            prefetch_k_blocks,
        });
        auto tensor_args = OperationType::tensor_args_t{input_tensor_a, input_tensor_b, rms_norm_gamma_tensor};
        return ttnn::device_operation::launch<OperationType>(operation_attributes, tensor_args);
    };

    const int K_a = input_tensor_a.logical_shape()[-1];
    int batch_from_a = 1;
    if (input_tensor_a.logical_shape().rank() == 4) {
        batch_from_a = input_tensor_a.logical_shape()[0] * input_tensor_a.logical_shape()[1];
    }
    // Batched mode is a property of the folded/packed weight. Rank-4 A with batch > 1 is the
    // width-sharded path's way of naming that batch; a ROW_MAJOR HEIGHT_SHARDED replica instead
    // carries [batch * M, K] in the shard spec (logical height is inflated by the core count).
    if (batch_from_a > 1) {
        const int M = in0_rm_hs ? m_from_replicated_shard(batch_from_a) : in0_M;
        return launch_batched_from_weight(M, batch_from_a, K_a);
    }

    int M, N, K;
    if (partial_width_sharded) {
        TT_FATAL(
            !in0_rm_hs, "matmul_decode ROW_MAJOR HEIGHT_SHARDED input A is not supported with partial_width_sharded");
        // Folded B logical width is K_blocks * N; recover true N from K_a / K_b.
        M = in0_M;
        int K_a = input_tensor_a.logical_shape()[-1];
        int K_b = input_tensor_b.logical_shape()[-2];
        N = input_tensor_b.logical_shape()[-1];
        if (K_a >= K_b) {
            TT_FATAL(K_a % K_b == 0, "K_a must be divisible by K_b");
            int K_ratio = K_a / K_b;
            N = N / K_ratio;
        }
        K = K_a;
    } else {
        M = in0_M;
        N = input_tensor_b.logical_shape()[-1];
        K = input_tensor_a.logical_shape()[-1];
    }
    log_debug(
        tt::LogOp, "matmul_decode partial_width_sharded={} with M={}, N={}, K={}", partial_width_sharded, M, N, K);
    auto operation_attributes = with_all_gather(OperationType::operation_attributes_t{
        M,
        N,
        K,
        output_mem_config,
        dtype.has_value() ? std::optional<DataType>(*dtype) : std::nullopt,
        partial_width_sharded,
        /*batch=*/1,
        /*b_blocks=*/1,
        /*n_blocks=*/1,
        prefetcher_pipes,
        prefetch_k_blocks,
    });
    auto tensor_args = OperationType::tensor_args_t{input_tensor_a, input_tensor_b, rms_norm_gamma_tensor};
    return ttnn::device_operation::launch<OperationType>(operation_attributes, tensor_args);
}
}  // namespace ttnn::prim
