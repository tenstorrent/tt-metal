// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#include "fused_lightning_select_kv_device_operation.hpp"

#include <tt-metalium/workload/legacy/host_api.hpp>
#include <tt_stl/assert.hpp>

#include "ttnn/device_operation.hpp"
#include "ttnn/operations/core/compute_kernel/compute_kernel_config.hpp"
#include "ttnn/tensor/tensor_ops.hpp"

namespace ttnn::operations::experimental::deepseek::fused_lightning_select_kv {

namespace {
// The architecture the op runs on (the key cache's device): it decides how the score matmul is built.
template <typename TensorArgs>
bool key_cache_tensor_arch_is_blackhole(const TensorArgs& tensor_args) {
    return tensor_args.key_cache.device()->arch() == tt::ARCH::BLACKHOLE;
}
}  // namespace

using namespace tt::tt_metal;

namespace {

void require_rank4_device(const Tensor& tensor, const char* name) {
    TT_FATAL(tensor.storage_type() == StorageType::DEVICE, "fused_lightning_select_kv: {} must be on device", name);
    TT_FATAL(tensor.logical_shape().rank() == 4, "fused_lightning_select_kv: {} must be rank-4", name);
}

void require_int32_rm_interleaved(const Tensor& tensor, const ttnn::Shape& shape, const char* name) {
    TT_FATAL(tensor.storage_type() == StorageType::DEVICE, "fused_lightning_select_kv: {} must be on device", name);
    TT_FATAL(
        tensor.dtype() == DataType::INT32 && tensor.layout() == tt::tt_metal::Layout::ROW_MAJOR &&
            tensor.memory_config().memory_layout() == TensorMemoryLayout::INTERLEAVED,
        "fused_lightning_select_kv: {} must be INT32 row-major interleaved",
        name);
    TT_FATAL(
        tensor.logical_shape() == shape,
        "fused_lightning_select_kv: {} must be {}, got {}",
        name,
        shape,
        tensor.logical_shape());
}

}  // namespace

FusedLightningSelectKvDeviceOperation::program_factory_t FusedLightningSelectKvDeviceOperation::select_program_factory(
    const operation_attributes_t&, const tensor_args_t&) {
    return ProgramFactory{};
}

void FusedLightningSelectKvDeviceOperation::validate_on_program_cache_miss(
    const operation_attributes_t& args, const tensor_args_t& tensor_args) {
    require_rank4_device(tensor_args.query, "query");
    require_rank4_device(tensor_args.key_cache, "key_cache");
    require_rank4_device(tensor_args.head_weights, "head_weights");
    require_rank4_device(tensor_args.kv_cache, "kv_cache");

    TT_FATAL(args.k > 0, "fused_lightning_select_kv: k must be positive, got {}", args.k);
    TT_FATAL(
        tensor_args.kv_cache.layout() == tt::tt_metal::Layout::ROW_MAJOR,
        "fused_lightning_select_kv: kv_cache must be row-major");
    TT_FATAL(
        tensor_args.kv_cache.memory_config().memory_layout() == TensorMemoryLayout::INTERLEAVED,
        "fused_lightning_select_kv: kv_cache must be interleaved (one row per page)");
    TT_FATAL(
        args.output_mem_config.memory_layout() == TensorMemoryLayout::INTERLEAVED,
        "fused_lightning_select_kv: the gathered kv output must be interleaved, got {}",
        args.output_mem_config);
    const auto& query = tensor_args.query.logical_shape();
    const auto& key_cache = tensor_args.key_cache.logical_shape();
    const auto& kv_cache = tensor_args.kv_cache.logical_shape();
    TT_FATAL(kv_cache[1] == 1, "fused_lightning_select_kv: kv_cache heads must be 1, got {}", kv_cache[1]);

    TT_FATAL(
        key_cache[-2] == kv_cache[-2],
        "fused_lightning_select_kv: key_cache and kv_cache must have the same page block size, got {} and {}",
        key_cache[-2],
        kv_cache[-2]);
    const auto& weights = tensor_args.head_weights.logical_shape();
    // head_weights [num_cores, 1, Sq, Hi] fixes the query rows and heads.
    const uint32_t num_queries = weights[-2];
    const uint32_t num_heads = weights[-1];
    TT_FATAL(
        num_queries >= 1 && num_queries <= kMaxQueryRows,
        "fused_lightning_select_kv: Sq must be in [1, {}], got {}",
        kMaxQueryRows,
        num_queries);
    TT_FATAL(
        query[-1] == key_cache[-1],
        "fused_lightning_select_kv: query D {} must match key_cache D {}",
        query[-1],
        key_cache[-1]);
    TT_FATAL(key_cache[1] == 1, "fused_lightning_select_kv: key_cache heads must be 1, got {}", key_cache[1]);
    // Blackhole scores with custom_mm, which needs an even number of K tiles; Wormhole's matmul_tiles takes any.
    const bool score_with_custom_mm = key_cache_tensor_arch_is_blackhole(tensor_args);
    const uint32_t d_multiple = (score_with_custom_mm ? 2u : 1u) * tt::constants::TILE_WIDTH;
    TT_FATAL(
        key_cache[-1] % d_multiple == 0,
        "fused_lightning_select_kv: D {} must be a multiple of {} on this architecture",
        key_cache[-1],
        d_multiple);
    TT_FATAL(
        key_cache[-2] % tt::constants::TILE_HEIGHT == 0,
        "fused_lightning_select_kv: page block size {} must be a multiple of {}",
        key_cache[-2],
        tt::constants::TILE_HEIGHT);
    {
        const auto& key_mem = tensor_args.key_cache.memory_config();
        const auto& key_padded = tensor_args.key_cache.padded_shape();
        TT_FATAL(
            tensor_args.key_cache.layout() == tt::tt_metal::Layout::TILE && key_mem.is_dram() &&
                (key_mem.nd_shard_spec().has_value() ||
                 key_mem.memory_layout() == tt::tt_metal::TensorMemoryLayout::INTERLEAVED),
            "fused_lightning_select_kv: key_cache must be a tiled DRAM tensor, ND-sharded or interleaved");
        if (key_mem.nd_shard_spec().has_value()) {
            const auto& shard_shape = key_mem.nd_shard_spec()->shard_shape;
            TT_FATAL(
                shard_shape.volume() == key_padded[-2] * key_padded[-1] && shard_shape[-2] == key_padded[-2] &&
                    shard_shape[-1] == key_padded[-1],
                "fused_lightning_select_kv: key_cache shard shape must be one block [1, 1, {}, {}], got {}",
                key_padded[-2],
                key_padded[-1],
                shard_shape);
        }
    }
    // Row j of the query is shard rows [j * Hi, (j + 1) * Hi).
    TT_FATAL(
        query[-2] == 1 && query[1] == num_queries * num_heads,
        "fused_lightning_select_kv: query must be [num_cores, Sq * Hi, 1, D] = [num_cores, {}, 1, D] for head_weights "
        "{}, got {}",
        num_queries * num_heads,
        weights,
        query);
    TT_FATAL(weights[1] == 1, "fused_lightning_select_kv: head_weights dim 1 must be 1, got {}", weights[1]);

    const auto& page_table = tensor_args.page_table_tensor;
    const auto& cur_pos = tensor_args.cur_pos_tensor;
    TT_FATAL(
        page_table.storage_type() == StorageType::DEVICE,
        "fused_lightning_select_kv: page_table_tensor must be on device");
    TT_FATAL(
        cur_pos.storage_type() == StorageType::DEVICE, "fused_lightning_select_kv: cur_pos_tensor must be on device");
    TT_FATAL(page_table.dtype() == DataType::INT32, "fused_lightning_select_kv: page_table_tensor must be INT32");
    TT_FATAL(cur_pos.dtype() == DataType::INT32, "fused_lightning_select_kv: cur_pos_tensor must be INT32");

    const auto& pt_shape = page_table.logical_shape();
    const auto& pos_shape = cur_pos.logical_shape();
    TT_FATAL(
        pt_shape.rank() == 2,
        "fused_lightning_select_kv: page_table_tensor must be [B, max_blocks_per_user], got {}",
        pt_shape);
    // With a page_table_row_tensor (and no row_table) the page table holds one row per session and
    // this call reads one of them.
    const bool session_page_table = tensor_args.page_table_row_tensor.has_value() && !tensor_args.row_table.has_value();
    const uint32_t batch = session_page_table ? 1 : pt_shape[0];

    // Decode only: one user (B == 1), Sq query rows of it.
    TT_FATAL(batch == 1, "fused_lightning_select_kv: only B == 1 is supported, got page_table batch {}", batch);
    TT_FATAL(
        pos_shape.rank() == 1 && pos_shape[0] == num_queries,
        "fused_lightning_select_kv: cur_pos_tensor must be [Sq] = [{}], one position per query row, got {}",
        num_queries,
        pos_shape);
    if (tensor_args.page_table_row_tensor.has_value()) {
        require_int32_rm_interleaved(
            tensor_args.page_table_row_tensor.value(), ttnn::Shape({1}), "page_table_row_tensor");
        TT_FATAL(
            !page_table.is_sharded(),
            "fused_lightning_select_kv: page_table_row_tensor needs an interleaved page_table");
        TT_FATAL(
            !tensor_args.row_table.has_value() || tensor_args.kv_page_table.has_value(),
            "fused_lightning_select_kv: with a row_table, page_table_row_tensor selects the kv_page_table row");
    }
    if (tensor_args.kv_page_table.has_value()) {
        const auto& kv_page_table = tensor_args.kv_page_table.value();
        TT_FATAL(
            tensor_args.row_table.has_value() && tensor_args.new_kv_row.has_value() &&
                tensor_args.page_table_row_tensor.has_value(),
            "fused_lightning_select_kv: kv_page_table maps new_kv_row_index with a row_table and needs "
            "page_table_row_tensor");
        TT_FATAL(
            kv_page_table.storage_type() == StorageType::DEVICE && kv_page_table.dtype() == DataType::INT32 &&
                kv_page_table.layout() == tt::tt_metal::Layout::ROW_MAJOR &&
                kv_page_table.memory_config().memory_layout() == TensorMemoryLayout::INTERLEAVED &&
                kv_page_table.logical_shape().rank() == 2,
            "fused_lightning_select_kv: kv_page_table must be a [num_sessions, max_blocks] INT32 row-major "
            "interleaved device tensor, got {}",
            kv_page_table.logical_shape());
    }
    TT_FATAL(
        tensor_args.row_table.has_value() || key_cache[0] == kv_cache[0],
        "fused_lightning_select_kv: key_cache and kv_cache must have the same number of blocks, got {} and {}",
        key_cache[0],
        kv_cache[0]);

    // query is a ROW_MAJOR HEIGHT_SHARDED L1 tensor with one full [Sq * Hi, D] replica per core, stacked
    // along the batch axis, so its logical shape is [num_cores, Sq * Hi, 1, D]. A shard of any shape holding the
    // replica's Sq * Hi * D values row-major will do (e.g. all_gather_for_matmul's flat [1, Sq * Hi * D] rows), and so
    // does a bfloat16 TILE of 1x32 tiles: the same bytes.
    const auto row_major_bytes = [](const Tensor& t) {
        return t.layout() == Layout::ROW_MAJOR || (t.layout() == Layout::TILE && t.dtype() == DataType::BFLOAT16 &&
                                                   t.tensor_spec().tile().get_height() == 1 &&
                                                   t.tensor_spec().tile().get_width() == tt::constants::TILE_WIDTH);
    };
    const auto& query_tensor = tensor_args.query;
    TT_FATAL(
        row_major_bytes(query_tensor),
        "fused_lightning_select_kv: query must be ROW_MAJOR (or bfloat16 1x32 TILE), got {}",
        query_tensor.layout());
    TT_FATAL(
        query_tensor.memory_config().memory_layout() == TensorMemoryLayout::HEIGHT_SHARDED,
        "fused_lightning_select_kv: query must be HEIGHT_SHARDED, got {}",
        query_tensor.memory_config().memory_layout());
    TT_FATAL(
        query_tensor.buffer()->buffer_type() == BufferType::L1, "fused_lightning_select_kv: query must be L1-resident");
    TT_FATAL(
        query_tensor.memory_config().shard_spec().has_value(),
        "fused_lightning_select_kv: query must carry a shard spec");
    const auto& query_shard = query_tensor.memory_config().shard_spec().value();
    TT_FATAL(
        query_shard.orientation == ShardOrientation::ROW_MAJOR,
        "fused_lightning_select_kv: query requires ROW_MAJOR shard orientation");
    TT_FATAL(
        query_shard.shape[0] * query_shard.shape[1] == query[1] * query[-1],
        "fused_lightning_select_kv: query shard must hold one full [Sq * Hi, D] = [{}, {}] replica per core, got [{}, "
        "{}]",
        query[1],
        query[-1],
        query_shard.shape[0],
        query_shard.shape[1]);
    TT_FATAL(
        query[-1] % tt::constants::TILE_WIDTH == 0,
        "fused_lightning_select_kv: query D {} must be a multiple of the 1x32 tile width",
        query[-1]);
    // Blackhole tilizes the query into 8x32 tiles (8 heads each), Wormhole into 32x32 tiles (32 heads each).
    const uint32_t heads_per_tile = key_cache_tensor_arch_is_blackhole(tensor_args) ? 8u : tt::constants::TILE_HEIGHT;
    TT_FATAL(
        num_heads % heads_per_tile == 0,
        "fused_lightning_select_kv: Hi {} must be a multiple of {} (the query is tilized {} heads per tile)",
        num_heads,
        heads_per_tile,
        heads_per_tile);
    const uint32_t num_query_cores = query_shard.grid.num_cores();
    TT_FATAL(
        query[0] == num_query_cores,
        "fused_lightning_select_kv: query batch {} must equal the shard grid's core count {} (one replica per core)",
        query[0],
        num_query_cores);

    // head_weights uses the same layout: one full [Sq, Hi] replica per core on the query's grid, so
    // its logical shape is [num_cores, 1, Sq, Hi].
    const auto& weights_tensor = tensor_args.head_weights;
    TT_FATAL(
        row_major_bytes(weights_tensor),
        "fused_lightning_select_kv: head_weights must be ROW_MAJOR (or bfloat16 1x32 TILE), got {}",
        weights_tensor.layout());
    TT_FATAL(
        weights_tensor.memory_config().memory_layout() == TensorMemoryLayout::HEIGHT_SHARDED,
        "fused_lightning_select_kv: head_weights must be HEIGHT_SHARDED, got {}",
        weights_tensor.memory_config().memory_layout());
    TT_FATAL(
        weights_tensor.buffer()->buffer_type() == BufferType::L1,
        "fused_lightning_select_kv: head_weights must be L1-resident");
    TT_FATAL(
        weights_tensor.memory_config().shard_spec().has_value(),
        "fused_lightning_select_kv: head_weights must carry a shard spec");
    const auto& weights_shard = weights_tensor.memory_config().shard_spec().value();
    TT_FATAL(
        weights_shard.orientation == ShardOrientation::ROW_MAJOR,
        "fused_lightning_select_kv: head_weights requires ROW_MAJOR shard orientation");
    TT_FATAL(
        weights_shard.grid == query_shard.grid,
        "fused_lightning_select_kv: head_weights shard grid {} must equal the query shard grid {}",
        weights_shard.grid.str(),
        query_shard.grid.str());
    TT_FATAL(
        weights_shard.shape[0] * weights_shard.shape[1] == num_queries * num_heads,
        "fused_lightning_select_kv: head_weights shard must hold one full [Sq, Hi] = [{}, {}] replica per core, got "
        "[{}, {}]",
        num_queries,
        num_heads,
        weights_shard.shape[0],
        weights_shard.shape[1]);
    TT_FATAL(
        weights[-1] % tt::constants::TILE_WIDTH == 0,
        "fused_lightning_select_kv: head_weights Hi {} must be a multiple of the 1x32 tile width",
        weights[-1]);
    TT_FATAL(
        weights[0] == num_query_cores,
        "fused_lightning_select_kv: head_weights batch {} must equal the shard grid's core count {} (one replica "
        "per core)",
        weights[0],
        num_query_cores);

    if (tensor_args.valid_length_tensor.has_value()) {
        TT_FATAL(
            tensor_args.valid_length_tensor->storage_type() == StorageType::DEVICE,
            "fused_lightning_select_kv: valid_length_tensor must be on device");
    }

    if (tensor_args.output_tensor.has_value()) {
        const auto& out = tensor_args.output_tensor.value();
        require_rank4_device(out, "output_tensor");
        const auto& out_shape = out.logical_shape();
        TT_FATAL(
            out.dtype() == tensor_args.kv_cache.dtype(),
            "fused_lightning_select_kv: output_tensor dtype {} must match kv_cache dtype {}",
            out.dtype(),
            tensor_args.kv_cache.dtype());
        TT_FATAL(
            out.layout() == tt::tt_metal::Layout::ROW_MAJOR,
            "fused_lightning_select_kv: output_tensor must be row-major (one kv row per page), got {}",
            out.layout());
        TT_FATAL(
            out.memory_config().memory_layout() == TensorMemoryLayout::INTERLEAVED,
            "fused_lightning_select_kv: output_tensor must be interleaved, got {}",
            out.memory_config());
        // One kv row per page, counted across the leading dims.
        TT_FATAL(
            out_shape[1] == kv_cache[1] && out_shape[-1] == kv_cache[-1],
            "fused_lightning_select_kv: output_tensor must be [B, {}, rows, {}], got {}",
            kv_cache[1],
            kv_cache[-1],
            out_shape);
        const uint32_t out_rows = out_shape[0] * out_shape[-2];
        const uint32_t last_row_end = args.output_row_offset + ((num_queries - 1) * args.output_row_stride) + args.k;
        TT_FATAL(
            last_row_end <= out_rows,
            "fused_lightning_select_kv: output_row_offset {} + (Sq - 1) * output_row_stride {} + k {} exceeds "
            "output_tensor rows {}",
            args.output_row_offset,
            args.output_row_stride,
            args.k,
            out_rows);
        TT_FATAL(
            num_queries == 1 || args.output_row_stride >= args.k,
            "fused_lightning_select_kv: output_row_stride {} must be at least k {} so query rows do not overlap",
            args.output_row_stride,
            args.k);
    } else {
        TT_FATAL(
            args.output_row_offset == 0,
            "fused_lightning_select_kv: output_row_offset {} needs an output_tensor",
            args.output_row_offset);
        TT_FATAL(
            args.output_row_stride == args.k,
            "fused_lightning_select_kv: output_row_stride {} needs an output_tensor (the default output is [Sq, 1, k, "
            "Dh])",
            args.output_row_stride);
    }

    TT_FATAL(
        tensor_args.new_kv_row.has_value() == tensor_args.new_kv_row_index.has_value(),
        "fused_lightning_select_kv: new_kv_row and new_kv_row_index must be given together");
    if (tensor_args.new_kv_row.has_value()) {
        const auto& row = tensor_args.new_kv_row.value();
        const auto& row_index = tensor_args.new_kv_row_index.value();
        require_rank4_device(row, "new_kv_row");
        TT_FATAL(
            row.dtype() == tensor_args.kv_cache.dtype(),
            "fused_lightning_select_kv: new_kv_row dtype {} must match kv_cache dtype {}",
            row.dtype(),
            tensor_args.kv_cache.dtype());
        TT_FATAL(
            row.layout() == tt::tt_metal::Layout::ROW_MAJOR &&
                row.memory_config().memory_layout() == TensorMemoryLayout::INTERLEAVED,
            "fused_lightning_select_kv: new_kv_row must be row-major interleaved");
        const uint32_t num_new_rows = row_index.logical_shape().volume();
        TT_FATAL(
            num_new_rows >= 1 && num_new_rows <= kMaxNewKvRows,
            "fused_lightning_select_kv: new_kv_row_index must hold 1 to {} indices, got {}",
            kMaxNewKvRows,
            row_index.logical_shape());
        TT_FATAL(
            row.logical_shape().volume() == num_new_rows * kv_cache[-1] && row.logical_shape()[-1] == kv_cache[-1],
            "fused_lightning_select_kv: new_kv_row must be {} [1, 1, 1, {}] rows (one per new_kv_row_index), got {}",
            num_new_rows,
            kv_cache[-1],
            row.logical_shape());
        TT_FATAL(
            row_index.storage_type() == StorageType::DEVICE,
            "fused_lightning_select_kv: new_kv_row_index must be on device");
        TT_FATAL(
            row_index.dtype() == DataType::INT32 && row_index.layout() == tt::tt_metal::Layout::ROW_MAJOR,
            "fused_lightning_select_kv: new_kv_row_index must be INT32 row-major");
        TT_FATAL(
            !tensor_args.page_table_tensor.is_sharded(),
            "fused_lightning_select_kv: new_kv_row needs an interleaved page_table_tensor");
    }

    const bool is_candidate_source = args.candidate_topk_blocks > 0;
    TT_FATAL(
        is_candidate_source == (args.candidate_block_size > 0),
        "fused_lightning_select_kv: candidate_topk_blocks ({}) and candidate_block_size ({}) must be given together",
        args.candidate_topk_blocks,
        args.candidate_block_size);
    if (tensor_args.num_keys_tensor.has_value()) {
        TT_FATAL(
            !is_candidate_source,
            "fused_lightning_select_kv: num_keys_tensor is for candidate-pool consumers, not the candidate source");
        const auto& num_keys = tensor_args.num_keys_tensor.value();
        TT_FATAL(
            num_keys.storage_type() == StorageType::DEVICE &&
                num_keys.memory_config().memory_layout() == TensorMemoryLayout::INTERLEAVED,
            "fused_lightning_select_kv: num_keys_tensor must be an interleaved device tensor");
        TT_FATAL(
            num_keys.dtype() == DataType::INT32 && num_keys.layout() == tt::tt_metal::Layout::ROW_MAJOR &&
                num_keys.logical_shape().volume() == num_queries,
            "fused_lightning_select_kv: num_keys_tensor must hold one INT32 row-major count per query row ({}), got "
            "{} {}",
            num_queries,
            num_keys.dtype(),
            num_keys.logical_shape());
    }
    if (is_candidate_source) {
        const uint32_t page_block_size = key_cache[-2];
        TT_FATAL(
            tt::constants::TILE_WIDTH % args.candidate_block_size == 0,
            "fused_lightning_select_kv: candidate_block_size {} must divide the {}-key score tile",
            args.candidate_block_size,
            tt::constants::TILE_WIDTH);
        TT_FATAL(
            page_block_size % args.candidate_block_size == 0,
            "fused_lightning_select_kv: candidate_block_size {} must divide the page block size {}",
            args.candidate_block_size,
            page_block_size);
        if (tensor_args.candidate_blocks_output.has_value()) {
            require_int32_rm_interleaved(
                tensor_args.candidate_blocks_output.value(),
                ttnn::Shape({num_queries, args.candidate_topk_blocks}),
                "candidate_blocks_output");
        }
        if (tensor_args.pool_count_output.has_value()) {
            require_int32_rm_interleaved(
                tensor_args.pool_count_output.value(), ttnn::Shape({num_queries}), "pool_count_output");
        }
    } else {
        TT_FATAL(
            !tensor_args.candidate_blocks_output.has_value() && !tensor_args.pool_count_output.has_value(),
            "fused_lightning_select_kv: candidate_blocks_output and pool_count_output need candidate source mode");
    }

    TT_FATAL(args.num_parts >= 1, "fused_lightning_select_kv: num_parts must be at least 1");
    TT_FATAL(
        (args.num_parts > 1) == tensor_args.part_index_tensor.has_value(),
        "fused_lightning_select_kv: part_index_tensor is given exactly when num_parts > 1, got num_parts {}",
        args.num_parts);
    if (args.num_parts > 1) {
        TT_FATAL(
            !tensor_args.candidate_blocks_output.has_value() && !tensor_args.pool_count_output.has_value(),
            "fused_lightning_select_kv: with num_parts > 1 merge_select_kv writes the candidate blocks and pool count");
        TT_FATAL(
            !tensor_args.output_tensor.has_value(),
            "fused_lightning_select_kv: with num_parts > 1 the op outputs candidates, not an output_tensor");
        require_int32_rm_interleaved(tensor_args.part_index_tensor.value(), ttnn::Shape({1}), "part_index_tensor");
    }
    if (tensor_args.row_table.has_value()) {
        require_int32_rm_interleaved(
            tensor_args.row_table.value(), ttnn::Shape({1, pt_shape[1] * key_cache[-2]}), "row_table");
    }
    if (tensor_args.row_mask_table.has_value()) {
        const auto& row_mask = tensor_args.row_mask_table.value();
        TT_FATAL(
            tensor_args.row_table.has_value() && !is_candidate_source,
            "fused_lightning_select_kv: row_mask_table is for a candidate-pool consumer (with a row_table)");
        TT_FATAL(
            row_mask.logical_shape().rank() == 2 && row_mask.logical_shape()[0] == 1,
            "fused_lightning_select_kv: row_mask_table must be [1, n], got {}",
            row_mask.logical_shape());
        const uint32_t max_keys = pt_shape[1] * key_cache[-2];
        const uint32_t num_masks = row_mask.logical_shape()[1];
        TT_FATAL(
            num_masks > 0 && max_keys % num_masks == 0 && key_cache[-2] % (max_keys / num_masks) == 0,
            "fused_lightning_select_kv: row_mask_table's {} entries must split the {} pool keys into groups that "
            "divide the page block size {}",
            num_masks,
            max_keys,
            key_cache[-2]);
        require_int32_rm_interleaved(row_mask, ttnn::Shape({1, num_masks}), "row_mask_table");
    }

    if (tensor_args.picks_output.has_value()) {
        TT_FATAL(
            !is_candidate_source && args.num_parts == 1,
            "fused_lightning_select_kv: picks_output is for the plain select (no candidate source, num_parts == 1)");
        TT_FATAL(args.k % 4 == 0, "fused_lightning_select_kv: picks_output needs k {} to be a multiple of 4", args.k);
        const auto& picks = tensor_args.picks_output.value();
        TT_FATAL(
            picks.storage_type() == StorageType::DEVICE && picks.dtype() == DataType::UINT32 &&
                picks.layout() == Layout::ROW_MAJOR &&
                picks.memory_config().memory_layout() == TensorMemoryLayout::HEIGHT_SHARDED &&
                picks.buffer()->buffer_type() == BufferType::L1 &&
                picks.memory_config().shard_spec()->grid == query_shard.grid &&
                picks.memory_config().shard_spec()->shape[0] == num_queries &&
                picks.memory_config().shard_spec()->shape[1] == kPicksHeaderWords + args.k,
            "fused_lightning_select_kv: picks_output must be UINT32 ROW_MAJOR HEIGHT_SHARDED in L1 on the query's grid "
            "with [{}, {}] shards, got {}",
            num_queries,
            kPicksHeaderWords + args.k,
            picks.memory_config());
    }

    // ---- the fused DSA indexer ----
    const bool fused = tensor_args.indexer_qkv_row.has_value();
    const int given = static_cast<int>(tensor_args.indexer_qkv_row.has_value()) +
                      static_cast<int>(tensor_args.indexer_wq_b.has_value()) +
                      static_cast<int>(tensor_args.indexer_k_norm.has_value()) +
                      static_cast<int>(tensor_args.indexer_cos.has_value()) +
                      static_cast<int>(tensor_args.indexer_sin.has_value()) +
                      static_cast<int>(tensor_args.indexer_trans.has_value());
    TT_FATAL(
        given == 0 || given == 6,
        "fused_lightning_select_kv: the indexer_* tensors (qkv_row, wq_b, k_norm, cos, sin, trans) go together");
    if (fused) {
        constexpr uint32_t T = tt::constants::TILE_WIDTH;
        const uint32_t d = key_cache[-1];
        const uint32_t ql = args.indexer_q_lora_rank;
        const uint32_t rope = args.indexer_rope_dim;
        TT_FATAL(!score_with_custom_mm, "fused_lightning_select_kv: the fused indexer is Wormhole only");
        TT_FATAL(num_queries == 1, "fused_lightning_select_kv: the fused indexer takes one query row");
        TT_FATAL(
            !tensor_args.new_kv_row.has_value() && !tensor_args.row_table.has_value() &&
                !tensor_args.page_table_row_tensor.has_value() && !tensor_args.row_mask_table.has_value() &&
                args.num_parts == 1 && args.candidate_topk_blocks == 0,
            "fused_lightning_select_kv: the fused indexer supports the plain select only");
        TT_FATAL(
            ql > 0 && ql % T == 0 && rope > 0 && rope % T == 0 && rope <= d && args.indexer_key_col % T == 0 &&
                num_heads % T == 0,
            "fused_lightning_select_kv: indexer q_lora {}, rope {}, key column {} and heads {} must be multiples of {} "
            "(rope <= D {})",
            ql,
            rope,
            args.indexer_key_col,
            num_heads,
            T,
            d);
        TT_FATAL(
            tensor_args.key_cache.memory_config().memory_layout() == TensorMemoryLayout::INTERLEAVED &&
                tensor_args.key_cache.dtype() == DataType::BFLOAT16,
            "fused_lightning_select_kv: the fused indexer writes a bf16 interleaved key_cache");
        const auto& row = tensor_args.indexer_qkv_row.value();
        const auto& row_shape = row.logical_shape();
        TT_FATAL(
            row.dtype() == DataType::BFLOAT16 && !row.is_sharded() &&
                row_shape[-1] >= args.indexer_key_col + d + num_heads && args.indexer_key_col >= ql &&
                (row.layout() == tt::tt_metal::Layout::TILE || row_shape[-2] == 1),
            "fused_lightning_select_kv: indexer_qkv_row must be an interleaved bf16 row holding q_a, the key at "
            "column {} and {} head weights after it, got {}",
            args.indexer_key_col,
            num_heads,
            row_shape);
        const auto& wq = tensor_args.indexer_wq_b.value();
        TT_FATAL(
            wq.layout() == tt::tt_metal::Layout::TILE && !wq.is_sharded() && wq.logical_shape()[-2] == ql &&
                wq.logical_shape()[-1] == num_heads * d,
            "fused_lightning_select_kv: indexer_wq_b must be an interleaved TILE [{}, {}], got {}",
            ql,
            num_heads * d,
            wq.logical_shape());
        const auto tile_bf16 = [](const Tensor& t, uint32_t width, const char* name) {
            TT_FATAL(
                t.layout() == tt::tt_metal::Layout::TILE && t.dtype() == DataType::BFLOAT16 && !t.is_sharded() &&
                    t.padded_shape()[-2] == tt::constants::TILE_HEIGHT && t.logical_shape()[-1] == width,
                "fused_lightning_select_kv: {} must be an interleaved bf16 TILE [32, {}], got {}",
                name,
                width,
                t.logical_shape());
        };
        tile_bf16(tensor_args.indexer_k_norm.value(), 2 * d, "indexer_k_norm");
        tile_bf16(tensor_args.indexer_cos.value(), rope, "indexer_cos");
        tile_bf16(tensor_args.indexer_sin.value(), rope, "indexer_sin");
        tile_bf16(tensor_args.indexer_trans.value(), T, "indexer_trans");
        TT_FATAL(
            tensor_args.query.dtype() == DataType::BFLOAT16 && tensor_args.head_weights.dtype() == DataType::BFLOAT16,
            "fused_lightning_select_kv: the fused indexer writes bf16 query / head_weights replicas");
        TT_FATAL(
            std::get<2>(
                get_compute_kernel_config_args(tensor_args.key_cache.device()->arch(), args.compute_kernel_config)),
            "fused_lightning_select_kv: the fused indexer needs fp32 destination accumulation");
    }
}

FusedLightningSelectKvDeviceOperation::spec_return_value_t FusedLightningSelectKvDeviceOperation::compute_output_specs(
    const operation_attributes_t& args, const tensor_args_t& tensor_args) {
    const auto& kv = tensor_args.kv_cache;
    const auto& kv_shape = kv.logical_shape();
    const auto& pt_shape = tensor_args.page_table_tensor.logical_shape();
    // One user (B == 1): its Sq query rows take the batch axis of the kv rows.
    const uint32_t num_queries = tensor_args.head_weights.logical_shape()[-2];
    const uint32_t max_keys = pt_shape[1] * tensor_args.key_cache.logical_shape()[-2];
    spec_return_value_t specs = {
        args.num_parts > 1
            ? tt::tt_metal::TensorSpec(
                  ttnn::Shape({1, 1, num_queries, 2 * args.k + 16 + 2 * args.candidate_topk_blocks}),
                  tt::tt_metal::TensorLayout(
                      DataType::INT32, tt::tt_metal::PageConfig(Layout::ROW_MAJOR), tt::tt_metal::MemoryConfig{}))
        : tensor_args.output_tensor.has_value()
            ? tensor_args.output_tensor->tensor_spec()
            : tt::tt_metal::TensorSpec(
                  ttnn::Shape({num_queries, kv_shape[1], args.k, kv_shape[3]}),
                  tt::tt_metal::TensorLayout(
                      kv.dtype(), tt::tt_metal::PageConfig(kv.layout()), args.output_mem_config)),
        // Per query row, one fp32 score per key the page table can address; only the first valid ones
        // are written.
        tt::tt_metal::TensorSpec(
            ttnn::Shape({1, 1, num_queries, max_keys}),
            tt::tt_metal::TensorLayout(
                DataType::FLOAT32, tt::tt_metal::PageConfig(Layout::ROW_MAJOR), tt::tt_metal::MemoryConfig{})),
    };
    if (args.candidate_topk_blocks > 0 && args.num_parts == 1) {
        const auto int32_spec = [](const ttnn::Shape& shape) {
            return tt::tt_metal::TensorSpec(
                shape,
                tt::tt_metal::TensorLayout(
                    DataType::INT32, tt::tt_metal::PageConfig(Layout::ROW_MAJOR), tt::tt_metal::MemoryConfig{}));
        };
        specs.push_back(
            tensor_args.candidate_blocks_output.has_value()
                ? tensor_args.candidate_blocks_output->tensor_spec()
                : int32_spec(ttnn::Shape({num_queries, args.candidate_topk_blocks})));
        specs.push_back(
            tensor_args.pool_count_output.has_value() ? tensor_args.pool_count_output->tensor_spec()
                                                      : int32_spec(ttnn::Shape({num_queries})));
    }
    return specs;
}

FusedLightningSelectKvDeviceOperation::tensor_return_value_t
FusedLightningSelectKvDeviceOperation::create_output_tensors(
    const operation_attributes_t& args, const tensor_args_t& tensor_args) {
    const auto specs = compute_output_specs(args, tensor_args);
    tensor_return_value_t outputs;
    outputs.push_back(
        tensor_args.output_tensor.has_value() ? tensor_args.output_tensor.value()
                                              : ttnn::create_device_tensor(specs[0], tensor_args.kv_cache.device()));
    outputs.push_back(ttnn::create_device_tensor(specs[1], tensor_args.kv_cache.device()));
    if (args.candidate_topk_blocks > 0 && args.num_parts == 1) {
        outputs.push_back(
            tensor_args.candidate_blocks_output.has_value()
                ? tensor_args.candidate_blocks_output.value()
                : ttnn::create_device_tensor(specs[2], tensor_args.kv_cache.device()));
        outputs.push_back(
            tensor_args.pool_count_output.has_value()
                ? tensor_args.pool_count_output.value()
                : ttnn::create_device_tensor(specs[3], tensor_args.kv_cache.device()));
    }
    return outputs;
}

}  // namespace ttnn::operations::experimental::deepseek::fused_lightning_select_kv

namespace ttnn::prim {

std::vector<ttnn::Tensor> fused_lightning_select_kv(
    const ttnn::Tensor& query,
    const ttnn::Tensor& key_cache,
    const ttnn::Tensor& head_weights,
    const ttnn::Tensor& kv_cache,
    const ttnn::Tensor& page_table_tensor,
    const ttnn::Tensor& cur_pos_tensor,
    uint32_t k,
    const std::optional<ttnn::Tensor>& valid_length_tensor,
    const std::optional<tt::tt_metal::MemoryConfig>& memory_config,
    const std::optional<const ttnn::DeviceComputeKernelConfig>& compute_kernel_config,
    const std::optional<ttnn::Tensor>& output_tensor,
    uint32_t output_row_offset,
    std::optional<uint32_t> output_row_stride,
    const std::optional<ttnn::Tensor>& new_kv_row,
    const std::optional<ttnn::Tensor>& new_kv_row_index,
    const std::optional<ttnn::Tensor>& num_keys_tensor,
    uint32_t candidate_topk_blocks,
    uint32_t candidate_block_size,
    const std::optional<ttnn::Tensor>& candidate_blocks_output,
    const std::optional<ttnn::Tensor>& pool_count_output,
    uint32_t num_parts,
    const std::optional<ttnn::Tensor>& part_index_tensor,
    const std::optional<ttnn::Tensor>& row_table,
    const std::optional<ttnn::Tensor>& page_table_row_tensor,
    const std::optional<ttnn::Tensor>& kv_page_table,
    const std::optional<ttnn::Tensor>& row_mask_table,
    const std::optional<ttnn::Tensor>& indexer_qkv_row,
    const std::optional<ttnn::Tensor>& indexer_wq_b,
    const std::optional<ttnn::Tensor>& indexer_k_norm,
    const std::optional<ttnn::Tensor>& indexer_cos,
    const std::optional<ttnn::Tensor>& indexer_sin,
    const std::optional<ttnn::Tensor>& indexer_trans,
    uint32_t indexer_q_lora_rank,
    uint32_t indexer_key_col,
    uint32_t indexer_rope_dim,
    float indexer_q_eps,
    float indexer_k_eps,
    const std::optional<ttnn::Tensor>& picks_output) {
    using OperationType =
        ttnn::operations::experimental::deepseek::fused_lightning_select_kv::FusedLightningSelectKvDeviceOperation;

    TT_FATAL(kv_cache.storage_type() == StorageType::DEVICE, "fused_lightning_select_kv: kv_cache must be on device");

    auto kernel_config = init_device_compute_kernel_config(
        kv_cache.device()->arch(),
        compute_kernel_config,
        tt::tt_metal::MathFidelity::HiFi4,
        /*default_approx_mode=*/false,
        /*default_fp32_acc=*/true,
        /*default_l1_acc=*/true);

    auto attrs = OperationType::operation_attributes_t{
        .k = k,
        .output_row_offset = output_row_offset,
        // Query rows sit back to back unless the caller lays them out (e.g. ring rows between them).
        .output_row_stride = output_row_stride.value_or(k),
        .candidate_topk_blocks = candidate_topk_blocks,
        .candidate_block_size = candidate_block_size,
        .num_parts = num_parts,
        // SDPA reads the gathered rows next, so they stay in L1 by default.
        .output_mem_config = memory_config.value_or(
            tt::tt_metal::MemoryConfig{tt::tt_metal::TensorMemoryLayout::INTERLEAVED, tt::tt_metal::BufferType::L1}),
        .compute_kernel_config = kernel_config,
        .indexer_q_lora_rank = indexer_q_lora_rank,
        .indexer_key_col = indexer_key_col,
        .indexer_rope_dim = indexer_rope_dim,
        .indexer_q_eps = indexer_q_eps,
        .indexer_k_eps = indexer_k_eps,
    };
    auto tensor_args = OperationType::tensor_args_t{
        .query = query,
        .key_cache = key_cache,
        .head_weights = head_weights,
        .kv_cache = kv_cache,
        .page_table_tensor = page_table_tensor,
        .cur_pos_tensor = cur_pos_tensor,
        .valid_length_tensor = valid_length_tensor,
        .output_tensor = output_tensor,
        .new_kv_row = new_kv_row,
        .new_kv_row_index = new_kv_row_index,
        .num_keys_tensor = num_keys_tensor,
        .candidate_blocks_output = candidate_blocks_output,
        .pool_count_output = pool_count_output,
        .part_index_tensor = part_index_tensor,
        .row_table = row_table,
        .page_table_row_tensor = page_table_row_tensor,
        .kv_page_table = kv_page_table,
        .row_mask_table = row_mask_table,
        .indexer_qkv_row = indexer_qkv_row,
        .indexer_wq_b = indexer_wq_b,
        .indexer_k_norm = indexer_k_norm,
        .indexer_cos = indexer_cos,
        .indexer_sin = indexer_sin,
        .indexer_trans = indexer_trans,
        .picks_output = picks_output,
    };
    return ttnn::device_operation::launch<OperationType>(attrs, tensor_args);
}

}  // namespace ttnn::prim
