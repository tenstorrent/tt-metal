// SPDX-FileCopyrightText: © 2024 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#include "sdpa_decode_device_operation.hpp"
#include "ttnn/operations/inkling_opt_in.hpp"

#include <bit>
#include <climits>
#include <cmath>
#include <cstdint>
#include <map>
#include <numeric>
#include <optional>
#include <string>

#include <tt-metalium/mesh/allocator.hpp>
#include <tt-metalium/memory/buffer/buffer.hpp>
#include <tt-metalium/data_formats/tile_constants.hpp>
#include <tt-metalium/vocabulary/hal_types.hpp>
#include <tt-metalium/workload/legacy/host_api.hpp>
#include <tt-metalium/workload/legacy/program_descriptors.hpp>
#include <tt-metalium/workload/legacy/tensor_accessor_args.hpp>
#include <tt-metalium/utils/math.hpp>
#include <tt-logger/tt-logger.hpp>
#include "ttnn/operation.hpp"
#include "ttnn/operations/nanbeige_opt_in.hpp"

using namespace tt;
using namespace tt::constants;
using namespace tt::tt_metal;

namespace ttnn::prim {

ProgramDescriptor SdpaDecodeDeviceOperation::create_descriptor(
    const operation_attributes_t& operation_attributes,
    const tensor_args_t& tensor_args,
    tensor_return_value_t& tensor_return_value) {
    // ========== Input Tensors ==========
    const auto& input_tensor_q = tensor_args.q;
    const auto& input_tensor_k = tensor_args.k;
    const auto& cur_pos_tensor = tensor_args.cur_pos_tensor;
    const auto& page_table_tensor = tensor_args.page_table_tensor;
    const auto& attn_mask = tensor_args.attn_mask;
    const auto& attention_sink = tensor_args.attention_sink;
    const auto& output_tensor = tensor_return_value;

    // ========== Operation Attributes ==========
    const bool use_mla = operation_attributes.use_mla.value_or(false);
    const bool is_causal = operation_attributes.is_causal;
    const auto& compute_kernel_config = operation_attributes.compute_kernel_config;
    const auto& program_config = operation_attributes.program_config;
    const uint32_t k_chunk_size = operation_attributes.k_chunk_size;
    const uint32_t head_dim_v = operation_attributes.head_dim_v.value_or(0);
    const auto& cur_pos_ids = operation_attributes.cur_pos;
    const float scale =
        operation_attributes.scale.value_or(1.0f / std::sqrt(static_cast<float>(input_tensor_q.padded_shape()[-1])));
    const uint32_t sliding_window_size = operation_attributes.sliding_window_size.value_or(0);
    // capacity_t is in TILE rows (= cache_position_modulo / TILE_HEIGHT); 0 = unbounded.
    // Validator enforces cache_position_modulo % effective_block_size == 0, so the
    // tile-aligned divide is exact. Sets the kernel's compile-time wrap modulus on
    // every page_table lookup so a bounded sliding-window cache can be indexed by
    // absolute positions.
    const uint32_t cache_position_modulo = operation_attributes.cache_position_modulo.value_or(0);
    const uint32_t capacity_t = cache_position_modulo / TILE_HEIGHT;
    const bool share_cache = operation_attributes.share_cache.value_or(false);
    // Speculative multi-position mode: Tg candidates per batch row (PNHt == Tg), each
    // row-tile carrying its own causal bound from cur_pos[cur_batch*Tg + j]. 0 = off. See
    // SdpaDecodeParams::spec_multi_pos_tiles.
    const uint32_t spec_multi_pos_tiles = operation_attributes.spec_multi_pos_tiles;
    const bool spec_multi_pos = spec_multi_pos_tiles > 0;
    // Packed spec mode (SdpaDecodeParams::spec_pack_heads): the group's Tg candidates x
    // spec_pack_heads q rows share ONE q tile, candidate j on rows [j*S, j*S + heads). The
    // compute then runs a single row-tile (PNHt = 1 below) and the reader / writer gather and
    // scatter the rows (kernel defines SPEC_PACK_HEADS / SPEC_PACK_STRIDE, set only here).
    const uint32_t spec_pack_heads = spec_multi_pos ? operation_attributes.spec_pack_heads : 0;
    const bool spec_packed = spec_pack_heads > 0;
    const uint32_t spec_pack_stride = spec_pack_heads + (spec_pack_heads % 2);

    // V tensor: use K if MLA (V is subset of K), otherwise require explicit V
    TT_FATAL(use_mla || tensor_args.v.has_value(), "V tensor must be provided when MLA is disabled.");
    const auto& input_tensor_v = tensor_args.v.value_or(input_tensor_k);

    // ========== Device ==========
    MeshDevice* device = input_tensor_q.device();

    // ========== Feature Flags ==========
    const bool is_paged_attention = page_table_tensor.has_value();
    const bool is_q_sharded = input_tensor_q.is_sharded();
    const bool is_output_sharded = output_tensor.is_sharded();
    const bool tilize_q = input_tensor_q.layout() == Layout::ROW_MAJOR;
    const bool use_cur_pos_tensor = cur_pos_tensor.has_value();
    const bool use_attention_mask = attn_mask.has_value();
    const bool use_attention_sink = attention_sink.has_value();
    // Softmax-statistics output (SdpaDecodeParams::return_stats). Off: no define, no extra
    // compile-time or runtime args, so the legacy kernels are byte-for-byte unchanged.
    const bool return_stats = operation_attributes.return_stats;
    TT_FATAL(
        return_stats == tensor_args.stats_output.has_value(), "return_stats requires a stats_output tensor");
    // ========== Tensor Shapes ==========
    auto q_shape = input_tensor_q.padded_shape();
    q_shape[2] = tt::round_up(q_shape[2], tt::constants::TILE_HEIGHT);
    const auto& q_shape_unpadded = input_tensor_q.logical_shape();
    const auto& k_shape = input_tensor_k.padded_shape();
    const auto& v_shape = input_tensor_v.padded_shape();

    // ========== Core Dimensions ==========
    // B = batch size, PNH = padded num Q heads, S = sequence length, DH = head dim
    //
    // With an active PagedCacheGeometryOverride, this call reads a K/V cache allocated
    // for a different layer's shape; Q's last dim drives DH. Without it, k_shape[3] is used
    // and the strict q.head_dim == k.head_dim check in validate keeps legacy callers
    // byte-identical. Overrides are rejected under MLA in validate; do not apply them when
    // use_mla is true (same asymmetry fix as chunked prefill).
    const auto& geo = operation_attributes.paged_cache_geometry;
    const bool apply_geometry_override = !use_mla && geo.active();
    uint32_t B = q_shape[1];
    uint32_t PNH = q_shape[2];
    uint32_t S = k_shape[2];
    uint32_t DH = apply_geometry_override ? q_shape[3] : k_shape[3];
    uint32_t vDH = use_mla ? head_dim_v : (apply_geometry_override ? q_shape[3] : v_shape[3]);
    uint32_t Bkv = k_shape[0];
    const uint32_t Bmask = attn_mask.has_value() ? attn_mask->padded_shape()[0] : Bkv;
    // num_kv_heads from the cache view by default, or from the explicit override
    // when an HMA cross-group caller is reading a buffer allocated for a different
    // layer's spec (e.g. Gemma4-26B-A4B sliding kv=8 cache read by a full kv=2
    // layer). The override drives the kernel's per-block stride and head-parallel
    // reduction grid the same way the legacy cache shape did.
    uint32_t num_kv_heads = apply_geometry_override ? geo.num_kv_heads : k_shape[1];
    TT_FATAL(num_kv_heads > 0, "num_kv_heads must be > 0");
    uint32_t num_q_heads = q_shape_unpadded[2];
    uint32_t page_block_size_t = 0;
    uint32_t q_heads_parallel_factor = 1;
    uint32_t original_block_size = 0;
    bool has_block_padding = false;

    // Handle paged attention sequence length
    if (is_paged_attention) {
        B = page_table_tensor->is_sharded() ? page_table_tensor->padded_shape()[0] /
                                                  page_table_tensor->memory_config().shard_spec()->grid.num_cores()
                                            : page_table_tensor->padded_shape()[0];
        uint32_t block_size = apply_geometry_override ? geo.block_size : k_shape[2];
        // original_block_size gates the sub-tile padding mask. With an override active,
        // validate already enforces it's a multiple of TILE_HEIGHT (no padding path).
        original_block_size = apply_geometry_override ? block_size : input_tensor_k.logical_shape()[2];
        page_block_size_t = block_size / TILE_HEIGHT;
        // kv_seq_len = max_num_blocks_per_seq * effective block_size.
        S = page_table_tensor.value().padded_shape()[-1] * block_size;
        has_block_padding = original_block_size < TILE_HEIGHT;
    }
    TT_FATAL(B > 0, "SDPA decode batch size must be > 0");

    // ========== Q Sharding & MLA Parallelization ==========
    // Q is "locally available" when sharded for MLA with data replicated across all worker cores.
    //   Replicated layout:   Q shape = (1, 1, B * num_q_heads * num_cores_per_head, D) — batch folded into dim 2.
    //   Non-replicated layout: Q shape = (1, B, num_q_heads, D) — batch in dim 1.
    bool q_locally_available = false;
    if (is_q_sharded && use_mla) {
        const uint32_t q_shard_height = input_tensor_q.memory_config().shard_spec()->shape[0];
        const uint32_t max_cores = program_config.has_value() ? program_config->max_cores_per_head_batch : 16;
        const uint32_t num_q_shards = input_tensor_q.memory_config().shard_spec()->grid.num_cores();
        const uint32_t num_groups = num_q_shards / max_cores;
        q_heads_parallel_factor = num_groups / B;
        q_locally_available = (q_shape[2] == B * q_shard_height * q_heads_parallel_factor * max_cores);
        if (q_locally_available) {
            num_q_heads = q_heads_parallel_factor * q_shard_height;
            PNH = num_q_heads;
        } else {
            q_heads_parallel_factor = std::max(1u, (num_q_heads + q_shard_height - 1) / q_shard_height);
        }
        B *= q_heads_parallel_factor;
        TT_FATAL(
            q_heads_parallel_factor == 1 || num_kv_heads == 1,
            "Q head parallelization (factor={}) requires num_kv_heads=1, got {}",
            q_heads_parallel_factor,
            num_kv_heads);
    }
    if (share_cache) {
        TT_FATAL(B % Bkv == 0, "Batch dim in Q must be divisible by batch dim in KV if sharing cache");
    }

    // ========== Tile Dimensions ==========
    const uint32_t St = S / TILE_HEIGHT;
    const uint32_t DHt = DH / TILE_WIDTH;
    const uint32_t vDHt = vDH / TILE_WIDTH;
    // Q row-tiles per batch row. In packed spec mode the compute works on one packed row-tile.
    const uint32_t PNHt_q = PNH / q_heads_parallel_factor / TILE_HEIGHT;
    const uint32_t PNHt = spec_packed ? 1u : PNHt_q;
    const uint32_t Sk_chunk_t = k_chunk_size / TILE_HEIGHT;

    if (return_stats) {
        // The writer scatters stats rows to page (cur_batch * PNHt + head_tile) * 2 + {0: M, 1: L}
        // of the stats tensor, so its geometry must be exactly [1, B, PNHt*32, 64] in tiles.
        const auto& stats_padded = tensor_args.stats_output->padded_shape();
        TT_FATAL(q_heads_parallel_factor == 1, "return_stats requires q_heads_parallel_factor == 1");
        TT_FATAL(!is_output_sharded, "return_stats requires an interleaved output");
        TT_FATAL(
            stats_padded[0] == 1 && stats_padded[1] == B && stats_padded[2] == PNHt * TILE_HEIGHT &&
                stats_padded[3] == 2 * TILE_WIDTH,
            "stats_output padded shape {} does not match [1, {}, {}, {}]",
            stats_padded,
            B,
            PNHt * TILE_HEIGHT,
            2 * TILE_WIDTH);
    }

    // ========== Grid & Core Configuration ==========
    CoreCoord grid_size = program_config.has_value() ? program_config->compute_with_storage_grid_size
                                                     : device->compute_with_storage_grid_size();
    const uint32_t num_cores_available = grid_size.x * grid_size.y;
    const uint32_t num_cores_in_grid =
        device->compute_with_storage_grid_size().x * device->compute_with_storage_grid_size().y;

    bool on_subcoregrid = false;
    CoreRangeSet core_grid;
    if (program_config.has_value() && program_config->sub_core_grids.has_value()) {
        core_grid = program_config->sub_core_grids.value();
        TT_FATAL(
            core_grid.num_cores() == num_cores_available,
            "sub_core_grids cores ({}) must match compute_with_storage_grid_size ({})",
            core_grid.num_cores(),
            num_cores_available);
        on_subcoregrid = true;
    } else {
        core_grid = CoreRangeSet(std::vector{CoreRange({0, 0}, {grid_size.x - 1, grid_size.y - 1})});
    }

    TT_FATAL(
        num_cores_available <= num_cores_in_grid,
        "Cores available ({}) exceeds grid size ({})",
        num_cores_available,
        num_cores_in_grid);
    TT_FATAL(num_cores_available >= B, "Cores available ({}) must be >= batch size ({})", num_cores_available, B);

    // ========== Core Allocation ==========
    const uint32_t max_cores_per_head = program_config.has_value()
                                            ? program_config->max_cores_per_head_batch
                                            : std::min<uint32_t>(num_cores_available, 1u << MAX_TREE_REDUCTION_ROUNDS);
    TT_FATAL(max_cores_per_head > 0, "max_cores_per_head_batch must be > 0");
    const uint32_t max_num_cores_for_compute = max_cores_per_head * B * num_kv_heads;
    const uint32_t num_cores_per_batch_uncapped = std::min(num_cores_available, max_num_cores_for_compute) / B;
    const uint32_t num_cores_per_head = std::max(1u, num_cores_per_batch_uncapped / num_kv_heads);
    uint32_t num_heads_per_core =
        std::max(1u, static_cast<uint32_t>(std::ceil(static_cast<float>(num_kv_heads) / num_cores_per_batch_uncapped)));
    while (num_kv_heads % num_heads_per_core != 0) {
        num_heads_per_core++;
    }
    const uint32_t num_cores_per_batch = num_cores_per_head * num_kv_heads / num_heads_per_core;
    const uint32_t num_reducer_cores = num_kv_heads * B / num_heads_per_core;
    const uint32_t num_output_cores = B;
    const uint32_t num_active_cores = num_cores_per_head * num_kv_heads * B / num_heads_per_core;

    // ========== Compute Kernel Config ==========
    auto [math_fidelity, math_approx_mode, fp32_dest_acc_en, packer_l1_acc, dst_full_sync_en] =
        get_compute_kernel_config_args(device->arch(), compute_kernel_config);
    const bool exp_approx_mode = program_config.has_value() && program_config->exp_approx_mode.has_value()
                                     ? program_config->exp_approx_mode.value()
                                     : true;

    // Narrow exact paged-decode repair; keep row-major, speculative, masked,
    // windowed, MLA and legacy precision paths unchanged. A softmax-statistics decode (return_stats, a new
    // argument only inkling_2_mini passes; its stats are bf16) keeps its own program.
    const bool fp32_decode_state =
        ttnn::nanbeige::precision() && device->arch() == tt::ARCH::BLACKHOLE && fp32_dest_acc_en && !math_approx_mode && !exp_approx_mode &&
        is_causal && is_paged_attention && !tilize_q && !spec_multi_pos && !use_mla && !apply_geometry_override &&
        !use_attention_sink && !use_attention_mask && sliding_window_size == 0 && !has_block_padding &&
        !return_stats && input_tensor_q.dtype() == DataType::BFLOAT16 && input_tensor_k.dtype() == input_tensor_v.dtype() &&
        (input_tensor_k.dtype() == DataType::BFLOAT16 || input_tensor_k.dtype() == DataType::BFLOAT8_B) &&
        (output_tensor.dtype() == DataType::BFLOAT16 || output_tensor.dtype() == DataType::FLOAT32);

    // ========== Buffer Pointers & Metadata ==========
    auto* q_buffer = input_tensor_q.buffer();
    auto* k_buffer = input_tensor_k.buffer();
    auto* v_buffer = input_tensor_v.buffer();
    auto* out_buffer = output_tensor.buffer();
    Buffer* stats_buffer = return_stats ? tensor_args.stats_output->buffer() : nullptr;

    // Optional tensor buffers and metadata
    Buffer* cur_pos_buffer = use_cur_pos_tensor ? cur_pos_tensor.value().buffer() : nullptr;
    Buffer* page_table_buffer = is_paged_attention ? page_table_tensor.value().buffer() : nullptr;
    const bool is_cur_pos_tensor_sharded = use_cur_pos_tensor && cur_pos_tensor.value().is_sharded();
    const bool is_page_table_sharded = is_paged_attention && page_table_tensor.value().is_sharded();
    const uint32_t cur_pos_stick_size = cur_pos_buffer ? cur_pos_buffer->aligned_page_size() : 0;
    const uint32_t page_table_stick_size = page_table_buffer ? page_table_buffer->aligned_page_size() : 0;
    const tt::DataFormat cur_pos_df = use_cur_pos_tensor
                                          ? tt_metal::datatype_to_dataformat_converter(cur_pos_tensor.value().dtype())
                                          : tt::DataFormat::Invalid;
    const tt::DataFormat page_table_df =
        is_paged_attention ? tt_metal::datatype_to_dataformat_converter(page_table_tensor.value().dtype())
                           : tt::DataFormat::Invalid;

    // ========== Tree Reduction Setup ==========
    // For n cores, need ceil(log2(n)) rounds
    const uint32_t num_tree_reduction_rounds = num_cores_per_head > 1 ? 32 - __builtin_clz(num_cores_per_head - 1) : 0;
    TT_FATAL(
        num_tree_reduction_rounds <= MAX_TREE_REDUCTION_ROUNDS,
        "Tree reduction max {} rounds ({} cores/head), got {} cores/head",
        MAX_TREE_REDUCTION_ROUNDS,
        1 << MAX_TREE_REDUCTION_ROUNDS,
        num_cores_per_head);
    TT_FATAL(
        (num_cores_per_head >= 1 && num_heads_per_core == 1) || (num_cores_per_head == 1 && num_heads_per_core >= 1),
        "Invalid core assignment: cores_per_head={}, heads_per_core={}",
        num_cores_per_head,
        num_heads_per_core);

    // ========== Group Indexing Mode ==========
    // A core group can be laid out in either row-major or column-major order on the core grid.
    // By default core groups are laid out in row-major order. But when Q heads is parallelized,
    // column-major group indexing is used to keep batch groups spatially close for efficient K multicast along columns.
    // Without replicated Q the reader fetches Q from the group's output core, so Q shards must already sit there.
    auto col_major_layout_possible = [&]() -> bool {
        if (q_heads_parallel_factor <= 1 || grid_size.y < num_cores_per_head || on_subcoregrid) {
            return false;
        }
        if (q_locally_available) {
            return true;
        }
        if (!is_q_sharded || num_heads_per_core != 1 || grid_size.x % num_cores_per_head != 0 ||
            num_active_cores % num_cores_per_head != 0) {
            return false;
        }
        const uint32_t groups = num_active_cores / num_cores_per_head;
        const uint32_t groups_per_row = grid_size.x / num_cores_per_head;
        if (groups != B || groups % groups_per_row != 0) {
            return false;
        }
        const uint32_t rows = groups / groups_per_row;
        if (rows % q_heads_parallel_factor != 0) {
            return false;
        }
        const auto& shard_spec = input_tensor_q.memory_config().shard_spec().value();
        const auto shard_cores =
            corerange_to_cores(shard_spec.grid, B, shard_spec.orientation == tt::tt_metal::ShardOrientation::ROW_MAJOR);
        if (shard_cores.size() != B) {
            return false;
        }
        for (uint32_t cb = 0; cb < B; ++cb) {
            if (shard_cores[cb] != CoreCoord{(cb / rows) * num_cores_per_head, cb % rows}) {
                return false;
            }
        }
        return true;
    };
    const bool use_col_major_group_indexing = col_major_layout_possible();
    uint32_t num_group_rows = 0;
    uint32_t num_group_cols = 0;
    uint32_t num_groups_total = 0;
    if (use_col_major_group_indexing) {
        num_groups_total = num_active_cores / num_cores_per_head;
        num_group_rows = grid_size.x / num_cores_per_head;
        TT_FATAL(
            num_group_rows > 0,
            "grid_size.x ({}) must be at least num_cores_per_head ({}) for column major core groups",
            grid_size.x,
            num_cores_per_head);
        num_group_cols = num_groups_total / num_group_rows;
        TT_FATAL(
            num_group_cols % q_heads_parallel_factor == 0,
            "num_group_cols must be divisible by q_heads_parallel_factor");
        TT_FATAL(
            num_heads_per_core == 1, "Column major allocation of core groups is only supported for num kv heads = 1");
        TT_FATAL(
            num_active_cores % num_cores_per_head == 0,
            "num_active_cores must be divisible by num_cores_per_head for even distribution.");
        TT_FATAL(grid_size.x % num_cores_per_head == 0, "grid_size.x must be divisible by num_cores_per_head");
        TT_FATAL(
            num_groups_total == B,
            "num_groups_total must be equal to B (for q heads parallel factor > 1, B is number of virtual batches)");
        TT_FATAL(
            num_group_cols * num_group_rows == num_groups_total,
            "num_group_cols * num_group_rows must be equal to num_groups_total");
    }

    // ========== Core Group Assignment ==========
    // Core layout depends on sharding and indexing mode:
    // - Spatial indexing: simple linear order, spatial index computes batch/head from 2D position
    // - Q-sharded (no spatial): reorder so reducers at i % num_cores_per_batch == 0
    // - Neither: simple linear order with linear indexing
    std::vector<CoreCoord> core_group;
    std::vector<CoreCoord> core_group_idle;
    core_group.reserve(num_active_cores);
    core_group_idle.reserve(num_cores_available - num_active_cores);

    if (on_subcoregrid) {
        TT_FATAL(is_q_sharded || is_output_sharded, "Subcoregrids require sharded Q or output");
        auto cores_vec = corerange_to_cores(core_grid, num_cores_available, true);
        uint32_t reducer_idx = 0, worker_idx = num_output_cores;
        for (uint32_t i = 0; i < num_cores_available; ++i) {
            bool is_reducer = (i % num_cores_per_batch == 0) && (reducer_idx < num_output_cores);
            CoreCoord core = is_reducer ? cores_vec[reducer_idx++] : cores_vec[worker_idx++];
            (i < num_active_cores ? core_group : core_group_idle).push_back(core);
        }
    } else if ((is_q_sharded || is_output_sharded) && !use_col_major_group_indexing) {
        // Q/output sharded without row major group assignment: reorder cores so reducers are at batch boundaries
        // This ensures i % num_cores_per_batch == 0 identifies output/reducer cores
        uint32_t reducer_idx = 0, worker_idx = num_output_cores;
        for (uint32_t i = 0; i < num_cores_available; ++i) {
            CoreCoord core;
            if ((i % num_cores_per_batch == 0) && (reducer_idx < num_output_cores)) {
                core = {reducer_idx % grid_size.x, reducer_idx / grid_size.x};
                reducer_idx++;
            } else {
                core = {worker_idx % grid_size.x, worker_idx / grid_size.x};
                worker_idx++;
            }
            (i < num_active_cores ? core_group : core_group_idle).push_back(core);
        }
    } else {
        // Q in DRAM, no sharding: simple linear assignment
        for (uint32_t i = 0; i < num_cores_available; ++i) {
            CoreCoord core = {i % grid_size.x, i / grid_size.x};
            (i < num_active_cores ? core_group : core_group_idle).push_back(core);
        }
    }

    // ========== Physical Core Coordinate Maps ==========
    // Col-major group index for reducer/output cores
    // Guard: if num_cores_per_head > grid_size.x, groups don't fit in a row, so clamp to 1
    auto get_col_major_group_idx = [&](uint32_t row_major_idx) -> uint32_t {
        uint32_t group_row = row_major_idx / num_group_rows;
        uint32_t group_col = row_major_idx % num_group_rows;
        return (group_col * num_group_cols) + group_row;
    };

    // Reducer cores (one per KV head group)
    // With num_kv_heads=1, num_reducer_cores = B = num_output_cores (one reducer per batch)
    std::vector<uint32_t> reduce_core_physical_xs(num_reducer_cores);
    std::vector<uint32_t> reduce_core_physical_ys(num_reducer_cores);
    uint32_t reducer_count = 0;
    for (uint32_t i = 0; i < num_active_cores; ++i) {
        if (i % num_cores_per_head != 0) {
            continue;
        }
        auto physical = device->worker_core_from_logical_core(core_group[i]);
        // Reducer index: for single KV head case, reducer index = batch index
        // For multi KV head, would need: batch * num_kv_heads + head_within_batch
        uint32_t idx = use_col_major_group_indexing ? get_col_major_group_idx(reducer_count) : reducer_count;
        TT_FATAL(idx < num_reducer_cores, "Reducer spatial index {} out of bounds (max {})", idx, num_reducer_cores);
        reduce_core_physical_xs[idx] = physical.x;
        reduce_core_physical_ys[idx] = physical.y;
        reducer_count++;
    }

    // Output cores (one per batch)
    std::vector<uint32_t> output_core_physical_xs(num_output_cores);
    std::vector<uint32_t> output_core_physical_ys(num_output_cores);
    uint32_t output_count = 0;
    for (uint32_t i = 0; i < num_active_cores; ++i) {
        if (i % num_cores_per_batch != 0) {
            continue;
        }
        auto physical = device->worker_core_from_logical_core(core_group[i]);
        uint32_t idx = use_col_major_group_indexing ? get_col_major_group_idx(output_count) : output_count;
        TT_FATAL(idx < num_output_cores, "Output spatial index {} out of bounds (max {})", idx, num_output_cores);
        output_core_physical_xs[idx] = physical.x;
        output_core_physical_ys[idx] = physical.y;
        output_count++;
    }

    // All active cores (for tree reduction lookups)
    std::vector<uint32_t> reduction_group_core_xs;
    std::vector<uint32_t> reduction_group_core_ys;
    reduction_group_core_xs.reserve(num_active_cores);
    reduction_group_core_ys.reserve(num_active_cores);
    for (uint32_t i = 0; i < num_active_cores; ++i) {
        auto physical = device->worker_core_from_logical_core(core_group[i]);
        reduction_group_core_xs.push_back(physical.x);
        reduction_group_core_ys.push_back(physical.y);
    }

    log_debug(
        tt::LogOp,
        "Column-major group indexing: enabled={}, cores_per_head={}, groups_per_row={}",
        use_col_major_group_indexing,
        num_cores_per_head,
        num_group_rows);

    // ========== Compute Configuration ==========
    const uint32_t dst_size = fp32_dest_acc_en ? 4 : 8;
    // Spec mode multiplies every Q-shaped CB (q, qk_im, out_im, out_accumulate, mask, ...)
    // by PNHt == T, so the K/V/mask/qk CBs — the only ones that scale with the chunk size —
    // are capped to keep the per-core L1 footprint in range. 4 tiles = 128 KV positions per
    // chunk; the hard L1 check after CB creation reports the exact numbers if T and
    // max_cores_per_head_batch still push the total over budget.
    constexpr uint32_t kSpecMaxDynamicChunkTiles = 4;
    const uint32_t max_dynamic_chunk_size = spec_multi_pos ? std::min(dst_size, kSpecMaxDynamicChunkTiles) : dst_size;
    const uint32_t Sk_chunk_t_cb_size = Sk_chunk_t == 0 ? max_dynamic_chunk_size : Sk_chunk_t;

    // Matmul block/subblock configuration for QK
    const uint32_t qk_in0_block_w = DHt;
    uint32_t qk_out_subblock_w = 0, qk_out_subblock_h = 0, qk_in0_num_subblocks = 0, qk_in1_num_subblocks = 0;
    // matmul_blocks() walks in0 as in0_num_subblocks blocks of subblock_h row-tiles, so the
    // subblock height MUST divide PNHt — otherwise PNHt / subblock_h truncates and the tail
    // row-tiles are never produced (the output CB is reserved for M*N tiles but only
    // in0_num_subblocks*subblock_h*N are pushed). Every configuration that reaches here today
    // has a power-of-2 PNHt, for which the divisor search below exits immediately and the
    // values are unchanged; spec multi-position mode makes PNHt == T, which is 7 or 11 as
    // often as not.
    auto largest_divisor_at_most = [](uint32_t n, uint32_t cap) {
        uint32_t h = std::min(n, cap);
        while (h > 1 && n % h != 0) {
            h--;
        }
        return h;
    };
    if (Sk_chunk_t > 0) {
        qk_out_subblock_w = std::min(Sk_chunk_t, dst_size);
        qk_out_subblock_h =
            (qk_out_subblock_w == Sk_chunk_t) ? largest_divisor_at_most(PNHt, dst_size / qk_out_subblock_w) : 1;
        qk_in0_num_subblocks = PNHt / qk_out_subblock_h;
        qk_in1_num_subblocks = Sk_chunk_t / qk_out_subblock_w;
    }

    // Matmul block/subblock configuration for output (QK * V)
    uint32_t out_in0_block_w = Sk_chunk_t > 0 ? Sk_chunk_t : 0;
    // The subblock width must divide vDHt for the same reason: vDHt / subblock_w truncates otherwise.
    const uint32_t out_out_subblock_w = largest_divisor_at_most(vDHt, dst_size);
    // Same divisibility requirement as the QK subblock height above.
    const uint32_t out_out_subblock_h =
        (out_out_subblock_w == vDHt) ? largest_divisor_at_most(PNHt, dst_size / out_out_subblock_w) : 1;
    const uint32_t out_in0_num_subblocks = PNHt / out_out_subblock_h;
    const uint32_t out_in1_num_subblocks = vDHt / out_out_subblock_w;

    // DHT_GRANULARITY chunks the vDHt-wide normalisation loops, so it must divide vDHt (and DHt).
    const uint32_t dht_granularity = largest_divisor_at_most(std::gcd(DHt, vDHt), dst_size);

    // ========== Tile Counts for Circular Buffers ==========
    const uint32_t q_tiles = PNHt * DHt;
    const uint32_t k_tiles = Sk_chunk_t_cb_size * DHt * 2;   // double buffer
    const uint32_t v_tiles = Sk_chunk_t_cb_size * vDHt * 2;  // double buffer
    const uint32_t qk_tiles = PNHt * Sk_chunk_t_cb_size;
    const uint32_t out_tiles = PNHt * vDHt;
    const uint32_t scale_tiles = 1;
    const uint32_t statistics_tiles = PNHt;
    // c_19 staging for the tree reduction is indexed by ROUND (block_offset =
    // round * (out_chunk_tiles + 2*PNHt)), so only num_tree_reduction_rounds blocks are
    // ever addressed; the (num_cores_per_head - 1) sizing is legacy over-provisioning from
    // the pre-tree-reduction flat gather. Legacy sizing is kept verbatim off the spec path;
    // in spec mode each block is T times larger and the over-provisioning alone would blow
    // L1 (110 tiles/block * 63 blocks = 14 MB at T=11, 64 cores/head).
    const uint32_t intermed_output_blocks = (spec_multi_pos || fp32_decode_state)
                                                ? std::min(num_cores_per_head - 1, num_tree_reduction_rounds)
                                                : (num_cores_per_head - 1);
    const uint32_t intermed_output_tiles = (out_tiles + 2 * PNHt) * intermed_output_blocks;

    // ========== Data Formats ==========
    const tt::DataFormat q_df = tt_metal::datatype_to_dataformat_converter(input_tensor_q.dtype());
    const tt::DataFormat k_df = tt_metal::datatype_to_dataformat_converter(input_tensor_k.dtype());
    const tt::DataFormat v_df = tt_metal::datatype_to_dataformat_converter(input_tensor_v.dtype());
    const tt::DataFormat out_df = tt_metal::datatype_to_dataformat_converter(output_tensor.dtype());
    const tt::DataFormat mask_df = use_attention_mask
                                       ? tt_metal::datatype_to_dataformat_converter(attn_mask.value().dtype())
                                       : tt::DataFormat::Float16_b;
    const tt::DataFormat scalar_df =
        (input_tensor_q.dtype() == DataType::FLOAT32) ? tt::DataFormat::Float32 : tt::DataFormat::Float16_b;
    // Scores/P and every local/transport O/M/L buffer share full FP32 storage.
    // P retains default TF32 FPU intake for P@V; state-only buffers bypass Src.
    const tt::DataFormat im_df = fp32_decode_state ? tt::DataFormat::Float32 : tt::DataFormat::Float16_b;
    const tt::DataFormat stats_df = im_df;
    // Opt-in (TTNN_INKLING_PRECISION=1, set by agentic-models inkling_2_mini in its own serving process):
    // QK scores (cb_qk_im: matmul output, mask add, row max, exp in place, PV operand) in fp32 when the dest
    // accumulates in fp32, as the prefill SDPA does (sdpa_program_factory qk_im_df): bf16 scores round each
    // logit by |s| 2^-9 before the softmax. Unset, cb_qk_im stays at im_df and no define is added. Where the
    // Nanbeige FP32 decode state applies (its scores are already fp32), that program is kept as it is.
    const bool qk_fp32 = fp32_dest_acc_en && ttnn::inkling::precision() && !fp32_decode_state;
    const tt::DataFormat qk_im_df = qk_fp32 ? tt::DataFormat::Float32 : im_df;

    // ========== Tile Configurations ==========
    const auto half_tile = tt::tt_metal::Tile({16, 32});
    const auto full_tile = tt::tt_metal::Tile({32, 32});
    // Exact exp currently requires full RC tiles in the shared SFPU helper.
    // Keep the half-tile optimization for legacy approximate/non-FP32 paths.
    // A return_stats decode (never the FP32 decode state, see above) keeps the tile choice it was validated with.
    const bool exact_exp_full_tile =
        ttnn::nanbeige::precision() && device->arch() == tt::ARCH::BLACKHOLE && fp32_dest_acc_en && !exp_approx_mode && is_causal &&
        !return_stats;
    const bool use_half_tile =
        is_causal && num_q_heads <= 16 && q_df == tt::DataFormat::Float16_b && !exact_exp_full_tile;
    if (spec_multi_pos) {
        // The mask generator writes one full 32x32 tile per (candidate, k-column) pair and
        // the writer's MQA full-tile output branch assumes full tiles, so half tiles must be
        // off. num_q_heads = T*32 > 16 already forces this; assert rather than assume.
        TT_FATAL(!use_half_tile, "spec_multi_pos_tiles requires full 32x32 tiles, but use_half_tile was selected");
        TT_FATAL(B >= 1, "spec_multi_pos_tiles requires B >= 1, got {}", B);
        TT_FATAL(num_kv_heads == 1, "spec_multi_pos_tiles requires num_kv_heads == 1, got {}", num_kv_heads);
        TT_FATAL(is_causal, "spec_multi_pos_tiles requires is_causal");
        TT_FATAL(is_paged_attention, "spec_multi_pos_tiles requires paged attention");
        TT_FATAL(use_cur_pos_tensor, "spec_multi_pos_tiles requires a cur_pos tensor");
        TT_FATAL(!is_q_sharded, "spec_multi_pos_tiles requires an unsharded Q tensor");
        TT_FATAL(sliding_window_size == 0, "spec_multi_pos_tiles is not supported with a sliding window");
        TT_FATAL(!use_mla, "spec_multi_pos_tiles is not supported with MLA");
        TT_FATAL(!use_attention_mask, "spec_multi_pos_tiles is not supported with an explicit attention mask");
        TT_FATAL(
            PNHt_q == spec_multi_pos_tiles,
            "spec_multi_pos_tiles={} must equal PNHt={} (one 32-row Q tile per candidate)",
            spec_multi_pos_tiles,
            PNHt_q);
        TT_FATAL(q_heads_parallel_factor == 1, "spec_multi_pos_tiles requires q_heads_parallel_factor == 1");
        TT_FATAL(num_heads_per_core == 1, "spec_multi_pos_tiles requires num_heads_per_core == 1");
        // The mask CB is now push/pop cycled (one block per masked chunk) instead of pushed
        // once, so its write pointer wraps. A power-of-2 capacity guarantees every possible
        // dynamic chunk size (also a power of 2, capped at Sk_chunk_t_cb_size) divides the
        // capacity exactly, so no mask block ever straddles the wrap point.
        TT_FATAL(
            (Sk_chunk_t_cb_size & (Sk_chunk_t_cb_size - 1)) == 0,
            "spec_multi_pos_tiles requires a power-of-2 k chunk size in tiles, got {}",
            Sk_chunk_t_cb_size);
    }
    const auto q_tile = use_half_tile ? half_tile : full_tile;
    const auto k_tile = full_tile;
    const auto v_tile = full_tile;
    const auto mask_tile = use_half_tile ? half_tile : full_tile;
    const auto out_tile = full_tile;
    const auto scalar_tile = use_half_tile ? half_tile : full_tile;
    const auto im_tile = use_half_tile ? half_tile : full_tile;
    const auto stats_tile = use_half_tile ? half_tile : full_tile;
    const uint32_t q_tile_size = q_tile.get_tile_size(q_df);
    const uint32_t k_tile_size = k_tile.get_tile_size(k_df);
    const uint32_t v_tile_size = v_tile.get_tile_size(v_df);
    const uint32_t mask_tile_size = mask_tile.get_tile_size(mask_df);
    const uint32_t out_tile_size = out_tile.get_tile_size(out_df);
    const uint32_t scalar_tile_size = scalar_tile.get_tile_size(scalar_df);
    const uint32_t im_tile_size = im_tile.get_tile_size(im_df);
    const uint32_t qk_im_tile_size = im_tile.get_tile_size(qk_im_df);
    const uint32_t stats_tile_size = stats_tile.get_tile_size(stats_df);

    // ========== Debug Logging ==========
    log_debug(tt::LogOp, "Dimensions: B={}, PNH={}, S={}, DH={}, vDH={}, Bkv={}", B, PNH, S, DH, vDH, Bkv);
    log_debug(tt::LogOp, "Tiles: St={}, DHt={}, vDHt={}, PNHt={}, Sk_chunk_t={}", St, DHt, vDHt, PNHt, Sk_chunk_t);
    log_debug(
        tt::LogOp, "Heads: kv={}, q={}, q_parallel_factor={}", num_kv_heads, num_q_heads, q_heads_parallel_factor);
    log_debug(
        tt::LogOp,
        "Cores: available={}, active={}, per_batch={}, per_head={}, reducers={}, outputs={}",
        num_cores_available,
        num_active_cores,
        num_cores_per_batch,
        num_cores_per_head,
        num_reducer_cores,
        num_output_cores);
    log_debug(tt::LogOp, "Tree reduction: {} rounds", num_tree_reduction_rounds);
    log_debug(
        tt::LogOp,
        "Flags: paged={}, q_sharded={}, q_local={}, mask={}, sink={}, half_tile={}",
        is_paged_attention,
        is_q_sharded,
        q_locally_available,
        use_attention_mask,
        use_attention_sink,
        use_half_tile);

    // Print reducer core coordinates
    log_debug(tt::LogOp, "Reducer cores ({}):", num_reducer_cores);
    for (uint32_t i = 0; i < num_reducer_cores; ++i) {
        log_debug(
            tt::LogOp, "  reducer[{}]: physical=({}, {})", i, reduce_core_physical_xs[i], reduce_core_physical_ys[i]);
    }

    // Print output core coordinates
    log_debug(tt::LogOp, "Output cores ({}):", num_output_cores);
    for (uint32_t i = 0; i < num_output_cores; ++i) {
        log_debug(
            tt::LogOp, "  output[{}]: physical=({}, {})", i, output_core_physical_xs[i], output_core_physical_ys[i]);
    }

    // Print reduction group core coordinates
    log_debug(tt::LogOp, "Reduction group cores ({}):", num_active_cores);
    for (uint32_t i = 0; i < num_active_cores; ++i) {
        log_debug(
            tt::LogOp, "  group[{}]: physical=({}, {})", i, reduction_group_core_xs[i], reduction_group_core_ys[i]);
    }

    // ========== Program Descriptor ==========
    ProgramDescriptor desc;

    // ========== Circular Buffer Creation ==========
    // Unified helper: tile!=nullptr sets tile_dims, buffer!=nullptr sets globally allocated address
    auto add_cb = [&](CBIndex idx,
                      uint32_t total_size,
                      tt::DataFormat df,
                      uint32_t page_size,
                      const tt::tt_metal::Tile* tile = nullptr,
                      Buffer* buffer = nullptr) {
        CBFormatDescriptor format{
            .buffer_index = static_cast<uint8_t>(idx),
            .data_format = df,
            .page_size = page_size,
        };
        if (tile != nullptr) {
            format.tile = TileDescriptor{*tile};
        }
        CBDescriptor cb{
            .total_size = total_size,
            .core_ranges = core_grid,
            .format_descriptors = {format},
        };
        if (buffer != nullptr) {
            cb.buffer = buffer;
        }
        desc.cbs.push_back(std::move(cb));
    };

    // Input CBs
    add_cb(CBIndex::c_0, q_tiles * q_tile_size, q_df, q_tile_size, &q_tile, q_locally_available ? q_buffer : nullptr);
    add_cb(CBIndex::c_1, k_tiles * k_tile_size, k_df, k_tile_size);                        // K input
    add_cb(CBIndex::c_2, v_tiles * v_tile_size, v_df, v_tile_size);                        // V input
    add_cb(CBIndex::c_3, qk_tiles * mask_tile_size, mask_df, mask_tile_size, &mask_tile);  // attn_mask
    if (use_attention_sink) {
        add_cb(CBIndex::c_4, statistics_tiles * stats_tile_size, stats_df, stats_tile_size, &stats_tile);
    }
    add_cb(CBIndex::c_5, scale_tiles * scalar_tile_size, scalar_df, scalar_tile_size, &scalar_tile);   // scale
    add_cb(CBIndex::c_6, statistics_tiles * stats_tile_size, stats_df, stats_tile_size, &stats_tile);  // m_in
    add_cb(CBIndex::c_7, statistics_tiles * stats_tile_size, stats_df, stats_tile_size, &stats_tile);  // l_in

    // Optional input CBs (cur_pos and page_table - raw data, no tile dims)
    if (use_cur_pos_tensor) {
        // #44366: cur_pos is consumed by both the writer and compute kernels.
        // A single shared CB races: whichever consumer pops first drains the
        // count and the other hangs waiting for tiles. Use one CB per consumer
        // — c_8 for the writer, c_15 for compute — each with capacity 1. The
        // reader fills c_8 (from DRAM, or via the aliased sharded buffer)
        // then does an L1->L1 copy into c_15.
        add_cb(
            CBIndex::c_8,
            cur_pos_stick_size,
            cur_pos_df,
            cur_pos_stick_size,
            nullptr,
            is_cur_pos_tensor_sharded ? cur_pos_buffer : nullptr);
        add_cb(CBIndex::c_15, cur_pos_stick_size, cur_pos_df, cur_pos_stick_size);
    }
    if (is_paged_attention) {
        uint32_t page_table_cb_size = is_page_table_sharded ? B * page_table_stick_size : page_table_stick_size;
        add_cb(
            CBIndex::c_9,
            page_table_cb_size,
            page_table_df,
            page_table_stick_size,
            nullptr,
            is_page_table_sharded ? page_table_buffer : nullptr);
    }
    // c_10 (row-major Q staging) is only ever written/read when tilize_q is set. Spec mode
    // requires a TILE-layout Q, so the full q_tiles allocation would waste PNHt*DHt tiles of
    // L1 (176 KB at T=11); allocate a single tile so the CB still exists and is addressable.
    add_cb(CBIndex::c_10, (spec_multi_pos ? 1 : q_tiles) * q_tile_size, q_df, q_tile_size,
           &q_tile);  // tilized Q

    // Scalar/identity CBs
    const uint32_t col_identity_tile_size = full_tile.get_tile_size(scalar_df);
    add_cb(CBIndex::c_11, scale_tiles * col_identity_tile_size, scalar_df, col_identity_tile_size, &full_tile);
    add_cb(CBIndex::c_12, scale_tiles * scalar_tile_size, scalar_df, scalar_tile_size, &scalar_tile);
    if (sliding_window_size > 0) {
        add_cb(CBIndex::c_13, qk_tiles * mask_tile_size, mask_df, mask_tile_size, &mask_tile);
    }
    // Block padding mask (when block_size < TILE_HEIGHT, masks zero-padded rows in each K tile)
    if (has_block_padding) {
        add_cb(CBIndex::c_14, qk_tiles * mask_tile_size, mask_df, mask_tile_size, &mask_tile);
    }

    // Intermediate CBs
    add_cb(CBIndex::c_24, qk_tiles * qk_im_tile_size, qk_im_df, qk_im_tile_size, &im_tile);
    add_cb(CBIndex::c_25, out_tiles * im_tile_size, im_df, im_tile_size, &im_tile);
    add_cb(CBIndex::c_26, out_tiles * im_tile_size, im_df, im_tile_size, &im_tile);
    add_cb(CBIndex::c_27, statistics_tiles * stats_tile_size, stats_df, stats_tile_size, &stats_tile);
    add_cb(CBIndex::c_28, statistics_tiles * stats_tile_size, stats_df, stats_tile_size, &stats_tile);
    add_cb(CBIndex::c_29, statistics_tiles * stats_tile_size, stats_df, stats_tile_size, &stats_tile);
    add_cb(CBIndex::c_30, statistics_tiles * stats_tile_size, stats_df, stats_tile_size, &stats_tile);
    add_cb(CBIndex::c_31, statistics_tiles * stats_tile_size, stats_df, stats_tile_size, &stats_tile);
    add_cb(CBIndex::c_21, statistics_tiles * stats_tile_size, stats_df, stats_tile_size, &stats_tile);
    add_cb(CBIndex::c_22, statistics_tiles * stats_tile_size, stats_df, stats_tile_size, &stats_tile);
    add_cb(CBIndex::c_23, out_tiles * im_tile_size, im_df, im_tile_size, &im_tile);

    // Output CBs
    add_cb(CBIndex::c_16, out_tiles * stats_tile_size, stats_df, stats_tile_size, &stats_tile);
    add_cb(CBIndex::c_17, statistics_tiles * stats_tile_size, stats_df, stats_tile_size, &stats_tile);
    add_cb(CBIndex::c_18, statistics_tiles * stats_tile_size, stats_df, stats_tile_size, &stats_tile);
    if (intermed_output_tiles > 0) {
        add_cb(CBIndex::c_19, intermed_output_tiles * stats_tile_size, stats_df, stats_tile_size, &stats_tile);
    }
    add_cb(
        CBIndex::c_20,
        out_tiles * out_tile_size,
        out_df,
        out_tile_size,
        &out_tile,
        is_output_sharded ? out_buffer : nullptr);

    if (spec_multi_pos) {
        // Every Q-shaped CB scales with PNHt == T here, so an otherwise legal (T,
        // max_cores_per_head_batch) pair can exceed L1. Fail with the numbers and the two
        // knobs that fix it, instead of the generic "circular buffers grow to N B" error
        // raised later during program compile.
        uint64_t total_cb_bytes = 0;
        for (const auto& cb : desc.cbs) {
            total_cb_bytes += cb.total_size;
        }
        const uint64_t l1_budget =
            device->l1_size_per_core() - device->allocator()->get_base_allocator_addr(HalMemType::L1);
        log_debug(
            tt::LogOp,
            "spec_multi_pos: Tg={}, packed heads={}, B={}, Sk_chunk_t_cb={}, cores/head={}, active cores={}, "
            "tree rounds={}, intermed blocks={}, CB total={} B of {} B",
            spec_multi_pos_tiles,
            spec_pack_heads,
            B,
            Sk_chunk_t_cb_size,
            num_cores_per_head,
            num_active_cores,
            num_tree_reduction_rounds,
            intermed_output_blocks,
            total_cb_bytes,
            l1_budget);
        TT_FATAL(
            total_cb_bytes <= l1_budget,
            "spec_multi_pos_tiles={}: circular buffers need {} B per core but only {} B of L1 are available "
            "(Sk_chunk_t={}, cores_per_head={}, intermed_blocks={}). Reduce spec_multi_pos_tiles or "
            "program_config.max_cores_per_head_batch.",
            spec_multi_pos_tiles,
            total_cb_bytes,
            l1_budget,
            Sk_chunk_t_cb_size,
            num_cores_per_head,
            intermed_output_blocks);
    }

    // ========== Kernel Scalars ==========
    const bfloat16 bfloat_identity_scalar(1.0f);
    const uint32_t packed_identity_scalar =
        pack_two_bfloat16_into_uint32({bfloat_identity_scalar, bfloat_identity_scalar});

    const uint32_t scale_packed = std::bit_cast<uint32_t>(scale);

    // ========== Semaphores ==========
    const uint32_t reducer_semaphore_id = 0;
    const uint32_t output_semaphore_id = 1;
    const uint32_t k_mcast_semaphore_id = 2;
    desc.semaphores.push_back(SemaphoreDescriptor{
        .id = reducer_semaphore_id, .core_type = tt::CoreType::WORKER, .core_ranges = core_grid, .initial_value = 0});
    desc.semaphores.push_back(SemaphoreDescriptor{
        .id = output_semaphore_id, .core_type = tt::CoreType::WORKER, .core_ranges = core_grid, .initial_value = 0});
    desc.semaphores.push_back(SemaphoreDescriptor{
        .id = k_mcast_semaphore_id, .core_type = tt::CoreType::WORKER, .core_ranges = core_grid, .initial_value = 0});

    // If q is sharded, directly read in q_chunk_size_bytes if q is row major or tilized but with full tiles
    // If q is tilized and want to use tiny tiles, this is ignored since we need to skip bottom half of tiles
    const uint32_t q_chunk_size_bytes =
        q_tiles * (tilize_q ? num_q_heads * TILE_WIDTH * input_tensor_q.element_size() : q_tile_size);
    const uint32_t reuse_k = (tensor_args.v.has_value() ? 0 : 1);

    // ========== Compile Time Arguments ==========
    std::vector<uint32_t> reader_compile_time_args_common = {
        B,
        PNHt,
        St,
        DHt,
        vDHt,
        Sk_chunk_t,
        num_active_cores,
        static_cast<uint32_t>(is_q_sharded),
        cur_pos_stick_size,
        static_cast<uint32_t>(is_paged_attention),
        num_kv_heads,
        page_block_size_t,
        Bkv,
        q_heads_parallel_factor,
        num_cores_per_head,
        num_heads_per_core,
        num_output_cores,
        static_cast<uint32_t>(is_causal),
        static_cast<uint32_t>(use_attention_mask),
        static_cast<uint32_t>(use_attention_sink),
        max_dynamic_chunk_size,
        static_cast<uint32_t>(tilize_q),
        reuse_k,
        static_cast<uint32_t>(use_half_tile),
        q_chunk_size_bytes,
        static_cast<uint32_t>(is_cur_pos_tensor_sharded),
        static_cast<uint32_t>(is_page_table_sharded),
        full_tile.get_tile_size(q_df),
        sliding_window_size,
        original_block_size,
        k_mcast_semaphore_id,
        static_cast<uint32_t>(q_locally_available),
        static_cast<uint32_t>(use_col_major_group_indexing),  // use_k_mcast
        Bmask,
        capacity_t,
        spec_multi_pos_tiles,
    };
    tt_metal::TensorAccessorArgs(input_tensor_q.buffer()).append_to(reader_compile_time_args_common);
    tt_metal::TensorAccessorArgs(input_tensor_k.buffer()).append_to(reader_compile_time_args_common);
    tt_metal::TensorAccessorArgs(input_tensor_v.buffer()).append_to(reader_compile_time_args_common);
    tt_metal::TensorAccessorArgs(attn_mask ? attn_mask->buffer() : nullptr).append_to(reader_compile_time_args_common);
    tt_metal::TensorAccessorArgs(cur_pos_tensor ? cur_pos_tensor->buffer() : nullptr)
        .append_to(reader_compile_time_args_common);
    tt_metal::TensorAccessorArgs(page_table_tensor ? page_table_tensor->buffer() : nullptr)
        .append_to(reader_compile_time_args_common);
    if (use_attention_sink) {
        tt_metal::TensorAccessorArgs(*attention_sink->buffer()).append_to(reader_compile_time_args_common);
    } else {
        tt_metal::TensorAccessorArgs(static_cast<const Buffer*>(nullptr)).append_to(reader_compile_time_args_common);
    }

    std::vector<uint32_t> writer_compile_time_args_common = {
        PNHt,
        St,
        vDHt,
        Sk_chunk_t,
        packed_identity_scalar,
        num_cores_per_batch,
        num_active_cores,
        reducer_semaphore_id,
        output_semaphore_id,
        static_cast<uint32_t>(is_output_sharded),
        num_q_heads,
        num_kv_heads,
        num_cores_per_head,
        num_heads_per_core,
        num_reducer_cores,
        num_output_cores,
        output_tensor.element_size(),
        static_cast<uint32_t>(is_causal),
        max_dynamic_chunk_size,
        q_heads_parallel_factor,
        sliding_window_size,
        original_block_size,
        spec_multi_pos_tiles,
    };
    tt_metal::TensorAccessorArgs(output_tensor.buffer()).append_to(writer_compile_time_args_common);
    if (return_stats) {
        // Read by the writer only under SDPA_DECODE_RETURN_STATS, right after the output accessor.
        tt_metal::TensorAccessorArgs(*stats_buffer).append_to(writer_compile_time_args_common);
    }

    std::vector<uint32_t> compute_compile_time_args_common = {
        St,
        DHt,
        vDHt,
        PNHt,
        Sk_chunk_t,
        qk_in0_block_w,
        qk_out_subblock_w,
        qk_out_subblock_h,
        qk_in0_num_subblocks,
        qk_in1_num_subblocks,
        out_in0_block_w,
        out_out_subblock_w,
        out_out_subblock_h,
        out_in0_num_subblocks,
        out_in1_num_subblocks,
        num_cores_per_head,
        num_heads_per_core,
        static_cast<uint32_t>(is_causal),
        static_cast<uint32_t>(use_attention_mask),
        static_cast<uint32_t>(use_attention_sink),
        max_dynamic_chunk_size,
        static_cast<uint32_t>(tilize_q),
        q_heads_parallel_factor,
        static_cast<uint32_t>(use_half_tile),
        scale_packed,
        sliding_window_size,
        original_block_size,
        spec_multi_pos_tiles,
    };

    // ========== Compute Defines ==========
    std::map<std::string, std::string> compute_defines;
    compute_defines["EXP_APPROX_MODE"] = std::to_string(exp_approx_mode);
    compute_defines["DHT_GRANULARITY"] = std::to_string(dht_granularity);
    if (fp32_decode_state) {
        TT_ASSERT(!use_half_tile && im_df == stats_df);
        compute_defines["SDPA_FP32_DECODE_STATE"] = "1";
        compute_defines["SDPA_FP32_ONLINE_STATE"] = "1";
        compute_defines["SDPA_FP32_SCORE_MATH"] = "1";
        if (output_tensor.dtype() == DataType::BFLOAT16) {
            compute_defines["SDPA_FP32_ONLINE_BF16_OUTPUT"] = "1";
        }
    }
    if (qk_fp32) {
        compute_defines["SDPA_DECODE_QK_FP32"] = "1";   // exact SFPU row max over the fp32 scores
    }
    if (return_stats) {
        compute_defines["SDPA_DECODE_RETURN_STATS"] = "1";
    }

    if (Sk_chunk_t > 0) {
        auto add_granularity = [&](const char* name, uint32_t value) {
            uint32_t log2_val = static_cast<uint32_t>(std::log2(value));
            TT_FATAL(value == (1u << log2_val), "{} ({}) must be power of 2", name, value);
            compute_defines[name] = std::to_string(value);
        };
        add_granularity("SUB_EXP_GRANULARITY", std::min(Sk_chunk_t, dst_size));
        // Preserve the shape validation even though no kernel consumes this granularity define.
        const uint32_t mul_bcast_granularity = std::min(PNHt * Sk_chunk_t, dst_size);
        TT_FATAL(
            std::has_single_bit(mul_bcast_granularity),
            "MUL_BCAST_GRANULARITY ({}) must be power of 2",
            mul_bcast_granularity);
        add_granularity("STATS_GRANULARITY", std::min(Sk_chunk_t, dst_size));
    } else {
        compute_defines["DYNAMIC_CHUNK_SIZE"] = "1";
    }

    KernelDescriptor::Defines compute_defines_vec;
    compute_defines_vec.reserve(compute_defines.size());
    for (auto& [k, v] : compute_defines) {
        compute_defines_vec.emplace_back(k, v);
    }

    // ========== Kernel Creation ==========
    const std::string kernel_path = "ttnn/cpp/ttnn/operations/transformer/sdpa_decode/device/kernels/";

    KernelDescriptor reader_desc;
    reader_desc.kernel_source = kernel_path + "dataflow/reader_decode_all.cpp";
    reader_desc.source_type = KernelDescriptor::SourceType::FILE_PATH;
    reader_desc.core_ranges = core_grid;
    reader_desc.compile_time_args = std::move(reader_compile_time_args_common);
    reader_desc.config = ReaderConfigDescriptor{};

    KernelDescriptor writer_desc;
    writer_desc.kernel_source = kernel_path + "dataflow/writer_decode_all.cpp";
    writer_desc.source_type = KernelDescriptor::SourceType::FILE_PATH;
    writer_desc.core_ranges = core_grid;
    writer_desc.compile_time_args = std::move(writer_compile_time_args_common);
    if (return_stats) {
        writer_desc.defines.emplace_back("SDPA_DECODE_RETURN_STATS", "1");
    }
    writer_desc.config = WriterConfigDescriptor{};

    if (spec_packed) {
        // Defines (not compile-time args) so the unpacked kernels build exactly as before.
        const KernelDescriptor::Defines pack_defines = {
            {"SPEC_PACK_HEADS", std::to_string(spec_pack_heads)},
            {"SPEC_PACK_STRIDE", std::to_string(spec_pack_stride)},
        };
        reader_desc.defines = pack_defines;
        writer_desc.defines = pack_defines;
    }

    KernelDescriptor compute_desc;
    compute_desc.kernel_source = kernel_path + "compute/sdpa_flash_decode.cpp";
    compute_desc.source_type = KernelDescriptor::SourceType::FILE_PATH;
    compute_desc.core_ranges = core_grid;
    compute_desc.compile_time_args = std::move(compute_compile_time_args_common);
    compute_desc.defines = std::move(compute_defines_vec);
    std::vector<UnpackToDestMode> decode_unpack_modes;
    if (fp32_decode_state) {
        decode_unpack_modes.assign(NUM_CIRCULAR_BUFFERS, UnpackToDestMode::Default);
        // Exclude c_24: probability @ V remains an FPU matmul. Its score/exp
        // SFPU loads use the explicit Float32 operand helper instead.
        for (const auto cb :
             {CBIndex::c_6,
              CBIndex::c_7,
              CBIndex::c_16,
              CBIndex::c_17,
              CBIndex::c_18,
              CBIndex::c_21,
              CBIndex::c_22,
              CBIndex::c_23,
              CBIndex::c_25,
              CBIndex::c_26,
              CBIndex::c_27,
              CBIndex::c_28,
              CBIndex::c_29,
              CBIndex::c_30,
              CBIndex::c_31}) {
            decode_unpack_modes[cb] = UnpackToDestMode::UnpackToDestFp32;
        }
    }
    compute_desc.config = ComputeConfigDescriptor{
        .math_fidelity = math_fidelity,
        .fp32_dest_acc_en = fp32_dest_acc_en,
        .dst_full_sync_en = dst_full_sync_en,
        .unpack_to_dest_mode = decode_unpack_modes,
        .math_approx_mode = math_approx_mode,
    };

    // ========== Buffer Bindings for Runtime Args ==========
    // Every buffer address is passed as a Buffer* so it is auto-registered as a BufferBinding and
    // re-patched on the fast cache-hit path (apply_resolved_bindings) instead of being baked as a
    // raw uint32 that goes stale.  Optional buffers pass a nullptr Buffer* when absent, which
    // emplace_runtime_args() emits as 0u with no binding — keeping the arg slot stable without
    // invalidating the fast path.  cur_pos_buffer / page_table_buffer are already the right
    // nullptr-when-absent Buffer* pointers computed above.
    Buffer* attn_mask_buffer = use_attention_mask ? attn_mask.value().buffer() : nullptr;
    Buffer* attention_sink_buffer = use_attention_sink ? attention_sink.value().buffer() : nullptr;

    // ========== Runtime Arguments ==========
    for (uint32_t i = 0; i < num_active_cores; ++i) {
        CoreCoord core = core_group[i];
        bool do_k_mcast = false;
        uint32_t mcast_x = 0, mcast_y0 = 0, mcast_y1 = 0, num_dests = 0;
        uint32_t cur_batch = 0, cur_head = 0, core_num_in_reduce = 0;
        if (use_col_major_group_indexing) {
            uint32_t group_idx = i / num_cores_per_head;          // row-major group index
            uint32_t group_row = group_idx / num_group_rows;      // which row of groups (0 to grid_size.y-1)
            uint32_t group_col = group_idx % num_group_rows;      // which column of groups
            cur_batch = group_col * num_group_cols + group_row;   // column-major: batches go down columns first
            cur_head = 0;                                         // single KV head when using this indexing
            core_num_in_reduce =
                i % num_cores_per_head;  // position within the reduction group (0 to num_cores_per_head-1)
            do_k_mcast = (core.y % q_heads_parallel_factor == 0);
            num_dests = q_heads_parallel_factor - 1;
            if (do_k_mcast && num_dests > 0) {
                auto phys_start = device->worker_core_from_logical_core(CoreCoord{core.x, core.y + 1});
                auto phys_end = device->worker_core_from_logical_core(CoreCoord{core.x, core.y + num_dests});
                mcast_x = phys_start.x;
                mcast_y0 = phys_start.y;
                mcast_y1 = phys_end.y;
            }
        } else {
            cur_head = (i % num_cores_per_batch) / num_cores_per_head;
            cur_batch = i / num_cores_per_batch;
            core_num_in_reduce = i % num_cores_per_head;
        }
        const bool do_reduce = core_num_in_reduce == 0;
        const bool do_output = use_col_major_group_indexing ? do_reduce : i % num_cores_per_batch == 0;
        uint32_t cur_pos = (use_cur_pos_tensor || !is_causal)
                               ? UINT32_MAX
                               : cur_pos_ids.at(static_cast<uint32_t>(cur_batch / q_heads_parallel_factor));

        // Compute tree reduction parameters for this core
        TreeReductionParams tree_params = get_tree_reduction_params(core_num_in_reduce, num_cores_per_head);

        log_debug(tt::LogOp, "---- core_id: {}, coord: {} ----", i, core);
        log_debug(tt::LogOp, "do_reduce: {}", do_reduce);
        log_debug(tt::LogOp, "do_output: {}", do_output);
        log_debug(tt::LogOp, "cur_head: {}", cur_head);
        log_debug(tt::LogOp, "cur_batch: {}", cur_batch);
        log_debug(tt::LogOp, "core_num_in_reduce: {}", core_num_in_reduce);
        log_debug(tt::LogOp, "cur_pos: {}", cur_pos);
        log_debug(tt::LogOp, "tree_params.is_root: {}", tree_params.is_root);
        log_debug(tt::LogOp, "tree_params.parent_core_in_group: {}", tree_params.parent_core_in_group);
        log_debug(tt::LogOp, "tree_params.send_at_round: {}", tree_params.send_at_round);
        log_debug(tt::LogOp, "do_k_mcast: {}", do_k_mcast);
        log_debug(tt::LogOp, "mcast_x: {}", mcast_x);
        log_debug(tt::LogOp, "mcast_y0: {}", mcast_y0);
        log_debug(tt::LogOp, "mcast_y1: {}", mcast_y1);
        log_debug(tt::LogOp, "num_dests: {}", num_dests);

        // Calculate base index for this reduction group's cores in the physical coordinate arrays
        // reduction_group_core_xs/ys are populated in row-major order (by linear index i)
        // So we use 'i' directly to find the start of this core's reduction group
        uint32_t reduction_group_base_idx = 0;
        if (use_col_major_group_indexing) {
            // For column-major indexing: the group starts at (i / num_cores_per_head) * num_cores_per_head
            reduction_group_base_idx = (i / num_cores_per_head) * num_cores_per_head;
        } else {
            reduction_group_base_idx = (cur_batch * num_cores_per_batch) + (cur_head * num_cores_per_head);
        }
        log_debug(tt::LogOp, "reduction_group_base_idx: {}", reduction_group_base_idx);
        // reader runtime args
        // All buffer addresses (mandatory q/k/v and optional pos/page_table/attn_mask/sink) are
        // passed as Buffer* so every one is re-patched on the fast cache-hit path.  An earlier
        // revision bound only the mandatory buffers and left the optional addresses as raw uint32;
        // that triggered the fast path (which skips create_descriptor()) while leaving the optional
        // addresses stale — test_sdpa_decode_paged_attention exposed this.  Binding ALL of them
        // keeps every address live.  The remaining scalar args (cur_pos, core/head assignment, tree
        // params) are all functions of hashed attributes, so none can go stale on a hit: when
        // cur_pos comes from cur_pos_tensor the scalar is a constant UINT32_MAX and the position is
        // read on-device; when it comes from the cur_pos vector that vector is hashed, so a new
        // position is a cache miss that rebuilds the descriptor.  An absent optional passes a
        // nullptr Buffer* (emitted as 0u, no binding).
        KernelDescriptor::RTArgList reader_rt_args;
        reader_rt_args.push_back(q_buffer);
        reader_rt_args.push_back(k_buffer);
        reader_rt_args.push_back(v_buffer);
        reader_rt_args.push_back(cur_pos_buffer);
        reader_rt_args.push_back(page_table_buffer);
        reader_rt_args.push_back(attn_mask_buffer);
        reader_rt_args.push_back(attention_sink_buffer);
        reader_rt_args.push_back(page_table_stick_size);
        reader_rt_args.push_back(static_cast<uint32_t>(do_output));
        reader_rt_args.push_back(cur_head);
        reader_rt_args.push_back(cur_batch);
        reader_rt_args.push_back(core_num_in_reduce);
        reader_rt_args.push_back(cur_pos);
        reader_rt_args.push_back(static_cast<uint32_t>(do_k_mcast));
        reader_rt_args.push_back(mcast_x);
        reader_rt_args.push_back(mcast_y0);
        reader_rt_args.push_back(mcast_y1);
        reader_rt_args.push_back(num_dests);
        reader_rt_args.append(output_core_physical_xs);
        reader_rt_args.append(output_core_physical_ys);

        // writer runtime args (do_reduce is NOT included — writer doesn't use it)
        // The output address is passed as Buffer* (BufferBinding) so it is re-patched on the fast
        // cache-hit path.  cur_pos and tree_params are functions of hashed attributes (see the
        // reader note above), so they never go stale on a hit.
        KernelDescriptor::RTArgList writer_rt_args;
        writer_rt_args.push_back(out_buffer);
        if (return_stats) {
            // Stats address (BufferBinding, re-patched on cache hits); read right after out_addr.
            writer_rt_args.push_back(stats_buffer);
        }
        writer_rt_args.push_back(static_cast<uint32_t>(do_output));
        writer_rt_args.push_back(cur_head);
        writer_rt_args.push_back(cur_batch);
        writer_rt_args.push_back(core_num_in_reduce);
        writer_rt_args.push_back(cur_pos);
        // Tree reduction parameters
        writer_rt_args.push_back(tree_params.is_root ? 1u : 0u);
        writer_rt_args.push_back(tree_params.parent_core_in_group);
        writer_rt_args.push_back(tree_params.send_at_round);
        // Add children_per_round array (MAX_TREE_REDUCTION_ROUNDS elements)
        for (uint32_t children : tree_params.children_per_round) {
            writer_rt_args.push_back(children);
        }
        for (uint32_t c = 0; c < num_cores_per_head; ++c) {
            writer_rt_args.push_back(reduction_group_core_xs[reduction_group_base_idx + c]);
        }
        // Then add the y coordinates for all cores in this reduction group
        for (uint32_t c = 0; c < num_cores_per_head; ++c) {
            writer_rt_args.push_back(reduction_group_core_ys[reduction_group_base_idx + c]);
        }
        writer_rt_args.append(reduce_core_physical_xs);
        writer_rt_args.append(reduce_core_physical_ys);
        writer_rt_args.append(output_core_physical_xs);
        writer_rt_args.append(output_core_physical_ys);

        // compute runtime args
        KernelDescriptor::RTArgList compute_rt_args;
        compute_rt_args.push_back(static_cast<uint32_t>(do_reduce));
        compute_rt_args.push_back(cur_batch);
        compute_rt_args.push_back(core_num_in_reduce);
        compute_rt_args.push_back(cur_pos);
        // Tree reduction parameters for compute
        compute_rt_args.push_back(tree_params.is_root ? 1u : 0u);
        compute_rt_args.push_back(tree_params.parent_core_in_group);
        // Add children_per_round array for compute
        for (uint32_t children : tree_params.children_per_round) {
            compute_rt_args.push_back(children);
        }
        reader_desc.emplace_runtime_args(core, reader_rt_args);
        writer_desc.emplace_runtime_args(core, writer_rt_args);
        compute_desc.emplace_runtime_args(core, compute_rt_args);
    }
    if (num_active_cores < num_cores_available) {
        log_debug(tt::LogOp, "idle cores {}", core_group_idle.size());
        // Set the rest of the cores to idle
        for (auto core : core_group_idle) {
            log_debug(tt::LogOp, "Setting core {} to idle", core);

            // Reader runtime args
            // Base args (18): includes K-mcast args [do_k_mcast, mcast_x, mcast_y0, mcast_y1, num_dests]
            KernelDescriptor::CoreRuntimeArgs reader_rt_args(18, 0);

            // Writer runtime args - need to match the size with tree reduction params
            // Base args (6) + tree params (3) + children_per_round (MAX_TREE_REDUCTION_ROUNDS) + group coords
            // (2*num_cores_per_head)
            // + reducer coords + output coords
            // (+1 stats address slot after out_addr when return_stats)
            KernelDescriptor::CoreRuntimeArgs writer_rt_args(
                6 + 3 + MAX_TREE_REDUCTION_ROUNDS + (2 * num_cores_per_head) + (return_stats ? 1 : 0), 0);

            // Compute runtime args - 65 indicates idle core
            // Base args (4) + tree params (2) + children_per_round (MAX_TREE_REDUCTION_ROUNDS)
            KernelDescriptor::CoreRuntimeArgs compute_rt_args(4 + 2 + MAX_TREE_REDUCTION_ROUNDS, 0);
            compute_rt_args[0] = 65;  // Idle marker

            reader_desc.runtime_args.emplace_back(core, std::move(reader_rt_args));
            writer_desc.runtime_args.emplace_back(core, std::move(writer_rt_args));
            compute_desc.runtime_args.emplace_back(core, std::move(compute_rt_args));
        }
    }

    desc.kernels.push_back(std::move(reader_desc));
    desc.kernels.push_back(std::move(writer_desc));
    desc.kernels.push_back(std::move(compute_desc));

    return desc;
}

}  // namespace ttnn::prim
