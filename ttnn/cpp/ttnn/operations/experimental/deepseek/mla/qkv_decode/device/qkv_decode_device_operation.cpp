// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#include "qkv_decode_device_operation.hpp"

#include <tt-metalium/utils/math.hpp>
#include <tt-metalium/data_formats/tile_constants.hpp>
#include <tt-metalium/experimental/fabric/fabric.hpp>

#include "ttnn/device_operation.hpp"
#include "ttnn/tensor/tensor_ops.hpp"

namespace ttnn::operations::experimental::deepseek::mla::qkv_decode {

namespace {
constexpr uint32_t kTileDim = tt::constants::TILE_WIDTH;

uint32_t n_cores_of(const tensor_args_t& t) {
    const auto grid = t.x.device()->compute_with_storage_grid_size();
    return grid.x * grid.y;
}

void require_dram(const Tensor& t, const char* name) {
    TT_FATAL(t.storage_type() == StorageType::DEVICE, "mla.qkv_decode: {} must be on device", name);
    TT_FATAL(
        t.memory_config().buffer_type() == BufferType::DRAM &&
            t.memory_config().memory_layout() == TensorMemoryLayout::INTERLEAVED,
        "mla.qkv_decode: {} must be DRAM interleaved",
        name);
}
// A weight the kernels only read, page by page through a TensorAccessor: DRAM or L1 interleaved (L1 keeps a layer's
// weights resident, read without a DRAM round trip).
void require_weight(const Tensor& t, const char* name) {
    TT_FATAL(t.storage_type() == StorageType::DEVICE, "mla.qkv_decode: {} must be on device", name);
    TT_FATAL(
        t.memory_config().memory_layout() == TensorMemoryLayout::INTERLEAVED,
        "mla.qkv_decode: {} must be DRAM or L1 interleaved",
        name);
}
// w_qkv_a, w_q_b and w_uk may instead be L1 WIDTH_SHARDED in the op's core layout (is_core_sharded_weight): each
// core's shard is exactly the tiles it multiplies, and its circular buffer is the shard (no reads). The factory checks
// the shard shapes, which follow from the core roles.
void require_weight_or_core_sharded(const Tensor& t, const char* name) {
    TT_FATAL(t.storage_type() == StorageType::DEVICE, "mla.qkv_decode: {} must be on device", name);
    TT_FATAL(
        t.memory_config().memory_layout() == TensorMemoryLayout::INTERLEAVED || is_core_sharded_weight(t),
        "mla.qkv_decode: {} must be DRAM or L1 interleaved, or L1 WIDTH_SHARDED in the op's core layout",
        name);
}
}  // namespace

void QkvDecodeDeviceOperation::validate_on_program_cache_miss(const operation_attributes_t& a, const tensor_args_t& t) {
    for (const auto& [tensor, name] :
         {std::pair{&t.x, "x"},
          {&t.cos, "cos"},
          {&t.sin, "sin"},
          {&t.kv_cache, "kv_cache"},
          {&t.cache_pos, "cache_pos"}}) {
        require_dram(*tensor, name);
    }
    for (const auto& [tensor, name] : {std::pair{&t.kv_gamma, "kv_gamma"}, {&t.trans_mat, "trans_mat"}}) {
        require_weight(*tensor, name);
    }
    require_weight_or_core_sharded(t.w_q_b, "w_q_b");
    TT_FATAL(
        a.q_lora_rank % kTileDim == 0 && a.kv_lora_rank % kTileDim == 0 && a.qk_head_dim % kTileDim == 0,
        "mla.qkv_decode: q_lora_rank {}, kv_lora_rank {} and qk_head_dim {} must be multiples of {}",
        a.q_lora_rank,
        a.kv_lora_rank,
        a.qk_head_dim,
        kTileDim);
    // RoPE rotates pairs inside a tile, so the rope part is whole tiles at the end of each head (and of kv).
    TT_FATAL(
        a.rope_dim > 0 && a.rope_dim % kTileDim == 0 && a.rope_dim < a.qk_head_dim,
        "mla.qkv_decode: rope_dim {} must be a positive multiple of {} below qk_head_dim {}",
        a.rope_dim,
        kTileDim,
        a.qk_head_dim);
    TT_FATAL(a.num_heads > 0, "mla.qkv_decode: num_heads must be positive");

    const auto& x = t.x.logical_shape();
    const uint32_t tokens = a.num_tokens;
    TT_FATAL(
        tokens == 1 || tokens == 2 || tokens == 4 || tokens == 8 || tokens == 16,
        "mla.qkv_decode: num_tokens must be 1, 2, 4, 8 or 16 (a [T, 32] tile height), got {}",
        tokens);
    if (tokens > 1) {
        TT_FATAL(
            a.qkv_a_split && a.absorb,
            "mla.qkv_decode: num_tokens > 1 needs qkv_a_split and w_uk (the in-op projection and absorb)");
        TT_FATAL(
            t.x.layout() == Layout::TILE && t.x.dtype() == DataType::BFLOAT16 &&
                t.x.tensor_spec().tile().get_height() == tokens && t.x.tensor_spec().tile().get_width() == kTileDim &&
                x.rank() == 4 && x[0] == 1 && x[1] == 1 && x[2] == tokens && x[-1] % kTileDim == 0,
            "mla.qkv_decode: with num_tokens {}, x must be bf16 TILE [1, 1, {}, K] in [{}, 32] tiles, got {} {}",
            tokens,
            tokens,
            tokens,
            x,
            t.x.tensor_spec().tile().get_tile_shape());
        TT_FATAL(
            tokens * a.num_heads <= 2 * kTileDim,
            "mla.qkv_decode: the MQA query holds every token's heads in at most two tile rows: {} tokens x {} heads > "
            "{}",
            tokens,
            a.num_heads,
            2 * kTileDim);
        TT_FATAL(
            a.idx_q_heads == 0 || (a.idx_gather && a.idx_key),
            "mla.qkv_decode: num_tokens > 1 runs the fused indexer only with idx_key and idx_q_replica");
    }
    // precomputed_qkv_a also takes the row as row 0 of 32x32 tiles (a tiled matmul output, all-gathered).
    const bool x_tiled = a.precomputed_qkv_a && t.x.layout() == Layout::TILE;
    TT_FATAL(
        tokens > 1 || x_tiled ||
            (t.x.layout() == Layout::ROW_MAJOR && t.x.dtype() == DataType::BFLOAT16 && x.volume() == x[-1] &&
             x[-1] % kTileDim == 0),
        "mla.qkv_decode: x must be one bf16 ROW_MAJOR row [1, 1, 1, K], K a multiple of {}, got {}",
        kTileDim,
        x);
    const uint32_t k = x[-1];
    const uint32_t n_qkv = a.q_lora_rank + a.kv_lora_rank + a.rope_dim;
    // the fused indexer key also reads [k (idx_head_dim) | head weights (idx_w_heads)] after [q_a | c | k_rope]
    const uint32_t n_row = n_qkv + (a.idx_key ? a.idx_head_dim + a.idx_w_heads : 0u);
    TT_FATAL(
        !a.precomputed_qkv_a || (x_tiled ? (k >= n_row && t.x.dtype() == DataType::BFLOAT16 &&
                                            t.x.tensor_spec().tile().get_height() == kTileDim)
                                         : k >= n_row),
        "mla.qkv_decode: with precomputed_qkv_a, x must be the [q_a | c | k_rope (| k | w)] row (at least {} wide; or "
        "bf16 32x32 tiles at least that wide, row 0 the row), got {}",
        n_row,
        k);
    TT_FATAL(
        a.precomputed_qkv_a != t.w_qkv_a.has_value(),
        "mla.qkv_decode: w_qkv_a is given exactly without precomputed_qkv_a");
    TT_FATAL(
        !(a.precomputed_qkv_a && a.qkv_a_split),
        "mla.qkv_decode: precomputed_qkv_a and qkv_a_split exclude each other");
    if (a.qkv_a_split) {
        auto* mesh = t.x.device();
        TT_FATAL(
            a.cluster_axis < 2 && mesh->shape().dims() == 2 &&
                mesh->shape().mesh_size() == mesh->shape()[a.cluster_axis],
            "mla.qkv_decode: qkv_a_split gathers over a line: the mesh {} must have only cluster_axis {}",
            mesh->shape(),
            a.cluster_axis);
        require_weight_or_core_sharded(*t.w_qkv_a, "w_qkv_a");
        const auto& wa_shape = t.w_qkv_a->logical_shape();
        const uint32_t ring = mesh->shape()[a.cluster_axis];
        // core-sharded: the chip's slice is div_up(row tiles, ring) columns, laid out per core (factory-checked)
        const bool w_sharded = is_core_sharded_weight(*t.w_qkv_a);
        const ttnn::Shape wa =
            w_sharded ? ttnn::Shape({k, ((n_row / kTileDim + ring - 1) / ring) * kTileDim}) : wa_shape;
        TT_FATAL(
            t.w_qkv_a->layout() == Layout::TILE && wa[-2] == k && wa[-1] % kTileDim == 0 && wa[-1] * ring >= n_row &&
                wa.volume() == wa[-2] * wa[-1],
            "mla.qkv_decode: with qkv_a_split, w_qkv_a must be this chip's TILE [{}, per] column slice, {} chips x per "
            ">= the {}-wide row, got {}",
            k,
            ring,
            n_row,
            wa);
        TT_FATAL(
            ring * wa[-1] / kTileDim <= 4 * n_cores_of(t),
            "mla.qkv_decode: the {}-tile row does not fit the grid",
            ring * wa[-1] / kTileDim);
        TT_FATAL(
            64 * tokens <= tt::tt_fabric::get_tt_fabric_max_payload_size_bytes(),
            "mla.qkv_decode: a [{}, 32] row tile ({} B) must fit one fabric packet ({} B)",
            tokens,
            64 * tokens,
            tt::tt_fabric::get_tt_fabric_max_payload_size_bytes());
    } else if (!a.precomputed_qkv_a) {
        require_weight_or_core_sharded(*t.w_qkv_a, "w_qkv_a");
        const auto& wa = t.w_qkv_a->logical_shape();
        TT_FATAL(
            is_core_sharded_weight(*t.w_qkv_a) || (t.w_qkv_a->layout() == Layout::TILE && wa[-2] == k &&
                                                   wa[-1] == n_qkv && wa.volume() == wa[-2] * wa[-1]),
            "mla.qkv_decode: w_qkv_a must be TILE [{}, {}] ([q_a | kv_a]^T), got {}",
            k,
            n_qkv,
            wa);
    }
    const auto& wb = t.w_q_b.logical_shape();
    TT_FATAL(
        t.w_q_b.layout() == Layout::TILE && wb[-2] == a.q_lora_rank &&
            (is_core_sharded_weight(t.w_q_b) || wb[-1] == a.num_heads * a.qk_head_dim) &&
            wb.volume() == wb[-2] * wb[-1],
        "mla.qkv_decode: w_q_b must be TILE [{}, {}], got {}",
        a.q_lora_rank,
        a.num_heads * a.qk_head_dim,
        wb);
    for (const auto& [tensor, name, cols] :
         {std::tuple{&t.kv_gamma, "kv_gamma", a.kv_lora_rank},
          {&t.cos, "cos", a.rope_dim},
          {&t.sin, "sin", a.rope_dim},
          {&t.trans_mat, "trans_mat", kTileDim}}) {
        const auto& s = tensor->logical_shape();
        TT_FATAL(
            tensor->layout() == Layout::TILE && tensor->dtype() == DataType::BFLOAT16 && s[-2] == kTileDim &&
                s[-1] == cols && s.volume() == kTileDim * cols,
            "mla.qkv_decode: {} must be bf16 TILE [{}, {}] (row 0 used), got {}",
            name,
            kTileDim,
            cols,
            s);
    }
    const auto& c = t.kv_cache.logical_shape();
    TT_FATAL(
        t.kv_cache.layout() == Layout::ROW_MAJOR && t.kv_cache.dtype() == DataType::BFLOAT16 &&
            c[-1] == a.kv_lora_rank + a.rope_dim,
        "mla.qkv_decode: kv_cache must be bf16 ROW_MAJOR [..., S, {}], got {}",
        a.kv_lora_rank + a.rope_dim,
        c);
    TT_FATAL(
        t.cache_pos.layout() == Layout::ROW_MAJOR &&
            (t.cache_pos.dtype() == DataType::INT32 || t.cache_pos.dtype() == DataType::UINT32) &&
            t.cache_pos.logical_shape().volume() == 1,
        "mla.qkv_decode: cache_pos must be one int32 ROW_MAJOR value");
    const auto grid = t.x.device()->compute_with_storage_grid_size();
    const uint32_t n_cores = grid.x * grid.y;

    // ---- the fused DSA indexer ----
    TT_FATAL(
        (a.idx_q_heads == 0 && !a.idx_key) || a.precomputed_qkv_a || a.qkv_a_split,
        "mla.qkv_decode: the fused indexer needs precomputed_qkv_a or qkv_a_split");
    if (a.idx_q_heads > 0 || a.idx_key) {
        TT_FATAL(
            a.idx_head_dim % kTileDim == 0 && a.idx_head_dim > a.rope_dim,
            "mla.qkv_decode: idx_head_dim {} must be a multiple of {} above rope_dim {}",
            a.idx_head_dim,
            kTileDim,
            a.rope_dim);
    }
    TT_FATAL(
        (a.idx_q_heads > 0) == t.idx_wq_b.has_value(),
        "mla.qkv_decode: idx_wq_b is given exactly when idx_q_heads > 0");
    if (a.idx_q_heads > 0) {
        const auto& w = *t.idx_wq_b;
        require_weight(w, "idx_wq_b");
        const auto& s = w.logical_shape();
        TT_FATAL(
            w.layout() == Layout::TILE && w.dtype() == t.w_q_b.dtype() && s[-2] == a.q_lora_rank &&
                s[-1] == a.idx_q_heads * a.idx_head_dim && s.volume() == s[-2] * s[-1],
            "mla.qkv_decode: idx_wq_b must be TILE [{}, {}] in w_q_b's dtype, got {} {}",
            a.q_lora_rank,
            a.idx_q_heads * a.idx_head_dim,
            s,
            w.dtype());
    }
    const bool key_args = t.idx_k_norm.has_value() && t.idx_key_cache.has_value() && t.idx_page_table.has_value() &&
                          t.idx_w_out.has_value();
    TT_FATAL(
        a.idx_key == key_args && (a.idx_key || !(t.idx_k_norm || t.idx_key_cache || t.idx_page_table || t.idx_w_out)),
        "mla.qkv_decode: idx_key takes idx_k_norm, idx_key_cache, idx_page_table and idx_w_out (all or none)");
    if (a.idx_key) {
        TT_FATAL(
            a.idx_w_heads > 0 && a.idx_w_heads % kTileDim == 0 && n_qkv % kTileDim == 0,
            "mla.qkv_decode: idx_w_heads {} must be a positive multiple of {}",
            a.idx_w_heads,
            kTileDim);
        require_weight(*t.idx_k_norm, "idx_k_norm");
        require_dram(*t.idx_key_cache, "idx_key_cache");
        require_dram(*t.idx_page_table, "idx_page_table");
        const auto& kn = t.idx_k_norm->logical_shape();
        TT_FATAL(
            t.idx_k_norm->layout() == Layout::TILE && t.idx_k_norm->dtype() == DataType::BFLOAT16 &&
                kn[-2] == kTileDim && kn[-1] == 2 * a.idx_head_dim && kn.volume() == kn[-2] * kn[-1],
            "mla.qkv_decode: idx_k_norm must be bf16 TILE [{}, {}], got {}",
            kTileDim,
            2 * a.idx_head_dim,
            kn);
        const auto& kc = t.idx_key_cache->logical_shape();
        TT_FATAL(
            t.idx_key_cache->layout() == Layout::TILE && t.idx_key_cache->dtype() == DataType::BFLOAT16 &&
                kc.rank() == 4 && kc[1] == 1 && kc[-2] % kTileDim == 0 && kc[-1] == a.idx_head_dim,
            "mla.qkv_decode: idx_key_cache must be bf16 TILE [pages, 1, block, {}], got {}",
            a.idx_head_dim,
            kc);
        const auto& pt = t.idx_page_table->logical_shape();
        TT_FATAL(
            t.idx_page_table->layout() == Layout::ROW_MAJOR && t.idx_page_table->dtype() == DataType::INT32 &&
                pt.volume() == pt[-1],
            "mla.qkv_decode: idx_page_table must be one int32 ROW_MAJOR row, got {}",
            pt);
        const auto& wo = *t.idx_w_out;
        const auto& mc = wo.memory_config();
        TT_FATAL(
            wo.storage_type() == StorageType::DEVICE && wo.layout() == Layout::ROW_MAJOR &&
                wo.dtype() == DataType::BFLOAT16 && mc.buffer_type() == BufferType::L1 &&
                mc.memory_layout() == TensorMemoryLayout::HEIGHT_SHARDED && mc.shard_spec().has_value() &&
                mc.shard_spec()->shape[0] == tokens && mc.shard_spec()->shape[1] == a.idx_w_heads &&
                mc.shard_spec()->grid == CoreRangeSet(CoreRange({0, 0}, {grid.x - 1, grid.y - 1})) &&
                mc.shard_spec()->orientation == ShardOrientation::ROW_MAJOR &&
                wo.logical_shape().volume() == n_cores * tokens * a.idx_w_heads,
            "mla.qkv_decode: idx_w_out must be bf16 ROW_MAJOR [{}, 1, {}, {}] HEIGHT_SHARDED in L1, one [T, Hi] "
            "replica on each core of the {}x{} grid",
            n_cores,
            tokens,
            a.idx_w_heads,
            grid.x,
            grid.y);
    }
    TT_FATAL(
        a.idx_gather == t.idx_q_replica.has_value(),
        "mla.qkv_decode: idx_gather is set exactly when idx_q_replica is given");
    if (a.idx_gather) {
        auto* mesh = t.x.device();
        TT_FATAL(a.idx_q_heads > 0, "mla.qkv_decode: idx_q_replica gathers the indexer query: idx_q_heads must be > 0");
        TT_FATAL(
            a.cluster_axis < 2 && mesh->shape().dims() == 2,
            "mla.qkv_decode: cluster_axis {} must be an axis of a 2D mesh",
            a.cluster_axis);
        const uint32_t ring = mesh->shape()[a.cluster_axis];
        TT_FATAL(
            mesh->shape().mesh_size() == ring,
            "mla.qkv_decode: the indexer gather runs over a line: the mesh {} must have only cluster_axis {}",
            mesh->shape(),
            a.cluster_axis);
        const uint32_t heads = tokens * ring * a.idx_q_heads;  // token-major
        const auto& r = *t.idx_q_replica;
        const auto& mc = r.memory_config();
        TT_FATAL(
            r.storage_type() == StorageType::DEVICE && r.layout() == Layout::ROW_MAJOR &&
                r.dtype() == DataType::BFLOAT16 && mc.buffer_type() == BufferType::L1 &&
                mc.memory_layout() == TensorMemoryLayout::HEIGHT_SHARDED && mc.shard_spec().has_value() &&
                mc.shard_spec()->shape[0] == heads && mc.shard_spec()->shape[1] == a.idx_head_dim &&
                mc.shard_spec()->grid == CoreRangeSet(CoreRange({0, 0}, {grid.x - 1, grid.y - 1})) &&
                mc.shard_spec()->orientation == ShardOrientation::ROW_MAJOR &&
                r.logical_shape().volume() == n_cores * heads * a.idx_head_dim,
            "mla.qkv_decode: idx_q_replica must be bf16 ROW_MAJOR [{}, {}, 1, {}] HEIGHT_SHARDED in L1, one "
            "[{}, {}] replica on each core of the {}x{} grid",
            n_cores,
            heads,
            a.idx_head_dim,
            heads,
            a.idx_head_dim,
            grid.x,
            grid.y);
        const uint32_t chip_bytes = a.idx_q_heads * a.idx_head_dim * 2;
        TT_FATAL(
            chip_bytes <= tt::tt_fabric::get_tt_fabric_max_payload_size_bytes(),
            "mla.qkv_decode: a chip's indexer query ({} B) must fit one fabric packet ({} B)",
            chip_bytes,
            tt::tt_fabric::get_tt_fabric_max_payload_size_bytes());
    }
    TT_FATAL(
        a.q_heads_tiled || !(t.q_nope_out || t.q_rope_out),
        "mla.qkv_decode: q_nope_out / q_rope_out need q_heads_tiled");
    TT_FATAL(a.absorb == t.w_uk.has_value(), "mla.qkv_decode: absorb is set exactly when w_uk is given");
    if (a.absorb) {
        const auto& wu = t.w_uk->logical_shape();
        const uint32_t nope = a.qk_head_dim - a.rope_dim;
        TT_FATAL(
            a.q_heads_tiled && !t.q_rope_out.has_value(),
            "mla.qkv_decode: w_uk needs q_heads_tiled (and no q_rope_out: q's rope part lands in the MQA query)");
        TT_FATAL(
            t.w_uk->layout() == Layout::TILE &&
                (t.w_uk->memory_config().memory_layout() == TensorMemoryLayout::INTERLEAVED ||
                 is_core_sharded_weight(*t.w_uk)) &&
                wu.rank() == 4 && wu[0] == 1 && wu[1] == 1 && wu[2] == nope &&
                (is_core_sharded_weight(*t.w_uk) || wu[3] == a.num_heads * a.kv_lora_rank),
            "mla.qkv_decode: w_uk must be TILE [1, 1, {}, {}], interleaved (DRAM or L1) or core-sharded, got {}",
            nope,
            a.num_heads * a.kv_lora_rank,
            wu);
        TT_FATAL(
            a.num_heads <= kTileDim, "mla.qkv_decode: the MQA query keeps every head in one tile row (<= 32 heads)");
    }
    if (a.q_heads_tiled) {
        const auto specs = compute_output_specs(a, t);
        const auto* rope_spec = a.absorb ? &specs[0] : &specs[2];
        for (const auto& [out, name, spec] :
             {std::tuple{&t.q_nope_out, "q_nope_out", &specs[0]}, {&t.q_rope_out, "q_rope_out", rope_spec}}) {
            if (!out->has_value()) {
                continue;
            }
            // written page by page: interleaved in DRAM (the op's own allocation) or L1, or all on one L1 core
            const auto& mem = (*out)->memory_config();
            const auto& layout = spec->tensor_layout();
            const tt::tt_metal::TensorSpec want(
                spec->logical_shape(),
                tt::tt_metal::TensorLayout(layout.get_data_type(), layout.get_page_config(), mem));
            TT_FATAL(
                (mem.memory_layout() == TensorMemoryLayout::INTERLEAVED ||
                 (mem.buffer_type() == BufferType::L1 && mem.shard_spec().has_value() &&
                  mem.shard_spec()->grid.num_cores() == 1)) &&
                    (*out)->tensor_spec() == want,
                "mla.qkv_decode: {} must be {} (or the same in L1, interleaved or on one core), got {}",
                name,
                *spec,
                (*out)->tensor_spec());
        }
    }

    TT_FATAL(
        t.mqa_picks.has_value() == t.mqa_rows.has_value() && t.mqa_page_table.has_value() == t.mqa_rows.has_value(),
        "mla.qkv_decode: mqa_picks, mqa_page_table and mqa_rows go together");
    if (t.mqa_rows.has_value()) {
        const auto& rows = *t.mqa_rows;
        const uint32_t head_dim = a.kv_lora_rank + a.rope_dim;
        TT_FATAL(
            a.num_tokens > 1 && !a.idx_key && a.mqa_s_blocks > 0,
            "mla.qkv_decode: mqa_rows needs num_tokens > 1, mqa_s_blocks and no indexer key (its picks come later)");
        TT_FATAL(
            rows.layout() == Layout::TILE && rows.dtype() == DataType::BFLOAT16 &&
                rows.memory_config().memory_layout() == TensorMemoryLayout::HEIGHT_SHARDED &&
                rows.buffer()->buffer_type() == BufferType::L1 && rows.memory_config().shard_spec().has_value() &&
                rows.memory_config().shard_spec()->shape[1] == head_dim &&
                rows.memory_config().shard_spec()->grid.num_cores() % (a.num_tokens * a.mqa_s_blocks) == 0,
            "mla.qkv_decode: mqa_rows must be bf16 TILE [rows, {}] HEIGHT_SHARDED in L1 on flash_mqa_decode's "
            "cores ({} tokens x {} S-blocks x head groups), got {}",
            head_dim,
            a.num_tokens,
            a.mqa_s_blocks,
            rows.memory_config());
        const auto& picks = *t.mqa_picks;
        TT_FATAL(
            picks.dtype() == DataType::UINT32 && picks.layout() == Layout::ROW_MAJOR &&
                picks.memory_config().memory_layout() == TensorMemoryLayout::HEIGHT_SHARDED &&
                picks.buffer()->buffer_type() == BufferType::L1 && picks.memory_config().shard_spec().has_value() &&
                picks.memory_config().shard_spec()->shape[0] == a.num_tokens &&
                picks.memory_config().shard_spec()->grid.contains(rows.memory_config().shard_spec()->grid),
            "mla.qkv_decode: mqa_picks must be a UINT32 ROW_MAJOR L1 replica of {} rows on every core, got {}",
            a.num_tokens,
            picks.memory_config());
        const uint32_t chunks = tt::div_up((picks.logical_shape()[-1] - 4) / 64, a.mqa_s_blocks);
        TT_FATAL(
            rows.memory_config().shard_spec()->shape[0] == chunks * 64,
            "mla.qkv_decode: mqa_rows needs {} rows a core ({} chunks of 64), got {}",
            chunks * 64,
            chunks,
            rows.memory_config().shard_spec()->shape[0]);
        TT_FATAL(
            t.mqa_page_table->dtype() == DataType::INT32 && t.mqa_page_table->layout() == Layout::ROW_MAJOR &&
                !t.mqa_page_table->is_sharded(),
            "mla.qkv_decode: mqa_page_table must be an interleaved INT32 ROW_MAJOR row");
    }

    const uint32_t q_tiles = (a.num_heads * a.qk_head_dim + a.idx_q_heads * a.idx_head_dim) / kTileDim;
    TT_FATAL(
        (a.kv_lora_rank + a.rope_dim) / kTileDim <= n_cores && q_tiles <= 4 * n_cores,
        "mla.qkv_decode: the {}-core grid is too small for {} q tiles and {} kv tiles",
        n_cores,
        q_tiles,
        (a.kv_lora_rank + a.rope_dim) / kTileDim);
}

QkvDecodeDeviceOperation::spec_return_value_t QkvDecodeDeviceOperation::compute_output_specs(
    const operation_attributes_t& a, const tensor_args_t& t) {
    const auto row = [](uint32_t width) {
        return tt::tt_metal::TensorSpec(
            ttnn::Shape({1, 1, 1, width}),
            tt::tt_metal::TensorLayout(
                DataType::BFLOAT16, tt::tt_metal::PageConfig(Layout::ROW_MAJOR), MemoryConfig{}));
    };
    (void)t;
    const auto heads = [&](uint32_t width) {
        return tt::tt_metal::TensorSpec(
            ttnn::Shape({1, a.num_heads, 1, width}),
            tt::tt_metal::TensorLayout(DataType::BFLOAT16, tt::tt_metal::PageConfig(Layout::TILE), MemoryConfig{}));
    };
    spec_return_value_t specs;
    if (a.absorb) {
        specs.push_back(tt::tt_metal::TensorSpec(
            ttnn::Shape({1, 1, a.num_tokens * a.num_heads, a.kv_lora_rank + a.rope_dim}),
            tt::tt_metal::TensorLayout(DataType::BFLOAT16, tt::tt_metal::PageConfig(Layout::TILE), MemoryConfig{})));
    } else {
        specs.push_back(a.q_heads_tiled ? heads(a.qk_head_dim - a.rope_dim) : row(a.num_heads * a.qk_head_dim));
    }
    specs.push_back(row(a.q_lora_rank));
    if (a.q_heads_tiled && !a.absorb) {
        specs.push_back(heads(a.rope_dim));
    }
    if (a.idx_q_heads > 0) {
        specs.push_back(row(a.idx_q_heads * a.idx_head_dim));
    }
    return specs;
}

QkvDecodeDeviceOperation::tensor_return_value_t QkvDecodeDeviceOperation::create_output_tensors(
    const operation_attributes_t& a, const tensor_args_t& t) {
    const auto specs = compute_output_specs(a, t);
    tensor_return_value_t out;
    for (size_t i = 0; i < specs.size(); ++i) {
        if (a.q_heads_tiled && i == 0 && t.q_nope_out.has_value()) {
            out.push_back(*t.q_nope_out);
        } else if (a.q_heads_tiled && !a.absorb && i == 2 && t.q_rope_out.has_value()) {
            out.push_back(*t.q_rope_out);
        } else {
            out.push_back(create_device_tensor(specs[i], t.x.device()));
        }
    }
    return out;
}

}  // namespace ttnn::operations::experimental::deepseek::mla::qkv_decode

namespace ttnn::prim {
std::vector<ttnn::Tensor> mla_qkv_decode(
    const ttnn::operations::experimental::deepseek::mla::qkv_decode::operation_attributes_t& attributes,
    const ttnn::operations::experimental::deepseek::mla::qkv_decode::tensor_args_t& tensor_args) {
    using OperationType = ttnn::operations::experimental::deepseek::mla::qkv_decode::QkvDecodeDeviceOperation;
    return ttnn::device_operation::launch<OperationType>(attributes, tensor_args);
}
}  // namespace ttnn::prim
