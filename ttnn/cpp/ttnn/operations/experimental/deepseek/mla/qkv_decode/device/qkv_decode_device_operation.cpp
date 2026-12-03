// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#include "qkv_decode_device_operation.hpp"

#include <tt-metalium/constants.hpp>

#include "ttnn/device_operation.hpp"
#include "ttnn/tensor/tensor_ops.hpp"

namespace ttnn::operations::experimental::deepseek::mla::qkv_decode {

namespace {
constexpr uint32_t TILE = tt::constants::TILE_WIDTH;

void require_dram(const Tensor& t, const char* name) {
    TT_FATAL(t.storage_type() == StorageType::DEVICE, "mla.qkv_decode: {} must be on device", name);
    TT_FATAL(
        t.memory_config().buffer_type() == BufferType::DRAM &&
            t.memory_config().memory_layout() == TensorMemoryLayout::INTERLEAVED,
        "mla.qkv_decode: {} must be DRAM interleaved",
        name);
}
}  // namespace

void QkvDecodeDeviceOperation::validate_on_program_cache_miss(const operation_attributes_t& a, const tensor_args_t& t) {
    for (const auto& [tensor, name] :
         {std::pair{&t.x, "x"},
          {&t.w_qkv_a, "w_qkv_a"},
          {&t.w_q_b, "w_q_b"},
          {&t.kv_gamma, "kv_gamma"},
          {&t.cos, "cos"},
          {&t.sin, "sin"},
          {&t.trans_mat, "trans_mat"},
          {&t.kv_cache, "kv_cache"},
          {&t.cache_pos, "cache_pos"}}) {
        require_dram(*tensor, name);
    }
    TT_FATAL(
        a.q_lora_rank % TILE == 0 && a.kv_lora_rank % TILE == 0 && a.qk_head_dim % TILE == 0,
        "mla.qkv_decode: q_lora_rank {}, kv_lora_rank {} and qk_head_dim {} must be multiples of {}",
        a.q_lora_rank,
        a.kv_lora_rank,
        a.qk_head_dim,
        TILE);
    // RoPE rotates pairs inside a tile, so the rope part is whole tiles at the end of each head (and of kv).
    TT_FATAL(
        a.rope_dim > 0 && a.rope_dim % TILE == 0 && a.rope_dim < a.qk_head_dim,
        "mla.qkv_decode: rope_dim {} must be a positive multiple of {} below qk_head_dim {}",
        a.rope_dim,
        TILE,
        a.qk_head_dim);
    TT_FATAL(a.num_heads > 0, "mla.qkv_decode: num_heads must be positive");

    const auto& x = t.x.logical_shape();
    // precomputed_qkv_a also takes the row as row 0 of 32x32 tiles (a tiled matmul output, all-gathered).
    const bool x_tiled = a.precomputed_qkv_a && t.x.layout() == Layout::TILE;
    TT_FATAL(
        x_tiled || (t.x.layout() == Layout::ROW_MAJOR && t.x.dtype() == DataType::BFLOAT16 && x.volume() == x[-1] &&
                    x[-1] % TILE == 0),
        "mla.qkv_decode: x must be one bf16 ROW_MAJOR row [1, 1, 1, K], K a multiple of {}, got {}",
        TILE,
        x);
    const uint32_t k = x[-1];
    const uint32_t n_qkv = a.q_lora_rank + a.kv_lora_rank + a.rope_dim;
    const auto& wa = t.w_qkv_a.logical_shape();
    // the fused indexer key also reads [k (idx_head_dim) | head weights (idx_w_heads)] after [q_a | c | k_rope]
    const uint32_t n_row = n_qkv + (a.idx_key ? a.idx_head_dim + a.idx_w_heads : 0u);
    TT_FATAL(
        !a.precomputed_qkv_a || (x_tiled ? (k >= n_row && t.x.dtype() == DataType::BFLOAT16 &&
                                            t.x.tensor_spec().tile().get_height() == TILE)
                                         : k >= n_row),
        "mla.qkv_decode: with precomputed_qkv_a, x must be the [q_a | c | k_rope (| k | w)] row (at least {} wide; or "
        "bf16 32x32 tiles at least that wide, row 0 the row), got {}",
        n_row,
        k);
    TT_FATAL(
        a.precomputed_qkv_a ||
            (t.w_qkv_a.layout() == Layout::TILE && wa[-2] == k && wa[-1] == n_qkv && wa.volume() == wa[-2] * wa[-1]),
        "mla.qkv_decode: w_qkv_a must be TILE [{}, {}] ([q_a | kv_a]^T), got {}",
        k,
        n_qkv,
        wa);
    const auto& wb = t.w_q_b.logical_shape();
    TT_FATAL(
        t.w_q_b.layout() == Layout::TILE && wb[-2] == a.q_lora_rank && wb[-1] == a.num_heads * a.qk_head_dim &&
            wb.volume() == wb[-2] * wb[-1],
        "mla.qkv_decode: w_q_b must be TILE [{}, {}], got {}",
        a.q_lora_rank,
        a.num_heads * a.qk_head_dim,
        wb);
    for (const auto& [tensor, name, cols] :
         {std::tuple{&t.kv_gamma, "kv_gamma", a.kv_lora_rank},
          {&t.cos, "cos", a.rope_dim},
          {&t.sin, "sin", a.rope_dim},
          {&t.trans_mat, "trans_mat", TILE}}) {
        const auto& s = tensor->logical_shape();
        TT_FATAL(
            tensor->layout() == Layout::TILE && tensor->dtype() == DataType::BFLOAT16 && s[-2] == TILE &&
                s[-1] == cols && s.volume() == TILE * cols,
            "mla.qkv_decode: {} must be bf16 TILE [{}, {}] (row 0 used), got {}",
            name,
            TILE,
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
        (a.idx_q_heads == 0 && !a.idx_key) || a.precomputed_qkv_a,
        "mla.qkv_decode: the fused indexer needs precomputed_qkv_a");
    if (a.idx_q_heads > 0 || a.idx_key) {
        TT_FATAL(
            a.idx_head_dim % TILE == 0 && a.idx_head_dim > a.rope_dim,
            "mla.qkv_decode: idx_head_dim {} must be a multiple of {} above rope_dim {}",
            a.idx_head_dim,
            TILE,
            a.rope_dim);
    }
    TT_FATAL(
        (a.idx_q_heads > 0) == t.idx_wq_b.has_value(),
        "mla.qkv_decode: idx_wq_b is given exactly when idx_q_heads > 0");
    if (a.idx_q_heads > 0) {
        const auto& w = *t.idx_wq_b;
        require_dram(w, "idx_wq_b");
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
            a.idx_w_heads > 0 && a.idx_w_heads % TILE == 0 && n_qkv % TILE == 0,
            "mla.qkv_decode: idx_w_heads {} must be a positive multiple of {}",
            a.idx_w_heads,
            TILE);
        require_dram(*t.idx_k_norm, "idx_k_norm");
        require_dram(*t.idx_key_cache, "idx_key_cache");
        require_dram(*t.idx_page_table, "idx_page_table");
        const auto& kn = t.idx_k_norm->logical_shape();
        TT_FATAL(
            t.idx_k_norm->layout() == Layout::TILE && t.idx_k_norm->dtype() == DataType::BFLOAT16 && kn[-2] == TILE &&
                kn[-1] == 2 * a.idx_head_dim && kn.volume() == kn[-2] * kn[-1],
            "mla.qkv_decode: idx_k_norm must be bf16 TILE [{}, {}], got {}",
            TILE,
            2 * a.idx_head_dim,
            kn);
        const auto& kc = t.idx_key_cache->logical_shape();
        TT_FATAL(
            t.idx_key_cache->layout() == Layout::TILE && t.idx_key_cache->dtype() == DataType::BFLOAT16 &&
                kc.rank() == 4 && kc[1] == 1 && kc[-2] % TILE == 0 && kc[-1] == a.idx_head_dim,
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
                mc.shard_spec()->shape[0] == 1 && mc.shard_spec()->shape[1] == a.idx_w_heads &&
                mc.shard_spec()->grid == CoreRangeSet(CoreRange({0, 0}, {grid.x - 1, grid.y - 1})) &&
                mc.shard_spec()->orientation == ShardOrientation::ROW_MAJOR &&
                wo.logical_shape().volume() == n_cores * a.idx_w_heads,
            "mla.qkv_decode: idx_w_out must be bf16 ROW_MAJOR [{}, 1, 1, {}] HEIGHT_SHARDED in L1, one row on each "
            "core "
            "of the {}x{} grid",
            n_cores,
            a.idx_w_heads,
            grid.x,
            grid.y);
    }
    TT_FATAL(
        a.q_heads_tiled || !(t.q_nope_out || t.q_rope_out),
        "mla.qkv_decode: q_nope_out / q_rope_out need q_heads_tiled");
    if (a.q_heads_tiled) {
        const auto specs = compute_output_specs(a, t);
        for (const auto& [out, name, spec] :
             {std::tuple{&t.q_nope_out, "q_nope_out", &specs[0]}, {&t.q_rope_out, "q_rope_out", &specs[2]}}) {
            TT_FATAL(
                !out->has_value() || ((*out)->tensor_spec() == *spec),
                "mla.qkv_decode: {} must be {}, got {}",
                name,
                *spec,
                (*out)->tensor_spec());
        }
    }

    const uint32_t q_tiles = (a.num_heads * a.qk_head_dim + a.idx_q_heads * a.idx_head_dim) / TILE;
    TT_FATAL(
        (a.kv_lora_rank + a.rope_dim) / TILE <= n_cores && q_tiles <= 4 * n_cores,
        "mla.qkv_decode: the {}-core grid is too small for {} q tiles and {} kv tiles",
        n_cores,
        q_tiles,
        (a.kv_lora_rank + a.rope_dim) / TILE);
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
    specs.push_back(a.q_heads_tiled ? heads(a.qk_head_dim - a.rope_dim) : row(a.num_heads * a.qk_head_dim));
    specs.push_back(row(a.q_lora_rank));
    if (a.q_heads_tiled) {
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
        } else if (a.q_heads_tiled && i == 2 && t.q_rope_out.has_value()) {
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
