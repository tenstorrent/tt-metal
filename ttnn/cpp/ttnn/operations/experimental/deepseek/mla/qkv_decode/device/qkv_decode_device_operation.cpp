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
    TT_FATAL(
        t.x.layout() == Layout::ROW_MAJOR && t.x.dtype() == DataType::BFLOAT16 && x.volume() == x[-1] &&
            x[-1] % TILE == 0,
        "mla.qkv_decode: x must be one bf16 ROW_MAJOR row [1, 1, 1, K], K a multiple of {}, got {}",
        TILE,
        x);
    const uint32_t k = x[-1];
    const uint32_t n_qkv = a.q_lora_rank + a.kv_lora_rank + a.rope_dim;
    const auto& wa = t.w_qkv_a.logical_shape();
    TT_FATAL(
        t.w_qkv_a.layout() == Layout::TILE && wa[-2] == k && wa[-1] == n_qkv && wa.volume() == wa[-2] * wa[-1],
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
    const uint32_t q_tiles = a.num_heads * a.qk_head_dim / TILE;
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
    return {row(a.num_heads * a.qk_head_dim), row(a.q_lora_rank)};
}

QkvDecodeDeviceOperation::tensor_return_value_t QkvDecodeDeviceOperation::create_output_tensors(
    const operation_attributes_t& a, const tensor_args_t& t) {
    const auto specs = compute_output_specs(a, t);
    return {create_device_tensor(specs[0], t.x.device()), create_device_tensor(specs[1], t.x.device())};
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
