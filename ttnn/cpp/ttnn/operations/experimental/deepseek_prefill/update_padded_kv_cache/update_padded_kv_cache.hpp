// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <cstdint>
#include <optional>

#include "ttnn/tensor/tensor.hpp"

namespace ttnn::operations::experimental::deepseek_prefill::update_padded_kv_cache {

// Writes a `chunk_local`-row input slab into a KV cache at a per-device start offset, derived
// from a single global token count `kv_actual_global` and the device's coordinate along
// `cluster_axis`. When `kv_actual_global` aligns to a chunk boundary every device writes at the
// same local offset (the chunked-natural case); when it does not, devices around the boundary
// write at different offsets so that new tokens overwrite the trailing pad cells of the prior
// cache before spilling into the next slab.
//
// Cache slot is addressed with users-outer, layers-inner linearization — the op composes
// `batch_idx = slot_idx * num_layers + layer_idx`. `slot_idx` and `kv_actual_global` (tokens,
// tile-aligned) stay out of the program hash either way, so successive users/chunks reuse one cached
// program (per layer).
//
// Supports TILE and ROW_MAJOR layouts (without `rope` or `key_limit` the op is a pure page copy; the per-chip
// offset math is expressed in 32-row-aligned page units, identical for both). `cache` and `input` must then share
// layout and dtype: block-float (bfloat8_b/bfloat4_b) is TILE-only; FP8_E4M3 is ROW_MAJOR-only.
// A plain copy into an FP8_E4M3 cache also accepts UINT8 rows of the same width (the FP8 bytes, as
// read_padded_kv_cache returns them).
//
// `tp_axis` (KV dedup): also shard the cache across that second axis. The input stays TP-replicated and each
// chip persists only its own 1/tp seq window; the axes linearize to one block-cyclic axis of size sp*tp.
//
// Optional `rope`: fuse TILE BF16 latent + RoPE packing/untilization into a ROW_MAJOR BF16 cache
// write. Inputs are interleaved [1,1,chunk_local,width], with matching leading shapes and tile-aligned
// widths summing to the cache width. With a scaled-FP8 cache (ROW_MAJOR FP8_E4M3, 656-byte rows), the
// TILE BF16 latent (512 values) is quantized inside the cache update instead, per token and 128-value
// block with power-of-two scales, as per_token_cast_to_fp8 + pack_scaled_fp8_kv_cache would.
// No packed intermediate is allocated.
//
// In-place: returns a handle to `cache`. Two call forms (identical results):

// `valid_global` (optional, both forms): the end of this chunk's REAL tokens. Given it, only the rows
// holding them are written, so what must fit the cache is ceil32(valid_global) rather than
// kv_actual_global + chunk_global, and a chunk padding past the cache end is legal. The 32-token block
// holding the last real token IS written (zero_padded_kv_cache clears its pad cells).
//
// `sub_core_grids` (optional, both forms): keeps the program on those cores (every worker core by default),
// e.g. one sub-device's.
//
// `key_limit` (optional, both forms): index keys into a TILE BFLOAT4_B cache. The input is TILE BF16 of the cache's
// width; each value is clamped to +-key_limit and rounded to the nearest BFP4 value (ties to even) inside the write,
// where a pack to BFP4 truncates. A group of 16 values shares its largest exponent, so a limit of 7 keeps every 1.
//
// (1) Scalar form (original): per-call `slot_idx`/`kv_actual_global` are host values, passed as
//     common runtime args and patched on cache hits.
ttnn::Tensor update_padded_kv_cache(
    const ttnn::Tensor& cache,
    const ttnn::Tensor& input,
    uint32_t slot_idx,
    uint32_t layer_idx,
    uint32_t num_layers,
    uint32_t kv_actual_global,
    std::optional<uint32_t> cluster_axis,
    std::optional<uint32_t> valid_global = std::nullopt,
    std::optional<uint32_t> tp_axis = std::nullopt,
    const std::optional<ttnn::Tensor>& rope = std::nullopt,
    const std::optional<tt::tt_metal::CoreRangeSet>& sub_core_grids = std::nullopt,
    std::optional<float> key_limit = std::nullopt);

// (2) Per-element-tensor form (traceable): `slot_idx`/`kv_actual_global` are read on-device by the
//     writer kernel from two 1-element uint32 DRAM tensors ([1,1,1,1], ROW_MAJOR, replicated across
//     the mesh) — `slot_idx` holds the user slot, `kv_actual_global` holds the prior valid global KV
//     length in tokens (tile-aligned). The writer reads element [0] of each. Because they never touch
//     the host dispatch path, this form is trace-safe (one captured program replays across
//     chunks/users).
ttnn::Tensor update_padded_kv_cache(
    const ttnn::Tensor& cache,
    const ttnn::Tensor& input,
    const ttnn::Tensor& slot_idx,
    const ttnn::Tensor& kv_actual_global,
    uint32_t layer_idx,
    uint32_t num_layers,
    std::optional<uint32_t> cluster_axis,
    const std::optional<ttnn::Tensor>& valid_global = std::nullopt,
    std::optional<uint32_t> tp_axis = std::nullopt,
    const std::optional<ttnn::Tensor>& rope = std::nullopt,
    uint32_t input_row_offset = 0,
    std::optional<uint32_t> input_rows = std::nullopt,
    const std::optional<tt::tt_metal::CoreRangeSet>& sub_core_grids = std::nullopt,
    std::optional<float> key_limit = std::nullopt);

// Writes the trailing tokens [max(kv_actual_global, valid_global - ring_size), valid_global) of
// a replicated TILE bfloat8_b input chunk into a circular ring cache of height ring_size (=
// cache.padded_shape()[-2]) at row `token_position % ring_size`, bit-exact splicing partial
// boundary tiles when valid_global > ring_size and valid_global % 32 != 0. In place: returns
// `cache`. Supports both scalar (eager) and 1-element DRAM tensor (traceable) metadata forms.
ttnn::Tensor write_sliding_window_kv_cache(
    const ttnn::Tensor& cache,
    const ttnn::Tensor& input,
    uint32_t slot_idx,
    uint32_t layer_idx,
    uint32_t num_layers,
    uint32_t kv_actual_global,
    uint32_t valid_global,
    uint32_t sp_factor = 1);

ttnn::Tensor write_sliding_window_kv_cache(
    const ttnn::Tensor& cache,
    const ttnn::Tensor& input,
    const ttnn::Tensor& slot_idx,
    const ttnn::Tensor& kv_actual_global,
    const ttnn::Tensor& valid_global,
    uint32_t layer_idx,
    uint32_t num_layers,
    uint32_t sp_factor = 1);

}  // namespace ttnn::operations::experimental::deepseek_prefill::update_padded_kv_cache

namespace ttnn {
using operations::experimental::deepseek_prefill::update_padded_kv_cache::update_padded_kv_cache;
using operations::experimental::deepseek_prefill::update_padded_kv_cache::write_sliding_window_kv_cache;
}  // namespace ttnn
