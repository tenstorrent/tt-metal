// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <cstdint>
#include <optional>
#include <vector>

#include <tt-metalium/vocabulary/core_coord.hpp>

#include "ttnn/tensor/tensor.hpp"
#include "ttnn/types.hpp"

namespace ttnn::operations::bringup::ds41::update_padded_kv_cache {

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
// Supports TILE and ROW_MAJOR layouts (the op is a pure page copy; the per-chip offset math is
// expressed in 32-row-aligned page units, identical for both). `cache` and `input` must share
// layout and dtype: block-float (bfloat8_b/bfloat4_b) is TILE-only; FP8_E4M3 is ROW_MAJOR-only.
// A plain copy into an FP8_E4M3 cache also accepts UINT8 rows of the same width (the FP8 bytes, as
// read_padded_kv_cache returns them).
//
// `tp_axis` (KV dedup): also shard the cache across that second axis. The input stays TP-replicated and each
// chip persists only its own 1/tp seq window; the axes linearize to one block-cyclic axis of size sp*tp.
//
// Optional `rope`: fuse TILE BF16 latent + RoPE packing/untilization into a ROW_MAJOR BF16 cache
// write. Inputs are interleaved [1,1,chunk_local,width], with matching leading shapes and tile-aligned
// widths summing to the cache width. With optional `scales`, accept ROW_MAJOR FP8 latent, FP32
// scales and BF16 RoPE (ROW_MAJOR or TILE), and write the mixed-field scaled-FP8 cache format
// directly. Tiled RoPE is untilized with LLK inside the cache update.
// No packed intermediate is allocated.
//
// In-place: returns a handle to `cache`. Two call forms (identical results):

// `valid_global` (optional, both forms): the end of this chunk's REAL tokens. Given it, only the rows
// holding them are written, so what must fit the cache is ceil32(valid_global) rather than
// kv_actual_global + chunk_global, and a chunk padding past the cache end is legal. The 32-token block
// holding the last real token IS written (zero_padded_kv_cache clears its pad cells).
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
    const std::optional<ttnn::Tensor>& scales = std::nullopt,
    std::optional<CoreCoord> max_grid = std::nullopt);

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
    const std::optional<ttnn::Tensor>& scales = std::nullopt,
    uint32_t input_row_offset = 0,
    std::optional<uint32_t> input_rows = std::nullopt,
    std::optional<CoreCoord> max_grid = std::nullopt);

// (3) Multi-target form (bring-up option targets, deepseek_v41_flash_d_p PF.4): n scalar-form writes of windows of
//     one input into one cache, in ONE program. Target t writes input rows [input_row_offsets[t],
//     input_row_offsets[t] + input_rows) of every head into slot slots[t] at kv_actual_globals[t], clamped at
//     valid_globals[t]: the bytes of n scalar calls on those windows. Plain page copy only (no rope / scales); the
//     slots are distinct. Only n is in the program key; every value is a common runtime arg.
ttnn::Tensor update_padded_kv_cache_targets(
    const ttnn::Tensor& cache,
    const ttnn::Tensor& input,
    const std::vector<uint32_t>& slots,
    const std::vector<uint32_t>& kv_actual_globals,
    const std::vector<uint32_t>& valid_globals,
    const std::vector<uint32_t>& input_row_offsets,
    uint32_t input_rows,
    uint32_t layer_idx,
    uint32_t num_layers,
    std::optional<uint32_t> cluster_axis,
    std::optional<uint32_t> tp_axis = std::nullopt,
    std::optional<CoreCoord> max_grid = std::nullopt);

}  // namespace ttnn::operations::bringup::ds41::update_padded_kv_cache

namespace ttnn::bringup::ds41 {
using ::ttnn::operations::bringup::ds41::update_padded_kv_cache::update_padded_kv_cache;
using ::ttnn::operations::bringup::ds41::update_padded_kv_cache::update_padded_kv_cache_targets;
}  // namespace ttnn::bringup::ds41
