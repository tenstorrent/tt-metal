// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <limits>

#include <tt-metalium/workload/legacy/host_api.hpp>
#include "ttnn/tensor/tensor.hpp"

#include <cstdint>
#include <optional>
#include <string>
#include <utility>
#include <vector>

namespace ttnn::prim {
uint32_t largest_power_of_two(uint32_t x);

// Structural multi-core eligibility (shape/K requirements only, no grid or L1
// feasibility): width gate (>= multi_core_min_width, or the Ht-aware relaxation
// for inputs with <= multi_core_low_ht_max_tile_rows tile rows), reduced width
// within the 16-bit bitonic index limit, power-of-two width (or, when
// can_pad_width, any width with the Ht-aware relaxation, padded up to
// topk_multicore_width), and K <= multi_core_max_k. This is the single source
// of truth shared by select_program_factory, validate_on_program_cache_miss,
// and the composite router in topk.cpp (the router passes a pinned
// num_tile_rows to disable the Ht-aware relaxation — the composite measured
// faster on that cell); the cost/grid check (verify_multi_core_cost) comes on top.
bool topk_multicore_structurally_eligible(
    uint32_t reduced_width, uint32_t num_tile_rows, uint32_t k, bool can_pad_width);

// Width the multi-core factory sorts: the reduced width padded to a power-of-two number of tiles.
uint32_t topk_multicore_width(uint32_t reduced_width, uint32_t tile_width);

struct TopKCoreConfig {
    uint16_t num_cores = 0;
    uint16_t split_size = 0;
    uint16_t rem = 0;
    uint16_t final_input_size = 0;
    uint16_t selected_x = 0;
    uint16_t selected_y = 0;
};

std::optional<TopKCoreConfig> find_topk_core_config(
    uint32_t width,
    uint32_t min_dim,
    uint32_t max_dim,
    uint32_t k,
    const tt::tt_metal::CoreRange& core_range,
    uint32_t l1_size,
    uint32_t value_tile_size,
    uint32_t index_tile_size,
    uint32_t tile_width = 32);

bool verify_multi_core_cost(
    uint32_t width,
    uint32_t min_dim,
    uint32_t max_dim,
    uint32_t k,
    const tt::tt_metal::CoreRange& core_range,
    uint32_t l1_size,
    uint32_t value_tile_size,
    uint32_t index_tile_size,
    uint32_t tile_width = 32);

bool verify_single_core_cost(const ttnn::Tensor& input_tensor, uint32_t k, bool uint16_output);

// True when indices into a reduced dim of `padded_width` elements need 32 bits. Indices run
// 0 .. padded_width - 1, so 16 bits hold every width up to and including 65536 (largest index
// 65535). The single source of truth for the index width, shared by topk and topk_route_finish.
constexpr bool padded_width_needs_uint32_indices(uint64_t padded_width) {
    return padded_width > uint64_t{std::numeric_limits<uint16_t>::max()} + 1;
}

// True when the op must use 32-bit indices: the padded reduced dim does not fit in 16 bits, or the
// input is fp32, which sorts with fp32 dest accumulation and loads indices as INT32.
bool is_uint32_index_required(const ttnn::Tensor& input_tensor, int8_t dim);

// True when the reader kernels fill the width padding: bf16/fp32, 32x32 tiles, padded only to the next tile.
bool topk_reader_fills_width_padding(const ttnn::Tensor& input);

// Whole pad tiles the single-core reader appends so a row spans the two tiles the sort needs (0 or 1).
uint32_t topk_reader_pad_tiles(const ttnn::Tensor& input);

// Reader defines that fill the padding of each row's last tile and append pad_tiles pad tiles, or none when not
// needed.
std::vector<std::pair<std::string, std::string>> topk_width_padding_defines(
    const ttnn::Tensor& input, bool largest, uint32_t pad_tiles);
}  // namespace ttnn::prim
